//! Windows OS integration layer (`WH_KEYBOARD_LL`, `SetWinEventHook`, Turkish Q/F dead-key
//! decoder, 2-stage fail-closed UIA focus gate & caret coordinates, `SendInput` Unicode injection,
//! and `MockPlatformAdapter`).

pub mod dead_key;
pub mod hook;
pub mod inject;
pub mod mock;
pub mod policy;
pub mod uia;

mod classic_edit;
mod clicks;
mod word_start;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use core_types::{is_apostrophe, CaretContext, CoreError, EditAction, FocusState, PlatformAdapter};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VK_BACK, VK_CAPITAL, VK_CONTROL, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_LCONTROL,
    VK_LEFT, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_MENU, VK_NEXT, VK_PRIOR, VK_RCONTROL, VK_RETURN,
    VK_RIGHT, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};

pub use dead_key::{compose_dead_key, DeadKeyDecoder, DeadKeyOutcome, ModifierState};
pub use hook::{
    consume_swallowed_accept_keyup, monotonic_now_ms, should_ignore_keyboard_event,
    should_swallow_accept, should_swallow_tab, AcceptKey, ListOpenKey, RawKeyInput,
};
pub use inject::{is_hwkb_text_prediction_enabled, OUR_MAGIC_TAG};
pub use mock::{InjectedOp, MockPlatformAdapter};
pub use policy::{
    classify_app_category, is_chromium_or_electron, is_fullscreen_game, is_process_denylisted,
    is_sensitive_window_title,
};
pub use uia::{evaluate_focus_gate, UiaElementInfo, UiaFocusProbe};

use hook::{HookThread, RawHookEvent};
use uia::{foreground_thread_id, UiaWorker};
use word_start::{judge, AfterClick, Place};

/// How often an application is asked for letters it does not show yet, and the pause in between.
const ASK_TIMES: usize = 4;
const ASK_PAUSE: Duration = Duration::from_millis(10);

/// Live Windows [`PlatformAdapter`] backed by a dedicated lock-free hook thread and an
/// asynchronous MTA COM UIA worker thread.
pub struct WinPlatformAdapter {
    hook_thread: HookThread,
    uia_worker: UiaWorker,
    tab_swallow_ready: Arc<AtomicBool>,
    accept_key_mode: Arc<AtomicU32>,
    list_keys: Arc<AtomicU8>,
    list_open_key: Arc<AtomicU32>,
    is_menu_open: Arc<AtomicBool>,
    caret_location_seq: Arc<AtomicU64>,
    decoder: DeadKeyDecoder,
    pending_actions: VecDeque<EditAction>,
    after_click: AfterClick,
}

impl WinPlatformAdapter {
    /// Starts the dedicated UIA MTA worker thread and Win32 keyboard/WinEvent hook thread.
    pub fn new() -> Result<Self, CoreError> {
        let tab_swallow_ready = Arc::new(AtomicBool::new(false));
        let accept_key_mode = Arc::new(AtomicU32::new(AcceptKey::default().code()));
        let list_keys = Arc::new(AtomicU8::new(core_types::LIST_KEYS_OFF));
        let list_open_key = Arc::new(AtomicU32::new(ListOpenKey::default().code()));
        let is_menu_open = Arc::new(AtomicBool::new(false));
        let caret_location_seq = Arc::new(AtomicU64::new(0));

        let uia_worker = UiaWorker::start(Arc::clone(&is_menu_open))?;
        let focus_notifier = uia_worker.focus_notifier();
        let hook_thread = HookThread::start(
            Arc::clone(&tab_swallow_ready),
            Arc::clone(&accept_key_mode),
            Arc::clone(&list_keys),
            Arc::clone(&list_open_key),
            Arc::clone(&is_menu_open),
            Arc::clone(&caret_location_seq),
            focus_notifier,
        )?;

        Ok(Self {
            hook_thread,
            uia_worker,
            tab_swallow_ready,
            accept_key_mode,
            list_keys,
            list_open_key,
            is_menu_open,
            caret_location_seq,
            decoder: DeadKeyDecoder::new(),
            pending_actions: VecDeque::new(),
            after_click: AfterClick::default(),
        })
    }

    /// Returns the shared atomic flag controlling whether the active accept key is swallowed
    /// inside `WH_KEYBOARD_LL` and emitted as [`EditAction::AcceptTab`].
    pub fn tab_swallow_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.tab_swallow_ready)
    }

    /// Shared `LIST_KEYS_*` state: whether `↑`, `↓` and `Esc` belong to the list of alternatives.
    pub fn list_keys_flag(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.list_keys)
    }

    /// Returns the shared atomic mode flag storing the active [`AcceptKey`] (see [`AcceptKey::code`]).
    pub fn accept_key_mode_flag(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.accept_key_mode)
    }

    /// Updates the active accept-key shortcut live without restarting the keyboard hook.
    pub fn set_accept_key(&self, key: AcceptKey) {
        self.accept_key_mode.store(key.code(), Ordering::Release);
    }

    /// Updates the key that opens the list of alternatives, without restarting the hook.
    pub fn set_list_open_key(&self, key: ListOpenKey) {
        self.list_open_key.store(key.code(), Ordering::Release);
    }

    /// Returns the currently configured accept-key shortcut.
    pub fn accept_key(&self) -> AcceptKey {
        AcceptKey::from_code(self.accept_key_mode.load(Ordering::Acquire))
    }

    /// Returns `true` if a popup/context menu is currently open (`EVENT_SYSTEM_MENUPOPUPSTART`).
    pub fn is_menu_open(&self) -> bool {
        self.is_menu_open.load(Ordering::Acquire)
    }

    /// Monotonic counter incremented on `EVENT_OBJECT_LOCATIONCHANGE` for `OBJID_CARET`.
    pub fn caret_location_seq(&self) -> u64 {
        self.caret_location_seq.load(Ordering::Acquire)
    }

    fn translate_raw_event(&mut self, raw: RawHookEvent) {
        match raw {
            RawHookEvent::AcceptTab { timestamp_ms } => {
                self.decoder.reset();
                self.after_click.forget();
                self.pending_actions
                    .push_back(EditAction::AcceptTab { timestamp_ms });
            }
            RawHookEvent::MoveSelection { up, timestamp_ms } => {
                self.decoder.reset();
                self.pending_actions
                    .push_back(EditAction::MoveSelection { up, timestamp_ms });
            }
            RawHookEvent::MousePressed { timestamp_ms } => {
                self.decoder.reset();
                self.pending_actions
                    .push_back(EditAction::NavigationOrMouseDesync { timestamp_ms });
                self.after_click.clicked();
            }
            RawHookEvent::FocusChanged { hwnd, timestamp_ms } => {
                self.decoder.reset();
                self.after_click.forget();
                self.pending_actions
                    .push_back(EditAction::FocusChanged { hwnd, timestamp_ms });
            }
            RawHookEvent::KeyDown {
                vk_code,
                scan_code,
                modifiers,
                is_injected: _,
                presses_seen,
                timestamp_ms,
            } => {
                let before = self.pending_actions.len();
                self.translate_key_down(vk_code, scan_code, &modifiers, presses_seen, timestamp_ms);
                self.resume_after_click(before);
            }
        }
    }

    /// If the letters since a click turn out to be a word of their own, the daemon gets them all at
    /// once in place of the last one. `from` is the first action of this key.
    fn resume_after_click(&mut self, from: usize) {
        for at in from..self.pending_actions.len() {
            let action = &self.pending_actions[at];
            let timestamp_ms = action.timestamp_ms();
            let Some(text) = self.after_click.follow(action).map(str::to_owned) else {
                continue;
            };
            // More keys are waiting, and the application may already show them.
            if !self.hook_thread.receiver().is_empty() {
                continue;
            }
            match self.place_of(&text) {
                // A browser may take long for its first answer only.
                Some(Place::NotYetTyped) | None => self.after_click.not_yet(),
                Some(place @ (Place::TextStart | Place::WordStart)) => {
                    self.after_click.forget();
                    let behind_text = place == Place::WordStart;
                    self.pending_actions[at] = EditAction::InsertText { text, timestamp_ms };
                    self.pending_actions.insert(at, EditAction::CaretAtWordStart { behind_text, timestamp_ms });
                    return;
                }
                Some(Place::InsideWord) => self.after_click.forget(),
            }
        }
    }

    /// Where `typed` stands. `None` if the application does not tell, or not in time.
    fn place_of(&self, typed: &str) -> Option<Place> {
        if !self.query_focus().is_ok_and(|focus| is_remembered(&focus)) {
            return None;
        }
        let chars = typed.chars().count() + 1;
        for ask in 0..ASK_TIMES {
            if ask > 0 {
                std::thread::sleep(ASK_PAUSE);
            }
            let (before, after) = self.uia_worker.read_around_caret(chars)?;
            let place = judge(&before, &after, typed);
            if place != Place::NotYetTyped {
                return Some(place);
            }
        }
        Some(Place::NotYetTyped)
    }

    fn translate_key_down(
        &mut self,
        vk_code: u32,
        scan_code: u32,
        mod_state: &ModifierState,
        presses_seen: bool,
        timestamp_ms: u64,
    ) {
        let vk = vk_code as u16;
        let mods = mod_state.to_modifiers();

        // Ignore pure modifier keys.
        if is_modifier_vk(vk) {
            return;
        }

        // Escape dismisses any active suggestion and clears dead-key state.
        if vk == VK_ESCAPE.0 && !mods.ctrl && !mods.alt && !mods.win {
            self.decoder.reset();
            self.pending_actions
                .push_back(EditAction::DismissEscape { timestamp_ms });
            return;
        }

        // Backspace / Ctrl+Backspace.
        if vk == VK_BACK.0 && !mods.alt && !mods.win {
            self.decoder.reset();
            self.pending_actions
                .push_back(backspace_action(mods.ctrl, presses_seen, timestamp_ms));
            return;
        }

        // Cursor navigation and forward delete invalidate shadow buffer synchronization.
        if is_navigation_vk(vk) {
            self.decoder.reset();
            self.pending_actions
                .push_back(EditAction::NavigationOrMouseDesync { timestamp_ms });
            return;
        }

        // Command shortcuts (Ctrl+V/X/Z/Y/A, Alt+*, Win+*) — skip AltGr which produces chars.
        if mods.win || (mods.alt && !mods.alt_gr) {
            self.decoder.reset();
            return;
        }
        if mods.ctrl && !mods.alt_gr {
            self.decoder.reset();
            // Mutating/selection shortcuts desync the shadow buffer.
            if matches!(vk, 0x41 | 0x56 | 0x58 | 0x59 | 0x5A) {
                self.pending_actions
                    .push_back(EditAction::NavigationOrMouseDesync { timestamp_ms });
            }
            return;
        }

        // Enter / Tab (when not swallowed) act as word boundaries.
        if vk == VK_RETURN.0 {
            self.decoder.reset();
            self.pending_actions.push_back(EditAction::WordBoundary {
                ch: '\n',
                timestamp_ms,
            });
            return;
        }
        if vk == VK_TAB.0 {
            self.decoder.reset();
            self.pending_actions.push_back(EditAction::WordBoundary {
                ch: '\t',
                timestamp_ms,
            });
            return;
        }

        // Space: if a dead key is pending, let the decoder flush the literal dead-key symbol.
        if vk == VK_SPACE.0 && self.decoder.pending().is_none() {
            self.pending_actions.push_back(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms,
            });
            return;
        }

        // Decode printable / Turkish Q/F dead-key / AltGr text via ToUnicodeEx(0x04).
        let fg_tid = foreground_thread_id();
        match self
            .decoder
            .decode_win32_key(vk_code, scan_code, mod_state, fg_tid)
        {
            DeadKeyOutcome::None | DeadKeyOutcome::PendingDeadKey(_) => {}
            DeadKeyOutcome::Text(text) => {
                emit_decoded_text_actions(&text, timestamp_ms, &mut self.pending_actions);
            }
        }
    }
}

/// Splits decoded UTF-8 text into [`EditAction::InsertText`] and [`EditAction::WordBoundary`]
/// actions so word-internal Turkish characters & apostrophes stay contiguous while punctuation
/// and whitespace emit explicit word boundaries.
fn emit_decoded_text_actions(
    text: &str,
    timestamp_ms: u64,
    out: &mut VecDeque<EditAction>,
) {
    let mut word_chunk = String::new();
    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_alphanumeric() || is_apostrophe(ch) {
            word_chunk.push(ch);
        } else {
            if !word_chunk.is_empty() {
                out.push_back(EditAction::InsertText {
                    text: std::mem::take(&mut word_chunk),
                    timestamp_ms,
                });
            }
            out.push_back(EditAction::WordBoundary { ch, timestamp_ms });
        }
    }
    if !word_chunk.is_empty() {
        out.push_back(EditAction::InsertText {
            text: word_chunk,
            timestamp_ms,
        });
    }
}

#[inline]
pub(crate) fn is_modifier_vk(vk: u16) -> bool {
    matches!(
        vk,
        x if x == VK_SHIFT.0
            || x == VK_LSHIFT.0
            || x == VK_RSHIFT.0
            || x == VK_CONTROL.0
            || x == VK_LCONTROL.0
            || x == VK_RCONTROL.0
            || x == VK_MENU.0
            || x == VK_LMENU.0
            || x == VK_RMENU.0
            || x == VK_LWIN.0
            || x == VK_RWIN.0
            || x == VK_CAPITAL.0
    )
}

/// Whether TR Flow keeps in mind what is typed there.
fn is_remembered(focus: &FocusState) -> bool {
    focus.focus_verified
        && focus.is_editable
        && !focus.is_password
        && !focus.is_denylisted
        && !focus.is_fullscreen_game
}

/// What `⌫` means. If a press may have been missed, the caret may be elsewhere and nothing is undone.
fn backspace_action(ctrl: bool, presses_seen: bool, timestamp_ms: u64) -> EditAction {
    if !presses_seen {
        EditAction::NavigationOrMouseDesync { timestamp_ms }
    } else if ctrl {
        EditAction::CtrlBackspace { timestamp_ms }
    } else {
        EditAction::Backspace { timestamp_ms }
    }
}

#[inline]
fn is_navigation_vk(vk: u16) -> bool {
    matches!(
        vk,
        x if x == VK_LEFT.0
            || x == VK_RIGHT.0
            || x == VK_UP.0
            || x == VK_DOWN.0
            || x == VK_HOME.0
            || x == VK_END.0
            || x == VK_PRIOR.0
            || x == VK_NEXT.0
            || x == VK_DELETE.0
    )
}

impl PlatformAdapter for WinPlatformAdapter {
    fn poll_event(&mut self) -> Option<EditAction> {
        if let Some(action) = self.pending_actions.pop_front() {
            return Some(action);
        }
        while let Ok(raw) = self.hook_thread.receiver().try_recv() {
            self.translate_raw_event(raw);
            if let Some(action) = self.pending_actions.pop_front() {
                return Some(action);
            }
        }
        None
    }

    fn recv_event_timeout(&mut self, timeout: Duration) -> Option<EditAction> {
        if let Some(action) = self.pending_actions.pop_front() {
            return Some(action);
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return self.poll_event();
            }
            match self.hook_thread.receiver().recv_timeout(remaining) {
                Ok(raw) => {
                    self.translate_raw_event(raw);
                    if let Some(action) = self.pending_actions.pop_front() {
                        return Some(action);
                    }
                }
                Err(_) => return None,
            }
        }
    }

    fn query_focus(&self) -> Result<FocusState, CoreError> {
        let focus = self.uia_worker.query_focus()?;
        self.hook_thread.set_clicks_needed(is_remembered(&focus));
        Ok(focus)
    }

    fn query_caret(&self) -> Result<CaretContext, CoreError> {
        self.uia_worker.query_caret()
    }

    fn inject_append(&mut self, text: &str) -> Result<(), CoreError> {
        inject::inject_append(text, || self.hook_thread.modifiers())
    }

    fn inject_replace(
        &mut self,
        backspaces: usize,
        replacement: &str,
        _is_electron: bool,
    ) -> Result<(), CoreError> {
        inject::inject_replace(backspaces, replacement, || self.hook_thread.modifiers())
    }

    fn set_reading_allowed(&mut self, allowed: bool) {
        self.after_click.set_allowed(allowed);
        self.hook_thread.set_reading_allowed(allowed);
    }

    /// The keyboard hook lets Backspace pass to the application.
    fn undo_key_deletes(&self) -> bool {
        true
    }

    fn is_hwkb_text_prediction_enabled(&self) -> bool {
        inject::is_hwkb_text_prediction_enabled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_text_splits_turkish_words_apostrophes_and_boundaries() {
        let mut out = VecDeque::new();
        emit_decoded_text_actions("İstanbul'da,", 42, &mut out);
        assert_eq!(
            out.into_iter().collect::<Vec<_>>(),
            vec![
                EditAction::InsertText {
                    text: "İstanbul'da".into(),
                    timestamp_ms: 42,
                },
                EditAction::WordBoundary {
                    ch: ',',
                    timestamp_ms: 42,
                },
            ]
        );
    }

    #[test]
    fn dead_key_flush_with_non_composable_char_emits_boundary_and_insert() {
        let mut out = VecDeque::new();
        emit_decoded_text_actions("^k", 99, &mut out);
        assert_eq!(
            out.into_iter().collect::<Vec<_>>(),
            vec![
                EditAction::WordBoundary {
                    ch: '^',
                    timestamp_ms: 99,
                },
                EditAction::InsertText {
                    text: "k".into(),
                    timestamp_ms: 99,
                },
            ]
        );
    }

    #[test]
    fn backspace_undoes_nothing_after_a_press_may_have_been_missed() {
        let t = 5;
        assert_eq!(backspace_action(false, true, t), EditAction::Backspace { timestamp_ms: t });
        assert_eq!(backspace_action(true, true, t), EditAction::CtrlBackspace { timestamp_ms: t });
        let unknown = EditAction::NavigationOrMouseDesync { timestamp_ms: t };
        assert_eq!(backspace_action(false, false, t), unknown);
        assert_eq!(backspace_action(true, false, t), unknown);
    }

    #[test]
    fn platform_adapter_trait_object_and_send_bounds_hold() {
        fn assert_send<T: Send>() {}
        assert_send::<WinPlatformAdapter>();
        assert_send::<MockPlatformAdapter>();
    }
}
