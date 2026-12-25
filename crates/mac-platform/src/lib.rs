//! TR Flow's connection to macOS: reads keys with an event tap, finds the caret with the
//! Accessibility API and types accepted text with keyboard events.
//!
//! All of it depends on one permission, "Accessibility" in the system settings. Without it nothing
//! here fails; it starts to work as soon as the user grants it.

#![cfg(target_os = "macos")]

pub mod ffi;
mod focus;
mod inject;
mod layout;
mod tap;
mod typed;

use std::collections::VecDeque;
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use block2::RcBlock;
use core_types::keys::{
    emit_decoded_text_actions, VK_BACK, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_INSERT,
    VK_LEFT, VK_NEXT, VK_PRIOR, VK_RETURN, VK_RIGHT, VK_SPACE, VK_TAB, VK_UP,
};
pub use core_types::keys::{monotonic_now_ms, AcceptKey, ListOpenKey, ModifierState};
use core_types::{CaretContext, CoreError, EditAction, FocusState, PlatformAdapter};
use crossbeam_channel::{bounded, Receiver};
use dispatch2::DispatchQueue;
use objc2::MainThreadMarker;
use objc2_app_kit::NSWorkspace;
use objc2_foundation::{NSDistributedNotificationCenter, NSNotification, NSString};

use focus::{FocusReader, FocusWatcher};
use tap::{KeyFilter, RawEvent, TapThread};
use typed::LastTyped;

const EVENT_CAPACITY: usize = 512;

/// Whether the user has allowed TR Flow to read and type text.
#[must_use]
pub fn accessibility_granted() -> bool {
    // SAFETY: Takes nothing and returns a flag.
    unsafe { ffi::AXIsProcessTrusted() != 0 }
}

/// Lets macOS ask the user for the permission. It does so only once; afterwards the settings page is
/// the way, see [`open_accessibility_settings`].
pub fn request_accessibility() {
    // SAFETY: Both are constants of the system.
    unsafe {
        if let Some(options) =
            ffi::Cf::dictionary(ffi::kAXTrustedCheckOptionPrompt, ffi::kCFBooleanTrue)
        {
            ffi::AXIsProcessTrustedWithOptions(options.raw());
        }
    }
}

/// Opens the page of the system settings where the permission is granted.
pub fn open_accessibility_settings() {
    let page = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
    let _ = Command::new("/usr/bin/open").arg(page).status();
}

/// The name of an installed program as the Finder shows it.
#[must_use]
pub fn program_title(bundle_id: &str) -> Option<String> {
    let url = NSWorkspace::sharedWorkspace()
        .URLForApplicationWithBundleIdentifier(&NSString::from_str(bundle_id))?;
    let file = url.lastPathComponent()?.to_string();
    Some(file.strip_suffix(".app").unwrap_or(&file).to_string())
}

/// Keeps the copy of the keyboard layout up to date.
fn follow_layout() {
    DispatchQueue::main().exec_async(|| {
        let update = || {
            if let Some(main) = MainThreadMarker::new() {
                layout::renew(main);
            }
        };
        update();
        let block = RcBlock::new(move |_: ptr::NonNull<NSNotification>| update());
        let name = NSString::from_str("com.apple.Carbon.TISNotifySelectedKeyboardInputSourceChanged");
        // SAFETY: The block takes the notification it gets; it is delivered on the main thread,
        // where the observer is added.
        let observer = unsafe {
            NSDistributedNotificationCenter::defaultCenter()
                .addObserverForName_object_queue_usingBlock(Some(&name), None, None, &block)
        };
        std::mem::forget(observer);
    });
}

/// The macOS side of TR Flow. Needs the main thread to run its event loop.
pub struct MacPlatformAdapter {
    rx: Receiver<RawEvent>,
    filter: Arc<KeyFilter>,
    reader: FocusReader,
    watcher: FocusWatcher,
    _tap: TapThread,
    decoder: layout::Decoder,
    pending: VecDeque<EditAction>,
    /// Behind a lock because the daemon asks for the caret through a shared reference.
    typed: Mutex<LastTyped>,
}

impl MacPlatformAdapter {
    pub fn new() -> Result<Self, CoreError> {
        let failed = |e: std::io::Error| CoreError::Platform(format!("thread not started: {e}"));
        let (tx, rx) = bounded(EVENT_CAPACITY);
        let filter = Arc::new(KeyFilter::new(
            tx,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU32::new(AcceptKey::default().code())),
            Arc::new(AtomicU8::new(core_types::LIST_KEYS_OFF)),
            Arc::new(AtomicU32::new(ListOpenKey::default().code())),
        ));
        follow_layout();
        let watcher = FocusWatcher::start(Arc::clone(&filter)).map_err(failed)?;
        let tap = TapThread::start(Arc::clone(&filter)).map_err(failed)?;
        Ok(Self {
            rx,
            filter,
            reader: FocusReader::new(Arc::clone(&watcher.front)),
            watcher,
            _tap: tap,
            decoder: layout::Decoder::default(),
            pending: VecDeque::new(),
            typed: Mutex::default(),
        })
    }

    /// Set while the accept key belongs to a suggestion.
    pub fn tab_swallow_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.filter.accept_ready)
    }

    /// Shared `LIST_KEYS_*` state: whether `↑`, `↓` and `Esc` belong to the list of alternatives.
    pub fn list_keys_flag(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.filter.list_keys)
    }

    pub fn set_accept_key(&self, key: AcceptKey) {
        self.filter.accept_key.store(key.code(), Ordering::Release);
    }

    pub fn set_list_open_key(&self, key: ListOpenKey) {
        self.filter.list_open_key.store(key.code(), Ordering::Release);
    }

    fn typed(&self) -> std::sync::MutexGuard<'_, LastTyped> {
        self.typed.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Hands out the next action, which only now counts as done to the text.
    fn next_pending(&mut self) -> Option<EditAction> {
        let action = self.pending.pop_front()?;
        self.typed().follow(&action);
        Some(action)
    }

    fn translate(&mut self, event: RawEvent) {
        let action = match event {
            RawEvent::Key { code, vk, held, at } => {
                translate_key(&mut self.decoder, code, vk, &held, at, &mut self.pending);
                return;
            }
            RawEvent::Accept { at } => EditAction::AcceptTab { timestamp_ms: at },
            RawEvent::MoveSelection { up, at } => EditAction::MoveSelection { up, timestamp_ms: at },
            RawEvent::MouseDown { at } => EditAction::NavigationOrMouseDesync { timestamp_ms: at },
            RawEvent::FocusChanged { window, at } => {
                EditAction::FocusChanged { hwnd: window, timestamp_ms: at }
            }
        };
        self.decoder.reset();
        self.pending.push_back(action);
    }
}

/// Turns a key press into what it does to the text.
fn translate_key(
    decoder: &mut layout::Decoder,
    code: u16,
    vk: u16,
    held: &ModifierState,
    timestamp_ms: u64,
    out: &mut VecDeque<EditAction>,
) {
    let mods = held.to_modifiers();
    let desync = EditAction::NavigationOrMouseDesync { timestamp_ms };
    let boundary = |ch| EditAction::WordBoundary { ch, timestamp_ms };
    let action = match vk {
        VK_ESCAPE if !mods.ctrl && !mods.alt && !mods.win => {
            EditAction::DismissEscape { timestamp_ms }
        }
        // ⌘⌫ deletes the line, ⌥⌫ the word.
        VK_BACK if mods.win || mods.ctrl => desync,
        VK_BACK if mods.alt => EditAction::CtrlBackspace { timestamp_ms },
        VK_BACK => EditAction::Backspace { timestamp_ms },
        VK_LEFT | VK_RIGHT | VK_UP | VK_DOWN | VK_HOME | VK_END | VK_PRIOR | VK_NEXT | VK_DELETE => {
            desync
        }
        _ if mods.win => {
            // Paste, cut, undo and select all change the text or the selection; the rest does not.
            decoder.reset();
            if u8::try_from(vk).is_ok_and(|v| b"AVXYZ".contains(&v)) {
                out.push_back(desync);
            }
            return;
        }
        // ⌃A, ⌃E, ⌃K and others move and delete like in Emacs.
        _ if mods.ctrl => desync,
        VK_RETURN => boundary('\n'),
        VK_TAB => boundary('\t'),
        VK_SPACE if !decoder.is_pending() => boundary(' '),
        // Function keys type nothing.
        VK_INSERT | 0x70..=0x87 => return,
        _ => {
            let Some(layout) = layout::current() else { return };
            let text = decoder.decode(&layout, code, held);
            emit_decoded_text_actions(&text, timestamp_ms, out);
            return;
        }
    };
    decoder.reset();
    out.push_back(action);
}

impl PlatformAdapter for MacPlatformAdapter {
    fn poll_event(&mut self) -> Option<EditAction> {
        while self.pending.is_empty() {
            let event = self.rx.try_recv().ok()?;
            self.translate(event);
        }
        self.next_pending()
    }

    fn recv_event_timeout(&mut self, timeout: Duration) -> Option<EditAction> {
        let deadline = Instant::now() + timeout;
        while self.pending.is_empty() {
            let event = self.rx.recv_deadline(deadline).ok()?;
            self.translate(event);
        }
        self.next_pending()
    }

    fn query_focus(&self) -> Result<FocusState, CoreError> {
        let focus = self.reader.focus();
        if !focus.focus_verified {
            self.typed().forget();
        }
        Ok(focus)
    }

    fn query_caret(&self) -> Result<CaretContext, CoreError> {
        Ok(self.reader.caret(&mut self.typed()))
    }

    fn inject_append(&mut self, text: &str) -> Result<(), CoreError> {
        self.inject_replace(0, text, false)
    }

    fn inject_replace(
        &mut self,
        backspaces: usize,
        replacement: &str,
        _is_electron: bool,
    ) -> Result<(), CoreError> {
        inject::inject_replace(backspaces, replacement, || self.watcher.front.target())?;
        self.typed().replace(backspaces, replacement);
        Ok(())
    }

    /// The event tap lets Backspace pass to the application.
    fn undo_key_deletes(&self) -> bool {
        true
    }

    fn is_hwkb_text_prediction_enabled(&self) -> bool {
        false
    }
}

/// Tests run on threads of their own while the main thread waits for them, so nothing sent to the
/// main queue would ever run. The input source functions only insist on that queue in programs with
/// an event loop; here they are called one at a time.
#[cfg(test)]
fn on_main_for_tests<T>(work: impl FnOnce() -> T) -> T {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    work()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actions(vk: u16, held: ModifierState) -> Vec<EditAction> {
        let mut out = VecDeque::new();
        translate_key(&mut layout::Decoder::default(), 0, vk, &held, 7, &mut out);
        out.into()
    }

    #[test]
    fn deleting_and_moving_follow_the_habits_of_the_mac() {
        let none = ModifierState::default();
        let option = ModifierState { lalt: true, ..none };
        let command = ModifierState { lwin: true, ..none };
        let control = ModifierState { lctrl: true, ..none };
        let desync = vec![EditAction::NavigationOrMouseDesync { timestamp_ms: 7 }];
        assert_eq!(actions(VK_BACK, none), [EditAction::Backspace { timestamp_ms: 7 }]);
        assert_eq!(actions(VK_BACK, option), [EditAction::CtrlBackspace { timestamp_ms: 7 }]);
        assert_eq!(actions(VK_BACK, command), desync);
        assert_eq!(actions(VK_LEFT, none), desync);
        assert_eq!(actions(u16::from(b'V'), command), desync);
        assert_eq!(actions(u16::from(b'C'), command), []);
        assert_eq!(actions(u16::from(b'E'), control), desync);
        assert_eq!(actions(0x77, none), []);
        let enter = EditAction::WordBoundary { ch: '\n', timestamp_ms: 7 };
        assert_eq!(actions(VK_RETURN, none), [enter]);
    }
}
