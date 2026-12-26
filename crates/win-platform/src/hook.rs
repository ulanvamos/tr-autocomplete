//! Lock-free `WH_KEYBOARD_LL` keyboard hook, `SetWinEventHook` focus/menu/caret listener,
//! and hidden top-level message window handling `WM_POWERBROADCAST` & `WTS_SESSION_UNLOCK`.
//!
//! **Hook safety (`LowLevelHooksTimeout`)**:
//! Inside `low_level_keyboard_proc` we perform ZERO UIA calls, ZERO disk I/O, ZERO blocking
//! mutexes, ZERO NLP, and ZERO heap allocations: only O(1) atomic checks + non-blocking
//! `crossbeam_channel::Sender::try_send` (<0.01ms), and taking waiting mouse input out of this
//! thread's own queue, so that a click is handled before the key that follows it.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use core_types::CoreError;
use crossbeam_channel::{bounded, Receiver, Sender};
use tracing::{debug, error, info, warn};
use windows::core::w;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::RemoteDesktop::{
    WTSRegisterSessionNotification, WTSUnRegisterSessionNotification, NOTIFY_FOR_THIS_SESSION,
};
use windows::Win32::System::Threading::INFINITE;
use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, VK_CAPITAL, VK_DOWN, VK_END, VK_ESCAPE, VK_INSERT, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_NEXT, VK_PRIOR,
    VK_RCONTROL, VK_RETURN, VK_RIGHT, VK_RMENU, VK_RSHIFT, VK_RWIN, VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    MsgWaitForMultipleObjectsEx, PeekMessageW, PostMessageW, PostQuitMessage, RegisterClassW,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, UnregisterClassW, EVENT_OBJECT_FOCUS,
    EVENT_OBJECT_LOCATIONCHANGE, EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_MENUPOPUPEND,
    EVENT_SYSTEM_MENUPOPUPSTART, HHOOK, KBDLLHOOKSTRUCT, LLKHF_INJECTED, MSG, MWMO_INPUTAVAILABLE,
    OBJID_CARET, PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND, PM_REMOVE, QS_ALLINPUT, QS_RAWINPUT,
    QUEUE_STATUS_FLAGS, WH_KEYBOARD_LL, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WM_APP,
    WM_DESTROY, WM_INPUT, WM_KEYDOWN, WM_KEYUP, WM_POWERBROADCAST, WM_QUIT, WM_SYSKEYDOWN,
    WM_SYSKEYUP, WM_WTSSESSION_CHANGE, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
    WTS_SESSION_UNLOCK,
};

use core_types::{Modifiers, LIST_KEYS_OFF, LIST_KEYS_OPEN, LIST_KEYS_READY};

use crate::dead_key::ModifierState;
use crate::inject::OUR_MAGIC_TAG;
use crate::uia::FocusNotifier;
use crate::clicks::{self, ClickWatch};

/// Custom window message sent on `Drop` to terminate the hook thread's Win32 message loop.
const WM_APP_SHUTDOWN: u32 = WM_APP + 1;
/// Sent when it became known whether what is typed in the window in front is remembered.
const WM_APP_CLICKS_NEEDED: u32 = WM_APP + 2;

// Modifier bit positions stored in a single lock-free AtomicU16.
const MOD_LSHIFT: u16 = 1 << 0;
const MOD_RSHIFT: u16 = 1 << 1;
const MOD_LCTRL: u16 = 1 << 2;
const MOD_RCTRL: u16 = 1 << 3;
const MOD_LALT: u16 = 1 << 4;
const MOD_RALT: u16 = 1 << 5;
const MOD_LWIN: u16 = 1 << 6;
const MOD_RWIN: u16 = 1 << 7;
const MOD_CAPSLOCK_ON: u16 = 1 << 8;
const MOD_CAPSLOCK_DOWN: u16 = 1 << 9;

/// Pause between two looks at a moving mouse. A press hides the suggestion at most this much later.
const MOUSE_REST_MS: u32 = 50;

/// Capacity of the bounded lock-free event channel between the hook thread and daemon.
const HOOK_CHANNEL_CAPACITY: usize = 512;

/// Single shared monotonic clock epoch used by both Win32 hook callbacks and the daemon tick loop.
static HOOK_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns monotonic milliseconds elapsed since the shared process-wide hook epoch.
///
/// Using this single clock for all `RawHookEvent` timestamps and `DaemonController::tick(now_ms)`
/// eliminates both the `GetTickCount()` epoch mismatch and 49.7-day 32-bit wraparound.
#[inline]
pub fn monotonic_now_ms() -> u64 {
    HOOK_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A key the user chose, alone or with one modifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCombo {
    vk: u8,
    ctrl: bool,
    shift: bool,
}

/// Configurable keyboard shortcut used to accept an active autocomplete suggestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcceptKey {
    /// Unmodified Right Arrow (`VK_RIGHT`) — non-conflicting default.
    #[default]
    Right,
    /// `Ctrl+Space` (`VK_SPACE` with `Ctrl` and no `Shift`/`Alt`/`AltGr`/`Win`).
    CtrlSpace,
    /// Unmodified `Tab` (`VK_TAB`).
    Tab,
    /// Either unmodified `Tab` (`VK_TAB`) or unmodified Right Arrow (`VK_RIGHT`).
    TabOrRight,
    /// Any other key, checked by [`AcceptKey::custom`].
    Custom(KeyCombo),
}

const CUSTOM_KEY: u32 = 1 << 10;
const CUSTOM_CTRL: u32 = 1 << 9;
const CUSTOM_SHIFT: u32 = 1 << 8;

impl AcceptKey {
    /// The accept key for a key press, or `None` if that key is needed for something else: typing,
    /// moving in the list of alternatives, or editing shortcuts such as `Ctrl+V`. `Alt` is left out
    /// because applications open their menu when it is released, and two modifiers together because
    /// Windows can switch the keyboard layout on them.
    #[must_use]
    pub fn custom(vk: u8, ctrl: bool, shift: bool) -> Option<Self> {
        let vk16 = u16::from(vk);
        match (vk16, ctrl, shift) {
            (v, false, false) if v == VK_RIGHT.0 => return Some(Self::Right),
            (v, false, false) if v == VK_TAB.0 => return Some(Self::Tab),
            (v, true, false) if v == VK_SPACE.0 => return Some(Self::CtrlSpace),
            _ => {}
        }
        let allowed = match vk16 {
            // F1 to F24.
            0x70..=0x87 => true,
            v if [VK_RIGHT, VK_END, VK_INSERT, VK_PRIOR, VK_NEXT].iter().any(|k| k.0 == v) => true,
            v if v == VK_TAB.0 => !ctrl,
            v if v == VK_SPACE.0 || v == VK_RETURN.0 => ctrl || shift,
            0x30..=0x39 => ctrl,
            0x41..=0x5A => ctrl && !b"ACVXYZ".contains(&vk),
            _ => false,
        };
        (allowed && !(ctrl && shift)).then_some(Self::Custom(KeyCombo { vk, ctrl, shift }))
    }

    /// Packs the key into a number for the atomic the hook reads.
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Right => 0,
            Self::CtrlSpace => 1,
            Self::Tab => 2,
            Self::TabOrRight => 3,
            Self::Custom(k) => {
                let flag = |on: bool, bit: u32| if on { bit } else { 0 };
                CUSTOM_KEY | flag(k.ctrl, CUSTOM_CTRL) | flag(k.shift, CUSTOM_SHIFT) | u32::from(k.vk)
            }
        }
    }

    /// Reads a number from [`Self::code`], defaulting to [`AcceptKey::Right`].
    #[inline]
    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        match code {
            1 => Self::CtrlSpace,
            2 => Self::Tab,
            3 => Self::TabOrRight,
            c if c & CUSTOM_KEY != 0 => Self::Custom(KeyCombo {
                vk: (c & 0xFF) as u8,
                ctrl: c & CUSTOM_CTRL != 0,
                shift: c & CUSTOM_SHIFT != 0,
            }),
            _ => Self::Right,
        }
    }

    /// Name in the settings file and the panel: a preset, or e.g. `ctrl+66` with the key's number.
    #[must_use]
    pub fn id(self) -> String {
        match self {
            Self::Right => "right".into(),
            Self::CtrlSpace => "ctrl-space".into(),
            Self::Tab => "tab".into(),
            Self::TabOrRight => "tab-or-right".into(),
            Self::Custom(k) => {
                let modifier = if k.ctrl { "ctrl+" } else if k.shift { "shift+" } else { "" };
                format!("{modifier}{}", k.vk)
            }
        }
    }

    /// Reads a name from [`Self::id`].
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "right" => Some(Self::Right),
            "ctrl-space" => Some(Self::CtrlSpace),
            "tab" => Some(Self::Tab),
            "tab-or-right" => Some(Self::TabOrRight),
            _ => {
                let (key, ctrl) = id.strip_prefix("ctrl+").map_or((id, false), |k| (k, true));
                let (key, shift) = key.strip_prefix("shift+").map_or((key, false), |k| (k, true));
                Self::custom(key.parse().ok()?, ctrl, shift)
            }
        }
    }

    /// Short keycap label displayed wherever the key is shown.
    #[must_use]
    pub fn badge_label(self) -> String {
        match self {
            Self::Right => "→".into(),
            Self::CtrlSpace => "Ctrl + Boşluk".into(),
            Self::Tab => "Tab ⇥".into(),
            Self::TabOrRight => "Tab / →".into(),
            Self::Custom(k) => {
                let key = match u16::from(k.vk) {
                    v if v == VK_RIGHT.0 => "→".to_string(),
                    v if v == VK_TAB.0 => "Tab ⇥".to_string(),
                    v if v == VK_SPACE.0 => "Boşluk".to_string(),
                    v if v == VK_RETURN.0 => "Enter".to_string(),
                    v if v == VK_END.0 => "End".to_string(),
                    v if v == VK_INSERT.0 => "Insert".to_string(),
                    v if v == VK_PRIOR.0 => "Page Up".to_string(),
                    v if v == VK_NEXT.0 => "Page Down".to_string(),
                    v @ 0x70..=0x87 => format!("F{}", v - 0x6F),
                    _ => char::from(k.vk).to_string(),
                };
                let modifier = if k.ctrl { "Ctrl + " } else if k.shift { "Shift + " } else { "" };
                format!("{modifier}{key}")
            }
        }
    }

    /// Human-readable Turkish label displayed in the System Tray menu and status summary.
    #[must_use]
    pub fn display_name_tr(self) -> String {
        match self {
            Self::Right => "Sağ Ok (→)".into(),
            Self::Tab => "Tab".into(),
            Self::TabOrRight => "Tab veya →".into(),
            Self::CtrlSpace | Self::Custom(_) => self.badge_label(),
        }
    }

    /// Advances to the next accept-key preset (for live System Tray cycling).
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Right => Self::CtrlSpace,
            Self::CtrlSpace => Self::Tab,
            Self::Tab => Self::TabOrRight,
            Self::TabOrRight | Self::Custom(_) => Self::Right,
        }
    }
}

/// The key that opens the list of alternatives and goes up in it. While the list is open the arrows
/// work too, whichever key opened it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ListOpenKey {
    /// Unmodified `↑`.
    #[default]
    Up,
    /// Any key that could also accept a suggestion.
    Other(AcceptKey),
}

impl ListOpenKey {
    const UP: u32 = u32::MAX;

    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Up => Self::UP,
            Self::Other(key) => key.code(),
        }
    }

    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        if code == Self::UP { Self::Up } else { Self::Other(AcceptKey::from_code(code)) }
    }

    #[must_use]
    pub fn id(self) -> String {
        match self {
            Self::Up => "up".into(),
            Self::Other(key) => key.id(),
        }
    }

    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "up" => Some(Self::Up),
            // Two keys at once are only offered for accepting.
            "tab-or-right" => None,
            _ => AcceptKey::from_id(id).map(Self::Other),
        }
    }

    #[must_use]
    pub fn badge_label(self) -> String {
        match self {
            Self::Up => "↑".into(),
            Self::Other(key) => key.badge_label(),
        }
    }

    /// Whether `accept` is or includes the same key, so that one of the two would never work.
    #[must_use]
    pub fn clashes_with(self, accept: AcceptKey) -> bool {
        match self {
            Self::Up => false,
            Self::Other(key) => {
                key == accept
                    || (accept == AcceptKey::TabOrRight
                        && matches!(key, AcceptKey::Tab | AcceptKey::Right))
            }
        }
    }

    fn matches(self, vk_code: u32, modifiers: &ModifierState) -> bool {
        match self {
            Self::Up => vk_code == u32::from(VK_UP.0) && modifiers.to_modifiers() == Modifiers::default(),
            Self::Other(key) => should_swallow_accept(vk_code, true, modifiers, true, key),
        }
    }
}

/// Pure keyboard-event metadata used for unit-testing hook filtering decisions without
/// installing a live Windows hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawKeyInput {
    pub vk_code: u32,
    pub scan_code: u32,
    pub flags: u32,
    pub dw_extra_info: usize,
    pub is_key_down: bool,
    pub timestamp_ms: u64,
}

impl RawKeyInput {
    /// Returns `true` if Windows flagged this event with `LLKHF_INJECTED`.
    #[inline]
    pub const fn is_injected(&self) -> bool {
        (self.flags & LLKHF_INJECTED.0) != 0
    }
}

/// Core filtering predicate used inside `WH_KEYBOARD_LL`.
///
/// Filters **ONLY** events whose `dwExtraInfo == OUR_MAGIC_TAG`. External injected events
/// (`LLKHF_INJECTED` with any other `dwExtraInfo`, such as PowerToys, AutoHotkey, or Kanata)
/// are intentionally NOT ignored!
#[inline]
pub const fn should_ignore_keyboard_event(dw_extra_info: usize, _flags: u32) -> bool {
    dw_extra_info == OUR_MAGIC_TAG
}

/// Pure decision predicate for swallowing the configured accept shortcut inside `WH_KEYBOARD_LL`.
#[inline]
pub fn should_swallow_accept(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    swallow_ready: bool,
    accept_key: AcceptKey,
) -> bool {
    if !swallow_ready || !is_key_down {
        return false;
    }
    let mods = modifiers.to_modifiers();
    let unmodified = !mods.shift && !mods.ctrl && !mods.alt && !mods.alt_gr && !mods.win;

    match accept_key {
        AcceptKey::Right => unmodified && vk_code == u32::from(VK_RIGHT.0),
        AcceptKey::Tab => unmodified && vk_code == u32::from(VK_TAB.0),
        AcceptKey::TabOrRight => {
            unmodified && (vk_code == u32::from(VK_TAB.0) || vk_code == u32::from(VK_RIGHT.0))
        }
        AcceptKey::CtrlSpace => {
            vk_code == u32::from(VK_SPACE.0)
                && mods.ctrl
                && !mods.shift
                && !mods.alt
                && !mods.alt_gr
                && !mods.win
        }
        AcceptKey::Custom(k) => {
            vk_code == u32::from(k.vk)
                && mods.ctrl == k.ctrl
                && mods.shift == k.shift
                && !mods.alt
                && !mods.alt_gr
                && !mods.win
        }
    }
}

/// A key that belongs to the list of alternatives instead of the application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListKey {
    Up = 1,
    Down = 2,
    Escape = 4,
}

impl ListKey {
    const fn from_vk(vk_code: u32) -> Option<Self> {
        match vk_code {
            v if v == VK_UP.0 as u32 => Some(Self::Up),
            v if v == VK_DOWN.0 as u32 => Some(Self::Down),
            v if v == VK_ESCAPE.0 as u32 => Some(Self::Escape),
            _ => None,
        }
    }
}

/// The list key to swallow for this key press, given the shared `LIST_KEYS_*` state.
#[inline]
pub fn list_key(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    state: u8,
    open_key: ListOpenKey,
) -> Option<ListKey> {
    if !is_key_down || !matches!(state, LIST_KEYS_READY | LIST_KEYS_OPEN) {
        return None;
    }
    if open_key.matches(vk_code, modifiers) {
        return Some(ListKey::Up);
    }
    if state != LIST_KEYS_OPEN || modifiers.to_modifiers() != Modifiers::default() {
        return None;
    }
    ListKey::from_vk(vk_code)
}

/// Whether to swallow this key-up because its key-down was swallowed. `swallowed` holds one bit per
/// [`ListKey`], since two of them can be held at once.
#[inline]
pub fn consume_swallowed_list_keyup(swallowed: &AtomicU8, vk_code: u32) -> bool {
    ListKey::from_vk(vk_code)
        .is_some_and(|k| swallowed.fetch_and(!(k as u8), Ordering::AcqRel) & k as u8 != 0)
}

/// Backward-compatible wrapper checking whether unmodified `VK_TAB` should be swallowed.
#[inline]
pub fn should_swallow_tab(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    tab_swallow_ready: bool,
) -> bool {
    should_swallow_accept(
        vk_code,
        is_key_down,
        modifiers,
        tab_swallow_ready,
        AcceptKey::Tab,
    )
}

/// Checks if a `WM_KEYUP` / `WM_SYSKEYUP` matches a previously swallowed accept key's `vkCode`.
///
/// When it matches, atomically clears `swallowed_accept_vk` back to `0` and returns `true` so
/// `low_level_keyboard_proc` swallows the matching keyup and prevents orphan `WM_KEYUP` leaks.
#[inline]
pub fn consume_swallowed_accept_keyup(
    swallowed_accept_vk: &AtomicU32,
    vk_code: u32,
    is_key_up: bool,
) -> bool {
    if !is_key_up || vk_code == 0 {
        return false;
    }
    swallowed_accept_vk
        .compare_exchange(vk_code, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

/// Raw low-overhead event emitted by the hook thread for downstream decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawHookEvent {
    KeyDown {
        vk_code: u32,
        scan_code: u32,
        modifiers: ModifierState,
        is_injected: bool,
        /// `false` if a mouse press before this key may have been missed.
        presses_seen: bool,
        timestamp_ms: u64,
    },
    MousePressed {
        timestamp_ms: u64,
    },
    AcceptTab {
        timestamp_ms: u64,
    },
    MoveSelection {
        up: bool,
        timestamp_ms: u64,
    },
    FocusChanged {
        hwnd: isize,
        timestamp_ms: u64,
    },
}

/// Shared lock-free hook context accessed by the `WH_KEYBOARD_LL` and `SetWinEventHook` callbacks.
struct HookSharedState {
    tx: Sender<RawHookEvent>,
    tab_swallow_ready: Arc<AtomicBool>,
    accept_key_mode: Arc<AtomicU32>,
    swallowed_accept_vk: AtomicU32,
    /// `LIST_KEYS_*`: whether the arrows and `Esc` belong to the list of alternatives.
    list_keys: Arc<AtomicU8>,
    swallowed_list_keys: AtomicU8,
    /// [`ListOpenKey::code`] of the key that opens the list.
    list_open_key: Arc<AtomicU32>,
    /// That key while it is held, if it is not an arrow.
    swallowed_open_vk: AtomicU32,
    is_menu_open: Arc<AtomicBool>,
    caret_location_seq: Arc<AtomicU64>,
    modifier_bits: AtomicU16,
    focus_notifier: FocusNotifier,
    clicks: ClickWatch,
    /// The window of the hook thread, where Windows reports the mouse.
    window: AtomicPtr<c_void>,
}

impl HookSharedState {
    /// Handles a mouse press that came just before this key, and listens from a key that types on.
    /// Returns `false` if a press may have been missed.
    fn watch_clicks(&self, key_types: bool) -> bool {
        if self.clicks.is_on() {
            self.take_mouse_input();
        }
        !key_types || self.clicks.key(|| clicks::listen(HWND(self.window.load(Ordering::Acquire))))
    }

    /// Returns whether the mouse did anything.
    fn take_mouse_input(&self) -> bool {
        let waiting = clicks::take_waiting();
        if waiting == Some(true) {
            self.mouse_pressed();
        }
        waiting.is_some()
    }

    /// The caret may be anywhere now, unless the press was meant for TR Flow itself.
    fn mouse_pressed(&self) {
        if clicks::pointer_is_on_own_window() {
            return;
        }
        self.clicks.stop(clicks::unlisten);
        self.tab_swallow_ready.store(false, Ordering::Release);
        self.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
        let _ = self.tx.try_send(RawHookEvent::MousePressed { timestamp_ms: monotonic_now_ms() });
    }

    fn update_modifier_bits(&self, vk_code: u32, is_key_down: bool) -> ModifierState {
        let vk = vk_code as u16;
        if vk == VK_CAPITAL.0 {
            let mut current = self.modifier_bits.load(Ordering::Relaxed);
            loop {
                let next = if is_key_down {
                    if (current & MOD_CAPSLOCK_DOWN) == 0 {
                        (current | MOD_CAPSLOCK_DOWN) ^ MOD_CAPSLOCK_ON
                    } else {
                        current
                    }
                } else {
                    current & !MOD_CAPSLOCK_DOWN
                };
                match self.modifier_bits.compare_exchange_weak(
                    current,
                    next,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return decode_modifier_bits(next),
                    Err(actual) => current = actual,
                }
            }
        }

        let bit = match vk {
            x if x == VK_LSHIFT.0 => MOD_LSHIFT,
            x if x == VK_RSHIFT.0 => MOD_RSHIFT,
            x if x == VK_LCONTROL.0 => MOD_LCTRL,
            x if x == VK_RCONTROL.0 => MOD_RCTRL,
            x if x == VK_LMENU.0 => MOD_LALT,
            x if x == VK_RMENU.0 => MOD_RALT,
            x if x == VK_LWIN.0 => MOD_LWIN,
            x if x == VK_RWIN.0 => MOD_RWIN,
            _ => 0,
        };

        let bits = if bit != 0 {
            if is_key_down {
                self.modifier_bits.fetch_or(bit, Ordering::AcqRel) | bit
            } else {
                self.modifier_bits.fetch_and(!bit, Ordering::AcqRel) & !bit
            }
        } else {
            self.modifier_bits.load(Ordering::Acquire)
        };

        decode_modifier_bits(bits)
    }
}

#[inline]
fn decode_modifier_bits(bits: u16) -> ModifierState {
    ModifierState {
        lshift: (bits & MOD_LSHIFT) != 0,
        rshift: (bits & MOD_RSHIFT) != 0,
        lctrl: (bits & MOD_LCTRL) != 0,
        rctrl: (bits & MOD_RCTRL) != 0,
        lalt: (bits & MOD_LALT) != 0,
        ralt: (bits & MOD_RALT) != 0,
        lwin: (bits & MOD_LWIN) != 0,
        rwin: (bits & MOD_RWIN) != 0,
        caps_lock: (bits & MOD_CAPSLOCK_ON) != 0,
    }
}

/// Global lock-free pointer to the active [`HookSharedState`] (valid only while the hook
/// thread is running; cleared before `Arc` drop).
static ACTIVE_HOOK_STATE: AtomicPtr<HookSharedState> = AtomicPtr::new(ptr::null_mut());

/// Thread-local active Win32 hook handles owned strictly by the hook message-loop thread,
/// allowing `WM_POWERBROADCAST` / `WTS_SESSION_UNLOCK` in `wnd_proc` to reinstall them cleanly.
struct InstalledHooks {
    kbd_hook: HHOOK,
    win_event_hooks: Vec<HWINEVENTHOOK>,
}

impl InstalledHooks {
    fn new() -> Self {
        Self {
            kbd_hook: HHOOK::default(),
            win_event_hooks: Vec::new(),
        }
    }

    fn install_all(&mut self) -> Result<(), CoreError> {
        self.uninstall_all();

        let hinstance = unsafe { GetModuleHandleW(None).unwrap_or_default() };
        let kbd_hook = unsafe {
            SetWindowsHookExW(
                WH_KEYBOARD_LL,
                Some(low_level_keyboard_proc),
                HINSTANCE(hinstance.0),
                0,
            )
        }
        .map_err(|e| CoreError::Platform(format!("SetWindowsHookExW(WH_KEYBOARD_LL) failed: {e}")))?;
        self.kbd_hook = kbd_hook;

        let events = [
            EVENT_SYSTEM_FOREGROUND,
            EVENT_OBJECT_FOCUS,
            EVENT_OBJECT_LOCATIONCHANGE,
            EVENT_SYSTEM_MENUPOPUPSTART,
            EVENT_SYSTEM_MENUPOPUPEND,
        ];

        for ev in events {
            let hook = unsafe {
                SetWinEventHook(
                    ev,
                    ev,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                )
            };
            if !hook.is_invalid() {
                self.win_event_hooks.push(hook);
            } else {
                warn!(event = ev, "SetWinEventHook returned invalid handle");
            }
        }

        info!(
            win_event_count = self.win_event_hooks.len(),
            "installed WH_KEYBOARD_LL and SetWinEventHook hooks"
        );
        Ok(())
    }

    fn uninstall_all(&mut self) {
        if !self.kbd_hook.is_invalid() {
            let _ = unsafe { UnhookWindowsHookEx(self.kbd_hook) };
            self.kbd_hook = HHOOK::default();
        }
        for hook in self.win_event_hooks.drain(..) {
            if !hook.is_invalid() {
                let _ = unsafe { UnhookWinEvent(hook) };
            }
        }
    }
}

thread_local! {
    static THREAD_HOOKS: RefCell<InstalledHooks> = RefCell::new(InstalledHooks::new());
}

/// Manages the dedicated Win32 hook + event message-loop thread.
pub struct HookThread {
    shared: Arc<HookSharedState>,
    rx: Receiver<RawHookEvent>,
    hwnd: AtomicPtr<c_void>,
    handle: Option<JoinHandle<()>>,
}

impl HookThread {
    /// Starts the dedicated Win32 message-loop thread, creates the hidden power/session
    /// window, and installs `WH_KEYBOARD_LL` + `SetWinEventHook`.
    pub fn start(
        tab_swallow_ready: Arc<AtomicBool>,
        accept_key_mode: Arc<AtomicU32>,
        list_keys: Arc<AtomicU8>,
        list_open_key: Arc<AtomicU32>,
        is_menu_open: Arc<AtomicBool>,
        caret_location_seq: Arc<AtomicU64>,
        focus_notifier: FocusNotifier,
    ) -> Result<Self, CoreError> {
        // Pre-initialize the shared monotonic clock epoch off the hot hook path.
        let _ = monotonic_now_ms();

        let (tx, rx) = bounded::<RawHookEvent>(HOOK_CHANNEL_CAPACITY);
        let (ready_tx, ready_rx) = bounded::<Result<isize, CoreError>>(1);

        let initial_caps = unsafe { (GetKeyState(i32::from(VK_CAPITAL.0)) & 1) != 0 };
        let initial_bits = if initial_caps { MOD_CAPSLOCK_ON } else { 0 };

        let shared = Arc::new(HookSharedState {
            tx,
            tab_swallow_ready,
            accept_key_mode,
            swallowed_accept_vk: AtomicU32::new(0),
            list_keys,
            swallowed_list_keys: AtomicU8::new(0),
            list_open_key,
            swallowed_open_vk: AtomicU32::new(0),
            is_menu_open,
            caret_location_seq,
            modifier_bits: AtomicU16::new(initial_bits),
            focus_notifier,
            clicks: ClickWatch::default(),
            window: AtomicPtr::new(ptr::null_mut()),
        });

        let for_thread = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("win-platform-hook".into())
            .spawn(move || {
                hook_thread_main(for_thread, ready_tx);
            })
            .map_err(|e| CoreError::Platform(format!("failed to spawn hook thread: {e}")))?;

        let hwnd_raw = ready_rx
            .recv()
            .map_err(|_| CoreError::Platform("hook thread exited before initialization".into()))??;

        Ok(Self {
            shared,
            rx,
            hwnd: AtomicPtr::new(hwnd_raw as *mut c_void),
            handle: Some(handle),
        })
    }

    /// The modifier keys held right now, and Caps Lock.
    pub fn modifiers(&self) -> ModifierState {
        decode_modifier_bits(self.shared.modifier_bits.load(Ordering::Acquire))
    }

    /// Tells whether what is typed in the window in front is remembered. Only then do mouse presses
    /// matter.
    pub fn set_clicks_needed(&self, needed: bool) {
        if self.shared.clicks.set_needed(needed) {
            self.clicks_needed_changed();
        }
    }

    /// Mouse presses are not listened to at all while TR Flow is paused or switched off.
    pub fn set_reading_allowed(&self, allowed: bool) {
        if self.shared.clicks.set_allowed(allowed) {
            self.clicks_needed_changed();
        }
    }

    fn clicks_needed_changed(&self) {
        let window = HWND(self.hwnd.load(Ordering::Acquire));
        let _ = unsafe { PostMessageW(window, WM_APP_CLICKS_NEEDED, WPARAM(0), LPARAM(0)) };
    }

    /// Returns a reference to the bounded receiver of raw hook events.
    pub fn receiver(&self) -> &Receiver<RawHookEvent> {
        &self.rx
    }
}

impl Drop for HookThread {
    fn drop(&mut self) {
        let raw = self.hwnd.swap(ptr::null_mut(), Ordering::AcqRel);
        if !raw.is_null() {
            let _ = unsafe { PostMessageW(HWND(raw), WM_APP_SHUTDOWN, WPARAM(0), LPARAM(0)) };
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn hook_thread_main(shared: Arc<HookSharedState>, ready_tx: Sender<Result<isize, CoreError>>) {
    let shared_ptr = Arc::as_ptr(&shared) as *mut HookSharedState;
    ACTIVE_HOOK_STATE.store(shared_ptr, Ordering::Release);

    let hinstance = unsafe { GetModuleHandleW(None).unwrap_or_default() };
    let class_name = w!("TrAutocompleteHookWindow");

    let wc = WNDCLASSW {
        lpfnWndProc: Some(hook_wnd_proc),
        hInstance: HINSTANCE(hinstance.0),
        lpszClassName: class_name,
        ..Default::default()
    };
    let _atom = unsafe { RegisterClassW(&wc) };

    // Hidden top-level (NOT HWND_MESSAGE!) zero-size window so Windows delivers both
    // `WM_POWERBROADCAST` (sleep/resume) and `WM_WTSSESSION_CHANGE` (RDP/session unlock).
    let hwnd = match unsafe {
        CreateWindowExW(
            WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            class_name,
            w!("tr-autocomplete-hook"),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            HINSTANCE(hinstance.0),
            None,
        )
    } {
        Ok(h) => h,
        Err(e) => {
            ACTIVE_HOOK_STATE.store(ptr::null_mut(), Ordering::Release);
            let _ = ready_tx.send(Err(CoreError::Platform(format!(
                "CreateWindowExW for hidden hook window failed: {e}"
            ))));
            return;
        }
    };

    shared.window.store(hwnd.0, Ordering::Release);

    let wts_registered = unsafe { WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION) }.is_ok();
    if !wts_registered {
        warn!("WTSRegisterSessionNotification failed; RDP unlock re-hook unavailable");
    }

    let install_res = THREAD_HOOKS.with(|hooks| hooks.borrow_mut().install_all());
    if let Err(err) = install_res {
        if wts_registered {
            let _ = unsafe { WTSUnRegisterSessionNotification(hwnd) };
        }
        let _ = unsafe { DestroyWindow(hwnd) };
        let _ = unsafe { UnregisterClassW(class_name, HINSTANCE(hinstance.0)) };
        ACTIVE_HOOK_STATE.store(ptr::null_mut(), Ordering::Release);
        let _ = ready_tx.send(Err(err));
        return;
    }

    let _ = ready_tx.send(Ok(hwnd.0 as isize));

    run_message_loop(&shared);

    // Clean teardown in reverse order.
    shared.clicks.stop(clicks::unlisten);
    THREAD_HOOKS.with(|hooks| hooks.borrow_mut().uninstall_all());
    if wts_registered {
        let _ = unsafe { WTSUnRegisterSessionNotification(hwnd) };
    }
    let _ = unsafe { DestroyWindow(hwnd) };
    let _ = unsafe { UnregisterClassW(class_name, HINSTANCE(hinstance.0)) };

    // Clear global pointer BEFORE `shared` Arc drops.
    ACTIVE_HOOK_STATE.store(ptr::null_mut(), Ordering::Release);
    drop(shared);
}

/// Dispatches messages until the thread is told to end. A moving mouse wakes it only every
/// [`MOUSE_REST_MS`]; keys do not wait for that, and they look for a press before them themselves.
fn run_message_loop(state: &HookSharedState) {
    let mut msg = MSG::default();
    let mut mouse_moves = false;
    loop {
        let (timeout, wake) = if mouse_moves {
            (MOUSE_REST_MS, QUEUE_STATUS_FLAGS(QS_ALLINPUT.0 & !QS_RAWINPUT.0))
        } else {
            (INFINITE, QS_ALLINPUT)
        };
        unsafe { MsgWaitForMultipleObjectsEx(None, timeout, wake, MWMO_INPUTAVAILABLE) };
        mouse_moves = state.take_mouse_input();
        while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
            if msg.message == WM_QUIT {
                return;
            }
            let _ = unsafe { TranslateMessage(&msg) };
            unsafe { DispatchMessageW(&msg) };
        }
    }
}

unsafe extern "system" fn hook_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_POWERBROADCAST => {
            let event = wparam.0 as u32;
            if event == PBT_APMRESUMEAUTOMATIC || event == PBT_APMRESUMESUSPEND {
                info!(event, "WM_POWERBROADCAST resume detected; re-registering hooks");
                reinstall_hooks_on_thread();
            }
            LRESULT(1)
        }
        WM_WTSSESSION_CHANGE => {
            let event = wparam.0 as u32;
            if event == WTS_SESSION_UNLOCK {
                info!("WTS_SESSION_UNLOCK detected; re-registering hooks");
                reinstall_hooks_on_thread();
            }
            LRESULT(0)
        }
        WM_INPUT => {
            if clicks::message_is_press(lparam) {
                if let Some(state) = active_state() {
                    state.mouse_pressed();
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_APP_CLICKS_NEEDED => {
            if let Some(state) = active_state() {
                if state.clicks.is_needed() {
                    state.watch_clicks(true);
                } else {
                    state.clicks.stop(clicks::unlisten);
                }
            }
            LRESULT(0)
        }
        WM_APP_SHUTDOWN => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

/// The state of the running hook thread. Only for that thread, which clears it before it goes.
fn active_state<'a>() -> Option<&'a HookSharedState> {
    // SAFETY: The pointer is null or valid for as long as the thread runs.
    unsafe { ACTIVE_HOOK_STATE.load(Ordering::Acquire).as_ref() }
}

fn reinstall_hooks_on_thread() {
    THREAD_HOOKS.with(|hooks| {
        if let Err(e) = hooks.borrow_mut().install_all() {
            error!(error = %e, "failed to re-register hooks after resume/unlock");
        }
    });
}

/// Low-level keyboard hook (`WH_KEYBOARD_LL`).
///
/// Strict <0.1ms hot path: ONLY O(1) atomic checks + `crossbeam_channel::Sender::try_send`.
/// NEVER calls UIA, COM, disk I/O, mutexes, or NLP.
unsafe extern "system" fn low_level_keyboard_proc(
    code: i32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if code >= 0 && lparam.0 != 0 {
        let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);

        // Filter ONLY our own SendInput traffic (by OUR_MAGIC_TAG).
        // External LLKHF_INJECTED events (PowerToys, AHK, Kanata) are intentionally preserved.
        if should_ignore_keyboard_event(kb.dwExtraInfo, kb.flags.0) {
            return CallNextHookEx(None, code, wparam, lparam);
        }

        let state_ptr = ACTIVE_HOOK_STATE.load(Ordering::Acquire);
        if !state_ptr.is_null() {
            let state = &*state_ptr;
            let msg = wparam.0 as u32;
            let is_key_down = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
            let is_key_up = msg == WM_KEYUP || msg == WM_SYSKEYUP;

            if is_key_down || is_key_up {
                let modifiers = state.update_modifier_bits(kb.vkCode, is_key_down);
                let presses_seen = !is_key_down
                    || state.watch_clicks(clicks::key_types(kb.vkCode as u16, modifiers.to_modifiers()));
                let timestamp_ms = monotonic_now_ms();

                if consume_swallowed_accept_keyup(&state.swallowed_accept_vk, kb.vkCode, is_key_up)
                    || consume_swallowed_accept_keyup(&state.swallowed_open_vk, kb.vkCode, is_key_up)
                {
                    return LRESULT(1);
                }
                if is_key_up && consume_swallowed_list_keyup(&state.swallowed_list_keys, kb.vkCode) {
                    return LRESULT(1);
                }

                let list_state = state.list_keys.load(Ordering::Acquire);
                let open_key = ListOpenKey::from_code(state.list_open_key.load(Ordering::Acquire));
                if let Some(key) = list_key(kb.vkCode, is_key_down, &modifiers, list_state, open_key) {
                    match ListKey::from_vk(kb.vkCode) {
                        Some(k) => {
                            state.swallowed_list_keys.fetch_or(k as u8, Ordering::AcqRel);
                        }
                        None => state.swallowed_open_vk.store(kb.vkCode, Ordering::Release),
                    }
                    if key == ListKey::Escape {
                        state.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
                        let _ = state.tx.try_send(RawHookEvent::KeyDown {
                            vk_code: kb.vkCode,
                            scan_code: kb.scanCode,
                            modifiers,
                            is_injected: (kb.flags.0 & LLKHF_INJECTED.0) != 0,
                            presses_seen,
                            timestamp_ms,
                        });
                    } else {
                        // Already open for a second arrow that comes before the daemon has drawn it.
                        state.list_keys.store(LIST_KEYS_OPEN, Ordering::Release);
                        let _ = state.tx.try_send(RawHookEvent::MoveSelection {
                            up: key == ListKey::Up,
                            timestamp_ms,
                        });
                    }
                    return LRESULT(1);
                }
                // A modifier alone changes nothing, and it may belong to the key that opens the list.
                if is_key_down && !crate::is_modifier_vk(kb.vkCode as u16) {
                    // Whatever this key does, the alternatives may no longer fit. The daemon arms
                    // the list keys again if they do.
                    state.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
                    consume_swallowed_list_keyup(&state.swallowed_list_keys, kb.vkCode);
                }

                let accept_key = AcceptKey::from_code(state.accept_key_mode.load(Ordering::Acquire));
                if should_swallow_accept(
                    kb.vkCode,
                    is_key_down,
                    &modifiers,
                    state.tab_swallow_ready.load(Ordering::Acquire),
                    accept_key,
                ) && state
                    .tab_swallow_ready
                    .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    state.swallowed_accept_vk.store(kb.vkCode, Ordering::Release);
                    let _ = state.tx.try_send(RawHookEvent::AcceptTab { timestamp_ms });
                    return LRESULT(1);
                }

                if is_key_down {
                    let _ = state.tx.try_send(RawHookEvent::KeyDown {
                        vk_code: kb.vkCode,
                        scan_code: kb.scanCode,
                        modifiers,
                        is_injected: (kb.flags.0 & LLKHF_INJECTED.0) != 0,
                        presses_seen,
                        timestamp_ms,
                    });
                }
            }
        }
    }

    CallNextHookEx(None, code, wparam, lparam)
}

/// Out-of-context WinEvent callback running on the hook thread's message loop.
unsafe extern "system" fn win_event_proc(
    _hook: HWINEVENTHOOK,
    event: u32,
    hwnd: HWND,
    id_object: i32,
    _id_child: i32,
    _event_thread: u32,
    _event_time_ms: u32,
) {
    let state_ptr = ACTIVE_HOOK_STATE.load(Ordering::Acquire);
    if state_ptr.is_null() {
        return;
    }
    let state = &*state_ptr;

    match event {
        EVENT_SYSTEM_FOREGROUND | EVENT_OBJECT_FOCUS => {
            // Fail-closed immediately: disarm accept swallow and invalidate focus verification.
            state.tab_swallow_ready.store(false, Ordering::Release);
            state.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
            state.clicks.focus_changed(clicks::unlisten);
            let hwnd_isize = hwnd.0 as isize;
            state.focus_notifier.notify_focus_changed(hwnd_isize);
            let _ = state.tx.try_send(RawHookEvent::FocusChanged {
                hwnd: hwnd_isize,
                timestamp_ms: monotonic_now_ms(),
            });
        }
        EVENT_SYSTEM_MENUPOPUPSTART => {
            state.is_menu_open.store(true, Ordering::Release);
            state.tab_swallow_ready.store(false, Ordering::Release);
            state.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
            debug!("menu popup started; suppressing suggestions");
        }
        EVENT_SYSTEM_MENUPOPUPEND => {
            state.is_menu_open.store(false, Ordering::Release);
            debug!("menu popup ended");
        }
        EVENT_OBJECT_LOCATIONCHANGE if id_object == OBJID_CARET.0 => {
            state.caret_location_seq.fetch_add(1, Ordering::Release);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_only_our_magic_tag_and_preserves_external_injected_tools() {
        let injected_flag = LLKHF_INJECTED.0;

        // Our own SendInput injection -> ignored
        assert!(should_ignore_keyboard_event(OUR_MAGIC_TAG, injected_flag));
        assert!(should_ignore_keyboard_event(OUR_MAGIC_TAG, 0));

        // PowerToys / AutoHotkey / Kanata injected keystrokes (LLKHF_INJECTED set,
        // different dwExtraInfo) -> MUST NOT be ignored!
        assert!(!should_ignore_keyboard_event(0, injected_flag));
        assert!(!should_ignore_keyboard_event(0xFF55_AA11, injected_flag));
        assert!(!should_ignore_keyboard_event(
            OUR_MAGIC_TAG ^ 1,
            injected_flag
        ));

        // Regular physical hardware keystroke -> NOT ignored
        assert!(!should_ignore_keyboard_event(0, 0));

        let external = RawKeyInput {
            vk_code: 0x41,
            scan_code: 0x1E,
            flags: injected_flag,
            dw_extra_info: 0,
            is_key_down: true,
            timestamp_ms: 1000,
        };
        assert!(external.is_injected());
        assert!(!should_ignore_keyboard_event(
            external.dw_extra_info,
            external.flags
        ));
    }

    #[test]
    fn tab_swallow_triggers_only_when_armed_and_unmodified() {
        let no_mods = ModifierState::default();
        let shift_mod = ModifierState {
            lshift: true,
            ..Default::default()
        };
        let alt_mod = ModifierState {
            lalt: true,
            ..Default::default()
        };
        let ctrl_mod = ModifierState {
            lctrl: true,
            ..Default::default()
        };

        let tab_vk = u32::from(VK_TAB.0);

        // Armed + unmodified Tab keydown -> swallow
        assert!(should_swallow_tab(tab_vk, true, &no_mods, true));
        // Not armed -> do not swallow
        assert!(!should_swallow_tab(tab_vk, true, &no_mods, false));
        // Key up -> do not swallow
        assert!(!should_swallow_tab(tab_vk, false, &no_mods, true));
        // Shift+Tab, Alt+Tab, Ctrl+Tab -> do not swallow
        assert!(!should_swallow_tab(tab_vk, true, &shift_mod, true));
        assert!(!should_swallow_tab(tab_vk, true, &alt_mod, true));
        assert!(!should_swallow_tab(tab_vk, true, &ctrl_mod, true));
        // Non-Tab key -> do not swallow
        assert!(!should_swallow_tab(0x41, true, &no_mods, true));
    }

    #[test]
    fn list_keys_are_taken_only_while_there_is_a_list_to_use_them_on() {
        let none = ModifierState::default();
        let (up, down, esc) = (u32::from(VK_UP.0), u32::from(VK_DOWN.0), u32::from(VK_ESCAPE.0));
        for vk in [up, down, esc] {
            assert_eq!(list_key(vk, true, &none, LIST_KEYS_OFF, ListOpenKey::Up), None);
        }
        assert_eq!(list_key(up, true, &none, LIST_KEYS_READY, ListOpenKey::Up), Some(ListKey::Up));
        assert_eq!(list_key(down, true, &none, LIST_KEYS_READY, ListOpenKey::Up), None);
        assert_eq!(list_key(esc, true, &none, LIST_KEYS_READY, ListOpenKey::Up), None);
        assert_eq!(list_key(down, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), Some(ListKey::Down));
        assert_eq!(list_key(esc, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), Some(ListKey::Escape));
        assert_eq!(list_key(0x41, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        assert_eq!(list_key(up, false, &none, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        for modified in [
            ModifierState { lshift: true, ..none },
            ModifierState { lctrl: true, ..none },
            ModifierState { lalt: true, ..none },
            ModifierState { lwin: true, ..none },
        ] {
            assert_eq!(list_key(up, true, &modified, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        }
    }

    #[test]
    fn another_key_can_open_the_list_and_then_the_arrow_stays_with_the_application() {
        let f8 = ListOpenKey::from_id("119").unwrap();
        let ctrl_down = ListOpenKey::from_id("ctrl+75").unwrap();
        let none = ModifierState::default();
        let ctrl = ModifierState { lctrl: true, ..none };
        let (up, down) = (u32::from(VK_UP.0), u32::from(VK_DOWN.0));
        assert_eq!(list_key(0x77, true, &none, LIST_KEYS_READY, f8), Some(ListKey::Up));
        assert_eq!(list_key(0x77, true, &none, LIST_KEYS_OFF, f8), None);
        assert_eq!(list_key(up, true, &none, LIST_KEYS_READY, f8), None);
        assert_eq!(list_key(up, true, &none, LIST_KEYS_OPEN, f8), Some(ListKey::Up));
        assert_eq!(list_key(down, true, &none, LIST_KEYS_OPEN, f8), Some(ListKey::Down));
        assert_eq!(list_key(75, true, &ctrl, LIST_KEYS_READY, ctrl_down), Some(ListKey::Up));
        assert_eq!(list_key(75, true, &none, LIST_KEYS_READY, ctrl_down), None);

        for key in [ListOpenKey::Up, f8, ctrl_down] {
            assert_eq!(ListOpenKey::from_code(key.code()), key);
            assert_eq!(ListOpenKey::from_id(&key.id()), Some(key));
        }
        assert_eq!((ListOpenKey::Up.badge_label(), f8.badge_label()), ("↑".into(), "F8".into()));
        assert_eq!(ListOpenKey::from_id("tab-or-right"), None);
        let tab = ListOpenKey::from_id("tab").unwrap();
        assert!(tab.clashes_with(AcceptKey::Tab) && tab.clashes_with(AcceptKey::TabOrRight));
        assert!(!tab.clashes_with(AcceptKey::Right) && !ListOpenKey::Up.clashes_with(AcceptKey::Right));
    }

    #[test]
    fn only_the_key_up_of_a_swallowed_list_key_is_swallowed() {
        let (up, down) = (u32::from(VK_UP.0), u32::from(VK_DOWN.0));
        let held = AtomicU8::new(ListKey::Up as u8 | ListKey::Down as u8);
        assert!(consume_swallowed_list_keyup(&held, up));
        assert!(!consume_swallowed_list_keyup(&held, up));
        assert!(!consume_swallowed_list_keyup(&held, 0x41));
        assert!(consume_swallowed_list_keyup(&held, down));
    }

    #[test]
    fn monotonic_now_ms_is_monotonic_and_advances() {
        let t0 = monotonic_now_ms();
        std::thread::sleep(std::time::Duration::from_millis(25));
        let t1 = monotonic_now_ms();
        let t2 = monotonic_now_ms();

        assert!(t1 > t0, "expected monotonic_now_ms to advance: t0={t0}, t1={t1}");
        assert!(t2 >= t1, "expected monotonic_now_ms never to move backwards: t1={t1}, t2={t2}");
    }

    #[test]
    fn accept_key_enum_roundtrip_labels_and_cycling() {
        assert_eq!(AcceptKey::default(), AcceptKey::Right);
        assert_eq!(AcceptKey::from_code(0), AcceptKey::Right);
        assert_eq!(AcceptKey::from_code(1), AcceptKey::CtrlSpace);
        assert_eq!(AcceptKey::from_code(2), AcceptKey::Tab);
        assert_eq!(AcceptKey::from_code(3), AcceptKey::TabOrRight);
        assert_eq!(AcceptKey::from_code(99), AcceptKey::Right);

        assert_eq!(AcceptKey::Right.badge_label(), "→");
        assert_eq!(AcceptKey::CtrlSpace.badge_label(), "Ctrl + Boşluk");
        assert_eq!(AcceptKey::Tab.badge_label(), "Tab ⇥");
        assert_eq!(AcceptKey::TabOrRight.badge_label(), "Tab / →");

        assert_eq!(AcceptKey::Right.display_name_tr(), "Sağ Ok (→)");
        assert_eq!(AcceptKey::CtrlSpace.display_name_tr(), "Ctrl + Boşluk");
        assert_eq!(AcceptKey::Tab.display_name_tr(), "Tab");
        assert_eq!(AcceptKey::TabOrRight.display_name_tr(), "Tab veya →");

        assert_eq!(AcceptKey::Right.next(), AcceptKey::CtrlSpace);
        assert_eq!(AcceptKey::CtrlSpace.next(), AcceptKey::Tab);
        assert_eq!(AcceptKey::Tab.next(), AcceptKey::TabOrRight);
        assert_eq!(AcceptKey::TabOrRight.next(), AcceptKey::Right);
    }

    #[test]
    fn a_chosen_key_is_checked_named_and_matched_exactly() {
        let ctrl_b = AcceptKey::custom(b'B', true, false).unwrap();
        let shift_enter = AcceptKey::custom(VK_RETURN.0 as u8, false, true).unwrap();
        let f8 = AcceptKey::custom(0x77, false, false).unwrap();
        let labels = [(ctrl_b, "Ctrl + B"), (shift_enter, "Shift + Enter"), (f8, "F8")];
        for (key, label) in labels {
            assert_eq!(key.badge_label(), label);
            assert_eq!(AcceptKey::from_code(key.code()), key);
            assert_eq!(AcceptKey::from_id(&key.id()), Some(key));
            assert_eq!(key.next(), AcceptKey::Right);
        }
        // The presets keep their names whichever way they are chosen.
        assert_eq!(AcceptKey::from_id("39"), Some(AcceptKey::Right));
        assert_eq!(AcceptKey::from_id("ctrl+32"), Some(AcceptKey::CtrlSpace));
        // Keys needed for typing, editing, the list of alternatives, or two modifiers.
        for id in ["66", "13", "32", "8", "27", "38", "40", "shift+66", "ctrl+86", "ctrl+shift+66", "x", ""] {
            assert_eq!(AcceptKey::from_id(id), None, "{id}");
        }

        let none = ModifierState::default();
        let ctrl = ModifierState { rctrl: true, ..none };
        let ctrl_shift = ModifierState { lshift: true, ..ctrl };
        let b = u32::from(b'B');
        assert!(should_swallow_accept(b, true, &ctrl, true, ctrl_b));
        assert!(!should_swallow_accept(b, true, &ctrl, false, ctrl_b));
        assert!(!should_swallow_accept(b, true, &none, true, ctrl_b));
        assert!(!should_swallow_accept(b, true, &ctrl_shift, true, ctrl_b));
    }

    #[test]
    fn should_swallow_accept_covers_all_four_modes_and_modifiers() {
        let no_mods = ModifierState::default();
        let shift = ModifierState {
            lshift: true,
            ..Default::default()
        };
        let lctrl = ModifierState {
            lctrl: true,
            ..Default::default()
        };
        let rctrl = ModifierState {
            rctrl: true,
            ..Default::default()
        };
        let ctrl_shift = ModifierState {
            lctrl: true,
            lshift: true,
            ..Default::default()
        };
        let ctrl_alt = ModifierState {
            lctrl: true,
            lalt: true,
            ..Default::default()
        };
        let alt_gr = ModifierState {
            lctrl: true,
            ralt: true,
            ..Default::default()
        };
        let ctrl_win = ModifierState {
            lctrl: true,
            lwin: true,
            ..Default::default()
        };

        let right_vk = u32::from(VK_RIGHT.0);
        let tab_vk = u32::from(VK_TAB.0);
        let space_vk = u32::from(VK_SPACE.0);

        // Mode: Right
        assert!(should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, false, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, false, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &shift, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &lctrl, true, AcceptKey::Right));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::Right));

        // Mode: CtrlSpace
        assert!(should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::CtrlSpace));
        assert!(should_swallow_accept(space_vk, true, &rctrl, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, false, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, false, &lctrl, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &no_mods, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_shift, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_alt, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &alt_gr, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_win, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::CtrlSpace));

        // Mode: Tab
        assert!(should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::Tab));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, false, AcceptKey::Tab));
        assert!(!should_swallow_accept(tab_vk, true, &shift, true, AcceptKey::Tab));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::Tab));

        // Mode: TabOrRight
        assert!(should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::TabOrRight));
        assert!(should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, false, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, false, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(tab_vk, true, &shift, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(right_vk, true, &lctrl, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::TabOrRight));
    }

    #[test]
    fn swallowed_accept_vk_swallows_matching_keyup_once_and_clears() {
        let tracker = AtomicU32::new(0);
        let right_vk = u32::from(VK_RIGHT.0);
        let tab_vk = u32::from(VK_TAB.0);

        // Nothing swallowed yet -> never swallows keyup.
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, true));

        // Record swallowed VK_RIGHT keydown.
        tracker.store(right_vk, Ordering::Release);

        // Keydown or different keyup must NOT clear or swallow.
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, false));
        assert!(!consume_swallowed_accept_keyup(&tracker, tab_vk, true));
        assert_eq!(tracker.load(Ordering::Acquire), right_vk);

        // Matching VK_RIGHT keyup is swallowed and atomically cleared.
        assert!(consume_swallowed_accept_keyup(&tracker, right_vk, true));
        assert_eq!(tracker.load(Ordering::Acquire), 0);

        // Subsequent VK_RIGHT keyup passes through normally (not swallowed twice).
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, true));
    }
}
