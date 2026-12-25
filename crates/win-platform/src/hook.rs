//! Lock-free `WH_KEYBOARD_LL` keyboard hook, `SetWinEventHook` focus/menu/caret listener,
//! and hidden top-level message window handling `WM_POWERBROADCAST` & `WTS_SESSION_UNLOCK`.
//!
//! **Hook safety (`LowLevelHooksTimeout`)**:
//! Inside `low_level_keyboard_proc` we perform ZERO UIA calls, ZERO disk I/O, ZERO blocking
//! mutexes, ZERO NLP, and ZERO heap allocations: only O(1) atomic checks + non-blocking
//! `crossbeam_channel::Sender::try_send` (<0.01ms).

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use core_types::CoreError;
use crossbeam_channel::{bounded, Receiver, Sender};
use tracing::{debug, error, info, warn};
use windows::core::w;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::RemoteDesktop::{
    WTSRegisterSessionNotification, WTSUnRegisterSessionNotification, NOTIFY_FOR_THIS_SESSION,
};
use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, VK_CAPITAL, VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_LWIN, VK_RCONTROL, VK_RMENU,
    VK_RSHIFT, VK_RWIN,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW,
    PostMessageW, PostQuitMessage, RegisterClassW, SetWindowsHookExW, TranslateMessage,
    UnhookWindowsHookEx, UnregisterClassW, EVENT_OBJECT_FOCUS, EVENT_OBJECT_LOCATIONCHANGE,
    EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_MENUPOPUPEND, EVENT_SYSTEM_MENUPOPUPSTART, HHOOK,
    KBDLLHOOKSTRUCT, LLKHF_INJECTED, MSG, OBJID_CARET, PBT_APMRESUMEAUTOMATIC,
    PBT_APMRESUMESUSPEND, WH_KEYBOARD_LL, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WM_APP,
    WM_DESTROY, WM_KEYDOWN, WM_KEYUP, WM_POWERBROADCAST, WM_SYSKEYDOWN, WM_SYSKEYUP,
    WM_WTSSESSION_CHANGE, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
    WTS_SESSION_UNLOCK,
};

pub use core_types::keys::{
    consume_swallowed_accept_keyup, consume_swallowed_list_keyup, list_key, monotonic_now_ms,
    should_swallow_accept, should_swallow_tab, AcceptKey, KeyCombo, ListKey, ListOpenKey,
    ModifierState,
};
use core_types::{LIST_KEYS_OFF, LIST_KEYS_OPEN};

use crate::inject::OUR_MAGIC_TAG;
use crate::uia::FocusNotifier;

/// Custom window message sent on `Drop` to terminate the hook thread's Win32 message loop.
const WM_APP_SHUTDOWN: u32 = WM_APP + 1;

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

/// Capacity of the bounded lock-free event channel between the hook thread and daemon.
const HOOK_CHANNEL_CAPACITY: usize = 512;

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

/// Raw low-overhead event emitted by the hook thread for downstream decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawHookEvent {
    KeyDown {
        vk_code: u32,
        scan_code: u32,
        modifiers: ModifierState,
        is_injected: bool,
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
}

impl HookSharedState {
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

    let mut msg = MSG::default();
    while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {
        let _ = unsafe { TranslateMessage(&msg) };
        unsafe { DispatchMessageW(&msg) };
    }

    // Clean teardown in reverse order.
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

}
