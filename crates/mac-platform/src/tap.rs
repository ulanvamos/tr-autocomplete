//! The event tap: sees every key before the application does and keeps back the ones that belong to
//! TR Flow.
//!
//! macOS waits for the callback with every key the user presses anywhere, so it only compares numbers
//! and puts an entry in a queue. It never asks another program anything.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use core_types::keys::{
    consume_swallowed_accept_keyup, consume_swallowed_list_keyup, list_key, monotonic_now_ms,
    should_swallow_accept, AcceptKey, ListKey, ListOpenKey, ModifierState,
};
use core_types::{LIST_KEYS_OFF, LIST_KEYS_OPEN};
use crossbeam_channel::Sender;
use tracing::{info, warn};

use crate::ffi::{
    kCFRunLoopCommonModes, kCFRunLoopDefaultMode, CFMachPortCreateRunLoopSource,
    CFMachPortInvalidate, CFRunLoopAddSource, CFRunLoopGetCurrent, CFRunLoopRunInMode,
    CFRunLoopStop, CFTypeRef, CGEventGetFlags, CGEventGetIntegerValueField, CGEventTapCreate,
    CGEventTapEnable, Cf, EVENT_KEY_DOWN, EVENT_KEY_UP, EVENT_LEFT_DOWN, EVENT_RIGHT_DOWN,
    EVENT_TAP_BY_USER, EVENT_TAP_TIMEOUT, FIELD_KEYCODE, FIELD_USER_DATA, FLAG_CAPS, FLAG_COMMAND,
    FLAG_CONTROL, FLAG_OPTION, FLAG_SHIFT, TAP_ACTIVE, TAP_HEAD, TAP_SESSION,
};
use crate::inject::OUR_MAGIC_TAG;
use crate::layout::vk_of;

/// What the tap and the focus observer report to the daemon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawEvent {
    Key { code: u16, vk: u16, held: ModifierState, at: u64 },
    Accept { at: u64 },
    MoveSelection { up: bool, at: u64 },
    MouseDown { at: u64 },
    FocusChanged { window: isize, at: u64 },
}

/// Decides which keys stay with TR Flow. The flags are shared with the daemon.
pub struct KeyFilter {
    pub tx: Sender<RawEvent>,
    /// A suggestion is shown, so the accept key is taken.
    pub accept_ready: Arc<AtomicBool>,
    pub accept_key: Arc<AtomicU32>,
    /// `LIST_KEYS_*`: whether the arrows and `Esc` belong to the list of alternatives.
    pub list_keys: Arc<AtomicU8>,
    pub list_open_key: Arc<AtomicU32>,
    held_accept: AtomicU32,
    held_open: AtomicU32,
    held_list: AtomicU8,
}

impl KeyFilter {
    pub fn new(
        tx: Sender<RawEvent>,
        accept_ready: Arc<AtomicBool>,
        accept_key: Arc<AtomicU32>,
        list_keys: Arc<AtomicU8>,
        list_open_key: Arc<AtomicU32>,
    ) -> Self {
        Self {
            tx,
            accept_ready,
            accept_key,
            list_keys,
            list_open_key,
            held_accept: AtomicU32::new(0),
            held_open: AtomicU32::new(0),
            held_list: AtomicU8::new(0),
        }
    }

    /// Takes note of a key; returns whether the application must not see it.
    pub fn on_key(&self, code: u16, vk: u16, down: bool, held: ModifierState) -> bool {
        let key = u32::from(vk);
        let at = monotonic_now_ms();
        let send = |event| {
            let _ = self.tx.try_send(event);
        };
        if !down {
            // Only the release of a key whose press was kept back.
            return consume_swallowed_accept_keyup(&self.held_accept, key, true)
                || consume_swallowed_accept_keyup(&self.held_open, key, true)
                || consume_swallowed_list_keyup(&self.held_list, key);
        }

        let list_state = self.list_keys.load(Ordering::Acquire);
        let open_key = ListOpenKey::from_code(self.list_open_key.load(Ordering::Acquire));
        if let Some(action) = list_key(key, true, &held, list_state, open_key) {
            match ListKey::from_vk(key) {
                Some(k) => {
                    self.held_list.fetch_or(k as u8, Ordering::AcqRel);
                }
                None => self.held_open.store(key, Ordering::Release),
            }
            if action == ListKey::Escape {
                self.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
                send(RawEvent::Key { code, vk, held, at });
            } else {
                // Already open for a second arrow that comes before the daemon has drawn it.
                self.list_keys.store(LIST_KEYS_OPEN, Ordering::Release);
                send(RawEvent::MoveSelection { up: action == ListKey::Up, at });
            }
            return true;
        }
        // Whatever this key does, the alternatives may no longer fit. The daemon arms the list keys
        // again if they do.
        self.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
        consume_swallowed_list_keyup(&self.held_list, key);

        let accept = AcceptKey::from_code(self.accept_key.load(Ordering::Acquire));
        if should_swallow_accept(key, true, &held, self.accept_ready.load(Ordering::Acquire), accept)
            && self.accept_ready.swap(false, Ordering::AcqRel)
        {
            self.held_accept.store(key, Ordering::Release);
            send(RawEvent::Accept { at });
            return true;
        }
        send(RawEvent::Key { code, vk, held, at });
        false
    }

    /// Nothing is suggested until the daemon has looked at what has the focus now.
    pub fn disarm(&self) {
        self.accept_ready.store(false, Ordering::Release);
        self.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
    }
}

fn held_modifiers(flags: u64) -> ModifierState {
    ModifierState {
        lshift: flags & FLAG_SHIFT != 0,
        lctrl: flags & FLAG_CONTROL != 0,
        lalt: flags & FLAG_OPTION != 0,
        lwin: flags & FLAG_COMMAND != 0,
        caps_lock: flags & FLAG_CAPS != 0,
        ..ModifierState::default()
    }
}

struct TapContext {
    filter: Arc<KeyFilter>,
    port: AtomicPtr<c_void>,
}

extern "C" fn on_event(
    _proxy: *mut c_void,
    kind: u32,
    event: CFTypeRef,
    user: *mut c_void,
) -> CFTypeRef {
    // SAFETY: `user` is the context `run_tap` keeps alive as long as the tap exists, and `event` is
    // valid during the call.
    unsafe {
        let ctx = &*user.cast::<TapContext>();
        match kind {
            // macOS switches a tap off if it once took too long, e.g. while waking up.
            EVENT_TAP_TIMEOUT | EVENT_TAP_BY_USER => {
                let port = ctx.port.load(Ordering::Acquire);
                if !port.is_null() {
                    CGEventTapEnable(port, true);
                }
            }
            EVENT_KEY_DOWN | EVENT_KEY_UP => {
                if CGEventGetIntegerValueField(event, FIELD_USER_DATA) == OUR_MAGIC_TAG {
                    return event;
                }
                let code = CGEventGetIntegerValueField(event, FIELD_KEYCODE) as u16;
                let held = held_modifiers(CGEventGetFlags(event));
                if ctx.filter.on_key(code, vk_of(code), kind == EVENT_KEY_DOWN, held) {
                    return ptr::null();
                }
            }
            EVENT_LEFT_DOWN | EVENT_RIGHT_DOWN => {
                let _ = ctx.filter.tx.try_send(RawEvent::MouseDown { at: monotonic_now_ms() });
            }
            _ => {}
        }
    }
    event
}

/// The thread the event tap runs on.
pub struct TapThread {
    stop: Arc<AtomicBool>,
    run_loop: Arc<AtomicPtr<c_void>>,
    handle: Option<JoinHandle<()>>,
}

impl TapThread {
    /// Starts watching the keyboard as soon as the user has allowed it, now or later.
    pub fn start(filter: Arc<KeyFilter>) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let run_loop = Arc::new(AtomicPtr::new(ptr::null_mut()));
        let (stopped, own_loop) = (Arc::clone(&stop), Arc::clone(&run_loop));
        let handle = thread::Builder::new().name("mac-platform-tap".into()).spawn(move || {
            // SAFETY: A thread's run loop lives as long as the thread, which `drop` waits for.
            own_loop.store(unsafe { CFRunLoopGetCurrent() }.cast_mut(), Ordering::Release);
            let mut told = false;
            while !stopped.load(Ordering::Acquire) {
                if !crate::accessibility_granted() {
                    if !told {
                        info!("Waiting for the Accessibility permission");
                        told = true;
                    }
                    thread::sleep(Duration::from_millis(500));
                } else if !run_tap(&filter, &stopped) {
                    thread::sleep(Duration::from_secs(1));
                }
            }
        })?;
        Ok(Self { stop, run_loop, handle: Some(handle) })
    }
}

impl Drop for TapThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let run_loop = self.run_loop.load(Ordering::Acquire);
        if !run_loop.is_null() {
            // SAFETY: The thread has not been joined yet, so its run loop is alive.
            unsafe { CFRunLoopStop(run_loop) };
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Runs one tap until TR Flow stops or loses the permission. `false` if there is none to be had.
fn run_tap(filter: &Arc<KeyFilter>, stop: &AtomicBool) -> bool {
    let ctx = Box::new(TapContext {
        filter: Arc::clone(filter),
        port: AtomicPtr::new(ptr::null_mut()),
    });
    let mask = [EVENT_KEY_DOWN, EVENT_KEY_UP, EVENT_LEFT_DOWN, EVENT_RIGHT_DOWN]
        .iter()
        .fold(0u64, |mask, kind| mask | 1 << kind);
    // SAFETY: `ctx` outlives the tap, which is invalidated below before it is freed.
    unsafe {
        let user = ptr::from_ref(&*ctx).cast_mut().cast::<c_void>();
        let created =
            CGEventTapCreate(TAP_SESSION, TAP_HEAD, TAP_ACTIVE, mask, on_event, user);
        let Some(port) = Cf::owned(created) else {
            warn!("The keyboard cannot be read although the permission is there; trying again");
            return false;
        };
        ctx.port.store(port.raw().cast_mut(), Ordering::Release);
        if let Some(source) = Cf::owned(CFMachPortCreateRunLoopSource(ptr::null(), port.raw(), 0)) {
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source.raw(), kCFRunLoopCommonModes);
            CGEventTapEnable(port.raw(), true);
            info!("Keyboard is being read");
            // A tap whose permission is taken away can hold up the whole keyboard, so look often.
            while !stop.load(Ordering::Acquire) && crate::accessibility_granted() {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0, 0);
            }
        }
        CGEventTapEnable(port.raw(), false);
        CFMachPortInvalidate(port.raw());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::keys::{VK_DOWN, VK_ESCAPE, VK_RIGHT, VK_UP};
    use core_types::LIST_KEYS_READY;
    use crossbeam_channel::{unbounded, Receiver};

    fn filter() -> (KeyFilter, Receiver<RawEvent>) {
        let (tx, rx) = unbounded();
        let filter = KeyFilter::new(
            tx,
            Arc::default(),
            Arc::new(AtomicU32::new(AcceptKey::Right.code())),
            Arc::default(),
            Arc::new(AtomicU32::new(ListOpenKey::Up.code())),
        );
        (filter, rx)
    }

    const NONE: ModifierState = ModifierState {
        lshift: false,
        rshift: false,
        lctrl: false,
        rctrl: false,
        lalt: false,
        ralt: false,
        lwin: false,
        rwin: false,
        caps_lock: false,
    };

    #[test]
    fn the_accept_key_is_kept_once_and_only_while_there_is_a_suggestion() {
        let (f, rx) = filter();
        assert!(!f.on_key(124, VK_RIGHT, true, NONE));
        assert!(!f.on_key(124, VK_RIGHT, false, NONE));
        f.accept_ready.store(true, Ordering::Release);
        assert!(f.on_key(124, VK_RIGHT, true, NONE));
        assert!(f.on_key(124, VK_RIGHT, false, NONE));
        assert!(!f.on_key(124, VK_RIGHT, true, NONE));
        let accepted = rx.try_iter().filter(|e| matches!(e, RawEvent::Accept { .. })).count();
        assert_eq!(accepted, 1);
    }

    #[test]
    fn with_a_modifier_the_arrow_belongs_to_the_application() {
        let (f, _rx) = filter();
        for flags in [FLAG_SHIFT, FLAG_CONTROL, FLAG_OPTION, FLAG_COMMAND] {
            f.accept_ready.store(true, Ordering::Release);
            assert!(!f.on_key(124, VK_RIGHT, true, held_modifiers(flags)));
        }
        // Caps Lock changes nothing.
        assert!(f.on_key(124, VK_RIGHT, true, held_modifiers(FLAG_CAPS)));
    }

    #[test]
    fn arrows_move_in_the_list_and_escape_closes_it() {
        let (f, rx) = filter();
        f.list_keys.store(LIST_KEYS_READY, Ordering::Release);
        assert!(!f.on_key(125, VK_DOWN, true, NONE));
        f.list_keys.store(LIST_KEYS_READY, Ordering::Release);
        assert!(f.on_key(126, VK_UP, true, NONE));
        assert!(f.on_key(125, VK_DOWN, true, NONE));
        assert!(f.on_key(126, VK_UP, false, NONE) && f.on_key(125, VK_DOWN, false, NONE));
        assert!(f.on_key(53, VK_ESCAPE, true, NONE));
        assert!(!f.on_key(126, VK_UP, true, NONE));
        let moves: Vec<bool> = rx
            .try_iter()
            .filter_map(|e| match e {
                RawEvent::MoveSelection { up, .. } => Some(up),
                _ => None,
            })
            .collect();
        assert_eq!(moves, [true, false]);
    }
}
