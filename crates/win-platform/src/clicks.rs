//! Notices mouse button presses, after which the caret may be anywhere.
//!
//! Raw Input tells of every movement too, so it is only listened to between a key typed in a text
//! field and the next press. Unlike a mouse hook it never holds up the pointer.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use core_types::Modifiers;
use windows::Win32::Foundation::{HWND, LPARAM, POINT};
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Input::{
    GetRawInputBuffer, GetRawInputData, RegisterRawInputDevices, HRAWINPUT, RAWINPUT,
    RAWINPUTDEVICE, RAWINPUTHEADER, RIDEV_INPUTSINK, RIDEV_REMOVE, RID_INPUT, RIM_TYPEMOUSE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetAncestor, GetCursorPos, GetQueueStatus, GetWindowThreadProcessId, WindowFromPoint, GA_ROOT,
    QS_RAWINPUT, RI_MOUSE_BUTTON_4_DOWN, RI_MOUSE_BUTTON_5_DOWN, RI_MOUSE_LEFT_BUTTON_DOWN,
    RI_MOUSE_MIDDLE_BUTTON_DOWN, RI_MOUSE_RIGHT_BUTTON_DOWN,
};

/// When presses are listened to. `unneeded` and `forbidden` are also set by the
/// daemon, the rest only by the hook thread.
#[derive(Default)]
pub(crate) struct ClickWatch {
    on: AtomicBool,
    /// Nothing typed here is remembered, e.g. in a game.
    unneeded: AtomicBool,
    /// TR Flow is paused or switched off for this program. Unlike `unneeded` this stays until the
    /// opposite is known, whatever comes to the front.
    forbidden: AtomicBool,
    /// Windows refused, so a press may have been missed.
    blind: AtomicBool,
}

impl ClickWatch {
    /// Listens from this key on. Returns `false` if a press before it may have been missed.
    pub(crate) fn key(&self, listen: impl FnOnce() -> bool) -> bool {
        if self.is_on() || !self.is_needed() {
            return true;
        }
        let on = listen();
        self.on.store(on, Ordering::Release);
        let was_blind = self.blind.swap(!on, Ordering::AcqRel);
        on && !was_blind
    }

    pub(crate) fn stop(&self, unlisten: impl FnOnce()) {
        if self.on.swap(false, Ordering::AcqRel) {
            unlisten();
        }
    }

    pub(crate) fn focus_changed(&self, unlisten: impl FnOnce()) {
        self.unneeded.store(false, Ordering::Release);
        self.stop(unlisten);
    }

    /// Returns whether this is news.
    pub(crate) fn set_needed(&self, needed: bool) -> bool {
        self.unneeded.swap(!needed, Ordering::AcqRel) == needed
    }

    /// Returns whether this is news.
    pub(crate) fn set_allowed(&self, allowed: bool) -> bool {
        self.forbidden.swap(!allowed, Ordering::AcqRel) == allowed
    }

    pub(crate) fn is_needed(&self) -> bool {
        !self.unneeded.load(Ordering::Acquire) && !self.forbidden.load(Ordering::Acquire)
    }

    pub(crate) fn is_on(&self) -> bool {
        self.on.load(Ordering::Acquire)
    }
}

/// Whether this key can change what TR Flow remembers, so that presses matter from then on.
pub(crate) fn key_types(vk: u16, held: Modifiers) -> bool {
    let shortcut = held.win || ((held.ctrl || held.alt) && !held.alt_gr);
    // Backspace, Tab, Enter, space, digits and letters, keypad, punctuation, `VK_PACKET`.
    !shortcut
        && matches!(vk, 0x08 | 0x09 | 0x0D | 0x20 | 0x30..=0x5A | 0x60..=0x6F | 0xBA..=0xE2 | 0xE7)
}

/// Whether these `usButtonFlags` tell of a button going down. The wheel moves no caret.
pub(crate) fn is_press(flags: u16) -> bool {
    const DOWN: u32 = RI_MOUSE_LEFT_BUTTON_DOWN
        | RI_MOUSE_RIGHT_BUTTON_DOWN
        | RI_MOUSE_MIDDLE_BUTTON_DOWN
        | RI_MOUSE_BUTTON_4_DOWN
        | RI_MOUSE_BUTTON_5_DOWN;
    u32::from(flags) & DOWN != 0
}

/// Has `WM_INPUT` sent to `window` for the mouse, whichever application is in front.
pub(crate) fn listen(window: HWND) -> bool {
    register(RAWINPUTDEVICE { dwFlags: RIDEV_INPUTSINK, hwndTarget: window, ..MOUSE })
}

pub(crate) fn unlisten() {
    register(RAWINPUTDEVICE { dwFlags: RIDEV_REMOVE, ..MOUSE });
}

/// Generic desktop controls, mouse.
const MOUSE: RAWINPUTDEVICE = RAWINPUTDEVICE {
    usUsagePage: 1,
    usUsage: 2,
    dwFlags: RIDEV_INPUTSINK,
    hwndTarget: HWND(std::ptr::null_mut()),
};

fn register(device: RAWINPUTDEVICE) -> bool {
    // SAFETY: Reads one device description.
    unsafe { RegisterRawInputDevices(&[device], size_of::<RAWINPUTDEVICE>() as u32) }.is_ok()
}

fn tells_of_press(input: &RAWINPUT) -> bool {
    // SAFETY: The type says which part of the union is filled in.
    input.header.dwType == RIM_TYPEMOUSE.0
        && is_press(unsafe { input.data.mouse.Anonymous.Anonymous.usButtonFlags })
}

/// Whether a `WM_INPUT` message tells of a press.
pub(crate) fn message_is_press(lparam: LPARAM) -> bool {
    let mut input = RAWINPUT::default();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: Fills a local value of the given size.
    let read = unsafe {
        GetRawInputData(
            HRAWINPUT(lparam.0 as *mut _),
            RID_INPUT,
            Some((&raw mut input).cast()),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    read != u32::MAX && read != 0 && tells_of_press(&input)
}

/// Takes what the mouse did meanwhile out of this thread's queue, all at once. `None` if it did
/// nothing, otherwise whether a button was pressed.
pub(crate) fn take_waiting() -> Option<bool> {
    let mut found = None;
    // SAFETY: Fills a local array of the given size; only mice are listened to, so every entry is
    // one `RAWINPUT`.
    unsafe {
        while (GetQueueStatus(QS_RAWINPUT) >> 16) & QS_RAWINPUT.0 != 0 {
            let mut inputs = [RAWINPUT::default(); 64];
            let mut size = size_of_val(&inputs) as u32;
            let header = size_of::<RAWINPUTHEADER>() as u32;
            let read = GetRawInputBuffer(Some(inputs.as_mut_ptr()), &mut size, header);
            if read == 0 || read == u32::MAX {
                break;
            }
            let press = inputs.iter().take(read as usize).any(tells_of_press);
            found = Some(press || found == Some(true));
        }
    }
    found
}

/// Whether the pointer is over a window of TR Flow. Where such a window lets clicks through, as the
/// suggestions and the corners of the capsule do, Windows names the window below.
pub(crate) fn pointer_is_on_own_window() -> bool {
    let mut at = POINT::default();
    let mut process = 0;
    // SAFETY: Fills local values; a missing window is answered with 0.
    unsafe {
        if GetCursorPos(&mut at).is_err() {
            return false;
        }
        let window = GetAncestor(WindowFromPoint(at), GA_ROOT);
        GetWindowThreadProcessId(window, Some(&mut process));
        process == GetCurrentProcessId()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_button_counts_but_not_the_wheel() {
        // Left, right, middle, back, forward; then a release together with a press.
        for flags in [0x01, 0x04, 0x10, 0x40, 0x100, 0x02 | 0x04] {
            assert!(is_press(flags), "{flags:#x}");
        }
        // Movement, releases, wheel, horizontal wheel.
        for flags in [0, 0x02, 0x08, 0x20, 0x80, 0x200, 0x400, 0x800] {
            assert!(!is_press(flags), "{flags:#x}");
        }
    }

    #[test]
    fn only_keys_that_type_start_listening() {
        let none = Modifiers::default();
        // Backspace, Tab, Enter, space, 7, A, keypad 5, comma, text sent by another program.
        for vk in [0x08, 0x09, 0x0D, 0x20, 0x37, 0x41, 0x65, 0xBC, 0xE7] {
            assert!(key_types(vk, none), "{vk:#x}");
        }
        // Escape, arrows, Delete, F5, Shift, volume.
        for vk in [0x1B, 0x25, 0x28, 0x2E, 0x74, 0xA0, 0xAF] {
            assert!(!key_types(vk, none), "{vk:#x}");
        }
        let ctrl = Modifiers { ctrl: true, ..none };
        assert!(!key_types(0x41, ctrl));
        assert!(!key_types(0x41, Modifiers { alt: true, ..none }));
        assert!(!key_types(0x41, Modifiers { win: true, ..none }));
        assert!(key_types(0x41, Modifiers { shift: true, ..none }));
        assert!(key_types(0x51, Modifiers { alt: true, alt_gr: true, ..ctrl }));
    }

    #[test]
    fn listens_from_a_key_to_the_next_press() {
        let watch = ClickWatch::default();
        assert!(!watch.is_on());
        assert!(watch.key(|| true));
        assert!(watch.is_on());
        assert!(watch.key(|| panic!("already listening")));

        let mut stopped = 0;
        watch.stop(|| stopped += 1);
        watch.stop(|| stopped += 1);
        assert_eq!(stopped, 1);
        assert!(!watch.is_on());
        assert!(watch.key(|| true));
        assert!(watch.is_on());
    }

    #[test]
    fn does_not_listen_where_nothing_is_remembered() {
        let watch = ClickWatch::default();
        assert!(watch.set_needed(false));
        assert!(!watch.set_needed(false));
        assert!(watch.key(|| panic!("not needed")));
        assert!(!watch.is_on());

        // The next window may be a text field.
        watch.focus_changed(|| {});
        watch.key(|| true);
        assert!(watch.is_on());
        let mut stopped = false;
        watch.focus_changed(|| stopped = true);
        assert!(stopped && !watch.is_on());
    }

    #[test]
    fn does_not_listen_while_paused_whatever_comes_to_the_front() {
        let watch = ClickWatch::default();
        assert!(watch.set_allowed(false));
        assert!(!watch.set_allowed(false));
        watch.focus_changed(|| {});
        assert!(watch.key(|| panic!("paused")));
        assert!(!watch.is_needed());
        watch.set_needed(true);
        assert!(!watch.is_needed());
        assert!(watch.set_allowed(true));
        assert!(watch.is_needed());
        watch.key(|| true);
        assert!(watch.is_on());
    }

    #[test]
    fn presses_missed_while_windows_refuses_are_admitted() {
        let watch = ClickWatch::default();
        assert!(!watch.key(|| false));
        assert!(!watch.key(|| false));
        // It works again, but nobody knows what happened before this key.
        assert!(!watch.key(|| true));
        assert!(watch.key(|| true));
    }
}
