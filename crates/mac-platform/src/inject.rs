//! Types accepted text into the application that has the focus.

use std::ptr;
use std::thread;
use std::time::Duration;

use core_types::CoreError;

use crate::ffi::{
    CGEventCreateKeyboardEvent, CGEventKeyboardSetUnicodeString, CGEventPost, CGEventSetFlags,
    CGEventSetIntegerValueField, Cf, FIELD_USER_DATA, TAP_SESSION,
};

/// Marks the keys TR Flow presses itself, so that the event tap lets them pass unread.
pub const OUR_MAGIC_TAG: i64 = 0x5452_4143_4B31_0001;

/// Pause after every key. All at once, applications that work through their keys later mix them up.
const KEY_GAP: Duration = Duration::from_millis(6);

const CODE_BACKSPACE: u16 = 51;

/// One press and release. Without `text` it is the key itself.
fn key(code: u16, text: Option<char>) -> Option<[Cf; 2]> {
    let make = |down| {
        // SAFETY: Creates an event this value owns; `units` outlives the call that copies it.
        unsafe {
            let event = Cf::owned(CGEventCreateKeyboardEvent(ptr::null(), code, down))?;
            if let Some(ch) = text {
                let mut buf = [0u16; 2];
                let units = ch.encode_utf16(&mut buf);
                CGEventKeyboardSetUnicodeString(event.raw(), units.len(), units.as_ptr());
            }
            // The user may still hold the modifier of the accept key: it is not meant for this.
            CGEventSetFlags(event.raw(), 0);
            CGEventSetIntegerValueField(event.raw(), FIELD_USER_DATA, OUR_MAGIC_TAG);
            Some(event)
        }
    };
    Some([make(true)?, make(false)?])
}

/// Deletes `backspaces` characters and types `replacement`. Stops with an error once `target` gives
/// another answer than at the start: the rest was not meant for that application.
pub fn inject_replace(
    backspaces: usize,
    replacement: &str,
    target: impl Fn() -> isize,
) -> Result<(), CoreError> {
    let deletions = std::iter::repeat_n(None, backspaces);
    let presses = deletions.chain(replacement.chars().map(Some));
    let start = target();
    let mut presses = presses.peekable();
    while let Some(text) = presses.next() {
        if target() != start {
            return Err(CoreError::Platform("another program came to the front while typing".into()));
        }
        let code = if text.is_none() { CODE_BACKSPACE } else { 0 };
        let events = key(code, text)
            .ok_or_else(|| CoreError::Platform("CGEventCreateKeyboardEvent failed".into()))?;
        for event in &events {
            // SAFETY: Posts a complete event.
            unsafe { CGEventPost(TAP_SESSION, event.raw()) };
        }
        if presses.peek().is_some() {
            thread::sleep(KEY_GAP);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{CGEventGetFlags, CGEventGetIntegerValueField, FIELD_KEYCODE};

    #[test]
    fn typed_keys_carry_the_tag_and_no_modifier() {
        for event in key(CODE_BACKSPACE, None).unwrap().iter().chain(&key(0, Some('ğ')).unwrap()) {
            // SAFETY: The event is alive.
            unsafe {
                assert_eq!(CGEventGetIntegerValueField(event.raw(), FIELD_USER_DATA), OUR_MAGIC_TAG);
                assert_eq!(CGEventGetFlags(event.raw()), 0);
            }
        }
        let [down, _] = key(CODE_BACKSPACE, None).unwrap();
        // SAFETY: As above.
        assert_eq!(unsafe { CGEventGetIntegerValueField(down.raw(), FIELD_KEYCODE) }, 51);
    }

    #[test]
    fn nothing_more_is_typed_once_another_program_is_in_front() {
        let calls = std::cell::Cell::new(0);
        let target = || {
            calls.set(calls.get() + 1);
            isize::from(calls.get() > 1)
        };
        assert!(inject_replace(1, "a", target).is_err());
    }
}
