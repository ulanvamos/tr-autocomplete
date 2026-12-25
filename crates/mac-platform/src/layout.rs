//! From key codes to letters, with the keyboard layout the user has chosen.
//!
//! macOS answers questions about the layout only on the main thread, so a copy of the layout table is
//! kept here and renewed whenever the user switches it. Translating with the copy works anywhere.

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, RwLock};

use core_types::keys::{
    ModifierState, VK_BACK, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_INSERT, VK_LEFT,
    VK_NEXT, VK_PRIOR, VK_RETURN, VK_RIGHT, VK_SPACE, VK_TAB, VK_UP,
};

use crate::ffi::{
    CFDataGetBytePtr, CFDataGetLength, CFTypeRef, Cf, LMGetKbdType,
    TISCopyCurrentKeyboardLayoutInputSource, TISGetInputSourceProperty, UCKeyTranslate,
    kTISPropertyUnicodeKeyLayoutData,
};

/// A copy of a `UCKeyboardLayout`, aligned for its 32-bit fields.
#[derive(Debug)]
pub struct Layout {
    words: Vec<u64>,
    keyboard: u32,
}

static CURRENT: RwLock<Option<Arc<Layout>>> = RwLock::new(None);

/// The layout in use, `None` until the first [`renew`].
#[must_use]
pub fn current() -> Option<Arc<Layout>> {
    CURRENT.read().ok()?.clone()
}

/// Copies the layout in use. Only for the main thread.
pub fn renew(_main: objc2::MainThreadMarker) {
    // SAFETY: Called on the main thread, as the input source functions demand.
    let layout = unsafe {
        Cf::owned(TISCopyCurrentKeyboardLayoutInputSource())
            .and_then(|source| Layout::of_source(source.raw()))
    };
    if let (Some(layout), Ok(mut current)) = (layout, CURRENT.write()) {
        *current = Some(Arc::new(layout));
    }
}

const KEY_DOWN: u16 = 0;
const NO_DEAD_KEYS: u32 = 1;

impl Layout {
    /// # Safety
    /// `source` is a live input source and this is the main thread.
    unsafe fn of_source(source: CFTypeRef) -> Option<Self> {
        let data = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData);
        if data.is_null() {
            return None;
        }
        let len = usize::try_from(CFDataGetLength(data)).ok()?;
        let mut words = vec![0u64; len.div_ceil(8)];
        ptr::copy_nonoverlapping(CFDataGetBytePtr(data), words.as_mut_ptr().cast::<u8>(), len);
        Some(Self { words, keyboard: u32::from(LMGetKbdType()) })
    }

    fn translate(&self, code: u16, modifiers: u32, options: u32, dead: &mut u32) -> String {
        let mut buf = [0u16; 8];
        let mut len = 0;
        // SAFETY: `words` holds a complete layout table and `buf` has the length passed along.
        let status = unsafe {
            UCKeyTranslate(
                self.words.as_ptr().cast::<c_void>(),
                code,
                KEY_DOWN,
                modifiers,
                self.keyboard,
                options,
                dead,
                buf.len(),
                &mut len,
                buf.as_mut_ptr(),
            )
        };
        if status != 0 {
            *dead = 0;
            return String::new();
        }
        if len > 0 {
            // Text has come out, so no accent waits any more; macOS may leave its state behind.
            *dead = 0;
        }
        String::from_utf16_lossy(&buf[..len.min(buf.len())])
    }

    /// The Windows key number of a letter or digit key, by what is printed on it.
    fn letter_vk(&self, code: u16) -> Option<u16> {
        let ch = self.translate(code, 0, NO_DEAD_KEYS, &mut 0).chars().next()?;
        let ch = ch.to_ascii_uppercase();
        ch.is_ascii_alphanumeric().then_some(ch as u16)
    }
}

/// Follows what the user types, dead keys included.
#[derive(Debug, Default)]
pub struct Decoder {
    dead: u32,
}

impl Decoder {
    pub fn reset(&mut self) {
        self.dead = 0;
    }

    /// Whether an accent waits for its letter.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.dead != 0
    }

    /// The text a key press adds; empty for a dead key.
    pub fn decode(&mut self, layout: &Layout, code: u16, held: &ModifierState) -> String {
        // The bits of Carbon's `EventRecord.modifiers`, shifted down by eight.
        let bit = |on: bool, bit: u32| if on { bit } else { 0 };
        let modifiers = bit(held.lshift || held.rshift, 0x02)
            | bit(held.caps_lock, 0x04)
            | bit(held.lalt || held.ralt, 0x08);
        layout.translate(code, modifiers, 0, &mut self.dead)
    }
}

/// The Windows number of a key, which is how the rest of TR Flow knows it; 0 if it has none here.
#[must_use]
pub fn vk_of(code: u16) -> u16 {
    match code {
        36 | 76 => VK_RETURN,
        48 => VK_TAB,
        49 => VK_SPACE,
        51 => VK_BACK,
        53 => VK_ESCAPE,
        114 => VK_INSERT,
        115 => VK_HOME,
        116 => VK_PRIOR,
        117 => VK_DELETE,
        119 => VK_END,
        121 => VK_NEXT,
        123 => VK_LEFT,
        124 => VK_RIGHT,
        125 => VK_DOWN,
        126 => VK_UP,
        // F1 to F20.
        122 => 0x70,
        120 => 0x71,
        99 => 0x72,
        118 => 0x73,
        96 => 0x74,
        97 => 0x75,
        98 => 0x76,
        100 => 0x77,
        101 => 0x78,
        109 => 0x79,
        103 => 0x7A,
        111 => 0x7B,
        105 => 0x7C,
        107 => 0x7D,
        113 => 0x7E,
        106 => 0x7F,
        64 => 0x80,
        79 => 0x81,
        80 => 0x82,
        90 => 0x83,
        _ => current().and_then(|l| l.letter_vk(code)).unwrap_or(0),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ffi::{
        kTISPropertyInputSourceID, CFArrayGetCount, CFArrayGetValueAtIndex,
        TISCreateInputSourceList,
    };

    /// A layout that comes with macOS, by its identifier. `None` off the main thread's reach.
    pub fn installed(id: &str) -> Option<Layout> {
        let id = id.to_string();
        crate::on_main_for_tests(move || {
            // SAFETY: Runs on the main thread; the list outlives the sources taken from it.
            unsafe {
                let list = Cf::owned(TISCreateInputSourceList(ptr::null(), 1))?;
                (0..CFArrayGetCount(list.raw())).find_map(|i| {
                    let source = CFArrayGetValueAtIndex(list.raw(), i);
                    let name = Cf::retained(TISGetInputSourceProperty(
                        source,
                        kTISPropertyInputSourceID,
                    ))?;
                    (name.to_text()? == id).then(|| Layout::of_source(source)).flatten()
                })
            }
        })
    }

    fn keys(layout: &Layout, presses: &[(u16, bool, bool)]) -> String {
        let mut decoder = Decoder::default();
        presses
            .iter()
            .map(|&(code, shift, option)| {
                let held = ModifierState { lshift: shift, lalt: option, ..Default::default() };
                decoder.decode(layout, code, &held)
            })
            .collect()
    }

    #[test]
    fn turkish_q_types_turkish_letters() {
        let layout = installed("com.apple.keylayout.Turkish-QWERTY-PC").expect("Turkish Q layout");
        // The keys right of P and L, and I in both cases.
        assert_eq!(keys(&layout, &[(33, false, false), (30, false, false)]), "ğü");
        assert_eq!(keys(&layout, &[(41, false, false), (39, false, false)]), "şi");
        assert_eq!(keys(&layout, &[(34, false, false), (34, true, false)]), "ıI");
        assert_eq!(keys(&layout, &[(39, true, false)]), "İ");
        assert_eq!(layout.letter_vk(11), Some(u16::from(b'B')));
    }

    #[test]
    fn a_dead_key_joins_the_next_letter() {
        let layout = installed("com.apple.keylayout.US").expect("US layout");
        let mut decoder = Decoder::default();
        let option = ModifierState { lalt: true, ..Default::default() };
        // Option + I is the circumflex there.
        assert_eq!(decoder.decode(&layout, 34, &option), "");
        assert!(decoder.is_pending());
        assert_eq!(decoder.decode(&layout, 0, &ModifierState::default()), "â");
        assert!(!decoder.is_pending());
        assert_eq!(decoder.decode(&layout, 0, &ModifierState::default()), "a");
    }

    #[test]
    fn keys_without_letters_have_their_windows_numbers() {
        assert_eq!((vk_of(124), vk_of(126), vk_of(100)), (VK_RIGHT, VK_UP, 0x77));
        assert_eq!((vk_of(36), vk_of(76), vk_of(51)), (VK_RETURN, VK_RETURN, VK_BACK));
    }
}
