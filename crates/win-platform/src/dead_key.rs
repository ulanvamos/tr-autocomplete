//! Turkish Q/F Dead-Key & AltGr decoder built on `ToUnicodeEx` (flag `0x04`).
//!
//! Passing flag `0x04` ("do not change keyboard state") to `ToUnicodeEx` ensures we never
//! corrupt Windows' internal kernel dead-key buffer, while maintaining our own deterministic
//! local dead-key state machine for Turkish circumflex (`^` -> `â/Â/î/Î/û/Û`) and common
//! Latin diacritics.

use core_types::Modifiers;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyboardLayout, ToUnicodeEx, HKL, VK_CAPITAL, VK_CONTROL, VK_LCONTROL, VK_LMENU,
    VK_LSHIFT, VK_MENU, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_SHIFT,
};

/// Flag `0x04` for `ToUnicodeEx` (Windows 10 1607+): do not modify kernel keyboard state.
pub const TO_UNICODE_NO_STATE_CHANGE: u32 = 0x04;

/// Detailed keyboard modifier snapshot tracked lock-free by the keyboard hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModifierState {
    pub lshift: bool,
    pub rshift: bool,
    pub lctrl: bool,
    pub rctrl: bool,
    pub lalt: bool,
    pub ralt: bool,
    pub lwin: bool,
    pub rwin: bool,
    pub caps_lock: bool,
}

impl ModifierState {
    /// Converts this detailed snapshot into the shared [`Modifiers`] contract.
    ///
    /// On Windows Turkish Q/F layouts, `AltGr` is reported as `LCtrl + RAlt` (or `RAlt`
    /// alone on some remappers).
    #[inline]
    pub fn to_modifiers(&self) -> Modifiers {
        let alt_gr = (self.lctrl && self.ralt) || self.ralt;
        let shift = self.lshift || self.rshift;
        // When AltGr is held, Windows synthesizes LCtrl alongside RAlt; treat that as AltGr
        // rather than a command Ctrl shortcut unless RCtrl is also pressed.
        let ctrl = if self.lctrl && self.ralt && !self.rctrl {
            false
        } else {
            self.lctrl || self.rctrl
        };
        let alt = self.lalt || (self.ralt && !alt_gr);
        let win = self.lwin || self.rwin;
        Modifiers {
            shift,
            ctrl,
            alt,
            alt_gr,
            win,
        }
    }

    /// Synthesizes a 256-byte Win32 `key_state` array suitable for `ToUnicodeEx`.
    ///
    /// High bit (`0x80`) indicates a key is currently pressed; low bit (`0x01`) indicates a
    /// toggled state (e.g. Caps Lock). When `ralt` is pressed without `lctrl`, `VK_CONTROL`
    /// and `VK_MENU` are both set to emulate standard Windows `AltGr` translation.
    pub fn synthesize_key_state(&self) -> [u8; 256] {
        let mut state = [0u8; 256];
        const DOWN: u8 = 0x80;
        const TOGGLED: u8 = 0x01;

        if self.lshift {
            state[VK_LSHIFT.0 as usize] = DOWN;
            state[VK_SHIFT.0 as usize] = DOWN;
        }
        if self.rshift {
            state[VK_RSHIFT.0 as usize] = DOWN;
            state[VK_SHIFT.0 as usize] = DOWN;
        }
        if self.lctrl {
            state[VK_LCONTROL.0 as usize] = DOWN;
            state[VK_CONTROL.0 as usize] = DOWN;
        }
        if self.rctrl {
            state[VK_RCONTROL.0 as usize] = DOWN;
            state[VK_CONTROL.0 as usize] = DOWN;
        }
        if self.lalt {
            state[VK_LMENU.0 as usize] = DOWN;
            state[VK_MENU.0 as usize] = DOWN;
        }
        if self.ralt {
            state[VK_RMENU.0 as usize] = DOWN;
            state[VK_MENU.0 as usize] = DOWN;
            // Windows AltGr is represented as LCtrl + RAlt in ToUnicodeEx state tables.
            state[VK_LCONTROL.0 as usize] = DOWN;
            state[VK_CONTROL.0 as usize] = DOWN;
        }
        if self.caps_lock {
            state[VK_CAPITAL.0 as usize] = TOGGLED;
        }
        state
    }
}

/// Output produced by feeding a key event into [`DeadKeyDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeadKeyOutcome {
    /// Key produced no character (e.g. pure modifier or non-character key).
    None,
    /// Key armed a dead key (e.g. `^`); wait for the next keystroke to compose.
    PendingDeadKey(char),
    /// Key produced final composed or plain UTF-8 text (NFC).
    Text(String),
}

/// Stateful Turkish Q/F dead-key and AltGr decoder.
#[derive(Debug, Default, Clone)]
pub struct DeadKeyDecoder {
    pending_dead_key: Option<char>,
}

impl DeadKeyDecoder {
    /// Creates a new decoder with no pending dead key.
    pub fn new() -> Self {
        Self {
            pending_dead_key: None,
        }
    }

    /// Returns the currently pending dead-key character, if any.
    #[inline]
    pub fn pending(&self) -> Option<char> {
        self.pending_dead_key
    }

    /// Clears any pending dead-key state (e.g. on focus change, Backspace, or navigation).
    #[inline]
    pub fn reset(&mut self) {
        self.pending_dead_key = None;
    }

    /// Translates a Win32 key-down event using `ToUnicodeEx(..., 0x04)` and the keyboard layout
    /// of `foreground_thread_id` (0 queries the calling thread's layout).
    pub fn decode_win32_key(
        &mut self,
        vk_code: u32,
        scan_code: u32,
        modifiers: &ModifierState,
        foreground_thread_id: u32,
    ) -> DeadKeyOutcome {
        let key_state = modifiers.synthesize_key_state();
        let hkl: HKL = unsafe { GetKeyboardLayout(foreground_thread_id) };
        let mut utf16_buf = [0u16; 8];

        // SAFETY: `key_state` is 256 bytes, `utf16_buf` is valid writable memory, and flag
        // `0x04` instructs Windows not to mutate kernel dead-key state.
        let rc = unsafe {
            ToUnicodeEx(
                vk_code,
                scan_code,
                &key_state,
                &mut utf16_buf,
                TO_UNICODE_NO_STATE_CHANGE,
                hkl,
            )
        };

        if rc == 0 {
            return DeadKeyOutcome::None;
        }

        if rc < 0 {
            // Negative return value indicates a dead key; the dead-key symbol itself is written
            // into `utf16_buf[0]` (length `-rc` or 1).
            let dead_len = (-rc).min(utf16_buf.len() as i32) as usize;
            let dead_str = String::from_utf16_lossy(&utf16_buf[..dead_len.max(1)]);
            if let Some(dead_ch) = dead_str.chars().next() {
                return self.feed_dead_key(dead_ch);
            }
            return DeadKeyOutcome::None;
        }

        let len = (rc as usize).min(utf16_buf.len());
        let text = String::from_utf16_lossy(&utf16_buf[..len]);
        self.feed_text(&text)
    }

    /// Feeds a dead-key press (such as `'^'`, `'¨'`, `'´'`, `` '`' ``, `'~'`) into the local
    /// state machine.
    ///
    /// Pressing the same dead key twice flushes the literal dead-key spacing character (e.g.
    /// `^` + `^` -> `^^` on Windows, or `^` + space -> `^`). Pressing two different dead keys
    /// flushes both in sequence.
    pub fn feed_dead_key(&mut self, dead_key: char) -> DeadKeyOutcome {
        let canonical = canonicalize_dead_key(dead_key);
        if let Some(prev) = self.pending_dead_key.take() {
            let mut out = String::with_capacity(4);
            out.push(prev);
            out.push(canonical);
            DeadKeyOutcome::Text(out)
        } else {
            self.pending_dead_key = Some(canonical);
            DeadKeyOutcome::PendingDeadKey(canonical)
        }
    }

    /// Feeds decoded non-dead text (typically a single character) into the local dead-key state
    /// machine, composing Turkish circumflex (`^` + `a/A/i/I/İ/ı/u/U` -> `â/Â/î/Î/û/Û`) and
    /// standard Latin dead-key combinations into NFC form.
    pub fn feed_text(&mut self, text: &str) -> DeadKeyOutcome {
        if text.is_empty() {
            return DeadKeyOutcome::None;
        }

        let Some(dead) = self.pending_dead_key.take() else {
            return DeadKeyOutcome::Text(text.to_string());
        };

        let mut chars = text.chars();
        let Some(first) = chars.next() else {
            return DeadKeyOutcome::Text(dead.to_string());
        };

        // Space after a dead key emits the standalone spacing character (standard Windows rule).
        if first == ' ' && chars.as_str().is_empty() {
            return DeadKeyOutcome::Text(dead.to_string());
        }

        if let Some(composed) = compose_dead_key(dead, first) {
            let mut out = String::with_capacity(text.len() + 2);
            out.push(composed);
            out.push_str(chars.as_str());
            DeadKeyOutcome::Text(out)
        } else {
            let mut out = String::with_capacity(text.len() + 4);
            out.push(dead);
            out.push_str(text);
            DeadKeyOutcome::Text(out)
        }
    }
}

/// Normalizes combining diacritic codepoints returned by some layouts into their spacing
/// dead-key equivalents.
#[inline]
fn canonicalize_dead_key(ch: char) -> char {
    match ch {
        '\u{0302}' | 'ˆ' => '^',
        '\u{0300}' => '`',
        '\u{0301}' => '´',
        '\u{0308}' => '¨',
        '\u{0303}' | '˜' => '~',
        '\u{0327}' => '¸',
        '\u{0306}' => '˘',
        other => other,
    }
}

/// Composes a dead key and base character into its Turkish-aware NFC precomposed character.
///
/// Crucially, for Turkish circumflex `'^'`, both ASCII `'I'` and Turkish dotted `'İ'` compose
/// to `'Î'`, and both `'i'` and dotless `'ı'` compose to `'î'`.
pub fn compose_dead_key(dead: char, base: char) -> Option<char> {
    match canonicalize_dead_key(dead) {
        '^' => match base {
            'a' => Some('â'),
            'A' => Some('Â'),
            'e' => Some('ê'),
            'E' => Some('Ê'),
            'i' | 'ı' => Some('î'),
            'I' | 'İ' => Some('Î'),
            'o' => Some('ô'),
            'O' => Some('Ô'),
            'u' => Some('û'),
            'U' => Some('Û'),
            'c' => Some('ĉ'),
            'C' => Some('Ĉ'),
            'g' => Some('ĝ'),
            'G' => Some('Ĝ'),
            'h' => Some('ĥ'),
            'H' => Some('Ĥ'),
            'j' => Some('ĵ'),
            'J' => Some('Ĵ'),
            's' => Some('ŝ'),
            'S' => Some('Ŝ'),
            'w' => Some('ŵ'),
            'W' => Some('Ŵ'),
            'y' => Some('ŷ'),
            'Y' => Some('Ŷ'),
            _ => None,
        },
        '¨' => match base {
            'a' => Some('ä'),
            'A' => Some('Ä'),
            'e' => Some('ë'),
            'E' => Some('Ë'),
            'i' | 'ı' => Some('ï'),
            'I' | 'İ' => Some('Ï'),
            'o' => Some('ö'),
            'O' => Some('Ö'),
            'u' => Some('ü'),
            'U' => Some('Ü'),
            'y' => Some('ÿ'),
            'Y' => Some('Ÿ'),
            _ => None,
        },
        '´' => match base {
            'a' => Some('á'),
            'A' => Some('Á'),
            'e' => Some('é'),
            'E' => Some('É'),
            'i' | 'ı' => Some('í'),
            'I' | 'İ' => Some('Í'),
            'o' => Some('ó'),
            'O' => Some('Ó'),
            'u' => Some('ú'),
            'U' => Some('Ú'),
            'y' => Some('ý'),
            'Y' => Some('Ý'),
            'c' => Some('ć'),
            'C' => Some('Ć'),
            's' => Some('ś'),
            'S' => Some('Ś'),
            'z' => Some('ź'),
            'Z' => Some('Ź'),
            _ => None,
        },
        '`' => match base {
            'a' => Some('à'),
            'A' => Some('À'),
            'e' => Some('è'),
            'E' => Some('È'),
            'i' | 'ı' => Some('ì'),
            'I' | 'İ' => Some('Ì'),
            'o' => Some('ò'),
            'O' => Some('Ò'),
            'u' => Some('ù'),
            'U' => Some('Ù'),
            _ => None,
        },
        '~' => match base {
            'a' => Some('ã'),
            'A' => Some('Ã'),
            'n' => Some('ñ'),
            'N' => Some('Ñ'),
            'o' => Some('õ'),
            'O' => Some('Õ'),
            'i' | 'ı' => Some('ĩ'),
            'I' | 'İ' => Some('Ĩ'),
            'u' => Some('ũ'),
            'U' => Some('Ũ'),
            _ => None,
        },
        '¸' => match base {
            'c' => Some('ç'),
            'C' => Some('Ç'),
            's' => Some('ş'),
            'S' => Some('Ş'),
            _ => None,
        },
        '˘' => match base {
            'g' => Some('ğ'),
            'G' => Some('Ğ'),
            'a' => Some('ă'),
            'A' => Some('Ă'),
            'u' => Some('ŭ'),
            'U' => Some('Ŭ'),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_sequence(dec: &mut DeadKeyDecoder, steps: &[Result<&str, char>]) -> String {
        let mut out = String::new();
        for step in steps {
            let outcome = match step {
                Err(dead) => dec.feed_dead_key(*dead),
                Ok(text) => dec.feed_text(text),
            };
            if let DeadKeyOutcome::Text(s) = outcome {
                out.push_str(&s);
            }
        }
        out
    }

    #[test]
    fn turkish_circumflex_words_hal_kar_hikaye() {
        let mut dec = DeadKeyDecoder::new();

        // hâl
        let hal = type_sequence(&mut dec, &[Ok("h"), Err('^'), Ok("a"), Ok("l")]);
        assert_eq!(hal, "hâl");
        assert_eq!(dec.pending(), None);

        // kâr
        let kar = type_sequence(&mut dec, &[Ok("k"), Err('^'), Ok("a"), Ok("r")]);
        assert_eq!(kar, "kâr");

        // hikâye
        let hikaye = type_sequence(
            &mut dec,
            &[Ok("h"), Ok("i"), Ok("k"), Err('^'), Ok("a"), Ok("y"), Ok("e")],
        );
        assert_eq!(hikaye, "hikâye");
    }

    #[test]
    fn turkish_circumflex_all_vowels_including_dotted_and_dotless_i() {
        let mut dec = DeadKeyDecoder::new();

        for (base, expected) in [
            ("a", "â"),
            ("A", "Â"),
            ("i", "î"),
            ("ı", "î"),
            ("I", "Î"),
            ("İ", "Î"),
            ("u", "û"),
            ("U", "Û"),
        ] {
            assert_eq!(dec.feed_dead_key('^'), DeadKeyOutcome::PendingDeadKey('^'));
            assert_eq!(dec.feed_text(base), DeadKeyOutcome::Text(expected.into()));
        }
    }

    #[test]
    fn dead_key_non_composable_and_space_and_double_press() {
        let mut dec = DeadKeyDecoder::new();

        // ^ + space -> literal ^
        assert_eq!(dec.feed_dead_key('^'), DeadKeyOutcome::PendingDeadKey('^'));
        assert_eq!(dec.feed_text(" "), DeadKeyOutcome::Text("^".into()));

        // ^ + k -> "^k"
        assert_eq!(dec.feed_dead_key('^'), DeadKeyOutcome::PendingDeadKey('^'));
        assert_eq!(dec.feed_text("k"), DeadKeyOutcome::Text("^k".into()));

        // ^ + ^ -> "^^"
        assert_eq!(dec.feed_dead_key('^'), DeadKeyOutcome::PendingDeadKey('^'));
        assert_eq!(dec.feed_dead_key('^'), DeadKeyOutcome::Text("^^".into()));
    }

    #[test]
    fn modifier_state_synthesizes_altgr_and_caps_lock() {
        let m = ModifierState {
            lctrl: true,
            ralt: true,
            caps_lock: true,
            ..Default::default()
        };
        let mods = m.to_modifiers();
        assert!(mods.alt_gr);
        assert!(!mods.ctrl);
        assert!(!mods.alt);

        let key_state = m.synthesize_key_state();
        assert_eq!(key_state[VK_LCONTROL.0 as usize], 0x80);
        assert_eq!(key_state[VK_CONTROL.0 as usize], 0x80);
        assert_eq!(key_state[VK_RMENU.0 as usize], 0x80);
        assert_eq!(key_state[VK_MENU.0 as usize], 0x80);
        assert_eq!(key_state[VK_CAPITAL.0 as usize], 0x01);
    }
}
