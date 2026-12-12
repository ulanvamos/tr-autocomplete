//! Single canonical NFC-normalized, grapheme-safe shadow input buffer.

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

use crate::tr_unicode::{is_apostrophe, tokenize_turkish};
use crate::types::AcceptedEdit;

/// Maximum number of characters retained in the rolling shadow buffer.
const MAX_BUFFER_CHARS: usize = 512;

/// Canonical shadow input buffer tracking typed text, word boundaries, Turkish word-internal
/// apostrophes, desync state, and atomic 1-Backspace Undo metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputState {
    buffer: String,
    desynced: bool,
    last_accepted: Option<AcceptedEdit>,
}

impl InputState {
    /// Creates an empty, synchronized `InputState`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an `InputState` pre-populated with NFC-normalized text.
    pub fn from_text(text: &str) -> Self {
        let mut state = Self::new();
        state.set_synced_text(text);
        state
    }

    /// Returns the raw NFC-normalized shadow buffer contents.
    #[inline]
    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    /// Returns `true` if the buffer is currently desynchronized (e.g. after arrow-key or mouse
    /// cursor movement) and waiting for a word boundary or explicit resync.
    #[inline]
    pub fn is_desynced(&self) -> bool {
        self.desynced
    }

    /// Returns `true` if an accepted edit is ready for atomic 1-Backspace Undo.
    #[inline]
    pub fn has_pending_undo(&self) -> bool {
        self.last_accepted.is_some()
    }

    /// Replaces the shadow buffer with verified text (e.g. read from UI Automation) and marks
    /// the state synchronized.
    pub fn set_synced_text(&mut self, text: &str) {
        self.buffer = text.nfc().collect();
        self.trim_to_capacity();
        self.desynced = false;
        self.last_accepted = None;
    }

    /// Appends typed text to the shadow buffer (NFC-normalized).
    ///
    /// If the buffer is desynchronized, characters are ignored until a word boundary
    /// (non-alphanumeric, non-apostrophe character such as space or punctuation) arrives,
    /// at which point synchronization resumes cleanly from the boundary.
    pub fn push_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.last_accepted = None;

        for ch in text.nfc() {
            if self.desynced {
                if !ch.is_alphanumeric() && !is_apostrophe(ch) {
                    self.desynced = false;
                    self.buffer.clear();
                    self.buffer.push(ch);
                }
                continue;
            }
            self.buffer.push(ch);
        }

        // Re-normalize trailing combining marks with the preceding base character into NFC.
        if !self.buffer.is_empty() {
            let nfc: String = self.buffer.nfc().collect();
            self.buffer = nfc;
            self.trim_to_capacity();
        }
    }

    /// Appends a single character to the shadow buffer.
    pub fn push_char(&mut self, ch: char) {
        let mut buf = [0u8; 4];
        self.push_text(ch.encode_utf8(&mut buf));
    }

    /// Deletes a single extended grapheme cluster from the end of the shadow buffer.
    pub fn backspace(&mut self) {
        self.last_accepted = None;
        if self.desynced || self.buffer.is_empty() {
            return;
        }
        if let Some((idx, _)) = self.buffer.grapheme_indices(true).next_back() {
            self.buffer.truncate(idx);
        }
    }

    /// Deletes the trailing word (preserving Turkish word-internal apostrophes as part of
    /// that word), consuming any trailing whitespace first.
    pub fn ctrl_backspace(&mut self) {
        self.last_accepted = None;
        if self.desynced || self.buffer.is_empty() {
            return;
        }

        // 1. Strip trailing whitespace.
        while let Some((idx, g)) = self.buffer.grapheme_indices(true).next_back() {
            if g.chars().all(char::is_whitespace) {
                self.buffer.truncate(idx);
            } else {
                break;
            }
        }

        if self.buffer.is_empty() {
            return;
        }

        // 2. If ending on a word (including internal apostrophes), strip the entire word.
        let cur_word_len = self.current_word().len();
        if cur_word_len > 0 {
            let new_len = self.buffer.len() - cur_word_len;
            self.buffer.truncate(new_len);
            return;
        }

        // 3. Otherwise strip trailing punctuation run.
        while let Some((idx, g)) = self.buffer.grapheme_indices(true).next_back() {
            if g.chars()
                .all(|c| !c.is_whitespace() && !c.is_alphanumeric())
            {
                self.buffer.truncate(idx);
            } else {
                break;
            }
        }
    }

    /// Returns the currently active word at the end of the buffer, or `""` if at a word
    /// boundary or desynced.
    ///
    /// Preserves word-internal apostrophes between alphanumerics (e.g. `"istanbul'da"`,
    /// `"docker'ı"`, `"2026'da"`) as well as a trailing apostrophe immediately following an
    /// alphanumeric character (e.g. `"istanbul'"`) so Turkish suffix completions trigger.
    pub fn current_word(&self) -> &str {
        if self.desynced || self.buffer.is_empty() {
            return "";
        }

        let chars: Vec<(usize, char)> = self.buffer.char_indices().collect();
        let len = chars.len();
        let last_ch = chars[len - 1].1;

        let valid_end = if last_ch.is_alphanumeric() {
            true
        } else if is_apostrophe(last_ch) {
            len >= 2 && chars[len - 2].1.is_alphanumeric()
        } else {
            false
        };

        if !valid_end {
            return "";
        }

        let mut start_idx = len - 1;
        while start_idx > 0 {
            let prev_ch = chars[start_idx - 1].1;
            if prev_ch.is_alphanumeric() {
                start_idx -= 1;
            } else if is_apostrophe(prev_ch) {
                let before_prev_alnum = start_idx >= 2 && chars[start_idx - 2].1.is_alphanumeric();
                let cur_alnum = chars[start_idx].1.is_alphanumeric();
                if before_prev_alnum && cur_alnum {
                    start_idx -= 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        let start_byte = chars[start_idx].0;
        &self.buffer[start_byte..]
    }

    /// Returns up to the last `n` completed words preceding `current_word()` in chronological
    /// order (`[oldest, ..., most_recent]`).
    ///
    /// Preserves Turkish word-internal apostrophes and normalizes apostrophes to ASCII `'`.
    pub fn previous_words(&self, n: usize) -> Vec<String> {
        if n == 0 || self.desynced || self.buffer.is_empty() {
            return Vec::new();
        }

        let cur = self.current_word();
        let prefix_len = self.buffer.len() - cur.len();
        let mut tokens = tokenize_turkish(&self.buffer[..prefix_len]);
        if tokens.len() > n {
            let drop_count = tokens.len() - n;
            tokens.drain(0..drop_count);
        }
        tokens
    }

    /// Returns `true` when the cursor is not inside a word (empty buffer or preceded by
    /// whitespace/punctuation) and the state is synchronized.
    #[inline]
    pub fn is_at_word_boundary(&self) -> bool {
        !self.desynced && self.current_word().is_empty()
    }

    /// Applies an accepted suggestion to the shadow buffer and remembers it for atomic
    /// 1-Backspace Undo via [`Self::pop_atomic_undo`].
    pub fn record_accepted(&mut self, edit: AcceptedEdit) {
        if !self.desynced {
            for _ in 0..edit.replaced_chars {
                if let Some((idx, _)) = self.buffer.grapheme_indices(true).next_back() {
                    self.buffer.truncate(idx);
                } else {
                    break;
                }
            }
            let inserted_nfc: String = edit.inserted_text.nfc().collect();
            self.buffer.push_str(&inserted_nfc);
            let nfc: String = self.buffer.nfc().collect();
            self.buffer = nfc;
            self.trim_to_capacity();
        }
        self.last_accepted = Some(edit);
    }

    /// Pops the pending [`AcceptedEdit`] and atomically reverts the shadow buffer back to
    /// its state immediately before the suggestion was accepted.
    pub fn pop_atomic_undo(&mut self) -> Option<AcceptedEdit> {
        let edit = self.last_accepted.take()?;
        if !self.desynced {
            let inserted_graphemes = edit.inserted_text.graphemes(true).count();
            for _ in 0..inserted_graphemes {
                if let Some((idx, _)) = self.buffer.grapheme_indices(true).next_back() {
                    self.buffer.truncate(idx);
                } else {
                    break;
                }
            }
            if !edit.previous_text.is_empty() {
                let prev_nfc: String = edit.previous_text.nfc().collect();
                self.buffer.push_str(&prev_nfc);
                let nfc: String = self.buffer.nfc().collect();
                self.buffer = nfc;
            }
        }
        Some(edit)
    }

    /// Marks the shadow buffer desynchronized (e.g. after cursor arrow keys or mouse click),
    /// clearing the buffer and pending undo until a new word boundary is typed.
    pub fn mark_desync(&mut self) {
        self.buffer.clear();
        self.last_accepted = None;
        self.desynced = true;
    }

    /// Clears the shadow buffer, drops any pending undo, and resets synchronization.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.last_accepted = None;
        self.desynced = false;
    }

    fn trim_to_capacity(&mut self) {
        let char_count = self.buffer.chars().count();
        if char_count > MAX_BUFFER_CHARS {
            let skip = char_count - MAX_BUFFER_CHARS;
            if let Some((byte_idx, _)) = self.buffer.char_indices().nth(skip) {
                self.buffer.drain(..byte_idx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_normalization_and_grapheme_safe_backspace() {
        let mut st = InputState::new();
        // Push decomposed "ş" = 's' + U+0327 (combining cedilla)
        st.push_text("s\u{0327}");
        assert_eq!(st.buffer(), "ş");
        assert_eq!(st.current_word(), "ş");

        // Push decomposed "i" + combining acute accent + family emoji grapheme
        st.push_text("a\u{0301}");
        st.backspace();
        assert_eq!(st.buffer(), "ş");

        // Multi-codepoint ZWJ grapheme cluster removed in a single backspace
        st.push_text("👨\u{200D}👩\u{200D}👧");
        st.backspace();
        assert_eq!(st.buffer(), "ş");
    }

    #[test]
    fn word_internal_apostrophes_and_previous_words() {
        let mut st = InputState::new();
        st.push_text("Bugün İstanbul'da docker'ı 2026'da kullan");
        assert_eq!(st.current_word(), "kullan");
        assert!(!st.is_at_word_boundary());
        assert_eq!(
            st.previous_words(3),
            vec!["İstanbul'da", "docker'ı", "2026'da"]
        );
        assert_eq!(st.previous_words(2), vec!["docker'ı", "2026'da"]);

        st.push_char(' ');
        assert_eq!(st.current_word(), "");
        assert!(st.is_at_word_boundary());
        assert_eq!(st.previous_words(2), vec!["2026'da", "kullan"]);

        // Trailing apostrophe after alphanumeric stays part of current_word for suffix completion
        st.push_text("ankara'");
        assert_eq!(st.current_word(), "ankara'");
        assert!(!st.is_at_word_boundary());
    }

    #[test]
    fn ctrl_backspace_deletes_whole_turkish_word_with_apostrophe() {
        let mut st = InputState::from_text("yarın istanbul'da   ");
        st.ctrl_backspace();
        assert_eq!(st.buffer(), "yarın ");
        st.ctrl_backspace();
        assert_eq!(st.buffer(), "");
    }

    #[test]
    fn atomic_undo_append_and_replace() {
        // 1. AppendSuffix atomic undo
        let mut st = InputState::from_text("merh");
        st.record_accepted(AcceptedEdit {
            previous_text: String::new(),
            inserted_text: "aba".into(),
            replaced_chars: 0,
            timestamp_ms: 100,
        });
        assert_eq!(st.buffer(), "merhaba");
        assert!(st.has_pending_undo());

        let undone = st.pop_atomic_undo().expect("should undo");
        assert_eq!(undone.undo_backspaces(), 3);
        assert_eq!(undone.restore_text(), "");
        assert_eq!(st.buffer(), "merh");
        assert!(!st.has_pending_undo());
        assert!(st.pop_atomic_undo().is_none());

        // 2. ReplaceCurrentWord atomic undo (deasciification cok -> çok)
        let mut st2 = InputState::from_text("bugün cok");
        st2.record_accepted(AcceptedEdit {
            previous_text: "cok".into(),
            inserted_text: "çok".into(),
            replaced_chars: 3,
            timestamp_ms: 200,
        });
        assert_eq!(st2.buffer(), "bugün çok");

        let undone2 = st2.pop_atomic_undo().expect("should undo replace");
        assert_eq!(undone2.undo_backspaces(), 3);
        assert_eq!(undone2.restore_text(), "cok");
        assert_eq!(st2.buffer(), "bugün cok");

        // 3. Typing another char cancels pending atomic undo
        st2.record_accepted(AcceptedEdit {
            previous_text: "cok".into(),
            inserted_text: "çok".into(),
            replaced_chars: 3,
            timestamp_ms: 300,
        });
        st2.push_char(' ');
        assert!(!st2.has_pending_undo());
        assert!(st2.pop_atomic_undo().is_none());
    }

    #[test]
    fn desync_blocks_suggestions_until_word_boundary() {
        let mut st = InputState::from_text("merhaba");
        st.mark_desync();
        assert!(st.is_desynced());
        assert_eq!(st.current_word(), "");
        assert!(!st.is_at_word_boundary());

        // Mid-word chars while desynced stay ignored
        st.push_text("xyz");
        assert!(st.is_desynced());
        assert_eq!(st.current_word(), "");

        // Space re-synchronizes cleanly
        st.push_text(" yeni");
        assert!(!st.is_desynced());
        assert_eq!(st.current_word(), "yeni");
    }
}
