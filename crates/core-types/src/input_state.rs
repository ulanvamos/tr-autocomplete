//! Single canonical NFC-normalized, grapheme-safe shadow input buffer.

use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};
use unicode_segmentation::UnicodeSegmentation;

use crate::tr_unicode::{is_apostrophe, normalize_apostrophes_cow, tr_to_lowercase};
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
    /// Byte position in `buffer` where the field may hold text that was not read.
    gap: Option<usize>,
    /// The space at the end has not been typed, see [`Self::push_assumed_space`].
    assumed_space: bool,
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

    /// The part of the buffer that is known to be complete: everything behind the last gap,
    /// starting at a space. Empty while the word being typed may have a part that was not read.
    pub fn whole_text(&self) -> &str {
        let Some(gap) = self.gap else {
            return &self.buffer;
        };
        let behind = &self.buffer[gap.min(self.buffer.len())..];
        behind.find(char::is_whitespace).map_or("", |at| &behind[at..])
    }

    /// Notes that something may stand in the field right here that is not in the buffer.
    pub fn note_gap(&mut self) {
        self.gap = Some(self.buffer.len());
    }

    /// Keeps the gap at the end when the text behind it is deleted, and between two letters when
    /// NFC joins what stood on both sides of it. The joined letter then counts as before the gap:
    /// part of it may not have been read, so it must not pass as known.
    fn clamp_gap(&mut self) {
        self.gap = self.gap.map(|at| {
            let mut at = at.min(self.buffer.len());
            while !self.buffer.is_char_boundary(at) {
                at += 1;
            }
            at
        });
    }

    /// Returns a zero-allocation slice covering the trailing `count` extended grapheme clusters.
    #[inline]
    pub fn trailing_graphemes(&self, count: usize) -> &str {
        if count == 0 || self.buffer.is_empty() {
            return "";
        }
        match self.buffer.grapheme_indices(true).rev().nth(count - 1) {
            Some((idx, _)) => &self.buffer[idx..],
            None => &self.buffer,
        }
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
        if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes {
            self.buffer.clear();
            self.buffer.push_str(text);
        } else {
            self.buffer = text.nfc().collect();
        }
        self.desynced = false;
        self.last_accepted = None;
        self.gap = None;
        self.trim_to_capacity();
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
        self.assumed_space = false;

        // Ultra-fast ASCII path (zero NFC pass, zero full-buffer reallocation!)
        if !self.desynced && text.is_ascii() {
            self.buffer.push_str(text);
            self.trim_to_capacity();
            return;
        }

        let mut needs_renorm = false;
        if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes {
            for ch in text.chars() {
                if self.desynced {
                    if !ch.is_alphanumeric() && !is_apostrophe(ch) {
                        self.resume_at(ch);
                    }
                    continue;
                }
                if !ch.is_ascii() && (ch as u32) >= 0x0300 {
                    // Only combining marks / non-ASCII can compose with preceding base char
                    needs_renorm = true;
                }
                self.buffer.push(ch);
            }
        } else {
            needs_renorm = true;
            for ch in text.nfc() {
                if self.desynced {
                    if !ch.is_alphanumeric() && !is_apostrophe(ch) {
                        self.resume_at(ch);
                    }
                    continue;
                }
                self.buffer.push(ch);
            }
        }

        // Re-normalize only when non-ASCII/combining characters could compose with preceding char.
        if needs_renorm
            && !self.buffer.is_empty()
            && is_nfc_quick(self.buffer.chars()) != IsNormalized::Yes
        {
            let nfc: String = self.buffer.nfc().collect();
            self.buffer = nfc;
        }
        self.clamp_gap();
        if !self.buffer.is_empty() {
            self.trim_to_capacity();
        }
    }

    /// Starts reading again at the first mark or space. A mark may belong to a word whose
    /// beginning was not read.
    fn resume_at(&mut self, ch: char) {
        self.desynced = false;
        self.buffer.clear();
        self.gap = (!ch.is_whitespace()).then_some(0);
        self.buffer.push(ch);
    }

    /// Adds a space to a copy of the state, to ask what could follow the word at its end. The word
    /// itself may still go on.
    pub fn push_assumed_space(&mut self) {
        self.push_char(' ');
        self.assumed_space = true;
    }

    /// Everything whole up to the last space. An assumed one finishes a plain word, but not something
    /// with a mark in it: `kiraz.merhaba` may become an address or a password.
    pub fn finished_text(&self) -> &str {
        let up_to_space = |text: &str| {
            text.char_indices()
                .rfind(|(_, c)| c.is_whitespace())
                .map_or(0, |(at, c)| at + c.len_utf8())
        };
        let text = self.whole_text();
        let end = up_to_space(text);
        if self.assumed_space {
            let mut chars = text[..end].chars();
            chars.next_back();
            let typed = chars.as_str();
            let start = up_to_space(typed);
            if !typed[start..].chars().all(|c| c.is_alphanumeric() || is_apostrophe(c)) {
                return &text[..start];
            }
        }
        &text[..end]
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
            // It deleted something in front of what was read.
            self.note_gap();
            return;
        }
        if let Some((idx, _)) = self.buffer.grapheme_indices(true).next_back() {
            self.buffer.truncate(idx);
        }
        self.clamp_gap();
    }

    /// Deletes the trailing word (preserving Turkish word-internal apostrophes as part of
    /// that word), consuming any trailing whitespace first.
    pub fn ctrl_backspace(&mut self) {
        if self.buffer.is_empty() {
            self.note_gap();
        }
        self.delete_last_word();
        self.clamp_gap();
    }

    fn delete_last_word(&mut self) {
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
    #[inline]
    pub fn current_word(&self) -> &str {
        if self.desynced || self.buffer.is_empty() {
            return "";
        }

        let mut iter = self.buffer.char_indices().rev().peekable();
        let Some((mut start_byte, last_ch)) = iter.next() else {
            return "";
        };

        let mut cur_alnum = last_ch.is_alphanumeric();
        let valid_end = if cur_alnum {
            true
        } else if is_apostrophe(last_ch) {
            iter.peek().is_some_and(|&(_, prev)| prev.is_alphanumeric())
        } else {
            false
        };

        if !valid_end {
            return "";
        }

        while let Some((idx, prev_ch)) = iter.next() {
            if prev_ch.is_alphanumeric() {
                start_byte = idx;
                cur_alnum = true;
            } else if is_apostrophe(prev_ch) {
                let before_prev_alnum =
                    iter.peek().is_some_and(|&(_, bp)| bp.is_alphanumeric());
                if before_prev_alnum && cur_alnum {
                    start_byte = idx;
                    cur_alnum = false;
                } else {
                    break;
                }
            } else {
                break;
            }
        }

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
        let prefix = &self.buffer[..self.buffer.len() - cur.len()];
        extract_last_n_words(prefix, n, false)
    }

    /// Returns up to the last `n` completed Turkish-lowercased words within the current sentence
    /// (stopping at `.`, `!`, `?`, `\n`, `\r`) preceding `current_word()`, in chronological order.
    pub fn previous_words_in_sentence_lower(&self, n: usize) -> Vec<String> {
        if n == 0 || self.desynced || self.buffer.is_empty() {
            return Vec::new();
        }
        let cur = self.current_word();
        let prefix = &self.buffer[..self.buffer.len() - cur.len()];
        let seg_start = prefix
            .rfind(['.', '!', '?', '\n', '\r'])
            .map_or(0, |idx| idx + 1);
        extract_last_n_words(&prefix[seg_start..], n, true)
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
            if edit.inserted_text.is_ascii() {
                self.buffer.push_str(&edit.inserted_text);
            } else {
                let inserted_nfc: String = edit.inserted_text.nfc().collect();
                self.buffer.push_str(&inserted_nfc);
                if is_nfc_quick(self.buffer.chars()) != IsNormalized::Yes {
                    let nfc: String = self.buffer.nfc().collect();
                    self.buffer = nfc;
                }
            }
            self.clamp_gap();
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
                if edit.previous_text.is_ascii() {
                    self.buffer.push_str(&edit.previous_text);
                } else {
                    let prev_nfc: String = edit.previous_text.nfc().collect();
                    self.buffer.push_str(&prev_nfc);
                    if is_nfc_quick(self.buffer.chars()) != IsNormalized::Yes {
                        let nfc: String = self.buffer.nfc().collect();
                        self.buffer = nfc;
                    }
                }
            }
        }
        self.clamp_gap();
        Some(edit)
    }

    /// Marks the shadow buffer desynchronized (e.g. after cursor arrow keys or mouse click),
    /// clearing the buffer and pending undo until a new word boundary is typed.
    pub fn mark_desync(&mut self) {
        self.buffer.clear();
        self.last_accepted = None;
        self.desynced = true;
        self.gap = None;
    }

    /// Clears the shadow buffer, drops any pending undo, and resets synchronization.
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.last_accepted = None;
        self.desynced = false;
        self.gap = None;
    }

    #[inline]
    fn trim_to_capacity(&mut self) {
        // Fast O(1) guard: byte length <= MAX_BUFFER_CHARS guarantees char_count <= MAX_BUFFER_CHARS.
        if self.buffer.len() <= MAX_BUFFER_CHARS {
            return;
        }
        let char_count = self.buffer.chars().count();
        if char_count > MAX_BUFFER_CHARS {
            let skip = char_count - MAX_BUFFER_CHARS;
            if let Some((byte_idx, _)) = self.buffer.char_indices().nth(skip) {
                self.buffer.drain(..byte_idx);
                self.gap = Some(self.gap.map_or(0, |at| at.saturating_sub(byte_idx)));
            }
        }
    }
}

/// All words of `text` in order, split like [`InputState::previous_words`] does.
#[must_use]
pub fn words_of(text: &str) -> Vec<String> {
    extract_last_n_words(text, usize::MAX, false)
}

/// Reverse-scans `slice` (assumed already NFC, matching `InputState::buffer()`) and extracts at most
/// the last `n` Turkish words (preserving word-internal apostrophes between alphanumerics,
/// normalizing apostrophes to `'`, and optionally Turkish-lowercasing) in chronological order.
fn extract_last_n_words(slice: &str, n: usize, lowercase: bool) -> Vec<String> {
    if n == 0 || slice.is_empty() {
        return Vec::new();
    }
    let mut words = Vec::with_capacity(n.min(8));
    let mut iter = slice.char_indices().rev().peekable();

    while words.len() < n {
        // Skip non-alphanumeric delimiters backwards to find the end of a word.
        let mut word_end = 0usize;
        let mut word_start = 0usize;
        let mut found = false;
        for (idx, ch) in iter.by_ref() {
            if ch.is_alphanumeric() {
                word_start = idx;
                word_end = idx + ch.len_utf8();
                found = true;
                break;
            }
        }
        if !found {
            break;
        }
        // Walk backwards over the word's characters (alphanumeric + internal apostrophes).
        let mut cur_alnum = true;
        while let Some(&(idx, ch)) = iter.peek() {
            if ch.is_alphanumeric() {
                word_start = idx;
                cur_alnum = true;
                iter.next();
            } else if is_apostrophe(ch) && cur_alnum {
                // Consume apostrophe tentatively only if preceded by alphanumeric.
                let mut lookahead = iter.clone();
                lookahead.next(); // skip apostrophe
                if lookahead.peek().is_some_and(|&(_, bp)| bp.is_alphanumeric()) {
                    word_start = idx;
                    cur_alnum = false;
                    iter.next();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let raw = &slice[word_start..word_end];
        let norm = normalize_apostrophes_cow(raw);
        let tok = if lowercase {
            tr_to_lowercase(&norm)
        } else {
            norm.into_owned()
        };
        words.push(tok);
    }

    words.reverse();
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_joining_the_letter_before_a_gap_does_not_break_the_whole_text() {
        // Typed: the mark arrives right behind the gap and the two become one letter.
        let mut st = InputState::new();
        st.push_text("cafe");
        st.note_gap();
        st.push_text("\u{301}");
        assert_eq!(st.whole_text(), "");
        st.push_text(" bar");
        assert_eq!(st.whole_text(), " bar");

        // Accepted: the same join, and letters of several bytes replacing the end.
        for (replaced_chars, inserted_text) in [(0, "\u{301}"), (1, "ş")] {
            let mut st = InputState::new();
            st.push_text("cafe");
            st.note_gap();
            st.record_accepted(AcceptedEdit {
                previous_text: "cafe"[4 - replaced_chars..].into(),
                inserted_text: inserted_text.into(),
                replaced_chars,
                timestamp_ms: 0,
            });
            assert_eq!(st.whole_text(), "");
        }
    }

    #[test]
    fn a_space_of_several_bytes_does_not_break_the_finished_text() {
        for space in ['\u{a0}', '\u{2009}'] {
            let mut st = InputState::new();
            st.push_text(&format!("merhaba{space}dün"));
            assert_eq!(st.finished_text(), format!("merhaba{space}"));
            st.push_assumed_space();
            assert_eq!(st.finished_text(), format!("merhaba{space}dün "));
            // With a mark in the last word, it stays unfinished.
            let mut st = InputState::new();
            st.push_text(&format!("merhaba{space}a.b"));
            st.push_assumed_space();
            assert_eq!(st.finished_text(), format!("merhaba{space}"));
        }
    }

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

    #[test]
    fn a_word_with_an_unread_part_is_never_whole() {
        let typed = |text: &str| {
            let mut st = InputState::new();
            st.push_text(text);
            st
        };
        assert_eq!(typed("ayse yaz").whole_text(), "ayse yaz");

        // The caret moved into a word: what follows it is not a word of its own.
        let mut st = typed("ayse");
        st.mark_desync();
        st.push_text("yilmaz@gmail.com yaz");
        assert_eq!(st.buffer(), "@gmail.com yaz");
        assert_eq!(st.whole_text(), " yaz");
        for _ in 0..4 {
            st.backspace();
        }
        assert_eq!(st.whole_text(), "", "back in the word that began unread");

        // Keys went elsewhere in the middle of a word.
        let mut st = typed("selam ayse");
        st.note_gap();
        st.push_text("com");
        assert_eq!(st.whole_text(), "");
        st.push_text(" yaz");
        assert_eq!(st.whole_text(), " yaz");

        // More was deleted than typed.
        let mut st = typed("a");
        st.backspace();
        assert_eq!(st.whole_text(), "");
        st.backspace();
        st.push_text("yilmaz yaz");
        assert_eq!(st.whole_text(), " yaz");

        let long = "a".repeat(MAX_BUFFER_CHARS + 5);
        assert_eq!(typed(&format!("{long} yaz")).whole_text(), " yaz");
        st.clear();
        st.push_text("yeni");
        assert_eq!(st.whole_text(), "yeni");
    }
}
