//! Finds out whether a word typed after a click is a word of its own.
//!
//! After a click nobody knows what is in front of the caret, so nothing is offered until the next
//! space. Most clicks go into an empty box or behind a space, though, and the application can tell.

use core_types::{is_apostrophe, EditAction};

/// Nothing is offered for a single letter, and two are harder to mistake for older text.
const ASK_FROM: usize = 2;
/// Who does not show the letters by then is not asked again before the next click.
const ASK_LETTERS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// An empty box or a new line.
    TextStart,
    /// Behind a space or a mark, with text in front of it.
    WordStart,
    /// The word began before the click, or goes on behind the caret.
    InsideWord,
    /// The application does not show the letters yet.
    NotYetTyped,
}

/// Judges what was typed since the click by the text around the caret. `before` holds one character
/// more than `typed` if there is one.
pub(crate) fn judge(before: &str, after: &str, typed: &str) -> Place {
    // Letters such as "ş" can also be written as a plain letter and a mark that follows it.
    let is_mark = |ch| matches!(ch, '\u{300}'..='\u{36f}' | '\u{1ab0}'..='\u{1aff}' | '\u{1dc0}'..='\u{1dff}');
    let in_word = |ch: char| ch.is_alphanumeric() || is_apostrophe(ch) || is_mark(ch);
    let Some(in_front) = before.strip_suffix(typed) else {
        return Place::NotYetTyped;
    };
    if after.chars().next().is_some_and(in_word) {
        return Place::InsideWord;
    }
    match in_front.chars().next_back() {
        None | Some('\n' | '\r') => Place::TextStart,
        Some(ch) if in_word(ch) => Place::InsideWord,
        Some(_) => Place::WordStart,
    }
}

/// The letters typed since the last click, while it matters.
#[derive(Debug, Default)]
pub(crate) struct AfterClick {
    typed: Option<String>,
    asked: usize,
    forbidden: bool,
}

impl AfterClick {
    pub(crate) fn clicked(&mut self) {
        self.typed = (!self.forbidden).then(String::new);
        self.asked = 0;
    }

    /// While reading is not allowed no click is followed, so that nothing is asked.
    pub(crate) fn set_allowed(&mut self, allowed: bool) {
        self.forbidden = !allowed;
        if self.forbidden {
            self.forget();
        }
    }

    pub(crate) fn forget(&mut self) {
        self.typed = None;
    }

    /// The application was asked and does not show the letters yet, or did not answer.
    pub(crate) fn not_yet(&mut self) {
        self.asked += 1;
        if self.asked == ASK_LETTERS {
            self.forget();
        }
    }

    /// Follows a key. Returns the letters since the click if the application should be asked.
    pub(crate) fn follow(&mut self, action: &EditAction) -> Option<&str> {
        let typed = self.typed.as_mut()?;
        match action {
            EditAction::InsertText { text, .. } => typed.push_str(text),
            EditAction::Backspace { .. } | EditAction::CtrlBackspace { .. } => typed.clear(),
            _ => self.forget(),
        }
        self.typed.as_deref().filter(|typed| typed.chars().count() >= ASK_FROM)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_starts_in_an_empty_box_after_a_space_or_on_a_new_line() {
        for before in ["me", "\nme", "\rme"] {
            assert_eq!(judge(before, "", "me"), Place::TextStart, "{before:?}");
        }
        for before in [" me", "(me", "\u{fffc}me"] {
            assert_eq!(judge(before, "", "me"), Place::WordStart, "{before:?}");
        }
        for after in [" ", "\r", "\n", ".", "\u{fffc}"] {
            assert_eq!(judge(" me", after, "me"), Place::WordStart, "{after:?}");
        }
        assert_eq!(judge(" şı", "", "şı"), Place::WordStart);
    }

    #[test]
    fn letters_next_to_the_click_belong_to_the_word() {
        assert_eq!(judge("mme", "", "me"), Place::InsideWord);
        assert_eq!(judge("ığı", "", "ğı"), Place::InsideWord);
        assert_eq!(judge("7me", "", "me"), Place::InsideWord);
        assert_eq!(judge("'da", "", "da"), Place::InsideWord);
        assert_eq!(judge(" me", "r", "me"), Place::InsideWord);
        // "ş" written as an s and a mark of its own, as on a Mac or in some PDF files.
        assert_eq!(judge("s\u{327}me", "", "me"), Place::InsideWord);
        assert_eq!(judge("\u{327}me", "", "me"), Place::InsideWord);
        assert_eq!(judge(" me", "\u{306}", "me"), Place::InsideWord);
    }

    #[test]
    fn a_slow_application_is_not_misread() {
        assert_eq!(judge("", "", "me"), Place::NotYetTyped);
        assert_eq!(judge("a m", "", "me"), Place::NotYetTyped);
        assert_eq!(judge("ba ", "", "me"), Place::NotYetTyped);
        // Something else changed the letters, e.g. an automatic correction.
        assert_eq!(judge(" Me", "", "me"), Place::NotYetTyped);
    }

    fn letter(text: &str) -> EditAction {
        EditAction::InsertText { text: text.into(), timestamp_ms: 1 }
    }

    #[test]
    fn asks_from_the_second_letter_after_a_click_and_not_for_ever() {
        let mut word = AfterClick::default();
        assert_eq!(word.follow(&letter("m")), None);
        assert_eq!(word.follow(&letter("e")), None);
        word.clicked();
        assert_eq!(word.follow(&letter("m")), None);
        assert_eq!(word.follow(&letter("e")), Some("me"));
        // Letters that come faster than the question are asked about together.
        assert_eq!(word.follow(&letter("r")), Some("mer"));
        assert_eq!(word.follow(&letter("h")), Some("merh"));
        assert_eq!(word.follow(&letter("a")), Some("merha"));
        word.not_yet();
        assert_eq!(word.follow(&letter("b")), Some("merhab"));
        word.not_yet();
        word.not_yet();
        assert_eq!(word.follow(&letter("a")), None);
    }

    #[test]
    fn nothing_is_asked_while_reading_is_not_allowed() {
        let mut word = AfterClick::default();
        word.clicked();
        word.follow(&letter("m"));
        word.set_allowed(false);
        assert_eq!(word.follow(&letter("e")), None);
        word.clicked();
        word.follow(&letter("m"));
        assert_eq!(word.follow(&letter("e")), None);
        word.set_allowed(true);
        assert_eq!(word.follow(&letter("r")), None, "the click was not followed");
        word.clicked();
        word.follow(&letter("m"));
        assert_eq!(word.follow(&letter("e")), Some("me"));
    }

    #[test]
    fn another_key_ends_the_question_and_backspace_starts_it_over() {
        let mut word = AfterClick::default();
        for end in [
            EditAction::WordBoundary { ch: ' ', timestamp_ms: 1 },
            EditAction::NavigationOrMouseDesync { timestamp_ms: 1 },
            EditAction::FocusChanged { hwnd: 1, timestamp_ms: 1 },
        ] {
            word.clicked();
            word.follow(&letter("m"));
            assert_eq!(word.follow(&end), None);
            assert_eq!(word.follow(&letter("e")), None);
            assert_eq!(word.follow(&letter("r")), None);
        }
        word.clicked();
        word.follow(&letter("m"));
        word.follow(&EditAction::Backspace { timestamp_ms: 1 });
        assert_eq!(word.follow(&letter("e")), None);
        assert_eq!(word.follow(&letter("v")), Some("ev"));
        word.forget();
        assert_eq!(word.follow(&letter("e")), None);
    }
}
