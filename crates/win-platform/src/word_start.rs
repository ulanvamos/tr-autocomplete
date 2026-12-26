//! Finds out whether a word typed after a click is a word of its own.
//!
//! After a click nobody knows what is in front of the caret, so nothing is offered until the next
//! space. Most clicks go into an empty box or behind a space, though, and the application can tell.

use std::collections::VecDeque;

use core_types::{is_apostrophe, EditAction};

/// Nothing is offered for a single letter, and two are harder to mistake for older text.
const ASK_FROM: usize = 2;
/// Who does not show the letters by then is not asked again before the next click.
const ASK_LETTERS: usize = 3;
/// How often it is asked about the same letters, since it may be about to show them.
const ASK_TIMES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// An empty box, or its very beginning.
    TextStart,
    /// Behind a space, a mark or a line break, with text in front of it that nobody has read.
    WordStart,
    /// The word began before the click, or goes on behind the caret.
    InsideWord,
    /// The application does not show the letters yet.
    NotYetTyped,
}

/// Judges what was typed since the click by the text around the caret. `before` holds one character
/// more than `typed` if there is one.
fn judge(before: &str, after: &str, typed: &str) -> Place {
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
        None => Place::TextStart,
        Some(ch) if in_word(ch) => Place::InsideWord,
        Some(_) => Place::WordStart,
    }
}

/// Where `typed` stands. `read` returns up to so many characters in front of the caret and the one
/// behind it. `None` if the application does not tell, or not in time.
pub(crate) fn place_of(
    typed: &str,
    read: impl Fn(usize) -> Option<(String, String)>,
    pause: impl Fn(),
) -> Option<Place> {
    let chars = typed.chars().count() + 1;
    for ask in 0..ASK_TIMES {
        if ask > 0 {
            pause();
        }
        let (before, after) = read(chars)?;
        let place = judge(&before, &after, typed);
        if place != Place::NotYetTyped {
            return Some(place);
        }
    }
    Some(Place::NotYetTyped)
}

/// The letters typed since the last click, while it matters.
#[derive(Debug, Default)]
pub(crate) struct AfterClick {
    typed: Option<String>,
    asked: usize,
    /// The word was taken for one of its own, to be confirmed at the next letter.
    resumed: bool,
    forbidden: bool,
}

impl AfterClick {
    pub(crate) fn clicked(&mut self) {
        self.typed = (!self.forbidden).then(String::new);
        self.asked = 0;
        self.resumed = false;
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

    /// Follows the actions of one key, which start at `from`. If the letters since the click turn
    /// out to be a word of their own, the daemon gets them all at once in place of the last one, as
    /// if typed when the answer came.
    pub(crate) fn resume(
        &mut self,
        actions: &mut VecDeque<EditAction>,
        from: usize,
        more_keys: bool,
        place_of: impl Fn(&str) -> Option<Place>,
        now: impl Fn() -> u64,
    ) {
        for at in from..actions.len() {
            let Some(text) = self.follow(&actions[at]).map(str::to_owned) else {
                continue;
            };
            // The application may already show the keys that are waiting here.
            if more_keys {
                continue;
            }
            let place = place_of(&text);
            // Whatever is offered now appears only after the answer.
            if let EditAction::InsertText { timestamp_ms, .. } = &mut actions[at] {
                *timestamp_ms = now();
            }
            match place {
                // A browser may take long for its first answer only.
                Some(Place::NotYetTyped) | None => self.not_yet(),
                Some(Place::InsideWord) => {
                    self.forget();
                    if self.resumed {
                        let timestamp_ms = actions[at].timestamp_ms();
                        actions.insert(at + 1, EditAction::NavigationOrMouseDesync { timestamp_ms });
                        return;
                    }
                }
                Some(_) if self.resumed => self.forget(),
                Some(place @ (Place::TextStart | Place::WordStart)) => {
                    // An application that is behind may still show the same letters from before the
                    // click. The next letter tells.
                    self.resumed = true;
                    self.asked = 0;
                    let timestamp_ms = actions[at].timestamp_ms();
                    let behind_text = place == Place::WordStart;
                    actions[at] = EditAction::InsertText { text, timestamp_ms };
                    actions.insert(at, EditAction::CaretAtWordStart { behind_text, timestamp_ms });
                    return;
                }
            }
        }
    }

    /// The application was asked and does not show the letters yet, or did not answer.
    fn not_yet(&mut self) {
        self.asked += 1;
        if self.asked == ASK_LETTERS {
            self.forget();
        }
    }

    /// Follows a key. Returns the letters since the click if the application should be asked.
    fn follow(&mut self, action: &EditAction) -> Option<&str> {
        let typed = self.typed.as_mut()?;
        match action {
            EditAction::InsertText { text, .. } => typed.push_str(text),
            EditAction::Backspace { .. } | EditAction::CtrlBackspace { .. } if !self.resumed => {
                typed.clear();
            }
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
        assert_eq!(judge("me", "", "me"), Place::TextStart);
        // The line above may end with "şifrem:", so a new line is behind text as well.
        for before in ["\nme", "\rme", " me", "(me", "\u{fffc}me"] {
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

    /// Types `keys` one after the other and returns what the daemon gets, with the places the
    /// application answers in turn.
    fn typed(word: &mut AfterClick, keys: &str, answers: &[Option<Place>]) -> Vec<String> {
        let answers = std::cell::RefCell::new(answers.iter());
        let mut got = Vec::new();
        for (i, key) in keys.chars().enumerate() {
            // Something older that is still waiting must stay as it is.
            let mut actions = VecDeque::from([letter("eski"), letter(&key.to_string())]);
            let place_of = |_: &str| *answers.borrow_mut().next().expect("asked too often");
            word.resume(&mut actions, 1, false, place_of, || 9);
            assert_eq!(actions.pop_front(), Some(letter("eski")));
            got.extend(actions.into_iter().map(|action| match action {
                EditAction::InsertText { text, .. } => text,
                EditAction::CaretAtWordStart { behind_text, .. } => format!("start({behind_text})"),
                EditAction::NavigationOrMouseDesync { .. } => format!("lost at {i}"),
                other => format!("{other:?}"),
            }));
        }
        assert_eq!(answers.borrow().len(), 0, "asked too seldom");
        got
    }

    #[test]
    fn the_letters_of_a_new_word_are_handed_over_together() {
        let mut word = AfterClick::default();
        assert_eq!(typed(&mut word, "me", &[]), ["m", "e"]);
        word.clicked();
        assert_eq!(typed(&mut word, "me", &[Some(Place::WordStart)]), ["m", "start(true)", "me"]);
        word.clicked();
        assert_eq!(typed(&mut word, "me", &[Some(Place::TextStart)]), ["m", "start(false)", "me"]);
        // Late, but not too late.
        word.clicked();
        let late = [None, Some(Place::NotYetTyped), Some(Place::WordStart)];
        assert_eq!(typed(&mut word, "merh", &late), ["m", "e", "r", "start(true)", "merh"]);
    }

    #[test]
    fn a_word_that_only_seemed_to_start_is_given_up_at_the_next_letter() {
        let mut word = AfterClick::default();
        // Behind "ne" the letters "ne" look as if they had arrived already.
        word.clicked();
        let answers = [Some(Place::WordStart), Some(Place::InsideWord)];
        assert_eq!(typed(&mut word, "nen", &answers), ["n", "start(true)", "ne", "n", "lost at 2"]);
        assert_eq!(typed(&mut word, "e", &[]), ["e"]);
        // Confirmed, or never answered: it stays, and nothing more is asked.
        word.clicked();
        let answers = [Some(Place::WordStart), Some(Place::WordStart)];
        assert_eq!(typed(&mut word, "merha", &answers), ["m", "start(true)", "me", "r", "h", "a"]);
        word.clicked();
        let answers = [Some(Place::WordStart), None, None, None];
        assert_eq!(typed(&mut word, "merhab", &answers).len(), 7);
        // After Backspace the letters no longer tell where the word began.
        word.clicked();
        typed(&mut word, "me", &[Some(Place::WordStart)]);
        assert_eq!(word.follow(&EditAction::Backspace { timestamp_ms: 1 }), None);
        assert_eq!(typed(&mut word, "ev", &[]), ["e", "v"]);
    }

    #[test]
    fn a_late_answer_does_not_shorten_the_protection_against_an_accidental_accept() {
        let mut word = AfterClick::default();
        word.clicked();
        word.follow(&letter("m"));
        let mut actions = VecDeque::from([letter("e")]);
        word.resume(&mut actions, 0, false, |_| Some(Place::WordStart), || 250);
        assert_eq!(actions.iter().map(EditAction::timestamp_ms).collect::<Vec<_>>(), [250, 250]);
        // The letter that confirms the word can bring another suggestion.
        for (answer, now) in [(None, 400), (Some(Place::WordStart), 600)] {
            let mut actions = VecDeque::from([letter("r")]);
            word.resume(&mut actions, 0, false, |_| answer, || now);
            assert_eq!(actions.iter().map(EditAction::timestamp_ms).collect::<Vec<_>>(), [now]);
        }
    }

    #[test]
    fn inside_a_word_or_without_an_answer_the_daemon_gets_what_was_typed() {
        let mut word = AfterClick::default();
        word.clicked();
        assert_eq!(typed(&mut word, "mer", &[Some(Place::InsideWord)]), ["m", "e", "r"]);
        word.clicked();
        assert_eq!(typed(&mut word, "merhaba", &[None; ASK_LETTERS]), ["m", "e", "r", "h", "a", "b", "a"]);
    }

    #[test]
    fn keys_that_are_waiting_are_asked_about_together() {
        let mut word = AfterClick::default();
        word.clicked();
        for key in ["m", "e", "r"] {
            word.resume(&mut VecDeque::from([letter(key)]), 0, true, |_| panic!("more keys are waiting"), || 9);
        }
        assert_eq!(typed(&mut word, "h", &[Some(Place::WordStart)]), ["start(true)", "merh"]);
    }

    #[test]
    fn an_application_is_asked_again_until_it_shows_the_letters() {
        let shown = std::cell::Cell::new(0);
        let pauses = std::cell::Cell::new(0);
        let read = |chars: usize| {
            assert_eq!(chars, 3);
            shown.set(shown.get() + 1);
            let before = ["a ", "a m", " me"][shown.get() - 1];
            Some((before.to_string(), String::new()))
        };
        assert_eq!(place_of("me", read, || pauses.set(pauses.get() + 1)), Some(Place::WordStart));
        assert_eq!((shown.get(), pauses.get()), (3, 2));

        let asked = std::cell::Cell::new(0);
        let never = |_| {
            asked.set(asked.get() + 1);
            Some(("a ".to_string(), String::new()))
        };
        assert_eq!(place_of("me", never, || {}), Some(Place::NotYetTyped));
        assert_eq!(asked.get(), ASK_TIMES);
        assert_eq!(place_of("me", |_| None, || panic!("no answer")), None);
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
