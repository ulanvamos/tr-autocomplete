//! The last few letters that were typed, to tell whether an application has caught up with them.
//!
//! Keys are read before the application gets them. Browsers answer from another process than the one
//! that edits the page, so their first answer about the caret can be one letter old.

use core_types::EditAction;

/// Enough to recognise the place, and nothing worth keeping.
const LETTERS: usize = 6;

#[derive(Debug, Default)]
pub struct LastTyped(Vec<char>);

impl LastTyped {
    pub fn forget(&mut self) {
        self.0.clear();
    }

    /// Follows what the user does to the text.
    pub fn follow(&mut self, action: &EditAction) {
        match action {
            EditAction::InsertText { text, .. } => self.replace(0, text),
            EditAction::WordBoundary { ch: ' ', .. } => self.replace(0, " "),
            EditAction::Backspace { .. } => self.replace(1, ""),
            // These leave the text alone.
            EditAction::AcceptTab { .. }
            | EditAction::DismissEscape { .. }
            | EditAction::MoveSelection { .. } => {}
            // Other marks may be turned into something else, such as curly quotes.
            _ => self.forget(),
        }
    }

    /// Follows text TR Flow types itself.
    pub fn replace(&mut self, backspaces: usize, text: &str) {
        self.0.truncate(self.0.len().saturating_sub(backspaces));
        self.0.extend(text.chars());
        self.0.drain(..self.0.len().saturating_sub(LETTERS));
    }

    /// How much text before the caret `fits` wants to see, in UTF-16 units.
    pub fn len_utf16(&self) -> usize {
        self.0.iter().map(|c| c.len_utf16()).sum()
    }

    /// Whether `before`, the text in front of the caret, ends with these letters.
    pub fn fits(&self, before: &str) -> bool {
        // Web pages keep a space at the end of a line as a different character.
        let plain = |c: char| if c == '\u{a0}' { ' ' } else { c };
        let mut before = before.chars().rev().map(plain);
        self.0.iter().rev().all(|c| before.next() == Some(*c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(actions: &[EditAction]) -> LastTyped {
        let mut last = LastTyped::default();
        actions.iter().for_each(|a| last.follow(a));
        last
    }

    fn insert(text: &str) -> EditAction {
        EditAction::InsertText { text: text.into(), timestamp_ms: 0 }
    }

    #[test]
    fn an_answer_without_the_last_letter_does_not_fit() {
        let space = EditAction::WordBoundary { ch: ' ', timestamp_ms: 0 };
        let last = typed(&[insert("merhaba"), space.clone(), insert("nas")]);
        assert!(last.fits("Merhaba nas"));
        assert!(last.fits("Merhaba\u{a0}nas"));
        assert!(!last.fits("Merhaba na"));
        assert!(!last.fits(""));
        assert_eq!(last.len_utf16(), LETTERS);
        assert!(typed(&[insert("nas"), space]).fits("nas "));
    }

    #[test]
    fn deleting_accepting_and_moving_are_followed() {
        let mut last = typed(&[insert("nas"), EditAction::Backspace { timestamp_ms: 0 }]);
        assert!(last.fits("na") && !last.fits("nas"));
        last.replace(1, "erede");
        assert!(last.fits("nerede"));
        last.follow(&EditAction::NavigationOrMouseDesync { timestamp_ms: 0 });
        assert!(last.fits("anything") && last.fits(""));
    }
}
