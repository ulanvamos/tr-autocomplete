//! Recognises text shortcuts such as `;adres` in the text being typed.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use crate::{tr_to_lowercase, InputState, Suggestion, SuggestionSource};

/// Character that starts a shortcut.
pub const TRIGGER: char = ';';
/// Longest text shown in the suggestion bubble.
const MAX_DISPLAY_CHARS: usize = 48;

/// Shortcut name -> text, shared between the store and the typing loop.
pub type SnippetMap = Arc<RwLock<BTreeMap<String, String>>>;

/// What the text before the cursor means for shortcuts.
#[derive(Debug, Clone, PartialEq)]
pub enum SnippetMatch {
    /// Ordinary text.
    None,
    /// The start of a shortcut that is not clear yet; ordinary suggestions would only be in the way.
    Pending,
    Found(Suggestion),
}

/// Looks for `;name` at the end of the text. The start of a name is enough once it is unambiguous.
#[must_use]
pub fn match_snippet(state: &InputState, snippets: &BTreeMap<String, String>) -> SnippetMatch {
    if state.is_desynced() || snippets.is_empty() {
        return SnippetMatch::None;
    }
    let buffer = state.buffer();
    // Walk backwards only across the trailing alphanumeric run so ordinary text without `;`
    // exits in O(word_len) instead of scanning the entire 512-char buffer.
    let mut trigger_at = None;
    let mut char_count = 0usize;
    let mut iter = buffer.char_indices().rev();
    while let Some((idx, ch)) = iter.next() {
        if ch.is_alphanumeric() {
            char_count += 1;
        } else if ch == TRIGGER && char_count > 0 {
            let starts_word = iter.next().is_none_or(|(_, prev)| prev.is_whitespace());
            if starts_word {
                trigger_at = Some(idx);
            }
            break;
        } else {
            break;
        }
    }
    let Some(at) = trigger_at else {
        return SnippetMatch::None;
    };
    let typed = &buffer[at + TRIGGER.len_utf8()..];
    let name = tr_to_lowercase(typed);
    let text = if let Some(text) = snippets.get(&name) {
        text
    } else {
        let mut candidates = snippets
            .range::<str, _>((
                std::ops::Bound::Included(name.as_str()),
                std::ops::Bound::Unbounded,
            ))
            .take_while(|(k, _)| k.starts_with(name.as_str()));
        match (candidates.next(), candidates.next()) {
            (None, _) => return SnippetMatch::None,
            (Some((_, text)), None) if name.chars().count() >= 2 => text,
            _ => return SnippetMatch::Pending,
        }
    };
    SnippetMatch::Found(Suggestion::ReplaceCurrentWord {
        backspaces: char_count + 1,
        replacement: text.clone(),
        display: shorten(text),
        confidence: 1.0,
        source: SuggestionSource::Snippet,
    })
}

fn shorten(text: &str) -> String {
    if text.chars().count() <= MAX_DISPLAY_CHARS {
        return text.to_string();
    }
    let cut: String = text.chars().take(MAX_DISPLAY_CHARS - 1).collect();
    format!("{}…", cut.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str, snippets: &BTreeMap<String, String>) -> Option<(usize, String)> {
        match match_snippet(&InputState::from_text(text), snippets) {
            SnippetMatch::Found(Suggestion::ReplaceCurrentWord {
                backspaces,
                replacement,
                ..
            }) => Some((backspaces, replacement)),
            _ => None,
        }
    }

    #[test]
    fn names_match_exactly_or_by_a_clear_beginning() {
        let map: BTreeMap<String, String> = [
            ("adres", "Atatürk Cad. 12"),
            ("imza", "Saygılarımla"),
            ("imzauzun", "Saygılarımla, Elif"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .into();
        assert_eq!(found("Buyur: ;adres", &map), Some((6, "Atatürk Cad. 12".into())));
        assert_eq!(found(";ad", &map), Some((3, "Atatürk Cad. 12".into())));
        assert_eq!(found(";İMZA", &map), Some((5, "Saygılarımla".into())));
        assert_eq!(
            match_snippet(&InputState::from_text(";im"), &map),
            SnippetMatch::Pending
        );
        for ordinary in ["adres", "a;adres", ";adres ", ";yok", "; adres"] {
            assert_eq!(
                match_snippet(&InputState::from_text(ordinary), &map),
                SnippetMatch::None,
                "{ordinary}"
            );
        }
    }
}
