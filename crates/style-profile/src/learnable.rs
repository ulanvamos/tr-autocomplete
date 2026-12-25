//! Decides which words of the typing buffer may be learned.
//!
//! Keys split words at every mark, so `ayse.yilmaz@ornek.com` arrives as four harmless words. Here
//! everything between two spaces is judged at once: if the whole is sensitive, none of its words
//! is learned, neither on its own nor as the word before another one.

use core_types::words_of;

use crate::pii::{is_sensitive_chunk, names_a_password};

/// How many words before a word are kept with it.
const CONTEXT_WORDS: usize = 3;

/// How many earlier stretches are looked at to find them.
const CONTEXT_CHUNKS: usize = 12;

/// A word that may be learned, with the words in front of it (nearest last).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearnableWord {
    pub prev: Vec<String>,
    pub word: String,
}

/// The words of the stretch `text` ends with, which has just been finished. Empty if any part of
/// it is sensitive.
#[must_use]
pub fn learnable_words(text: &str) -> Vec<LearnableWord> {
    let Some(mut prev) = context_of_chunk(text) else {
        return Vec::new();
    };
    words_of(last_chunk(text))
        .into_iter()
        .map(|word| {
            let found = LearnableWord { prev: prev.clone(), word: word.clone() };
            prev.push(word);
            if prev.len() > CONTEXT_WORDS {
                prev.remove(0);
            }
            found
        })
        .collect()
}

/// The words in front of the stretch `text` ends with; that one may still be unfinished. `None`
/// if it is already sensitive. Words behind something sensitive do not reach across it.
#[must_use]
pub fn context_of_chunk(text: &str) -> Option<Vec<String>> {
    let chunk = last_chunk(text);
    let before = text[..text.len() - chunk.len()].split_whitespace().rev();
    let mut earlier: Vec<&str> = before.take(CONTEXT_CHUNKS).collect();
    earlier.reverse();
    // In reading order, because a password may be known only by the word in front of it.
    let mut context: Vec<String> = Vec::new();
    for part in earlier {
        if is_sensitive_behind(&context, part) {
            context.clear();
            continue;
        }
        context.extend(words_of(part));
        context.drain(..context.len().saturating_sub(CONTEXT_WORDS));
    }
    (!is_sensitive_behind(&context, chunk)).then_some(context)
}

fn is_sensitive_behind(context: &[String], chunk: &str) -> bool {
    is_sensitive_chunk(chunk) || names_a_password(&format!("{} {chunk}", context.join(" ")))
}

fn last_chunk(text: &str) -> &str {
    text.rsplit(char::is_whitespace).next().unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn learned(text: &str) -> Vec<(String, String)> {
        learnable_words(text)
            .into_iter()
            .map(|w| (w.prev.join(" "), w.word))
            .collect()
    }

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn nothing_of_a_sensitive_stretch_is_learned() {
        for text in [
            "ayseyilmazoglu84@gmail.com",
            "Bana ayse.yilmaz@ornek.com.tr,",
            "Zumrut#Kale2026!",
            "adresim (gizliportal.com)",
            "12345678901'in",
            "şifrem:zumrut2026",
            "şifrem zumrut2026",
            "",
            "geldim ",
        ] {
            assert_eq!(learned(text), [], "{text}");
        }
    }

    #[test]
    fn everyday_marks_do_not_stop_learning() {
        assert_eq!(learned("dün geldim,"), pairs(&[("dün", "geldim")]));
        assert_eq!(learned("(yarın)"), pairs(&[("", "yarın")]));
        assert_eq!(
            learned("bir iki üç dört/beş"),
            pairs(&[("bir iki üç", "dört"), ("iki üç dört", "beş")])
        );
        assert_eq!(learned("bugün Kerem\u{2019}in"), pairs(&[("bugün", "Kerem'in")]));
    }

    #[test]
    fn a_sensitive_stretch_is_no_context_for_the_next_words() {
        assert_eq!(learned("bana ayse@gmail.com yaz"), pairs(&[("", "yaz")]));
        assert_eq!(learned("bana ayse@gmail.com yaz lütfen"), pairs(&[("yaz", "lütfen")]));
        assert_eq!(context_of_chunk("selam ayse@gm"), None);
        assert_eq!(context_of_chunk("selam ay"), Some(vec!["selam".to_string()]));
        assert_eq!(context_of_chunk("selam ayşe "), Some(vec!["selam".into(), "ayşe".into()]));
    }

    #[test]
    fn a_password_known_only_by_the_word_before_it_is_no_context_either() {
        assert_eq!(learned("parolam kiraz_agaci oldu"), pairs(&[("", "oldu")]));
        assert_eq!(learned("parolam kiraz_agaci oldu bugün"), pairs(&[("oldu", "bugün")]));
        assert_eq!(learned("yeni şifrem Kiraz!Agac# oldu"), pairs(&[("", "oldu")]));
        assert_eq!(context_of_chunk("parolam kiraz_agaci ol"), Some(vec![]));
    }
}
