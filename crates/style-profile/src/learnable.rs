//! Decides which words of the typing buffer may be learned.
//!
//! Keys split words at every mark, so `ayse.yilmaz@ornek.com` arrives as four harmless words. Here
//! everything between two spaces is judged at once: if the whole is sensitive, none of its words
//! is learned, neither on its own nor as the word before another one.

use core_types::{last_sentence_start, words_of};

use crate::pii::{is_sensitive_chunk, names_a_password, word_for_password};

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
///
/// A space at the front of `text` stands for something that was not read, such as after a click
/// into the middle. The word behind it is left out, for it may be the password after "şifrem:".
#[must_use]
pub fn context_of_chunk(text: &str) -> Option<Vec<String>> {
    let chunk = last_chunk(text);
    let mut before = text[..text.len() - chunk.len()].split_whitespace().rev();
    let mut earlier: Vec<&str> = before.by_ref().take(CONTEXT_CHUNKS).collect();
    earlier.reverse();
    let behind_unread = text.starts_with(char::is_whitespace) && before.next().is_none();
    if behind_unread && earlier.is_empty() {
        return None;
    }
    // In reading order, because a password may be known only by the word in front of it.
    let mut context: Vec<String> = Vec::new();
    // The last word for a password and how many words came after it. Kept apart from the context,
    // which starts over at a rejected word: in "şifrem GitHub için …" the password is yet to come.
    let mut named: Option<(&str, usize)> = behind_unread.then_some(("şifre", 0));
    for (i, part) in earlier.into_iter().enumerate() {
        let rejected = (behind_unread && i == 0) || is_sensitive_behind(named, &context, part);
        let words = words_of(part);
        named = match word_for_password(part) {
            Some(word) => Some((word, 0)),
            None => named
                .map(|(word, after)| (word, after + words.len()))
                .filter(|&(_, after)| after < CONTEXT_WORDS),
        };
        if rejected {
            context.clear();
            continue;
        }
        context.extend(words);
        context.drain(..context.len().saturating_sub(CONTEXT_WORDS));
    }
    (!is_sensitive_behind(named, &context, chunk)).then_some(context)
}

/// `true` if what is typed behind `before` may be a password: its last sentence or line speaks of
/// one, or one of its last words does.
#[must_use]
pub fn password_may_follow(before: &str) -> bool {
    let before = before.trim_end();
    word_for_password(&before[last_sentence_start(before)..]).is_some()
        || before.split_whitespace().rev().take(CONTEXT_WORDS).any(|w| word_for_password(w).is_some())
}

fn is_sensitive_behind(named: Option<(&str, usize)>, context: &[String], chunk: &str) -> bool {
    is_sensitive_chunk(chunk)
        || names_a_password(&format!("{} {chunk}", context.join(" ")))
        || named.is_some_and(|(word, _)| names_a_password(&format!("{word} {chunk}")))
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

    #[test]
    fn a_rejected_word_does_not_hide_that_a_password_was_named() {
        for (text, secret) in [
            ("WhatsApp şifrem kirazli77", "kirazli77"),
            ("yeni iPhone parolam mavikapi1987", "mavikapi1987"),
            ("PS5 şifrem kirazli77", "kirazli77"),
            ("bizim NETFLIX şifresi kirazli77", "kirazli77"),
            ("yeni şifrem GitHub için kirazli77", "kirazli77"),
            ("parolam YouTube tarafında mavikapi1987", "mavikapi1987"),
        ] {
            assert_eq!(learned(text), [], "{text}");
            assert!(names_a_password(text), "the sentence is not remembered: {text}");
            // Nor is it the word in front of the next one.
            let next = learned(&format!("{text} oldu"));
            assert!(next.iter().all(|(prev, _)| !prev.contains(secret)), "{next:?}");
        }
        // Three words later it is over, and everyday words are learned all along.
        assert_eq!(
            learned("şifrem GitHub için dün değişti win32"),
            pairs(&[("için dün değişti", "win32")])
        );
        assert_eq!(learned("NETFLIX şifresi değişti"), pairs(&[("NETFLIX şifresi", "değişti")]));
        assert_eq!(learned("ŞİFREMİ UNUTTUM YARDIM"), pairs(&[("ŞİFREMİ UNUTTUM", "YARDIM")]));
    }

    #[test]
    fn behind_unread_text_the_first_word_is_neither_learned_nor_context() {
        // A space at the front says that something stands there, maybe "şifrem:".
        for text in [" zumrut2026", " zumrutkale", " benim zumrut2026", " benim yeni zumrut2026"] {
            assert_eq!(learned(text), [], "{text}");
        }
        assert_eq!(learned(" zumrutkale oldu"), pairs(&[("", "oldu")]));
        assert_eq!(learned(" zumrut2026 oldu bugün"), pairs(&[("oldu", "bugün")]));
        assert_eq!(context_of_chunk(" zumrutkale ol"), Some(vec![]));
        assert_eq!(context_of_chunk(" zumrut"), None);
        // Everyday words go on right after it, and names with digits three words later.
        assert_eq!(learned(" dün akşam eve win32"), pairs(&[("akşam eve", "win32")]));
        // An empty box has no space at the front; nothing is missing there.
        assert_eq!(learned("win32"), pairs(&[("", "win32")]));
    }
}
