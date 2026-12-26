//! Finds the end of a sentence while it is being typed.

/// The marks a sentence ends with.
#[must_use]
pub fn is_sentence_mark(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// `true` if `text` ends with a closing mark, or with one inside quotes or brackets.
fn ends_a_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', ')', ']', '\u{201D}', '\u{2019}', '\u{00BB}'])
        .ends_with(is_sentence_mark)
}

/// Where the last sentence or line of `text` begins, which has no space at its end.
#[must_use]
pub fn last_sentence_start(text: &str) -> usize {
    text.char_indices()
        .rev()
        .find(|&(i, c)| {
            matches!(c, '\n' | '\r') || (c.is_whitespace() && ends_a_sentence(&text[..i]))
        })
        .map_or(0, |(i, c)| i + c.len_utf8())
}

/// The sentence in the typing buffer that `ch`, typed next, completes: Enter always completes one,
/// a space only behind a closing mark. The mark alone decides nothing, because it may stand inside
/// an address, a time or a password (`gizliportal.com`, `15.30`, `Zumrut2026!`).
///
/// `None` if the beginning is missing. After the caret has moved, the buffer starts with what stood
/// behind the first word it did not read.
#[must_use]
pub fn finished_sentence(buffer: &str, ch: char) -> Option<&str> {
    let enter = matches!(ch, '\n' | '\r');
    if !enter && !(ch.is_whitespace() && ends_a_sentence(buffer)) {
        return None;
    }
    let text = buffer.trim_end_matches([' ', '\t']);
    let start = last_sentence_start(text);
    let sentence = text[start..].trim();
    let cut_off = start == 0
        && buffer.starts_with(|c: char| {
            !c.is_alphanumeric() && !matches!(c, '"' | '\'' | '(' | '\u{201C}' | '\u{2018}' | '\u{00AB}')
        });
    (!cut_off && !sentence.is_empty()).then_some(sentence)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_without_its_beginning_is_not_captured() {
        let entered = |buffer| finished_sentence(buffer, '\n');
        assert_eq!(entered("Yarın gel"), Some("Yarın gel"));
        assert_eq!(entered("Olur. Yarın gel"), Some("Yarın gel"));
        assert_eq!(entered(" sabah gel"), None);
        assert_eq!(entered(".com adresine gel"), None);
        assert_eq!(entered(" sabah gel. Sonra ara"), Some("Sonra ara"));
        assert_eq!(entered(""), None);
        assert_eq!(entered("Yarın gel\n"), None, "Enter on an empty line");
    }

    #[test]
    fn a_mark_ends_a_sentence_only_when_a_space_follows() {
        for (typed, ch) in [
            ("Yeni adres gizliportal", '.'),
            ("Toplantı saat 15", '.'),
            ("Yeni parolam Zumrut2026", '!'),
            ("Yarın gelirim", ' '),
        ] {
            assert_eq!(finished_sentence(typed, ch), None, "{typed}{ch}");
        }
        for whole in [
            "Yeni adresimiz gizliportal.com.",
            "Yeni parolam Zumrut2026!",
            "Toplantı saat 15.30'da başlıyor.",
            "Bana \"yarın gelirim.\"",
            "Olur mu?",
        ] {
            let buffer = format!("Merhaba. {whole}");
            assert_eq!(finished_sentence(&buffer, ' '), Some(whole));
            assert_eq!(finished_sentence(&buffer, '\n'), Some(whole));
        }
    }
}
