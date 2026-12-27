//! PII, financial identifier, credential, and high-entropy secret filtering.
//!
//! All user-typed tokens pass through [`is_sensitive_or_pii`] before entering
//! even volatile staging memory so sensitive data never reaches disk or suggestions.

use std::borrow::Cow;
use std::collections::HashMap;

use core_types::{ascii_fold_tr, is_apostrophe, tr_to_lowercase, tr_to_lowercase_cow};

/// Known API key, token, and credential prefixes that must always be rejected.
const SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "sk_live_",
    "sk_test_",
    "pk_live_",
    "pk_test_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "AKIA",
    "ASIA",
    "eyJ",
    "AIza",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "glpat-",
    "hf_",
    "npm_",
    "ya29.",
    "SG.",
];

/// URL path / TLD markers checked on Turkish-lowercased tokens.
const URL_CONTAINS_MARKERS: &[&str] = &[
    "://",
    ".com/",
    ".org/",
    ".net/",
    ".edu/",
    ".gov/",
    ".io/",
    ".tr/",
    ".com.tr",
    ".gov.tr",
    ".edu.tr",
    ".org.tr",
    ".net.tr",
];

/// Domain suffixes treated as URLs when attached to a host token.
const URL_DOMAIN_SUFFIXES: &[&str] = &[
    ".com", ".org", ".net", ".edu", ".gov", ".io", ".co", ".tr", ".dev", ".app", ".info", ".biz",
    ".xyz", ".me", ".ai", ".online", ".shop", ".site",
];

/// Suffixes that are still recognised when a Turkish one is typed right behind them, as in
/// `ornek.comda`. Shorter ones would match the beginning of a word after a missing space.
const URL_SUFFIXES_WITH_ENDING: &[&str] =
    &[".com", ".net", ".org", ".edu", ".gov", ".online", ".shop", ".xyz"];
const LONGEST_ENDING: usize = 5;

/// This many digits in a row are a code, whatever letters stand next to them.
const CODE_DIGITS: usize = 5;

/// Marks people put into passwords but hardly into words.
const PASSWORD_MARKS: &str = "#$*!?&_+=^~%@";

/// This many digits in one token are an ID, phone, card or account number however they are written.
/// Two dates or two clock times joined by a dash stay below it.
const LONG_NUMBER_DIGITS: usize = 9;

/// Marks that join two things in one stretch of typing, e.g. `şifrem:Zumrut2026!`.
const PART_SEPARATORS: &[char] = &[
    ':', '=', ',', ';', '/', '\\', '|', '?', '&', '"', '\u{201C}', '\u{201D}', '\u{00AB}',
    '\u{00BB}', '(', ')', '[', ']', '{', '}', '<', '>',
];

/// Validates an 11-digit Turkish Identity Number (T.C. Kimlik Numarası).
///
/// Algorithm:
/// - Exactly 11 ASCII digits after trimming surrounding whitespace.
/// - First digit `d1 != 0`.
/// - `((d1 + d3 + d5 + d7 + d9) * 7 - (d2 + d4 + d6 + d8)) mod 10 == d10`
///   (using Euclidean modulo so negative differences wrap cleanly into `0..=9`).
/// - `(d1 + d2 + ... + d10) mod 10 == d11`.
pub fn is_valid_tckn(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.len() != 11 || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }

    let mut d = [0i32; 11];
    for (slot, b) in d.iter_mut().zip(trimmed.bytes()) {
        *slot = i32::from(b - b'0');
    }

    if d[0] == 0 {
        return false;
    }

    let odd_sum = d[0] + d[2] + d[4] + d[6] + d[8];
    let even_sum = d[1] + d[3] + d[5] + d[7];
    let expected_d10 = (odd_sum * 7 - even_sum).rem_euclid(10);
    if expected_d10 != d[9] {
        return false;
    }

    let first_ten_sum: i32 = d[..10].iter().sum();
    (first_ten_sum % 10) == d[10]
}

/// Validates a Turkish IBAN (`TR` + 24 digits, ignoring ASCII whitespace) using the
/// full ISO 7064 Mod-97-10 checksum algorithm (zero heap allocations).
pub fn is_valid_tr_iban(s: &str) -> bool {
    if s.len() < 26 {
        return false;
    }
    let mut compact = [0u8; 26];
    let mut len = 0usize;
    for b in s.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if len >= 26 {
            return false;
        }
        compact[len] = b;
        len += 1;
    }
    if len != 26 {
        return false;
    }
    if !compact[0].eq_ignore_ascii_case(&b'T') || !compact[1].eq_ignore_ascii_case(&b'R') {
        return false;
    }
    if !compact[2..].iter().all(|b| b.is_ascii_digit()) {
        return false;
    }

    // Rearrange first 4 characters ("TR" + 2 check digits) to the end and compute mod 97.
    let mut rem: u32 = 0;
    for &b in compact[4..].iter().chain(compact[..4].iter()) {
        rem = update_iban_mod97(rem, b);
    }
    rem == 1
}

#[inline]
fn update_iban_mod97(mut rem: u32, byte: u8) -> u32 {
    if byte.is_ascii_digit() {
        (rem * 10 + u32::from(byte - b'0')) % 97
    } else {
        // ISO 7064 letter mapping: A=10 .. Z=35 (always two decimal digits).
        let upper = byte.to_ascii_uppercase();
        let val = u32::from(upper - b'A') + 10;
        rem = (rem * 10 + (val / 10)) % 97;
        (rem * 10 + (val % 10)) % 97
    }
}

/// Returns `true` if `s` looks like a Turkish IBAN prefix (`TR` followed by >= 16 digits,
/// ignoring spaces and hyphens), regardless of checksum validity (zero heap allocations).
#[inline]
fn is_tr_iban_like(s: &str) -> bool {
    if s.len() < 18 {
        return false;
    }
    let mut seen = 0usize;
    for b in s.bytes() {
        if b.is_ascii_whitespace() || b == b'-' {
            continue;
        }
        match seen {
            0 => {
                if !b.eq_ignore_ascii_case(&b'T') {
                    return false;
                }
            }
            1 => {
                if !b.eq_ignore_ascii_case(&b'R') {
                    return false;
                }
            }
            _ => {
                if !b.is_ascii_digit() {
                    return false;
                }
            }
        }
        seen += 1;
    }
    seen >= 18
}

/// Validates a payment card number (13–19 ASCII digits, allowing spaces and `-`)
/// using the Luhn checksum algorithm (zero heap allocations).
pub fn is_valid_luhn_card(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.len() < 13 || !trimmed.as_bytes()[0].is_ascii_digit() {
        return false;
    }

    let mut digits = [0u8; 19];
    let mut len = 0usize;
    let mut all_zero = true;
    for b in trimmed.bytes() {
        if b.is_ascii_digit() {
            if len >= 19 {
                return false;
            }
            let d = b - b'0';
            if d != 0 {
                all_zero = false;
            }
            digits[len] = d;
            len += 1;
        } else if b == b' ' || b == b'-' {
            continue;
        } else {
            return false;
        }
    }

    if len < 13 || all_zero {
        return false;
    }

    let mut sum: u32 = 0;
    for (idx, &d) in digits[..len].iter().rev().enumerate() {
        let mut val = u32::from(d);
        if idx % 2 == 1 {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        sum += val;
    }
    sum.is_multiple_of(10)
}

/// Computes the Shannon entropy of `s` in bits per Unicode scalar value (`char`).
///
/// Uses zero-allocation stack histograms for ASCII and typical Turkish strings.
pub fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut ascii = [0u32; 128];
    let mut non_ascii = [('\0', 0u32); 32];
    let mut non_ascii_len = 0usize;
    let mut overflow: Option<HashMap<char, u32>> = None;
    let mut total: usize = 0;

    for ch in s.chars() {
        total += 1;
        let cp = ch as u32;
        if cp < 128 {
            ascii[cp as usize] += 1;
        } else if let Some(map) = overflow.as_mut() {
            *map.entry(ch).or_insert(0) += 1;
        } else if let Some(slot) = non_ascii[..non_ascii_len].iter_mut().find(|(c, _)| *c == ch) {
            slot.1 += 1;
        } else if non_ascii_len < non_ascii.len() {
            non_ascii[non_ascii_len] = (ch, 1);
            non_ascii_len += 1;
        } else {
            let mut map = HashMap::with_capacity(48);
            for &(c, cnt) in &non_ascii {
                map.insert(c, cnt);
            }
            *map.entry(ch).or_insert(0) += 1;
            overflow = Some(map);
        }
    }

    if total == 0 {
        return 0.0;
    }

    let n = total as f64;
    let mut entropy = 0.0f64;
    for &count in &ascii {
        if count > 0 {
            let p = (count as f64) / n;
            entropy -= p * p.log2();
        }
    }
    if let Some(map) = overflow {
        for &count in map.values() {
            let p = (count as f64) / n;
            entropy -= p * p.log2();
        }
    } else {
        for &(_, count) in &non_ascii[..non_ascii_len] {
            let p = (count as f64) / n;
            entropy -= p * p.log2();
        }
    }
    entropy.max(0.0)
}

/// Returns `true` if `s` is a pure numeric token (OTP, PIN, 11-digit ID, numeric phone/card-like
/// digit sequence).
#[inline]
fn is_numeric_pii_or_otp(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    // Fast rejection for normal alphabetic words on byte 0.
    let b0 = bytes[0];
    if !(b0.is_ascii_digit() || matches!(b0, b' ' | b'-' | b'.')) {
        return false;
    }
    let mut all_digits = true;
    let mut digit_count = 0usize;
    for &b in bytes {
        if b.is_ascii_digit() {
            digit_count += 1;
        } else if matches!(b, b' ' | b'-' | b'.') {
            all_digits = false;
        } else {
            return false;
        }
    }
    all_digits || digit_count >= 4
}

/// Returns `true` if `s` looks like a URL or web domain.
#[inline]
fn is_url_like(s: &str) -> bool {
    // Every URL marker and TLD suffix requires ASCII '.' or ':'.
    if !s.as_bytes().iter().any(|&b| b == b'.' || b == b':') {
        return false;
    }
    let lower = tr_to_lowercase_cow(s);
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("ftp://")
        || lower.starts_with("www.")
    {
        return true;
    }
    if URL_CONTAINS_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    if !lower.contains(char::is_whitespace) {
        let with_ending = URL_SUFFIXES_WITH_ENDING.iter().any(|suffix| {
            lower.rfind(suffix).is_some_and(|at| {
                lower[..at].ends_with(char::is_alphanumeric)
                    && lower[at + suffix.len()..].chars().count() <= LONGEST_ENDING
            })
        });
        if with_ending {
            return true;
        }
        for suffix in URL_DOMAIN_SUFFIXES {
            if let Some(host) = lower.strip_suffix(suffix) {
                if !host.is_empty() && host.chars().any(char::is_alphanumeric) {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` if `s` looks like a secret API key, password, or high-entropy token.
fn is_secret_or_password_like(s: &str) -> bool {
    if SECRET_PREFIXES.iter().any(|prefix| s.starts_with(prefix)) {
        return true;
    }

    let mut char_len = 0usize;
    let mut upper = 0usize;
    let mut lower = 0usize;
    let mut digits = 0usize;
    let mut symbols = 0usize;
    let mut password_marks = 0usize;

    for ch in s.chars() {
        char_len += 1;
        password_marks += usize::from(PASSWORD_MARKS.contains(ch));
        if ch.is_ascii_digit() {
            digits += 1;
        } else if ch.is_uppercase() {
            upper += 1;
        } else if ch.is_lowercase() {
            lower += 1;
        } else if !ch.is_whitespace() && !is_apostrophe(ch) {
            symbols += 1;
        }
    }

    // High-entropy token / API key / random secret.
    if char_len >= 16 && shannon_entropy(s) >= 3.8 {
        return true;
    }

    // Mixed digits + symbols + uppercase password-like tokens (e.g. "P@ssw0rd!", "Tr#2026Abc").
    if char_len >= 6 && upper >= 1 && digits >= 1 && symbols >= 1 {
        return true;
    }

    // The same without a capital, e.g. "zumrut2026!" or "zumrut_2026".
    if char_len >= 8 && digits >= 1 && upper + lower >= 3 && password_marks >= 1 && !is_number_with_ending(s) {
        return true;
    }

    // Medium-length random alphanumeric passwords/secrets with heavy class mixing.
    if char_len >= 12 && upper >= 2 && lower >= 2 && digits >= 2 && shannon_entropy(s) >= 3.3 {
        return true;
    }

    false
}

/// `3.katta!`, `%50'sinden`, `2026'daki?`: a small number or a year with a Turkish ending, maybe
/// at the end of a question.
fn is_number_with_ending(s: &str) -> bool {
    if let Some((year, ending)) = s.split_once(is_apostrophe) {
        if is_year(year) && is_ending(ending) && ending.chars().count() <= LONGEST_ENDING + 1 {
            return true;
        }
    }
    let s = s.trim_start_matches('%').trim_end_matches(['!', '?', '.']);
    let Some(at) = s.find(|c: char| c == '.' || is_apostrophe(c)) else {
        return false;
    };
    let ending = s[at..].trim_start_matches(|c: char| c == '.' || is_apostrophe(c));
    let mut parts = s[..at].split(',');
    parts.next().is_some_and(|n| is_number(n, 3))
        && parts.next().is_none_or(|n| is_number(n, 2))
        && parts.next().is_none()
        && !ending.is_empty()
        && ending.chars().all(char::is_alphabetic)
}

/// One to `max` digits and nothing else.
fn is_number(s: &str, max: usize) -> bool {
    (1..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_year(s: &str) -> bool {
    is_number(s, 4) && s.len() == 4 && (s.starts_with('1') || s.starts_with("20"))
}

/// `25.12.2026`
fn is_date(s: &str) -> bool {
    let within = |part: Option<&str>, max: u8| {
        part.is_some_and(|p| is_number(p, 2) && p.parse().is_ok_and(|n: u8| (1..=max).contains(&n)))
    };
    let mut parts = s.split('.');
    within(parts.next(), 31)
        && within(parts.next(), 12)
        && parts.next().is_some_and(is_year)
        && parts.next().is_none()
}

/// A price with its small change: `1250,50`, `1.250,50`, `1250,50TL`.
fn is_price(s: &str) -> bool {
    let s = ["TL", "tl", "₺", "€", "$"].iter().find_map(|unit| s.strip_suffix(unit)).unwrap_or(s);
    let Some((whole, change)) = s.split_once(',') else {
        return false;
    };
    let mut groups = whole.split('.');
    let first = groups.next().unwrap_or_default();
    let rest: Vec<&str> = groups.collect();
    is_number(change, 2)
        && (if rest.is_empty() { is_number(first, 4) } else { is_number(first, 3) })
        && rest.len() <= 2
        && rest.iter().all(|g| g.len() == 3 && is_number(g, 3))
}

/// `text` without characters that cannot be seen; they could split a number unnoticed.
fn visible(text: &str) -> Cow<'_, str> {
    let hidden =
        |c: char| matches!(c, '\u{AD}' | '\u{200B}'..='\u{200F}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}');
    if text.contains(hidden) {
        Cow::Owned(text.replace(hidden, ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// Master PII & secret filter combining TCKN, TR IBAN, Luhn cards, high-entropy tokens,
/// secret prefixes, password-like tokens, URLs, emails, and numeric OTP/PIN strings.
///
/// Always run on the raw token **before** lowercasing so uppercase prefixes and
/// mixed-case password/entropy signals are preserved. The part before a Turkish suffix is judged
/// on its own too, so `12345678901'in` is as sensitive as `12345678901`.
pub fn is_sensitive_or_pii(token: &str) -> bool {
    let token = visible(token);
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return false;
    }
    is_numeric_pii_or_otp(trimmed)
        || is_sensitive_text(trimmed)
        || trimmed
            .trim_start_matches(is_apostrophe)
            .split_once(is_apostrophe)
            .is_some_and(|(stem, ending)| {
                let everyday = is_year(stem) || is_date(stem) || is_price(stem);
                if is_ending(ending) {
                    !everyday && is_sensitive_part(stem)
                } else {
                    let digits = trimmed.bytes().filter(u8::is_ascii_digit).count();
                    digits >= CODE_DIGITS || is_sensitive_part(stem)
                }
            })
}

/// What Turkish puts behind an apostrophe: letters, maybe with the end of the sentence.
fn is_ending(s: &str) -> bool {
    s.trim_end_matches(['!', '?', '.', ',', '\u{2026}'])
        .chars()
        .all(|c| c.is_alphabetic() || is_apostrophe(c))
}

/// Everything [`is_sensitive_or_pii`] checks except short plain numbers.
fn is_sensitive_text(s: &str) -> bool {
    s.as_bytes().contains(&b'@')
        || s.bytes().filter(u8::is_ascii_digit).count() >= LONG_NUMBER_DIGITS
        || s.split(|c: char| !c.is_ascii_digit()).any(|run| run.len() >= CODE_DIGITS)
        || is_tr_iban_like(s)
        || is_url_like(s)
        || is_secret_or_password_like(s)
}

/// Checks a piece of a longer token. Years, clock times and small numbers are everyday words
/// there (`2026'nın`, `15.30'da`, `10:00`), other numbers are codes. Unlike for [`is_year`], a year
/// is a recent one: behind a label, `1453` is as likely a PIN as a year.
fn is_sensitive_part(part: &str) -> bool {
    let digits = part.bytes().filter(u8::is_ascii_digit).count();
    let year = part.len() == 4 && (part.starts_with("19") || part.starts_with("20"));
    let code = digits >= 5 || (digits == 4 && part.len() == 4 && !year);
    (code && is_numeric_pii_or_otp(part)) || is_sensitive_text(part)
}

/// Checks everything typed between two spaces, punctuation included. The marks a sentence puts
/// around a word (quotes, brackets, a final `.` or `,`) do not count as part of it, but `!`, `#`
/// and the like may belong to a password and stay.
pub fn is_sensitive_chunk(chunk: &str) -> bool {
    let quote = |c: char| is_apostrophe(c) || matches!(c, '"' | '\u{201C}' | '\u{201D}' | '\u{00AB}' | '\u{00BB}');
    let chunk = visible(chunk);
    let bare = chunk
        .trim()
        .trim_start_matches(|c: char| quote(c) || matches!(c, '(' | '[' | '{' | '<' | '-' | '\u{2013}' | '\u{2014}'))
        .trim_end_matches(|c: char| {
            quote(c) || matches!(c, ')' | ']' | '}' | '>' | ',' | ';' | ':' | '.' | '\u{2026}')
        });
    // The comma would split it into two numbers.
    let (stem, ending) = bare.split_once(is_apostrophe).unwrap_or((bare, ""));
    if is_price(stem) && is_ending(ending) {
        return names_a_password(bare);
    }
    let core = bare.trim_matches(|c: char| !c.is_alphanumeric() && !matches!(c, '@' | ':' | '/'));
    is_sensitive_or_pii(bare)
        || is_sensitive_or_pii(core)
        || (bare.contains(PART_SEPARATORS)
            && bare.split(PART_SEPARATORS).any(|part| {
                let part = part.trim_matches(|c: char| is_apostrophe(c) || c == '.');
                let stem = part.split(is_apostrophe).next().unwrap_or(part);
                is_sensitive_part(part) || is_sensitive_part(stem)
            }))
        || names_a_password(bare)
}

/// `true` if `text` talks about a password and holds something that may be one: a digit, a mark or
/// a capital inside a word. A password of small letters alone looks like any other word.
pub fn names_a_password(text: &str) -> bool {
    if word_for_password(text).is_none() {
        return false;
    }
    // In a text of capitals alone they say nothing.
    let shouted = !text.chars().any(char::is_lowercase);
    let mut starts_sentence = true;
    password_text_words(text)
        .any(|word| {
            let first = std::mem::replace(
                &mut starts_sentence,
                word.ends_with(['.', '!', '?', '\u{2026}']),
            );
            looks_like_a_password(word)
                || (!first && !shouted && word_for_password(word).is_none() && is_oddly_capitalised(word))
        })
}

/// [`names_a_password`] for a sentence behind one that has named it.
pub fn holds_the_named_password(sentence: &str) -> bool {
    names_a_password(&format!("şifre {sentence}"))
}

/// The word in `text` that means password, with whatever ending it has.
pub(crate) fn word_for_password(text: &str) -> Option<&str> {
    password_text_words(text).find(|word| {
        // Folded, because SIFREM typed without Turkish letters has a dotless i when lowercased.
        let plain = ascii_fold_tr(&tr_to_lowercase(word));
        ["sifre", "parola", "password"].iter().any(|w| plain.contains(w))
    })
}

/// Words the way they stand in `şifrem:Zumrut` and `parola = Zumrut`.
fn password_text_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| c.is_whitespace() || matches!(c, ':' | '='))
        .filter(|word| !word.is_empty())
}

/// A digit, a mark or a capital inside the word.
fn looks_like_a_password(word: &str) -> bool {
    let word =
        word.trim_end_matches(['.', ',', ';', '!', '?', '\u{2026}', '"', ')', '\u{201D}']);
    let capital_inside = word
        .chars()
        .zip(word.chars().skip(1))
        .any(|(a, b)| a.is_lowercase() && b.is_uppercase());
    capital_inside
        || word.bytes().any(|b| b.is_ascii_digit())
        || word.contains(|c| PASSWORD_MARKS.contains(c))
}

/// `Kirazagaci!`, `KIRAZAGACI`, `Kiraz-Agaci`. Names look like this too, abbreviations and `Wi-Fi`
/// do not.
fn is_oddly_capitalised(word: &str) -> bool {
    let plain = word.trim_matches(|c: char| !c.is_alphanumeric());
    let starts_big = plain.starts_with(char::is_uppercase);
    let all_big = plain.chars().count() >= 5 && plain.chars().all(char::is_uppercase);
    let joined = plain
        .split_once('-')
        .is_some_and(|(a, b)| a.chars().count() >= 3 && b.chars().count() >= 3);
    starts_big && (word.contains('!') || all_big || joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tckn_valid_and_invalid_checksums() {
        // Standard valid TCKN
        assert!(is_valid_tckn("10000000146"));
        // Negative (odd*7 - even) difference case: odd=5, even=36 -> (35-36) rem_euclid 10 = 9
        assert!(is_valid_tckn("19191919190"));

        // Invalid: starts with 0
        assert!(!is_valid_tckn("00000000000"));
        assert!(!is_valid_tckn("01234567890"));
        // Invalid: bad d11
        assert!(!is_valid_tckn("10000000145"));
        // Invalid: bad d10
        assert!(!is_valid_tckn("10000000157"));
        // Invalid: wrong length or non-digits
        assert!(!is_valid_tckn("1000000014"));
        assert!(!is_valid_tckn("100000001460"));
        assert!(!is_valid_tckn("1000000014a"));

        // Any 11-digit numeric string is rejected by is_sensitive_or_pii regardless of checksum
        assert!(is_sensitive_or_pii("10000000146"));
        assert!(is_sensitive_or_pii("10000000145"));
        assert!(is_sensitive_or_pii("12345678901"));
    }

    #[test]
    fn tr_iban_valid_and_invalid_checksums() {
        // Standard valid TR IBAN (both compact and spaced, mixed case)
        assert!(is_valid_tr_iban("TR330006100519786457841326"));
        assert!(is_valid_tr_iban("TR33 0006 1005 1978 6457 8413 26"));
        assert!(is_valid_tr_iban("tr33 0006 1005 1978 6457 8413 26"));

        // Invalid checksum
        assert!(!is_valid_tr_iban("TR340006100519786457841326"));
        // Wrong country prefix
        assert!(!is_valid_tr_iban("DE89370400440532013000"));
        // Too short
        assert!(!is_valid_tr_iban("TR33000610051978"));

        // Both valid IBAN and any TR + >=16 digits rejected by master filter
        assert!(is_sensitive_or_pii("TR33 0006 1005 1978 6457 8413 26"));
        assert!(is_sensitive_or_pii("TR340006100519786457841326"));
        assert!(is_sensitive_or_pii("TR1234567890123456"));
    }

    #[test]
    fn luhn_credit_cards() {
        assert!(is_valid_luhn_card("4111111111111111"));
        assert!(is_valid_luhn_card("4111 1111 1111 1111"));
        assert!(is_valid_luhn_card("4532-0151-1283-0366"));

        // Invalid Luhn digit
        assert!(!is_valid_luhn_card("4111111111111112"));
        // Too short / too long / all zeros / non-digit
        assert!(!is_valid_luhn_card("411111111111"));
        assert!(!is_valid_luhn_card("0000000000000000"));
        assert!(!is_valid_luhn_card("4111-1111-1111-111a"));

        assert!(is_sensitive_or_pii("4532-0151-1283-0366"));
    }

    #[test]
    fn entropy_secrets_otps_urls_and_emails() {
        assert_eq!(shannon_entropy(""), 0.0);
        assert_eq!(shannon_entropy("aaaa"), 0.0);
        assert!((shannon_entropy("ab") - 1.0).abs() < 1e-9);
        assert!(shannon_entropy("k9J2mP4qR7sT1vW5xY8zB3cD6fG0hL9n") >= 3.8);

        // API keys & prefixes
        assert!(is_sensitive_or_pii("sk-proj-abc123456789"));
        assert!(is_sensitive_or_pii("ghp_1234567890abcdef"));
        assert!(is_sensitive_or_pii("AKIAIOSFODNN7EXAMPLE"));
        assert!(is_sensitive_or_pii("eyJhbGciOiJIUzI1NiJ9"));
        assert!(is_sensitive_or_pii("AIzaSyD-9x8y7z6w5v4u"));
        assert!(is_sensitive_or_pii("xoxb-123456-abcdef"));

        // Random 32-char high-entropy token without known prefix
        assert!(is_sensitive_or_pii("k9J2mP4qR7sT1vW5xY8zB3cD6fG0hL9n"));

        // Mixed password-like tokens
        assert!(is_sensitive_or_pii("P@ssw0rd!"));
        assert!(is_sensitive_or_pii("Tr#2026Abc"));

        // Numeric OTP / PIN
        assert!(is_sensitive_or_pii("849201"));
        assert!(is_sensitive_or_pii("123456"));
        assert!(is_sensitive_or_pii("4829"));
        assert!(is_sensitive_or_pii("482 910"));

        // URLs & emails
        assert!(is_sensitive_or_pii("https://example.com/path"));
        assert!(is_sensitive_or_pii("http://localhost:8080"));
        assert!(is_sensitive_or_pii("www.ornek.com.tr"));
        assert!(is_sensitive_or_pii("ornek.com/login"));
        assert!(is_sensitive_or_pii("kasim@example.com"));
    }

    #[test]
    fn normal_turkish_words_and_tech_terms_are_not_flagged() {
        let allowed = [
            "merhaba",
            "İstanbul'da",
            "gerçekleştirebileceğimiz",
            "cumhurbaşkanlığı",
            "2026'da",
            "docker'ı",
            "teşekkürler",
            "görüşürüz",
            "Win32",
            "Direct2D",
            "Base64",
            "Rust'ta",
            "iOS'ta",
        ];
        for word in allowed {
            assert!(
                !is_sensitive_or_pii(word),
                "legitimate token '{word}' was falsely flagged as sensitive/PII"
            );
        }
    }

    #[test]
    fn numbers_and_secrets_with_a_turkish_suffix_are_rejected() {
        for sensitive in [
            "12345678901'in",
            "12345678901\u{2019}in",
            "'12345678901'in",
            "849201'i",
            "4821'i",
            "05321234567'yi",
            "+905321234567",
            "123/456/789/01",
            "TR330006100519786457841326'ya",
            "4111111111111111'in",
            "ornek.com'a",
            "Zumrut#Kale2026'nın",
        ] {
            assert!(is_sensitive_or_pii(sensitive), "{sensitive}");
        }
        for allowed in [
            "2026'da", "2026'nın", "1999'da", "15.30'da", "10:00'da", "3.katta", "500'ü", "Win32'de",
            "25/12/2026'da", "10:30-11:45'te",
        ] {
            assert!(!is_sensitive_or_pii(allowed), "{allowed}");
        }
    }

    #[test]
    fn a_chunk_is_judged_as_a_whole_and_by_its_parts() {
        for sensitive in [
            "Zumrut2026!",
            "#Zumrut2026",
            "\"Zumrut2026!\"",
            "\u{201C}Zumrut2026!\u{201D}.",
            "'Zumrut2026!',",
            "(Zumrut2026!)",
            "şifrem:Zumrut2026!",
            "şifrem:zumrut2026",
            "parola=zumrut2026",
            "adım:ayse,kod:482913",
            "kod:4821'i",
            "no:12345678901'in",
            "(0532)1234567",
            "gizliportal.com",
            "gizliportal.com.",
            "gizliportal.com'a,",
            "bkz:gizliportal.dev/giris",
            "ayse@ornek.com,",
            "192.168.1.1:8080",
        ] {
            assert!(is_sensitive_chunk(sensitive), "{sensitive}");
        }
        for allowed in [
            "geldim,", "(yarın)", "\"tamam\"", "Windows11", "Windows11.", "3.katta", "15.30'da",
            "2026'nın", "10:00'da,", "evet/hayır", "şifrem:", "yarın...", "geldim.Sonra", "1,5",
            "2025/2026", "'kerem'in",
        ] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
    }

    #[test]
    fn passwords_need_no_capital_to_be_recognised() {
        for sensitive in [
            "zumrut2026!", "zumrut#2026", "zumrut_2026", "$2026zumrut", "\"zumrut2026!\"", "zumrut2026!,",
        ] {
            assert!(is_sensitive_chunk(sensitive), "{sensitive}");
        }
        for allowed in ["3.katta!", "5'inde?", "%50'sinden", "%12,5'inden", "10.sınıfta?!", "geldim!"] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
    }

    #[test]
    fn an_address_or_a_code_is_recognised_with_letters_attached() {
        for sensitive in [
            "gizliportal.comda", "gizliportal.comdan", "gizliportal.com-da", "gizliportal.netteki",
            "gizliportal.online", "gizliportal.shop", "gizliportal.site", "gizliportal.shop'ta",
            "482913ü", "849201nolu", "kod-482913", "kod482913", "482\u{200B}913",
            "482\u{2060}913'ü", "1\u{200D}2345678901",
        ] {
            assert!(is_sensitive_chunk(sensitive), "{sensitive}");
        }
        for allowed in ["geldim.sonra", "iletişim.komisyon", "2.5'ten", "bölüm-12", "A101'e"] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
    }

    #[test]
    fn years_dates_and_prices_are_everyday_text() {
        for allowed in [
            "1453'te", "1881'de", "1800'lerde", "2026'nın", "25.12.2026'da", "1.5.2026'ya",
            "25/12/2026'da", "1250,50", "1250,50'ye", "1.250,50", "138.354,07", "1250,50TL",
            "(1250,50)",
        ] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
        for sensitive in [
            "2100'e", "0999'u", "4821'i", "45.12.2026'da", "482913,50", "482.91,50", "4829,1300",
            "kod:1453", "1453", "123.456.789.012,50",
        ] {
            assert!(is_sensitive_chunk(sensitive), "{sensitive}");
        }
    }

    #[test]
    fn a_word_beside_the_word_password_may_be_one() {
        for sensitive in [
            "Yeni şifrem ZumrutKale olarak değişti",
            "Yeni şifrem Zumrut!Kale# olarak değişti",
            "parolam zumrut_kale oldu",
            "şifrem:ZumrutKale",
            "SIFREM artık zumrut2026 oldu",
            "ŞIFRE zumrut2026",
            "ŞİFREM zumrut2026",
        ] {
            assert!(names_a_password(sensitive), "{sensitive}");
        }
        for allowed in [
            "Şifremi unuttum, bana yeniden gönderir misin?",
            "Ahmet e-posta şifresini yine unutmuş!",
            "\"Şifre\" sözcüğünü İzmir'de duydum...",
            "ZumrutKale adında bir yer",
        ] {
            assert!(!names_a_password(allowed), "{allowed}");
        }
    }

    #[test]
    fn a_price_does_not_hide_the_word_for_password() {
        for named in ["1250,50'şifrem", "1.250,50TL'parola", "(12345,50'şifre)"] {
            assert!(is_sensitive_chunk(named), "{named}");
        }
        for allowed in ["1250,50'ye", "1.250,50TL'lik", "(1250,50)"] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
    }

    #[test]
    fn four_digits_behind_a_label_stay_a_code_unless_they_are_a_recent_year() {
        // On its own `1453'te` is a year. Behind a label the same digits are as likely a PIN, and
        // every tenth of those starts with a 1.
        for code in ["kod:1453'te", "pin:1234'tür", "kod=1071'i"] {
            assert!(is_sensitive_chunk(code), "{code}");
        }
        for allowed in ["yıl:1923'te", "tarih:2026'da", "1453'te"] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
    }

    #[test]
    fn a_year_or_a_price_excuses_only_a_turkish_ending() {
        for sensitive in [
            "12,50'ayse@ornek.com",
            "12,50'TR330006100519786457841326",
            "12,50'4543590012345674",
            "1987'4321",
            "25.12.2026'4321",
            "1987\u{2019}4321!",
        ] {
            assert!(is_sensitive_chunk(sensitive), "{sensitive}");
        }
        assert!(is_sensitive_or_pii("1987'4321"));
        for allowed in ["12,50'ye", "1453'te", "2026'daki?", "2025'ten!", "2026'da,", "25.12.2026'da!"] {
            assert!(!is_sensitive_chunk(allowed), "{allowed}");
        }
        assert!(is_sensitive_chunk("2026.zumrut!"));
    }

    #[test]
    fn beside_the_word_password_a_capital_is_enough_to_doubt() {
        for sensitive in [
            "Yeni şifrem Kirazagaci! oldu",
            "Yeni şifrem Kirazagaci!",
            "şifrem:Kirazagaci!",
            "Yeni şifrem KIRAZAGACI oldu",
            "Yeni şifrem Kiraz-Agaci oldu",
        ] {
            assert!(names_a_password(sensitive), "{sensitive}");
        }
        for allowed in [
            "Yeni şifrem oldu!",
            "Tamam! Şifremi değiştirdim",
            "Şifre değişti. Tamam!",
            "Yeni Şifrem!",
            "Wi-Fi şifresi ne?",
            "e-Devlet şifremi unuttum",
            "Ahmet TC ile SMS şifresi istedi",
            "ŞİFREMİ UNUTTUM YARDIM EDİN",
        ] {
            assert!(!names_a_password(allowed), "{allowed}");
        }
    }
}
