//! PII, financial identifier, credential, and high-entropy secret filtering.
//!
//! All user-typed tokens pass through [`is_sensitive_or_pii`] before entering
//! even volatile staging memory so sensitive data never reaches disk or suggestions.

use std::collections::HashMap;

use core_types::{is_apostrophe, tr_to_lowercase};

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
const URL_DOMAIN_SUFFIXES: &[&str] = &[".com", ".org", ".net", ".edu", ".gov", ".io", ".co"];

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
/// full ISO 7064 Mod-97-10 checksum algorithm.
pub fn is_valid_tr_iban(s: &str) -> bool {
    let compact: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if compact.len() != 26 {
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
/// ignoring spaces and hyphens), regardless of checksum validity.
fn is_tr_iban_like(s: &str) -> bool {
    let compact: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'-')
        .collect();
    compact.len() >= 18
        && compact[0].eq_ignore_ascii_case(&b'T')
        && compact[1].eq_ignore_ascii_case(&b'R')
        && compact[2..].iter().all(|b| b.is_ascii_digit())
}

/// Validates a payment card number (13–19 ASCII digits, allowing spaces and `-`)
/// using the Luhn checksum algorithm.
pub fn is_valid_luhn_card(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }

    let mut digits = Vec::with_capacity(20);
    for b in trimmed.bytes() {
        if b.is_ascii_digit() {
            digits.push(b - b'0');
        } else if b == b' ' || b == b'-' {
            continue;
        } else {
            return false;
        }
    }

    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    if digits.iter().all(|&d| d == 0) {
        return false;
    }

    let mut sum: u32 = 0;
    for (idx, &d) in digits.iter().rev().enumerate() {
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
/// Returns `0.0` for empty strings.
pub fn shannon_entropy(s: &str) -> f64 {
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut total: usize = 0;
    for ch in s.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        total += 1;
    }

    if total == 0 {
        return 0.0;
    }

    let n = total as f64;
    let entropy: f64 = counts
        .values()
        .map(|&count| {
            let p = (count as f64) / n;
            -p * p.log2()
        })
        .sum();
    entropy.max(0.0)
}

/// Returns `true` if `s` is a pure numeric token (OTP, PIN, 11-digit ID, numeric phone/card-like
/// digit sequence).
fn is_numeric_pii_or_otp(s: &str) -> bool {
    // Any purely ASCII-digit token (covers 4-digit PINs, 6-digit OTPs, 11-digit TCKNs, etc.)
    if s.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }

    // Formatted digit-only sequences (spaces, hyphens, dots) with >= 4 digits (e.g. "482 910",
    // "0532-123-45-67", "100 000 001 46", "4111-1111-1111-1112").
    let mut digit_count = 0usize;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            digit_count += 1;
        } else if matches!(b, b' ' | b'-' | b'.') {
            continue;
        } else {
            return false;
        }
    }
    digit_count >= 4
}

/// Returns `true` if `s` looks like a URL or web domain.
fn is_url_like(s: &str) -> bool {
    let lower = tr_to_lowercase(s);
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

    for ch in s.chars() {
        char_len += 1;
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

    // Medium-length random alphanumeric passwords/secrets with heavy class mixing.
    if char_len >= 12 && upper >= 2 && lower >= 2 && digits >= 2 && shannon_entropy(s) >= 3.3 {
        return true;
    }

    false
}

/// Master PII & secret filter combining TCKN, TR IBAN, Luhn cards, high-entropy tokens,
/// secret prefixes, password-like tokens, URLs, emails, and numeric OTP/PIN strings.
///
/// Always run on the raw token **before** lowercasing so uppercase prefixes and
/// mixed-case password/entropy signals are preserved.
pub fn is_sensitive_or_pii(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return false;
    }

    // 1. Emails
    if trimmed.contains('@') {
        return true;
    }

    // 2. Turkish Kimlik Numarası (valid checksum or any 11-digit / pure numeric OTP/PIN)
    if is_valid_tckn(trimmed) || is_numeric_pii_or_otp(trimmed) {
        return true;
    }

    // 3. Turkish IBAN (valid ISO 7064 Mod-97-10 or any TR + >=16 digits)
    if is_valid_tr_iban(trimmed) || is_tr_iban_like(trimmed) {
        return true;
    }

    // 4. Luhn payment card numbers
    if is_valid_luhn_card(trimmed) {
        return true;
    }

    // 5. URLs & domains
    if is_url_like(trimmed) {
        return true;
    }

    // 6. High-entropy tokens, API key prefixes, and mixed password-like tokens
    if is_secret_or_password_like(trimmed) {
        return true;
    }

    false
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
}
