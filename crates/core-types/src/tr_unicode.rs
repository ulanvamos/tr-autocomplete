//! Turkish-aware Unicode normalization, casing, ASCII folding, mojibake repair,
//! apostrophe normalization, and tokenization utilities.

use unicode_normalization::UnicodeNormalization;

/// Windows-1254 / ISO-8859-9 misdecoded as Windows-1252 / Latin-1 mojibake mapping.
pub const MOJIBAKE_MAP: &[(char, char)] = &[
    ('þ', 'ş'),
    ('ý', 'ı'),
    ('ð', 'ğ'),
    ('Þ', 'Ş'),
    ('Ý', 'İ'),
    ('Ð', 'Ğ'),
];

/// Returns `true` if `c` is an ASCII or typographic apostrophe used in Turkish orthography.
#[inline]
pub fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '\u{2019}' | '\u{2018}' | '`' | '\u{00B4}' | '\u{02BC}')
}

/// Converts text to lowercase using strict Turkish casing rules.
///
/// Normalizes to NFC first so decomposed sequences like `I` + U+0307 become `İ` before mapping:
/// - `I` -> `ı`
/// - `İ` -> `i`
pub fn tr_to_lowercase(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfc() {
        match c {
            'I' => out.push('ı'),
            'İ' => out.push('i'),
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Converts text to uppercase using strict Turkish casing rules.
///
/// Normalizes to NFC first:
/// - `i` -> `İ`
/// - `ı` -> `I`
pub fn tr_to_uppercase(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfc() {
        match c {
            'i' => out.push('İ'),
            'ı' => out.push('I'),
            other => {
                for uc in other.to_uppercase() {
                    out.push(uc);
                }
            }
        }
    }
    out
}

/// Projects the casing style of `typed` onto a Turkish lowercase candidate `candidate_lower`.
///
/// Rules:
/// - Empty `typed` or no alphabetic chars -> returns NFC lowercase candidate.
/// - ALL CAPS (`>= 2` alphabetic chars and all uppercase) -> `tr_to_uppercase(candidate_lower)`.
/// - Title Case (e.g. `"İ"`, `"İst"`, `"Istanbul"`) or mixed case (e.g. `"iOS"`, `"ANKARA'd"`) ->
///   preserves per-character casing from `typed` using Turkish uppercase rules (`i -> İ`, `ı -> I`),
///   keeping any trailing completion suffix lowercase.
pub fn preserve_turkish_case(typed: &str, candidate_lower: &str) -> String {
    let cand_lower = tr_to_lowercase(candidate_lower);
    if typed.is_empty() || cand_lower.is_empty() {
        return cand_lower;
    }

    let typed_nfc: String = typed.nfc().collect();
    let alpha_chars: Vec<char> = typed_nfc.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha_chars.is_empty() {
        return cand_lower;
    }

    if alpha_chars.len() >= 2 && alpha_chars.iter().all(|c| c.is_uppercase()) {
        return tr_to_uppercase(&cand_lower);
    }

    let typed_chars: Vec<char> = typed_nfc.chars().collect();
    let mut out = String::with_capacity(cand_lower.len() + 4);
    for (idx, ch) in cand_lower.chars().enumerate() {
        if let Some(&t) = typed_chars.get(idx) {
            if t.is_uppercase() {
                push_tr_char_upper(&mut out, ch);
                continue;
            }
        }
        out.push(ch);
    }
    out
}

#[inline]
fn push_tr_char_upper(out: &mut String, ch: char) {
    match ch {
        'i' => out.push('İ'),
        'ı' => out.push('I'),
        other => {
            for uc in other.to_uppercase() {
                out.push(uc);
            }
        }
    }
}

/// Folds Turkish diacritics to their ASCII equivalents after NFC normalization.
///
/// Maps: `ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u` (and uppercase + circumflex counterparts).
pub fn ascii_fold_tr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfc() {
        let folded = match c {
            'ç' => 'c',
            'Ç' => 'C',
            'ğ' => 'g',
            'Ğ' => 'G',
            'ı' => 'i',
            'İ' => 'I',
            'ö' => 'o',
            'Ö' => 'O',
            'ş' => 's',
            'Ş' => 'S',
            'ü' => 'u',
            'Ü' => 'U',
            'â' => 'a',
            'Â' => 'A',
            'î' => 'i',
            'Î' => 'I',
            'û' => 'u',
            'Û' => 'U',
            other => other,
        };
        out.push(folded);
    }
    out
}

/// Repairs common Turkish Latin-1/Windows-1254 mojibake characters (`þ->ş`, `ý->ı`, `ð->ğ`,
/// `Þ->Ş`, `Ý->İ`, `Ð->Ğ`) after NFC normalization.
pub fn repair_mojibake(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.nfc() {
        let repaired = MOJIBAKE_MAP
            .iter()
            .find_map(|&(bad, good)| if bad == c { Some(good) } else { None })
            .unwrap_or(c);
        out.push(repaired);
    }
    out
}

/// Normalizes typographic and alternate apostrophes (`’` U+2019, `‘` U+2018, `` ` ``, `´`, `ʼ`)
/// to ASCII `'`.
pub fn normalize_apostrophes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        if is_apostrophe(c) {
            out.push('\'');
        } else {
            out.push(c);
        }
    }
    out
}

/// Tokenizes Turkish text while preserving word-internal apostrophes between alphanumeric
/// characters (e.g. `istanbul'da`, `docker'ı`, `2026'da`).
///
/// Output tokens are NFC-normalized with apostrophes normalized to ASCII `'`, preserving
/// original letter casing so callers can detect proper nouns before lowercasing.
pub fn tokenize_turkish(input: &str) -> Vec<String> {
    let nfc: String = input.nfc().collect();
    let normalized = normalize_apostrophes(&nfc);
    let chars: Vec<char> = normalized.chars().collect();

    let mut tokens = Vec::new();
    let mut current = String::new();

    for (i, &c) in chars.iter().enumerate() {
        if c.is_alphanumeric() {
            current.push(c);
        } else if c == '\'' {
            let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
            let next_alnum = i + 1 < chars.len() && chars[i + 1].is_alphanumeric();
            if prev_alnum && next_alnum {
                current.push('\'');
            } else if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }

    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
}

/// Convenience helper that tokenizes Turkish text and lowercases every token with
/// [`tr_to_lowercase`].
pub fn tokenize_turkish_lower(input: &str) -> Vec<String> {
    tokenize_turkish(input)
        .into_iter()
        .map(|t| tr_to_lowercase(&t))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turkish_lowercase_and_uppercase_dotless_i() {
        assert_eq!(tr_to_lowercase("İSTANBUL IŞIK"), "istanbul ışık");
        assert_eq!(tr_to_uppercase("istanbul ışık"), "İSTANBUL IŞIK");
        assert_eq!(tr_to_lowercase("I"), "ı");
        assert_eq!(tr_to_lowercase("İ"), "i");
        assert_eq!(tr_to_uppercase("i"), "İ");
        assert_eq!(tr_to_uppercase("ı"), "I");
    }

    #[test]
    fn turkish_casing_handles_nfd_combining_dot() {
        // NFD form of "İSTANBUL": 'I' + U+0307 (COMBINING DOT ABOVE)
        let nfd_istanbul = "I\u{0307}STANBUL";
        assert_eq!(tr_to_lowercase(nfd_istanbul), "istanbul");

        // NFD form of "ŞİİR": 'S' + cedilla + 'I' + dot + 'I' + dot + 'R'
        let nfd_siir = "S\u{0327}I\u{0307}I\u{0307}R";
        assert_eq!(tr_to_lowercase(nfd_siir), "şiir");
    }

    #[test]
    fn preserve_turkish_case_patterns() {
        // Title case with dotted İ
        assert_eq!(preserve_turkish_case("İ", "istanbul"), "İstanbul");
        assert_eq!(preserve_turkish_case("İst", "istanbul"), "İstanbul");
        // Title case with dotless I
        assert_eq!(preserve_turkish_case("I", "ıspanak"), "Ispanak");
        assert_eq!(preserve_turkish_case("Is", "ıspanak"), "Ispanak");
        // ASCII title case projected onto Turkish candidate
        assert_eq!(preserve_turkish_case("Istanbul", "istanbul"), "İstanbul");
        // ALL CAPS
        assert_eq!(preserve_turkish_case("İS", "istanbul"), "İSTANBUL");
        assert_eq!(preserve_turkish_case("IŞ", "ışık"), "IŞIK");
        // Lowercase
        assert_eq!(preserve_turkish_case("merh", "merhaba"), "merhaba");
        // Mixed case
        assert_eq!(preserve_turkish_case("iOS", "ios'ta"), "iOS'ta");
        assert_eq!(preserve_turkish_case("ANKARA'd", "ankara'da"), "ANKARA'da");
    }

    #[test]
    fn ascii_folding_covers_all_turkish_diacritics() {
        assert_eq!(ascii_fold_tr("çğıöşü"), "cgiosu");
        assert_eq!(ascii_fold_tr("ÇĞİÖŞÜ"), "CGIOSU");
        assert_eq!(ascii_fold_tr("İstanbul'da çok güzel"), "Istanbul'da cok guzel");
    }

    #[test]
    fn mojibake_repair_fixes_latin1_misdecoding() {
        assert_eq!(repair_mojibake("þeker ýlýk dað"), "şeker ılık dağ");
        assert_eq!(repair_mojibake("ÞÝÐ"), "ŞİĞ");
        assert_eq!(MOJIBAKE_MAP.len(), 6);
    }

    #[test]
    fn apostrophe_normalization_and_tokenization() {
        assert_eq!(
            normalize_apostrophes("istanbul’da docker`ı 2026´da"),
            "istanbul'da docker'ı 2026'da"
        );
        assert_eq!(
            tokenize_turkish("Merhaba, İstanbul’da docker`ı 2026´da 'denedik'."),
            vec!["Merhaba", "İstanbul'da", "docker'ı", "2026'da", "denedik"]
        );
        assert_eq!(
            tokenize_turkish("foo''bar 'leading trailing' ''"),
            vec!["foo", "bar", "leading", "trailing"]
        );
        assert_eq!(
            tokenize_turkish_lower("İstanbul'da IŞIK"),
            vec!["istanbul'da", "ışık"]
        );
    }
}
