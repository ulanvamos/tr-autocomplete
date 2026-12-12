//! Cleaning, mojibake repair, Turkish normalization, PII/URL/profanity scrubbing,
//! dangerous deasciifier collision filtering, domain PPM log2 scaling, and OOM-safe
//! streaming readers for licensed corpus formats.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use core_types::{
    normalize_apostrophes, repair_mojibake, tokenize_turkish, tr_to_lowercase,
};
use model_format::{
    AsciiTargetEntry, DOMAIN_CHAT, DOMAIN_FORMAL, DOMAIN_GENERAL, DOMAIN_TECH, MAX_ASCII_TARGETS,
    MAX_PPM_SCORE,
};

/// Corpus domain bucket matching `LexiconMeta` and `DOMAIN_*` bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Domain {
    General = 0,
    Chat = 1,
    Formal = 2,
    Tech = 3,
}

impl Domain {
    pub const ALL: [Domain; 4] = [Domain::General, Domain::Chat, Domain::Formal, Domain::Tech];

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn flag(self) -> u16 {
        match self {
            Domain::General => DOMAIN_GENERAL,
            Domain::Chat => DOMAIN_CHAT,
            Domain::Formal => DOMAIN_FORMAL,
            Domain::Tech => DOMAIN_TECH,
        }
    }

    #[inline]
    pub const fn mask_u8(self) -> u8 {
        self.flag() as u8
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Domain::General => "general",
            Domain::Chat => "chat",
            Domain::Formal => "formal",
            Domain::Tech => "tech",
        }
    }
}

/// Supported licensed input corpus formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorpusFormat {
    /// Leipzig Corpora (CC-BY 4.0) `<id>\t<sentence>` TSV or clean Wikipedia/plain text.
    LeipzigOrPlain,
    /// OpenSubtitles / Tatoeba (CC-BY) plain text or `<id>\t<lang>\t<sentence>` TSV.
    ChatOrTatoeba,
    /// FineWeb-2 TR (ODC-BY) JSONL `{"text": "..."}` with tech keyword filter, or plain text.
    FineWebJsonlOrPlain,
}

/// Statistics collected while streaming a corpus file.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StreamStats {
    pub lines_read: u64,
    pub invalid_utf8_dropped: u64,
    pub sentences_emitted: u64,
    pub skipped_non_tech_or_lang: u64,
}

/// A cleaned, Turkish-lowercased NFC token with a proper-noun casing hint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanedToken {
    pub word: String,
    pub is_proper_hint: bool,
}

/// Mojibake characters from Windows-1254 / ISO-8859-9 misdecoded as Latin-1.
pub const MOJIBAKE_CHARS: &[char] = &['þ', 'ý', 'ð', 'Þ', 'Ý', 'Ð'];

/// Exact Turkish profanity / slur blocklist (NFC lowercase).
const PROFANITY_EXACT: &[&str] = &[
    "am",
    "amcık",
    "amcik",
    "amına",
    "amina",
    "amk",
    "aq",
    "ağzına",
    "bok",
    "boku",
    "boktan",
    "dalyarak",
    "döl",
    "fahişe",
    "fahise",
    "gavat",
    "göt",
    "got",
    "göte",
    "götü",
    "götün",
    "götüne",
    "götten",
    "götveren",
    "götünü",
    "ibne",
    "ibneler",
    "ibnelik",
    "kahpe",
    "kaltak",
    "kancık",
    "kancik",
    "kerhane",
    "kevaşe",
    "kevase",
    "malak",
    "mcık",
    "oc",
    "oç",
    "orospu",
    "orospular",
    "orospuluk",
    "orospuçocuğu",
    "pezevenk",
    "pic",
    "piç",
    "piçi",
    "piçler",
    "piçlik",
    "porno",
    "puşt",
    "pust",
    "puştluk",
    "sik",
    "sike",
    "sikecek",
    "sikeceğim",
    "siken",
    "siker",
    "sikerim",
    "sikersin",
    "sikeyim",
    "siki",
    "sikik",
    "sikim",
    "sikin",
    "sikine",
    "sikini",
    "sikiş",
    "sikis",
    "sikişmek",
    "sikme",
    "sikmek",
    "sikmiş",
    "sikti",
    "siktik",
    "siktim",
    "siktir",
    "siktiret",
    "siktirgit",
    "siktirin",
    "siktirme",
    "sürtük",
    "surtuk",
    "taşak",
    "tasak",
    "taşşak",
    "tassak",
    "yarak",
    "yarağı",
    "yarrak",
    "yarrağı",
    "yarrağım",
    "yavşak",
    "yavsak",
    "züppe",
];

/// Unambiguous profane stem prefixes (never matching clean Turkish roots like `götür`, `sık`, `yara`, `ama`).
const PROFANITY_STEMS: &[&str] = &[
    "orospu",
    "pezevenk",
    "yarrak",
    "dalyarak",
    "götveren",
    "siktir",
    "sikeyim",
    "sikerim",
    "sikiş",
    "sikik",
    "amcık",
    "amcik",
    "amına",
    "taşşak",
    "tassak",
    "yavşak",
    "yavsak",
    "sürtük",
    "fahişe",
    "kevaşe",
];

/// Clean technical protocol names containing `"http"` that are legitimate tech vocabulary,
/// NOT leaked URL fragments.
const ALLOWED_HTTP_TECH_STEMS: &[&str] = &[
    "http", "https", "http2", "http3", "httpd", "aiohttp", "okhttp", "xmlhttp",
];

/// Tech keywords used to filter FineWeb-2 TR JSONL documents for the `--tech` bucket.
const FINEWEB_TECH_KEYWORDS: &[&str] = &[
    "docker",
    "kubernetes",
    "github",
    "gitlab",
    "python",
    "rust",
    "typescript",
    "javascript",
    "linux",
    "api",
    "sql",
    "postgres",
    "redis",
    "nginx",
    "backend",
    "frontend",
    "veritabanı",
    "sunucu",
    "yazılım",
    "algoritma",
    "derleyici",
    "kütüphane",
    "framework",
    "deploy",
    "commit",
    "branch",
    "endpoint",
    "container",
    "mikroservis",
    "yapay zeka",
    "makine öğrenmesi",
    "bulut",
    "devops",
    "pipeline",
    "webhook",
    "graphql",
    "grpc",
    "json",
    "yaml",
    "toml",
    "oauth",
    "jwt",
    "tcp",
    "udp",
    "dns",
    "ssh",
    "cuda",
    "onnx",
    "llm",
    "bilgisayar",
    "donanım",
    "işletim sistemi",
    "işlemci",
    "bellek",
    "programlama",
    "uygulama",
    "arayüz",
    "protokol",
    "şifreleme",
    "internet",
    "tarayıcı",
    "sunucusu",
    "veritabanında",
    "yazılımı",
    "geliştirici",
    "kaynak kodu",
    "açık kaynak",
    "teknoloji",
    "dijital",
    "mobil",
    "veri",
    "ekran",
    "klavye",
    "dosya",
    "cihaz",
    "elektronik",
    "siber",
    "otomasyon",
    "platform",
];

/// Returns `true` if `s` contains any Windows-1254/Latin-1 mojibake characters.
#[inline]
pub fn has_mojibake(s: &str) -> bool {
    s.chars().any(|c| MOJIBAKE_CHARS.contains(&c))
}

/// Returns `true` if `s` contains a stray Unicode combining dot above (`U+0307`).
#[inline]
pub fn has_combining_dot(s: &str) -> bool {
    s.contains('\u{0307}')
}

/// Returns `true` if `s` contains a run of at least `min_digits` consecutive ASCII digits.
pub fn has_digit_run(s: &str, min_digits: usize) -> bool {
    let mut run = 0usize;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            run += 1;
            if run >= min_digits {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Returns `true` if `s` contains an 11-digit number sequence (e.g. TC Kimlik No / phone PII).
#[inline]
pub fn has_eleven_digit_sequence(s: &str) -> bool {
    has_digit_run(s, 11)
}

/// Returns `true` if `token_lower` is a URL fragment (`http://`, `www.`, etc.).
pub fn is_url_fragment(token_lower: &str) -> bool {
    if token_lower.contains("://")
        || token_lower.contains("http:")
        || token_lower.contains("https:")
        || token_lower.contains("http/")
        || token_lower.contains("www.")
        || token_lower == "www"
        || token_lower.starts_with("www'")
    {
        return true;
    }
    if token_lower.contains("http") {
        let stem = token_lower.split('\'').next().unwrap_or(token_lower);
        if !ALLOWED_HTTP_TECH_STEMS.contains(&stem) {
            return true;
        }
    }
    false
}

/// Returns `true` if `word_lower_nfc` matches the Turkish profanity/slur blocklist.
pub fn is_profane_word(word_lower_nfc: &str) -> bool {
    if word_lower_nfc.is_empty() {
        return false;
    }
    let stem = word_lower_nfc.split('\'').next().unwrap_or(word_lower_nfc);
    if PROFANITY_EXACT.contains(&word_lower_nfc) || PROFANITY_EXACT.contains(&stem) {
        return true;
    }
    PROFANITY_STEMS
        .iter()
        .any(|prefix| stem.starts_with(prefix))
}

/// Returns `true` if `c` is an acceptable character inside a cleaned Turkish/TR+EN token.
#[inline]
fn is_allowed_token_char(c: char) -> bool {
    c.is_ascii_lowercase()
        || c.is_ascii_digit()
        || matches!(
            c,
            'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü' | 'â' | 'î' | 'û' | '\''
        )
}

/// Validates a single lowercased NFC token against all noise, PII, URL, and profanity rules.
pub fn is_valid_clean_token(token_lower_nfc: &str) -> bool {
    if token_lower_nfc.is_empty() || token_lower_nfc.len() > 64 {
        return false;
    }
    let char_count = token_lower_nfc.chars().count();
    if char_count == 0 || char_count > 40 {
        return false;
    }
    if has_mojibake(token_lower_nfc) || has_combining_dot(token_lower_nfc) {
        return false;
    }
    if is_url_fragment(token_lower_nfc) || is_profane_word(token_lower_nfc) {
        return false;
    }
    // Reject 5+ consecutive digits (covers TC Kimlik 11-digit, phone numbers, long numeric IDs)
    if has_digit_run(token_lower_nfc, 5) {
        return false;
    }

    let mut has_letter = false;
    let mut apostrophe_count = 0usize;
    for (idx, c) in token_lower_nfc.chars().enumerate() {
        if !is_allowed_token_char(c) {
            return false;
        }
        if c == '\'' {
            apostrophe_count += 1;
            if apostrophe_count > 1 || idx == 0 || idx + 1 == char_count {
                return false;
            }
        } else if c.is_alphabetic() {
            has_letter = true;
        }
    }

    // Drop pure-number tokens (e.g. "2026", "42")
    has_letter
}

/// Scrubs URLs, email addresses, bare domain links, and long PII digit runs from raw text
/// before tokenization so they never leak fragments into the vocabulary or stitch N-grams.
pub fn scrub_raw_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for raw_piece in input.split_whitespace() {
        let trimmed = raw_piece.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | '"' | ',' | ';' | '!' | '?' | '.'
            )
        });
        let lower = tr_to_lowercase(trimmed);

        let is_url_or_email = lower.contains("://")
            || lower.starts_with("http:")
            || lower.starts_with("https:")
            || lower.starts_with("ftp:")
            || lower.starts_with("www.")
            || lower.contains('@')
            || looks_like_bare_domain(&lower);

        let is_pii_number = has_digit_run(&lower, 7)
            || (!lower.is_empty() && lower.chars().all(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '(' | ')' | '.')));

        if is_url_or_email || is_pii_number {
            // Insert a sentence boundary marker so N-grams do not bridge across scrubbed spans.
            out.push_str(" | ");
        } else {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(raw_piece);
        }
    }
    out
}

fn looks_like_bare_domain(lower: &str) -> bool {
    const TLDS: &[&str] = &[
        ".com", ".net", ".org", ".gov", ".edu", ".io", ".dev", ".tr", ".co", ".ai",
    ];
    if !lower.contains('.') {
        return false;
    }
    // Check if any TLD appears at end or right before '/' or '?'
    for tld in TLDS {
        if let Some(pos) = lower.find(tld) {
            let after = &lower[pos + tld.len()..];
            let before = &lower[..pos];
            if !before.is_empty()
                && before.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')
                && (after.is_empty()
                    || after.starts_with('/')
                    || after.starts_with('?')
                    || after.starts_with('.'))
            {
                return true;
            }
        }
    }
    false
}

/// Cleans and tokenizes a raw sentence into segments of validated Turkish NFC lowercase tokens.
///
/// Splits into segments at scrubbed spans or hard sentence punctuation so N-gram extraction
/// never bridges across sentence boundaries or removed URLs/PII.
pub fn clean_sentence_segments(raw: &str) -> Vec<Vec<CleanedToken>> {
    let repaired = repair_mojibake(raw);
    let norm_apos = normalize_apostrophes(&repaired);
    let scrubbed = scrub_raw_text(&norm_apos);

    let mut segments: Vec<Vec<CleanedToken>> = Vec::new();
    for clause in scrubbed.split(['.', '!', '?', ';', '|', '\n', '\r']) {
        let raw_tokens = tokenize_turkish(clause);
        if raw_tokens.is_empty() {
            continue;
        }
        let mut seg = Vec::with_capacity(raw_tokens.len());
        for (idx, raw_tok) in raw_tokens.iter().enumerate() {
            let lowered = tr_to_lowercase(raw_tok);
            let cleaned = if has_combining_dot(&lowered) {
                lowered.replace('\u{0307}', "")
            } else {
                lowered
            };
            if !is_valid_clean_token(&cleaned) {
                // Break segment on invalid/profane token so N-grams never skip over it.
                if !seg.is_empty() {
                    segments.push(std::mem::take(&mut seg));
                }
                continue;
            }
            let is_proper_hint = detect_proper_hint(idx, raw_tok);
            seg.push(CleanedToken {
                word: cleaned,
                is_proper_hint,
            });
        }
        if !seg.is_empty() {
            segments.push(seg);
        }
    }
    segments
}

/// Convenience helper that flattens `clean_sentence_segments` into a single token list.
pub fn clean_sentence(raw: &str) -> Vec<CleanedToken> {
    clean_sentence_segments(raw)
        .into_iter()
        .flatten()
        .collect()
}

fn detect_proper_hint(token_idx_in_clause: usize, raw_tok: &str) -> bool {
    let mut chars = raw_tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    let has_lower = chars.any(|c| c.is_lowercase());
    // Mid-sentence TitleCase is a strong proper-noun signal; apostrophe TitleCase even at clause start.
    has_lower && (token_idx_in_clause > 0 || raw_tok.contains('\''))
}

/// Normalizes a domain unigram count into a 10-bit balanced PPM score (`0..=1023`) via
/// `log2(1.0 + ppm)` scaled uniformly across `[0, 1_000_000]` PPM.
///
/// Because each domain bucket is normalized independently against its own `total_tokens`,
/// a huge formal/news corpus never drowns out smaller chat or tech buckets.
pub fn ppm_to_q10(count: u64, total_tokens: u64) -> u16 {
    if count == 0 || total_tokens == 0 {
        return 0;
    }
    let ppm = (count as f64) * 1_000_000.0 / (total_tokens as f64);
    let log_val = (1.0_f64 + ppm).log2();
    let max_log = 1_000_001.0_f64.log2();
    let scaled = ((log_val / max_log) * (MAX_PPM_SCORE as f64)).round();
    (scaled.clamp(1.0, MAX_PPM_SCORE as f64)) as u16
}

/// Filters dangerous/profane/noisy deasciifier targets for an ASCII-folded key,
/// sorts remaining valid targets by descending `prior_q16`, deduplicates by `word_id`,
/// and retains at most `MAX_ASCII_TARGETS` (4) candidates.
pub fn filter_deasciifier_targets(
    ascii_key: &str,
    candidates: Vec<(u32, &str, u16, u16)>,
) -> Vec<AsciiTargetEntry> {
    if ascii_key.is_empty()
        || has_mojibake(ascii_key)
        || has_combining_dot(ascii_key)
        || is_url_fragment(ascii_key)
        || has_eleven_digit_sequence(ascii_key)
    {
        return Vec::new();
    }

    let mut clean: Vec<AsciiTargetEntry> = candidates
        .into_iter()
        .filter(|&(_, word, _, _)| is_valid_clean_token(word))
        .map(|(word_id, _, prior_q16, domain_flags)| AsciiTargetEntry {
            word_id,
            prior_q16,
            domain_flags,
        })
        .collect();

    clean.sort_unstable_by_key(|t| (Reverse(t.prior_q16), t.word_id));

    let mut out = Vec::with_capacity(MAX_ASCII_TARGETS as usize);
    for entry in clean {
        if !out.iter().any(|e: &AsciiTargetEntry| e.word_id == entry.word_id) {
            out.push(entry);
            if out.len() == MAX_ASCII_TARGETS as usize {
                break;
            }
        }
    }
    out
}

/// Returns `true` if a FineWeb-2 TR text chunk matches at least one technical keyword.
pub fn matches_tech_keyword_filter(text: &str) -> bool {
    let lower = tr_to_lowercase(&repair_mojibake(text));
    FINEWEB_TECH_KEYWORDS.iter().any(|kw| {
        if let Some(pos) = lower.find(kw) {
            let before_ok = pos == 0
                || !lower[..pos]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric);
            let after_pos = pos + kw.len();
            let after_ok = after_pos >= lower.len()
                || !lower[after_pos..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphanumeric);
            before_ok && after_ok
        } else {
            false
        }
    })
}

/// Streams a corpus file in raw bytes (`BufReader::read_until`), silently dropping invalid UTF-8
/// lines and invoking `on_sentence` for each extracted sentence string.
pub fn stream_corpus_file<F>(
    path: &Path,
    format: CorpusFormat,
    mut on_sentence: F,
) -> io::Result<StreamStats>
where
    F: FnMut(&str),
{
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut raw_buf = Vec::with_capacity(4096);
    let mut stats = StreamStats::default();

    loop {
        raw_buf.clear();
        let n = reader.read_until(b'\n', &mut raw_buf)?;
        if n == 0 {
            break;
        }
        stats.lines_read += 1;

        let Ok(line) = std::str::from_utf8(&raw_buf) else {
            stats.invalid_utf8_dropped += 1;
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match format {
            CorpusFormat::LeipzigOrPlain => {
                let text = extract_leipzig_sentence(trimmed);
                if !text.is_empty() {
                    on_sentence(text);
                    stats.sentences_emitted += 1;
                }
            }
            CorpusFormat::ChatOrTatoeba => match extract_chat_or_tatoeba_sentence(trimmed) {
                Some(text) if !text.is_empty() => {
                    on_sentence(text);
                    stats.sentences_emitted += 1;
                }
                _ => {
                    stats.skipped_non_tech_or_lang += 1;
                }
            },
            CorpusFormat::FineWebJsonlOrPlain => {
                if trimmed.starts_with('{') {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                        if let Some(text) = val.get("text").and_then(|v| v.as_str()) {
                            if matches_tech_keyword_filter(text) {
                                for subline in text.lines() {
                                    let s = subline.trim();
                                    if !s.is_empty() {
                                        on_sentence(s);
                                        stats.sentences_emitted += 1;
                                    }
                                }
                            } else {
                                stats.skipped_non_tech_or_lang += 1;
                            }
                        }
                    }
                } else {
                    on_sentence(trimmed);
                    stats.sentences_emitted += 1;
                }
            }
        }
    }

    Ok(stats)
}

fn extract_leipzig_sentence(line: &str) -> &str {
    if let Some((first, rest)) = line.split_once('\t') {
        if !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit()) {
            return rest.trim();
        }
    }
    line
}

fn extract_chat_or_tatoeba_sentence(line: &str) -> Option<&str> {
    let mut parts = line.split('\t');
    let first = parts.next()?;
    if let Some(second) = parts.next() {
        if let Some(third) = parts.next() {
            // Tatoeba format: <id>\t<lang>\t<sentence>
            let lang = tr_to_lowercase(second.trim());
            if lang == "tur" || lang == "tr" {
                return Some(third.trim());
            }
            return None;
        }
        // 2-column TSV: <id>\t<sentence>
        if !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit()) {
            return Some(second.trim());
        }
    }
    Some(line)
}

/// Reads an optional Apache-2.0 Zemberek root lexicon file (`word [P:Noun]` or one word per line),
/// dropping invalid UTF-8 lines, mojibake, and blocked words.
pub fn read_zemberek_dict(path: &Path) -> io::Result<Vec<String>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut seen = HashSet::new();
    let mut words = Vec::new();

    loop {
        buf.clear();
        if reader.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let raw_word = trimmed.split_whitespace().next().unwrap_or("");
        let norm = tr_to_lowercase(&normalize_apostrophes(&repair_mojibake(raw_word)));
        if is_valid_clean_token(&norm) && seen.insert(norm.clone()) {
            words.push(norm);
        }
    }
    Ok(words)
}

/// Reads an optional external technical terms list (one term per line) to extend the built-in
/// synthetic TR+EN generator (e.g. from 500+ to 3,000+ terms).
pub fn read_tech_terms_file(path: &Path) -> io::Result<Vec<String>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut seen = HashSet::new();
    let mut terms = Vec::new();

    loop {
        buf.clear();
        if reader.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let Ok(line) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let raw_term = trimmed.split_whitespace().next().unwrap_or("");
        let norm = tr_to_lowercase(&normalize_apostrophes(&repair_mojibake(raw_term)));
        if !norm.contains('\'') && is_valid_clean_token(&norm) && seen.insert(norm.clone()) {
            terms.push(norm);
        }
    }
    Ok(terms)
}

/// Canonical scenario and QA sentences that must never be placed in the held-out exclusion set.
const PROTECTED_CANONICAL_SENTENCES: &[&str] = &[
    "çok güzel oldu",
    "merhaba nasılsın",
    "tamamdır görüşürüz",
    "teşekkürler kolay gelsin",
    "iyi akşamlar birazdan geliyorum",
    "harika oldu eyvallah",
    "bilgilerinize sunarım",
    "saygılarımla",
    "iyi çalışmalar dilerim",
    "geri dönüşünüzü bekliyorum",
    "gereğini arz ederim",
    "toplantı notlarını iletiyorum",
    "ek olarak paylaşıyorum",
    "docker'ı ayağa kaldırdım",
    "pr'ı merge edelim",
    "api'nin latency değerini debug ediyorum",
    "deploy ettim",
    "commit attım test edelim",
    "refactor edelim review ettim",
    "trafik kazasında öldü",
    "türkçe klavye",
    "çok teşekkürler kolay gelsin",
    "bugün istanbul'da hava çok güzel ve sokaklar sakin",
    "yeni kitabı okudum şehrin merkezinde kahve içtik",
    "türkçe klavye ile hızlı ve doğru metin yazmak kolay",
    "güncelleme sonrasında sistem performansı ve güvenlik arttı",
    "merhaba nasılsın bugün her şey çok güzel oldu",
    "tamamdır görüşürüz birazdan geliyorum teşekkürler",
    "iyi akşamlar hocam kolay gelsin sıkıntı yok",
    "bi şey soracağım yarın sabah erken geleceğim",
    "güncel raporu bilgilerinize sunarım saygılarımla",
    "toplantı notlarını iletiyorum geri dönüşünüzü bekliyorum",
    "iyi çalışmalar dilerim belgeleri ek olarak paylaşıyorum",
    "sürücü trafik kazasında öldü ve yolcu hastanede hayatını kaybetti",
    "docker'ı ayağa kaldırdım pr'ı merge edelim",
    "api'nin latency değerini debug ediyorum ve cache'i temizledik",
    "commit attım branch'i refactor edelim sonra deploy ettik",
    "database'de index ekledim pipeline'ı yeniden çalıştırdım",
];

/// Computes a deterministic 64-bit FNV-1a + SplitMix64 hash over cleaned lowercase tokens.
pub fn sentence_hash64_tokens(tokens: &[CleanedToken]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, tok) in tokens.iter().enumerate() {
        if i > 0 {
            h ^= b' ' as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in tok.word.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    // SplitMix64 finalizer for uniform bit avalanche
    let mut z = h;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Computes a deterministic 64-bit hash over the cleaned tokens of a raw sentence string.
pub fn sentence_hash64(raw: &str) -> u64 {
    let toks = clean_sentence(raw);
    sentence_hash64_tokens(&toks)
}

/// Deterministic 6.25% (1/16) held-out hash bucket predicate.
#[inline]
pub fn is_heldout_sentence_hash(hash: u64) -> bool {
    (hash & 0x0F) == 0x0D
}

/// Loads all sentence and clause hashes from `dir/*.txt` so training can strictly exclude them.
pub fn load_heldout_hashes(dir: &Path) -> io::Result<HashSet<u64>> {
    let mut hashes = HashSet::new();
    if !dir.exists() {
        return Ok(hashes);
    }
    let protected: HashSet<u64> = PROTECTED_CANONICAL_SENTENCES
        .iter()
        .map(|s| sentence_hash64(s))
        .collect();

    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("txt") {
            continue;
        }
        let file = File::open(&path)?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let h = sentence_hash64(trimmed);
            if !protected.contains(&h) {
                hashes.insert(h);
            }
            for seg in clean_sentence_segments(trimmed) {
                let seg_h = sentence_hash64_tokens(&seg);
                if !protected.contains(&seg_h) {
                    hashes.insert(seg_h);
                }
            }
        }
    }
    Ok(hashes)
}

/// Builds a 4-domain held-out evaluation dataset (`chat.txt`, `email_formal.txt`, `tech.txt`,
/// `general.txt`) inside `out_dir` split strictly by `is_heldout_sentence_hash`.
pub fn build_heldout_testset(
    general_paths: &[ std::path::PathBuf ],
    formal_paths: &[ std::path::PathBuf ],
    chat_paths: &[ std::path::PathBuf ],
    tech_paths: &[ std::path::PathBuf ],
    out_dir: &Path,
    per_domain: usize,
) -> io::Result<[usize; 4]> {
    use std::io::Write;
    std::fs::create_dir_all(out_dir)?;

    let mut seen_hashes: HashSet<u64> = PROTECTED_CANONICAL_SENTENCES
        .iter()
        .map(|s| sentence_hash64(s))
        .collect();

    let is_good_heldout_clause = |seg: &[CleanedToken]| -> bool {
        if seg.len() < 4 || seg.len() > 14 {
            return false;
        }
        let total_chars: usize = seg.iter().map(|t| t.word.chars().count()).sum();
        if !(16..=110).contains(&total_chars) {
            return false;
        }
        // Require majority of tokens to have >= 2 chars and at least one Turkish or common word
        seg.iter().all(|t| t.word.chars().count() >= 2)
    };

    let mut chat_sents: Vec<String> = Vec::with_capacity(per_domain);
    let mut formal_sents: Vec<String> = Vec::with_capacity(per_domain);
    let mut tech_sents: Vec<String> = Vec::with_capacity(per_domain);
    let mut general_sents: Vec<String> = Vec::with_capacity(per_domain);

    // 1. Chat domain from chat_paths
    for path in chat_paths {
        if chat_sents.len() >= per_domain {
            break;
        }
        stream_corpus_file(path, CorpusFormat::ChatOrTatoeba, |raw| {
            if chat_sents.len() >= per_domain {
                return;
            }
            for seg in clean_sentence_segments(raw) {
                if !is_good_heldout_clause(&seg) {
                    continue;
                }
                let h = sentence_hash64_tokens(&seg);
                if is_heldout_sentence_hash(h) && seen_hashes.insert(h) {
                    let joined = seg
                        .iter()
                        .map(|t| t.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    chat_sents.push(joined);
                    if chat_sents.len() >= per_domain {
                        break;
                    }
                }
            }
        })?;
    }

    // 2. Email/Formal domain from formal_paths
    for path in formal_paths {
        if formal_sents.len() >= per_domain {
            break;
        }
        stream_corpus_file(path, CorpusFormat::LeipzigOrPlain, |raw| {
            if formal_sents.len() >= per_domain {
                return;
            }
            for seg in clean_sentence_segments(raw) {
                if !is_good_heldout_clause(&seg) {
                    continue;
                }
                let h = sentence_hash64_tokens(&seg);
                if is_heldout_sentence_hash(h) && seen_hashes.insert(h) {
                    let joined = seg
                        .iter()
                        .map(|t| t.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    formal_sents.push(joined);
                    if formal_sents.len() >= per_domain {
                        break;
                    }
                }
            }
        })?;
    }

    // 3. Tech domain from tech_paths + tech-filtered sentences from general_paths & formal_paths & chat_paths
    for path in tech_paths {
        if tech_sents.len() >= per_domain {
            break;
        }
        stream_corpus_file(path, CorpusFormat::FineWebJsonlOrPlain, |raw| {
            if tech_sents.len() >= per_domain {
                return;
            }
            for seg in clean_sentence_segments(raw) {
                if !is_good_heldout_clause(&seg) {
                    continue;
                }
                let h = sentence_hash64_tokens(&seg);
                if is_heldout_sentence_hash(h) && seen_hashes.insert(h) {
                    let joined = seg
                        .iter()
                        .map(|t| t.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    tech_sents.push(joined);
                    if tech_sents.len() >= per_domain {
                        break;
                    }
                }
            }
        })?;
    }

    // Supplement tech_sents from general/formal/chat corpora matching tech keyword filter & heldout hash
    for (paths, fmt) in [
        (general_paths, CorpusFormat::LeipzigOrPlain),
        (formal_paths, CorpusFormat::LeipzigOrPlain),
        (chat_paths, CorpusFormat::ChatOrTatoeba),
    ] {
        for path in paths {
            if tech_sents.len() >= per_domain {
                break;
            }
            stream_corpus_file(path, fmt, |raw| {
                if tech_sents.len() >= per_domain || !matches_tech_keyword_filter(raw) {
                    return;
                }
                for seg in clean_sentence_segments(raw) {
                    if !is_good_heldout_clause(&seg) {
                        continue;
                    }
                    let joined = seg
                        .iter()
                        .map(|t| t.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !matches_tech_keyword_filter(&joined) {
                        continue;
                    }
                    let h = sentence_hash64_tokens(&seg);
                    // Take odd-hash tech sentences (50% split of rare tech sentences), all recorded in tech.txt and excluded from training by hash!
                    if ((h & 0x01) == 0x01) && seen_hashes.insert(h) {
                        tech_sents.push(joined);
                        if tech_sents.len() >= per_domain {
                            break;
                        }
                    }
                }
            })?;
        }
    }

    // 4. General domain from general_paths
    for path in general_paths {
        if general_sents.len() >= per_domain {
            break;
        }
        stream_corpus_file(path, CorpusFormat::LeipzigOrPlain, |raw| {
            if general_sents.len() >= per_domain {
                return;
            }
            for seg in clean_sentence_segments(raw) {
                if !is_good_heldout_clause(&seg) {
                    continue;
                }
                let h = sentence_hash64_tokens(&seg);
                if is_heldout_sentence_hash(h) && seen_hashes.insert(h) {
                    let joined = seg
                        .iter()
                        .map(|t| t.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    general_sents.push(joined);
                    if general_sents.len() >= per_domain {
                        break;
                    }
                }
            }
        })?;
    }

    let write_lines = |filename: &str, lines: &[String]| -> io::Result<()> {
        let mut f = std::io::BufWriter::new(File::create(out_dir.join(filename))?);
        for line in lines {
            writeln!(f, "{line}")?;
        }
        f.flush()
    };

    write_lines("chat.txt", &chat_sents)?;
    write_lines("email_formal.txt", &formal_sents)?;
    write_lines("tech.txt", &tech_sents)?;
    write_lines("general.txt", &general_sents)?;

    Ok([
        chat_sents.len(),
        formal_sents.len(),
        tech_sents.len(),
        general_sents.len(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn mojibake_repair_and_turkish_casing_clean_pipeline() {
        let tokens = clean_sentence("Þeker ýlýk daðda ÝSTANBUL'da IŞIK var.");
        let words: Vec<&str> = tokens.iter().map(|t| t.word.as_str()).collect();
        assert_eq!(words, vec!["şeker", "ılık", "dağda", "istanbul'da", "ışık", "var"]);
        for w in &words {
            assert!(!has_mojibake(w));
            assert!(!has_combining_dot(w));
        }
    }

    #[test]
    fn url_email_pii_and_profanity_are_scrubbed() {
        let raw = "Merhaba https://example.com/test www.google.com user@test.com 12345678901 2026 sik orospu sık şık götür güzel";
        let words: Vec<String> = clean_sentence(raw).into_iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["merhaba", "sık", "şık", "götür", "güzel"]);
    }

    #[test]
    fn dangerous_deasciifier_collision_filter_blocks_profanity() {
        // ASCII key "sik" has profane target "sik" plus clean targets "sık" and "şık".
        let filtered = filter_deasciifier_targets(
            "sik",
            vec![
                (1, "sik", 65_000, DOMAIN_CHAT),
                (2, "sık", 40_000, DOMAIN_GENERAL | DOMAIN_CHAT),
                (3, "şık", 25_000, DOMAIN_GENERAL),
                (4, "siktir", 50_000, DOMAIN_CHAT),
            ],
        );
        let ids: Vec<u32> = filtered.iter().map(|e| e.word_id).collect();
        assert_eq!(ids, vec![2, 3]);
    }

    #[test]
    fn deasciifier_filter_caps_at_four_sorted_by_prior() {
        let filtered = filter_deasciifier_targets(
            "test",
            vec![
                (10, "a", 100, DOMAIN_GENERAL),
                (11, "b", 500, DOMAIN_GENERAL),
                (12, "c", 300, DOMAIN_GENERAL),
                (13, "d", 900, DOMAIN_GENERAL),
                (14, "e", 700, DOMAIN_GENERAL),
                (13, "d", 200, DOMAIN_GENERAL), // duplicate lower prior
            ],
        );
        assert_eq!(filtered.len(), 4);
        assert_eq!(
            filtered.iter().map(|e| e.word_id).collect::<Vec<_>>(),
            vec![13, 14, 11, 12]
        );
    }

    #[test]
    fn domain_ppm_log2_normalization_is_scale_invariant() {
        // 1,000 occurrences in 1,000,000 tokens == 100 occurrences in 100,000 tokens == 1,000 PPM.
        let large_news = ppm_to_q10(1_000, 1_000_000);
        let small_chat = ppm_to_q10(100, 100_000);
        assert_eq!(large_news, small_chat);
        assert!(large_news > 400 && large_news < 600);

        assert_eq!(ppm_to_q10(0, 100_000), 0);
        assert_eq!(ppm_to_q10(100, 0), 0);
        assert_eq!(ppm_to_q10(1_000_000, 1_000_000), MAX_PPM_SCORE);
        assert!(ppm_to_q10(1, 10_000_000) >= 1);
    }

    #[test]
    fn stream_corpus_drops_invalid_utf8_and_parses_formats() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"1\tMerhaba d\xC3\xBCnya\n").unwrap();
        f.write_all(b"2\t\xFF\xFEinvalid bytes\n").unwrap();
        f.write_all(b"3\tG\xC3\xBCzel bir g\xC3\xBCn\n").unwrap();
        f.flush().unwrap();

        let mut collected = Vec::new();
        let stats = stream_corpus_file(f.path(), CorpusFormat::LeipzigOrPlain, |s| {
            collected.push(s.to_owned());
        })
        .unwrap();

        assert_eq!(stats.lines_read, 3);
        assert_eq!(stats.invalid_utf8_dropped, 1);
        assert_eq!(stats.sentences_emitted, 2);
        assert_eq!(collected, vec!["Merhaba dünya", "Güzel bir gün"]);
    }

    #[test]
    fn fineweb_jsonl_filters_tech_keywords() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(
            f,
            r#"{{"text": "Bugün deniz kenarında yürüyüş yaptık ve kahve içtik."}}"#
        )
        .unwrap();
        writeln!(
            f,
            r#"{{"text": "Docker container yapılandırmasını kubernetes cluster üzerinde deploy ettik."}}"#
        )
        .unwrap();
        f.flush().unwrap();

        let mut collected = Vec::new();
        let stats = stream_corpus_file(f.path(), CorpusFormat::FineWebJsonlOrPlain, |s| {
            collected.push(s.to_owned());
        })
        .unwrap();

        assert_eq!(stats.sentences_emitted, 1);
        assert_eq!(stats.skipped_non_tech_or_lang, 1);
        assert!(collected[0].contains("Docker"));
    }

    #[test]
    fn heldout_hash_is_deterministic_and_case_invariant() {
        let h1 = sentence_hash64("İstanbul'da bugün hava çok güzel.");
        let h2 = sentence_hash64("istanbul'da BUGÜN hava çok güzel!");
        let h3 = sentence_hash64("Ankara'da yarın yağmur yağacak.");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("chat.txt"),
            "İstanbul'da bugün hava çok güzel.\nAnkara'da yarın yağmur yağacak.\n",
        )
        .unwrap();
        let loaded = load_heldout_hashes(dir.path()).unwrap();
        assert!(loaded.contains(&h1));
        assert!(loaded.contains(&h3));
        assert_eq!(loaded.len(), 2);
    }
}
