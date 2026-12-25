//! Pure-Rust Turkish phonology and morphology engine.
//!
//! Implements:
//! - 2-way (`a/e`) and 4-way (`ı/i/u/ü`) vowel harmony with common loanword front-vowel exceptions.
//! - Consonant mutation / softening (`ünsüz yumuşaması`: `p->b`, `ç->c`, `t->d`, `k->ğ`, `nk->ng`)
//!   with non-softening exception handling.
//! - Consonant assimilation (`ünsüz benzeşmesi`: after `f,s,t,k,ç,ş,h,p`, `d->t`, `c->ç`, `g->k`).
//! - Narrow vowel drop (`ünlü düşmesi`: `burun -> burnu`, `şehir -> şehri`, `vakit -> vakti`, etc.).
//! - Apostrophe suffixing for Turkish proper nouns, numbers, and English/tech terms using
//!   phonetic vowel harmony and consonant assimilation.
//! - Grapheme-safe minimal diff computation (`minimal_diff_replace`) to guarantee strict
//!   `AppendSuffix` vs `ReplaceCurrentWord` separation.

use core_types::{
    ascii_fold_tr, preserve_turkish_case, tr_to_lowercase, tr_to_uppercase,
    Suggestion, SuggestionSource,
};

/// Turkish vowel backness dimension (`kalın` vs `ince`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VowelBackness {
    /// Back vowels (`kalın`): `a`, `ı`, `o`, `u`.
    Back,
    /// Front vowels (`ince`): `e`, `i`, `ö`, `ü`.
    Front,
}

/// Turkish vowel rounding dimension (`düz` vs `yuvarlak`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VowelRounding {
    /// Unrounded vowels (`düz`): `a`, `e`, `ı`, `i`.
    Unrounded,
    /// Rounded vowels (`yuvarlak`): `o`, `ö`, `u`, `ü`.
    Rounded,
}

/// Phonological features of a Turkish vowel determining 2-way and 4-way harmony.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VowelFeatures {
    pub backness: VowelBackness,
    pub rounding: VowelRounding,
}

impl VowelFeatures {
    #[inline]
    pub const fn new(backness: VowelBackness, rounding: VowelRounding) -> Self {
        Self { backness, rounding }
    }

    /// Returns the 2-way (`A`-type) harmonized vowel: `'a'` or `'e'`.
    #[inline]
    pub const fn harmony_2way(self) -> char {
        match self.backness {
            VowelBackness::Back => 'a',
            VowelBackness::Front => 'e',
        }
    }

    /// Returns the 4-way (`I`-type) harmonized vowel: `'ı'`, `'i'`, `'u'`, or `'ü'`.
    #[inline]
    pub const fn harmony_4way(self) -> char {
        match (self.backness, self.rounding) {
            (VowelBackness::Back, VowelRounding::Unrounded) => 'ı',
            (VowelBackness::Front, VowelRounding::Unrounded) => 'i',
            (VowelBackness::Back, VowelRounding::Rounded) => 'u',
            (VowelBackness::Front, VowelRounding::Rounded) => 'ü',
        }
    }
}

/// Phonetic profile for English/tech terms and acronyms that take Turkish apostrophe suffixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhoneticProfile {
    pub vowel: VowelFeatures,
    pub ends_with_vowel: bool,
    pub ends_with_voiceless: bool,
    /// Optional explicit ordered suffixes when Turkish tech usage has idiomatic variants
    /// (e.g. `API` -> `ey-pi-ay` -> `'ı`, `'ya`, `'da`, `'nin`).
    pub preferred_suffixes: Option<&'static [&'static str]>,
}

/// Common Turkish loanwords whose final orthographic vowel is back (`a/o/u`), yet take
/// front-vowel suffixes (`e/i/ü`) due to palatalized final consonants.
const FRONT_VOWEL_LOANWORDS: &[(&str, VowelRounding)] = &[
    ("saat", VowelRounding::Unrounded),
    ("kalp", VowelRounding::Unrounded),
    ("harf", VowelRounding::Unrounded),
    ("alkol", VowelRounding::Rounded),
    ("rol", VowelRounding::Rounded),
    ("hayal", VowelRounding::Unrounded),
    ("hal", VowelRounding::Unrounded),
    ("sembol", VowelRounding::Rounded),
    ("gol", VowelRounding::Rounded),
    ("kontrol", VowelRounding::Rounded),
    ("protokol", VowelRounding::Rounded),
    ("petrol", VowelRounding::Rounded),
    ("ekol", VowelRounding::Rounded),
    ("usul", VowelRounding::Rounded),
    ("meşgul", VowelRounding::Rounded),
    ("makul", VowelRounding::Rounded),
    ("kabul", VowelRounding::Rounded),
    ("ampul", VowelRounding::Rounded),
    ("ideal", VowelRounding::Unrounded),
    ("normal", VowelRounding::Unrounded),
    ("terminal", VowelRounding::Unrounded),
    ("dijital", VowelRounding::Unrounded),
    ("global", VowelRounding::Unrounded),
    ("lokal", VowelRounding::Unrounded),
    ("sosyal", VowelRounding::Unrounded),
    ("metal", VowelRounding::Unrounded),
    ("sinyal", VowelRounding::Unrounded),
    ("festival", VowelRounding::Unrounded),
    ("hakikat", VowelRounding::Unrounded),
    ("dikkat", VowelRounding::Unrounded),
    ("seyahat", VowelRounding::Unrounded),
    ("şefkat", VowelRounding::Unrounded),
    ("cemaat", VowelRounding::Unrounded),
    ("sıhhat", VowelRounding::Unrounded),
    ("saadet", VowelRounding::Unrounded),
    ("kâr", VowelRounding::Unrounded),
];

/// Words ending in `p, ç, t, k, nk` that resist consonant softening (`ünsüz yumuşaması`).
const NON_SOFTENING_STEMS: &[&str] = &[
    // Required core exceptions
    "at",
    "et",
    "süt",
    "top",
    "ip",
    "saç",
    "koç",
    "hukuk",
    "devlet",
    "millet",
    "sanat",
    "hayat",
    "paket",
    "market",
    // High-frequency loanwords & non-softening stems
    "saat",
    "dikkat",
    "hakikat",
    "seyahat",
    "sıhhat",
    "şefkat",
    "cemaat",
    "kabahat",
    "ziraat",
    "inşaat",
    "kanaat",
    "itaat",
    "cumhuriyet",
    "hürriyet",
    "medeniyet",
    "şirket",
    "hareket",
    "bereket",
    "memleket",
    "maliyet",
    "faaliyet",
    "bilet",
    "ceket",
    "roket",
    "anket",
    "etiket",
    "internet",
    "bisiklet",
    "tuvalet",
    "kıyafet",
    "ziyafet",
    "evrak",
    "merak",
    "ahlak",
    "ittifak",
    "idrak",
    "iştirak",
    "emlak",
    "blok",
    "stok",
    "taktik",
    "pratik",
    "plastik",
    "estetik",
    "grafik",
    "trafik",
    "müzik",
    "fizik",
    "panik",
    "klinik",
    "teknik",
    "mekanik",
    "organik",
    "elektronik",
    "otomatik",
    "matematik",
    "politik",
    "kritik",
    "statik",
    "dinamik",
    "klasik",
    "tipik",
    "etik",
    "robot",
    "pilot",
    "format",
    "standart",
    "pasaport",
    "tişört",
    "şort",
    "tank",
    "bank",
    "park",
    "fark",
    "şark",
    "çark",
    "terk",
    "sert",
    "mert",
    "kart",
    "mart",
    "şart",
    "bant",
    "kent",
    "test",
    "dost",
    "çift",
    "vakit",
];

/// Monosyllabic stems ending in `p, ç, t, k, nk` that DO soften before vowel-initial suffixes.
/// (Most other monosyllabic stems in Turkish resist softening.)
const MONOSYLLABIC_SOFTENING_STEMS: &[&str] = &[
    "kap",
    "dip",
    "cep",
    "kalp",
    "harp",
    "darp",
    "garp",
    "uç",
    "güç",
    "borç",
    "genç",
    "dinç",
    "tunç",
    "taç",
    "tat",
    "yurt",
    "kurt",
    "dört",
    "dert",
    "fert",
    "git",
    "çok",
    "gök",
    "renk",
    "denk",
    "cenk",
];

/// Stems undergoing narrow-vowel drop (`ünlü düşmesi`) when followed by a vowel-initial suffix.
/// Stores `(canonical_stem, reduced_stem)` including combined drop+softening forms like `kayıt -> kayd`.
const VOWEL_DROP_STEMS: &[(&str, &str)] = &[
    ("burun", "burn"),
    ("ağız", "ağz"),
    ("oğul", "oğl"),
    ("şehir", "şehr"),
    ("isim", "ism"),
    ("fikir", "fikr"),
    ("ömür", "ömr"),
    ("gönül", "gönl"),
    ("akıl", "akl"),
    ("vakit", "vakt"),
    ("nakit", "nakd"),
    ("nehir", "nehr"),
    ("karın", "karn"),
    ("alın", "aln"),
    ("beyin", "beyn"),
    ("boyun", "boyn"),
    ("omuz", "omz"),
    ("göğüs", "göğs"),
    ("bağır", "bağr"),
    ("sabır", "sabr"),
    ("şükür", "şükr"),
    ("hüküm", "hükm"),
    ("kısım", "kısm"),
    ("resim", "resm"),
    ("cisim", "cism"),
    ("nesil", "nesl"),
    ("asıl", "asl"),
    ("fasıl", "fasl"),
    ("izin", "izn"),
    ("metin", "metn"),
    ("zihin", "zihn"),
    ("kayıt", "kayd"),
    ("kayıp", "kayb"),
    ("keşif", "keşf"),
    ("lütuf", "lütf"),
    ("ufuk", "ufk"),
    ("kutup", "kutb"),
    ("emir", "emr"),
    ("devir", "devr"),
    ("seyir", "seyr"),
    ("hayır", "hayr"),
    ("tavır", "tavr"),
    ("kahır", "kahr"),
    ("zehir", "zehr"),
    ("sihir", "sihr"),
    ("kabir", "kabr"),
    ("hacim", "hacm"),
    ("zulüm", "zulm"),
    ("hüzün", "hüzn"),
];

/// Returns `true` if `ch` is a lowercase Turkish vowel (including circumflex variants).
#[inline]
pub fn is_turkish_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e' | 'ı' | 'i' | 'o' | 'ö' | 'u' | 'ü' | 'â' | 'î' | 'û'
    )
}

/// Returns `true` if `ch` is a Turkish voiceless consonant (`Fıstıkçı Şahap`: `f,s,t,k,ç,ş,h,p`).
#[inline]
pub fn is_voiceless_consonant(ch: char) -> bool {
    matches!(ch, 'f' | 's' | 't' | 'k' | 'ç' | 'ş' | 'h' | 'p')
}

/// Returns the phonological features of a single lowercase Turkish vowel.
#[inline]
pub fn vowel_features(ch: char) -> Option<VowelFeatures> {
    match ch {
        'a' | 'ı' => Some(VowelFeatures::new(
            VowelBackness::Back,
            VowelRounding::Unrounded,
        )),
        'o' | 'u' => Some(VowelFeatures::new(
            VowelBackness::Back,
            VowelRounding::Rounded,
        )),
        'e' | 'i' | 'â' | 'î' => Some(VowelFeatures::new(
            VowelBackness::Front,
            VowelRounding::Unrounded,
        )),
        'ö' | 'ü' | 'û' => Some(VowelFeatures::new(
            VowelBackness::Front,
            VowelRounding::Rounded,
        )),
        _ => None,
    }
}

/// Counts Turkish vowels (syllables) in a lowercase stem.
#[inline]
pub fn syllable_count(stem_lower: &str) -> usize {
    stem_lower.chars().filter(|&c| is_turkish_vowel(c)).count()
}

/// Extracts the phonological vowel features of the final syllable of `stem`, respecting
/// common Turkish loanword front-vowel exceptions (`saat`, `kalp`, `harf`, `alkol`, `rol`, `hayal`).
pub fn last_vowel_features(stem: &str) -> Option<VowelFeatures> {
    let lower = tr_to_lowercase(stem);
    if let Some(&(_, rounding)) = FRONT_VOWEL_LOANWORDS.iter().find(|&&(w, _)| w == lower) {
        return Some(VowelFeatures::new(VowelBackness::Front, rounding));
    }
    lower.chars().rev().find_map(vowel_features)
}

/// Returns the 2-way harmonized vowel (`'a'` or `'e'`) for `stem`.
pub fn harmonize_2way(stem: &str) -> char {
    last_vowel_features(stem)
        .map(VowelFeatures::harmony_2way)
        .unwrap_or('e')
}

/// Returns the 4-way harmonized vowel (`'ı'`, `'i'`, `'u'`, or `'ü'`) for `stem`.
pub fn harmonize_4way(stem: &str) -> char {
    last_vowel_features(stem)
        .map(VowelFeatures::harmony_4way)
        .unwrap_or('i')
}

/// Returns `true` if `stem` ends with a voiceless consonant (`f, s, t, k, ç, ş, h, p`).
pub fn ends_with_voiceless_consonant(stem: &str) -> bool {
    let lower = tr_to_lowercase(stem);
    lower
        .chars()
        .next_back()
        .is_some_and(is_voiceless_consonant)
}

/// Returns `true` if `stem` ends with a Turkish vowel.
pub fn ends_with_vowel(stem: &str) -> bool {
    let lower = tr_to_lowercase(stem);
    lower.chars().next_back().is_some_and(is_turkish_vowel)
}

/// Returns the vowel-dropped stem if `stem_lower` undergoes `ünlü düşmesi` before a vowel suffix.
pub fn vowel_drop_stem(stem_lower: &str) -> Option<&'static str> {
    VOWEL_DROP_STEMS
        .iter()
        .find_map(|&(canon, dropped)| if canon == stem_lower { Some(dropped) } else { None })
}

/// Returns `true` if `stem_lower` undergoes final consonant softening (`p->b`, `ç->c`, `t->d`,
/// `k->ğ`, `nk->ng`) before a vowel-initial suffix.
pub fn softens_before_vowel(stem_lower: &str) -> bool {
    let Some(last) = stem_lower.chars().next_back() else {
        return false;
    };
    if !matches!(last, 'p' | 'ç' | 't' | 'k') {
        return false;
    }
    if NON_SOFTENING_STEMS.contains(&stem_lower) {
        return false;
    }
    let syllables = syllable_count(stem_lower);
    if syllables <= 1 {
        return MONOSYLLABIC_SOFTENING_STEMS.contains(&stem_lower);
    }
    true
}

/// Applies consonant softening (`p->b`, `ç->c`, `t->d`, `k->ğ`, `nk->ng`) to a lowercase stem
/// if eligible, returning `(softened_stem, mutated)`.
pub fn soften_stem_lower(stem_lower: &str) -> (String, bool) {
    if !softens_before_vowel(stem_lower) {
        return (stem_lower.to_owned(), false);
    }
    if let Some(prefix) = stem_lower.strip_suffix("nk") {
        let mut out = String::with_capacity(stem_lower.len());
        out.push_str(prefix);
        out.push_str("ng");
        return (out, true);
    }
    let Some((idx, last)) = stem_lower.char_indices().next_back() else {
        return (stem_lower.to_owned(), false);
    };
    let replacement = match last {
        'p' => 'b',
        'ç' => 'c',
        't' => 'd',
        'k' => 'ğ',
        _ => return (stem_lower.to_owned(), false),
    };
    let mut out = String::with_capacity(stem_lower.len() + 2);
    out.push_str(&stem_lower[..idx]);
    out.push(replacement);
    (out, true)
}

/// Returns candidate mutated lowercase stems for `stem_lower` (vowel drop and/or consonant
/// softening) that can be used to probe inflected lexicon entries (e.g. `kitap` -> `["kitab"]`,
/// `burun` -> `["burn"]`, `ağaç` -> `["ağac"]`).
pub fn mutated_stem_variants(stem_lower: &str) -> Vec<String> {
    let mut variants = Vec::new();
    if let Some(dropped) = vowel_drop_stem(stem_lower) {
        variants.push(dropped.to_owned());
    }
    if softens_before_vowel(stem_lower) {
        let (softened, did_soften) = soften_stem_lower(stem_lower);
        if did_soften && !variants.iter().any(|v| v == &softened) {
            variants.push(softened);
        }
    }
    variants
}

#[inline]
fn push_tr_char_lower(out: &mut String, ch: char) {
    match ch {
        'I' => out.push('ı'),
        'İ' => out.push('i'),
        other if other.is_ascii() => out.push(other.to_ascii_lowercase()),
        other => {
            for lc in other.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

/// Inflects `stem` with a vowel-initial `suffix` (applying vowel drop, consonant softening,
/// vowel harmony for archiphonemes `A`/`I`, and buffer consonants when needed).
///
/// Returns `(inflected_word, mutated_stem)`:
/// - `("kitabı", true)` for `("kitap", "ı")` or `("kitap", "I")`
/// - `("ağacı", true)` for `("ağaç", "ı")`
/// - `("burnu", true)` for `("burun", "u")` or `("burun", "I")`
/// - `("atı", false)` for `("at", "ı")`
/// - `("saati", false)` for `("saat", "I")`
///
/// Whenever `mutated_stem` is `true`, callers MUST emit `Suggestion::ReplaceCurrentWord`
/// (never an invalid `Suggestion::AppendSuffix`).
pub fn inflect_with_vowel_suffix(stem: &str, suffix: &str) -> (String, bool) {
    if stem.is_empty() || suffix.is_empty() {
        return (format!("{stem}{suffix}"), false);
    }

    let stem_lower = tr_to_lowercase(stem);
    // Compute vowel harmony against the ORIGINAL stem before any vowel drop (e.g. `vakit` -> `vakti`).
    let vf = last_vowel_features(&stem_lower)
        .unwrap_or(VowelFeatures::new(VowelBackness::Front, VowelRounding::Unrounded));

    // Resolve any archiphonemes (`A`, `I`) in suffix while preserving concrete lowercase letters.
    let mut resolved_suffix = String::with_capacity(suffix.len() + 2);
    for ch in suffix.chars() {
        match ch {
            'A' => resolved_suffix.push(vf.harmony_2way()),
            'I' => resolved_suffix.push(vf.harmony_4way()),
            other => {
                // Keep concrete Turkish lowercase vowels/consonants without heap allocation.
                push_tr_char_lower(&mut resolved_suffix, other);
            }
        }
    }

    let starts_with_vowel = resolved_suffix
        .chars()
        .next()
        .is_some_and(is_turkish_vowel);

    if !starts_with_vowel {
        let combined = format!("{stem_lower}{resolved_suffix}");
        return (preserve_turkish_case(stem, &combined), false);
    }

    // 1. Check vowel drop first (includes combined drop+softening like `kayıt -> kayd`).
    let (base, mutated) = if let Some(dropped) = vowel_drop_stem(&stem_lower) {
        (dropped.to_owned(), true)
    } else {
        // 2. Otherwise check consonant softening (`p->b`, `ç->c`, `t->d`, `k->ğ`, `nk->ng`).
        soften_stem_lower(&stem_lower)
    };

    // 3. Insert Turkish buffer consonant (`n` for genitive `ın/in/un/ün`, `y` for other vowel suffixes)
    // when stem ends in a vowel.
    let mut inflected_lower = String::with_capacity(base.len() + resolved_suffix.len() + 2);
    inflected_lower.push_str(&base);
    if base.chars().next_back().is_some_and(is_turkish_vowel) {
        let is_genitive = matches!(resolved_suffix.as_str(), "ın" | "in" | "un" | "ün");
        inflected_lower.push(if is_genitive { 'n' } else { 'y' });
    }
    inflected_lower.push_str(&resolved_suffix);

    let cased = preserve_turkish_case(stem, &inflected_lower);
    (cased, mutated)
}

/// Applies Turkish consonant assimilation (`ünsüz benzeşmesi`: `d->t`, `c->ç`, `g->k` after
/// `f,s,t,k,ç,ş,h,p`) and vowel harmony for consonant-initial suffixes.
///
/// Examples:
/// - `inflect_with_consonant_suffix("kitap", "da")` -> `"kitapta"`
/// - `inflect_with_consonant_suffix("ağaç", "da")` -> `"ağaçta"`
/// - `inflect_with_consonant_suffix("ev", "da")` -> `"evde"`
/// - `inflect_with_consonant_suffix("saat", "da")` -> `"saatte"`
/// - `inflect_with_consonant_suffix("seç", "gin")` -> `"seçkin"`
pub fn inflect_with_consonant_suffix(stem: &str, suffix: &str) -> String {
    if stem.is_empty() || suffix.is_empty() {
        return format!("{stem}{suffix}");
    }
    let stem_lower = tr_to_lowercase(stem);
    let vf = last_vowel_features(&stem_lower)
        .unwrap_or(VowelFeatures::new(VowelBackness::Front, VowelRounding::Unrounded));
    let voiceless = stem_lower
        .chars()
        .next_back()
        .is_some_and(is_voiceless_consonant);

    let realized_suffix = realize_consonant_suffix(suffix, vf, voiceless);
    let combined = format!("{stem_lower}{realized_suffix}");
    preserve_turkish_case(stem, &combined)
}

/// Realizes a consonant-initial suffix template or concrete suffix (`da/de/DA`, `dan/den/DAn`,
/// `ca/ce/CA`, `cı/ci/CI`, `lar/ler/lAr`, `gın/gin/GIn`, etc.) given stem vowel features and
/// final voicelessness.
fn realize_consonant_suffix(suffix: &str, vf: VowelFeatures, voiceless: bool) -> String {
    // Recognize common concrete Turkish suffix aliases and map them to archiphonemes so callers
    // can pass either `"da"` or `"DA"`.
    let template = match suffix {
        "da" | "de" | "ta" | "te" => "DA",
        "dan" | "den" | "tan" | "ten" => "DAn",
        "ca" | "ce" | "ça" | "çe" => "CA",
        "cı" | "ci" | "cu" | "cü" | "çı" | "çi" | "çu" | "çü" => "CI",
        "lar" | "ler" => "lAr",
        "la" | "le" => "lA",
        "lı" | "li" | "lu" | "lü" => "lI",
        "sız" | "siz" | "suz" | "süz" => "sIz",
        "lık" | "lik" | "luk" | "lük" => "lIk",
        other => other,
    };

    let mut out = String::with_capacity(template.len() + 2);
    for (idx, ch) in template.chars().enumerate() {
        if idx == 0 {
            let c = match ch {
                'D' | 'd' => {
                    if voiceless {
                        't'
                    } else {
                        'd'
                    }
                }
                'C' | 'c' => {
                    if voiceless {
                        'ç'
                    } else {
                        'c'
                    }
                }
                'G' | 'g' => {
                    if voiceless {
                        'k'
                    } else {
                        'g'
                    }
                }
                'A' => vf.harmony_2way(),
                'I' => vf.harmony_4way(),
                other => {
                    push_tr_char_lower(&mut out, other);
                    continue;
                }
            };
            out.push(c);
        } else {
            match ch {
                'A' => out.push(vf.harmony_2way()),
                'I' => out.push(vf.harmony_4way()),
                other => {
                    push_tr_char_lower(&mut out, other);
                }
            }
        }
    }
    out
}

/// Looks up the phonetic profile for a known English/tech term or acronym (lowercased).
///
/// Folds Turkish dotless `ı -> i` via [`core_types::ascii_fold_tr`] before lookup so ALL-CAPS
/// English acronyms lowercased with Turkish rules (e.g. `API -> apı`, `CLI -> clı`,
/// `GITHUB -> gıthub`) still resolve to their English tech pronunciation.
pub fn tech_phonetic_profile(stem_lower: &str) -> Option<PhoneticProfile> {
    const API_SUFFIXES: &[&str] = &["ı", "ya", "da", "dan", "nin", "yi", "ın"];
    const PR_SUFFIXES: &[&str] = &["ı", "da", "a", "dan", "ın", "lar"];
    const SQL_SUFFIXES: &[&str] = &["i", "de", "e", "den", "in"];
    const SSH_SUFFIXES: &[&str] = &["i", "te", "e", "ten", "in"];
    const DOCKER_SUFFIXES: &[&str] = &["ı", "da", "a", "dan", "ın"];
    const BRANCH_SUFFIXES: &[&str] = &["i", "te", "e", "ten", "in", "ler"];
    const COMMIT_SUFFIXES: &[&str] = &["i", "te", "e", "ten", "in", "ler"];
    const DEPLOY_SUFFIXES: &[&str] = &["u", "da", "a", "dan", "un"];
    const MERGE_SUFFIXES: &[&str] = &["ü", "de", "e", "den", "ün"];
    const ENDPOINT_SUFFIXES: &[&str] = &["i", "te", "e", "ten", "in", "ler"];
    const CONTAINER_SUFFIXES: &[&str] = &["ı", "da", "a", "dan", "ın", "lar"];
    const REPO_SUFFIXES: &[&str] = &["yu", "da", "ya", "dan", "nun", "lar"];
    const GITHUB_SUFFIXES: &[&str] = &["ta", "ı", "a", "tan", "ın"];

    let back_unr = VowelFeatures::new(VowelBackness::Back, VowelRounding::Unrounded);
    let back_rnd = VowelFeatures::new(VowelBackness::Back, VowelRounding::Rounded);
    let front_unr = VowelFeatures::new(VowelBackness::Front, VowelRounding::Unrounded);
    let front_rnd = VowelFeatures::new(VowelBackness::Front, VowelRounding::Rounded);

    let key: std::borrow::Cow<'_, str> = if stem_lower.is_ascii() {
        std::borrow::Cow::Borrowed(stem_lower)
    } else {
        std::borrow::Cow::Owned(ascii_fold_tr(stem_lower))
    };
    match key.as_ref() {
        "pr" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(PR_SUFFIXES),
        }),
        "api" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(API_SUFFIXES),
        }),
        "sql" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(SQL_SUFFIXES),
        }),
        "ssh" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: Some(SSH_SUFFIXES),
        }),
        "docker" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(DOCKER_SUFFIXES),
        }),
        "branch" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: Some(BRANCH_SUFFIXES),
        }),
        "commit" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: Some(COMMIT_SUFFIXES),
        }),
        "deploy" => Some(PhoneticProfile {
            vowel: back_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(DEPLOY_SUFFIXES),
        }),
        "merge" => Some(PhoneticProfile {
            vowel: front_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(MERGE_SUFFIXES),
        }),
        "endpoint" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: Some(ENDPOINT_SUFFIXES),
        }),
        "container" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: Some(CONTAINER_SUFFIXES),
        }),
        "repo" => Some(PhoneticProfile {
            vowel: back_rnd,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: Some(REPO_SUFFIXES),
        }),
        "github" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: Some(GITHUB_SUFFIXES),
        }),
        "git" | "react" | "cache" | "test" | "kubernetes" | "ios" | "macos" | "aws" | "slack"
        | "https" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: None,
        }),
        "rust" | "linux" | "windows" => Some(PhoneticProfile {
            vowel: if key == "rust" {
                back_unr
            } else {
                back_rnd
            },
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: None,
        }),
        "server" | "cluster" | "pipeline" | "token" | "python" | "json" | "bug" | "azure"
        | "cli" | "ui" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        "url" | "ram" | "build" | "release" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        "pod" | "log" | "node" | "vscode" => Some(PhoneticProfile {
            vowel: back_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        "cpu" | "gpu" | "issue" => Some(PhoneticProfile {
            vowel: back_rnd,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        "db" | "http" | "gcp" => Some(PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        "jira" => Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }),
        _ => None,
    }
}

/// Computes the phonetic profile for a numeric stem (e.g. `"2026"` -> `"altı"` -> `Back, Unrounded, vowel-end`).
fn numeric_phonetic_profile(stem: &str) -> Option<PhoneticProfile> {
    if !stem.chars().all(|c| c.is_ascii_digit()) || stem.is_empty() {
        return None;
    }
    let back_unr = VowelFeatures::new(VowelBackness::Back, VowelRounding::Unrounded);
    let back_rnd = VowelFeatures::new(VowelBackness::Back, VowelRounding::Rounded);
    let front_unr = VowelFeatures::new(VowelBackness::Front, VowelRounding::Unrounded);
    let front_rnd = VowelFeatures::new(VowelBackness::Front, VowelRounding::Rounded);

    let last = stem.chars().next_back()?;
    let profile = match last {
        '1' => PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }, // bir
        '2' | '7' => PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }, // iki, yedi
        '3' => PhoneticProfile {
            vowel: front_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: None,
        }, // üç
        '4' => PhoneticProfile {
            vowel: front_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: None,
        }, // dört
        '5' => PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: true,
            preferred_suffixes: None,
        }, // beş
        '6' => PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: true,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }, // altı
        '8' => PhoneticProfile {
            vowel: front_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }, // sekiz
        '9' => PhoneticProfile {
            vowel: back_rnd,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        }, // dokuz
        '0' => {
            // Check tens/hundreds/thousands pronunciation
            if stem.ends_with("000") {
                PhoneticProfile {
                    vowel: front_unr,
                    ends_with_vowel: false,
                    ends_with_voiceless: false,
                    preferred_suffixes: None,
                } // bin
            } else if stem.ends_with("00") {
                PhoneticProfile {
                    vowel: front_rnd,
                    ends_with_vowel: false,
                    ends_with_voiceless: false,
                    preferred_suffixes: None,
                } // yüz
            } else if stem.len() >= 2 {
                let tens = stem.as_bytes()[stem.len() - 2] as char;
                match tens {
                    '1' => PhoneticProfile {
                        vowel: back_rnd,
                        ends_with_vowel: false,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    }, // on
                    '2' => PhoneticProfile {
                        vowel: front_unr,
                        ends_with_vowel: true,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    }, // yirmi
                    '3' => PhoneticProfile {
                        vowel: back_rnd,
                        ends_with_vowel: false,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    }, // otuz
                    '4' => PhoneticProfile {
                        vowel: back_unr,
                        ends_with_vowel: false,
                        ends_with_voiceless: true,
                        preferred_suffixes: None,
                    }, // kırk
                    '5' => PhoneticProfile {
                        vowel: front_unr,
                        ends_with_vowel: true,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    }, // elli
                    '6' => PhoneticProfile {
                        vowel: back_unr,
                        ends_with_vowel: false,
                        ends_with_voiceless: true,
                        preferred_suffixes: None,
                    }, // altmış
                    '7' => PhoneticProfile {
                        vowel: front_unr,
                        ends_with_vowel: false,
                        ends_with_voiceless: true,
                        preferred_suffixes: None,
                    }, // yetmiş
                    '8' | '9' => PhoneticProfile {
                        vowel: front_unr,
                        ends_with_vowel: false,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    }, // seksen / doksan (back for 90)
                    _ => PhoneticProfile {
                        vowel: back_unr,
                        ends_with_vowel: false,
                        ends_with_voiceless: false,
                        preferred_suffixes: None,
                    },
                }
            } else {
                PhoneticProfile {
                    vowel: back_unr,
                    ends_with_vowel: false,
                    ends_with_voiceless: false,
                    preferred_suffixes: None,
                } // sıfır
            }
        }
        _ => return None,
    };

    // Fix 90 ("doksan") back vowel
    if stem.ends_with("90") {
        return Some(PhoneticProfile {
            vowel: back_unr,
            ends_with_vowel: false,
            ends_with_voiceless: false,
            preferred_suffixes: None,
        });
    }

    Some(profile)
}

/// Resolves the [`PhoneticProfile`] for any proper noun, tech stem, or number prior to an apostrophe.
pub fn apostrophe_phonetic_profile(stem: &str) -> PhoneticProfile {
    let lower = tr_to_lowercase(stem);
    if let Some(tech) = tech_phonetic_profile(&lower) {
        return tech;
    }
    if let Some(num) = numeric_phonetic_profile(&lower) {
        return num;
    }
    let vf = last_vowel_features(&lower)
        .unwrap_or(VowelFeatures::new(VowelBackness::Front, VowelRounding::Unrounded));
    let vowel_end = lower.chars().next_back().is_some_and(is_turkish_vowel);
    let voiceless_end = lower
        .chars()
        .next_back()
        .is_some_and(is_voiceless_consonant);
    PhoneticProfile {
        vowel: vf,
        ends_with_vowel: vowel_end,
        ends_with_voiceless: voiceless_end,
        preferred_suffixes: None,
    }
}

/// Generates ordered valid Turkish apostrophe suffixes (without the leading `'`) for a proper
/// noun, number, or English/tech stem (e.g. `docker` -> `["ı", "da", "a", "dan", "ın"]`,
/// `İstanbul` -> `["da", "dan", "a", "u", "un"]`, `Ankara` -> `["da", "ya", "dan", "yı", "nın"]`,
/// `GitHub` -> `["ta", "ı", "a", "tan", "ın"]`).
pub fn generate_apostrophe_suffixes(stem: &str) -> Vec<String> {
    if stem.is_empty() {
        return Vec::new();
    }
    let profile = apostrophe_phonetic_profile(stem);
    if let Some(preferred) = profile.preferred_suffixes {
        return preferred.iter().map(|&s| s.to_owned()).collect();
    }

    let v2 = profile.vowel.harmony_2way();
    let v4 = profile.vowel.harmony_4way();
    let d_cons = if profile.ends_with_voiceless {
        't'
    } else {
        'd'
    };

    let loc = format!("{d_cons}{v2}");
    let abl = format!("{d_cons}{v2}n");
    let (acc, dat, gen) = if profile.ends_with_vowel {
        (format!("y{v4}"), format!("y{v2}"), format!("n{v4}n"))
    } else {
        (format!("{v4}"), format!("{v2}"), format!("{v4}n"))
    };

    // For general proper nouns (cities, dates, names), locative (`'da/'ta`) is the highest
    // frequency case suffix, followed by dative, ablative, accusative, and genitive.
    vec![loc, dat, abl, acc, gen]
}

/// Formats a proper noun or tech stem with an apostrophe and a single harmonized case suffix
/// (e.g. `inflect_apostrophe("İstanbul", "DA")` -> `"İstanbul'da"`,
/// `inflect_apostrophe("Ankara", "In")` -> `"Ankara'nın"`,
/// `inflect_apostrophe("GitHub", "DA")` -> `"GitHub'ta"`,
/// `inflect_apostrophe("Docker", "I")` -> `"Docker'ı"`).
pub fn inflect_apostrophe(stem: &str, suffix_template: &str) -> String {
    if stem.is_empty() {
        return String::new();
    }
    let profile = apostrophe_phonetic_profile(stem);
    let realized = match suffix_template {
        "I" | "acc" => {
            if let Some(pref) = profile.preferred_suffixes {
                if let Some(&first) = pref
                    .iter()
                    .find(|&&s| matches!(s, "ı" | "i" | "u" | "ü" | "yı" | "yi" | "yu" | "yü"))
                {
                    first.to_owned()
                } else {
                    let v4 = profile.vowel.harmony_4way();
                    if profile.ends_with_vowel {
                        format!("y{v4}")
                    } else {
                        v4.to_string()
                    }
                }
            } else {
                let v4 = profile.vowel.harmony_4way();
                if profile.ends_with_vowel {
                    format!("y{v4}")
                } else {
                    v4.to_string()
                }
            }
        }
        "A" | "dat" => {
            if let Some(pref) = profile.preferred_suffixes {
                if let Some(&first) = pref
                    .iter()
                    .find(|&&s| matches!(s, "a" | "e" | "ya" | "ye"))
                {
                    first.to_owned()
                } else {
                    let v2 = profile.vowel.harmony_2way();
                    if profile.ends_with_vowel {
                        format!("y{v2}")
                    } else {
                        v2.to_string()
                    }
                }
            } else {
                let v2 = profile.vowel.harmony_2way();
                if profile.ends_with_vowel {
                    format!("y{v2}")
                } else {
                    v2.to_string()
                }
            }
        }
        "In" | "gen" => {
            if let Some(pref) = profile.preferred_suffixes {
                if let Some(&first) = pref.iter().find(|&&s| {
                    matches!(s, "ın" | "in" | "un" | "ün" | "nın" | "nin" | "nun" | "nün")
                }) {
                    first.to_owned()
                } else {
                    let v4 = profile.vowel.harmony_4way();
                    if profile.ends_with_vowel {
                        format!("n{v4}n")
                    } else {
                        format!("{v4}n")
                    }
                }
            } else {
                let v4 = profile.vowel.harmony_4way();
                if profile.ends_with_vowel {
                    format!("n{v4}n")
                } else {
                    format!("{v4}n")
                }
            }
        }
        other => realize_consonant_suffix(other, profile.vowel, profile.ends_with_voiceless),
    };

    format!("{stem}'{realized}")
}

/// Applies Turkish casing to a candidate word when `typed` may contain an apostrophe.
///
/// Crucially, when `typed` ends with an apostrophe (e.g. `"PR'"`, `"API'"`, `"DOCKER'"`),
/// Turkish orthography keeps the case suffix lowercase (`"PR'ı"`, `"API'nin"`) rather than
/// projecting ALL-CAPS across the apostrophe unless the user explicitly typed uppercase after `'`.
pub fn preserve_turkish_case_apostrophe_aware(typed: &str, candidate_lower: &str) -> String {
    let typed_norm = core_types::normalize_apostrophes_cow(typed);
    if let Some((typed_stem, typed_after)) = typed_norm.split_once('\'') {
        if let Some((cand_stem, cand_after)) = candidate_lower.split_once('\'') {
            let cased_stem = preserve_turkish_case(typed_stem, cand_stem);
            let cased_after = if typed_after.is_empty() {
                tr_to_lowercase(cand_after)
            } else {
                let mut has_alpha = false;
                let mut all_upper = true;
                for c in typed_after.chars() {
                    if c.is_alphabetic() {
                        has_alpha = true;
                        if !c.is_uppercase() {
                            all_upper = false;
                            break;
                        }
                    }
                }
                if has_alpha && all_upper {
                    tr_to_uppercase(cand_after)
                } else {
                    preserve_turkish_case(typed_after, cand_after)
                }
            };
            return format!("{cased_stem}'{cased_after}");
        }
    }
    preserve_turkish_case(&typed_norm, candidate_lower)
}

/// Zero-allocation iterator over extended grapheme clusters (matching `split_graphemes`).
struct GraphemeIter<'a> {
    s: &'a str,
    iter: std::str::CharIndices<'a>,
    cur_start: usize,
    next_pending: Option<(usize, char)>,
    done: bool,
}

impl<'a> GraphemeIter<'a> {
    #[inline]
    fn new(s: &'a str) -> Self {
        let mut iter = s.char_indices();
        let next_pending = iter.next();
        Self {
            s,
            iter,
            cur_start: 0,
            next_pending,
            done: s.is_empty(),
        }
    }
}

impl<'a> Iterator for GraphemeIter<'a> {
    type Item = (usize, &'a str);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let (start, first_ch) = self.next_pending.take()?;
        self.cur_start = start;
        let mut prev_was_zwj = first_ch == '\u{200D}';
        while let Some((idx, ch)) = self.iter.next() {
            let extends = is_grapheme_extend(ch) || prev_was_zwj;
            if !extends {
                self.next_pending = Some((idx, ch));
                return Some((start, &self.s[start..idx]));
            }
            prev_was_zwj = ch == '\u{200D}';
        }
        self.done = true;
        Some((start, &self.s[start..]))
    }
}

/// Splits a UTF-8 string into extended grapheme clusters (handling combining diacritical marks,
/// variation selectors, and ZWJ sequences without external crate overhead).
pub fn split_graphemes(s: &str) -> Vec<&str> {
    GraphemeIter::new(s).map(|(_, g)| g).collect()
}

#[inline]
fn is_grapheme_extend(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F   // Combining Diacritical Marks
        | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
        | 0x200D          // Zero Width Joiner (ZWJ)
        | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols
        | 0xFE00..=0xFE0F // Variation Selectors
        | 0xFE20..=0xFE2F // Combining Half Marks
        | 0xE0100..=0xE01EF // Variation Selectors Supplement
    )
}

/// Zero-allocation minimal edit computation returning `(backspaces, replacement_suffix_slice)`.
#[inline]
pub(crate) fn minimal_diff_slices<'a>(typed: &str, target: &'a str) -> (usize, &'a str) {
    // Fast path (~85% of AppendSuffix completions): `target` starts with exact `typed` bytes
    // and the boundary does not split a grapheme cluster.
    if target.starts_with(typed)
        && !typed.ends_with('\u{200D}')
        && !target[typed.len()..]
            .chars()
            .next()
            .is_some_and(is_grapheme_extend)
    {
        return (0, &target[typed.len()..]);
    }

    let mut t_iter = GraphemeIter::new(typed);
    let mut g_iter = GraphemeIter::new(target);
    let target_div_byte;
    let mut backspaces = 0usize;

    loop {
        match (t_iter.next(), g_iter.next()) {
            (Some((_, tg)), Some((g_start, gg))) => {
                if tg != gg {
                    target_div_byte = g_start;
                    backspaces = 1 + t_iter.count();
                    break;
                }
            }
            (Some(_), None) => {
                target_div_byte = target.len();
                backspaces = 1 + t_iter.count();
                break;
            }
            (None, Some((g_start, _))) => {
                target_div_byte = g_start;
                break;
            }
            (None, None) => {
                target_div_byte = target.len();
                break;
            }
        }
    }

    (backspaces, &target[target_div_byte..])
}

/// Computes the exact minimal edit to transform `typed` into `target`:
/// `(backspaces, replacement_suffix)` counted in Unicode grapheme clusters.
///
/// Examples:
/// - `minimal_diff_replace("kitap", "kitabı")` -> `(1, "bı")`
/// - `minimal_diff_replace("gelicem", "geleceğim")` -> `(4, "eceğim")`
/// - `minimal_diff_replace("cok", "çok")` -> `(3, "çok")`
/// - `minimal_diff_replace("İstanb", "İstanbul")` -> `(0, "ul")`
pub fn minimal_diff_replace(typed: &str, target: &str) -> (usize, String) {
    let (backspaces, suffix) = minimal_diff_slices(typed, target);
    (backspaces, suffix.to_owned())
}

/// Enforces the strict UI/NLP contract separating `Suggestion::AppendSuffix` and
/// `Suggestion::ReplaceCurrentWord`:
/// - If `target == typed`, returns `None`.
/// - If `backspaces == 0`, returns `Suggestion::AppendSuffix`.
/// - If `backspaces > 0` (e.g. consonant softening, vowel drop, deasciification), returns
///   `Suggestion::ReplaceCurrentWord` with exact grapheme backspaces and minimal replacement.
pub fn build_suggestion_for_target(
    typed: &str,
    target: &str,
    confidence: f32,
    source: SuggestionSource,
) -> Option<Suggestion> {
    let (backspaces, replacement) = minimal_diff_replace(typed, target);
    if backspaces == 0 && replacement.is_empty() {
        return None;
    }
    if backspaces == 0 {
        Some(Suggestion::AppendSuffix {
            suffix: replacement,
            confidence,
            source,
        })
    } else {
        Some(Suggestion::ReplaceCurrentWord {
            backspaces,
            replacement,
            display: target.to_owned(),
            confidence,
            source,
        })
    }
}

/// Convenience helper that inflects `typed_stem` with a vowel-initial `suffix` and produces the
/// contract-compliant [`Suggestion`]: ALWAYS `ReplaceCurrentWord` when the stem mutates
/// (`kitap` + `ı` -> `ReplaceCurrentWord` `"kitabı"`), NEVER an invalid `AppendSuffix("ı")`.
pub fn inflect_vowel_suggestion(
    typed_stem: &str,
    suffix: &str,
    confidence: f32,
    source: SuggestionSource,
) -> Option<Suggestion> {
    let (inflected, _mutated) = inflect_with_vowel_suffix(typed_stem, suffix);
    build_suggestion_for_target(typed_stem, &inflected, confidence, source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vowel_harmony_2way_4way_and_loanword_exceptions() {
        assert_eq!(harmonize_2way("kitap"), 'a');
        assert_eq!(harmonize_2way("ev"), 'e');
        assert_eq!(harmonize_4way("kitap"), 'ı');
        assert_eq!(harmonize_4way("ev"), 'i');
        assert_eq!(harmonize_4way("yol"), 'u');
        assert_eq!(harmonize_4way("göz"), 'ü');

        // Front-vowel loanword exceptions
        assert_eq!(harmonize_2way("saat"), 'e');
        assert_eq!(harmonize_4way("saat"), 'i');
        assert_eq!(harmonize_4way("kalp"), 'i');
        assert_eq!(harmonize_4way("harf"), 'i');
        assert_eq!(harmonize_4way("alkol"), 'ü');
        assert_eq!(harmonize_4way("rol"), 'ü');
        assert_eq!(harmonize_4way("hayal"), 'i');
    }

    #[test]
    fn consonant_softening_and_exceptions() {
        assert_eq!(inflect_with_vowel_suffix("kitap", "ı"), ("kitabı".into(), true));
        assert_eq!(inflect_with_vowel_suffix("ağaç", "ı"), ("ağacı".into(), true));
        assert_eq!(inflect_with_vowel_suffix("çocuk", "u"), ("çocuğu".into(), true));
        assert_eq!(inflect_with_vowel_suffix("renk", "i"), ("rengi".into(), true));
        assert_eq!(inflect_with_vowel_suffix("kalp", "I"), ("kalbi".into(), true));
        assert_eq!(inflect_with_vowel_suffix("Kitap", "I"), ("Kitabı".into(), true));

        // Non-softening exceptions
        for (stem, expected) in [
            ("at", "atı"),
            ("et", "eti"),
            ("süt", "sütü"),
            ("top", "topu"),
            ("ip", "ipi"),
            ("saç", "saçı"),
            ("koç", "koçu"),
            ("hukuk", "hukuku"),
            ("devlet", "devleti"),
            ("millet", "milleti"),
            ("sanat", "sanatı"),
            ("hayat", "hayatı"),
            ("paket", "paketi"),
            ("market", "marketi"),
            ("saat", "saati"),
        ] {
            let (word, mutated) = inflect_with_vowel_suffix(stem, "I");
            assert_eq!(word, expected, "stem={stem}");
            assert!(!mutated, "stem={stem} must not mutate");
        }
    }

    #[test]
    fn vowel_drop_and_unchanged_stems() {
        for (stem, expected) in [
            ("burun", "burnu"),
            ("ağız", "ağzı"),
            ("oğul", "oğlu"),
            ("şehir", "şehri"),
            ("isim", "ismi"),
            ("fikir", "fikri"),
            ("ömür", "ömrü"),
            ("gönül", "gönlü"),
            ("akıl", "aklı"),
            ("vakit", "vakti"),
        ] {
            let (word, mutated) = inflect_with_vowel_suffix(stem, "I");
            assert_eq!(word, expected, "stem={stem}");
            assert!(mutated, "stem={stem} should report mutated=true");
        }

        // Unchanged stem
        assert_eq!(inflect_with_vowel_suffix("zaman", "I"), ("zamanı".into(), false));
    }

    #[test]
    fn consonant_assimilation_rules() {
        assert_eq!(inflect_with_consonant_suffix("kitap", "da"), "kitapta");
        assert_eq!(inflect_with_consonant_suffix("ağaç", "da"), "ağaçta");
        assert_eq!(inflect_with_consonant_suffix("ağaç", "dan"), "ağaçtan");
        assert_eq!(inflect_with_consonant_suffix("saat", "da"), "saatte");
        assert_eq!(inflect_with_consonant_suffix("ev", "da"), "evde");
        assert_eq!(inflect_with_consonant_suffix("kitap", "cı"), "kitapçı");
        assert_eq!(inflect_with_consonant_suffix("seç", "gin"), "seçkin");
    }

    #[test]
    fn apostrophe_suffixing_proper_nouns_and_tech_terms() {
        assert_eq!(inflect_apostrophe("İstanbul", "DA"), "İstanbul'da");
        assert_eq!(inflect_apostrophe("Ankara", "In"), "Ankara'nın");
        assert_eq!(inflect_apostrophe("Docker", "I"), "Docker'ı");
        assert_eq!(inflect_apostrophe("Docker", "DA"), "Docker'da");
        assert_eq!(inflect_apostrophe("PR", "I"), "PR'ı");
        assert_eq!(inflect_apostrophe("PR", "DA"), "PR'da");
        assert_eq!(inflect_apostrophe("API", "I"), "API'ı");
        assert_eq!(inflect_apostrophe("API", "A"), "API'ya");
        assert_eq!(inflect_apostrophe("API", "In"), "API'nin");
        assert_eq!(inflect_apostrophe("SQL", "I"), "SQL'i");
        assert_eq!(inflect_apostrophe("SQL", "DA"), "SQL'de");
        assert_eq!(inflect_apostrophe("SSH", "I"), "SSH'i");
        assert_eq!(inflect_apostrophe("SSH", "DA"), "SSH'te");
        assert_eq!(inflect_apostrophe("GitHub", "DA"), "GitHub'ta");
        assert_eq!(inflect_apostrophe("branch", "I"), "branch'i");
        assert_eq!(inflect_apostrophe("branch", "DA"), "branch'te");
        assert_eq!(inflect_apostrophe("commit", "I"), "commit'i");
        assert_eq!(inflect_apostrophe("commit", "DA"), "commit'te");
        assert_eq!(inflect_apostrophe("deploy", "I"), "deploy'u");
        assert_eq!(inflect_apostrophe("deploy", "DA"), "deploy'da");
        assert_eq!(inflect_apostrophe("merge", "I"), "merge'ü");
        assert_eq!(inflect_apostrophe("merge", "DA"), "merge'de");
        assert_eq!(inflect_apostrophe("endpoint", "I"), "endpoint'i");
        assert_eq!(inflect_apostrophe("endpoint", "DA"), "endpoint'te");
        assert_eq!(inflect_apostrophe("container", "I"), "container'ı");
        assert_eq!(inflect_apostrophe("container", "DA"), "container'da");
        assert_eq!(inflect_apostrophe("repo", "I"), "repo'yu");
        assert_eq!(inflect_apostrophe("repo", "DA"), "repo'da");
        assert_eq!(inflect_apostrophe("2026", "DA"), "2026'da");
    }

    #[test]
    fn minimal_diff_replace_and_contract_enforcement() {
        assert_eq!(minimal_diff_replace("kitap", "kitabı"), (1, "bı".into()));
        assert_eq!(
            minimal_diff_replace("gelicem", "geleceğim"),
            (4, "eceğim".into())
        );
        assert_eq!(minimal_diff_replace("cok", "çok"), (3, "çok".into()));
        assert_eq!(minimal_diff_replace("İstanb", "İstanbul"), (0, "ul".into()));

        // Contract: softened stem MUST yield ReplaceCurrentWord, never AppendSuffix
        let sugg = inflect_vowel_suggestion("kitap", "ı", 0.9, SuggestionSource::Morphology)
            .expect("should suggest");
        assert_eq!(
            sugg,
            Suggestion::ReplaceCurrentWord {
                backspaces: 1,
                replacement: "bı".into(),
                display: "kitabı".into(),
                confidence: 0.9,
                source: SuggestionSource::Morphology,
            }
        );

        // Non-softening stem yields AppendSuffix
        let sugg2 = inflect_vowel_suggestion("at", "ı", 0.9, SuggestionSource::Morphology)
            .expect("should suggest");
        assert_eq!(
            sugg2,
            Suggestion::AppendSuffix {
                suffix: "ı".into(),
                confidence: 0.9,
                source: SuggestionSource::Morphology,
            }
        );
    }
}
