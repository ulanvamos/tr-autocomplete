//! Core Tier-1 Turkish autocomplete predictor (`TurkishNlpEngine`).
//!
//! Combines zero-copy `memmap2` FST prefix search (`fst::automaton::Str::starts_with`),
//! CSR 2/3/4-gram Stupid Backoff (`alpha = 0.4`), domain weighting, optional user style
//! profile boosting, pure-Rust Turkish morphology, contextual deasciification, and
//! confidence/entropy gating for post-space next-word prediction.

use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::path::Path;
use std::sync::Mutex;

use core_types::{
    ascii_fold_tr, ascii_folded_starts_with, normalize_apostrophes_cow, tr_to_lowercase,
    AppCategory, CoreError, InputState, StyleProfileStore, Suggestion, SuggestionEngine,
    SuggestionSource,
};
use fst::{IntoStreamer, Streamer};
use model_format::{
    decode_ppm_q10, decode_prob_q16, domain_flag_for, BigramEntry, FourgramEntry, LexiconMeta,
    ModelBundleReader, TrigramEntry, DOMAIN_ALL,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, trace};

use crate::deasciifier::{
    preserves_explicit_turkish_diacritics, rank_deasciify_candidates_with_context,
};
use crate::morphology::{
    build_suggestion_for_target, generate_apostrophe_suffixes, is_turkish_vowel,
    minimal_diff_slices, mutated_stem_variants, preserve_turkish_case_apostrophe_aware,
    tech_phonetic_profile,
};

/// Default Stupid Backoff factor `alpha` (Brants et al., 2007).
pub const DEFAULT_STUPID_BACKOFF_ALPHA: f32 = 0.4;

/// Errors specific to the NLP engine layer.
#[derive(Debug, Error)]
pub enum NlpError {
    #[error("failed to load model bundle: {0}")]
    ModelLoad(#[from] model_format::ModelFormatError),

    #[error("invalid NLP engine configuration: {0}")]
    InvalidConfig(String),
}

impl From<NlpError> for CoreError {
    fn from(err: NlpError) -> Self {
        match err {
            NlpError::ModelLoad(e) => e.into(),
            NlpError::InvalidConfig(msg) => CoreError::InvalidFormat(msg),
        }
    }
}

/// Why the engine stayed silent (or emitted a suggestion) at a single decision point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SilenceReason {
    /// A suggestion was emitted (not silent).
    #[default]
    Shown,
    /// Mid-word prefix shorter than `min_prefix_chars` (2).
    ShortPrefix,
    /// No candidates found in lexicon, N-gram, or deasciifier.
    NoCandidates,
    /// Matching candidates existed, but all were shorter than `min_completion_gain` (< 2 chars left).
    MinGainFiltered,
    /// Top candidate fell below confidence threshold (`tau_prefix` / `tau_next` / `min_prefix_prob`).
    BelowThreshold,
    /// Top candidate passed threshold, but margin vs #2 was too small.
    LowMargin,
    /// Post-space entropy exceeded `max_next_entropy` or normalized entropy > 0.90.
    HighEntropy,
    /// Blocked by deasciifier rules (threshold, `beats_typed` margin, or explicit diacritics).
    DeasciifyRule,
    /// Post-space after sentence boundary or unknown preceding word (no n-grams).
    WordBoundarySkip,
    /// 30M model skipped because no preceding context (`context_key` empty) or no fitting piece.
    NoContext30M,
}

impl SilenceReason {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Shown => "gosterildi",
            Self::ShortPrefix => "kisa_on_ek(<2)",
            Self::NoCandidates => "aday_yok",
            Self::MinGainFiltered => "az_kazanc(<2_harf)",
            Self::BelowThreshold => "esik_alti",
            Self::LowMargin => "fark_az(margin)",
            Self::HighEntropy => "yuksek_entropi",
            Self::DeasciifyRule => "harf_duzeltme_kurali",
            Self::WordBoundarySkip => "baglam_yok(bosluk)",
            Self::NoContext30M => "30m_baglam_yok",
        }
    }
}

/// Detailed diagnostic snapshot of a single Tier-1 decision point.
#[derive(Debug, Clone, Default)]
pub struct SuggestDiagnostic {
    pub reason: SilenceReason,
    /// Top ungated candidates `(word, confidence, source, matched_order)` sorted best-first.
    pub candidates: Vec<(String, f32, SuggestionSource, u8)>,
    /// Required confidence threshold for the top candidate (when evaluated).
    pub required_threshold: f32,
    /// Top-1 / Top-2 ratio (mid-word) or Top-1 - Top-2 margin (post-space).
    pub top1_vs_top2: f32,
    /// Required ratio or margin.
    pub required_margin: f32,
    /// Shannon entropy in bits (Mode B).
    pub entropy_bits: f32,
    /// Mass of exact typed word, truncated FST tail, and OOV estimate (Mode A).
    pub exact_prefix_mass: f32,
    pub tail_mass: f32,
    pub oov_mass: f32,
}

/// Tuning parameters for [`TurkishNlpEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlpConfig {
    /// Stupid Backoff discount factor `alpha` per N-gram order step (default: `0.4`).
    pub stupid_backoff_alpha: f32,
    /// Minimum character count of the typed prefix for Mode A completion (default: `2`).
    pub min_prefix_chars: usize,
    /// Minimum character gain for non-apostrophe `AppendSuffix` completions (default: `2`).
    pub min_completion_gain: usize,
    /// Maximum FST prefix candidates re-ranked per Mode A query (default: `32`).
    pub prefix_candidate_pool: usize,
    /// Maximum FST entries scanned during a single prefix search (default: `256`).
    pub prefix_max_scan: usize,
    /// Minimum confidence threshold for Mode A mid-word suggestions (default: `0.34`).
    pub tau_prefix: f32,
    /// Minimum confidence threshold for Mode B post-space next-word predictions (default: `0.32`).
    pub tau_next: f32,
    /// Maximum Shannon entropy (in bits) allowed for Mode B next-word predictions (default: `2.65`).
    pub max_next_entropy: f32,
    /// Minimum probability margin (`p1 - p2`) required when `K >= 2` in Mode B (default: `0.10`).
    pub min_top1_margin: f32,
    /// Minimum confidence threshold for contextual deasciifier replacements (default: `0.45`).
    pub tau_deasciify: f32,
}

impl Default for NlpConfig {
    fn default() -> Self {
        Self {
            stupid_backoff_alpha: DEFAULT_STUPID_BACKOFF_ALPHA,
            min_prefix_chars: 2,
            min_completion_gain: 2,
            prefix_candidate_pool: 24,
            prefix_max_scan: 512,
            tau_prefix: 0.34,
            tau_next: 0.32,
            max_next_entropy: 2.65,
            min_top1_margin: 0.10,
            tau_deasciify: 0.45,
        }
    }
}

/// Converts a quantized `u16` N-gram score (`1..=65535`) into a linear probability weight in `(0.0, 1.0]`.
#[inline]
pub(crate) fn q16_prob_weight(score_q16: u16) -> f32 {
    if score_q16 == 0 {
        return 0.0;
    }
    let u = (score_q16 as f32) / 65_535.0;
    u * u * u * u * u
}

/// Converts a 10-bit `log2(1 + ppm)` lexicon score (`0..=1023`) into a linear frequency weight in `[0.0, 1.0]`.
#[inline]
pub(crate) fn q10_lex_weight(score_q10: u16) -> f32 {
    if score_q10 == 0 {
        return 0.0;
    }
    let v = (score_q10.min(1023) as f32) / 1023.0;
    v * v * v * v
}

/// Resolves a context word to its canonical `word_id`, falling back to high-confidence
/// deasciification when the user typed an unaccented ASCII Turkish word (e.g. `kazasinda` -> `kazasında`,
/// `guzel` -> `güzel`, `cok` -> `çok`).
pub(crate) fn resolve_context_word_id(reader: &ModelBundleReader, word_lower: &str) -> Option<u32> {
    if let Some(meta) = reader.lookup_lexicon(word_lower) {
        if word_lower.is_ascii() {
            if let Some(top_deasc) = reader.deasciify_first(word_lower) {
                if top_deasc.word != word_lower {
                    if let Some(deasc_meta) = reader.lookup_lexicon(top_deasc.word) {
                        if deasc_meta.general_ppm > meta.general_ppm.saturating_add(140) {
                            return Some(top_deasc.word_id);
                        }
                    }
                }
            }
        }
        return Some(meta.word_id);
    }
    if word_lower.is_ascii() {
        return reader.deasciify_first(word_lower).map(|c| c.word_id);
    }
    None
}

/// The last words of the current sentence that may be remembered for this session. Parts of an
/// address or a password are not among them, see [`style_profile::learnable`].
fn finished_words_lower(finished: &str) -> Vec<String> {
    let start = finished
        .char_indices()
        .rev()
        .find(|&(at, c)| {
            matches!(c, '\n' | '\r')
                || (c.is_whitespace() && finished[..at].ends_with(['.', '!', '?']))
        })
        .map_or(0, |(at, c)| at + c.len_utf8());
    // Judged with the sentence before, which may have named a password.
    let words = style_profile::context_of_chunk(finished).unwrap_or_default();
    let of_sentence = core_types::words_of(&finished[start..]).len();
    words[words.len().saturating_sub(of_sentence)..].iter().map(|w| tr_to_lowercase(w)).collect()
}

/// Session recency cache tracking words and bigrams recently typed by the user.
#[derive(Debug, Default)]
struct SessionRecencyCache {
    step: u64,
    last_observed_tail: (String, String),
    /// The word in front of the two in `last_observed_tail`.
    before_observed_tail: String,
    /// Hash of the text observed last, which changes only with a space, not with every letter. The
    /// text itself is not kept, it may hold what the filter leaves out.
    last_finished: u64,
    /// The user has not agreed to anything being remembered.
    off: bool,
    recent_unigrams: HashMap<String, (u64, u32)>,
    /// Secondary sorted index of unigrams with `count >= SESSION_PATTERN_MIN_COUNT` for O(log K) prefix lookup.
    repeated_unigrams: BTreeMap<String, u32>,
    /// Nested `prev_word -> (next_word -> (step, count))` for zero-alloc `bigram_boost` & O(1) `patterns_after`.
    recent_bigrams: HashMap<String, HashMap<String, (u64, u32)>>,
    bigram_count: usize,
    /// Nested `(prev2, prev1) -> (next_word -> (step, count))` for O(1) trigram `patterns_after`.
    recent_trigrams: HashMap<(String, String), HashMap<String, (u64, u32)>>,
    trigram_count: usize,
}

/// Most three-word sequences kept in memory.
const MAX_SESSION_TRIGRAMS: usize = 1024;
/// How often something has to be typed in this session before it counts as the user's own pattern.
const SESSION_PATTERN_MIN_COUNT: u32 = 2;

impl SessionRecencyCache {
    fn observe_finished(&mut self, finished: &str) {
        if self.off {
            return;
        }
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(finished, &mut hasher);
        let hash = std::hash::Hasher::finish(&hasher);
        if self.last_finished != hash {
            self.last_finished = hash;
            self.observe_context(&finished_words_lower(finished));
        }
    }

    fn observe_context(&mut self, prev_lower: &[String]) {
        let Some(last) = prev_lower.last() else {
            return;
        };
        let prev2_str = prev_lower
            .len()
            .checked_sub(2)
            .map(|i| prev_lower[i].as_str())
            .unwrap_or("");
        // Zero-allocation fast-path: skip on every mid-word keystroke when context hasn't changed!
        if self.last_observed_tail.0 == prev2_str && self.last_observed_tail.1 == last.as_str() {
            return;
        }
        let prev3_str = prev_lower
            .len()
            .checked_sub(3)
            .map(|i| prev_lower[i].as_str())
            .unwrap_or("");
        self.last_observed_tail.0.clear();
        self.last_observed_tail.0.push_str(prev2_str);
        self.last_observed_tail.1.clear();
        self.last_observed_tail.1.push_str(last);
        self.before_observed_tail.clear();
        self.before_observed_tail.push_str(prev3_str);
        self.step = self.step.saturating_add(1);
        let cur_step = self.step;

        if self.recent_unigrams.len() >= 512 && !self.recent_unigrams.contains_key(last.as_str()) {
            if let Some(oldest_key) = self
                .recent_unigrams
                .iter()
                .min_by_key(|(_, (s, _))| *s)
                .map(|(k, _)| k.clone())
            {
                self.recent_unigrams.remove(&oldest_key);
                self.repeated_unigrams.remove(&oldest_key);
            }
        }
        let new_uni_count = if let Some((s, c)) = self.recent_unigrams.get_mut(last.as_str()) {
            *s = cur_step;
            *c = c.saturating_add(1);
            *c
        } else {
            self.recent_unigrams.insert(last.clone(), (cur_step, 1));
            1
        };
        if new_uni_count >= SESSION_PATTERN_MIN_COUNT {
            if let Some(rc) = self.repeated_unigrams.get_mut(last.as_str()) {
                *rc = new_uni_count;
            } else {
                self.repeated_unigrams.insert(last.clone(), new_uni_count);
            }
        }

        if !prev3_str.is_empty() {
            let tri_exists = self
                .recent_trigrams
                .get(&(prev3_str.to_owned(), prev2_str.to_owned()))
                .is_some_and(|m| m.contains_key(last.as_str()));
            if self.trigram_count >= MAX_SESSION_TRIGRAMS && !tri_exists {
                let mut steps: Vec<u64> = self
                    .recent_trigrams
                    .values()
                    .flat_map(|m| m.values().map(|(s, _)| *s))
                    .collect();
                steps.sort_unstable();
                let middle = steps[steps.len() / 2];
                let mut kept = 0usize;
                self.recent_trigrams.retain(|_, inner| {
                    inner.retain(|_, (s, _)| *s > middle);
                    kept += inner.len();
                    !inner.is_empty()
                });
                self.trigram_count = kept;
            }
            let inner = self
                .recent_trigrams
                .entry((prev3_str.to_owned(), prev2_str.to_owned()))
                .or_default();
            if let Some((s, c)) = inner.get_mut(last.as_str()) {
                *s = cur_step;
                *c = c.saturating_add(1);
            } else {
                inner.insert(last.clone(), (cur_step, 1));
                self.trigram_count += 1;
            }
        }

        if !prev2_str.is_empty() {
            let bi_exists = self
                .recent_bigrams
                .get(prev2_str)
                .is_some_and(|m| m.contains_key(last.as_str()));
            if self.bigram_count >= 512 && !bi_exists {
                let oldest = self
                    .recent_bigrams
                    .iter()
                    .flat_map(|(a, m)| m.iter().map(move |(b, (s, _))| (*s, a, b)))
                    .min_by_key(|(s, _, _)| *s)
                    .map(|(_, a, b)| (a.clone(), b.clone()));
                if let Some((oa, ob)) = oldest {
                    if let Some(m) = self.recent_bigrams.get_mut(&oa) {
                        if m.remove(&ob).is_some() {
                            self.bigram_count = self.bigram_count.saturating_sub(1);
                        }
                        if m.is_empty() {
                            self.recent_bigrams.remove(&oa);
                        }
                    }
                }
            }
            let inner = if let Some(m) = self.recent_bigrams.get_mut(prev2_str) {
                m
            } else {
                self.recent_bigrams
                    .entry(prev2_str.to_owned())
                    .or_default()
            };
            if let Some((s, c)) = inner.get_mut(last.as_str()) {
                *s = cur_step;
                *c = c.saturating_add(1);
            } else {
                inner.insert(last.clone(), (cur_step, 1));
                self.bigram_count += 1;
            }
        }
    }

    /// Takes back the last observation if it was of `word`, and stands where it stood before it.
    fn take_back(&mut self, word: &str) {
        fn one_less(map: &mut HashMap<String, (u64, u32)>, word: &str) -> u32 {
            let Some((_, count)) = map.get_mut(word) else {
                return 0;
            };
            *count -= 1;
            let left = *count;
            if left == 0 {
                map.remove(word);
            }
            left
        }
        if word.is_empty() || self.last_observed_tail.1 != word {
            return;
        }
        let (prev2, _) = std::mem::take(&mut self.last_observed_tail);
        let prev3 = std::mem::take(&mut self.before_observed_tail);
        let left = one_less(&mut self.recent_unigrams, word);
        if left < SESSION_PATTERN_MIN_COUNT {
            self.repeated_unigrams.remove(word);
        } else {
            self.repeated_unigrams.insert(word.to_owned(), left);
        }
        if let Some(after) = self.recent_bigrams.get_mut(&prev2) {
            let known = after.len();
            one_less(after, word);
            self.bigram_count -= known - after.len();
        }
        let pair = (prev3, prev2);
        if let Some(after) = self.recent_trigrams.get_mut(&pair) {
            let known = after.len();
            one_less(after, word);
            self.trigram_count -= known - after.len();
        }
        self.last_observed_tail = pair;
        self.last_finished = 0;
    }

    #[inline]
    fn unigram_boost(&self, word: &str) -> f32 {
        if self.recent_unigrams.is_empty() || word.len() < 3 || word.chars().count() < 3 {
            return 0.0;
        }
        let Some(&(seen_step, count)) = self.recent_unigrams.get(word) else {
            return 0.0;
        };
        let age = self.step.saturating_sub(seen_step).min(96) as i32;
        let decay = 0.96_f32.powi(age);
        0.045 * decay * (count.min(4) as f32).sqrt()
    }

    /// Zero-allocation bigram recency boost using pre-fetched inner map for `prev_word`.
    #[inline]
    fn bigram_boost_map(
        &self,
        prev_map: Option<&HashMap<String, (u64, u32)>>,
        word: &str,
    ) -> f32 {
        let Some(&(seen_step, count)) = prev_map.and_then(|m| m.get(word)) else {
            return 0.0;
        };
        let age = self.step.saturating_sub(seen_step).min(96) as i32;
        let decay = 0.96_f32.powi(age);
        0.18 * decay * (count.min(4) as f32).sqrt()
    }

    #[inline]
    fn bigrams_after(&self, prev_word: &str) -> Option<&HashMap<String, (u64, u32)>> {
        if prev_word.is_empty() {
            return None;
        }
        self.recent_bigrams.get(prev_word)
    }

    /// Words that followed the last one or two words repeatedly in this session, with how likely
    /// they are to follow again. Lives in memory only.
    fn patterns_after(&self, prev_lower: &[String]) -> Vec<(String, f32)> {
        let Some(last) = prev_lower.last() else {
            return Vec::new();
        };
        let share = |inner: &HashMap<String, (u64, u32)>, doubt: f32| -> Vec<(String, f32)> {
            let total: u32 = inner.values().map(|(_, c)| *c).sum();
            inner
                .iter()
                .filter(|(_, (_, c))| *c >= SESSION_PATTERN_MIN_COUNT)
                .map(|(w, (_, c))| (w.clone(), *c as f32 / (total as f32 + doubt)))
                .collect()
        };
        if let Some(prev2) = prev_lower.len().checked_sub(2).map(|i| &prev_lower[i]) {
            if !self.recent_trigrams.is_empty() {
                if let Some(inner) = self.recent_trigrams.get(&(prev2.clone(), last.clone())) {
                    let known = share(inner, 1.0);
                    if !known.is_empty() {
                        return known;
                    }
                }
            }
        }
        if let Some(inner) = self.recent_bigrams.get(last.as_str()) {
            return share(inner, 2.0);
        }
        Vec::new()
    }

    /// Longer words typed repeatedly in this session that begin with `prefix`, e.g. a project name
    /// no dictionary has, with how likely they are meant again.
    fn repeated_words(&self, prefix: &str) -> Vec<(String, f32)> {
        if self.repeated_unigrams.is_empty() {
            return Vec::new();
        }
        self.repeated_unigrams
            .range::<str, _>((
                std::ops::Bound::Included(prefix),
                std::ops::Bound::Unbounded,
            ))
            .take_while(|(w, _)| w.starts_with(prefix))
            .filter(|(w, _)| w.as_str() != prefix)
            .map(|(w, &c)| (w.clone(), c as f32 / (c as f32 + 5.0)))
            .collect()
    }

    fn clear(&mut self) {
        self.step = 0;
        self.recent_trigrams.clear();
        self.trigram_count = 0;
        self.last_observed_tail = (String::new(), String::new());
        self.before_observed_tail.clear();
        self.last_finished = 0;
        self.recent_unigrams.clear();
        self.repeated_unigrams.clear();
        self.recent_bigrams.clear();
        self.bigram_count = 0;
    }
}

/// Domain weight multiplier comparing an N-gram / ASCII entry's `domain_flags` against `app`.
#[inline]
pub(crate) fn domain_multiplier(domain_flags: u16, app: AppCategory) -> f32 {
    if domain_flags == 0 || domain_flags == DOMAIN_ALL {
        return 1.0;
    }
    let app_flag = domain_flag_for(app);
    if (domain_flags & app_flag) != 0 {
        1.35
    } else {
        0.55
    }
}

/// Zero-copy pre-fetched N-gram context slices and Kneser-Ney backoff weights for up to 3 preceding words.
pub(crate) struct NgramContext<'a> {
    reader: &'a ModelBundleReader,
    pub(crate) w_last: Option<u32>,
    pub(crate) fourgrams: &'a [FourgramEntry],
    pub(crate) gamma4: f32,
    pub(crate) trigrams: &'a [TrigramEntry],
    pub(crate) gamma3: f32,
    pub(crate) bigrams: &'a [BigramEntry],
    pub(crate) gamma2: f32,
    alpha: f32,
    effective_top_order: u8,
    /// Lazily sorted `(next_word, score_q16, domain_flags)` index for O(log B) bigram lookup when `bigrams.len() > 24`.
    bigram_idx: OnceCell<Vec<(u32, u16, u16)>>,
    /// Lazily sorted `(next_word, score_q16, domain_flags)` index for O(log T) trigram lookup when `trigrams.len() > 24`.
    trigram_idx: OnceCell<Vec<(u32, u16, u16)>>,
}

impl<'a> NgramContext<'a> {
    /// Resolves up to the last 3 lowercase preceding words into zero-copy CSR slices and Kneser-Ney backoff weights.
    pub(crate) fn from_prev_lower(
        reader: &'a ModelBundleReader,
        prev_lower: &[String],
        alpha: f32,
    ) -> Self {
        let len = prev_lower.len();
        let w_last = len
            .checked_sub(1)
            .and_then(|i| resolve_context_word_id(reader, &prev_lower[i]));
        let w_prev2 = len
            .checked_sub(2)
            .and_then(|i| resolve_context_word_id(reader, &prev_lower[i]));
        let w_prev3 = len
            .checked_sub(3)
            .and_then(|i| resolve_context_word_id(reader, &prev_lower[i]));

        let (fourgrams, gamma4) = match (w_prev3, w_prev2, w_last) {
            (Some(w1), Some(w2), Some(w3)) => reader.fourgrams_with_backoff(w1, w2, w3),
            _ => (&[][..], 1.0),
        };
        let (trigrams, gamma3) = match (w_prev2, w_last) {
            (Some(w1), Some(w2)) => reader.trigrams_with_backoff(w1, w2),
            _ => (&[][..], 1.0),
        };
        let (bigrams, gamma2) = match w_last {
            Some(w1) => {
                let slice = reader.bigrams(w1);
                let g2 = if slice.is_empty() {
                    1.0
                } else {
                    reader.bigram_backoff(w1)
                };
                (slice, g2)
            }
            None => (&[][..], 1.0),
        };

        let effective_top_order = if !fourgrams.is_empty() {
            4
        } else if !trigrams.is_empty() {
            3
        } else if !bigrams.is_empty() {
            2
        } else {
            1
        };

        Self {
            reader,
            w_last,
            fourgrams,
            gamma4,
            trigrams,
            gamma3,
            bigrams,
            gamma2,
            alpha,
            effective_top_order,
            bigram_idx: OnceCell::new(),
            trigram_idx: OnceCell::new(),
        }
    }

    #[inline]
    fn find_bigram(&self, word_id: u32) -> Option<(u16, u16)> {
        if self.bigrams.len() <= 24 {
            return self
                .bigrams
                .iter()
                .find(|e| e.next_word == word_id)
                .map(|e| (e.score_q16, e.domain_flags));
        }
        let idx = self.bigram_idx.get_or_init(|| {
            let mut v: Vec<(u32, u16, u16)> = self
                .bigrams
                .iter()
                .map(|e| (e.next_word, e.score_q16, e.domain_flags))
                .collect();
            // Stable sort by next_word preserves first (highest score_q16) entry on duplicates.
            v.sort_by_key(|&(w, _, _)| w);
            v.dedup_by_key(|e| e.0);
            v
        });
        idx.binary_search_by_key(&word_id, |&(w, _, _)| w)
            .ok()
            .map(|i| (idx[i].1, idx[i].2))
    }

    #[inline]
    fn find_trigram(&self, word_id: u32) -> Option<(u16, u16)> {
        if self.trigrams.len() <= 24 {
            return self
                .trigrams
                .iter()
                .find(|e| e.next_word == word_id)
                .map(|e| (e.score_q16, e.domain_flags));
        }
        let idx = self.trigram_idx.get_or_init(|| {
            let mut v: Vec<(u32, u16, u16)> = self
                .trigrams
                .iter()
                .map(|e| (e.next_word, e.score_q16, e.domain_flags))
                .collect();
            v.sort_by_key(|&(w, _, _)| w);
            v.dedup_by_key(|e| e.0);
            v
        });
        idx.binary_search_by_key(&word_id, |&(w, _, _)| w)
            .ok()
            .map(|i| (idx[i].1, idx[i].2))
    }

    #[inline]
    pub(crate) fn effective_top_order(&self) -> u8 {
        self.effective_top_order
    }

    /// Computes the order-1 Kneser-Ney + domain-blended unigram probability in `[0.0, 1.0]`.
    #[inline]
    pub(crate) fn kn_unigram_prob(
        &self,
        word_id: u32,
        meta: LexiconMeta,
        app: AppCategory,
    ) -> f32 {
        if self.reader.ngram_version() >= 2 {
            let dom_p = decode_ppm_q10(meta.score_for(app));
            let gen_p = decode_ppm_q10(meta.general_ppm);
            let cont_p = self.reader.unigram_kn_prob(word_id);
            if dom_p > 0.0 {
                0.50 * dom_p + 0.35 * cont_p + 0.15 * gen_p
            } else {
                0.55 * gen_p + 0.45 * cont_p
            }
        } else {
            let dom_w = q10_lex_weight(meta.score_for(app));
            let gen_w = q10_lex_weight(meta.general_ppm);
            if dom_w > 0.0 {
                0.80 * dom_w + 0.20 * gen_w
            } else {
                0.75 * gen_w
            }
        }
    }

    #[inline]
    fn ngram_prob(&self, score_q16: u16) -> f32 {
        if self.reader.ngram_version() >= 2 {
            decode_prob_q16(score_q16)
        } else {
            q16_prob_weight(score_q16)
        }
    }

    /// Computes full 4-level interpolated Modified Kneser-Ney probability `(kn_prob, highest_matched_order)`.
    pub(crate) fn kn_prob_and_order(
        &self,
        candidate_word_id: u32,
        p1: f32,
        app: AppCategory,
    ) -> (f32, u8) {
        let mut highest_order = 1u8;
        let is_v2 = self.reader.ngram_version() >= 2;

        let p2 = if !self.bigrams.is_empty() {
            let a2 = self
                .find_bigram(candidate_word_id)
                .map(|(q16, flags)| {
                    highest_order = 2;
                    self.ngram_prob(q16) * domain_multiplier(flags, app)
                })
                .unwrap_or(0.0);
            let g2 = if is_v2 {
                self.gamma2.clamp(0.05, 0.95)
            } else {
                self.gamma2.clamp(0.12, 0.78) * self.alpha
            };
            a2 + g2 * p1
        } else {
            p1
        };

        let p3 = if !self.trigrams.is_empty() {
            let a3 = self
                .find_trigram(candidate_word_id)
                .map(|(q16, flags)| {
                    highest_order = 3;
                    self.ngram_prob(q16) * domain_multiplier(flags, app)
                })
                .unwrap_or(0.0);
            let g3 = if is_v2 {
                self.gamma3.clamp(0.05, 0.95)
            } else {
                self.gamma3.clamp(0.15, 0.78) * (0.5 + 0.5 * self.alpha)
            };
            a3 + g3 * p2
        } else {
            p2
        };

        let p4 = if !self.fourgrams.is_empty() {
            let a4 = self
                .fourgrams
                .iter()
                .find(|e| e.next_word == candidate_word_id)
                .map(|e| {
                    highest_order = 4;
                    self.ngram_prob(e.score_q16) * domain_multiplier(e.domain_flags, app)
                })
                .unwrap_or(0.0);
            let g4 = if is_v2 {
                self.gamma4.clamp(0.05, 0.95)
            } else {
                self.gamma4.clamp(0.15, 0.78) * (0.5 + 0.5 * self.alpha)
            };
            a4 + g4 * p3
        } else {
            p3
        };

        (p4, highest_order)
    }

    /// Computes interpolated Modified Kneser-Ney score for `candidate_word_id` when present in
    /// 4-gram, 3-gram, or 2-gram slices, returning `Some((score, highest_matched_order))`.
    pub(crate) fn score_candidate(
        &self,
        candidate_word_id: u32,
        app: AppCategory,
    ) -> Option<(f32, u8)> {
        let is_v2 = self.reader.ngram_version() >= 2;
        let a4 = self
            .fourgrams
            .iter()
            .find(|e| e.next_word == candidate_word_id)
            .map(|e| self.ngram_prob(e.score_q16) * domain_multiplier(e.domain_flags, app));
        let a3 = self
            .find_trigram(candidate_word_id)
            .map(|(q16, flags)| self.ngram_prob(q16) * domain_multiplier(flags, app));
        let a2 = self
            .find_bigram(candidate_word_id)
            .map(|(q16, flags)| self.ngram_prob(q16) * domain_multiplier(flags, app));

        if a4.is_none() && a3.is_none() && a2.is_none() {
            return None;
        }

        let w3 = if !self.fourgrams.is_empty() {
            if is_v2 {
                self.gamma4.clamp(0.05, 0.95)
            } else {
                self.gamma4.clamp(0.15, 0.78) * (0.5 + 0.5 * self.alpha)
            }
        } else {
            1.0
        };
        let w2 = w3
            * if !self.trigrams.is_empty() {
                if is_v2 {
                    self.gamma3.clamp(0.05, 0.95)
                } else {
                    self.gamma3.clamp(0.15, 0.78) * (0.5 + 0.5 * self.alpha)
                }
            } else {
                1.0
            };

        let interpolated = a4.unwrap_or(0.0) + w3 * a3.unwrap_or(0.0) + w2 * a2.unwrap_or(0.0);
        let highest = if a4.is_some() {
            4
        } else if a3.is_some() {
            3
        } else {
            2
        };
        Some((interpolated, highest))
    }

    #[inline]
    pub(crate) fn unigram_backoff_factor(&self) -> f32 {
        let is_v2 = self.reader.ngram_version() >= 2;
        let mut f = 1.0f32;
        if !self.fourgrams.is_empty() {
            f *= if is_v2 {
                self.gamma4.clamp(0.05, 0.95)
            } else {
                self.gamma4.clamp(0.15, 0.78) * self.alpha
            };
        }
        if !self.trigrams.is_empty() {
            f *= if is_v2 {
                self.gamma3.clamp(0.05, 0.95)
            } else {
                self.gamma3.clamp(0.15, 0.78) * self.alpha
            };
        }
        if !self.bigrams.is_empty() {
            f *= if is_v2 {
                self.gamma2.clamp(0.05, 0.95)
            } else {
                self.gamma2.clamp(0.12, 0.78) * self.alpha
            };
        }
        f
    }
}

/// Core Tier-1 Turkish autocomplete engine.
pub struct TurkishNlpEngine {
    reader: ModelBundleReader,
    config: NlpConfig,
    session_cache: Mutex<SessionRecencyCache>,
}

impl TurkishNlpEngine {
    /// Opens a binary model bundle directory (`tr_lexicon.fst`, `tr_ascii.fst`,
    /// `tr_ascii_targets.bin`, `tr_ngram.bin`) via zero-copy `memmap2`.
    pub fn open(model_dir: &Path) -> Result<Self, CoreError> {
        Self::open_with_config(model_dir, NlpConfig::default())
    }

    /// Opens a model bundle directory with custom [`NlpConfig`].
    pub fn open_with_config(model_dir: &Path, config: NlpConfig) -> Result<Self, CoreError> {
        if !(0.0..=1.0).contains(&config.stupid_backoff_alpha) {
            return Err(NlpError::InvalidConfig(
                "stupid_backoff_alpha must be within [0.0, 1.0]".into(),
            )
            .into());
        }
        let reader = ModelBundleReader::open(model_dir).map_err(NlpError::ModelLoad)?;
        debug!(
            vocab_size = reader.vocab_size(),
            dir = %model_dir.display(),
            "opened TurkishNlpEngine model bundle"
        );
        Ok(Self {
            reader,
            config,
            session_cache: Mutex::new(SessionRecencyCache::default()),
        })
    }

    /// Constructs an engine from an already-opened [`ModelBundleReader`].
    pub fn from_reader(reader: ModelBundleReader) -> Self {
        Self::from_reader_with_config(reader, NlpConfig::default())
    }

    /// Constructs an engine from an already-opened [`ModelBundleReader`] and custom [`NlpConfig`].
    pub fn from_reader_with_config(reader: ModelBundleReader, config: NlpConfig) -> Self {
        Self {
            reader,
            config,
            session_cache: Mutex::new(SessionRecencyCache::default()),
        }
    }

    /// Returns a read-only reference to the underlying zero-copy [`ModelBundleReader`].
    #[inline]
    pub fn reader(&self) -> &ModelBundleReader {
        &self.reader
    }

    /// Returns a reference to the active [`NlpConfig`].
    #[inline]
    pub fn config(&self) -> &NlpConfig {
        &self.config
    }

    /// Returns the top-ranked autocomplete suggestion, incorporating optional [`StyleProfileStore`].
    pub fn suggest_with_style(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        style: Option<&dyn StyleProfileStore>,
    ) -> Option<Suggestion> {
        self.suggest_candidates_with_style(state, app, deasciify_enabled, style, 1)
            .into_iter()
            .next()
    }

    /// Returns up to `limit` ranked suggestions, incorporating optional [`StyleProfileStore`].
    pub fn suggest_candidates_with_style(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
    ) -> Vec<Suggestion> {
        if limit == 0 || state.is_desynced() {
            return Vec::new();
        }

        if state.is_at_word_boundary() {
            self.suggest_next_word_inner(state, app, style, limit, true, None)
        } else {
            self.suggest_mid_word(state, app, deasciify_enabled, style, limit, true, None)
        }
    }

    /// Runs the exact same decision path as [`Self::suggest_candidates_with_style`], returning
    /// both the emitted suggestions and a structured [`SuggestDiagnostic`] explaining candidates
    /// and why the engine stayed silent (if it did).
    pub fn diagnose_with_style(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
    ) -> (Vec<Suggestion>, SuggestDiagnostic) {
        let mut diag = SuggestDiagnostic::default();
        if limit == 0 || state.is_desynced() {
            diag.reason = SilenceReason::NoCandidates;
            return (Vec::new(), diag);
        }
        let out = if state.is_at_word_boundary() {
            self.suggest_next_word_inner(state, app, style, limit, true, Some(&mut diag))
        } else {
            self.suggest_mid_word(
                state,
                app,
                deasciify_enabled,
                style,
                limit,
                true,
                Some(&mut diag),
            )
        };
        if !out.is_empty() {
            diag.reason = SilenceReason::Shown;
        }
        (out, diag)
    }

    /// Returns up to `limit` ways to finish the word being typed, with their probability as
    /// confidence and without deciding whether they are good enough to show.
    pub fn word_ends_top_k(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
    ) -> Vec<Suggestion> {
        if limit == 0 || state.is_desynced() {
            return Vec::new();
        }
        self.suggest_mid_word(state, app, deasciify_enabled, style, limit, false, None)
    }

    /// Mode A — Mid-word prefix completion, context-conditioned N-gram prefix ranking,
    /// apostrophe morphology, consonant-softening inflection completion, session recency boost,
    /// contextual deasciification, and calibrated Bayes posterior confidence gating.
    #[allow(clippy::too_many_arguments)]
    fn suggest_mid_word(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
        apply_gating: bool,
        mut diag: Option<&mut SuggestDiagnostic>,
    ) -> Vec<Suggestion> {
        let typed_raw = state.current_word();
        if typed_raw.is_empty() {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::ShortPrefix;
            }
            return Vec::new();
        }

        let typed_norm = normalize_apostrophes_cow(typed_raw);
        let lower_prefix = tr_to_lowercase(&typed_norm);
        let ends_with_apostrophe = lower_prefix.ends_with('\'');
        let prefix_char_count = lower_prefix.chars().count();

        // Gate: require >= min_prefix_chars (default 2) unless trailing apostrophe (`pr'`, `a'`).
        if ends_with_apostrophe {
            let stem = lower_prefix.trim_end_matches('\'');
            if stem.is_empty() || !stem.chars().any(char::is_alphanumeric) {
                if let Some(d) = diag.as_deref_mut() {
                    d.reason = SilenceReason::ShortPrefix;
                }
                return Vec::new();
            }
        } else if prefix_char_count < self.config.min_prefix_chars {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::ShortPrefix;
            }
            return Vec::new();
        }

        let mut min_gain_filtered = false;
        let mut deasciify_blocked = false;

        let prev_lower = state.previous_words_in_sentence_lower(3);
        let mut cache_guard = self.session_cache.lock().ok();
        if let Some(cache) = cache_guard.as_deref_mut() {
            cache.observe_finished(state.finished_text());
        }
        let cache_ref = cache_guard.as_deref();
        let last_word_str = prev_lower.last().map(String::as_str).unwrap_or("");
        let prev_bi_map = cache_ref.and_then(|c| c.bigrams_after(last_word_str));

        let ctx = NgramContext::from_prev_lower(
            &self.reader,
            &prev_lower,
            self.config.stupid_backoff_alpha,
        );
        let has_context = ctx.effective_top_order() >= 2;
        let unigram_backoff = if has_context {
            ctx.unigram_backoff_factor()
        } else {
            1.0
        };

        let required_append_gain = if ends_with_apostrophe {
            1
        } else {
            self.config.min_completion_gain
        };

        let ascii_key = ascii_fold_tr(&lower_prefix);
        let is_pure_ascii = ascii_key == lower_prefix;

        // Deduplicated candidate map: candidate_lower -> ScoredMidWordCandidate
        let mut pool: HashMap<String, ScoredMidWordCandidate> = HashMap::with_capacity(64);
        // Probability mass of valid lexicon words skipped solely for `< min_completion_gain`
        // (e.g. `ankara` on `ankar`, `türkiye` on `türkiy`). Retaining their mass in the Bayes
        // denominator prevents rarer inflections (`ankara'da`, `türkiye'nin`) from being
        // artificially inflated to high posterior probabilities.
        let mut skipped_gain_mass = 0.0f32;
        let mut skipped_gain_words: Vec<String> = Vec::new();
        let has_apostrophe_in_prefix = lower_prefix.contains('\'');
        const UNCONTEXTUALIZED_APOS_DAMP: f32 = 0.55;

        let exact_meta = if !ends_with_apostrophe {
            self.reader.lookup_lexicon(&lower_prefix)
        } else {
            None
        };
        // Only treat `lower_prefix + vowel_rest` as an invalid unmutated inflection when
        // `lower_prefix` is itself a complete dictionary stem AND a mutated counterpart
        // (`mutated_stem + rest`) exists in the lexicon. Incomplete prefixes ending in `p/ç/t/k`
        // (`teşekk`, `üniversit`, `başbak`, `matemat`) must NOT have their vowel continuations
        // (`teşekkür`, `üniversite`, `başbakan`, `matematik`) blocked.
        let mutated_stems_for_filter: Vec<String> = if exact_meta.is_some() {
            mutated_stem_variants(&lower_prefix)
        } else {
            Vec::new()
        };
        let is_invalid_unmutated = |word: &str| -> bool {
            if mutated_stems_for_filter.is_empty() {
                return false;
            }
            let Some(rest) = word.strip_prefix(lower_prefix.as_str()) else {
                return false;
            };
            if !rest.chars().next().is_some_and(is_turkish_vowel) {
                return false;
            }
            mutated_stems_for_filter.iter().any(|ms| {
                let mut mutated_word = String::with_capacity(ms.len() + rest.len());
                mutated_word.push_str(ms);
                mutated_word.push_str(rest);
                self.reader.lookup_lexicon(&mutated_word).is_some()
            })
        };

        // 0. Context-conditioned N-gram prefix injection: scan all active 4-gram, 3-gram, and
        // 2-gram continuations first so high-probability contextual completions are never missed
        // on 2-3 char prefixes even when >512 lexicon words share the prefix.
        if !ends_with_apostrophe {
            let iter_wids = ctx
                .fourgrams
                .iter()
                .map(|e| e.next_word)
                .chain(ctx.trigrams.iter().map(|e| e.next_word))
                .chain(ctx.bigrams.iter().map(|e| e.next_word));

            for wid in iter_wids {
                let Some(word) = self.reader.word(wid) else {
                    continue;
                };
                if word == lower_prefix {
                    continue;
                }
                let direct_match = word.starts_with(lower_prefix.as_str());
                let ascii_match = !direct_match
                    && deasciify_enabled
                    && is_pure_ascii
                    && ascii_folded_starts_with(word, &ascii_key)
                    && preserves_explicit_turkish_diacritics(&lower_prefix, word);

                if !direct_match && !ascii_match {
                    continue;
                }
                if pool.contains_key(word) {
                    continue;
                }
                if direct_match && is_invalid_unmutated(word) {
                    continue;
                }

                let Some(meta) = self.reader.lookup_lexicon(word) else {
                    continue;
                };
                let (mut score, mut source, matched_order) = self.score_lexicon_candidate_kn(
                    word,
                    meta,
                    &ctx,
                    has_context,
                    unigram_backoff,
                    app,
                    &prev_lower,
                    cache_ref,
                    prev_bi_map,
                    style,
                );

                let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, word);
                let (backspaces, replacement) = minimal_diff_slices(typed_raw, &cased);
                if backspaces == 0 && replacement.chars().count() < required_append_gain {
                    min_gain_filtered = true;
                    if !skipped_gain_words.iter().any(|w| w == word) {
                        skipped_gain_words.push(word.to_owned());
                        skipped_gain_mass += score;
                    }
                    continue;
                }
                if ascii_match {
                    let wlen = word.chars().count();
                    let min_len = if backspaces > 0 {
                        prefix_char_count
                    } else {
                        prefix_char_count + required_append_gain
                    };
                    if wlen < min_len {
                        min_gain_filtered = true;
                        continue;
                    }
                }
                if ascii_match {
                    score *= 0.95;
                    source = SuggestionSource::Deasciifier;
                }
                // Without contextual N-gram support, prefer bare stems over ungrounded apostrophe
                // case suffixes (`ankara` vs `ankara'da`, `türkiye` vs `türkiye'nin`).
                if !has_apostrophe_in_prefix && matched_order == 1 {
                    if let Some((stem, _)) = word.split_once('\'') {
                        if !stem.is_empty() && self.reader.lookup_lexicon(stem).is_some() {
                            score *= UNCONTEXTUALIZED_APOS_DAMP;
                        }
                    }
                }

                upsert_mid_word(
                    &mut pool,
                    word.to_owned(),
                    ScoredMidWordCandidate {
                        word_id: Some(meta.word_id),
                        cased_target: cased,
                        score,
                        confidence: 0.0,
                        matched_order,
                        source,
                        is_tech_synthetic: meta.is_tech_synthetic(),
                    },
                );
            }
        }

        // 1. Direct FST prefix search (`fst::automaton::Str::new(prefix).starts_with()`).
        let (fst_hits, tail_unigram_mass) = fst_prefix_search_top_k_with_mass(
            &self.reader,
            &lower_prefix,
            app,
            self.config.prefix_candidate_pool,
            self.config.prefix_max_scan,
        );

        let mut exact_prefix_mass = 0.0f32;
        if let Some(exact_meta) = exact_meta {
            let (exact_score, _, _) = self.score_lexicon_candidate_kn(
                &lower_prefix,
                exact_meta,
                &ctx,
                has_context,
                unigram_backoff,
                app,
                &prev_lower,
                cache_ref,
                prev_bi_map,
                style,
            );
            exact_prefix_mass = exact_score;
        }

        for (word, meta) in fst_hits {
            if word == lower_prefix {
                continue;
            }
            // Enforce Turkish phonology contract: never suggest invalid unsoftened/un-dropped
            // vowel suffixes like `kitapı` or `ağaçı` or `burunu`.
            if is_invalid_unmutated(&word) {
                continue;
            }

            let (mut score, source, matched_order) = self.score_lexicon_candidate_kn(
                &word,
                meta,
                &ctx,
                has_context,
                unigram_backoff,
                app,
                &prev_lower,
                cache_ref,
                prev_bi_map,
                style,
            );

            let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &word);
            let (backspaces, replacement) = minimal_diff_slices(typed_raw, &cased);
            if backspaces == 0 && replacement.chars().count() < required_append_gain {
                min_gain_filtered = true;
                if !skipped_gain_words.iter().any(|w| w == &word) {
                    skipped_gain_words.push(word);
                    skipped_gain_mass += score;
                }
                continue;
            }
            if !has_apostrophe_in_prefix && matched_order == 1 {
                if let Some((stem, _)) = word.split_once('\'') {
                    if !stem.is_empty() && self.reader.lookup_lexicon(stem).is_some() {
                        score *= UNCONTEXTUALIZED_APOS_DAMP;
                    }
                }
            }

            upsert_mid_word(
                &mut pool,
                word,
                ScoredMidWordCandidate {
                    word_id: Some(meta.word_id),
                    cased_target: cased,
                    score,
                    confidence: 0.0,
                    matched_order,
                    source,
                    is_tech_synthetic: meta.is_tech_synthetic(),
                },
            );
        }

        // 2. Morphological apostrophe suffix generation when `typed` ends with `'`
        //    (e.g. `Docker'`, `PR'`, `İstanbul'`). Avoid blind synthetic guesses once the user
        //    has already started typing an inflection after `'`.
        if let Some((stem_lower, partial_suffix)) = lower_prefix.split_once('\'') {
            if !stem_lower.is_empty() && partial_suffix.is_empty() {
                let suffixes = generate_apostrophe_suffixes(stem_lower);
                let is_known_tech = tech_phonetic_profile(stem_lower).is_some();
                let is_v2 = self.reader.ngram_version() >= 2;
                for (rank_idx, suffix) in suffixes.into_iter().enumerate() {
                    if suffix.is_empty() {
                        continue;
                    }
                    let full_word = format!("{stem_lower}'{suffix}");
                    if pool.contains_key(&full_word) {
                        continue;
                    }
                    let lex_meta = self.reader.lookup_lexicon(&full_word);
                    if lex_meta.is_none() && !is_known_tech {
                        continue;
                    }

                    let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &full_word);
                    let (backspaces, replacement) = minimal_diff_slices(typed_raw, &cased);
                    if backspaces == 0 && replacement.is_empty() {
                        continue;
                    }

                    let (score, wid_opt, matched_order, is_tech_syn) = if let Some(meta) = lex_meta
                    {
                        let (s, _, ord) = self.score_lexicon_candidate_kn(
                            &full_word,
                            meta,
                            &ctx,
                            has_context,
                            unigram_backoff,
                            app,
                            &prev_lower,
                            cache_ref,
                            prev_bi_map,
                            style,
                        );
                        (s, Some(meta.word_id), ord, meta.is_tech_synthetic())
                    } else {
                        let scale = if is_v2 { 0.10 } else { 1.0 };
                        let base = (0.58 - (rank_idx as f32) * 0.06).max(0.20) * scale;
                        let tech_bonus = if is_known_tech && app == AppCategory::Tech {
                            0.18 * scale
                        } else if is_known_tech {
                            0.08 * scale
                        } else {
                            0.0
                        };
                        let style_boost = style
                            .map(|s| s.score_boost(app, &prev_lower, &full_word))
                            .unwrap_or(0.0);
                        let combined = if is_v2 {
                            apply_v2_style_boost(base + tech_bonus, style_boost, 0.25 * scale)
                        } else {
                            (base + tech_bonus + 0.25 * style_boost * scale).max(0.0)
                        };
                        (combined, None, 1, false)
                    };

                    upsert_mid_word(
                        &mut pool,
                        full_word,
                        ScoredMidWordCandidate {
                            word_id: wid_opt,
                            cased_target: cased,
                            score,
                            confidence: 0.0,
                            matched_order,
                            source: SuggestionSource::Morphology,
                            is_tech_synthetic: is_tech_syn,
                        },
                    );
                }
            }
        }

        // 3. Consonant-softening & vowel-drop inflected completions (`kitap` -> `kitabı`,
        // `ağaç` -> `ağacı`, `burun` -> `burnu`). Always produces `ReplaceCurrentWord` because
        // `minimal_diff_slices` yields `backspaces >= 1`.
        if !ends_with_apostrophe && !lower_prefix.contains('\'') {
            for mutated_stem in mutated_stem_variants(&lower_prefix) {
                let mutated_hits =
                    fst_prefix_search_top_k(&self.reader, &mutated_stem, app, 16, 64);
                for (word, meta) in mutated_hits {
                    let Some(rest) = word.strip_prefix(&mutated_stem) else {
                        continue;
                    };
                    if !rest.chars().next().is_some_and(is_turkish_vowel) {
                        continue;
                    }

                    let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &word);
                    let (backspaces, _) = minimal_diff_slices(typed_raw, &cased);
                    if backspaces == 0 {
                        // Safety invariant: mutated stem must never emit AppendSuffix.
                        continue;
                    }

                    let (score, _, matched_order) = self.score_lexicon_candidate_kn(
                        &word,
                        meta,
                        &ctx,
                        has_context,
                        unigram_backoff,
                        app,
                        &prev_lower,
                        cache_ref,
                        prev_bi_map,
                        style,
                    );

                    upsert_mid_word(
                        &mut pool,
                        word,
                        ScoredMidWordCandidate {
                            word_id: Some(meta.word_id),
                            cased_target: cased,
                            score,
                            confidence: 0.0,
                            matched_order,
                            source: SuggestionSource::Morphology,
                            is_tech_synthetic: meta.is_tech_synthetic(),
                        },
                    );
                }
            }
        }

        // 4. Contextual Deasciifier (both exact-length restoration and ASCII-prefix completion
        // evaluated on the same unified Kneser-Ney probability scale), reusing `&ctx`!
        let mut exact_deasc_pair_conf: f32 = 0.0;
        if deasciify_enabled && !ends_with_apostrophe {
            let deasciify_ranked = rank_deasciify_candidates_with_context(
                &self.reader,
                &lower_prefix,
                &ascii_key,
                &prev_lower,
                &ctx,
                app,
                style,
                self.config.stupid_backoff_alpha,
            );

            if let Some(top) = deasciify_ranked.first() {
                if top.word != lower_prefix {
                    if top.confidence >= self.config.tau_deasciify
                        && preserves_explicit_turkish_diacritics(&lower_prefix, &top.word)
                    {
                        let beats_typed = deasciify_ranked
                            .iter()
                            .find(|c| c.word == lower_prefix)
                            .is_none_or(|typed_cand| top.score > typed_cand.score * 1.12);

                        if beats_typed {
                            let cased =
                                preserve_turkish_case_apostrophe_aware(&typed_norm, &top.word);
                            let (backspaces, _) = minimal_diff_slices(typed_raw, &cased);
                            if backspaces > 0 {
                                let (unified_score, matched_order, is_tech_syn) =
                                    if let Some(meta) = self.reader.lookup_lexicon(&top.word) {
                                        let (s, _, ord) = self.score_lexicon_candidate_kn(
                                            &top.word,
                                            meta,
                                            &ctx,
                                            has_context,
                                            unigram_backoff,
                                            app,
                                            &prev_lower,
                                            cache_ref,
                                            prev_bi_map,
                                            style,
                                        );
                                        (s, ord.max(top.matched_ngram_order), meta.is_tech_synthetic())
                                    } else {
                                        (top.score, top.matched_ngram_order, false)
                                    };

                                // If the exact-length deasciification beats `lower_prefix`, discount
                                // `exact_prefix_mass` so the deasciified form isn't suppressed by an
                                // unaccented typo entry in the lexicon.
                                if top.matched_ngram_order >= 2 || exact_prefix_mass < unified_score {
                                    exact_prefix_mass *= 0.15;
                                }

                                exact_deasc_pair_conf = top.confidence;
                                upsert_mid_word(
                                    &mut pool,
                                    top.word.clone(),
                                    ScoredMidWordCandidate {
                                        word_id: Some(top.word_id),
                                        cased_target: cased,
                                        score: unified_score,
                                        confidence: top.confidence,
                                        matched_order,
                                        source: SuggestionSource::Deasciifier,
                                        is_tech_synthetic: is_tech_syn,
                                    },
                                );
                            }
                        } else {
                            deasciify_blocked = true;
                        }
                    } else {
                        deasciify_blocked = true;
                    }
                }
            }

            // Always probe `tr_ascii.fst` by prefix using O(|prefix|) range seek when the user
            // typed >= 3 pure-ASCII characters. Scan up to 64 entries and retain the top 16 by
            // O(1) Kneser-Ney unigram probability (zero extra FST lookups!) so common stems
            // (`çalışma`, `çalışmak`, `çalışıyor`) are not hidden behind alphabetical entries.
            if is_pure_ascii && prefix_char_count >= 3 {
                let prefix_bytes = ascii_key.as_bytes();
                let mut stream = self.reader.ascii_fst().range().ge(prefix_bytes).into_stream();
                let mut scanned = 0usize;
                let mut top_ascii: Vec<(f32, u32)> = Vec::with_capacity(16);
                while let Some((key_bytes, raw_ref)) = stream.next() {
                    if !key_bytes.starts_with(prefix_bytes) || scanned >= 64 {
                        break;
                    }
                    if let Ok(matched_ascii) = std::str::from_utf8(key_bytes) {
                        scanned += 1;
                        if matched_ascii == ascii_key {
                            continue;
                        }
                        if matched_ascii.len() < prefix_char_count + 1 {
                            min_gain_filtered = true;
                            continue;
                        }
                        for entry in self.reader.deasciify_raw_from_ref(raw_ref).iter().take(2) {
                            let rank_score = self.reader.unigram_kn_prob(entry.word_id);
                            if top_ascii.len() < 16 {
                                top_ascii.push((rank_score, entry.word_id));
                            } else if let Some((min_i, &(min_s, _))) = top_ascii
                                .iter()
                                .enumerate()
                                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
                            {
                                if rank_score > min_s {
                                    top_ascii[min_i] = (rank_score, entry.word_id);
                                }
                            }
                        }
                    }
                }
                top_ascii.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                for (_, word_id) in top_ascii {
                    let Some(cand_word) = self.reader.word(word_id) else {
                        continue;
                    };
                    if pool.contains_key(cand_word)
                        || !preserves_explicit_turkish_diacritics(&lower_prefix, cand_word)
                    {
                        continue;
                    }
                    if let Some(meta) = self.reader.lookup_lexicon(cand_word) {
                        let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, cand_word);
                        let (backspaces, replacement) = minimal_diff_slices(typed_raw, &cased);
                        if backspaces == 0 && replacement.chars().count() < required_append_gain {
                            min_gain_filtered = true;
                            continue;
                        }
                        let (score, _, matched_order) = self.score_lexicon_candidate_kn(
                            cand_word,
                            meta,
                            &ctx,
                            has_context,
                            unigram_backoff,
                            app,
                            &prev_lower,
                            cache_ref,
                            prev_bi_map,
                            style,
                        );
                        let discounted = score * 0.94;
                        upsert_mid_word(
                            &mut pool,
                            cand_word.to_owned(),
                            ScoredMidWordCandidate {
                                word_id: Some(meta.word_id),
                                cased_target: cased,
                                score: discounted,
                                confidence: 0.0,
                                matched_order,
                                source: SuggestionSource::Deasciifier,
                                is_tech_synthetic: meta.is_tech_synthetic(),
                            },
                        );
                    }
                }
            }
        }

        // What the user has typed repeatedly in this session, e.g. a name no dictionary has.
        let mut repeated = Vec::new();
        if !ends_with_apostrophe && prefix_char_count >= 3 {
            if let Some(cache) = cache_ref {
                repeated = cache.repeated_words(&lower_prefix);
                repeated.retain(|(w, _)| {
                    w.chars().count() >= prefix_char_count + required_append_gain
                });
            }
        }
        drop(cache_guard);

        if pool.is_empty() && repeated.is_empty() {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = if deasciify_blocked {
                    SilenceReason::DeasciifyRule
                } else if min_gain_filtered {
                    SilenceReason::MinGainFiltered
                } else {
                    SilenceReason::NoCandidates
                };
            }
            return Vec::new();
        }

        // Agglutinative Turkish prefix-chain adjustment: move `pool` into a Vec once and avoid
        // redundant cloning and double `ascii_fold_tr`.
        let mut items: Vec<(String, ScoredMidWordCandidate)> = pool.into_iter().collect();
        if !ends_with_apostrophe && !lower_prefix.contains('\'') && items.len() > 1 {
            let meta_info: Vec<(String, f32, u8, bool)> = items
                .iter()
                .map(|(k, v)| {
                    let fold = if is_pure_ascii {
                        ascii_fold_tr(k)
                    } else {
                        String::new()
                    };
                    (fold, v.score, v.matched_order, k.contains('\''))
                })
                .collect();
            for i in 0..items.len() {
                // Never penalize apostrophe forms or exact-length deasciifier restorations
                // (`değil`, `şimdi`, `öğrenci`, `düşün`, `söyle`) for having longer inflections.
                let is_exact_len_deasc = items[i].1.source == SuggestionSource::Deasciifier
                    && items[i].0.chars().count() == prefix_char_count;
                if meta_info[i].3 || is_exact_len_deasc {
                    continue;
                }
                let word_len = items[i].0.len();
                let word_str = items[i].0.as_str();
                let word_fold = meta_info[i].0.as_str();
                let mut proper_ext_mass = 0.0f32;
                let mut max_ext_order = 1u8;
                for j in 0..items.len() {
                    if i == j || meta_info[j].3 || items[j].0.len() <= word_len {
                        continue;
                    }
                    if items[j].0.starts_with(word_str)
                        || (is_pure_ascii && meta_info[j].0.starts_with(word_fold))
                    {
                        proper_ext_mass += meta_info[j].1;
                        max_ext_order = max_ext_order.max(meta_info[j].2);
                    }
                }
                let cand = &mut items[i].1;
                if proper_ext_mass > cand.score * 0.18
                    && max_ext_order.saturating_add(1) >= cand.matched_order
                {
                    let ratio = cand.score / (cand.score + proper_ext_mass);
                    cand.score *= ratio;
                }
            }
        }

        // Compute calibrated Bayes posterior probability across the prefix subtree:
        let pool_mass: f32 = items.iter().map(|(_, c)| c.score).sum();
        let has_contextual_mutation = items
            .iter()
            .any(|(_, c)| c.source == SuggestionSource::Morphology && c.matched_order >= 2);
        let effective_exact_mass = if ends_with_apostrophe {
            0.0
        } else if has_contextual_mutation {
            exact_prefix_mass * 0.15
        } else {
            exact_prefix_mass
        };
        let tail_scale = if self.reader.ngram_version() >= 2 {
            if has_context {
                unigram_backoff
            } else {
                1.0
            }
        } else if has_context {
            0.65 * unigram_backoff + 0.35
        } else {
            1.0
        };
        let effective_tail_mass = if ends_with_apostrophe {
            0.0
        } else {
            tail_unigram_mass * tail_scale
        };
        // Only switch OOV mass to the higher static-ngram scale when an actual static 2/3/4-gram
        // matched; session-recency (`recency_bi`) bumps `matched_order` to 2 on unigram-backoff
        // scores (~1e-4), where jumping `oov_mass` ~160x to 0.0008 silences previously valid words.
        let has_ngram_match = items.iter().any(|(_, c)| {
            c.matched_order >= 2
                && (c.source == SuggestionSource::Ngram
                    || c.word_id
                        .is_some_and(|wid| ctx.score_candidate(wid, app).is_some()))
        });
        let is_numeric_apostrophe = ends_with_apostrophe
            && !lower_prefix
                .trim_end_matches('\'')
                .chars()
                .any(char::is_alphabetic);
        let oov_mass = if ends_with_apostrophe && !is_numeric_apostrophe {
            0.0
        } else if self.reader.ngram_version() >= 2 {
            if has_ngram_match {
                match prefix_char_count {
                    0..=2 => 0.006,
                    3 => 0.003,
                    4 => 0.0015,
                    _ => 0.0008,
                }
            } else {
                let base_oov = match prefix_char_count {
                    0..=2 => 0.00015,
                    3 => 0.00004,
                    4 => 0.000015,
                    _ => 0.000005,
                };
                base_oov * tail_scale
            }
        } else {
            0.0
        };
        let total_subtree_mass = (pool_mass
            + effective_exact_mass
            + skipped_gain_mass
            + effective_tail_mass
            + oov_mass)
            .max(1e-7);

        for (_, cand) in &mut items {
            let posterior = (cand.score / total_subtree_mass).clamp(0.0, 1.0);
            if ends_with_apostrophe && !is_numeric_apostrophe {
                cand.confidence = cand.score.max(posterior).clamp(0.0, 1.0);
            } else {
                cand.confidence = posterior;
            }
        }

        for (word, prob) in repeated {
            if let Some((_, entry)) = items.iter_mut().find(|(w, _)| *w == word) {
                if prob > entry.confidence {
                    entry.confidence = prob;
                    entry.score = entry.score.max(total_subtree_mass * prob / (1.0 - prob));
                }
            } else {
                let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &word);
                let score = total_subtree_mass * prob / (1.0 - prob);
                items.push((
                    word,
                    ScoredMidWordCandidate {
                        word_id: None,
                        cased_target: cased,
                        score,
                        confidence: prob,
                        matched_order: 2,
                        source: SuggestionSource::StyleProfile,
                        is_tech_synthetic: false,
                    },
                ));
            }
        }

        // Hoist `is_known_tech` out of the filter loop.
        let is_known_tech_stem = ends_with_apostrophe
            && !is_numeric_apostrophe
            && tech_phonetic_profile(lower_prefix.trim_end_matches('\'')).is_some();

        let min_req_for = |w: &str, c: &ScoredMidWordCandidate| -> (f32, bool) {
            if ends_with_apostrophe {
                if is_numeric_apostrophe {
                    return (0.65, false);
                }
                if is_known_tech_stem
                    && (matches!(app, AppCategory::Tech) || c.is_tech_synthetic)
                {
                    return (0.05, false);
                }
                return (if c.matched_order >= 2 { 0.55 } else { 0.70 }, false);
            }
            let exact_len_deasc =
                c.source == SuggestionSource::Deasciifier && w.chars().count() == prefix_char_count;
            let req = if exact_len_deasc {
                if prefix_char_count <= 2 {
                    0.82
                } else if exact_deasc_pair_conf >= 0.85 && prefix_char_count >= 6 {
                    // Unambiguous non-ASCII Turkish word (`ogrenci` -> `öğrenci`, `tesekkur` ->
                    // `teşekkür`) where pairwise deasciification certainty is >= 85%, whose
                    // subtree share is diluted only by inflected suffixes (`öğrenciler*`).
                    if c.matched_order >= 2 { 0.24 } else { 0.25 }
                } else if exact_deasc_pair_conf >= 0.85 && prefix_char_count == 5 {
                    // Unambiguous 5-char restorations (`degil` -> `değil`, `simdi` -> `şimdi`).
                    if c.matched_order >= 2 { 0.28 } else { 0.30 }
                } else if c.matched_order >= 2 {
                    self.config.tau_deasciify
                } else {
                    (self.config.tau_deasciify + 0.10).min(0.85)
                }
            } else if c.matched_order >= 3 {
                match prefix_char_count {
                    0..=2 => (self.config.tau_prefix + 0.08).min(0.80),
                    3 => self.config.tau_prefix,
                    _ => (self.config.tau_prefix - 0.08).max(0.28),
                }
            } else if c.matched_order == 2 {
                match prefix_char_count {
                    0..=2 => (self.config.tau_prefix + 0.14).min(0.85),
                    3 => (self.config.tau_prefix + 0.06).min(0.80),
                    _ => self.config.tau_prefix,
                }
            } else {
                match prefix_char_count {
                    0..=2 => (self.config.tau_prefix + 0.22).min(0.85),
                    3 => (self.config.tau_prefix + 0.12).min(0.80),
                    4 => (self.config.tau_prefix + 0.04).min(0.75),
                    _ => self.config.tau_prefix,
                }
            };
            (req, exact_len_deasc)
        };

        if let Some(d) = diag.as_deref_mut() {
            let mut sorted_all: Vec<&(String, ScoredMidWordCandidate)> = items.iter().collect();
            sorted_all.sort_by(|a, b| {
                b.1.score
                    .total_cmp(&a.1.score)
                    .then_with(|| b.1.matched_order.cmp(&a.1.matched_order))
                    .then_with(|| a.0.cmp(&b.0))
            });
            d.candidates = sorted_all
                .iter()
                .take(12)
                .map(|(w, c)| (w.clone(), c.confidence, c.source, c.matched_order))
                .collect();
            d.exact_prefix_mass = effective_exact_mass / total_subtree_mass;
            d.tail_mass = effective_tail_mass / total_subtree_mass;
            d.oov_mass = oov_mass / total_subtree_mass;
            if let Some((top_w, top_c)) = sorted_all.first() {
                let (req, _) = min_req_for(top_w, top_c);
                d.required_threshold = req;
            }
        }

        // Required calibrated posterior confidence adapts to prefix length and N-gram context
        // support for a responsive everyday typing balance while suppressing flat/noisy guesses.
        // Filter by index so `items` is kept intact with zero cloning for common-root fallback.
        let mut ranked_idx: Vec<usize> = items
            .iter()
            .enumerate()
            .filter_map(|(idx, (w, c))| {
                if ends_with_apostrophe {
                    let ok = if is_numeric_apostrophe {
                        c.matched_order >= 2 && c.confidence >= 0.65
                    } else if is_known_tech_stem
                        && (matches!(app, AppCategory::Tech) || c.is_tech_synthetic)
                    {
                        c.confidence >= 0.05
                    } else {
                        (c.matched_order >= 2 && c.confidence >= 0.55) || c.confidence >= 0.70
                    };
                    return ok.then_some(idx);
                }
                let (min_req, exact_len_deasc) = min_req_for(w, c);
                if (!apply_gating && !exact_len_deasc) || c.confidence >= min_req {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        let can_try_common_root = apply_gating
            && !ends_with_apostrophe
            && !has_apostrophe_in_prefix
            && prefix_char_count >= 3;

        let try_common_root = |all_items: &[(String, ScoredMidWordCandidate)]| -> Option<Suggestion> {
            let min_root_chars = (prefix_char_count + required_append_gain).max(5);
            let mut roots: Vec<String> = Vec::with_capacity(16);
            for (w, c) in all_items {
                if c.source == SuggestionSource::Deasciifier && !w.starts_with(lower_prefix.as_str()) {
                    continue;
                }
                if !w.contains('\'')
                    && w.chars().count() >= min_root_chars
                    && self
                        .reader
                        .lookup_lexicon(w)
                        .is_some_and(|m| m.general_ppm >= 200)
                    && !roots.iter().any(|r| r == w)
                {
                    roots.push(w.clone());
                }
                for (char_len, (byte_idx, _)) in w.char_indices().enumerate() {
                    if char_len >= min_root_chars {
                        let cand_root = &w[..byte_idx];
                        if !cand_root.contains('\'')
                            && cand_root.starts_with(lower_prefix.as_str())
                            && self
                                .reader
                                .lookup_lexicon(cand_root)
                                .is_some_and(|m| m.general_ppm >= 200)
                            && !roots.iter().any(|r| r == cand_root)
                        {
                            roots.push(cand_root.to_owned());
                        }
                    }
                }
            }

            let mut best: Option<(f32, usize, String)> = None;
            for root in roots {
                // Never resurrect a root that the user strongly rejected (2nd reject or same-context reject).
                if style.is_some_and(|s| s.score_boost(app, &prev_lower, &root) < -0.30) {
                    continue;
                }
                let mut fam_mass = 0.0f32;
                let mut own_mass = 0.0f32;
                let mut fam_count = 0usize;
                let mut outside_max = 0.0f32;
                for (w, c) in all_items {
                    if w == &root {
                        fam_mass += c.confidence;
                        own_mass += c.confidence;
                        fam_count += 1;
                    } else if w.starts_with(root.as_str()) {
                        fam_mass += c.confidence;
                        fam_count += 1;
                    } else if c.confidence > outside_max {
                        outside_max = c.confidence;
                    }
                }
                if fam_count < 2
                    || fam_mass < 0.45
                    || fam_mass < outside_max * 1.4
                    || own_mass < 0.04
                {
                    continue;
                }
                let r_chars = root.chars().count();
                let replace = match &best {
                    None => true,
                    Some((best_mass, best_len, _)) => {
                        fam_mass > *best_mass + 0.03
                            || ((fam_mass - *best_mass).abs() <= 0.03 && r_chars < *best_len)
                    }
                };
                if replace {
                    best = Some((fam_mass.min(0.95), r_chars, root));
                }
            }

            let (conf, _, root) = best?;
            let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &root);
            build_suggestion_for_target(typed_raw, &cased, conf, SuggestionSource::Lexicon)
        };

        if ranked_idx.is_empty() {
            if can_try_common_root {
                if let Some(root_sug) = try_common_root(&items) {
                    if let Some(d) = diag.as_deref_mut() {
                        d.reason = SilenceReason::Shown;
                    }
                    return vec![root_sug];
                }
            }
            if let Some(d) = diag.as_deref_mut() {
                let top_is_exact_deasc = d.candidates.first().is_some_and(|(w, _, src, _)| {
                    *src == SuggestionSource::Deasciifier
                        && w.chars().count() == prefix_char_count
                });
                d.reason = if top_is_exact_deasc {
                    SilenceReason::DeasciifyRule
                } else {
                    SilenceReason::BelowThreshold
                };
            }
            return Vec::new();
        }

        ranked_idx.sort_by(|&ai, &bi| {
            let a = &items[ai];
            let b = &items[bi];
            b.1.score
                .total_cmp(&a.1.score)
                .then_with(|| b.1.matched_order.cmp(&a.1.matched_order))
                .then_with(|| a.0.cmp(&b.0))
        });

        // Ambiguity margin gate: if the top-2 mid-word candidates are near-ties (and not
        // trailing apostrophe), stay silent for 1 more character rather than guessing.
        if apply_gating && !ends_with_apostrophe && ranked_idx.len() >= 2 {
            let top1 = &items[ranked_idx[0]].1;
            let top2 = &items[ranked_idx[1]].1;
            let top1_s = top1.score;
            let top2_s = top2.score;
            let min_ratio = if top1.matched_order >= 3 {
                1.10
            } else if top1.matched_order == 2 {
                1.15
            } else if prefix_char_count <= 3 {
                1.35
            } else {
                1.12
            };
            if let Some(d) = diag.as_deref_mut() {
                d.top1_vs_top2 = top1_s / top2_s.max(1e-9);
                d.required_margin = min_ratio;
            }
            if top1_s < top2_s * min_ratio {
                if can_try_common_root {
                    if let Some(root_sug) = try_common_root(&items) {
                        if let Some(d) = diag.as_deref_mut() {
                            d.reason = SilenceReason::Shown;
                        }
                        return vec![root_sug];
                    }
                }
                if let Some(d) = diag {
                    d.reason = SilenceReason::LowMargin;
                }
                return Vec::new();
            }
        }

        let mut out = Vec::with_capacity(limit.min(ranked_idx.len()));
        for idx in ranked_idx {
            let cand = &items[idx].1;
            if let Some(suggestion) = build_suggestion_for_target(
                typed_raw,
                &cand.cased_target,
                cand.confidence,
                cand.source,
            ) {
                out.push(suggestion);
                if out.len() >= limit {
                    break;
                }
            }
        }

        trace!(
            typed = typed_raw,
            candidates = out.len(),
            "Mode A mid-word prediction complete"
        );
        out
    }

    /// Returns up to `limit` top-ranked next-word predictions from the Interpolated Modified
    /// Kneser-Ney model at a word boundary without applying UI suppression gating (useful for
    /// offline Top-K language-model evaluation and Tier-2 LLM reranking).
    pub fn predict_next_word_top_k(
        &self,
        state: &InputState,
        app: AppCategory,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
    ) -> Vec<Suggestion> {
        if limit == 0 || state.is_desynced() || !state.is_at_word_boundary() {
            return Vec::new();
        }
        self.suggest_next_word_inner(state, app, style, limit, false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn suggest_next_word_inner(
        &self,
        state: &InputState,
        app: AppCategory,
        style: Option<&dyn StyleProfileStore>,
        limit: usize,
        apply_gating: bool,
        mut diag: Option<&mut SuggestDiagnostic>,
    ) -> Vec<Suggestion> {
        let buf = state.buffer();
        if buf.is_empty() || !buf.chars().next_back().is_some_and(char::is_whitespace) {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::WordBoundarySkip;
            }
            return Vec::new();
        }

        // Do not predict across sentence-ending punctuation or opening delimiters.
        let trimmed = buf.trim_end();
        if trimmed.is_empty()
            || trimmed
                .chars()
                .next_back()
                .is_some_and(is_sentence_boundary_char)
        {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::WordBoundarySkip;
            }
            return Vec::new();
        }

        let prev_lower = state.previous_words_in_sentence_lower(3);
        if prev_lower.is_empty() {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::WordBoundarySkip;
            }
            return Vec::new();
        }
        let mut cache_guard = self.session_cache.lock().ok();
        if let Some(cache) = cache_guard.as_deref_mut() {
            cache.observe_finished(state.finished_text());
        }
        let cache_ref = cache_guard.as_deref();

        let ctx = NgramContext::from_prev_lower(
            &self.reader,
            &prev_lower,
            self.config.stupid_backoff_alpha,
        );
        let patterns = cache_ref
            .map(|c| c.patterns_after(&prev_lower))
            .unwrap_or_default();
        if ctx.effective_top_order() < 2 && patterns.is_empty() {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::WordBoundarySkip;
            }
            return Vec::new();
        }

        // Single O((F+T+B) log (F+T+B)) pass accumulating (a2, a3, a4) per word_id with ZERO O(B^2) `.find()`!
        let total_entries = ctx.fourgrams.len() + ctx.trigrams.len() + ctx.bigrams.len();
        let mut raw_hits: Vec<(u32, u8, f32)> = Vec::with_capacity(total_entries);
        for e in ctx.bigrams {
            let a = ctx.ngram_prob(e.score_q16) * domain_multiplier(e.domain_flags, app);
            raw_hits.push((e.next_word, 2, a));
        }
        for e in ctx.trigrams {
            let a = ctx.ngram_prob(e.score_q16) * domain_multiplier(e.domain_flags, app);
            raw_hits.push((e.next_word, 3, a));
        }
        for e in ctx.fourgrams {
            let a = ctx.ngram_prob(e.score_q16) * domain_multiplier(e.domain_flags, app);
            raw_hits.push((e.next_word, 4, a));
        }
        // Stable sort by (word_id, order) preserves first (highest score_q16) entry per (word_id, order).
        raw_hits.sort_by_key(|&(wid, ord, _)| (wid, ord));

        if raw_hits.is_empty() && patterns.is_empty() {
            return Vec::new();
        }

        let is_v2 = self.reader.ngram_version() >= 2;
        let has_bi = !ctx.bigrams.is_empty();
        let has_tri = !ctx.trigrams.is_empty();
        let has_four = !ctx.fourgrams.is_empty();
        let g2 = if is_v2 {
            ctx.gamma2.clamp(0.05, 0.95)
        } else {
            ctx.gamma2.clamp(0.12, 0.78) * ctx.alpha
        };
        let g3 = if is_v2 {
            ctx.gamma3.clamp(0.05, 0.95)
        } else {
            ctx.gamma3.clamp(0.15, 0.78) * (0.5 + 0.5 * ctx.alpha)
        };
        let g4 = if is_v2 {
            ctx.gamma4.clamp(0.05, 0.95)
        } else {
            ctx.gamma4.clamp(0.15, 0.78) * (0.5 + 0.5 * ctx.alpha)
        };

        let last_word_str = prev_lower.last().map(String::as_str).unwrap_or("");
        let prev_bi_map = cache_ref.and_then(|c| c.bigrams_after(last_word_str));
        let mut ranked: Vec<NextWordCandidate> = Vec::with_capacity(raw_hits.len().min(256));

        let mut i = 0usize;
        while i < raw_hits.len() {
            let word_id = raw_hits[i].0;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut has2 = false;
            let mut has3 = false;
            let mut has4 = false;
            while i < raw_hits.len() && raw_hits[i].0 == word_id {
                let (_, ord, val) = raw_hits[i];
                match ord {
                    2 if !has2 => {
                        a2 = val;
                        has2 = true;
                    }
                    3 if !has3 => {
                        a3 = val;
                        has3 = true;
                    }
                    4 if !has4 => {
                        a4 = val;
                        has4 = true;
                    }
                    _ => {}
                }
                i += 1;
            }
            let order = if has4 {
                4
            } else if has3 {
                3
            } else if has2 {
                2
            } else {
                1
            };

            let Some(word) = self.reader.word(word_id) else {
                continue;
            };
            // Avoid suggesting immediate stuttering repetition (`w == w_{i-1}`)
            if word == last_word_str {
                continue;
            }
            let meta_opt = self.reader.lookup_lexicon(word);
            let p1 = if is_v2 {
                let cont_p = self.reader.unigram_kn_prob(word_id);
                let dom_p = meta_opt
                    .map(|m| decode_ppm_q10(m.score_for(app).max(m.general_ppm / 2)))
                    .unwrap_or(0.0);
                if cont_p > 0.0 {
                    0.85 * cont_p + 0.15 * dom_p
                } else {
                    dom_p
                }
            } else {
                meta_opt
                    .map(|m| ctx.kn_unigram_prob(word_id, m, app))
                    .unwrap_or_else(|| self.reader.unigram_kn_prob(word_id))
            };
            let p2 = if has_bi { a2 + g2 * p1 } else { p1 };
            let p3 = if has_tri { a3 + g3 * p2 } else { p2 };
            let kn_score = if has_four { a4 + g4 * p3 } else { p3 };

            let lex_affinity = meta_opt
                .map(|m| {
                    let dom_s = m.score_for(app);
                    let eff_s = if dom_s > 0 {
                        dom_s
                    } else {
                        m.general_ppm / 2
                    };
                    0.72 + 0.58 * (eff_s as f32 / 1023.0)
                })
                .unwrap_or(0.85);

            let (recency_uni, recency_bi) = if let Some(cache) = cache_ref {
                (
                    cache.unigram_boost(word),
                    cache.bigram_boost_map(prev_bi_map, word),
                )
            } else {
                (0.0, 0.0)
            };

            let style_boost = style
                .map(|s| s.score_boost(app, &prev_lower, word))
                .unwrap_or(0.0);

            let combined = if is_v2 {
                let raw = kn_score
                    * lex_affinity
                    * (1.0 + 1.5 * recency_uni + 3.0 * recency_bi)
                    + 0.08 * recency_bi;
                apply_v2_style_boost(raw, style_boost, 0.50)
            } else {
                (kn_score * lex_affinity + recency_bi + 0.35 * recency_uni + 0.50 * style_boost)
                    .max(0.0)
            };
            if combined <= 0.0 {
                continue;
            }
            let source = if style_boost > 0.25 {
                SuggestionSource::StyleProfile
            } else {
                SuggestionSource::Ngram
            };
            ranked.push(NextWordCandidate {
                word_id,
                word: word.to_owned(),
                score: combined,
                order,
                source,
            });
        }
        drop(cache_guard);

        for (word, prob) in patterns {
            if let Some(known) = ranked.iter_mut().find(|c| c.word == word) {
                known.score = known.score.max(prob);
                known.order = known.order.max(3);
            } else {
                ranked.push(NextWordCandidate {
                    word_id: resolve_context_word_id(&self.reader, &word).unwrap_or(u32::MAX),
                    word,
                    score: prob,
                    order: 3,
                    source: SuggestionSource::StyleProfile,
                });
            }
        }

        if ranked.is_empty() {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::NoCandidates;
            }
            return Vec::new();
        }

        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.order.cmp(&a.order))
                .then_with(|| a.word.cmp(&b.word))
        });

        // Confidence & Shannon entropy gating over the top-K distribution (K <= 16).
        let dist_k = ranked.len().min(16);
        let dist_slice = &ranked[..dist_k];
        let sum: f32 = dist_slice.iter().map(|c| c.score).sum();
        if sum <= 0.0 {
            if let Some(d) = diag.as_deref_mut() {
                d.reason = SilenceReason::NoCandidates;
            }
            return Vec::new();
        }

        let mut entropy_bits = 0.0f32;
        for c in dist_slice {
            let p = c.score / sum;
            if p > 0.0 {
                entropy_bits -= p * p.log2();
            }
        }

        let is_v2 = self.reader.ngram_version() >= 2;
        let norm_denom = if is_v2 { sum.max(1.0) } else { sum };
        let top1_prob = dist_slice[0].score / norm_denom;
        let top1_confidence = if is_v2 {
            top1_prob.clamp(0.0, 1.0)
        } else {
            let top1_strength = (dist_slice[0].score * 2.2).clamp(0.0, 1.0);
            (top1_strength * top1_prob).sqrt().clamp(0.0, 1.0)
        };

        if let Some(d) = diag.as_deref_mut() {
            d.entropy_bits = entropy_bits;
            d.candidates = dist_slice
                .iter()
                .take(12)
                .map(|c| {
                    let p = (c.score / norm_denom).clamp(0.0, 1.0);
                    (c.word.clone(), p, c.source, c.order)
                })
                .collect();
        }

        if apply_gating {
            // Order-aware calibrated confidence threshold: 3/4-gram continuations carry higher
            // precision than bigram-only continuations.
            let effective_tau_next = if dist_slice[0].source == SuggestionSource::StyleProfile {
                (self.config.tau_next - 0.08).max(0.28)
            } else if dist_slice[0].order >= 3 {
                self.config.tau_next
            } else {
                (self.config.tau_next + 0.03).min(0.85)
            };
            if let Some(d) = diag.as_deref_mut() {
                d.required_threshold = effective_tau_next;
            }
            if top1_confidence < effective_tau_next {
                trace!(
                    top1_confidence,
                    effective_tau_next,
                    order = dist_slice[0].order,
                    "Mode B suppressed: low top-1 confidence"
                );
                if let Some(d) = diag.as_deref_mut() {
                    d.reason = SilenceReason::BelowThreshold;
                }
                return Vec::new();
            }

            if entropy_bits > self.config.max_next_entropy {
                trace!(
                    entropy_bits,
                    max_next_entropy = self.config.max_next_entropy,
                    "Mode B suppressed: high entropy"
                );
                if let Some(d) = diag.as_deref_mut() {
                    d.reason = SilenceReason::HighEntropy;
                }
                return Vec::new();
            }

            if dist_k >= 2 {
                let top2_prob = dist_slice[1].score / norm_denom;
                let margin = top1_prob - top2_prob;
                let max_entropy = (dist_k as f32).log2();
                let norm_entropy = if max_entropy > 0.0 {
                    entropy_bits / max_entropy
                } else {
                    0.0
                };
                let eff_margin = if dist_slice[0].source == SuggestionSource::StyleProfile {
                    self.config.min_top1_margin.min(0.12)
                } else {
                    self.config.min_top1_margin
                };
                if let Some(d) = diag.as_deref_mut() {
                    d.top1_vs_top2 = margin;
                    d.required_margin = eff_margin;
                }
                if margin < eff_margin {
                    trace!(
                        margin,
                        norm_entropy,
                        "Mode B suppressed: flat/ambiguous distribution"
                    );
                    if let Some(d) = diag.as_deref_mut() {
                        d.reason = SilenceReason::LowMargin;
                    }
                    return Vec::new();
                }
                if dist_k >= 3 && norm_entropy > 0.90 {
                    trace!(
                        margin,
                        norm_entropy,
                        "Mode B suppressed: high normalized entropy"
                    );
                    if let Some(d) = diag {
                        d.reason = SilenceReason::HighEntropy;
                    }
                    return Vec::new();
                }
            }
        }

        // Check for optional 2-word phrase suggestion when cumulative confidence is high
        // (e.g. `teşekkür ederim`, `arz ederim`, `kolay gelsin`, `merge edelim`, `ayağa kaldırdım`).
        let phrase_cand = self.try_build_two_word_phrase(
            ctx.w_last,
            &dist_slice[0],
            top1_confidence,
            app,
        );

        let mut out = Vec::with_capacity(limit.min(dist_k + 1));
        if let Some((phrase_str, phrase_conf, promote_first)) = &phrase_cand {
            if *promote_first {
                out.push(Suggestion::AppendSuffix {
                    suffix: phrase_str.clone(),
                    confidence: *phrase_conf,
                    source: dist_slice[0].source,
                });
            }
        }

        for (idx, c) in dist_slice.iter().enumerate() {
            if out.len() >= limit {
                break;
            }
            let p = c.score / norm_denom;
            let conf = if is_v2 {
                p.clamp(0.0, 1.0)
            } else {
                let strength = (c.score * 2.2).clamp(0.0, 1.0);
                (strength * p).sqrt().clamp(0.0, 1.0)
            };
            out.push(Suggestion::AppendSuffix {
                suffix: c.word.clone(),
                confidence: conf,
                source: c.source,
            });
            if idx == 0 && out.len() < limit {
                if let Some((phrase_str, phrase_conf, promote_first)) = &phrase_cand {
                    if !*promote_first {
                        out.push(Suggestion::AppendSuffix {
                            suffix: phrase_str.clone(),
                            confidence: *phrase_conf,
                            source: c.source,
                        });
                    }
                }
            }
        }

        trace!(
            prev = ?prev_lower,
            entropy_bits,
            top1_confidence,
            candidates = out.len(),
            "Mode B next-word prediction emitted"
        );
        out
    }

    /// Probes whether `top1` has a high-confidence 2nd-word continuation `w2` to form a 2-word
    /// phrase suggestion `"w1 w2"` (e.g. `teşekkür ederim`, `arz ederim`, `merge edelim`).
    fn try_build_two_word_phrase(
        &self,
        prev_last_id: Option<u32>,
        top1: &NextWordCandidate,
        top1_confidence: f32,
        app: AppCategory,
    ) -> Option<(String, f32, bool)> {
        if top1_confidence < 0.56 {
            return None;
        }
        let (tri2, gamma3) = match prev_last_id {
            Some(w_prev) => self.reader.trigrams_with_backoff(w_prev, top1.word_id),
            None => (&[][..], 1.0),
        };
        let bi2 = self.reader.bigrams(top1.word_id);
        if tri2.is_empty() && bi2.is_empty() {
            return None;
        }

        let is_v2 = self.reader.ngram_version() >= 2;
        let prob_fn = |q: u16| -> f32 {
            if is_v2 {
                decode_prob_q16(q)
            } else {
                q16_prob_weight(q)
            }
        };

        // Small linear Vec (at most 24 items) beats SipHash HashMap allocation & hashing.
        let mut cand2_scores: Vec<(u32, f32, bool)> = Vec::with_capacity(24);
        for e in tri2.iter().take(12) {
            let s = prob_fn(e.score_q16) * domain_multiplier(e.domain_flags, app);
            if let Some(slot) = cand2_scores.iter_mut().find(|x| x.0 == e.next_word) {
                slot.1 = s;
                slot.2 = true;
            } else {
                cand2_scores.push((e.next_word, s, true));
            }
        }
        let w2_backoff = if !tri2.is_empty() {
            if is_v2 {
                gamma3.clamp(0.05, 0.95)
            } else {
                gamma3.clamp(0.15, 0.78) * 0.65
            }
        } else {
            1.0
        };
        for e in bi2.iter().take(12) {
            let s = w2_backoff * prob_fn(e.score_q16) * domain_multiplier(e.domain_flags, app);
            if let Some(slot) = cand2_scores.iter_mut().find(|x| x.0 == e.next_word) {
                slot.1 += s;
            } else {
                cand2_scores.push((e.next_word, s, false));
            }
        }

        if cand2_scores.is_empty() {
            return None;
        }

        let mut best: Option<(u32, f32, bool)> = None;
        let mut second_best = 0.0f32;
        let mut total_s = 0.0f32;
        for (wid, s, from_tri) in cand2_scores {
            if wid == top1.word_id || Some(wid) == prev_last_id {
                continue;
            }
            total_s += s;
            match best {
                None => best = Some((wid, s, from_tri)),
                Some((_, best_s, _)) if s > best_s => {
                    second_best = best_s;
                    best = Some((wid, s, from_tri));
                }
                _ => {
                    if s > second_best {
                        second_best = s;
                    }
                }
            }
        }

        let (w2_id, best_s, from_tri) = best?;
        if total_s <= 0.0 {
            return None;
        }
        let w2_word = self.reader.word(w2_id)?;
        let w2_share = best_s / total_s;
        let w2_strength = (best_s * 2.2).clamp(0.0, 1.0);
        let w2_conf = (w2_strength * w2_share).sqrt().clamp(0.0, 1.0);
        let cumulative_conf = (top1_confidence * w2_conf).clamp(0.0, 1.0);

        if cumulative_conf < 0.50 || w2_share < 0.68 || best_s < second_best * 2.4 {
            return None;
        }

        let is_collocation_tail = matches!(
            w2_word,
            "ederim"
                | "ederiz"
                | "edelim"
                | "ettim"
                | "ettik"
                | "ediyorum"
                | "gelsin"
                | "dilerim"
                | "dileriz"
                | "sunarım"
                | "bekliyorum"
                | "kaldırdım"
                | "iletiyorum"
                | "paylaşıyorum"
                | "olsun"
                | "oldu"
        );
        // Promote 2-word phrase to #1 only when backed by an explicit trigram or strong Turkish
        // auxiliary/idiom collocation with very high second-word certainty.
        let promote_first = (from_tri || is_collocation_tail)
            && is_collocation_tail
            && cumulative_conf >= 0.60
            && w2_share >= 0.78
            && best_s >= second_best * 3.0;

        Some((format!("{} {w2_word}", top1.word), cumulative_conf, promote_first))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_lexicon_candidate_kn(
        &self,
        word: &str,
        meta: LexiconMeta,
        ctx: &NgramContext<'_>,
        has_context: bool,
        unigram_backoff: f32,
        app: AppCategory,
        prev_lower: &[String],
        cache_ref: Option<&SessionRecencyCache>,
        prev_bi_map: Option<&HashMap<String, (u64, u32)>>,
        style: Option<&dyn StyleProfileStore>,
    ) -> (f32, SuggestionSource, u8) {
        let p1 = ctx.kn_unigram_prob(meta.word_id, meta, app);
        let last_word_str = prev_lower.last().map(String::as_str).unwrap_or("");

        // Penalize immediate word repetition (`w == w_{i-1}`)
        if !last_word_str.is_empty() && word == last_word_str {
            return (p1 * 0.02, SuggestionSource::Lexicon, 1);
        }

        let (base, mut source, matched_order) = if self.reader.ngram_version() >= 2 {
            let (kn_p, order) = ctx.kn_prob_and_order(meta.word_id, p1, app);
            let src = if order >= 2 {
                SuggestionSource::Ngram
            } else {
                SuggestionSource::Lexicon
            };
            (kn_p, src, order)
        } else {
            match ctx.score_candidate(meta.word_id, app) {
                Some((ng_score, order)) => {
                    (0.76 * ng_score + 0.24 * p1, SuggestionSource::Ngram, order)
                }
                None => {
                    if has_context {
                        (
                            (0.65 * unigram_backoff + 0.35) * p1,
                            SuggestionSource::Lexicon,
                            1,
                        )
                    } else {
                        (p1, SuggestionSource::Lexicon, 1)
                    }
                }
            }
        };

        let (recency_uni, recency_bi) = if let Some(cache) = cache_ref {
            (
                cache.unigram_boost(word),
                cache.bigram_boost_map(prev_bi_map, word),
            )
        } else {
            (0.0, 0.0)
        };

        let style_boost = style
            .map(|s| s.score_boost(app, prev_lower, word))
            .unwrap_or(0.0);
        if style_boost > 0.25 && source == SuggestionSource::Lexicon {
            source = SuggestionSource::StyleProfile;
        }
        let eff_order = if recency_bi > 0.05 || style_boost > 0.25 {
            matched_order.max(2)
        } else {
            matched_order
        };

        let final_score = if self.reader.ngram_version() >= 2 {
            let mult = 1.0 + 3.0 * recency_uni + 5.0 * recency_bi;
            apply_v2_style_boost(base * mult + 0.0005 * recency_bi, style_boost, 0.25)
        } else {
            (base + recency_bi + 0.35 * recency_uni + 0.25 * style_boost).max(0.0)
        };
        (final_score, source, eff_order)
    }
}

/// Applies a [`StyleProfileStore::score_boost`] to a v2 probability-scale `base` score.
///
/// Positive boosts remain additive as before. Negative boosts (rejections) are applied
/// multiplicatively instead of subtracting `pos_scale * |boost|` (~0.06), which previously wiped
/// out virtually every probability-scale candidate after a single rejection:
/// - Single unigram reject (`|boost| <= 0.30`): softens (`0.70x`) so stronger rivals win while
///   unambiguous prefixes remain responsive.
/// - Second reject (`|boost| ~ 0.385`) or same-context bigram/trigram reject (`|boost| >= 0.60`):
///   strongly suppresses (`<= 0.08x`) so repeated/contextual rejections stay silent.
#[inline]
pub(crate) fn apply_v2_style_boost(base: f32, style_boost: f32, pos_scale: f32) -> f32 {
    if style_boost >= 0.0 {
        (base + pos_scale * style_boost).max(0.0)
    } else {
        let pen = -style_boost;
        let damp = if pen <= 0.30 {
            0.70
        } else {
            (0.08 / (1.0 + (pen - 0.30) * 4.0)).clamp(0.01, 0.08)
        };
        (base * damp).max(0.0)
    }
}

impl SuggestionEngine for TurkishNlpEngine {
    fn clear_session_cache(&self) {
        if let Ok(mut guard) = self.session_cache.lock() {
            guard.clear();
        }
    }

    fn take_back_word(&self, word: &str) {
        if let Ok(mut guard) = self.session_cache.lock() {
            guard.take_back(&tr_to_lowercase(word));
        }
    }

    fn suggest(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
    ) -> Option<Suggestion> {
        self.suggest_with_style(state, app, deasciify_enabled, None)
    }

    fn suggest_candidates(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        limit: usize,
    ) -> Vec<Suggestion> {
        self.suggest_candidates_with_style(state, app, deasciify_enabled, None, limit)
    }

    fn set_remembering(&self, on: bool) {
        if let Ok(mut cache) = self.session_cache.lock() {
            cache.clear();
            cache.off = !on;
        }
    }

    fn contains_word(&self, word_lower: &str) -> bool {
        self.reader.lookup_lexicon(word_lower).is_some()
    }
}

#[derive(Debug, Clone)]
struct ScoredMidWordCandidate {
    #[allow(dead_code)]
    word_id: Option<u32>,
    cased_target: String,
    score: f32,
    confidence: f32,
    matched_order: u8,
    source: SuggestionSource,
    is_tech_synthetic: bool,
}

#[derive(Debug, Clone)]
struct NextWordCandidate {
    word_id: u32,
    word: String,
    score: f32,
    order: u8,
    source: SuggestionSource,
}

fn upsert_mid_word(
    pool: &mut HashMap<String, ScoredMidWordCandidate>,
    key: String,
    cand: ScoredMidWordCandidate,
) {
    match pool.get_mut(&key) {
        Some(existing) => {
            if cand.score > existing.score {
                *existing = cand;
            }
        }
        None => {
            pool.insert(key, cand);
        }
    }
}

/// Prefix search over `tr_lexicon.fst` using `fst::automaton::Str::new(prefix).starts_with()`,
/// scanning up to `max_scan` entries and returning top `limit` ranked by `meta.score_for(app)`.
pub(crate) fn fst_prefix_search_top_k(
    reader: &ModelBundleReader,
    prefix_lower_nfc: &str,
    app: AppCategory,
    limit: usize,
    max_scan: usize,
) -> Vec<(String, LexiconMeta)> {
    fst_prefix_search_top_k_with_mass(reader, prefix_lower_nfc, app, limit, max_scan).0
}

/// Same as [`fst_prefix_search_top_k`], additionally returning the unigram weight sum of
/// scanned entries truncated outside the top `limit` (plus an unseen tail estimate if `max_scan`
/// was hit) for Bayes subtree normalization.
///
/// Uses a zero-String-allocation min-heap of `Copy` entries during the FST scan, materializing
/// `String`s only for the final top `limit` winners via `reader.word(meta.word_id)`.
fn fst_prefix_search_top_k_with_mass(
    reader: &ModelBundleReader,
    prefix_lower_nfc: &str,
    app: AppCategory,
    limit: usize,
    max_scan: usize,
) -> (Vec<(String, LexiconMeta)>, f32) {
    if limit == 0 || max_scan == 0 || prefix_lower_nfc.is_empty() {
        return (Vec::new(), 0.0);
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    struct HeapItem {
        score: u16,
        general_ppm: u16,
        seq: u32,
        meta: LexiconMeta,
    }
    impl Ord for HeapItem {
        #[inline]
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Min-heap root is the WORST kept candidate; FST emits keys in UTF-8 lex order so `seq`
            // preserves identical tie-breaking to `a.0.as_str().cmp(b.0.as_str())`.
            (other.score, other.general_ppm, self.seq).cmp(&(
                self.score,
                self.general_ppm,
                other.seq,
            ))
        }
    }
    impl PartialOrd for HeapItem {
        #[inline]
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let is_v2 = reader.ngram_version() >= 2;
    let mass_of = |meta: LexiconMeta| -> f32 {
        let s = meta.score_for(app).max(meta.general_ppm / 2);
        if is_v2 {
            decode_ppm_q10(s)
        } else {
            q10_lex_weight(s)
        }
    };

    let prefix_bytes = prefix_lower_nfc.as_bytes();
    let mut stream = reader.lexicon_fst().range().ge(prefix_bytes).into_stream();
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(limit.min(64) + 1);
    let mut scanned = 0u32;
    let mut tail_mass = 0.0f32;

    while let Some((key_bytes, val)) = stream.next() {
        if !key_bytes.starts_with(prefix_bytes) {
            break;
        }
        let meta = LexiconMeta::unpack(val);
        let item = HeapItem {
            score: meta.score_for(app),
            general_ppm: meta.general_ppm,
            seq: scanned,
            meta,
        };
        scanned += 1;

        if heap.len() < limit {
            heap.push(item);
        } else if let Some(mut worst) = heap.peek_mut() {
            if item < *worst {
                tail_mass += mass_of(worst.meta);
                *worst = item;
            } else {
                tail_mass += mass_of(item.meta);
            }
        }
        if scanned as usize >= max_scan {
            break;
        }
    }

    if scanned as usize > limit && scanned as usize >= max_scan {
        // Account for remaining unscanned FST entries on short prefixes
        tail_mass *= 1.5;
    }

    let mut winners: Vec<HeapItem> = heap.into_vec();
    winners.sort_unstable_by(|a, b| {
        (Reverse(a.score), Reverse(a.general_ppm), a.seq).cmp(&(
            Reverse(b.score),
            Reverse(b.general_ppm),
            b.seq,
        ))
    });
    let candidates = winners
        .into_iter()
        .filter_map(|w| reader.word(w.meta.word_id).map(|s| (s.to_owned(), w.meta)))
        .collect();
    (candidates, tail_mass)
}

#[inline]
fn is_sentence_boundary_char(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '\n' | '\r' | ';' | ':' | '(' | '[' | '{')
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use core_types::{AppCategory, CoreError, InputState, StyleProfileStore, Suggestion, SuggestionEngine, SuggestionSource};
    use model_format::{
        AsciiTargetEntry, BigramInput, FourgramInput, ModelBundleReader, ModelBundleWriter,
        TrigramInput, VocabEntry, DOMAIN_ALL, DOMAIN_CHAT, DOMAIN_FORMAL, DOMAIN_TECH,
        HAS_APOSTROPHE, IS_PROPER_NOUN, IS_TECH_SYNTHETIC,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::deasciifier::{deasciify_word, rank_deasciify_candidates};

    #[test]
    fn typing_a_word_once_in_session_must_not_silence_it_via_oov_mass() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        // Low-frequency words (ppm ~220..300 => decode_ppm_q10 ~1e-5) with NO static bigram after
        // "günaydın", mirroring the real-world `"günaydın demokr"` -> `"demokratik"` bug.
        let id_gunaydin = w
            .add_word(VocabEntry {
                word: "günaydın".into(),
                general_ppm: 600,
                chat_ppm: 600,
                formal_ppm: 600,
                tech_ppm: 600,
                flags: 0,
            })
            .unwrap();
        let id_arkadas = w
            .add_word(VocabEntry {
                word: "arkadaşlar".into(),
                general_ppm: 600,
                chat_ppm: 600,
                formal_ppm: 600,
                tech_ppm: 600,
                flags: 0,
            })
            .unwrap();
        for (word, ppm) in [
            ("demokratik", 320),
            ("demokrasi", 250),
            ("demokrasinin", 200),
        ] {
            w.add_word(VocabEntry {
                word: word.into(),
                general_ppm: ppm,
                chat_ppm: ppm,
                formal_ppm: ppm,
                tech_ppm: ppm,
                flags: 0,
            })
            .unwrap();
        }
        // Give "günaydın" an unrelated static bigram so `has_context == true` and backoff applies.
        w.add_bigram(BigramInput {
            w1: id_gunaydin,
            next_word: id_arkadas,
            score_q16: model_format::encode_prob_q16(0.40),
            domain_flags: DOMAIN_ALL,
        });
        w.write_to_dir(dir.path()).unwrap();

        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        let query = InputState::from_text("günaydın demokr");

        let first = engine
            .suggest(&query, AppCategory::General, true)
            .expect("1st pass should suggest demokratik");
        assert_eq!(first.display_text(), "atik");

        // Typing "günaydın demokratik " once enters SessionRecencyCache (recency_bi > 0.05).
        let _ = engine.suggest(
            &InputState::from_text("günaydın demokratik "),
            AppCategory::General,
            true,
        );

        // 2nd pass MUST keep suggesting "demokratik" with >= confidence (never silenced by 160x OOV jump!).
        let second = engine
            .suggest(&query, AppCategory::General, true)
            .expect("2nd pass after typing 'günaydın demokratik' must not go silent");
        assert_eq!(second.display_text(), "atik");
        assert!(
            second.confidence() >= first.confidence(),
            "2nd pass confidence ({:.3}) must not drop below 1st pass ({:.3})",
            second.confidence(),
            first.confidence()
        );
    }

    struct MockStyleProfile {
        boosted_word: String,
        boost_value: f32,
    }

    impl StyleProfileStore for MockStyleProfile {
        fn record_word(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn record_accepted(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn record_rejected(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn score_boost(&self, _app: AppCategory, _prev_words: &[String], candidate: &str) -> f32 {
            if candidate == self.boosted_word {
                self.boost_value
            } else {
                0.0
            }
        }
        fn start_new_session(&mut self) {}
        fn reset(&mut self) -> Result<(), CoreError> {
            Ok(())
        }
        fn export_json(&self) -> Result<String, CoreError> {
            Ok("{}".into())
        }
    }

    fn build_test_engine() -> (TempDir, TurkishNlpEngine) {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();

        let add = |w: &mut ModelBundleWriter,
                   word: &str,
                   gen: u16,
                   chat: u16,
                   formal: u16,
                   tech: u16,
                   flags: u8| {
            w.add_word(VocabEntry {
                word: word.into(),
                general_ppm: gen,
                chat_ppm: chat,
                formal_ppm: formal,
                tech_ppm: tech,
                flags,
            })
            .expect("add_word")
        };

        let _id_istanbul = add(&mut w, "istanbul", 920, 800, 880, 600, IS_PROPER_NOUN);
        let _id_istanbulda = add(
            &mut w,
            "istanbul'da",
            700,
            650,
            720,
            500,
            IS_PROPER_NOUN | HAS_APOSTROPHE,
        );
        let _id_isik = add(&mut w, "ışık", 780, 700, 740, 400, 0);
        let _id_ispanak = add(&mut w, "ıspanak", 450, 420, 300, 100, 0);
        let id_cok = add(&mut w, "çok", 980, 990, 900, 700, 0);
        let id_guzel = add(&mut w, "güzel", 910, 950, 780, 500, 0);
        let id_oldu = add(&mut w, "oldu", 940, 960, 820, 650, 0);
        let id_oldu_die = add(&mut w, "öldü", 520, 400, 600, 150, 0);
        let id_trafik = add(&mut w, "trafik", 700, 600, 750, 300, 0);
        let id_kazasinda = add(&mut w, "kazasında", 500, 350, 680, 100, 0);
        let id_tesekkurler = add(&mut w, "teşekkürler", 900, 950, 850, 700, 0);

        // Softening & vowel-drop lexicon words
        let id_bu = add(&mut w, "bu", 990, 990, 990, 900, 0);
        let _id_kitap = add(&mut w, "kitap", 800, 750, 820, 600, 0);
        let id_kitabi = add(&mut w, "kitabı", 760, 700, 780, 500, 0);
        let _id_kitaplar = add(&mut w, "kitaplar", 600, 550, 600, 400, 0);
        // Deliberately insert an invalid unsoftened form to verify engine never emits AppendSuffix("ı")
        let _id_kitapi_bad = add(&mut w, "kitapı", 999, 999, 999, 999, 0);
        let _id_agac = add(&mut w, "ağaç", 700, 650, 700, 300, 0);
        let id_agaci = add(&mut w, "ağacı", 680, 620, 680, 250, 0);
        let _id_burun = add(&mut w, "burun", 650, 600, 620, 200, 0);
        let id_burnu = add(&mut w, "burnu", 640, 600, 610, 200, 0);

        // Domain-sensitive formal Email vs Chat
        let id_bilgilerinize = add(&mut w, "bilgilerinize", 500, 150, 960, 300, 0);
        let id_sunarim = add(&mut w, "sunarım", 450, 80, 980, 200, 0);
        let id_attim = add(&mut w, "attım", 600, 940, 120, 400, 0);

        // Tech apostrophe entries (docker'ı in lexicon; pr' will rely on pure morphology fallback)
        let _id_docker_i = add(
            &mut w,
            "docker'ı",
            300,
            200,
            250,
            950,
            IS_TECH_SYNTHETIC | HAS_APOSTROPHE,
        );

        // High-entropy flat distribution context (`belirsiz`)
        let id_belirsiz = add(&mut w, "belirsiz", 500, 500, 500, 500, 0);
        let flat_words: Vec<u32> = (0..8)
            .map(|i| add(&mut w, &format!("secenek{i}"), 500, 500, 500, 500, 0))
            .collect();

        // 4-gram test context (`en kısa zamanda görüşürüz`)
        let id_en = add(&mut w, "en", 950, 950, 950, 800, 0);
        let id_kisa = add(&mut w, "kısa", 850, 850, 880, 700, 0);
        let id_zamanda = add(&mut w, "zamanda", 860, 860, 890, 650, 0);
        let id_gorusuruz = add(&mut w, "görüşürüz", 750, 920, 400, 500, 0);
        let id_donus = add(&mut w, "dönüş", 700, 600, 920, 650, 0);

        // N-grams (v2 log-linear Kneser-Ney probabilities via `encode_prob_q16`)
        use model_format::encode_prob_q16;
        w.add_trigram(TrigramInput {
            w1: id_cok,
            w2: id_guzel,
            next_word: id_oldu,
            score_q16: encode_prob_q16(0.85),
            domain_flags: DOMAIN_ALL,
        });
        w.add_trigram(TrigramInput {
            w1: id_trafik,
            w2: id_kazasinda,
            next_word: id_oldu_die,
            score_q16: encode_prob_q16(0.85),
            domain_flags: DOMAIN_ALL,
        });
        w.add_bigram(BigramInput {
            w1: id_bu,
            next_word: id_kitabi,
            score_q16: encode_prob_q16(0.75),
            domain_flags: DOMAIN_ALL,
        });
        w.add_bigram(BigramInput {
            w1: id_bu,
            next_word: id_agaci,
            score_q16: encode_prob_q16(0.75),
            domain_flags: DOMAIN_ALL,
        });
        w.add_bigram(BigramInput {
            w1: id_bu,
            next_word: id_burnu,
            score_q16: encode_prob_q16(0.75),
            domain_flags: DOMAIN_ALL,
        });

        // Formal vs Chat bigrams after `bilgilerinize`
        w.add_bigram(BigramInput {
            w1: id_bilgilerinize,
            next_word: id_sunarim,
            score_q16: encode_prob_q16(0.92),
            domain_flags: DOMAIN_FORMAL,
        });
        w.add_bigram(BigramInput {
            w1: id_bilgilerinize,
            next_word: id_attim,
            score_q16: encode_prob_q16(0.92),
            domain_flags: DOMAIN_CHAT,
        });

        // 4-grams after `en kısa zamanda`
        w.add_fourgram(FourgramInput {
            w1: id_en,
            w2: id_kisa,
            w3: id_zamanda,
            next_word: id_donus,
            score_q16: encode_prob_q16(0.82),
            domain_flags: DOMAIN_FORMAL | DOMAIN_TECH,
        });
        w.add_fourgram(FourgramInput {
            w1: id_en,
            w2: id_kisa,
            w3: id_zamanda,
            next_word: id_gorusuruz,
            score_q16: encode_prob_q16(0.82),
            domain_flags: DOMAIN_CHAT,
        });

        // Flat uniform high-entropy bigrams after `belirsiz`
        for &wid in &flat_words {
            w.add_bigram(BigramInput {
                w1: id_belirsiz,
                next_word: wid,
                score_q16: 12000,
                domain_flags: DOMAIN_ALL,
            });
        }

        // ASCII deasciifier mappings
        w.add_ascii_mapping(
            "oldu",
            vec![
                AsciiTargetEntry {
                    word_id: id_oldu,
                    prior_q16: 50000,
                    domain_flags: DOMAIN_ALL,
                },
                AsciiTargetEntry {
                    word_id: id_oldu_die,
                    prior_q16: 22000,
                    domain_flags: DOMAIN_ALL,
                },
            ],
        );
        w.add_ascii_mapping(
            "cok",
            vec![AsciiTargetEntry {
                word_id: id_cok,
                prior_q16: 62000,
                domain_flags: DOMAIN_ALL,
            }],
        );
        w.add_ascii_mapping(
            "tesekkurler",
            vec![AsciiTargetEntry {
                word_id: id_tesekkurler,
                prior_q16: 60000,
                domain_flags: DOMAIN_ALL,
            }],
        );

        w.write_to_dir(dir.path()).expect("write_to_dir");
        let engine = TurkishNlpEngine::open(dir.path()).expect("open engine");
        (dir, engine)
    }

    #[test]
    fn turkish_dotted_and_dotless_i_prefix_search_and_case_preservation() {
        let (_dir, engine) = build_test_engine();

        // Title case dotted İ: "İstanb" -> AppendSuffix("ul")
        let st1 = InputState::from_text("İstanb");
        let s1 = engine
            .suggest(&st1, AppCategory::General, true)
            .expect("should suggest İstanbul");
        assert_eq!(
            s1,
            Suggestion::AppendSuffix {
                suffix: "ul".into(),
                confidence: s1.confidence(),
                source: SuggestionSource::Lexicon,
            }
        );

        // ALL CAPS dotted İ: "İSTANB" -> AppendSuffix("UL")
        let st2 = InputState::from_text("İSTANB");
        let s2 = engine
            .suggest(&st2, AppCategory::General, true)
            .expect("should suggest İSTANBUL");
        assert_eq!(
            s2,
            Suggestion::AppendSuffix {
                suffix: "UL".into(),
                confidence: s2.confidence(),
                source: SuggestionSource::Lexicon,
            }
        );

        // Dotless I: "Iş" -> "Işık" (AppendSuffix("ık"))
        let st3 = InputState::from_text("Iş");
        let s3 = engine
            .suggest(&st3, AppCategory::General, true)
            .expect("should suggest Işık");
        assert_eq!(
            s3,
            Suggestion::AppendSuffix {
                suffix: "ık".into(),
                confidence: s3.confidence(),
                source: SuggestionSource::Lexicon,
            }
        );

        // ALL CAPS dotless I: "IŞ" -> "IŞIK" (AppendSuffix("IK"))
        let st4 = InputState::from_text("IŞ");
        let s4 = engine
            .suggest(&st4, AppCategory::General, true)
            .expect("should suggest IŞIK");
        assert_eq!(
            s4,
            Suggestion::AppendSuffix {
                suffix: "IK".into(),
                confidence: s4.confidence(),
                source: SuggestionSource::Lexicon,
            }
        );
    }

    #[test]
    fn consonant_softening_and_vowel_drop_emit_replace_current_word_never_invalid_append() {
        let (_dir, engine) = build_test_engine();

        // "bu kitap" -> expects "kitabı" via ReplaceCurrentWord(1, "bı"), NEVER AppendSuffix("ı")
        let st_kitap = InputState::from_text("bu kitap");
        let cands = engine.suggest_candidates(&st_kitap, AppCategory::General, true, 5);
        assert!(
            !cands.iter().any(|c| matches!(
                c,
                Suggestion::AppendSuffix { suffix, .. } if suffix == "ı"
            )),
            "must never emit invalid AppendSuffix(\"ı\") for kitap: {cands:?}"
        );
        let top = cands.first().expect("should suggest kitabı");
        assert_eq!(
            top,
            &Suggestion::ReplaceCurrentWord {
                backspaces: 1,
                replacement: "bı".into(),
                display: "kitabı".into(),
                confidence: top.confidence(),
                source: SuggestionSource::Morphology,
            }
        );

        // "bu ağaç" -> "ağacı" as ReplaceCurrentWord(1, "cı")
        let st_agac = InputState::from_text("bu ağaç");
        let top_agac = engine
            .suggest(&st_agac, AppCategory::General, true)
            .expect("should suggest ağacı");
        assert_eq!(
            top_agac,
            Suggestion::ReplaceCurrentWord {
                backspaces: 1,
                replacement: "cı".into(),
                display: "ağacı".into(),
                confidence: top_agac.confidence(),
                source: SuggestionSource::Morphology,
            }
        );

        // "bu burun" -> "burnu" as ReplaceCurrentWord(2, "nu")
        let st_burun = InputState::from_text("bu burun");
        let top_burun = engine
            .suggest(&st_burun, AppCategory::General, true)
            .expect("should suggest burnu");
        assert_eq!(
            top_burun,
            Suggestion::ReplaceCurrentWord {
                backspaces: 2,
                replacement: "nu".into(),
                display: "burnu".into(),
                confidence: top_burun.confidence(),
                source: SuggestionSource::Morphology,
            }
        );
    }

    #[test]
    fn contextual_deasciifier_disambiguates_oldu_vs_oldu_and_restores_cok() {
        let (_dir, engine) = build_test_engine();

        // 1. "çok güzel " + "oldu" -> ranks oldu > öldü, so NO replacement emitted
        let prev_good = vec!["çok".into(), "güzel".into()];
        let ranked_good = rank_deasciify_candidates(
            engine.reader(),
            "oldu",
            &prev_good,
            AppCategory::General,
            None,
        );
        assert_eq!(ranked_good.len(), 2);
        assert_eq!(ranked_good[0].word, "oldu");
        assert_eq!(ranked_good[1].word, "öldü");
        assert!(ranked_good[0].score > ranked_good[1].score);
        assert!(deasciify_word(
            engine.reader(),
            "oldu",
            &prev_good,
            AppCategory::General,
            None,
            0.30
        )
        .is_none());

        // 2. "trafik kazasında " + "oldu" -> ranks öldü > oldu, emits ReplaceCurrentWord("öldü")
        let prev_crash = vec!["trafik".into(), "kazasında".into()];
        let ranked_crash = rank_deasciify_candidates(
            engine.reader(),
            "oldu",
            &prev_crash,
            AppCategory::General,
            None,
        );
        assert_eq!(ranked_crash[0].word, "öldü");
        assert!(ranked_crash[0].score > ranked_crash[1].score);

        let st_crash = InputState::from_text("trafik kazasında oldu");
        let sugg_crash = engine
            .suggest(&st_crash, AppCategory::General, true)
            .expect("should replace oldu with öldü");
        assert_eq!(
            sugg_crash,
            Suggestion::ReplaceCurrentWord {
                backspaces: 4,
                replacement: "öldü".into(),
                display: "öldü".into(),
                confidence: sugg_crash.confidence(),
                source: SuggestionSource::Deasciifier,
            }
        );

        // 3. "cok" -> ReplaceCurrentWord("çok"), preserving case for "Cok" -> "Çok"
        let st_cok = InputState::from_text("cok");
        let sugg_cok = engine
            .suggest(&st_cok, AppCategory::General, true)
            .expect("should restore cok -> çok");
        assert_eq!(
            sugg_cok,
            Suggestion::ReplaceCurrentWord {
                backspaces: 3,
                replacement: "çok".into(),
                display: "çok".into(),
                confidence: sugg_cok.confidence(),
                source: SuggestionSource::Deasciifier,
            }
        );

        let st_cap = InputState::from_text("Cok");
        let sugg_cap = engine
            .suggest(&st_cap, AppCategory::General, true)
            .expect("should restore Cok -> Çok");
        assert_eq!(
            sugg_cap,
            Suggestion::ReplaceCurrentWord {
                backspaces: 3,
                replacement: "Çok".into(),
                display: "Çok".into(),
                confidence: sugg_cap.confidence(),
                source: SuggestionSource::Deasciifier,
            }
        );

        // 4. When deasciify_enabled == false, "cok" does not trigger deasciifier
        assert!(engine
            .suggest(&st_cok, AppCategory::General, false)
            .is_none());
    }

    #[test]
    fn apostrophe_tech_suffixes_and_domain_scoring() {
        let (_dir, engine) = build_test_engine();

        // "docker'" -> AppendSuffix("ı") (and "da" among top candidates)
        let st_docker = InputState::from_text("docker'");
        let docker_cands = engine.suggest_candidates(&st_docker, AppCategory::Tech, true, 5);
        assert!(
            docker_cands.iter().any(|c| matches!(
                c,
                Suggestion::AppendSuffix { suffix, .. } if suffix == "ı"
            )),
            "docker' should suggest 'ı': {docker_cands:?}"
        );
        assert!(
            docker_cands.iter().any(|c| matches!(
                c,
                Suggestion::AppendSuffix { suffix, .. } if suffix == "da"
            )),
            "docker' should suggest 'da': {docker_cands:?}"
        );

        // "PR'" -> pure morphological fallback AppendSuffix("ı") keeping lowercase suffix after '
        let st_pr = InputState::from_text("PR'");
        let pr_sugg = engine
            .suggest(&st_pr, AppCategory::Tech, true)
            .expect("PR' should suggest 'ı'");
        assert_eq!(
            pr_sugg,
            Suggestion::AppendSuffix {
                suffix: "ı".into(),
                confidence: pr_sugg.confidence(),
                source: SuggestionSource::Morphology,
            }
        );

        // "API'" and "GitHub'" -> phonetic English tech apostrophe suffixing
        let st_api = InputState::from_text("API'");
        let api_cands = engine.suggest_candidates(&st_api, AppCategory::Tech, true, 5);
        assert!(
            api_cands.iter().any(|c| matches!(
                c,
                Suggestion::AppendSuffix { suffix, .. } if suffix == "ı"
            )),
            "API' should suggest 'ı': {api_cands:?}"
        );
        let st_gh = InputState::from_text("GitHub'");
        let gh_sugg = engine
            .suggest(&st_gh, AppCategory::Tech, true)
            .expect("GitHub' should suggest 'ta'");
        assert_eq!(
            gh_sugg,
            Suggestion::AppendSuffix {
                suffix: "ta".into(),
                confidence: gh_sugg.confidence(),
                source: SuggestionSource::Morphology,
            }
        );

        // Formal Email vs Chat domain scoring: "bilgilerinize "
        let st_email = InputState::from_text("bilgilerinize ");
        let email_sugg = engine
            .suggest(&st_email, AppCategory::Email, true)
            .expect("Email should predict sunarım");
        assert_eq!(email_sugg.display_text(), "sunarım");

        let chat_sugg = engine
            .suggest(&st_email, AppCategory::Chat, true)
            .expect("Chat should predict attım");
        assert_eq!(chat_sugg.display_text(), "attım");

        // 4-gram domain scoring: "en kısa zamanda "
        let st_fg = InputState::from_text("en kısa zamanda ");
        assert_eq!(
            engine
                .suggest(&st_fg, AppCategory::Email, true)
                .expect("Email 4-gram")
                .display_text(),
            "dönüş"
        );
        assert_eq!(
            engine
                .suggest(&st_fg, AppCategory::Chat, true)
                .expect("Chat 4-gram")
                .display_text(),
            "görüşürüz"
        );
    }

    #[test]
    fn confidence_and_entropy_gating_suppresses_unknown_or_flat_context() {
        let (_dir, engine) = build_test_engine();

        // Unknown preceding word -> None
        let st_unknown = InputState::from_text("bilinmeyenkelime ");
        assert!(engine
            .suggest(&st_unknown, AppCategory::General, true)
            .is_none());

        // High-entropy flat 8-way uniform distribution -> None
        let st_flat = InputState::from_text("belirsiz ");
        assert!(engine
            .suggest(&st_flat, AppCategory::General, true)
            .is_none());

        // Desynced state -> None
        let mut st_desync = InputState::from_text("İstanb");
        st_desync.mark_desync();
        assert!(engine
            .suggest(&st_desync, AppCategory::General, true)
            .is_none());

        // After sentence boundary period + space -> None
        let st_period = InputState::from_text("bilgilerinize. ");
        assert!(engine
            .suggest(&st_period, AppCategory::Email, true)
            .is_none());
    }

    #[test]
    fn style_profile_boost_influences_ranking() {
        let (_dir, engine) = build_test_engine();
        let st = InputState::from_text("en kısa zamanda ");

        // Without style boost, Email picks "dönüş"
        assert_eq!(
            engine
                .suggest_with_style(&st, AppCategory::Email, true, None)
                .expect("email suggestion")
                .display_text(),
            "dönüş"
        );

        // With strong user style boost on "görüşürüz", it overrides
        let style = MockStyleProfile {
            boosted_word: "görüşürüz".into(),
            boost_value: 3.0,
        };
        let boosted = engine
            .suggest_with_style(&st, AppCategory::Email, true, Some(&style))
            .expect("boosted suggestion");
        assert_eq!(boosted.display_text(), "görüşürüz");
        assert_eq!(boosted.source(), SuggestionSource::StyleProfile);
    }

    #[test]
    fn from_reader_and_p95_latency_under_3ms() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        let id_ist = w
            .add_word(VocabEntry {
                word: "istanbul".into(),
                general_ppm: 900,
                chat_ppm: 850,
                formal_ppm: 900,
                tech_ppm: 500,
                flags: IS_PROPER_NOUN,
            })
            .unwrap();
        let id_guzel = w
            .add_word(VocabEntry {
                word: "güzel".into(),
                general_ppm: 850,
                chat_ppm: 900,
                formal_ppm: 800,
                tech_ppm: 400,
                flags: 0,
            })
            .unwrap();
        w.add_bigram(BigramInput {
            w1: id_ist,
            next_word: id_guzel,
            score_q16: model_format::encode_prob_q16(0.85),
            domain_flags: DOMAIN_ALL,
        });
        w.write_to_dir(dir.path()).unwrap();

        let reader = ModelBundleReader::open(dir.path()).unwrap();
        let engine = TurkishNlpEngine::from_reader(reader);

        let st_a = InputState::from_text("İstanb");
        let st_b = InputState::from_text("istanbul ");

        let mut latencies_us = Vec::with_capacity(200);
        for i in 0..200 {
            let t0 = Instant::now();
            let res = if i % 2 == 0 {
                engine.suggest(&st_a, AppCategory::General, true)
            } else {
                engine.suggest(&st_b, AppCategory::General, true)
            };
            assert!(res.is_some());
            latencies_us.push(t0.elapsed().as_micros());
        }
        latencies_us.sort_unstable();
        let p95_us = latencies_us[(latencies_us.len() * 95) / 100];
        assert!(
            p95_us < 3_000,
            "P95 latency {p95_us}us exceeded 3000us budget"
        );
    }

    #[test]
    fn what_is_typed_twice_in_a_session_is_offered_again() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        w.add_word(VocabEntry {
            word: "proje".into(),
            general_ppm: 900,
            chat_ppm: 900,
            formal_ppm: 900,
            tech_ppm: 900,
            flags: 0,
        })
        .unwrap();
        w.write_to_dir(dir.path()).unwrap();
        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        // None of these words is in the dictionary.
        let write_once = || {
            for text in ["zargon ", "zargon velibor ", "zargon velibor mitrasko "] {
                let _ = engine.suggest(&InputState::from_text(text), AppCategory::General, true);
            }
        };
        let next = |text: &str| -> Option<String> {
            engine
                .predict_next_word_top_k(&InputState::from_text(text), AppCategory::General, None, 1)
                .first()
                .map(|s| s.display_text().trim().to_string())
        };
        let word_end = |text: &str| -> Option<String> {
            engine
                .word_ends_top_k(&InputState::from_text(text), AppCategory::General, true, None, 5)
                .iter()
                .map(|s| s.display_text().to_string())
                .find(|s| s == "asko")
        };

        write_once();
        assert_eq!(next("zargon velibor "), None);
        assert_eq!(word_end("sonra mitr"), None);
        write_once();
        assert_eq!(next("zargon velibor ").as_deref(), Some("mitrasko"));
        assert_eq!(word_end("sonra mitr").as_deref(), Some("asko"));
        engine.clear_session_cache();
        assert_eq!(next("zargon velibor "), None);
    }

    #[test]
    fn the_session_remembers_no_part_of_an_address() {
        let seen = |text: &str| finished_words_lower(InputState::from_text(text).finished_text());
        assert_eq!(seen("bana Kerem'i sor"), ["bana", "kerem'i"]);
        assert_eq!(seen("Tamam. sonra geldim, "), ["sonra", "geldim"]);
        assert_eq!(seen("bana ayse.yil"), ["bana"]);
        assert!(seen("bana ayse.yilmaz@ornek.com ").is_empty());
        assert_eq!(seen("bana ayse.yilmaz@ornek.com yaz "), ["yaz"]);
        for text in [
            "WhatsApp şifrem kirazli77 ",
            "Yeni şifrem değişti! kirazli77 ",
            " kirazli77 ",
        ] {
            assert!(!seen(text).contains(&"kirazli77".to_string()), "{text}");
        }
    }

    #[test]
    fn a_word_taken_back_leaves_no_trace_in_the_session() {
        let observe = |cache: &mut SessionRecencyCache, text: &str| cache.observe_finished(text);
        let state = |c: &SessionRecencyCache| {
            let sorted = |m: &HashMap<String, (u64, u32)>| -> BTreeMap<String, u32> {
                m.iter().map(|(w, (_, n))| (w.clone(), *n)).collect()
            };
            let pairs: BTreeMap<_, _> =
                c.recent_bigrams.iter().filter(|(_, m)| !m.is_empty()).map(|(k, m)| (k.clone(), sorted(m))).collect();
            let triples: BTreeMap<_, _> =
                c.recent_trigrams.iter().filter(|(_, m)| !m.is_empty()).map(|(k, m)| (k.clone(), sorted(m))).collect();
            (sorted(&c.recent_unigrams), c.repeated_unigrams.clone(), pairs, triples, c.bigram_count, c.trigram_count)
        };
        let mut cache = SessionRecencyCache::default();
        for text in ["dün ", "dün hatli ", "dün hatli kale ", "bu ", "bu dün ", "bu dün hatli "] {
            observe(&mut cache, text);
        }
        let before = state(&cache);
        for word in ["kale", "yeni"] {
            observe(&mut cache, &format!("bu dün hatli {word} "));
            cache.take_back("baska");
            cache.take_back(word);
            assert_eq!(state(&cache), before, "{word}");
            // The word in front of it is still there and does not count again.
            observe(&mut cache, "bu dün hatli ");
            assert_eq!(state(&cache), before, "{word}");
        }
    }

    #[test]
    fn a_password_typed_in_this_session_is_not_offered_again() {
        let dir = TempDir::new().expect("tempdir");
        ModelBundleWriter::new().write_to_dir(dir.path()).unwrap();
        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        // Asked after every letter and space, as while typing.
        let write = |text: &str| {
            let mut state = InputState::new();
            for ch in text.chars() {
                state.push_char(ch);
                if ch.is_alphanumeric() || ch == ' ' {
                    let _ = engine.suggest(&state, AppCategory::General, true);
                }
            }
        };
        let offered = |text: &str| -> Vec<String> {
            let state = InputState::from_text(text);
            let app = AppCategory::General;
            let mut all = engine.word_ends_top_k(&state, app, true, None, 5);
            all.extend(engine.predict_next_word_top_k(&state, app, None, 5));
            all.iter().map(|s| s.display_text().trim().to_string()).collect()
        };

        for text in [
            "yeni şifrem kirazli77 oldu ",
            "Yeni şifrem değişti! kirazli77 oldu ",
            "WhatsApp şifrem kirazli77 oldu ",
            "bana kirazli77@ornek.com yaz ",
            "yarın kirazli77#Agac. gel ",
            // A click behind "şifrem:", which was not read.
            " kirazli77 oldu ",
        ] {
            engine.clear_session_cache();
            for _ in 0..3 {
                write(text);
            }
            // Its first letters bring it back, and so do the words that stood in front of it.
            let before = text.split("kirazli77").next().unwrap();
            for asked in ["sonra kiraz", before] {
                let found = offered(asked);
                assert!(!found.iter().any(|w| w.contains("li77")), "{text}: {asked} -> {found:?}");
            }
        }

        // What stands before an accepted word may still become an address: the space behind it is
        // only assumed, to ask for the next word.
        engine.clear_session_cache();
        let accept = |text: &str| {
            let mut chained = InputState::from_text(text);
            chained.push_assumed_space();
            let _ = engine.suggest(&chained, AppCategory::General, true);
        };
        for _ in 0..3 {
            accept("yarın kirazli77.merhaba");
            write("yarın kirazli77.merhaba@ornek.com ");
        }
        assert_eq!(offered("yarın kirazli77 "), [""; 0]);

        // Everyday words are offered as before, also next to marks and in front of an address.
        for text in ["dün zargonla geldim, ", "(dün) zargonla ayse@ornek.com ", " bak dün zargonla "] {
            engine.clear_session_cache();
            for _ in 0..2 {
                write(text);
            }
            assert_eq!(offered("sonra zarg"), ["onla"], "{text}");
        }
        engine.clear_session_cache();
        for _ in 0..2 {
            accept("dün zargonla");
            write("bak ");
        }
        assert_eq!(offered("sonra zarg"), ["onla"], "accepted, then Enter");
    }

    #[test]
    fn a_word_typed_again_and_again_stays_offered_and_a_password_between_never_is() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        let mut add = |word: &str, ppm| {
            w.add_word(VocabEntry {
                word: word.into(),
                general_ppm: ppm,
                chat_ppm: ppm,
                formal_ppm: ppm,
                tech_ppm: ppm,
                flags: 0,
            })
            .unwrap()
        };
        let good_morning = add("günaydın", 600);
        let friends = add("arkadaşlar", 600);
        for (word, ppm) in [("demokratik", 320), ("demokrasi", 250), ("demokrasinin", 200)] {
            add(word, ppm);
        }
        w.add_bigram(BigramInput {
            w1: good_morning,
            next_word: friends,
            score_q16: model_format::encode_prob_q16(0.40),
            domain_flags: DOMAIN_ALL,
        });
        w.write_to_dir(dir.path()).unwrap();

        // The model that is shipped is not part of the repository.
        let shipped = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/model");
        for model in [dir.path(), &shipped] {
            let Ok(engine) = TurkishNlpEngine::open(model) else {
                assert_eq!(model, shipped);
                continue;
            };
            // Asked with every key, as while typing. Returns all that was offered at each key.
            let write = |text: &str| -> Vec<(String, Option<String>)> {
                let mut state = InputState::new();
                text.chars()
                    .map(|ch| {
                        state.push_char(ch);
                        let offered = engine.suggest(&state, AppCategory::General, true);
                        (state.buffer().to_string(), offered.map(|s| s.display_text().to_string()))
                    })
                    .collect()
            };
            for round in 1..=4 {
                let offered = write("günaydın demokratik ");
                let (_, at_demokr) = offered.iter().find(|(typed, _)| typed.ends_with("demokr")).unwrap();
                assert_eq!(at_demokr.as_deref(), Some("atik"), "round {round}, {model:?}");

                for text in ["yeni şifrem demokrkale77 oldu ", "günaydın demokrkale77#Agac. gel "] {
                    for (typed, offer) in write(text) {
                        assert!(!offer.is_some_and(|o| o.contains("le77")), "round {round}: {typed}");
                    }
                }
                for asked in ["sonra demokrk", "günaydın demokrk"] {
                    let state = InputState::from_text(asked);
                    let found = engine.word_ends_top_k(&state, AppCategory::General, true, None, 5);
                    assert!(!found.iter().any(|s| s.display_text().contains("77")), "{asked}: {found:?}");
                }
            }
        }
    }

    #[test]
    fn the_session_keeps_no_word_while_remembering_is_off() {
        let dir = TempDir::new().expect("tempdir");
        ModelBundleWriter::new().write_to_dir(dir.path()).unwrap();
        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        let write_twice = || {
            for text in ["dün zargonla ", "dün zargonla geldim ", "bak zargonla "] {
                let _ = engine.suggest(&InputState::from_text(text), AppCategory::General, true);
            }
        };
        let offered = || {
            let state = InputState::from_text("sonra zarg");
            engine.word_ends_top_k(&state, AppCategory::General, true, None, 5).len()
        };
        let remember = |on| SuggestionEngine::set_remembering(&engine, on);
        remember(false);
        write_twice();
        assert_eq!(offered(), 0);
        remember(true);
        assert_eq!(offered(), 0, "nor does it come back later");
        write_twice();
        assert_eq!(offered(), 1);
        remember(false);
        assert_eq!(offered(), 0, "what was kept is gone");
    }

    #[test]
    fn session_recency_cache_boosts_recently_typed_word_and_clears() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        let id_k8s = w
            .add_word(VocabEntry {
                word: "kubernetes".into(),
                general_ppm: 900,
                chat_ppm: 900,
                formal_ppm: 900,
                tech_ppm: 900,
                flags: 0,
            })
            .unwrap();
        let id_k8 = w
            .add_word(VocabEntry {
                word: "kubernet".into(),
                general_ppm: 900,
                chat_ppm: 900,
                formal_ppm: 900,
                tech_ppm: 900,
                flags: 0,
            })
            .unwrap();
        let id_ile = w
            .add_word(VocabEntry {
                word: "ile".into(),
                general_ppm: 900,
                chat_ppm: 900,
                formal_ppm: 900,
                tech_ppm: 900,
                flags: 0,
            })
            .unwrap();
        // Equal bigram probabilities after `ile`: tie without session recency, broken by recency.
        w.add_bigram(BigramInput {
            w1: id_ile,
            next_word: id_k8s,
            score_q16: model_format::encode_prob_q16(0.45),
            domain_flags: DOMAIN_ALL,
        });
        w.add_bigram(BigramInput {
            w1: id_ile,
            next_word: id_k8,
            score_q16: model_format::encode_prob_q16(0.45),
            domain_flags: DOMAIN_ALL,
        });
        w.write_to_dir(dir.path()).unwrap();

        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        // Record bigram ("ile", "kubernetes") in session history
        let _ = engine.suggest(
            &InputState::from_text("ile kubernetes "),
            AppCategory::General,
            true,
        );

        let cands = engine.predict_next_word_top_k(
            &InputState::from_text("ile "),
            AppCategory::General,
            None,
            2,
        );
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].display_text(), "kubernetes");
        assert!(cands[0].confidence() > cands[1].confidence());

        engine.clear_session_cache();
        let after_clear = engine.predict_next_word_top_k(
            &InputState::from_text("ile "),
            AppCategory::General,
            None,
            2,
        );
        assert_eq!(after_clear.len(), 2);
        // Without recency boost, both have identical probabilities (tie broken alphabetically: "kubernet")
        assert!((after_clear[0].confidence() - after_clear[1].confidence()).abs() < 1e-4);
    }

    #[test]
    fn two_word_phrase_suggestion_emitted_when_cumulative_confidence_high() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        let id_cok = w
            .add_word(VocabEntry {
                word: "çok".into(),
                general_ppm: 900,
                chat_ppm: 900,
                formal_ppm: 900,
                tech_ppm: 600,
                flags: 0,
            })
            .unwrap();
        let id_tesekkur = w
            .add_word(VocabEntry {
                word: "teşekkür".into(),
                general_ppm: 850,
                chat_ppm: 850,
                formal_ppm: 900,
                tech_ppm: 500,
                flags: 0,
            })
            .unwrap();
        let id_ederim = w
            .add_word(VocabEntry {
                word: "ederim".into(),
                general_ppm: 850,
                chat_ppm: 850,
                formal_ppm: 900,
                tech_ppm: 500,
                flags: 0,
            })
            .unwrap();

        w.add_bigram(BigramInput {
            w1: id_cok,
            next_word: id_tesekkur,
            score_q16: model_format::encode_prob_q16(0.92),
            domain_flags: DOMAIN_ALL,
        });
        w.add_bigram(BigramInput {
            w1: id_tesekkur,
            next_word: id_ederim,
            score_q16: model_format::encode_prob_q16(0.94),
            domain_flags: DOMAIN_ALL,
        });
        w.add_trigram(TrigramInput {
            w1: id_cok,
            w2: id_tesekkur,
            next_word: id_ederim,
            score_q16: model_format::encode_prob_q16(0.95),
            domain_flags: DOMAIN_ALL,
        });
        w.write_to_dir(dir.path()).unwrap();

        let engine = TurkishNlpEngine::open(dir.path()).unwrap();
        let cands = engine.suggest_candidates_with_style(
            &InputState::from_text("çok "),
            AppCategory::Email,
            true,
            None,
            3,
        );
        assert!(
            cands
                .iter()
                .any(|c| c.display_text() == "teşekkür ederim"),
            "expected 2-word phrase 'teşekkür ederim' in candidates, got {cands:?}"
        );
    }

    #[test]
    fn incomplete_prefix_ending_in_p_c_t_k_is_not_blocked_by_softening_filter() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        for (word, ppm) in [
            ("teşekkür", 900),
            ("başbakan", 880),
            ("matematik", 860),
            ("kitap", 900),
            ("kitabı", 850),
            ("kitapı", 200),
        ] {
            w.add_word(VocabEntry {
                word: word.into(),
                general_ppm: ppm,
                chat_ppm: ppm,
                formal_ppm: ppm,
                tech_ppm: ppm,
                flags: 0,
            })
            .unwrap();
        }
        w.write_to_dir(dir.path()).unwrap();
        let engine = TurkishNlpEngine::open(dir.path()).unwrap();

        // Incomplete prefixes ending in k/t must still suggest vowel-continuing words!
        let s1 = engine
            .suggest(&InputState::from_text("teşekk"), AppCategory::General, true)
            .expect("teşekk should suggest teşekkür");
        assert_eq!(s1.display_text(), "ür");

        let s2 = engine
            .suggest(&InputState::from_text("başbak"), AppCategory::General, true)
            .expect("başbak should suggest başbakan");
        assert_eq!(s2.display_text(), "an");

        let s3 = engine
            .suggest(&InputState::from_text("matemat"), AppCategory::General, true)
            .expect("matemat should suggest matematik");
        assert_eq!(s3.display_text(), "ik");

        // Complete stem `kitap` with mutated counterpart `kitabı` must still block invalid `kitapı`.
        let cands = engine.suggest_candidates(
            &InputState::from_text("kitap"),
            AppCategory::General,
            true,
            5,
        );
        assert!(
            !cands.iter().any(|c| matches!(
                c,
                Suggestion::AppendSuffix { suffix, .. } if suffix == "ı"
            )),
            "kitap must still block unsoftened AppendSuffix(\"ı\"): {cands:?}"
        );
    }

    #[test]
    fn skipped_min_gain_stem_retains_bayes_denominator_mass() {
        let dir = TempDir::new().expect("tempdir");
        let mut w = ModelBundleWriter::new();
        for (word, ppm) in [
            ("ankara", 950),
            ("ankara'da", 300),
            ("ankara'ya", 200),
            ("ankara'nın", 200),
        ] {
            w.add_word(VocabEntry {
                word: word.into(),
                general_ppm: ppm,
                chat_ppm: ppm,
                formal_ppm: ppm,
                tech_ppm: ppm,
                flags: 0,
            })
            .unwrap();
        }
        w.write_to_dir(dir.path()).unwrap();
        let engine = TurkishNlpEngine::open(dir.path()).unwrap();

        // `ankara` is skipped for `< min_completion_gain` on `ankar`, but retaining its mass in
        // the Bayes denominator prevents ungrounded `ankara'da` from dominating artificially.
        let (_, diag) = engine.diagnose_with_style(
            &InputState::from_text("ankar"),
            AppCategory::General,
            true,
            None,
            3,
        );
        let top_conf = diag.candidates.first().map(|c| c.1).unwrap_or(0.0);
        assert!(
            top_conf < 0.34,
            "ankara'da posterior ({top_conf:.2}) should stay below threshold when high-freq `ankara` mass is retained"
        );
    }

    #[test]
    fn v2_single_rejection_softens_and_second_rejection_suppresses() {
        let base = 0.002_f32;
        // Single unigram rejection (~ -0.243) softens proportionally rather than zeroing out.
        let after_one = apply_v2_style_boost(base, -0.243, 0.25);
        assert!(
            (after_one - base * 0.70).abs() < 1e-6,
            "1st reject should soften to 0.70x, got {after_one}"
        );
        // Second rejection (~ -0.385) strongly suppresses (< 0.08x).
        let after_two = apply_v2_style_boost(base, -0.385, 0.25);
        assert!(
            after_two < base * 0.08,
            "2nd reject should strongly suppress (<0.08x), got {after_two}"
        );
        // Positive boosts stay additive.
        let boosted = apply_v2_style_boost(base, 0.40, 0.25);
        assert!((boosted - (base + 0.10)).abs() < 1e-6);
    }
}
