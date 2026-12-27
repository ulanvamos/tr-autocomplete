//! Contextual Turkish deasciifier backed by `tr_ascii.fst`, `tr_ascii_targets.bin`,
//! CSR N-grams (Stupid Backoff `alpha = 0.4`), domain lexicon scores, and user style profile.

use core_types::{
    ascii_fold_tr, normalize_apostrophes, tr_to_lowercase, AppCategory, StyleProfileStore,
    Suggestion, SuggestionSource,
};
use model_format::ModelBundleReader;

use crate::engine::{domain_multiplier, NgramContext, DEFAULT_STUPID_BACKOFF_ALPHA};
use crate::morphology::{
    build_suggestion_for_target, preserve_turkish_case_apostrophe_aware,
};

/// A single scored diacritic restoration candidate returned by [`rank_deasciify_candidates`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedDeasciifyCandidate {
    pub word_id: u32,
    pub word: String,
    pub score: f32,
    pub confidence: f32,
    pub matched_ngram_order: u8,
}

/// Ranks up to 4 Turkish diacritic candidates from `tr_ascii.fst` + `tr_ascii_targets.bin`
/// using preceding context (`fourgrams -> trigrams -> bigrams` via Stupid Backoff `alpha = 0.4`),
/// domain-weighted [`model_format::LexiconMeta::score_for`], and optional [`StyleProfileStore`].
pub fn rank_deasciify_candidates(
    reader: &ModelBundleReader,
    typed_word: &str,
    prev_words: &[String],
    app: AppCategory,
    style: Option<&dyn StyleProfileStore>,
) -> Vec<RankedDeasciifyCandidate> {
    rank_deasciify_candidates_with_alpha(
        reader,
        typed_word,
        prev_words,
        app,
        style,
        DEFAULT_STUPID_BACKOFF_ALPHA,
    )
}

/// Same as [`rank_deasciify_candidates`] with an explicit Stupid Backoff `alpha`.
pub fn rank_deasciify_candidates_with_alpha(
    reader: &ModelBundleReader,
    typed_word: &str,
    prev_words: &[String],
    app: AppCategory,
    style: Option<&dyn StyleProfileStore>,
    alpha: f32,
) -> Vec<RankedDeasciifyCandidate> {
    if typed_word.is_empty() {
        return Vec::new();
    }

    let typed_norm = normalize_apostrophes(typed_word);
    let typed_lower = tr_to_lowercase(&typed_norm);
    let ascii_key = ascii_fold_tr(&typed_lower);

    if reader.deasciify_raw(&ascii_key).is_empty() {
        return Vec::new();
    }

    let prev_lower: Vec<String> = prev_words.iter().map(|w| tr_to_lowercase(w)).collect();
    let ctx = NgramContext::from_prev_lower(reader, &prev_lower, alpha);
    rank_deasciify_candidates_with_context(
        reader,
        &typed_lower,
        &ascii_key,
        &prev_lower,
        &ctx,
        app,
        style,
        alpha,
    )
}

/// Fast internal entry point that reuses already-computed `typed_lower`, `ascii_key`, `prev_lower`,
/// and `NgramContext` from `TurkishNlpEngine::suggest_mid_word` with zero redundant FST/binary searches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_deasciify_candidates_with_context(
    reader: &ModelBundleReader,
    typed_lower: &str,
    ascii_key: &str,
    prev_lower: &[String],
    ctx: &NgramContext<'_>,
    app: AppCategory,
    style: Option<&dyn StyleProfileStore>,
    alpha: f32,
) -> Vec<RankedDeasciifyCandidate> {
    let raw_entries = reader.deasciify_raw(ascii_key);
    if raw_entries.is_empty() {
        return Vec::new();
    }

    let has_context = ctx.effective_top_order() >= 2;
    let unigram_backoff = if has_context {
        alpha.powi((ctx.effective_top_order() - 1) as i32)
    } else {
        0.0
    };

    let is_v2 = reader.ngram_version() >= 2;
    let mut ranked: Vec<RankedDeasciifyCandidate> = Vec::with_capacity(raw_entries.len() + 1);

    for cand in reader.deasciify_candidates_iter(ascii_key) {
        let meta_opt = reader.lookup_lexicon(cand.word);
        let p1 = meta_opt
            .map(|meta| ctx.kn_unigram_prob(cand.word_id, meta, app))
            .unwrap_or_else(|| reader.unigram_kn_prob(cand.word_id));
        let (kn_prob, kn_order) = ctx.kn_prob_and_order(cand.word_id, p1, app);
        let style_boost = style
            .map(|s| s.score_boost(app, prev_lower, cand.word))
            .unwrap_or(0.0);

        let (score, matched_order) = if is_v2 {
            let order_boost = if kn_order >= 3 {
                1.35
            } else if kn_order == 2 {
                1.15
            } else {
                1.0
            };
            let s = crate::engine::apply_v2_style_boost(
                kn_prob * order_boost * domain_multiplier(cand.domain_flags, app),
                style_boost,
                0.20,
            );
            (s, kn_order)
        } else {
            let prior =
                (cand.prior_q16 as f32 / 65535.0) * domain_multiplier(cand.domain_flags, app);
            let lex_score = meta_opt
                .map(|meta| meta.score_for(app) as f32 / 1023.0)
                .unwrap_or(0.0);
            let (ng_component, matched_order) = match ctx.score_candidate(cand.word_id, app) {
                Some((ng_score, order)) => {
                    let order_boost = if order >= 3 { 1.85 } else { 1.45 };
                    (
                        ((0.55 * kn_prob + 0.45 * ng_score) * order_boost).min(1.35),
                        order.max(kn_order),
                    )
                }
                None => (unigram_backoff * 0.35 * lex_score, 1),
            };
            let base_score = if has_context {
                0.72 * ng_component + 0.14 * prior + 0.14 * lex_score
            } else {
                0.55 * prior + 0.45 * lex_score
            };
            ((base_score + 0.20 * style_boost).max(0.0), matched_order)
        };

        ranked.push(RankedDeasciifyCandidate {
            word_id: cand.word_id,
            word: cand.word.to_owned(),
            score,
            confidence: 0.0,
            matched_ngram_order: matched_order,
        });
    }

    // If `typed_lower` itself is a valid word in the lexicon that was truncated out of the
    // top-4 `tr_ascii_targets.bin` slice, include it so we never overwrite a higher-scoring
    // valid ASCII-spelled Turkish word.
    if !ranked.iter().any(|c| c.word == typed_lower) {
        if let Some(meta) = reader.lookup_lexicon(typed_lower) {
            let p1 = ctx.kn_unigram_prob(meta.word_id, meta, app);
            let (kn_prob, kn_order) = ctx.kn_prob_and_order(meta.word_id, p1, app);
            let style_boost = style
                .map(|s| s.score_boost(app, prev_lower, typed_lower))
                .unwrap_or(0.0);

            let (score, matched_order) = if is_v2 {
                let order_boost = if kn_order >= 3 {
                    1.35
                } else if kn_order == 2 {
                    1.15
                } else {
                    1.0
                };
                (
                    crate::engine::apply_v2_style_boost(kn_prob * order_boost, style_boost, 0.20),
                    kn_order,
                )
            } else {
                let lex_score = meta.score_for(app) as f32 / 1023.0;
                let gen_score = meta.general_ppm as f32 / 1023.0;
                let prior = (0.75 * lex_score + 0.25 * gen_score).clamp(0.0, 1.0);
                let (ng_component, matched_order) = match ctx.score_candidate(meta.word_id, app) {
                    Some((ng_score, order)) => {
                        let order_boost = if order >= 3 { 1.85 } else { 1.45 };
                        (
                            ((0.55 * kn_prob + 0.45 * ng_score) * order_boost).min(1.35),
                            order.max(kn_order),
                        )
                    }
                    None => (unigram_backoff * 0.35 * lex_score, 1),
                };
                let base_score = if has_context {
                    0.72 * ng_component + 0.14 * prior + 0.14 * lex_score
                } else {
                    0.55 * prior + 0.45 * lex_score
                };
                ((base_score + 0.20 * style_boost).max(0.0), matched_order)
            };

            ranked.push(RankedDeasciifyCandidate {
                word_id: meta.word_id,
                word: typed_lower.to_owned(),
                score,
                confidence: 0.0,
                matched_ngram_order: matched_order,
            });
        }
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.matched_ngram_order.cmp(&a.matched_ngram_order))
            .then_with(|| a.word.cmp(&b.word))
    });

    let total_score: f32 = ranked.iter().map(|c| c.score).sum();
    for item in &mut ranked {
        let share = if total_score > 0.0 {
            if is_v2 {
                item.score / (total_score + 1e-6)
            } else {
                item.score / total_score
            }
        } else {
            0.0
        };
        item.confidence = if is_v2 {
            share.clamp(0.0, 1.0)
        } else {
            (item.score.clamp(0.0, 1.0) * share).sqrt().clamp(0.0, 1.0)
        };
    }

    ranked
}

/// Returns a `Suggestion::ReplaceCurrentWord` if contextual deasciification selects a Turkish
/// diacritic restoration that strictly improves on `typed_word`, preserves user capitalization
/// via [`core_types::preserve_turkish_case`], and never strips explicitly typed Turkish diacritics.
pub fn deasciify_word(
    reader: &ModelBundleReader,
    typed_word: &str,
    prev_words: &[String],
    app: AppCategory,
    style: Option<&dyn StyleProfileStore>,
    min_confidence: f32,
) -> Option<Suggestion> {
    deasciify_word_with_alpha(
        reader,
        typed_word,
        prev_words,
        app,
        style,
        min_confidence,
        DEFAULT_STUPID_BACKOFF_ALPHA,
    )
}

/// Same as [`deasciify_word`] with an explicit Stupid Backoff `alpha`.
pub fn deasciify_word_with_alpha(
    reader: &ModelBundleReader,
    typed_word: &str,
    prev_words: &[String],
    app: AppCategory,
    style: Option<&dyn StyleProfileStore>,
    min_confidence: f32,
    alpha: f32,
) -> Option<Suggestion> {
    let ranked =
        rank_deasciify_candidates_with_alpha(reader, typed_word, prev_words, app, style, alpha);
    let top = ranked.first()?;

    let typed_norm = normalize_apostrophes(typed_word);
    let typed_lower = tr_to_lowercase(&typed_norm);

    // No-op if the top-ranked candidate is already what the user typed.
    if top.word == typed_lower {
        return None;
    }

    // Never strip Turkish diacritics that the user deliberately typed.
    if !preserves_explicit_turkish_diacritics(&typed_lower, &top.word) {
        return None;
    }

    // Require confidence gate and slight margin if the user's exact word is also a valid candidate.
    if top.confidence < min_confidence {
        return None;
    }
    if let Some(typed_cand) = ranked.iter().find(|c| c.word == typed_lower) {
        if top.score <= typed_cand.score * 1.05 {
            return None;
        }
    }

    let cased = preserve_turkish_case_apostrophe_aware(&typed_norm, &top.word);
    let sugg = build_suggestion_for_target(
        typed_word,
        &cased,
        top.confidence,
        SuggestionSource::Deasciifier,
    )?;

    match sugg {
        Suggestion::ReplaceCurrentWord { .. } => Some(sugg),
        Suggestion::AppendSuffix { .. } => None,
    }
}

/// Returns `true` if every explicit non-ASCII Turkish diacritic typed by the user in
/// `typed_lower` is preserved in `candidate_lower` (so deasciifier only restores missing
/// diacritics and never overwrites deliberately typed Turkish letters).
pub(crate) fn preserves_explicit_turkish_diacritics(
    typed_lower: &str,
    candidate_lower: &str,
) -> bool {
    let mut t_chars = typed_lower.chars();
    let mut c_chars = candidate_lower.chars();
    loop {
        match (t_chars.next(), c_chars.next()) {
            (Some(t), Some(c)) => {
                if is_turkish_diacritic(t) && t != c {
                    return false;
                }
            }
            (None, _) => return true,
            (Some(_), None) => return false,
        }
    }
}

#[inline]
fn is_turkish_diacritic(ch: char) -> bool {
    matches!(ch, 'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü' | 'â' | 'î' | 'û')
}
