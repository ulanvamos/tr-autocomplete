//! What the local model expects at the word being typed, and how that is weighed against the
//! Tier-1 engine's words. Everything here is a plain probability.

use core_types::{is_apostrophe, tr_to_lowercase};

use crate::client::{
    collect_entry_alternatives, confident_continuation, extract_top_prob_from_entry,
    sanitize_turkish_word, CompletionResponse, SemanticCandidate,
};

/// Lets a model whose word pieces begin with a space answer a next-word request only with new words.
/// Without it the model often continues the finished word instead ("teşekkür" → "ler"), which is of
/// no use after a space.
pub const NEXT_WORD_GRAMMAR: &str = r#"root ::= " " word ([.,!?;:)] | " " word)*
word ::= [a-zA-Z0-9çğıöşüÇĞİÖŞÜâîûÂÎÛ'’-]+"#;

/// Probability assumed for words the model did not list but that also fit one typed letter.
const UNLISTED_PREFIX_MASS: f32 = 0.05;

/// Where a model's word pieces carry the space between two words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpaceStyle {
    /// `"en"`, `" kısa"`: the prompt ends without a space and the answer begins with one.
    #[default]
    First,
    /// `"en "`, `"kısa sürede "`: the typed space belongs to the prompt.
    Last,
}

impl SpaceStyle {
    /// How often a piece without a space after it is the whole word rather than its beginning.
    fn whole_share(self) -> f32 {
        match self {
            Self::First => 0.6,
            // Followed by a full stop or comma; otherwise the piece would have had its space.
            Self::Last => 0.3,
        }
    }
}

/// When a model answer is good enough to be shown. All values are probabilities as the model
/// reports them, the same scale the Tier-1 engine gates on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticRules {
    /// Restrict next-word requests with [`NEXT_WORD_GRAMMAR`].
    pub force_new_word: bool,
    /// Least probability of the next word.
    pub min_prob: f32,
    /// Least lead over the second best next word.
    pub min_margin: f32,
    /// Most Shannon entropy (bits) of the next-word distribution.
    pub max_entropy: f32,
    /// Least joint probability of the words after the first one in a longer suggestion.
    pub min_continuation_prob: f32,
    /// Least probability of a word once its first letters are typed.
    pub min_prefix_prob: f32,
    /// Share of the model when its probabilities are averaged with the Tier-1 engine's.
    pub llm_weight: f32,
}

impl Default for SemanticRules {
    fn default() -> Self {
        Self {
            force_new_word: true,
            min_prob: 0.30,
            min_margin: 0.10,
            max_entropy: 2.65,
            min_continuation_prob: 0.65,
            min_prefix_prob: 0.28,
            llm_weight: 0.75,
        }
    }
}

/// A word, or the beginning of one, the model expects.
#[derive(Debug, Clone, PartialEq)]
pub struct WordGuess {
    pub word: String,
    pub prob: f32,
    /// Share of `prob` that means exactly this word; the rest belongs to longer words.
    pub whole: f32,
}

/// The model's answer for one word position.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LocalAnswer {
    pub guesses: Vec<WordGuess>,
    /// The generated word with the words after it, if the model is sure of those.
    pub phrase: Option<String>,
    /// Letters of the word that were typed when the model was asked.
    pub typed: String,
}

/// Why [`LocalAnswer::choose_from_ranked`] stayed silent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnswerSilenceReason {
    NoCandidates,
    BelowThreshold { best: f32, required: f32 },
    LowMargin { best: f32, second: f32, required: f32 },
    HighEntropy { entropy: f32, max: f32 },
}

impl LocalAnswer {
    /// Reads the response to a prompt that ended with the letters `typed`, or between two words.
    #[must_use]
    pub fn read(
        resp: &CompletionResponse,
        typed: &str,
        style: SpaceStyle,
        rules: &SemanticRules,
    ) -> Self {
        let mut answer = Self {
            typed: typed.to_string(),
            ..Self::default()
        };
        let Some(first) = resp.completion_probabilities.first() else {
            return answer;
        };
        // The part of a first token that belongs to this word. Between two words a token that
        // would continue the finished one is ruled out by the typed space.
        let within_word = |tok: &str| -> Option<String> {
            let rest = if typed.is_empty() && style == SpaceStyle::First {
                tok.strip_prefix(char::is_whitespace)?
            } else {
                tok
            };
            let begins = |c: char| c.is_alphanumeric() || (!typed.is_empty() && is_apostrophe(c));
            rest.starts_with(begins).then(|| rest.to_string())
        };

        let alternatives = collect_entry_alternatives(first);
        let mass = if typed.is_empty() {
            let listed: f32 = alternatives.iter().map(|(_, p)| p).sum();
            let new_words: f32 = alternatives
                .iter()
                .filter(|(tok, _)| within_word(tok).is_some())
                .map(|(_, p)| p)
                .sum();
            // Tokens outside the list may start words too, so they count against every guess.
            new_words + (1.0 - listed).max(0.0)
        } else {
            1.0
        };
        if mass <= 0.0 {
            return answer;
        }

        for (tok, p) in &alternatives {
            let Some(text) = within_word(tok) else { continue };
            let (head, closed) = split_word(&text);
            if let Some(word) = sanitize_turkish_word(&format!("{typed}{head}")) {
                let whole = if closed { 1.0 } else { style.whole_share() };
                answer.add(word, p / mass, whole);
            }
        }

        // The generated text continues the first token, so its word is known to the end.
        let mut raw = typed.to_string();
        let mut prob = 1.0f32;
        let mut complete = matches!(resp.stop_type.as_str(), "eos" | "word");
        let mut first_piece = None;
        let mut tokens_used = 0;
        for (i, entry) in resp.completion_probabilities.iter().enumerate() {
            let text = if i == 0 { within_word(&entry.content) } else { Some(entry.content.clone()) };
            let generated = entry.logprob.filter(|l| l.is_finite()).map(f32::exp);
            let (Some(text), Some(p)) =
                (text, generated.or_else(|| extract_top_prob_from_entry(entry)))
            else {
                complete = false;
                break;
            };
            let (head, closed) = split_word(&text);
            if i > 0 && head.is_empty() {
                complete = true;
                break;
            }
            prob *= if i == 0 { p / mass } else { p };
            raw.push_str(head);
            tokens_used += 1;
            if i == 0 {
                first_piece = sanitize_turkish_word(&raw);
            }
            if closed {
                complete = true;
                break;
            }
        }
        if let Some(word) = sanitize_turkish_word(&raw).filter(|_| complete && tokens_used > 0) {
            let already_whole = tokens_used == 1
                && answer.guesses.iter().any(|g| g.word == word && g.whole >= 1.0);
            if !already_whole {
                // Its share of the first piece is spoken for.
                if let Some(piece) = first_piece {
                    if let Some(g) = answer.guesses.iter_mut().find(|g| g.word == piece) {
                        g.prob = (g.prob - prob).max(0.0);
                    }
                }
                answer.add(word.clone(), prob.min(1.0), 1.0);
            }
            if typed.is_empty() {
                let rest = confident_continuation(resp, rules.min_continuation_prob);
                if !rest.is_empty() {
                    answer.phrase = Some(format!("{word} {}", rest.join(" ")));
                }
            }
        }
        answer.guesses.retain(|g| g.prob > 0.0);
        answer.guesses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        answer
    }

    /// An answer from words with their probability among everything that fits `typed`.
    #[must_use]
    pub fn from_guesses(guesses: Vec<WordGuess>, typed: &str) -> Self {
        let mut answer = Self {
            typed: typed.to_string(),
            ..Self::default()
        };
        for g in guesses {
            answer.add(g.word, g.prob, g.whole);
        }
        answer.guesses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        answer
    }

    /// The same word can come from several tokens, e.g. with and without a space after it.
    fn add(&mut self, word: String, prob: f32, whole: f32) {
        let key = tr_to_lowercase(&word);
        if let Some(g) = self.guesses.iter_mut().find(|g| tr_to_lowercase(&g.word) == key) {
            let sum = g.prob + prob;
            if sum > 0.0 {
                g.whole = (g.whole * g.prob + whole * prob) / sum;
            }
            g.prob = sum;
        } else {
            self.guesses.push(WordGuess { word, prob, whole });
        }
    }

    /// Whether the model expects any word beginning with `typed`.
    #[must_use]
    pub fn fits(&self, typed: &str) -> bool {
        let typed = tr_to_lowercase(typed);
        self.guesses.iter().any(|g| {
            let word = tr_to_lowercase(&g.word);
            word != typed && word.starts_with(&typed)
        })
    }

    /// Rates whole words by the model and the Tier-1 engine together, best first. `words` are full
    /// words beginning with `typed`, with the Tier-1 engine's probability; it may be empty. A
    /// beginning the model expects supports every Tier-1 word that starts with it.
    #[must_use]
    pub fn rank(
        &self,
        words: &[(String, f32)],
        typed: &str,
        rules: &SemanticRules,
    ) -> Vec<SemanticCandidate> {
        let typed = tr_to_lowercase(typed);
        let fitting: Vec<(String, &WordGuess)> = self
            .guesses
            .iter()
            .map(|g| (tr_to_lowercase(&g.word), g))
            .filter(|(w, _)| w.starts_with(&typed) && *w != typed)
            .collect();
        let known: f32 = fitting.iter().map(|(_, g)| g.prob).sum();
        let unlisted = if typed == tr_to_lowercase(&self.typed) {
            (1.0 - known).max(0.0)
        } else {
            UNLISTED_PREFIX_MASS / typed.chars().count().max(1) as f32
        };
        // The fewer of its answers fit, the less the model has to say here.
        let share = if known > 0.0 { known / (known + unlisted) } else { 0.0 };
        let weight = share * if words.is_empty() { 1.0 } else { rules.llm_weight };

        // Lowercase form, word, Tier-1 probability, model probability.
        let mut all: Vec<(String, &str, f32, f32)> = words
            .iter()
            .map(|(w, p)| (tr_to_lowercase(w), w.as_str(), *p, 0.0))
            .collect();
        for (lower, guess) in &fitting {
            let p = guess.prob / known;
            if let Some(same) = all.iter_mut().find(|(l, ..)| l == lower) {
                same.3 += p * guess.whole;
            } else {
                all.push((lower.clone(), &guess.word, 0.0, p * guess.whole));
            }
        }
        for (lower, guess) in &fitting {
            let longer = |l: &str| l != lower && l.starts_with(lower.as_str());
            let total: f32 = all.iter().filter(|(l, ..)| longer(l)).map(|a| a.2).sum();
            if total > 0.0 {
                let p = guess.prob / known * (1.0 - guess.whole);
                for a in all.iter_mut().filter(|(l, ..)| longer(l)) {
                    a.3 += p * a.2 / total;
                }
            }
        }

        let mut out: Vec<SemanticCandidate> = all
            .into_iter()
            .map(|(_, word, tier1, model)| SemanticCandidate {
                word: word.to_string(),
                confidence: weight * model + (1.0 - weight) * tier1,
            })
            .filter(|c| c.confidence > 0.0)
            .collect();
        out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        out
    }

    /// What to offer, or nothing if it is not clear enough. See [`Self::rank`].
    #[must_use]
    pub fn choose(
        &self,
        words: &[(String, f32)],
        typed: &str,
        rules: &SemanticRules,
    ) -> Option<SemanticCandidate> {
        let ranked = self.rank(words, typed, rules);
        self.choose_from_ranked(&ranked, typed, rules)
    }

    /// Same as [`Self::choose`], with a valid-word common-root fallback when probability mass
    /// splits across inflected forms of the same Turkish stem (e.g. `öğretm` -> `öğretmen`).
    #[must_use]
    pub fn choose_with_roots(
        &self,
        words: &[(String, f32)],
        typed: &str,
        rules: &SemanticRules,
        is_valid_word: impl Fn(&str) -> bool,
    ) -> Option<SemanticCandidate> {
        let ranked = self.rank(words, typed, rules);
        if let Some(best) = self.choose_from_ranked(&ranked, typed, rules) {
            return Some(best);
        }
        Self::common_root_fallback(&ranked, typed, rules, is_valid_word)
    }

    /// Aggregates probability mass of ranked candidates sharing a valid dictionary root word
    /// (at least 2 chars longer than `typed`, never a non-word fragment).
    #[must_use]
    pub fn common_root_fallback(
        ranked: &[SemanticCandidate],
        typed: &str,
        rules: &SemanticRules,
        is_valid_word: impl Fn(&str) -> bool,
    ) -> Option<SemanticCandidate> {
        if typed.is_empty() || typed.contains('\'') || ranked.len() < 2 {
            return None;
        }
        let typed_lower = tr_to_lowercase(typed);
        let typed_chars = typed_lower.chars().count();
        if typed_chars < 3 {
            return None;
        }
        let min_root_chars = (typed_chars + 2).max(5);
        let lowered: Vec<(String, f32)> = ranked
            .iter()
            .filter(|c| !c.word.contains(' '))
            .map(|c| (tr_to_lowercase(&c.word), c.confidence))
            .collect();

        let mut roots: Vec<String> = Vec::with_capacity(12);
        for (w, _) in &lowered {
            if !w.starts_with(typed_lower.as_str()) {
                continue;
            }
            if !w.contains('\'')
                && w.chars().count() >= min_root_chars
                && is_valid_word(w)
                && !roots.iter().any(|r| r == w)
            {
                roots.push(w.clone());
            }
            let mut char_len = 0usize;
            for (byte_idx, _) in w.char_indices() {
                if char_len >= min_root_chars {
                    let prefix = &w[..byte_idx];
                    if !prefix.contains('\'')
                        && prefix.starts_with(typed_lower.as_str())
                        && is_valid_word(prefix)
                        && !roots.iter().any(|r| r == prefix)
                    {
                        roots.push(prefix.to_owned());
                    }
                }
                char_len += 1;
            }
        }

        let min_family = rules.min_prefix_prob.max(0.42);
        let mut best: Option<(f32, usize, String)> = None;
        for root in roots {
            let mut fam_mass = 0.0f32;
            let mut own_mass = 0.0f32;
            let mut fam_count = 0usize;
            let mut outside_max = 0.0f32;
            for (w, p) in &lowered {
                if w == &root {
                    fam_mass += *p;
                    own_mass += *p;
                    fam_count += 1;
                } else if w.starts_with(root.as_str()) {
                    fam_mass += *p;
                    fam_count += 1;
                } else if *p > outside_max {
                    outside_max = *p;
                }
            }
            if fam_count < 2
                || fam_mass < min_family
                || fam_mass < outside_max * 1.4
                || own_mass < 0.08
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
        Some(SemanticCandidate {
            word: root,
            confidence: conf,
        })
    }

    /// Same as [`Self::choose`], reusing an already-computed `rank()` slice to avoid duplicate work.
    #[must_use]
    pub fn choose_from_ranked(
        &self,
        ranked: &[SemanticCandidate],
        typed: &str,
        rules: &SemanticRules,
    ) -> Option<SemanticCandidate> {
        self.diagnose_choose_from_ranked(ranked, typed, rules).ok()
    }

    /// Same decision as [`Self::choose_from_ranked`], returning the exact reason on silence.
    pub fn diagnose_choose_from_ranked(
        &self,
        ranked: &[SemanticCandidate],
        typed: &str,
        rules: &SemanticRules,
    ) -> Result<SemanticCandidate, AnswerSilenceReason> {
        let Some(mut best) = ranked.first().cloned() else {
            return Err(AnswerSilenceReason::NoCandidates);
        };
        let second = ranked.get(1).map_or(0.0, |c| c.confidence);

        if !typed.is_empty() {
            if best.confidence < rules.min_prefix_prob {
                return Err(AnswerSilenceReason::BelowThreshold {
                    best: best.confidence,
                    required: rules.min_prefix_prob,
                });
            }
            if best.confidence < second * 1.15 {
                return Err(AnswerSilenceReason::LowMargin {
                    best: best.confidence,
                    second,
                    required: 1.15,
                });
            }
            best.confidence = best.confidence.min(0.95);
            return Ok(best);
        }

        // Everything not listed counts as one more option.
        let rest = 1.0 - ranked.iter().map(|c| c.confidence).sum::<f32>();
        let entropy: f32 = ranked
            .iter()
            .map(|c| c.confidence)
            .chain([rest])
            .filter(|p| *p > 0.001)
            .map(|p| -p * p.log2())
            .sum();
        if best.confidence < rules.min_prob {
            return Err(AnswerSilenceReason::BelowThreshold {
                best: best.confidence,
                required: rules.min_prob,
            });
        }
        if best.confidence - second < rules.min_margin {
            return Err(AnswerSilenceReason::LowMargin {
                best: best.confidence,
                second,
                required: rules.min_margin,
            });
        }
        if entropy > rules.max_entropy {
            return Err(AnswerSilenceReason::HighEntropy {
                entropy,
                max: rules.max_entropy,
            });
        }
        if let Some(phrase) = &self.phrase {
            let head = phrase.split(' ').next().unwrap_or_default();
            if tr_to_lowercase(head) == tr_to_lowercase(&best.word) {
                best.word = phrase.clone();
            }
        }
        Ok(best)
    }
}

/// The letters up to the first character that cannot be part of a word, and whether there was one.
fn split_word(text: &str) -> (&str, bool) {
    match text.find(|c: char| !(c.is_alphanumeric() || is_apostrophe(c))) {
        Some(end) => (&text[..end], true),
        None => (text, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{TokenLogprobItem, TokenProbabilityEntry};
    use SpaceStyle::{First, Last};

    /// One generated token with its alternatives, all with real probabilities.
    fn token(text: &str, p: f32, others: &[(&str, f32)]) -> TokenProbabilityEntry {
        TokenProbabilityEntry {
            content: text.into(),
            logprob: Some(p.ln()),
            top_logprobs: std::iter::once(&(text, p))
                .chain(others)
                .map(|(t, p)| TokenLogprobItem {
                    tok_str: (*t).into(),
                    logprob: p.ln(),
                })
                .collect(),
            ..Default::default()
        }
    }

    fn read(tokens: Vec<TokenProbabilityEntry>, stop: &str, typed: &str, style: SpaceStyle) -> LocalAnswer {
        let resp = CompletionResponse {
            content: tokens.iter().map(|t| t.content.as_str()).collect(),
            completion_probabilities: tokens,
            stop_type: stop.into(),
        };
        LocalAnswer::read(&resp, typed, style, &SemanticRules::default())
    }

    fn chosen(answer: &LocalAnswer, typed: &str) -> Option<String> {
        answer.choose(&[], typed, &SemanticRules::default()).map(|c| c.word)
    }

    fn guess(answer: &LocalAnswer, word: &str) -> WordGuess {
        answer.guesses.iter().find(|g| g.word == word).expect("expected word").clone()
    }

    fn words(list: &[(&str, f32)]) -> Vec<(String, f32)> {
        list.iter().map(|(w, p)| (w.to_string(), *p)).collect()
    }

    #[test]
    fn after_a_space_only_new_words_count() {
        // The model would rather write "teşekkürler".
        let others = [("ler", 0.34), ("ler ", 0.23), (" ediyorum", 0.05), (",", 0.05), ("<EOS>", 0.01)];
        let a = read(vec![token(" ederim", 0.18, &others), token(".", 0.9, &[])], "limit", "", First);
        // 0.18 of the 0.23 listed new-word tokens and the 0.14 that is not listed.
        assert!((guess(&a, "ederim").prob - 0.18 / 0.37).abs() < 0.01, "{a:?}");
        assert_eq!(a.guesses.len(), 2);
        assert_eq!(chosen(&a, "").as_deref(), Some("ederim"));
        // One typed letter keeps both; the third one decides.
        assert_eq!(chosen(&a, "edi").as_deref(), Some("ediyorum"));
    }

    #[test]
    fn pieces_that_end_with_a_space_are_whole_words() {
        // Real answer for "Dün akşam eve ".
        let others = [("dön", 0.152), ("geldim", 0.076), ("gelirken ", 0.061)];
        let a = read(vec![token("gel", 0.237, &others), token("diğimde ", 0.3, &[])], "limit", "", Last);
        assert_eq!(guess(&a, "gelirken").whole, 1.0);
        assert!(guess(&a, "dön").whole < 0.5);
        // What the generated word needs is taken off its first piece.
        let gel = guess(&a, "gel").prob;
        let written = guess(&a, "geldiğimde");
        assert!((written.prob / (gel + written.prob) - 0.3).abs() < 0.01);
        assert_eq!(written.whole, 1.0);

        // One piece with several words: the first is the next word, all of them the phrase.
        let a = read(vec![token("kısa sürede ", 0.8, &[]), token("size ", 0.2, &[])], "limit", "", Last);
        assert_eq!(a.guesses[0].word, "kısa");
        assert_eq!(chosen(&a, "").as_deref(), Some("kısa sürede"));
    }

    #[test]
    fn a_word_can_be_finished_within_its_letters() {
        let a = read(vec![token("rim", 0.6, &[("riz ", 0.2), (" ", 0.1)]), token(".", 0.9, &[])], "limit", "ede", Last);
        assert_eq!(chosen(&a, "ede").as_deref(), Some("ederim"));
        assert_eq!(guess(&a, "ederiz").whole, 1.0);
        // Still true when more letters have been typed meanwhile, unless they do not fit.
        assert_eq!(chosen(&a, "ederi").as_deref(), Some("ederim"));
        assert!(!a.fits("edi"));
    }

    #[test]
    fn an_unsure_model_stays_silent() {
        let silent = |tokens| chosen(&read(tokens, "eos", "", First), "").is_none();
        assert!(silent(vec![token(" bu", 0.09, &[(" ne", 0.08)])]));
        // Likely, but hardly more likely than the next one.
        assert!(silent(vec![token(" bu ", 0.45, &[(" ne ", 0.42)])]));
        // Built from several pieces, each likely, together not.
        assert!(silent(vec![token(" gör", 0.5, &[]), token("üş", 0.5, &[]), token("elim", 0.5, &[])]));
        assert!(!silent(vec![token(" bu", 0.6, &[(" ne", 0.2)])]));
    }

    #[test]
    fn a_word_both_engines_expect_wins() {
        let a = read(vec![token("çok ", 0.40, &[("güzel ", 0.38)])], "limit", "", Last);
        let tier1 = words(&[("Güzel", 0.5), ("iyi", 0.4)]);
        let both = a.rank(&tier1, "", &SemanticRules::default());
        let order: Vec<&str> = both.iter().map(|c| c.word.as_str()).collect();
        assert_eq!(order, ["Güzel", "çok", "iyi"]);
    }

    #[test]
    fn a_beginning_supports_the_dictionary_words_that_continue_it() {
        let rules = SemanticRules::default();
        let tier1 = words(&[("görüntü", 0.45), ("görüşme", 0.40)]);
        // Never written out by the model: it only expects something with "görüş".
        let a = read(vec![token("görüş", 0.6, &[("toplantı ", 0.3)])], "limit", "", Last);
        assert_eq!(a.rank(&tier1, "gör", &rules)[0].word, "görüşme");
        // Nothing it expects fits the typed letters: the dictionary decides alone.
        let a = read(vec![token("toplantı ", 0.9, &[])], "limit", "", Last);
        assert!(!a.fits("gör"));
        let ranked = a.rank(&tier1, "gör", &rules);
        assert_eq!(ranked[0].word, "görüntü");
        assert!((ranked[0].confidence - 0.45).abs() < 1e-6);
    }

    #[test]
    fn long_suggestions_need_a_confident_complete_continuation() {
        let phrase = |tokens: &[(&str, f32)], stop: &str| {
            read(tokens.iter().map(|(t, p)| token(t, *p, &[])).collect(), stop, "", First).phrase
        };
        let sure = [(" bilgi", 0.5), ("lerinize", 0.9), (" arz", 0.9), (" ederim", 0.95), (".", 0.9)];
        assert_eq!(phrase(&sure, "eos").as_deref(), Some("bilgilerinize arz ederim"));
        // The last word may be cut off when the token limit is reached.
        assert_eq!(phrase(&[(" arz", 0.6), (" eder", 0.95)], "limit"), None);
        assert_eq!(phrase(&[(" arz", 0.6), (" ederim", 0.2), (" size", 0.9)], "limit"), None);
        // A stop string such as a line break also ends the last word.
        assert_eq!(phrase(&[(" arz", 0.6), (" ederim", 0.95)], "word").as_deref(), Some("arz ederim"));
        // One token spanning two words still has to be probable enough.
        assert_eq!(phrase(&[(" arz ederim", 0.3)], "eos"), None);
        assert_eq!(phrase(&[(" bil", 0.9), ("mek ister", 0.3), ("im", 0.9)], "eos"), None);
        // Nothing is suggested across a comma or full stop.
        assert_eq!(phrase(&[(" tamam", 0.6), (",", 0.9), (" sonra", 0.9), (" ", 0.9)], "eos"), None);
    }

    #[test]
    fn a_word_that_may_be_cut_off_is_not_offered() {
        let a = read(vec![token(" görüş", 0.9, &[]), token("ebil", 0.9, &[])], "limit", "", First);
        assert!(a.guesses.iter().all(|g| g.word != "görüşebil"));
    }

    #[test]
    fn common_root_fallback_merges_split_inflections_only_for_valid_words() {
        let rules = SemanticRules::default();
        let ranked = vec![
            SemanticCandidate { word: "öğretmen".into(), confidence: 0.22 },
            SemanticCandidate { word: "öğretmeni".into(), confidence: 0.20 },
            SemanticCandidate { word: "öğretmenler".into(), confidence: 0.18 },
            SemanticCandidate { word: "öğretmenimiz".into(), confidence: 0.14 },
        ];
        // Dictionary contains valid root `öğretmen` -> aggregated mass 0.74 emits `öğretmen`.
        let pick = LocalAnswer::common_root_fallback(&ranked, "öğretm", &rules, |w| {
            matches!(w, "öğretmen" | "öğretmeni" | "öğretmenler" | "öğretmenimiz")
        })
        .expect("valid root should be chosen");
        assert_eq!(pick.word, "öğretmen");

        // Never emit a non-word fragment when `is_valid_word` returns false for the shared prefix.
        let fragment_ranked = vec![
            SemanticCandidate { word: "kütüphaneler".into(), confidence: 0.24 },
            SemanticCandidate { word: "kütüphanede".into(), confidence: 0.22 },
            SemanticCandidate { word: "kütüphanesi".into(), confidence: 0.20 },
        ];
        assert!(
            LocalAnswer::common_root_fallback(&fragment_ranked, "kütüp", &rules, |w| {
                // Suppose only inflections were checked and half-word "kütüphan" is NOT valid
                w == "kütüphaneler" || w == "kütüphanede" || w == "kütüphanesi"
            })
            .is_none(),
            "half-word fragment must never be suggested"
        );
    }
}
