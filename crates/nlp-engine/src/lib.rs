//! Turkish NLP autocomplete engine (FST lexicon, CSR N-gram Stupid Backoff, pure-Rust
//! Turkish phonology & morphology, and contextual deasciifier).

pub mod deasciifier;
pub mod engine;
pub mod morphology;

pub use deasciifier::{
    deasciify_word, deasciify_word_with_alpha, rank_deasciify_candidates,
    rank_deasciify_candidates_with_alpha, RankedDeasciifyCandidate,
};
pub use engine::{
    NlpConfig, NlpError, SilenceReason, SuggestDiagnostic, TurkishNlpEngine,
    DEFAULT_STUPID_BACKOFF_ALPHA,
};
pub use morphology::{
    apostrophe_phonetic_profile, build_suggestion_for_target, ends_with_voiceless_consonant,
    ends_with_vowel, generate_apostrophe_suffixes, harmonize_2way, harmonize_4way,
    inflect_apostrophe, inflect_vowel_suggestion, inflect_with_consonant_suffix,
    inflect_with_vowel_suffix, is_turkish_vowel, is_voiceless_consonant, last_vowel_features,
    minimal_diff_replace, mutated_stem_variants, preserve_turkish_case_apostrophe_aware,
    soften_stem_lower, softens_before_vowel, split_graphemes, syllable_count,
    tech_phonetic_profile, vowel_drop_stem, vowel_features, PhoneticProfile, VowelBackness,
    VowelFeatures, VowelRounding,
};
