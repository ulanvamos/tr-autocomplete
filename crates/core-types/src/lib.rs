//! Shared contracts, Turkish Unicode primitives, input state machine, and core traits
//! for the `tr-autocomplete` workspace.

pub mod common_words;
pub mod error;
pub mod input_state;
pub mod sentence;
pub mod tr_unicode;
pub mod traits;
pub mod snippet;
pub mod types;

pub use common_words::is_common_word;
pub use error::CoreError;
pub use input_state::{words_of, InputState};
pub use sentence::{finished_sentence, is_sentence_mark, last_sentence_start};
pub use tr_unicode::{
    ascii_fold_tr, ascii_folded_starts_with, fold_tr_char, is_apostrophe, normalize_apostrophes,
    normalize_apostrophes_cow, plain_word_cow, preserve_turkish_case, repair_mojibake, tokenize_turkish,
    tokenize_turkish_lower, tr_to_lowercase, tr_to_lowercase_cow, tr_to_uppercase, MOJIBAKE_MAP,
};
pub use traits::{
    NoOpSemanticProvider, OverlayRenderer, PlatformAdapter, SemanticFuture, SemanticProvider,
    StyleProfileStore, SuggestionEngine,
};
pub use types::{
    AcceptedEdit, AppCategory, CaretContext, EditAction, FocusState, KeyEvent, Modifiers, Rect,
    RenderCommand, RenderMode, Suggestion, SuggestionSource, LIST_KEYS_OFF, LIST_KEYS_OPEN,
    LIST_KEYS_READY,
};
