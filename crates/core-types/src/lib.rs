//! Shared contracts, Turkish Unicode primitives, input state machine, and core traits
//! for the `tr-autocomplete` workspace.

pub mod common_words;
pub mod error;
pub mod input_state;
pub mod tr_unicode;
pub mod traits;
pub mod snippet;
pub mod types;

pub use common_words::is_common_word;
pub use error::CoreError;
pub use input_state::InputState;
pub use tr_unicode::{
    ascii_fold_tr, is_apostrophe, normalize_apostrophes, preserve_turkish_case, repair_mojibake,
    tokenize_turkish, tokenize_turkish_lower, tr_to_lowercase, tr_to_uppercase, MOJIBAKE_MAP,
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
