//! Cross-crate behavioral contracts (traits) for platform, NLP, personalization, semantic,
//! and overlay rendering layers.

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use crate::error::CoreError;
use crate::input_state::InputState;
use crate::types::{AppCategory, CaretContext, EditAction, FocusState, RenderCommand, Suggestion};

/// Abstraction over OS-level keyboard capture, focus/caret inspection, and text injection.
pub trait PlatformAdapter: Send {
    /// Non-blocking poll for the next [`EditAction`] from the OS hook/event queue.
    fn poll_event(&mut self) -> Option<EditAction>;

    /// Waits up to `timeout` for the next [`EditAction`]. Defaults to a single non-blocking poll.
    fn recv_event_timeout(&mut self, _timeout: Duration) -> Option<EditAction> {
        self.poll_event()
    }

    /// Queries the current foreground window and control focus state (fail-closed).
    fn query_focus(&self) -> Result<FocusState, CoreError>;

    /// Queries the current caret bounds, control bounds, font metrics, and theme.
    fn query_caret(&self) -> Result<CaretContext, CoreError>;

    /// Tells whether the user lets TR Flow follow what is typed in the window in front. While it is
    /// paused or switched off for that program, not even the text around the caret is asked for.
    fn set_reading_allowed(&mut self, _allowed: bool) {}

    /// Injects `text` at the current caret position without deleting existing characters.
    fn inject_append(&mut self, text: &str) -> Result<(), CoreError>;

    /// Replaces the current word by sending `backspaces` deletes followed by `replacement`.
    /// When `is_electron` is true, adapters may pace events to prevent Chromium/Electron races.
    fn inject_replace(
        &mut self,
        backspaces: usize,
        replacement: &str,
        is_electron: bool,
    ) -> Result<(), CoreError>;

    /// Whether the user's own Backspace has already deleted a character when it is read as an undo.
    fn undo_key_deletes(&self) -> bool {
        false
    }

    /// Returns `true` if Windows Hardware Keyboard Text Prediction is enabled in the registry.
    fn is_hwkb_text_prediction_enabled(&self) -> bool;
}

/// Core autocomplete suggestion engine contract.
pub trait SuggestionEngine: Send + Sync {
    /// Returns the highest-ranked suggestion for the current input state, if above threshold.
    fn suggest(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
    ) -> Option<Suggestion>;

    /// Returns up to `limit` ranked suggestion candidates for the current input state.
    fn suggest_candidates(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        limit: usize,
    ) -> Vec<Suggestion>;

    /// Whether typed words may be kept for later suggestions. Forgets the ones kept so far.
    fn set_remembering(&self, _on: bool) {}

    /// Forgets what the user typed in this session, if the engine keeps any of it.
    fn clear_session_cache(&self) {}

    /// Forgets that `word` was typed just now: the user has deleted it at once.
    fn take_back_word(&self, _word: &str) {}

    /// Returns `true` if `word_lower` is a known complete word in the engine's dictionary.
    fn contains_word(&self, _word_lower: &str) -> bool {
        false
    }
}

/// Persistent per-app user style & personalization profile contract.
pub trait StyleProfileStore: Send {
    fn record_word(&mut self, app: AppCategory, prev_words: &[String], word: &str);
    fn record_accepted(&mut self, app: AppCategory, prev_words: &[String], word: &str);
    fn record_rejected(&mut self, app: AppCategory, prev_words: &[String], word: &str);
    fn score_boost(&self, app: AppCategory, prev_words: &[String], candidate: &str) -> f32;
    fn start_new_session(&mut self);
    fn forget_word(&mut self, _word: &str) -> bool {
        false
    }
    fn reset(&mut self) -> Result<(), CoreError>;
    fn export_json(&self) -> Result<String, CoreError>;
}

/// Boxed future type enabling object-safe async semantic suggestion providers.
pub type SemanticFuture<'a> = Pin<Box<dyn Future<Output = Option<Suggestion>> + Send + 'a>>;

/// Phase-2 object-safe async socket for optional neural/semantic suggestion providers.
pub trait SemanticProvider: Send + Sync {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        app: AppCategory,
        deasciify_enabled: bool,
    ) -> SemanticFuture<'a>;
}

/// Default no-op [`SemanticProvider`] used in Phase 1 (pure statistical/morphological mode).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpSemanticProvider;

impl SemanticProvider for NoOpSemanticProvider {
    fn suggest_async<'a>(
        &'a self,
        _state: &'a InputState,
        _app: AppCategory,
        _deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        Box::pin(async { None })
    }
}

/// Overlay renderer contract for inline ghost text and floating pill presentation.
pub trait OverlayRenderer: Send {
    fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError>;
    fn hide(&mut self) -> Result<(), CoreError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_provider_is_object_safe() {
        let provider: Box<dyn SemanticProvider> = Box::new(NoOpSemanticProvider);
        let state = InputState::from_text("merhaba ");
        let _fut = provider.suggest_async(&state, AppCategory::General, true);
    }
}
