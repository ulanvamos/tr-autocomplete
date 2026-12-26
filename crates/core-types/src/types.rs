//! Shared domain data types for platform events, focus/caret state, suggestions, and rendering.

use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

/// High-level application domain category used for language model & style profile weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AppCategory {
    #[default]
    General,
    Chat,
    Email,
    Docs,
    Tech,
}

/// Physical pixel rectangle in virtual screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    #[inline]
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn right(&self) -> i32 {
        self.x.saturating_add(self.width)
    }

    #[inline]
    pub const fn bottom(&self) -> i32 {
        self.y.saturating_add(self.height)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width <= 0 || self.height <= 0
    }
}

/// Caret geometry, typography, and active window metadata in physical pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CaretContext {
    pub rect: Option<Rect>,
    pub control_bounds: Option<Rect>,
    pub font_height_px: Option<f32>,
    pub font_family: Option<String>,
    pub is_end_of_line: bool,
    pub is_dark_theme: Option<bool>,
    pub app_category: AppCategory,
    pub process_name: String,
    pub window_title: String,
    pub is_chromium_or_electron: bool,
}

/// Active focus metadata with strict fail-closed safety gating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FocusState {
    pub hwnd: isize,
    pub process_name: String,
    pub window_title: String,
    pub app_category: AppCategory,
    pub focus_verified: bool,
    pub is_password: bool,
    pub is_editable: bool,
    pub is_menu_open: bool,
    pub is_denylisted: bool,
    pub is_fullscreen_game: bool,
}

impl FocusState {
    /// Enforces fail-closed semantics: suggestions are permitted ONLY when a valid window
    /// handle has verified editable focus and zero suppression/security flags are raised.
    #[inline]
    pub fn can_suggest(&self) -> bool {
        self.hwnd != 0
            && self.focus_verified
            && self.is_editable
            && !self.is_password
            && !self.is_menu_open
            && !self.is_denylisted
            && !self.is_fullscreen_game
    }
}

/// Keyboard modifier state captured at key event time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub alt_gr: bool,
    pub win: bool,
}

/// Raw low-level keyboard event produced by the platform layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyEvent {
    pub vk_code: u32,
    pub scan_code: u32,
    pub text: Option<String>,
    pub modifiers: Modifiers,
    pub is_key_down: bool,
    pub is_injected: bool,
    pub timestamp_ms: u64,
}

/// `↑`, `↓` and `Esc` all belong to the application.
pub const LIST_KEYS_OFF: u8 = 0;
/// There are alternatives to the suggestion shown: `↑` opens the list.
pub const LIST_KEYS_READY: u8 = 1;
/// The list is open: `↑` and `↓` move in it, `Esc` closes it.
pub const LIST_KEYS_OPEN: u8 = 2;

/// Normalized editing action consumed by the daemon state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EditAction {
    InsertText { text: String, timestamp_ms: u64 },
    Backspace { timestamp_ms: u64 },
    CtrlBackspace { timestamp_ms: u64 },
    AcceptTab { timestamp_ms: u64 },
    DismissEscape { timestamp_ms: u64 },
    /// Opens the list of alternatives or moves the selection in it.
    MoveSelection { up: bool, timestamp_ms: u64 },
    WordBoundary { ch: char, timestamp_ms: u64 },
    NavigationOrMouseDesync { timestamp_ms: u64 },
    FocusChanged { hwnd: isize, timestamp_ms: u64 },
    /// The caret turned out to be where a word can start; what is typed next is that word.
    /// `behind_text` if there is something in front of it, on its line or above.
    CaretAtWordStart { behind_text: bool, timestamp_ms: u64 },
}

impl EditAction {
    /// Returns the monotonic millisecond timestamp associated with this action.
    #[inline]
    pub const fn timestamp_ms(&self) -> u64 {
        match self {
            Self::InsertText { timestamp_ms, .. }
            | Self::Backspace { timestamp_ms }
            | Self::CtrlBackspace { timestamp_ms }
            | Self::AcceptTab { timestamp_ms }
            | Self::DismissEscape { timestamp_ms }
            | Self::MoveSelection { timestamp_ms, .. }
            | Self::WordBoundary { timestamp_ms, .. }
            | Self::NavigationOrMouseDesync { timestamp_ms }
            | Self::CaretAtWordStart { timestamp_ms, .. }
            | Self::FocusChanged { timestamp_ms, .. } => *timestamp_ms,
        }
    }
}

/// Record of the most recently accepted suggestion to support atomic 1-Backspace Undo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedEdit {
    /// Original typed prefix/word that was deleted (empty for pure suffix append).
    pub previous_text: String,
    /// Text inserted into the target application.
    pub inserted_text: String,
    /// Number of graphemes deleted from the target app prior to inserting `inserted_text`.
    pub replaced_chars: usize,
    /// Timestamp when the suggestion was accepted.
    pub timestamp_ms: u64,
}

impl AcceptedEdit {
    /// Number of Backspace keystrokes needed to remove `inserted_text` during atomic undo.
    #[inline]
    pub fn undo_backspaces(&self) -> usize {
        self.inserted_text.graphemes(true).count()
    }

    /// Original text to re-inject after deleting `inserted_text` (empty if pure append).
    #[inline]
    pub fn restore_text(&self) -> &str {
        &self.previous_text
    }
}

/// Provenance of a suggestion candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SuggestionSource {
    Lexicon,
    Ngram,
    Morphology,
    Deasciifier,
    StyleProfile,
    Semantic,
    /// A text shortcut the user defined.
    Snippet,
}

/// Actionable autocomplete suggestion returned by a [`crate::SuggestionEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Suggestion {
    /// Append `suffix` immediately after the user's current text without deleting characters.
    AppendSuffix {
        suffix: String,
        confidence: f32,
        source: SuggestionSource,
    },
    /// Replace the current word (e.g. Turkish deasciification `cok -> çok`) by sending
    /// `backspaces` deletes followed by `replacement`.
    ReplaceCurrentWord {
        backspaces: usize,
        replacement: String,
        display: String,
        confidence: f32,
        source: SuggestionSource,
    },
}

impl Suggestion {
    #[inline]
    pub const fn confidence(&self) -> f32 {
        match self {
            Self::AppendSuffix { confidence, .. }
            | Self::ReplaceCurrentWord { confidence, .. } => *confidence,
        }
    }

    #[inline]
    pub const fn source(&self) -> SuggestionSource {
        match self {
            Self::AppendSuffix { source, .. } | Self::ReplaceCurrentWord { source, .. } => *source,
        }
    }

    #[inline]
    pub fn display_text(&self) -> &str {
        match self {
            Self::AppendSuffix { suffix, .. } => suffix.as_str(),
            Self::ReplaceCurrentWord { display, .. } => display.as_str(),
        }
    }
}

/// Visual presentation mode for the overlay renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RenderMode {
    InlineGhost,
    FloatingPill,
    #[default]
    Suppressed,
}

/// Command sent from the daemon to the [`crate::OverlayRenderer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RenderCommand {
    pub mode: RenderMode,
    pub suggestion: Option<Suggestion>,
    pub caret: CaretContext,
    /// Rows of the open list of alternatives, best first; empty while it is closed.
    pub list: Vec<String>,
    /// Index in `list` of the row the accept key inserts.
    pub selected: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_state_default_is_fail_closed() {
        let state = FocusState::default();
        assert!(!state.can_suggest());
    }

    #[test]
    fn focus_state_fail_closed_checks_every_gate() {
        let valid = FocusState {
            hwnd: 42,
            process_name: "notepad.exe".into(),
            window_title: "Untitled - Notepad".into(),
            app_category: AppCategory::General,
            focus_verified: true,
            is_password: false,
            is_editable: true,
            is_menu_open: false,
            is_denylisted: false,
            is_fullscreen_game: false,
        };
        assert!(valid.can_suggest());

        let mut s = valid.clone();
        s.hwnd = 0;
        assert!(!s.can_suggest());

        let mut s = valid.clone();
        s.focus_verified = false;
        assert!(!s.can_suggest());

        let mut s = valid.clone();
        s.is_editable = false;
        assert!(!s.can_suggest());

        let mut s = valid.clone();
        s.is_password = true;
        assert!(!s.can_suggest());

        let mut s = valid.clone();
        s.is_menu_open = true;
        assert!(!s.can_suggest());

        let mut s = valid.clone();
        s.is_denylisted = true;
        assert!(!s.can_suggest());

        let mut s = valid;
        s.is_fullscreen_game = true;
        assert!(!s.can_suggest());
    }
}
