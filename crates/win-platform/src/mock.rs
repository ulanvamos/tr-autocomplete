//! Controllable in-memory [`PlatformAdapter`] test double (`MockPlatformAdapter`) for
//! deterministic daemon, replay, and integration tests without touching the Windows desktop.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use core_types::{CaretContext, CoreError, EditAction, FocusState, PlatformAdapter};

/// Recorded injection operation captured by [`MockPlatformAdapter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InjectedOp {
    Append {
        text: String,
    },
    Replace {
        backspaces: usize,
        replacement: String,
        is_electron: bool,
    },
}

/// Full controllable [`PlatformAdapter`] test double recording all injected appends/replaces,
/// simulating a target application's text buffer, and exposing controllable [`FocusState`],
/// [`CaretContext`], and [`EditAction`] queues.
#[derive(Debug, Clone)]
pub struct MockPlatformAdapter {
    events: VecDeque<EditAction>,
    focus_state: FocusState,
    caret_context: CaretContext,
    buffer: String,
    recorded_ops: Vec<InjectedOp>,
    hwkb_prediction_enabled: bool,
    tab_swallow_ready: Arc<AtomicBool>,
    fail_focus_query: Option<String>,
    fail_caret_query: Option<String>,
    fail_next_inject: Option<String>,
}

impl Default for MockPlatformAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl MockPlatformAdapter {
    /// Creates a new `MockPlatformAdapter` with fail-closed default `FocusState`.
    pub fn new() -> Self {
        Self {
            events: VecDeque::new(),
            focus_state: FocusState::default(),
            caret_context: CaretContext::default(),
            buffer: String::new(),
            recorded_ops: Vec::new(),
            hwkb_prediction_enabled: false,
            tab_swallow_ready: Arc::new(AtomicBool::new(false)),
            fail_focus_query: None,
            fail_caret_query: None,
            fail_next_inject: None,
        }
    }

    /// Creates a `MockPlatformAdapter` pre-configured with verified editable focus on a
    /// mock Notepad window and initial `buffer` contents.
    pub fn with_verified_focus(initial_buffer: impl Into<String>) -> Self {
        let mut mock = Self::new();
        mock.focus_state = FocusState {
            hwnd: 0x1001,
            process_name: "notepad.exe".into(),
            window_title: "Untitled - Notepad".into(),
            app_category: core_types::AppCategory::General,
            focus_verified: true,
            is_password: false,
            is_editable: true,
            is_menu_open: false,
            is_denylisted: false,
            is_fullscreen_game: false,
        };
        mock.caret_context = CaretContext {
            rect: Some(core_types::Rect::new(120, 240, 2, 18)),
            control_bounds: Some(core_types::Rect::new(100, 200, 600, 400)),
            font_height_px: Some(16.0),
            font_family: Some("Segoe UI".into()),
            is_end_of_line: true,
            is_dark_theme: Some(false),
            app_category: core_types::AppCategory::General,
            process_name: "notepad.exe".into(),
            window_title: "Untitled - Notepad".into(),
            is_chromium_or_electron: false,
        };
        mock.buffer = initial_buffer.into();
        mock
    }

    /// Shared `tab_swallow_ready` atomic flag matching [`crate::WinPlatformAdapter::tab_swallow_flag`].
    pub fn tab_swallow_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.tab_swallow_ready)
    }

    /// Returns whether Tab-swallow is currently armed.
    pub fn is_tab_swallow_ready(&self) -> bool {
        self.tab_swallow_ready.load(Ordering::Acquire)
    }

    /// Enqueues a single [`EditAction`] to be returned by `poll_event`.
    pub fn push_event(&mut self, action: EditAction) {
        self.events.push_back(action);
    }

    /// Enqueues multiple [`EditAction`] items in order.
    pub fn push_events(&mut self, actions: impl IntoIterator<Item = EditAction>) {
        self.events.extend(actions);
    }

    /// Simulates typing `text` into the target app: appends to the simulated buffer and
    /// enqueues corresponding [`EditAction::InsertText`] / [`EditAction::WordBoundary`] events.
    pub fn simulate_user_typing(&mut self, text: &str, start_timestamp_ms: u64) {
        self.buffer.push_str(text);
        for (i, ch) in text.chars().enumerate() {
            let ts = start_timestamp_ms + i as u64;
            if ch.is_alphanumeric() || core_types::is_apostrophe(ch) {
                self.events.push_back(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: ts,
                });
            } else {
                self.events.push_back(EditAction::WordBoundary {
                    ch,
                    timestamp_ms: ts,
                });
            }
        }
    }

    /// Updates the simulated [`FocusState`].
    pub fn set_focus_state(&mut self, focus: FocusState) {
        self.focus_state = focus;
    }

    /// Returns a reference to the current simulated [`FocusState`].
    pub fn focus_state(&self) -> &FocusState {
        &self.focus_state
    }

    /// Updates the simulated [`CaretContext`].
    pub fn set_caret_context(&mut self, caret: CaretContext) {
        self.caret_context = caret;
    }

    /// Returns a reference to the current simulated [`CaretContext`].
    pub fn caret_context(&self) -> &CaretContext {
        &self.caret_context
    }

    /// Sets the simulated target application text buffer.
    pub fn set_buffer(&mut self, text: impl Into<String>) {
        self.buffer = text.into();
    }

    /// Returns the simulated target application text buffer.
    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    /// Returns all recorded injection operations in chronological order.
    pub fn recorded_ops(&self) -> &[InjectedOp] {
        &self.recorded_ops
    }

    /// Clears recorded injection operations without altering the simulated text buffer.
    pub fn clear_recorded_ops(&mut self) {
        self.recorded_ops.clear();
    }

    /// Configures the value returned by [`PlatformAdapter::is_hwkb_text_prediction_enabled`].
    pub fn set_hwkb_text_prediction_enabled(&mut self, enabled: bool) {
        self.hwkb_prediction_enabled = enabled;
    }

    /// Injects a persistent error for `query_focus` (pass `None` to clear).
    pub fn set_fail_focus_query(&mut self, err: Option<String>) {
        self.fail_focus_query = err;
    }

    /// Injects a persistent error for `query_caret` (pass `None` to clear).
    pub fn set_fail_caret_query(&mut self, err: Option<String>) {
        self.fail_caret_query = err;
    }

    /// Injects a one-shot error for the next `inject_append` or `inject_replace` call.
    pub fn set_fail_next_inject(&mut self, err: Option<String>) {
        self.fail_next_inject = err;
    }
}

impl PlatformAdapter for MockPlatformAdapter {
    fn poll_event(&mut self) -> Option<EditAction> {
        self.events.pop_front()
    }

    fn recv_event_timeout(&mut self, _timeout: Duration) -> Option<EditAction> {
        self.events.pop_front()
    }

    fn query_focus(&self) -> Result<FocusState, CoreError> {
        if let Some(ref msg) = self.fail_focus_query {
            return Err(CoreError::Platform(msg.clone()));
        }
        Ok(self.focus_state.clone())
    }

    fn query_caret(&self) -> Result<CaretContext, CoreError> {
        if let Some(ref msg) = self.fail_caret_query {
            return Err(CoreError::Platform(msg.clone()));
        }
        Ok(self.caret_context.clone())
    }

    fn inject_append(&mut self, text: &str) -> Result<(), CoreError> {
        if let Some(msg) = self.fail_next_inject.take() {
            return Err(CoreError::Platform(msg));
        }
        self.buffer.push_str(text);
        self.recorded_ops.push(InjectedOp::Append {
            text: text.to_string(),
        });
        Ok(())
    }

    fn inject_replace(
        &mut self,
        backspaces: usize,
        replacement: &str,
        is_electron: bool,
    ) -> Result<(), CoreError> {
        if let Some(msg) = self.fail_next_inject.take() {
            return Err(CoreError::Platform(msg));
        }
        for _ in 0..backspaces {
            self.buffer.pop();
        }
        self.buffer.push_str(replacement);
        self.recorded_ops.push(InjectedOp::Replace {
            backspaces,
            replacement: replacement.to_string(),
            is_electron,
        });
        Ok(())
    }

    fn is_hwkb_text_prediction_enabled(&self) -> bool {
        self.hwkb_prediction_enabled
    }
}

#[cfg(test)]
mod tests {
    use core_types::{AcceptedEdit, InputState};

    use super::*;

    #[test]
    fn mock_adapter_minimal_diff_replace_and_atomic_undo() {
        let mut mock = MockPlatformAdapter::with_verified_focus("bugün cok");
        let mut state = InputState::from_text("bugün cok");

        // Deasciifier minimal-diff replace: "cok" -> "çok" (3 backspaces, insert "çok")
        mock.inject_replace(3, "çok", true).unwrap();
        state.record_accepted(AcceptedEdit {
            previous_text: "cok".into(),
            inserted_text: "çok".into(),
            replaced_chars: 3,
            timestamp_ms: 100,
        });
        assert_eq!(mock.buffer(), "bugün çok");
        assert_eq!(state.buffer(), "bugün çok");

        // Atomic 1-Backspace Undo reverts target app buffer identically to shadow InputState
        let undone = state.pop_atomic_undo().expect("pending undo");
        mock.inject_replace(undone.undo_backspaces(), undone.restore_text(), true)
            .unwrap();
        assert_eq!(mock.buffer(), "bugün cok");
        assert_eq!(state.buffer(), "bugün cok");

        assert_eq!(
            mock.recorded_ops(),
            &[
                InjectedOp::Replace {
                    backspaces: 3,
                    replacement: "çok".into(),
                    is_electron: true,
                },
                InjectedOp::Replace {
                    backspaces: 3,
                    replacement: "cok".into(),
                    is_electron: true,
                },
            ]
        );
    }

    #[test]
    fn mock_adapter_append_and_atomic_undo() {
        let mut mock = MockPlatformAdapter::with_verified_focus("merh");
        let mut state = InputState::from_text("merh");

        mock.inject_append("aba").unwrap();
        state.record_accepted(AcceptedEdit {
            previous_text: String::new(),
            inserted_text: "aba".into(),
            replaced_chars: 0,
            timestamp_ms: 200,
        });
        assert_eq!(mock.buffer(), "merhaba");

        let undone = state.pop_atomic_undo().expect("pending undo");
        mock.inject_replace(undone.undo_backspaces(), undone.restore_text(), false)
            .unwrap();
        assert_eq!(mock.buffer(), "merh");
        assert_eq!(state.buffer(), "merh");
    }

    #[test]
    fn mock_adapter_controls_focus_caret_queue_and_errors() {
        let mut mock = MockPlatformAdapter::new();
        // Default mock focus is fail-closed
        assert!(!mock.query_focus().unwrap().can_suggest());
        assert!(!mock.is_hwkb_text_prediction_enabled());

        mock.set_hwkb_text_prediction_enabled(true);
        assert!(mock.is_hwkb_text_prediction_enabled());

        mock.simulate_user_typing("gün ", 50);
        assert_eq!(mock.buffer(), "gün ");
        assert_eq!(
            mock.poll_event(),
            Some(EditAction::InsertText {
                text: "g".into(),
                timestamp_ms: 50
            })
        );
        assert_eq!(
            mock.recv_event_timeout(Duration::from_millis(1)),
            Some(EditAction::InsertText {
                text: "ü".into(),
                timestamp_ms: 51
            })
        );
        assert_eq!(
            mock.poll_event(),
            Some(EditAction::InsertText {
                text: "n".into(),
                timestamp_ms: 52
            })
        );
        assert_eq!(
            mock.poll_event(),
            Some(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: 53
            })
        );
        assert_eq!(mock.poll_event(), None);

        mock.set_fail_next_inject(Some("uipi blocked".into()));
        assert!(mock.inject_append("abc").is_err());
        // One-shot failure clears automatically
        assert!(mock.inject_append("abc").is_ok());
        assert_eq!(mock.buffer(), "gün abc");
    }
}
