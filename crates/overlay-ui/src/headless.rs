//! Headless [`OverlayRenderer`] implementation for deterministic unit tests and
//! `replay_eval` benchmarks without creating OS windows.

use core_types::{CoreError, OverlayRenderer, Rect, RenderCommand, RenderMode};

use crate::layout::{compute_overlay_geometry, OverlayGeometry};

/// In-memory test double implementing [`OverlayRenderer`].
///
/// Records every [`RenderCommand`] passed to [`OverlayRenderer::render`], tracks
/// visibility transitions, and computes [`OverlayGeometry`] for verification.
#[derive(Debug, Clone)]
pub struct HeadlessOverlayRenderer {
    history: Vec<RenderCommand>,
    visible: bool,
    render_count: usize,
    hide_count: usize,
    monitor_bounds: Option<Rect>,
    dpi: u32,
    last_geometry: Option<OverlayGeometry>,
}

impl Default for HeadlessOverlayRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadlessOverlayRenderer {
    /// Creates a new headless renderer with default 96 DPI and no monitor clipping.
    #[must_use]
    pub fn new() -> Self {
        Self {
            history: Vec::new(),
            visible: false,
            render_count: 0,
            hide_count: 0,
            monitor_bounds: None,
            dpi: 96,
            last_geometry: None,
        }
    }

    /// Creates a headless renderer configured with virtual monitor bounds and DPI.
    #[must_use]
    pub fn with_display(monitor_bounds: Rect, dpi: u32) -> Self {
        Self {
            monitor_bounds: Some(monitor_bounds),
            dpi: if dpi == 0 { 96 } else { dpi },
            ..Self::new()
        }
    }

    /// Returns all recorded [`RenderCommand`]s in chronological order.
    #[must_use]
    pub fn history(&self) -> &[RenderCommand] {
        &self.history
    }

    /// Returns the most recent [`RenderCommand`], if any.
    #[must_use]
    pub fn last_command(&self) -> Option<&RenderCommand> {
        self.history.last()
    }

    /// Returns the [`OverlayGeometry`] computed for the last visible render command.
    #[must_use]
    pub fn last_geometry(&self) -> Option<&OverlayGeometry> {
        self.last_geometry.as_ref()
    }

    /// Returns `true` if the overlay is currently visible.
    #[must_use]
    pub const fn visible(&self) -> bool {
        self.visible
    }

    /// Returns the total number of [`OverlayRenderer::render`] invocations.
    #[must_use]
    pub const fn render_count(&self) -> usize {
        self.render_count
    }

    /// Returns the total number of [`OverlayRenderer::hide`] invocations.
    #[must_use]
    pub const fn hide_count(&self) -> usize {
        self.hide_count
    }

    /// Resets recorded history, counters, and visibility state.
    pub fn clear(&mut self) {
        self.history.clear();
        self.visible = false;
        self.render_count = 0;
        self.hide_count = 0;
        self.last_geometry = None;
    }
}

impl OverlayRenderer for HeadlessOverlayRenderer {
    fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError> {
        self.render_count += 1;
        self.history.push(cmd.clone());

        if cmd.mode == RenderMode::Suppressed {
            self.visible = false;
            self.last_geometry = None;
            return Ok(());
        }

        match compute_overlay_geometry(cmd, self.monitor_bounds, self.dpi) {
            Some(geom) => {
                self.visible = true;
                self.last_geometry = Some(geom);
            }
            None => {
                self.visible = false;
                self.last_geometry = None;
            }
        }

        Ok(())
    }

    fn hide(&mut self) -> Result<(), CoreError> {
        self.hide_count += 1;
        self.visible = false;
        self.last_geometry = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{CaretContext, Suggestion, SuggestionSource};

    fn sample_cmd(mode: RenderMode, text: Option<&str>) -> RenderCommand {
        RenderCommand {
            mode,
            suggestion: text.map(|s| Suggestion::AppendSuffix {
                suffix: s.into(),
                confidence: 0.9,
                source: SuggestionSource::Lexicon,
            }),
            caret: CaretContext {
                rect: Some(Rect::new(100, 100, 2, 18)),
                font_height_px: Some(16.0),
                is_end_of_line: true,
                ..CaretContext::default()
            },
            ..RenderCommand::default()
        }
    }

    #[test]
    fn headless_renderer_tracks_commands_visibility_and_counts() {
        let mut renderer = HeadlessOverlayRenderer::with_display(Rect::new(0, 0, 1920, 1080), 96);
        assert!(!renderer.visible());
        assert_eq!(renderer.render_count(), 0);
        assert_eq!(renderer.hide_count(), 0);
        assert!(renderer.last_command().is_none());

        let cmd1 = sample_cmd(RenderMode::InlineGhost, Some("haba"));
        renderer.render(&cmd1).expect("render inline");
        assert!(renderer.visible());
        assert_eq!(renderer.render_count(), 1);
        assert_eq!(renderer.last_command(), Some(&cmd1));
        assert!(renderer.last_geometry().is_some());

        // Suppressed render command hides overlay cleanly.
        let cmd2 = sample_cmd(RenderMode::Suppressed, Some("haba"));
        renderer.render(&cmd2).expect("render suppressed");
        assert!(!renderer.visible());
        assert_eq!(renderer.render_count(), 2);
        assert_eq!(renderer.last_command(), Some(&cmd2));
        assert!(renderer.last_geometry().is_none());

        // Floating pill becomes visible again.
        let cmd3 = sample_cmd(RenderMode::FloatingPill, Some("teşekkürler"));
        renderer.render(&cmd3).expect("render pill");
        assert!(renderer.visible());
        assert_eq!(renderer.render_count(), 3);
        assert!(renderer.last_geometry().unwrap().is_pill);

        // Explicit hide updates counter and visibility.
        renderer.hide().expect("hide");
        assert!(!renderer.visible());
        assert_eq!(renderer.hide_count(), 1);
        assert_eq!(renderer.history().len(), 3);

        renderer.clear();
        assert_eq!(renderer.render_count(), 0);
        assert_eq!(renderer.hide_count(), 0);
        assert!(renderer.history().is_empty());
    }
}
