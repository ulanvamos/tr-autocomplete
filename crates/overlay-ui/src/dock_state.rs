//! What the status capsule shows and where it goes, the same on every system.

use core_types::{AppCategory, Rect};

use crate::layout::DEFAULT_ACCEPT_BADGE_LABEL;
use crate::theme::ColorRgba;

const DOCK_BOTTOM_MARGIN_DIP: f32 = 14.0;
const DOCK_MAX_SUGGESTION_CHARS: usize = 36;

/// Snapshot of daemon status & active suggestion displayed by the Wispr Flow floating capsule.
#[derive(Debug, Clone, PartialEq)]
pub struct DockState {
    /// Whether the floating capsule is enabled and should be shown on screen.
    pub visible: bool,
    /// Whether autocomplete is currently paused.
    pub paused: bool,
    /// Short label for the active AI backend (`"Kumru"`, `"Gemini"`); empty for the light engine.
    pub ai_backend_label: String,
    /// Whether semantic AI is currently active/enabled.
    pub ai_active: bool,
    /// Active target application category (`Chat`, `Email`, `Docs`, `General`).
    pub app_category: AppCategory,
    /// Keycap badge for accepting suggestions (e.g. `"→"`, `"Tab ⇥"`).
    pub accept_badge: String,
    /// Active suggestion preview text (when `Some`, the capsule expands cleanly to display it).
    pub active_suggestion_text: Option<String>,
    /// Short source badge for the active suggestion (e.g. `"Kumru"`, `"Stil"`).
    pub suggestion_source_label: Option<String>,
    /// Confidence score `[0.0, 1.0]` of the active suggestion.
    pub confidence: f32,
}

impl DockState {
    /// Shown while there is no suggestion: the program's name, and the model if a larger one runs.
    pub(crate) fn idle_text(&self) -> String {
        if self.ai_active && !self.ai_backend_label.is_empty() {
            // Short, and the program's name is there already.
            let model = self.ai_backend_label.trim_start_matches("TRFlow-");
            format!("TR · {model}")
        } else {
            "TR Flow".to_string()
        }
    }
}

impl DockState {
    pub(crate) fn is_suggesting(&self) -> bool {
        self.active_suggestion_text.as_deref().is_some_and(|s| !s.trim().is_empty())
    }
}

/// The words on the capsule.
pub(crate) struct DockText {
    pub(crate) primary: String,
    /// Which engine a suggestion comes from, if that is worth a mention.
    pub(crate) source: Option<String>,
    pub(crate) keycap: String,
}

impl DockText {
    pub(crate) fn of(state: &DockState) -> Self {
        let suggestion = state.active_suggestion_text.as_deref().filter(|_| state.is_suggesting());
        let primary = match suggestion {
            Some(text) => truncate_dock_preview(text, DOCK_MAX_SUGGESTION_CHARS),
            None if state.paused => "Duraklatıldı".to_string(),
            None => state.idle_text(),
        };
        let source = state
            .suggestion_source_label
            .clone()
            .filter(|s| suggestion.is_some() && !s.is_empty());
        let keycap = if state.accept_badge.trim().is_empty() {
            DEFAULT_ACCEPT_BADGE_LABEL.to_string()
        } else {
            state.accept_badge.clone()
        };
        Self { primary, source, keycap }
    }
}

impl Default for DockState {
    fn default() -> Self {
        Self {
            visible: true,
            paused: false,
            ai_backend_label: "Kumru".to_string(),
            ai_active: true,
            app_category: AppCategory::General,
            accept_badge: DEFAULT_ACCEPT_BADGE_LABEL.to_string(),
            active_suggestion_text: None,
            suggestion_source_label: None,
            confidence: 0.0,
        }
    }
}

/// Physical pixel placement rectangle for the bottom-center floating capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DockGeometry {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub dpi: u32,
}

/// What the user did to the capsule with the mouse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockEvent {
    Moved(DockPlace),
    /// Pressed the button that hides it.
    Closed,
}

/// Where the user put the middle of the capsule, in screen pixels; `None` for the usual place.
pub type DockPlace = Option<(i32, i32)>;

/// Computes the screen position of the floating capsule inside `work_area`: around `place`, or at
/// the bottom center.
#[must_use]
pub fn compute_dock_geometry(
    place: DockPlace,
    work_area: Rect,
    dpi: u32,
    width_px: i32,
    height_px: i32,
) -> DockGeometry {
    let eff_dpi = dpi.max(96);
    let scale = eff_dpi as f32 / 96.0;
    let margin_bottom = (DOCK_BOTTOM_MARGIN_DIP * scale).round() as i32;
    let max_w = (work_area.width - 24).max(120);
    let w = width_px.clamp(120, max_w);
    let h = height_px.clamp(24, 64);

    let (x, y) = match place {
        // Kept on the screen, also when it grows for a suggestion or a monitor is gone.
        Some((cx, cy)) => (
            (cx - w / 2).min(work_area.right() - w).max(work_area.x),
            (cy - h / 2).min(work_area.bottom() - h).max(work_area.y),
        ),
        None => (
            work_area.x + (work_area.width - w) / 2,
            (work_area.y + work_area.height - h - margin_bottom).max(work_area.y + 8),
        ),
    };

    DockGeometry {
        x,
        y,
        width: w,
        height: h,
        dpi: eff_dpi,
    }
}

/// Truncates a suggestion preview cleanly at a character boundary with an ellipsis if too long.
#[must_use]
pub fn truncate_dock_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars || max_chars < 4 {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Returns the Turkish short label for an [`AppCategory`].
#[must_use]
pub fn app_category_short_tr(cat: AppCategory) -> &'static str {
    match cat {
        AppCategory::Chat => "Sohbet",
        AppCategory::Email => "E-posta",
        AppCategory::Docs => "Belge",
        AppCategory::Tech => "Teknik",
        AppCategory::General => "Genel",
    }
}

pub(crate) struct DockPalette {
    pub(crate) bg: ColorRgba,
    pub(crate) border: ColorRgba,
    pub(crate) inner_highlight: ColorRgba,
    pub(crate) text_primary: ColorRgba,
    pub(crate) text_muted: ColorRgba,
    pub(crate) badge_bg: ColorRgba,
    pub(crate) badge_border: ColorRgba,
    pub(crate) badge_text: ColorRgba,
    pub(crate) source_bg: ColorRgba,
    pub(crate) source_text: ColorRgba,
    pub(crate) dot_core: ColorRgba,
    pub(crate) dot_glow: ColorRgba,
}

impl DockPalette {
    pub(crate) fn for_state(state: &DockState) -> Self {
        let (dot_core, dot_glow) = if state.paused {
            (
                ColorRgba::new(1.0, 0.72, 0.11, 0.95), // Paused
                ColorRgba::new(1.0, 0.72, 0.11, 0.18),
            )
        } else if state.active_suggestion_text.is_some() {
            (
                ColorRgba::new(0.73, 0.93, 0.12, 1.0), // Marker green: active
                ColorRgba::new(0.73, 0.93, 0.12, 0.24),
            )
        } else if state.ai_active {
            (
                ColorRgba::new(1.0, 1.0, 1.0, 0.92), // Idle
                ColorRgba::new(1.0, 1.0, 1.0, 0.14),
            )
        } else {
            (
                ColorRgba::new(0.65, 0.71, 0.67, 0.90),
                ColorRgba::new(0.65, 0.71, 0.67, 0.12),
            )
        };

        // The capsule is the dashboard's ink in both themes, so it reads on any wallpaper.
        Self {
            bg: ColorRgba::new(0.090, 0.129, 0.106, 0.96),
            border: ColorRgba::new(1.0, 1.0, 1.0, 0.20),
            inner_highlight: ColorRgba::new(1.0, 1.0, 1.0, 0.04),
            text_primary: ColorRgba::new(1.0, 1.0, 1.0, 0.98),
            text_muted: ColorRgba::new(0.78, 0.83, 0.79, 0.92),
            badge_bg: ColorRgba::new(1.0, 1.0, 1.0, 0.09),
            badge_border: ColorRgba::new(1.0, 1.0, 1.0, 0.15),
            badge_text: ColorRgba::new(1.0, 1.0, 1.0, 0.94),
            source_bg: ColorRgba::new(1.0, 1.0, 1.0, 0.08),
            source_text: ColorRgba::new(0.82, 0.87, 0.83, 0.92),
            dot_core,
            dot_glow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_geometry_centers_horizontally_above_taskbar() {
        let work = Rect::new(0, 0, 1920, 1040);
        let geom = compute_dock_geometry(None, work, 96, 220, 32);
        assert_eq!(geom.x, (1920 - 220) / 2);
        assert_eq!(geom.y, 1040 - 32 - 14);
        assert_eq!(geom.width, 220);
        assert_eq!(geom.height, 32);
    }

    #[test]
    fn dock_geometry_scales_margin_with_dpi() {
        let work = Rect::new(0, 0, 2560, 1392);
        let geom = compute_dock_geometry(None, work, 144, 300, 48);
        assert_eq!(geom.y, 1392 - 48 - 21);
        assert_eq!(geom.dpi, 144);
    }

    #[test]
    fn a_moved_dock_grows_around_its_middle_and_stays_on_the_screen() {
        let work = Rect::new(-1920, 0, 1920, 1040);
        let small = compute_dock_geometry(Some((-900, 300)), work, 96, 200, 26);
        let large = compute_dock_geometry(Some((-900, 300)), work, 96, 400, 34);
        assert_eq!((small.x, small.y), (-1000, 287));
        assert_eq!((large.x, large.y), (-1100, 283));
        // Dragged beyond the corner, or its monitor is gone.
        let corner = compute_dock_geometry(Some((5000, 5000)), work, 96, 200, 26);
        assert_eq!((corner.x, corner.y), (-200, 1014));
        let other = compute_dock_geometry(Some((-5000, -50)), work, 96, 200, 26);
        assert_eq!((other.x, other.y), (-1920, 0));
    }

    #[test]
    fn the_light_engine_is_not_named() {
        let light = DockState { ai_backend_label: String::new(), ..DockState::default() };
        assert_eq!(light.idle_text(), "TR Flow");
        assert_eq!(DockState { ai_active: false, ..DockState::default() }.idle_text(), "TR Flow");
        assert_eq!(DockState::default().idle_text(), "TR · Kumru");
        let large = DockState { ai_backend_label: "TRFlow-Bilge-5B WSP".into(), ..DockState::default() };
        assert_eq!(large.idle_text(), "TR · Bilge-5B WSP");
    }

    #[test]
    fn truncate_dock_preview_respects_unicode_boundaries() {
        let s = "teşekkürler görüşmek üzere yarın öğleden sonra";
        let truncated = truncate_dock_preview(s, 18);
        assert_eq!(truncated.chars().count(), 18);
        assert!(truncated.ends_with('…'));
        assert_eq!(truncate_dock_preview("merhaba", 18), "merhaba");
    }
}
