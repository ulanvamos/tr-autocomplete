//! Tiered rendering router, DPI-aware overlay geometry calculator, and
//! prefix-consumption flicker-free state tracker.

use core_types::{CaretContext, FocusState, Rect, RenderCommand, RenderMode, Suggestion};

/// Minimum sane font height (in physical pixels) eligible for inline ghost text.
pub const MIN_INLINE_FONT_HEIGHT_PX: f32 = 8.0;

/// Maximum sane font height (in physical pixels) eligible for inline ghost text.
pub const MAX_INLINE_FONT_HEIGHT_PX: f32 = 96.0;

/// Safety margin (in physical pixels) from the right edge of the target edit control.
pub const INLINE_RIGHT_MARGIN_PX: i32 = 4;

/// Legacy Tab keycap hint label retained for backward compatibility with existing callers/tests.
pub const TAB_BADGE_LABEL: &str = "Tab ⇥";

/// Default keycap hint label rendered inside the floating pill (`Right` arrow accept default).
pub const DEFAULT_ACCEPT_BADGE_LABEL: &str = "→";

/// Computed physical-pixel placement and presentation payload for the overlay window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayGeometry {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub dpi: u32,
    pub is_pill: bool,
    /// Whether it goes above the caret if there is room, instead of below.
    pub above: bool,
    pub text: String,
}

/// Estimates horizontal text advance width in physical pixels for a given font height.
///
/// Used for fast pre-render fit checks in [`decide_render_mode`] and initial sizing in
/// [`compute_overlay_geometry`] before DirectWrite measures exact glyph metrics.
#[must_use]
pub fn estimate_text_width_px(text: &str, font_height_px: f32) -> i32 {
    if text.is_empty() || !font_height_px.is_finite() || font_height_px <= 0.0 {
        return 0;
    }

    let mut total = 0.0_f32;
    for ch in text.chars() {
        let advance_ratio = match ch {
            'i' | 'ı' | 'l' | 'j' | 't' | 'f' | 'r' | 'I' | 'İ' | '.' | ',' | ':' | ';' | '\''
            | '`' | '!' | '|' | ' ' => 0.36,
            'm' | 'w' | 'M' | 'W' | '⇥' | '→' => 0.82,
            c if c.is_uppercase() => 0.68,
            _ => 0.56,
        };
        total += font_height_px * advance_ratio;
    }

    total.ceil().max(1.0) as i32
}

/// Decides whether a suggestion should render as inline ghost text, a floating pill,
/// or be completely suppressed.
///
/// Tiered safety policy:
/// 1. Fail-closed: if `!focus.can_suggest()`, `caret.rect.is_none()`, or the display text
///    is empty, returns [`RenderMode::Suppressed`].
/// 2. [`Suggestion::ReplaceCurrentWord`] ALWAYS uses [`RenderMode::FloatingPill`] so
///    mutated/deasciified replacements never overlap existing text inline.
/// 3. [`Suggestion::AppendSuffix`] uses [`RenderMode::InlineGhost`] only when:
///    - `caret.is_end_of_line` is `true`,
///    - the suffix is single-line (no `\n` or `\r`),
///    - `caret.font_height_px` is known and within `8.0..=96.0`,
///    - and if `caret.control_bounds` is known, `caret.right() + est_width <= control.right() - 4`.
///
///    Otherwise it gracefully falls back to [`RenderMode::FloatingPill`].
#[must_use]
pub fn decide_render_mode(
    suggestion: &Suggestion,
    caret: &CaretContext,
    focus: &FocusState,
) -> RenderMode {
    if !focus.can_suggest() {
        return RenderMode::Suppressed;
    }

    let Some(caret_rect) = caret.rect else {
        return RenderMode::Suppressed;
    };

    if suggestion.display_text().is_empty() {
        return RenderMode::Suppressed;
    }

    match suggestion {
        Suggestion::ReplaceCurrentWord { .. } => RenderMode::FloatingPill,
        Suggestion::AppendSuffix { suffix, .. } => {
            if !caret.is_end_of_line || suffix.contains('\n') || suffix.contains('\r') {
                return RenderMode::FloatingPill;
            }

            let Some(font_h) = caret.font_height_px else {
                return RenderMode::FloatingPill;
            };
            if !font_h.is_finite()
                || !(MIN_INLINE_FONT_HEIGHT_PX..=MAX_INLINE_FONT_HEIGHT_PX).contains(&font_h)
            {
                return RenderMode::FloatingPill;
            }

            if let Some(bounds) = caret.control_bounds {
                let est_width = estimate_text_width_px(suffix, font_h);
                let fits = !bounds.is_empty()
                    && caret_rect.right().saturating_add(est_width)
                        <= bounds.right().saturating_sub(INLINE_RIGHT_MARGIN_PX);
                if !fits {
                    return RenderMode::FloatingPill;
                }
            }

            RenderMode::InlineGhost
        }
    }
}

/// Formats the floating pill display string (`"{display}  Tab ⇥"`).
#[must_use]
pub fn format_pill_text(display: &str) -> String {
    format_pill_text_with_badge(display, TAB_BADGE_LABEL)
}

/// Formats the floating pill display string using a custom accept-key badge label
/// (e.g. `"→"`, `"Ctrl+Space"`, `"Tab ⇥"`, or `"Tab / →"`).
#[must_use]
pub fn format_pill_text_with_badge(display: &str, badge_label: &str) -> String {
    let badge = if badge_label.trim().is_empty() {
        DEFAULT_ACCEPT_BADGE_LABEL
    } else {
        badge_label
    };
    format!("{display}  {badge}")
}

/// Computes the physical-pixel bounding box and presentation text for a [`RenderCommand`].
///
/// - [`RenderMode::Suppressed`], missing suggestion, empty text, or missing caret rect
///   returns `None`.
/// - [`RenderMode::InlineGhost`] places text at `caret.right() + 1`, baseline-aligned to
///   the caret rectangle.
/// - [`RenderMode::FloatingPill`] places a DPI-scaled pill below the caret
///   (`caret.bottom() + gap`), flipping above the caret (`caret.y - height - gap`) when
///   near the bottom edge of `monitor_bounds`, and clamping horizontally inside
///   `monitor_bounds`.
#[must_use]
pub fn compute_overlay_geometry(
    cmd: &RenderCommand,
    monitor_bounds: Option<Rect>,
    dpi: u32,
) -> Option<OverlayGeometry> {
    compute_overlay_geometry_with_badge(cmd, monitor_bounds, dpi, TAB_BADGE_LABEL)
}

/// Computes the physical-pixel bounding box and presentation text for a [`RenderCommand`]
/// using a custom floating-pill badge label.
#[must_use]
pub fn compute_overlay_geometry_with_badge(
    cmd: &RenderCommand,
    monitor_bounds: Option<Rect>,
    dpi: u32,
    badge_label: &str,
) -> Option<OverlayGeometry> {
    if cmd.mode == RenderMode::Suppressed {
        return None;
    }

    let suggestion = cmd.suggestion.as_ref()?;
    let caret_rect = cmd.caret.rect?;
    let display = suggestion.display_text();
    if display.is_empty() {
        return None;
    }

    let dpi = if dpi == 0 { 96 } else { dpi };
    let scale = dpi as f32 / 96.0;
    let effective_badge = if badge_label.trim().is_empty() {
        DEFAULT_ACCEPT_BADGE_LABEL
    } else {
        badge_label
    };

    match cmd.mode {
        RenderMode::Suppressed => None,
        RenderMode::InlineGhost => {
            let font_h = cmd
                .caret
                .font_height_px
                .filter(|h| h.is_finite() && *h > 0.0)
                .unwrap_or_else(|| caret_rect.height.max(12) as f32)
                .clamp(MIN_INLINE_FONT_HEIGHT_PX, MAX_INLINE_FONT_HEIGHT_PX);

            let text_w = estimate_text_width_px(display, font_h);
            let pad_right = (8.0 * scale).ceil() as i32;
            let width = text_w.saturating_add(pad_right).max(1);
            let height = (font_h * 1.25)
                .ceil()
                .max(caret_rect.height as f32)
                .max(12.0) as i32;

            let x = caret_rect.right().saturating_add(1);
            let y = baseline_aligned_y(caret_rect, font_h, height);

            let mut geom = OverlayGeometry {
                x,
                y,
                width,
                height,
                dpi,
                is_pill: false,
                above: false,
                text: display.to_string(),
            };

            if let Some(mon) = monitor_bounds {
                clamp_rect_to_monitor(&mut geom, mon);
            }

            Some(geom)
        }
        RenderMode::FloatingPill => {
            let pill_font_px = 13.5 * scale;
            let badge_font_px = 11.5 * scale;
            let pad_x = (10.0 * scale).round() as i32;
            let pad_y = (6.0 * scale).round() as i32;
            let gap_x = (10.0 * scale).round() as i32;
            let badge_pad_x = (6.0 * scale).round() as i32;

            let text_w = if cmd.list.is_empty() {
                estimate_text_width_px(display, pill_font_px)
            } else {
                let widths = cmd.list.iter().map(|w| estimate_text_width_px(w, pill_font_px));
                widths.max().unwrap_or(0)
            };
            let badge_w = estimate_text_width_px(effective_badge, badge_font_px)
                .saturating_add(badge_pad_x * 2);
            let min_w = (72.0 * scale).round() as i32;
            let width = (pad_x * 2 + text_w + gap_x + badge_w).max(min_w);

            let min_h = (26.0 * scale).round() as i32;
            let row_h = ((pill_font_px * 1.35).ceil() as i32 + pad_y * 2).max(min_h);
            let height = row_h * cmd.list.len().max(1) as i32;

            let mut geom = OverlayGeometry {
                x: caret_rect.x,
                y: caret_rect.bottom(),
                width,
                height,
                dpi,
                is_pill: true,
                above: !cmd.list.is_empty(),
                text: if cmd.list.is_empty() {
                    format_pill_text_with_badge(display, effective_badge)
                } else {
                    list_rows(cmd).map(|(_, w)| w).collect::<Vec<_>>().join("\n")
                },
            };

            place_pill_relative_to_caret(&mut geom, caret_rect, monitor_bounds);
            Some(geom)
        }
    }
}

/// The rows of the open list from top to bottom, each with its index in `cmd.list`. The best one is
/// at the bottom, next to the text, so that `↑` goes up.
pub fn list_rows(cmd: &RenderCommand) -> impl Iterator<Item = (usize, &str)> {
    cmd.list.iter().map(String::as_str).enumerate().rev()
}

/// Refines an [`OverlayGeometry`] with exact glyph-measured dimensions while preserving
/// baseline alignment, bottom-edge flip, and horizontal monitor clamping.
pub fn refine_geometry_with_measured_size(
    geom: &mut OverlayGeometry,
    caret_rect: Rect,
    font_height_px: f32,
    measured_width: i32,
    measured_height: i32,
    monitor_bounds: Option<Rect>,
) {
    geom.width = measured_width.max(1);
    geom.height = measured_height.max(1);

    if geom.is_pill {
        geom.x = caret_rect.x;
        place_pill_relative_to_caret(geom, caret_rect, monitor_bounds);
    } else {
        geom.x = caret_rect.right().saturating_add(1);
        geom.y = baseline_aligned_y(caret_rect, font_height_px, geom.height);
        if let Some(mon) = monitor_bounds {
            clamp_rect_to_monitor(geom, mon);
        }
    }
}

#[inline]
fn baseline_aligned_y(caret_rect: Rect, font_height_px: f32, overlay_height: i32) -> i32 {
    let caret_h = caret_rect.height.max(font_height_px.round() as i32).max(1) as f32;
    let caret_baseline = caret_rect.y as f32 + caret_h * 0.80;
    let overlay_baseline = overlay_height as f32 * 0.80;
    (caret_baseline - overlay_baseline).round() as i32
}

fn place_pill_relative_to_caret(
    geom: &mut OverlayGeometry,
    caret_rect: Rect,
    monitor_bounds: Option<Rect>,
) {
    let scale = (geom.dpi.max(96) as f32) / 96.0;
    let gap_y = (4.0 * scale).round().max(4.0) as i32;

    let mut x = caret_rect.x;
    let mut y = caret_rect.bottom().saturating_add(gap_y);
    if geom.above {
        let top = caret_rect.y.saturating_sub(geom.height).saturating_sub(gap_y);
        if monitor_bounds.is_none_or(|mon| top >= mon.y) {
            y = top;
        }
    }

    if let Some(mon) = monitor_bounds {
        if y.saturating_add(geom.height) > mon.bottom() {
            let flipped_y = caret_rect
                .y
                .saturating_sub(geom.height)
                .saturating_sub(gap_y);
            if flipped_y >= mon.y {
                y = flipped_y;
            } else if geom.height < mon.height {
                y = flipped_y.clamp(mon.y, mon.bottom().saturating_sub(geom.height));
            } else {
                y = mon.y;
            }
        } else if y < mon.y {
            y = mon.y;
        }

        if geom.width < mon.width {
            x = x.clamp(mon.x, mon.right().saturating_sub(geom.width));
        } else {
            x = mon.x;
        }
    }

    geom.x = x;
    geom.y = y;
}

fn clamp_rect_to_monitor(geom: &mut OverlayGeometry, mon: Rect) {
    if geom.width < mon.width {
        geom.x = geom.x.clamp(mon.x, mon.right().saturating_sub(geom.width));
    } else {
        geom.x = mon.x;
    }
    if geom.height < mon.height {
        geom.y = geom.y.clamp(mon.y, mon.bottom().saturating_sub(geom.height));
    } else {
        geom.y = mon.y;
    }
}

/// Outcome of feeding user-typed text into [`PrefixStabilityTracker`].
#[derive(Debug, Clone, PartialEq)]
pub enum PrefixUpdate {
    /// No active suggestion was being displayed.
    NoActive,
    /// Typed text matched a strict prefix of the active ghost suffix; the suffix was
    /// shrunk smoothly in-place without hiding the overlay.
    Shrunk(Suggestion),
    /// Typed text matched and completely consumed the active ghost suffix.
    FullyConsumed,
    /// Typed text diverged from the active suggestion (or the active suggestion was a
    /// full-word replacement), so the active suggestion was cleared.
    Invalidated,
}

/// Tracks the currently displayed suggestion so that typing characters matching the
/// ghost text prefix shrinks the displayed suffix smoothly without hide/show flicker.
#[derive(Debug, Default, Clone)]
pub struct PrefixStabilityTracker {
    active: Option<Suggestion>,
}

impl PrefixStabilityTracker {
    /// Creates an empty tracker with no active suggestion.
    #[must_use]
    pub const fn new() -> Self {
        Self { active: None }
    }

    /// Returns the currently tracked suggestion, if any.
    #[must_use]
    pub fn active(&self) -> Option<&Suggestion> {
        self.active.as_ref()
    }

    /// Sets or replaces the active displayed suggestion.
    pub fn set_active(&mut self, suggestion: Option<Suggestion>) {
        self.active = suggestion.filter(|s| !s.display_text().is_empty());
    }

    /// Clears any active suggestion.
    pub fn clear(&mut self) {
        self.active = None;
    }

    /// Processes a single character typed by the user.
    pub fn on_char_inserted(&mut self, ch: char) -> PrefixUpdate {
        let mut buf = [0_u8; 4];
        self.on_text_inserted(ch.encode_utf8(&mut buf))
    }

    /// Processes inserted text against the active suggestion.
    ///
    /// When the active suggestion is [`Suggestion::AppendSuffix`] and its suffix starts
    /// with `inserted`, the suffix is shrunk smoothly in-place and [`PrefixUpdate::Shrunk`]
    /// is returned (or [`PrefixUpdate::FullyConsumed`] when no characters remain).
    pub fn on_text_inserted(&mut self, inserted: &str) -> PrefixUpdate {
        if inserted.is_empty() {
            return match &self.active {
                Some(s) => PrefixUpdate::Shrunk(s.clone()),
                None => PrefixUpdate::NoActive,
            };
        }

        match &mut self.active {
            None => PrefixUpdate::NoActive,
            Some(Suggestion::AppendSuffix {
                suffix,
                confidence,
                source,
            }) => {
                if let Some(rest) = suffix.strip_prefix(inserted) {
                    if rest.is_empty() {
                        self.active = None;
                        PrefixUpdate::FullyConsumed
                    } else {
                        let remaining = rest.to_string();
                        *suffix = remaining.clone();
                        PrefixUpdate::Shrunk(Suggestion::AppendSuffix {
                            suffix: remaining,
                            confidence: *confidence,
                            source: *source,
                        })
                    }
                } else {
                    self.active = None;
                    PrefixUpdate::Invalidated
                }
            }
            Some(Suggestion::ReplaceCurrentWord { .. }) => {
                self.active = None;
                PrefixUpdate::Invalidated
            }
        }
    }

    /// Reconciles a freshly computed suggestion from the engine against the currently
    /// tracked suggestion.
    ///
    /// Returns `true` if the visible presentation changed (caller should render/hide),
    /// or `false` if the newly computed suggestion is visually identical to the already
    /// displayed/shrunk suggestion (allowing the caller to skip a redundant redraw).
    pub fn reconcile(&mut self, incoming: Option<Suggestion>) -> bool {
        let incoming = incoming.filter(|s| !s.display_text().is_empty());
        let visually_same = match (&self.active, &incoming) {
            (None, None) => true,
            (
                Some(Suggestion::AppendSuffix { suffix: a, .. }),
                Some(Suggestion::AppendSuffix { suffix: b, .. }),
            ) => a == b,
            (
                Some(Suggestion::ReplaceCurrentWord {
                    backspaces: ba,
                    replacement: ra,
                    display: da,
                    ..
                }),
                Some(Suggestion::ReplaceCurrentWord {
                    backspaces: bb,
                    replacement: rb,
                    display: db,
                    ..
                }),
            ) => ba == bb && ra == rb && da == db,
            _ => false,
        };

        self.active = incoming;
        !visually_same
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{AppCategory, SuggestionSource};

    fn valid_focus() -> FocusState {
        FocusState {
            hwnd: 0x1234,
            process_name: "notepad.exe".into(),
            window_title: "Not Defteri".into(),
            app_category: AppCategory::Docs,
            focus_verified: true,
            is_password: false,
            is_editable: true,
            is_menu_open: false,
            is_denylisted: false,
            is_fullscreen_game: false,
        }
    }

    fn eol_caret() -> CaretContext {
        CaretContext {
            rect: Some(Rect::new(120, 200, 2, 20)),
            control_bounds: Some(Rect::new(20, 100, 500, 400)),
            font_height_px: Some(16.0),
            font_family: Some("Segoe UI".into()),
            is_end_of_line: true,
            is_dark_theme: Some(false),
            app_category: AppCategory::Docs,
            process_name: "notepad.exe".into(),
            window_title: "Not Defteri".into(),
            is_chromium_or_electron: false,
        }
    }

    fn append_suffix(suffix: &str) -> Suggestion {
        Suggestion::AppendSuffix {
            suffix: suffix.into(),
            confidence: 0.91,
            source: SuggestionSource::Lexicon,
        }
    }

    fn replace_word(display: &str) -> Suggestion {
        Suggestion::ReplaceCurrentWord {
            backspaces: 3,
            replacement: display.into(),
            display: display.into(),
            confidence: 0.94,
            source: SuggestionSource::Deasciifier,
        }
    }

    #[test]
    fn decide_render_mode_inline_ghost_at_eol() {
        let focus = valid_focus();
        let caret = eol_caret();
        let sugg = append_suffix("haba");
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::InlineGhost
        );
    }

    #[test]
    fn decide_render_mode_mid_sentence_uses_floating_pill() {
        let focus = valid_focus();
        let mut caret = eol_caret();
        caret.is_end_of_line = false;
        let sugg = append_suffix("haba");
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );
    }

    #[test]
    fn decide_render_mode_overflowing_control_right_edge_uses_floating_pill() {
        let focus = valid_focus();
        let mut caret = eol_caret();
        // Caret right is 490, control right is 520 (only 30px left, minus 4px margin = 26px).
        caret.rect = Some(Rect::new(488, 200, 2, 20));
        let sugg = append_suffix("verebileceğimiz");
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );
    }

    #[test]
    fn decide_render_mode_unknown_or_insane_font_height_uses_floating_pill() {
        let focus = valid_focus();
        let sugg = append_suffix("haba");

        let mut caret = eol_caret();
        caret.font_height_px = None;
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );

        caret.font_height_px = Some(5.0);
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );

        caret.font_height_px = Some(120.0);
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );
    }

    #[test]
    fn decide_render_mode_replace_current_word_is_always_floating_pill() {
        let focus = valid_focus();
        let caret = eol_caret();
        let sugg = replace_word("çok");
        assert_eq!(
            decide_render_mode(&sugg, &caret, &focus),
            RenderMode::FloatingPill
        );
    }

    #[test]
    fn decide_render_mode_suppressed_for_unverified_password_or_missing_caret() {
        let sugg = append_suffix("haba");
        let caret = eol_caret();

        let mut unverified = valid_focus();
        unverified.focus_verified = false;
        assert_eq!(
            decide_render_mode(&sugg, &caret, &unverified),
            RenderMode::Suppressed
        );

        let mut password = valid_focus();
        password.is_password = true;
        assert_eq!(
            decide_render_mode(&sugg, &caret, &password),
            RenderMode::Suppressed
        );

        let mut no_caret = eol_caret();
        no_caret.rect = None;
        assert_eq!(
            decide_render_mode(&sugg, &no_caret, &valid_focus()),
            RenderMode::Suppressed
        );

        assert_eq!(
            decide_render_mode(&replace_word("çok"), &no_caret, &valid_focus()),
            RenderMode::Suppressed
        );
    }

    #[test]
    fn compute_geometry_inline_ghost_placement() {
        let caret = eol_caret();
        let cmd = RenderCommand {
            mode: RenderMode::InlineGhost,
            suggestion: Some(append_suffix("haba")),
            caret: caret.clone(),
            ..RenderCommand::default()
        };
        let mon = Rect::new(0, 0, 1920, 1080);
        let geom = compute_overlay_geometry(&cmd, Some(mon), 96).expect("geometry");

        assert!(!geom.is_pill);
        assert_eq!(geom.text, "haba");
        assert_eq!(geom.x, caret.rect.unwrap().right() + 1);
        assert_eq!(geom.dpi, 96);
        assert!(geom.width > 0);
        assert!(geom.height >= 20);
        // Baseline aligned to caret y=200, h=20 -> geom.y == 200.
        assert_eq!(geom.y, 200);
    }

    #[test]
    fn compute_geometry_floating_pill_flips_above_at_bottom_edge() {
        let mut caret = eol_caret();
        caret.rect = Some(Rect::new(300, 1052, 2, 20)); // bottom = 1072, near 1080
        let cmd = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(replace_word("teşekkürler")),
            caret,
            ..RenderCommand::default()
        };
        let mon = Rect::new(0, 0, 1920, 1080);
        let geom = compute_overlay_geometry(&cmd, Some(mon), 96).expect("geometry");

        assert!(geom.is_pill);
        assert_eq!(geom.text, "teşekkürler  Tab ⇥");
        // Must flip above caret: caret.y - pill_height - 4
        assert_eq!(geom.y, 1052 - geom.height - 4);
        assert!(geom.y >= mon.y);
        assert!(geom.y + geom.height <= 1052);
    }

    #[test]
    fn an_open_list_goes_above_the_caret_or_below_without_room() {
        let mon = Rect::new(0, 0, 1920, 1080);
        let list_at = |y: i32| {
            let mut caret = eol_caret();
            caret.rect = Some(Rect::new(300, y, 2, 20));
            let cmd = RenderCommand {
                mode: RenderMode::FloatingPill,
                suggestion: Some(append_suffix("iyorum")),
                caret,
                list: ["gidiyorum", "gidelim", "gidecek"].map(String::from).to_vec(),
                selected: 0,
            };
            compute_overlay_geometry(&cmd, Some(mon), 96).expect("geometry")
        };
        let geom = list_at(500);
        assert_eq!(geom.text, "gidecek\ngidelim\ngidiyorum");
        assert_eq!(geom.y + geom.height, 500 - 4);
        assert!(geom.height >= 3 * 26);
        assert_eq!(list_at(30).y, 50 + 4);
    }

    #[test]
    fn compute_geometry_floating_pill_clamps_horizontally() {
        let mon = Rect::new(0, 0, 1920, 1080);

        // Near right edge
        let mut caret_right = eol_caret();
        caret_right.rect = Some(Rect::new(1890, 300, 2, 20));
        let cmd_right = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(replace_word("gerçekleştirebileceğimiz")),
            caret: caret_right,
            ..RenderCommand::default()
        };
        let geom_right = compute_overlay_geometry(&cmd_right, Some(mon), 96).expect("geometry");
        assert_eq!(geom_right.x + geom_right.width, mon.right());
        assert_eq!(geom_right.y, 320 + 4);

        // Left of monitor left edge (e.g., negative secondary coordinate or clipped)
        let mut caret_left = eol_caret();
        caret_left.rect = Some(Rect::new(-40, 300, 2, 20));
        let cmd_left = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(replace_word("merhaba")),
            caret: caret_left,
            ..RenderCommand::default()
        };
        let geom_left = compute_overlay_geometry(&cmd_left, Some(mon), 96).expect("geometry");
        assert_eq!(geom_left.x, mon.x);
    }

    #[test]
    fn compute_geometry_dpi_scaling() {
        let caret = eol_caret();
        let cmd = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(replace_word("günaydın")),
            caret,
            ..RenderCommand::default()
        };
        let mon = Rect::new(0, 0, 3840, 2160);
        let geom_96 = compute_overlay_geometry(&cmd, Some(mon), 96).expect("96 dpi");
        let geom_144 = compute_overlay_geometry(&cmd, Some(mon), 144).expect("144 dpi");
        let geom_192 = compute_overlay_geometry(&cmd, Some(mon), 192).expect("192 dpi");

        assert_eq!(geom_96.dpi, 96);
        assert_eq!(geom_144.dpi, 144);
        assert_eq!(geom_192.dpi, 192);
        assert!(geom_144.width > geom_96.width);
        assert!(geom_144.height > geom_96.height);
        assert!(geom_192.width > geom_144.width);
        assert!(geom_192.height > geom_144.height);
    }

    #[test]
    fn compute_geometry_returns_none_when_suppressed() {
        let cmd = RenderCommand {
            mode: RenderMode::Suppressed,
            suggestion: Some(append_suffix("haba")),
            caret: eol_caret(),
            ..RenderCommand::default()
        };
        assert!(compute_overlay_geometry(&cmd, None, 96).is_none());
    }

    #[test]
    fn prefix_stability_tracker_smooth_turkish_prefix_consumption() {
        let mut tracker = PrefixStabilityTracker::new();
        tracker.set_active(Some(append_suffix("şekkürler")));

        // User types 'ş' (multi-byte Turkish UTF-8 char) -> smoothly shrinks to "ekkürler"
        assert_eq!(
            tracker.on_char_inserted('ş'),
            PrefixUpdate::Shrunk(append_suffix("ekkürler"))
        );
        assert_eq!(
            tracker.active().map(Suggestion::display_text),
            Some("ekkürler")
        );

        // Engine confirms same remaining suffix -> reconcile reports no visual change (no flicker!)
        assert!(!tracker.reconcile(Some(append_suffix("ekkürler"))));

        // Multi-char paste/insert matching prefix -> smoothly shrinks
        assert_eq!(
            tracker.on_text_inserted("ekkü"),
            PrefixUpdate::Shrunk(append_suffix("rler"))
        );
        assert_eq!(tracker.active().map(Suggestion::display_text), Some("rler"));

        // Consuming remaining suffix completes cleanly
        assert_eq!(
            tracker.on_text_inserted("rler"),
            PrefixUpdate::FullyConsumed
        );
        assert!(tracker.active().is_none());
    }

    #[test]
    fn decide_render_mode_edge_cases() {
        let focus = valid_focus();

        // Missing control_bounds still allows InlineGhost when EOL + valid font height.
        let mut no_bounds = eol_caret();
        no_bounds.control_bounds = None;
        assert_eq!(
            decide_render_mode(&append_suffix("haba"), &no_bounds, &focus),
            RenderMode::InlineGhost
        );

        // Empty suffix suppresses overlay.
        assert_eq!(
            decide_render_mode(&append_suffix(""), &eol_caret(), &focus),
            RenderMode::Suppressed
        );

        // Multiline suffix falls back to FloatingPill.
        assert_eq!(
            decide_render_mode(&append_suffix("satır1\nsatır2"), &eol_caret(), &focus),
            RenderMode::FloatingPill
        );
    }

    #[test]
    fn prefix_stability_tracker_invalidates_on_divergence_or_replace() {
        let mut tracker = PrefixStabilityTracker::new();
        tracker.set_active(Some(append_suffix("haba")));
        assert_eq!(tracker.on_char_inserted('x'), PrefixUpdate::Invalidated);
        assert!(tracker.active().is_none());
        assert_eq!(tracker.on_char_inserted('a'), PrefixUpdate::NoActive);

        tracker.set_active(Some(replace_word("çok")));
        assert_eq!(tracker.on_char_inserted('ç'), PrefixUpdate::Invalidated);
        assert!(tracker.active().is_none());
    }

    #[test]
    fn custom_accept_badge_formats_and_sizes_floating_pill() {
        assert_eq!(format_pill_text_with_badge("çok", "→"), "çok  →");
        assert_eq!(
            format_pill_text_with_badge("çok", "Ctrl+Space"),
            "çok  Ctrl+Space"
        );
        assert_eq!(format_pill_text_with_badge("çok", ""), "çok  →");

        let cmd = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(replace_word("teşekkürler")),
            caret: eol_caret(),
            ..RenderCommand::default()
        };
        let mon = Rect::new(0, 0, 1920, 1080);
        let geom_arrow =
            compute_overlay_geometry_with_badge(&cmd, Some(mon), 96, "→").expect("arrow pill");
        let geom_ctrl_space =
            compute_overlay_geometry_with_badge(&cmd, Some(mon), 96, "Ctrl+Space")
                .expect("ctrl+space pill");

        assert_eq!(geom_arrow.text, "teşekkürler  →");
        assert_eq!(geom_ctrl_space.text, "teşekkürler  Ctrl+Space");
        assert!(geom_ctrl_space.width > geom_arrow.width);
    }
}
