//! The grey suggestion after the caret, and the pill and the list next to it.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use core_types::{CoreError, OverlayRenderer, Rect, RenderCommand, RenderMode};
use dispatch2::DispatchQueue;
use objc2::MainThreadMarker;

use super::draw::{measure, Area, Font, Shape, Weight};
use super::panel::{work_area, FloatingPanel};
use super::PLAIN_DPI;
use crate::layout::{
    compute_overlay_geometry_with_badge, list_rows, refine_geometry_with_measured_size,
    OverlayGeometry, DEFAULT_ACCEPT_BADGE_LABEL, MAX_INLINE_FONT_HEIGHT_PX,
    MIN_INLINE_FONT_HEIGHT_PX,
};
use crate::theme::{ThemeColors, ThemeResolver};

struct OverlayUi {
    panel: FloatingPanel,
    theme: ThemeResolver,
}

thread_local! {
    static UI: RefCell<Option<OverlayUi>> = const { RefCell::new(None) };
}

enum Request {
    Show(Box<RenderCommand>, String),
    Hide,
}

/// The daemon's handle to the suggestion on the screen.
pub struct MacOverlayRenderer {
    /// The newest request the main thread has not seen yet.
    slot: Arc<Mutex<Option<Request>>>,
    badge_label: String,
    visible: bool,
}

impl std::fmt::Debug for MacOverlayRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacOverlayRenderer").field("visible", &self.visible).finish()
    }
}

impl MacOverlayRenderer {
    pub fn new() -> Result<Self, CoreError> {
        Ok(Self {
            slot: Arc::default(),
            badge_label: DEFAULT_ACCEPT_BADGE_LABEL.to_string(),
            visible: false,
        })
    }

    /// Sets the key shown on the pill, from the next suggestion on.
    pub fn set_badge_label(&mut self, label: &str) {
        let label = if label.trim().is_empty() { DEFAULT_ACCEPT_BADGE_LABEL } else { label };
        self.badge_label = label.to_string();
    }

    fn send(&self, request: Request) {
        let waiting = match self.slot.lock() {
            Ok(mut slot) => slot.replace(request).is_some(),
            Err(_) => return,
        };
        if waiting {
            return;
        }
        let slot = Arc::clone(&self.slot);
        DispatchQueue::main().exec_async(move || {
            let request = slot.lock().ok().and_then(|mut s| s.take());
            if let (Some(request), Some(main)) = (request, MainThreadMarker::new()) {
                UI.with_borrow_mut(|ui| {
                    ui.get_or_insert_with(|| OverlayUi {
                        panel: FloatingPanel::new(None, main),
                        theme: ThemeResolver::new(),
                    })
                    .handle(request, main);
                });
            }
        });
    }
}

impl OverlayRenderer for MacOverlayRenderer {
    fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError> {
        if cmd.mode == RenderMode::Suppressed || cmd.suggestion.is_none() || cmd.caret.rect.is_none() {
            return self.hide();
        }
        self.visible = true;
        self.send(Request::Show(Box::new(cmd.clone()), self.badge_label.clone()));
        Ok(())
    }

    fn hide(&mut self) -> Result<(), CoreError> {
        if self.visible {
            self.visible = false;
            self.send(Request::Hide);
        }
        Ok(())
    }
}

impl Drop for MacOverlayRenderer {
    fn drop(&mut self) {
        let _ = self.hide();
    }
}

impl OverlayUi {
    fn handle(&mut self, request: Request, main: MainThreadMarker) {
        let Request::Show(cmd, badge) = request else {
            self.panel.hide();
            return;
        };
        let screen = cmd.caret.rect.and_then(|r| work_area(Some((r.x, r.y)), main));
        let theme = self.theme.resolve_palette(cmd.caret.is_dark_theme);
        match picture_of(&cmd, &badge, screen, &theme) {
            Some((g, shapes)) => self.panel.show(Rect::new(g.x, g.y, g.width, g.height), shapes),
            None => self.panel.hide(),
        }
    }
}

/// What to draw for `cmd`, and where.
fn picture_of(
    cmd: &RenderCommand,
    badge: &str,
    screen: Option<Rect>,
    theme: &ThemeColors,
) -> Option<(OverlayGeometry, Vec<Shape>)> {
    let caret = cmd.caret.rect?;
    let display = cmd.suggestion.as_ref()?.display_text();
    let mut geom = compute_overlay_geometry_with_badge(cmd, screen, PLAIN_DPI, badge)?;
    let shapes = if !geom.is_pill {
        let size = cmd
            .caret
            .font_height_px
            .filter(|h| h.is_finite() && *h > 0.0)
            .unwrap_or(caret.height.max(12) as f32)
            .clamp(MIN_INLINE_FONT_HEIGHT_PX, MAX_INLINE_FONT_HEIGHT_PX);
        let font = Font { name: cmd.caret.font_family.clone(), size, weight: Weight::Regular };
        let (w, h) = measure(display, &font);
        let height = (h.ceil() as i32).max(caret.height).max(12);
        refine_geometry_with_measured_size(&mut geom, caret, size, w.ceil() as i32 + 8, height, screen);
        let y = ((geom.height as f32 - h) * 0.5).max(0.0);
        vec![Shape::Text { at: (0.0, y), text: display.into(), font, color: theme.ghost_text }]
    } else if cmd.list.is_empty() {
        pill(&mut geom, display, badge, caret, screen, theme)
    } else {
        list(&mut geom, cmd, badge, caret, screen, theme)
    };
    Some((geom, shapes))
}

const TEXT_FONT: Font = Font::system(13.5, Weight::Semibold);
const BADGE_FONT: Font = Font::system(11.5, Weight::Medium);

fn frame(w: f32, h: f32, theme: &ThemeColors) -> Vec<Shape> {
    let area = Area::new(0.5, 0.5, w - 1.0, h - 1.0);
    vec![
        Shape::Fill { area, radius: 7.0, color: theme.pill_background },
        Shape::Outline { area, radius: 7.0, color: theme.pill_border },
    ]
}

fn pill(
    geom: &mut OverlayGeometry,
    display: &str,
    badge: &str,
    caret: Rect,
    screen: Option<Rect>,
    theme: &ThemeColors,
) -> Vec<Shape> {
    let (text_w, text_h) = measure(display, &TEXT_FONT);
    let (key_w, key_h) = measure(badge, &BADGE_FONT);
    let (badge_w, badge_h) = (key_w.ceil() + 12.0, (key_h + 5.0).max(18.0));
    let width = (10.0 + text_w.ceil() + 10.0 + badge_w + 10.0).max(72.0);
    let height = (12.0 + text_h.max(badge_h)).ceil().max(26.0);
    refine_geometry_with_measured_size(
        geom, caret, TEXT_FONT.size, width.ceil() as i32, height as i32, screen,
    );
    let (w, h) = (geom.width as f32, geom.height as f32);
    let key = Area::new(20.0 + text_w.ceil(), (h - badge_h) * 0.5, badge_w, badge_h);
    let mut shapes = frame(w, h, theme);
    shapes.extend([
        Shape::Text {
            at: (10.0, (h - text_h) * 0.5),
            text: display.into(),
            font: TEXT_FONT,
            color: theme.pill_text,
        },
        Shape::Fill { area: key, radius: 4.0, color: theme.tab_badge_background },
        Shape::Outline { area: key, radius: 4.0, color: theme.tab_badge_border },
        Shape::Text {
            at: (key.x + (badge_w - key_w) * 0.5, key.y + (badge_h - key_h) * 0.5),
            text: badge.into(),
            font: BADGE_FONT,
            color: theme.tab_badge_text,
        },
    ]);
    shapes
}

/// One row for each alternative, the selected one marked and with the key that accepts it.
fn list(
    geom: &mut OverlayGeometry,
    cmd: &RenderCommand,
    badge: &str,
    caret: Rect,
    screen: Option<Rect>,
    theme: &ThemeColors,
) -> Vec<Shape> {
    const EDGE: f32 = 4.0;
    const PAD: f32 = 8.0;
    let (key_w, key_h) = measure(badge, &BADGE_FONT);
    let rows: Vec<_> =
        list_rows(cmd).map(|(i, word)| (i, word, measure(word, &TEXT_FONT))).collect();
    let text_w = rows.iter().map(|r| r.2 .0).fold(0.0, f32::max);
    let row_h = (rows.iter().map(|r| r.2 .1).fold(key_h, f32::max) + 8.0).ceil();
    let width = (EDGE * 2.0 + PAD * 2.0 + text_w + 14.0 + key_w).ceil();
    let height = (EDGE * 2.0 + row_h * rows.len() as f32).ceil();
    refine_geometry_with_measured_size(
        geom, caret, TEXT_FONT.size, width as i32, height as i32, screen,
    );
    let mut shapes = frame(width, height, theme);
    for (row, (index, word, (_, text_h))) in rows.into_iter().enumerate() {
        let top = EDGE + row_h * row as f32;
        let selected = index == cmd.selected;
        let color = if selected { theme.tab_badge_text } else { theme.pill_text };
        if selected {
            shapes.push(Shape::Fill {
                area: Area::new(EDGE, top, width - EDGE * 2.0, row_h),
                radius: 4.0,
                color: theme.tab_badge_background,
            });
            shapes.push(Shape::Text {
                at: (width - EDGE - PAD - key_w, top + (row_h - key_h) * 0.5),
                text: badge.into(),
                font: BADGE_FONT,
                color,
            });
        }
        shapes.push(Shape::Text {
            at: (EDGE + PAD, top + (row_h - text_h) * 0.5),
            text: word.into(),
            font: TEXT_FONT,
            color,
        });
    }
    shapes
}

#[cfg(test)]
mod tests {
    use super::super::draw::save_picture;
    use super::*;
    use core_types::{CaretContext, Suggestion, SuggestionSource};

    fn command(mode: RenderMode) -> RenderCommand {
        RenderCommand {
            mode,
            suggestion: Some(Suggestion::AppendSuffix {
                suffix: "ediyorum".into(),
                confidence: 0.9,
                source: SuggestionSource::Lexicon,
            }),
            caret: CaretContext {
                rect: Some(Rect::new(300, 200, 1, 17)),
                font_height_px: Some(14.0),
                is_end_of_line: true,
                ..CaretContext::default()
            },
            ..RenderCommand::default()
        }
    }

    const SCREEN: Option<Rect> = Some(Rect::new(0, 25, 1440, 800));

    fn draw(name: &str, cmd: &RenderCommand, theme: ThemeColors) -> OverlayGeometry {
        let (geom, shapes) = picture_of(cmd, "→", SCREEN, &theme).unwrap();
        save_picture(name, &shapes, geom.width, geom.height);
        geom
    }

    #[test]
    fn the_grey_text_starts_at_the_caret_and_sits_on_its_line() {
        let geom = draw("ghost", &command(RenderMode::InlineGhost), ThemeColors::light());
        assert_eq!(geom.x, 302);
        assert!((geom.y - 200).abs() <= 1, "{geom:?}");
        assert!(geom.width > 40 && geom.width < 90, "{geom:?}");
    }

    #[test]
    fn the_pill_goes_below_and_the_list_above_the_caret() {
        let mut cmd = command(RenderMode::FloatingPill);
        let geom = draw("pill", &cmd, ThemeColors::light());
        assert!(geom.y >= 217, "{geom:?}");
        cmd.list = vec!["ediyorum".into(), "ederim".into(), "ettim".into()];
        for (name, theme) in [("list", ThemeColors::light()), ("list-dark", ThemeColors::dark())] {
            let geom = draw(name, &cmd, theme);
            assert!(geom.y + geom.height <= 200, "{geom:?}");
        }
    }
}
