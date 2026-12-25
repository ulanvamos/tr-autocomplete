//! The status capsule: shows the engine and the current suggestion, can be dragged, goes back to its
//! place with a double click and hides with the button that appears under the mouse.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use core_types::{CoreError, Rect};
use crossbeam_channel::{unbounded, Receiver, Sender};
use dispatch2::DispatchQueue;
use objc2::MainThreadMarker;

use super::draw::{measure, Area, Font, Shape, Weight};
use super::panel::{work_area, FloatingPanel, Mouse};
use super::PLAIN_DPI;
use crate::dock_state::{
    compute_dock_geometry, DockEvent, DockGeometry, DockPalette, DockPlace, DockState, DockText,
};

/// Mouse travel in points before a press counts as dragging.
const DRAG_THRESHOLD: i32 = 4;

/// The left button is down on the capsule.
struct Drag {
    from: (i32, i32),
    /// From the mouse to the middle of the capsule.
    grip: (i32, i32),
    moving: bool,
}

struct DockUi {
    panel: FloatingPanel,
    state: DockState,
    place: DockPlace,
    /// Middle of the capsule as last drawn.
    middle: (i32, i32),
    drag: Option<Drag>,
    /// The mouse is over the capsule, which shows the button that hides it.
    hovered: bool,
    /// Left edge of that button on the screen.
    close_from: i32,
    /// The button went down on it.
    closing: bool,
    events: Sender<DockEvent>,
}

thread_local! {
    static UI: RefCell<Option<DockUi>> = const { RefCell::new(None) };
}

/// The daemon's handle to the capsule.
pub struct FloatingDockWindow {
    slot: Arc<Mutex<Option<DockState>>>,
    events: Receiver<DockEvent>,
    last_state: Option<DockState>,
}

impl std::fmt::Debug for FloatingDockWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloatingDockWindow").finish_non_exhaustive()
    }
}

fn on_mouse(mouse: Mouse, at: (i32, i32)) {
    // Drawing can send mouse messages of its own while the state is in use; those say nothing new.
    let event = UI.with(|ui| ui.try_borrow_mut().ok()?.as_mut()?.on_mouse(mouse, at));
    if let Some(event) = event {
        UI.with_borrow(|ui| {
            if let Some(ui) = ui {
                let _ = ui.events.send(event);
            }
        });
    }
}

impl FloatingDockWindow {
    pub fn spawn(initial: DockState, place: DockPlace) -> Result<Self, CoreError> {
        let (tx, events) = unbounded();
        let state = initial.clone();
        DispatchQueue::main().exec_async(move || {
            let Some(main) = MainThreadMarker::new() else { return };
            UI.with_borrow_mut(|ui| {
                let mut dock = DockUi {
                    panel: FloatingPanel::new(Some(Box::new(on_mouse)), main),
                    state,
                    place,
                    middle: (0, 0),
                    drag: None,
                    hovered: false,
                    close_from: i32::MAX,
                    closing: false,
                    events: tx,
                };
                dock.redraw();
                *ui = Some(dock);
            });
        });
        Ok(Self { slot: Arc::default(), events, last_state: Some(initial) })
    }

    /// What the user has done to the capsule since the last call.
    pub fn events(&self) -> impl Iterator<Item = DockEvent> + '_ {
        self.events.try_iter()
    }

    /// Shows `state` if it differs from the last one. Never blocks the caller.
    pub fn update(&mut self, state: DockState) {
        if self.last_state.as_ref() == Some(&state) {
            return;
        }
        self.last_state = Some(state.clone());
        let waiting = match self.slot.lock() {
            Ok(mut slot) => slot.replace(state).is_some(),
            Err(_) => return,
        };
        if waiting {
            return;
        }
        let slot = Arc::clone(&self.slot);
        DispatchQueue::main().exec_async(move || {
            let state = slot.lock().ok().and_then(|mut s| s.take());
            UI.with_borrow_mut(|ui| {
                if let (Some(ui), Some(state)) = (ui, state) {
                    ui.state = state;
                    ui.redraw();
                }
            });
        });
    }
}

impl Drop for FloatingDockWindow {
    fn drop(&mut self) {
        DispatchQueue::main().exec_async(|| {
            if let Some(mut ui) = UI.take() {
                ui.panel.hide();
            }
        });
    }
}

impl DockUi {
    fn redraw(&mut self) {
        let Some(main) = MainThreadMarker::new() else { return };
        if !self.state.visible {
            self.hovered = false;
            self.closing = false;
            self.panel.hide();
            return;
        }
        let screen = work_area(self.place, main).unwrap_or(Rect::new(0, 0, 1440, 900));
        let (geom, close_width, shapes) =
            picture_of(&self.state, self.place, screen, self.hovered);
        self.middle = (geom.x + geom.width / 2, geom.y + geom.height / 2);
        self.close_from =
            if self.hovered { geom.x + geom.width - close_width } else { i32::MAX };
        self.panel.show(Rect::new(geom.x, geom.y, geom.width, geom.height), shapes);
    }

    fn set_hovered(&mut self, hovered: bool) {
        if hovered != self.hovered {
            self.hovered = hovered;
            self.redraw();
        }
    }

    /// Returns what the mouse has done to the capsule, once the user has let go.
    fn on_mouse(&mut self, mouse: Mouse, at: (i32, i32)) -> Option<DockEvent> {
        match mouse {
            Mouse::Entered => self.set_hovered(true),
            Mouse::Left if self.drag.is_none() => {
                self.closing = false;
                self.set_hovered(false);
            }
            Mouse::Left => {}
            Mouse::Down { clicks: 2 } => {
                self.drag = None;
                self.place = None;
                self.redraw();
                return Some(DockEvent::Moved(None));
            }
            Mouse::Down { .. } if at.0 >= self.close_from => self.closing = true,
            Mouse::Down { .. } => {
                let grip = (self.middle.0 - at.0, self.middle.1 - at.1);
                self.drag = Some(Drag { from: at, grip, moving: false });
            }
            Mouse::Dragged => {
                let drag = self.drag.as_mut()?;
                let travel = (at.0 - drag.from.0).abs().max((at.1 - drag.from.1).abs());
                drag.moving |= travel >= DRAG_THRESHOLD;
                if drag.moving {
                    self.place = Some((at.0 + drag.grip.0, at.1 + drag.grip.1));
                    self.redraw();
                }
            }
            Mouse::Up if self.closing => {
                self.closing = false;
                return (at.0 >= self.close_from).then_some(DockEvent::Closed);
            }
            Mouse::Up => {
                if self.drag.take()?.moving {
                    // As drawn, so it does not have to be dragged back from beyond the edge.
                    self.place = Some(self.middle);
                    return Some(DockEvent::Moved(self.place));
                }
            }
        }
        None
    }
}

/// The capsule for `state`: its place, the width of the closing button at its end, and its shapes.
fn picture_of(
    state: &DockState,
    place: DockPlace,
    screen: Rect,
    hovered: bool,
) -> (DockGeometry, i32, Vec<Shape>) {
    const PAD: f32 = 12.0;
    const DOT: f32 = 8.0;
    const GAP: f32 = 8.0;
    const CHIP_H: f32 = 19.0;
    const CHIP_PAD: f32 = 6.5;
    const SMALL: Font = Font::system(10.5, Weight::Medium);

    let palette = DockPalette::for_state(state);
    let words = DockText::of(state);
    let (font, height) = if state.is_suggesting() {
        (Font::system(13.0, Weight::Semibold), 34)
    } else {
        (Font::system(11.5, Weight::Medium), 26)
    };
    let (text_w, text_h) = measure(&words.primary, &font);
    let text_w = text_w.ceil();
    let (key_w, key_h) = measure(&words.keycap, &SMALL);
    let chip_w = key_w.ceil() + CHIP_PAD * 2.0;
    let source = words.source.map(|s| {
        let (w, h) = measure(&s, &SMALL);
        (s, w.ceil() + CHIP_PAD * 2.0, w, h)
    });
    let source_w = source.as_ref().map_or(0.0, |s| s.1 + GAP * 0.75);
    let close_w = if hovered { CHIP_H + GAP * 0.5 } else { 0.0 };
    let total = PAD + DOT + GAP + text_w + GAP + source_w + chip_w + close_w + PAD;

    let geom = compute_dock_geometry(place, screen, PLAIN_DPI, total.ceil() as i32, height);
    let (w, h) = (geom.width as f32, geom.height as f32);
    let round = |area: Area, color| Shape::Fill { area, radius: area.h * 0.5, color };
    let circle = |x: f32, y: f32, r: f32, color| {
        round(Area::new(x - r, y - r, r * 2.0, r * 2.0), color)
    };
    let outer = Area::new(0.5, 0.5, w - 1.0, h - 1.0);
    let inner = Area::new(1.5, 1.5, w - 3.0, h - 3.0);
    let (dot_x, middle) = (PAD + DOT * 0.5, h * 0.5);
    let mut x = PAD + DOT + GAP;
    let mut shapes = vec![
        round(outer, palette.bg),
        Shape::Outline { area: outer, radius: outer.h * 0.5, color: palette.border },
        Shape::Outline { area: inner, radius: inner.h * 0.5, color: palette.inner_highlight },
        circle(dot_x, middle, DOT * 0.88, palette.dot_glow),
        circle(dot_x, middle, DOT * 0.45, palette.dot_core),
        Shape::Text {
            at: (x, (h - text_h) * 0.5),
            text: words.primary,
            font,
            color: if state.is_suggesting() { palette.text_primary } else { palette.text_muted },
        },
    ];
    x += text_w + GAP;
    let chip_y = (h - CHIP_H) * 0.5;
    if let Some((label, full, label_w, label_h)) = source {
        shapes.push(round(Area::new(x, chip_y, full, CHIP_H), palette.source_bg));
        shapes.push(Shape::Text {
            at: (x + (full - label_w) * 0.5, (h - label_h) * 0.5),
            text: label,
            font: SMALL,
            color: palette.source_text,
        });
        x += full + GAP * 0.75;
    }
    let key = Area::new(x, chip_y, chip_w, CHIP_H);
    shapes.extend([
        round(key, palette.badge_bg),
        Shape::Outline { area: key, radius: CHIP_H * 0.5, color: palette.badge_border },
        Shape::Text {
            at: (x + (chip_w - key_w) * 0.5, (h - key_h) * 0.5),
            text: words.keycap,
            font: SMALL,
            color: palette.badge_text,
        },
    ]);
    if hovered {
        let cx = x + chip_w + GAP * 0.5 + CHIP_H * 0.5;
        shapes.push(circle(cx, middle, CHIP_H * 0.5, palette.badge_bg));
        let arm = CHIP_H * 0.19;
        for dy in [arm, -arm] {
            shapes.push(Shape::Line {
                from: (cx - arm, middle - dy),
                to: (cx + arm, middle + dy),
                width: 1.4,
                color: palette.badge_text,
            });
        }
    }
    // Up to the edge, so that it is easy to hit.
    (geom, (close_w + PAD * 0.5) as i32, shapes)
}

#[cfg(test)]
mod tests {
    use super::super::draw::save_picture;
    use super::*;

    const SCREEN: Rect = Rect::new(0, 25, 1440, 800);

    fn draw(name: &str, state: &DockState, hovered: bool) -> DockGeometry {
        let (geom, _, shapes) = picture_of(state, None, SCREEN, hovered);
        save_picture(name, &shapes, geom.width, geom.height);
        geom
    }

    #[test]
    fn the_capsule_sits_at_the_bottom_and_grows_for_a_suggestion() {
        let idle = draw("dock", &DockState::default(), false);
        assert_eq!(idle.y + idle.height, 825 - 14);
        assert!((idle.x + idle.width / 2 - 720).abs() <= 1);
        let state = DockState {
            active_suggestion_text: Some("görüşmek üzere".into()),
            suggestion_source_label: Some("Stil".into()),
            ..DockState::default()
        };
        let full = draw("dock-suggestion", &state, false);
        assert!(full.width > idle.width && full.height > idle.height);
        let hovered = draw("dock-hovered", &state, true);
        assert!(hovered.width > full.width);
        draw("dock-paused", &DockState { paused: true, ..DockState::default() }, false);
    }
}
