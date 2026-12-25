//! A window without a frame that floats above everything and never takes the focus.

use std::cell::{Cell, RefCell};

use core_types::Rect;
use objc2::rc::Retained;
use objc2::{define_class, msg_send, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSBackingStoreType, NSColor, NSEvent, NSPanel, NSScreen, NSStatusWindowLevel, NSTrackingArea,
    NSTrackingAreaOptions, NSView, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{NSObjectProtocol, NSPoint, NSRect, NSSize};

use super::draw::{paint, Shape};

/// What the mouse did, with its place on the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mouse {
    Down { clicks: isize },
    Dragged,
    Up,
    Entered,
    Left,
}

type OnMouse = Box<dyn Fn(Mouse, (i32, i32))>;

#[derive(Default)]
pub struct ViewState {
    shapes: RefCell<Vec<Shape>>,
    on_mouse: RefCell<Option<OnMouse>>,
    /// The mouse is being reported; what that leads to must not report again.
    busy: Cell<bool>,
}

define_class!(
    // SAFETY: NSView may be subclassed, and `ShapeView` does not implement `Drop`.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "TRFlowShapeView"]
    #[ivars = ViewState]
    pub struct ShapeView;

    // SAFETY: Nothing is required of implementors.
    unsafe impl NSObjectProtocol for ShapeView {}

    impl ShapeView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            paint(&self.ivars().shapes.borrow());
        }

        /// The first click counts although TR Flow is never the active program.
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            self.report(Mouse::Down { clicks: event.clickCount() });
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, _event: &NSEvent) {
            self.report(Mouse::Dragged);
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, _event: &NSEvent) {
            self.report(Mouse::Up);
        }

        #[unsafe(method(mouseEntered:))]
        fn mouse_entered(&self, _event: &NSEvent) {
            self.report(Mouse::Entered);
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _event: &NSEvent) {
            self.report(Mouse::Left);
        }
    }
);

impl ShapeView {
    fn new(main: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(main).set_ivars(ViewState::default());
        // SAFETY: The initialiser of NSView.
        unsafe { msg_send![super(this), initWithFrame: NSRect::ZERO] }
    }

    fn report(&self, mouse: Mouse) {
        let state = self.ivars();
        if state.busy.replace(true) {
            return;
        }
        if let Some(on_mouse) = &*state.on_mouse.borrow() {
            on_mouse(mouse, mouse_position(self.mtm()));
        }
        state.busy.set(false);
    }
}

/// Height of the main screen, against which AppKit measures upwards.
fn main_height(main: MainThreadMarker) -> f64 {
    NSScreen::screens(main).firstObject().map_or(0.0, |s| s.frame().size.height)
}

pub fn mouse_position(main: MainThreadMarker) -> (i32, i32) {
    let at = NSEvent::mouseLocation();
    (at.x.round() as i32, (main_height(main) - at.y).round() as i32)
}

/// The usable part of the screen that `at` is on or nearest to; of the main screen without `at`.
pub fn work_area(at: Option<(i32, i32)>, main: MainThreadMarker) -> Option<Rect> {
    let height = main_height(main);
    let flip = |r: NSRect| {
        let top = height - r.origin.y - r.size.height;
        Rect::new(
            r.origin.x.round() as i32,
            top.round() as i32,
            r.size.width.round() as i32,
            r.size.height.round() as i32,
        )
    };
    let screens = NSScreen::screens(main);
    let Some((x, y)) = at else {
        return screens.firstObject().map(|s| flip(s.visibleFrame()));
    };
    let distance = |r: Rect| {
        let away = |v: i32, from: i32, to: i32| i64::from((from - v).max(v - to).max(0));
        away(x, r.x, r.right()).pow(2) + away(y, r.y, r.bottom()).pow(2)
    };
    screens.iter().min_by_key(|s| distance(flip(s.frame()))).map(|s| flip(s.visibleFrame()))
}

pub struct FloatingPanel {
    panel: Retained<NSPanel>,
    view: Retained<ShapeView>,
    visible: bool,
}

impl FloatingPanel {
    /// `on_mouse` makes it react to the mouse; without it clicks go to what is below.
    pub fn new(on_mouse: Option<OnMouse>, main: MainThreadMarker) -> Self {
        let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
            NSPanel::alloc(main),
            NSRect::new(NSPoint::ZERO, NSSize::new(1.0, 1.0)),
            NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
            NSBackingStoreType::Buffered,
            false,
        );
        // SAFETY: The panel is kept here and never closed, so it must not free itself.
        unsafe { panel.setReleasedWhenClosed(false) };
        panel.setLevel(NSStatusWindowLevel);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );
        panel.setOpaque(false);
        panel.setBackgroundColor(Some(&NSColor::clearColor()));
        panel.setHasShadow(false);
        panel.setHidesOnDeactivate(false);
        panel.setIgnoresMouseEvents(on_mouse.is_none());

        let view = ShapeView::new(main);
        if on_mouse.is_some() {
            let options = NSTrackingAreaOptions::MouseEnteredAndExited
                | NSTrackingAreaOptions::ActiveAlways
                | NSTrackingAreaOptions::InVisibleRect;
            // SAFETY: The view is the owner and answers the two mouse messages.
            let area = unsafe {
                NSTrackingArea::initWithRect_options_owner_userInfo(
                    <NSTrackingArea as objc2::AnyThread>::alloc(),
                    NSRect::ZERO,
                    options,
                    Some(view.as_ref()),
                    None,
                )
            };
            view.addTrackingArea(&area);
        }
        *view.ivars().on_mouse.borrow_mut() = on_mouse;
        panel.setContentView(Some(&view));
        Self { panel, view, visible: false }
    }

    pub fn show(&mut self, area: Rect, shapes: Vec<Shape>) {
        let main = self.view.mtm();
        *self.view.ivars().shapes.borrow_mut() = shapes;
        let bottom = main_height(main) - f64::from(area.bottom());
        let frame = NSRect::new(
            NSPoint::new(f64::from(area.x), bottom),
            NSSize::new(f64::from(area.width), f64::from(area.height)),
        );
        self.view.setNeedsDisplay(true);
        self.panel.setFrame_display(frame, true);
        if !self.visible {
            self.panel.orderFrontRegardless();
            self.visible = true;
        }
    }

    pub fn hide(&mut self) {
        if self.visible {
            self.panel.orderOut(None);
            self.visible = false;
        }
    }
}
