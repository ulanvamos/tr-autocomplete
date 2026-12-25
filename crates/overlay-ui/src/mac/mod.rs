//! The suggestion and the status capsule on macOS.
//!
//! AppKit draws only on the main thread, so the handles the daemon holds leave the newest state in a
//! slot and ask the main thread to look at it. Several changes in a row are drawn once.
//!
//! Positions are points from the top left of the main screen. Everything is measured in them, so the
//! layout code runs with the scale of a plain screen (96 dpi); AppKit draws in full resolution.

mod dock;
mod draw;
mod overlay;
mod panel;

pub use dock::FloatingDockWindow;
pub use overlay::MacOverlayRenderer;

/// The scale at which one of the layout's pixels is one point.
const PLAIN_DPI: u32 = 96;
