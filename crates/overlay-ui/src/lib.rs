//! Direct2D/DirectWrite click-through ghost-text & floating-pill overlay renderer,
//! tiered rendering router, DPI-aware layout calculator, theme resolver, and headless
//! test renderer for `tr-autocomplete`.

#[cfg(windows)]
pub mod dock;
pub mod dock_state;
pub mod headless;
pub mod layout;
#[cfg(target_os = "macos")]
mod mac;
#[cfg(windows)]
pub mod renderer;
pub mod theme;

#[cfg(windows)]
pub use dock::FloatingDockWindow;
pub use dock_state::{
    app_category_short_tr, compute_dock_geometry, truncate_dock_preview, DockEvent, DockGeometry, DockPlace,
    DockState,
};
pub use headless::HeadlessOverlayRenderer;
pub use layout::{
    compute_overlay_geometry, compute_overlay_geometry_with_badge, decide_render_mode,
    estimate_text_width_px, format_pill_text, format_pill_text_with_badge,
    refine_geometry_with_measured_size, OverlayGeometry, PrefixStabilityTracker, PrefixUpdate,
    DEFAULT_ACCEPT_BADGE_LABEL, INLINE_RIGHT_MARGIN_PX, MAX_INLINE_FONT_HEIGHT_PX,
    MIN_INLINE_FONT_HEIGHT_PX, TAB_BADGE_LABEL,
};
#[cfg(target_os = "macos")]
pub use mac::{FloatingDockWindow, MacOverlayRenderer as NativeOverlayRenderer};
#[cfg(windows)]
pub use renderer::{Direct2DOverlayRenderer, Direct2DOverlayRenderer as NativeOverlayRenderer};
pub use theme::{
    read_system_apps_dark_theme, ColorRgba, ThemeColors, ThemeResolver,
    DEFAULT_THEME_REFRESH_INTERVAL,
};
