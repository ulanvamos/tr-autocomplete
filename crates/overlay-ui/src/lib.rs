//! Direct2D/DirectWrite click-through ghost-text & floating-pill overlay renderer,
//! tiered rendering router, DPI-aware layout calculator, theme resolver, and headless
//! test renderer for `tr-autocomplete`.

pub mod dock;
pub mod headless;
pub mod layout;
pub mod renderer;
pub mod theme;

pub use dock::{
    app_category_short_tr, compute_dock_geometry, truncate_dock_preview, DockEvent, DockGeometry, DockPlace,
    DockState,
    FloatingDockWindow,
};
pub use headless::HeadlessOverlayRenderer;
pub use layout::{
    compute_overlay_geometry, compute_overlay_geometry_with_badge, decide_render_mode,
    estimate_text_width_px, format_pill_text, format_pill_text_with_badge,
    refine_geometry_with_measured_size, OverlayGeometry, PrefixStabilityTracker, PrefixUpdate,
    DEFAULT_ACCEPT_BADGE_LABEL, INLINE_RIGHT_MARGIN_PX, MAX_INLINE_FONT_HEIGHT_PX,
    MIN_INLINE_FONT_HEIGHT_PX, TAB_BADGE_LABEL,
};
pub use renderer::Direct2DOverlayRenderer;
pub use theme::{
    read_system_apps_dark_theme, ColorRgba, ThemeColors, ThemeResolver,
    DEFAULT_THEME_REFRESH_INTERVAL,
};
