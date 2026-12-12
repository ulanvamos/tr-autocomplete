//! System-wide Turkish autocomplete daemon orchestration, configuration, and Windows tray service.

pub mod config;
pub mod controller;
pub mod dashboard;
pub mod metrics;
pub mod notes;
pub mod tray;

pub use config::{
    DaemonConfig, DEFAULT_GEMINI_PAUSE_DELAY_MS, DEFAULT_SEMANTIC_PAUSE_DELAY_MS,
    DEFAULT_SETTLE_DELAY_MS, DEFAULT_STYLE_BOOST_WEIGHT,
};
pub use controller::{
    compute_render_mode, ActionOutcome, DaemonController, RenderModeDeciderFn, StyleAwareSuggestFn,
    HWKB_TEXT_PREDICTION_WARNING_TR,
};
pub use dashboard::{
    open_dashboard_window, DashboardCommand, DashboardServer, DashboardStateSnapshot,
};
pub use metrics::{MetricsSnapshot, RecentCompletion, SessionMetrics};
pub use notes::{PersonalNote, PersonalNotesStore};
pub use tray::{enable_per_monitor_v2_dpi_awareness, TrayCommand, TrayService};
