//! System-wide Turkish autocomplete daemon orchestration, configuration, and tray service.

pub mod app;
pub mod apps;
pub mod config;
pub mod controller;
pub mod dashboard;
pub mod hardware;
pub mod install;
#[cfg(target_os = "macos")]
pub mod mac;
pub mod metrics;
pub mod models;
pub mod notes;
#[cfg(target_os = "macos")]
pub use mac::panel_window;
#[cfg(windows)]
pub mod panel_window;
mod platform;
pub mod runtime;
pub mod secure_file;
pub mod settings;
pub mod snippets;
pub mod tray;
pub mod update;
pub mod usage;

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
    PreviewResponse,
};
pub use hardware::{
    build_recommendations, scan_system_and_recommend, HardwareProfile, HardwareScanReport,
    PresetCard,
};
pub use runtime::{RuntimeManager, RuntimeStatus};
pub use metrics::{MetricsSnapshot, RecentCompletion, SessionMetrics};
pub use models::{
    pick_local_gguf_dialog, ModelCatalogSpec, ModelItemStatus, ModelManager, ModelRole,
    ModelsSnapshot,
};
pub use notes::{PersonalNote, PersonalNotesStore};
pub use settings::{
    app_data_dir, clear_active_dashboard_url, friendly_model_label, is_windows_autostart_enabled,
    resolve_app_path, resolve_llm_dir, set_windows_autostart, wake_existing_instance_dashboard,
    write_active_dashboard_url, SingleInstanceGuard, UserSettings,
};
pub use tray::{enable_per_monitor_v2_dpi_awareness, TrayCommand, TrayService};
