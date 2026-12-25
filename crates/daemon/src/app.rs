//! Unified TR Flow desktop application & daemon runner shared by:
//! - `TRFlow.exe` (native Windows GUI binary, `#![windows_subsystem = "windows"]`, zero CMD window)
//! - `daemon.exe` (console CLI binary for developers & live logs)

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use core_types::{EditAction, PlatformAdapter, StyleProfileStore, Suggestion, SuggestionSource};
use nlp_engine::TurkishNlpEngine;
use overlay_ui::{
    app_category_short_tr, Direct2DOverlayRenderer, DockState, FloatingDockWindow,
};
use semantic_llm::{
    delete_vector_cache, resolve_default_embedding_model_path, resolve_default_kumru_model_path, EmbeddingServerConfig,
    GeminiConfig, GeminiSemanticProvider, KumruConfig, KumruSemanticProvider, LlamaServerConfig,
    RagDocument, SemanticMode, TurkishRagEngine, DEFAULT_BATTERY_HARD_TIMEOUT_MS,
    DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH, DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS,
    DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT_MS, DEFAULT_KUMRU_MINI_MODEL_PATH,
    DEFAULT_KUMRU_MODEL_PATH, DEFAULT_KUMRU_WSP_V3_MODEL_PATH, DEFAULT_LLAMA_SERVER_PATH,
    DEFAULT_N_PREDICT, GPU_N_PREDICT,
};
use style_profile::LocalStyleProfile;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use win_platform::{AcceptKey, WinPlatformAdapter};

use crate::config::{
    DaemonConfig, DEFAULT_GEMINI_PAUSE_DELAY_MS, DEFAULT_SEMANTIC_PAUSE_DELAY_MS,
};
use crate::controller::{ActionOutcome, DaemonController};
use crate::dashboard::{
    DashboardCommand, DashboardServer, DashboardStateSnapshot, PreviewResponse,
};
use crate::metrics::SessionMetrics;
use crate::models::ModelManager;
use crate::notes::PersonalNotesStore;
use crate::runtime::runtime_uses_gpu;
use crate::secure_file::{gemini_key_unreadable, load_gemini_key, save_gemini_key};
use crate::settings::{
    app_data_dir, clear_active_dashboard_url, friendly_model_label, is_windows_autostart_enabled,
    resolve_app_path, resolve_llm_dir, set_windows_autostart,
    wait_for_existing_instance_dashboard, write_active_dashboard_url, SingleInstanceGuard,
    UserSettings,
};
use crate::update::{UpdateChecker, UpdateStatus};
use crate::usage::{local_day, UsageStore, UsageSummary};
use crate::tray::{enable_per_monitor_v2_dpi_awareness, TrayCommand, TrayService};

/// Default AC-power `/completion` timeout (ms) used by the daemon when `--semantic-timeout-ms` is omitted.
const DAEMON_DEFAULT_SEMANTIC_AC_TIMEOUT_MS: u64 = 150;

/// `/completion` timeout (ms) without a GPU. A CPU answers in about 180-210 ms, so the GPU budget
/// would throw most suggestions away.
const CPU_SEMANTIC_TIMEOUT_MS: u64 = 450;

/// How often finished downloads and newly selected models are picked up.
const MODEL_RELOAD_INTERVAL: Duration = Duration::from_secs(1);

/// Dashboard values that do not come from the controller.
struct SnapshotExtras {
    usage: UsageSummary,
    update: UpdateStatus,
    gemini_key: GeminiKeyStatus,
}

#[derive(Clone, Copy)]
struct GeminiKeyStatus {
    set: bool,
    unreadable: bool,
}

impl GeminiKeyStatus {
    fn check(args: &CliArgs) -> Self {
        Self {
            set: resolve_gemini_api_key(args).is_some(),
            unreadable: gemini_key_unreadable(),
        }
    }
}

/// CLI value selector for the suggestion accept shortcut (`--accept-key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AcceptKeyArg {
    Right,
    CtrlSpace,
    Tab,
    TabOrRight,
}

impl From<AcceptKeyArg> for AcceptKey {
    fn from(arg: AcceptKeyArg) -> Self {
        match arg {
            AcceptKeyArg::Right => AcceptKey::Right,
            AcceptKeyArg::CtrlSpace => AcceptKey::CtrlSpace,
            AcceptKeyArg::Tab => AcceptKey::Tab,
            AcceptKeyArg::TabOrRight => AcceptKey::TabOrRight,
        }
    }
}

/// Preset selector for local Turkish GGUF models (`--llm-preset <auto|bilge-mini|wsp-v3|mini-15l|q8>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LlmPresetArg {
    Auto,
    #[value(name = "bilge-mini")]
    BilgeMini,
    WspV3,
    #[value(name = "mini-15l")]
    Mini15l,
    Q8,
}

/// CLI value selector for the Phase-2 semantic LLM layer (`--semantic <auto|on|off|gemini>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SemanticModeArg {
    Auto,
    On,
    Off,
    Gemini,
}

impl From<SemanticModeArg> for SemanticMode {
    fn from(arg: SemanticModeArg) -> Self {
        match arg {
            SemanticModeArg::Auto => SemanticMode::Auto,
            SemanticModeArg::On => SemanticMode::On,
            SemanticModeArg::Off => SemanticMode::Off,
            SemanticModeArg::Gemini => SemanticMode::Gemini,
        }
    }
}

/// System-wide offline Turkish autocomplete desktop app & daemon for Windows 10/11.
#[derive(Debug, Parser)]
#[command(name = "TRFlow", version, about)]
pub struct CliArgs {
    /// Directory containing compiled Tier-1 model bundle files.
    #[arg(long, default_value = "./artifacts/model")]
    pub model_dir: PathBuf,

    /// Path to the DPAPI-encrypted `redb` style profile database.
    #[arg(long)]
    pub profile_db: Option<PathBuf>,

    /// Disable Turkish ASCII -> diacritic deasciifier suggestions at startup.
    #[arg(long, default_value_t = false)]
    pub no_deasciify: bool,

    /// Minimum milliseconds a suggestion must remain visible before the accept key accepts it.
    #[arg(long)]
    pub settle_delay_ms: Option<u64>,

    /// Keyboard shortcut used to accept an active suggestion (`right`, `ctrl-space`, `tab`, `tab-or-right`).
    #[arg(long, value_enum)]
    pub accept_key: Option<AcceptKeyArg>,

    /// Phase-2 semantic AI operating mode (`auto`, `on`, `off`, `gemini`).
    #[arg(long, value_enum)]
    pub semantic: Option<SemanticModeArg>,

    /// Preset selector for local Turkish GGUF model (`auto`, `bilge-mini`, `wsp-v3`, `mini-15l`, `q8`).
    #[arg(long, value_enum, default_value_t = LlmPresetArg::Auto)]
    pub llm_preset: LlmPresetArg,

    /// Explicit path to a quantized GGUF model file (`-m`). Overrides `--llm-preset`.
    #[arg(long)]
    pub llm_model: Option<PathBuf>,

    /// Path to the prebuilt CUDA `llama-server.exe` binary.
    #[arg(long, default_value = DEFAULT_LLAMA_SERVER_PATH)]
    pub llm_server: PathBuf,

    /// Hard timeout (ms) for semantic requests.
    #[arg(long)]
    pub semantic_timeout_ms: Option<u64>,

    /// Gemini model identifier used with `--semantic gemini`.
    #[arg(long, default_value = DEFAULT_GEMINI_MODEL)]
    pub gemini_model: String,

    /// Gemini API key for `--semantic gemini` (optional; falls back to `GEMINI_API_KEY`).
    #[arg(long)]
    pub gemini_api_key: Option<String>,

    /// Minimum interval (ms) between consecutive outbound Gemini API requests.
    #[arg(long, default_value_t = DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS)]
    pub gemini_min_interval_ms: u64,

    /// Start with the Wispr Flow floating bottom-center status capsule hidden.
    #[arg(long, default_value_t = false)]
    pub no_dock: bool,

    /// Automatically open the TR Flow desktop management dashboard window on startup.
    #[arg(long, default_value_t = false)]
    pub open_dashboard: bool,

    /// Start minimized in the system tray without opening the dashboard (used by Windows startup).
    #[arg(long, default_value_t = false)]
    pub minimized: bool,

    /// Explicit path to a Turkish embedding GGUF model.
    #[arg(long)]
    pub embedding_model: Option<PathBuf>,

    /// Disable the local Turkish Embedding RAG engine.
    #[arg(long, default_value_t = false)]
    pub no_rag: bool,

    /// Disable automatic sentence capture into local RAG memory.
    #[arg(long, default_value_t = false)]
    pub no_auto_rag: bool,
}

fn accept_key_id(key: AcceptKey) -> &'static str {
    match key {
        AcceptKey::Right => "right",
        AcceptKey::CtrlSpace => "ctrl-space",
        AcceptKey::Tab => "tab",
        AcceptKey::TabOrRight => "tab-or-right",
    }
}

fn parse_accept_key_id(id: &str) -> Option<AcceptKey> {
    match id {
        "right" => Some(AcceptKey::Right),
        "ctrl-space" => Some(AcceptKey::CtrlSpace),
        "tab" => Some(AcceptKey::Tab),
        "tab-or-right" => Some(AcceptKey::TabOrRight),
        _ => None,
    }
}

fn semantic_mode_key(mode: SemanticMode) -> &'static str {
    match mode {
        SemanticMode::Auto => "auto",
        SemanticMode::On => "on",
        SemanticMode::Off => "off",
        SemanticMode::Gemini => "gemini",
    }
}

fn parse_semantic_mode_key(key: &str) -> Option<SemanticMode> {
    match key {
        "auto" => Some(SemanticMode::Auto),
        "on" => Some(SemanticMode::On),
        "off" => Some(SemanticMode::Off),
        "gemini" => Some(SemanticMode::Gemini),
        _ => None,
    }
}

fn suggestion_source_label(source: SuggestionSource, semantic_backend_label: &str) -> String {
    match source {
        SuggestionSource::Lexicon | SuggestionSource::Ngram | SuggestionSource::Morphology => {
            "Tier-1".to_string()
        }
        SuggestionSource::Deasciifier => "Deasciify".to_string(),
        SuggestionSource::StyleProfile => "Stil".to_string(),
        SuggestionSource::Semantic => semantic_backend_label.to_string(),
    }
}

fn resolve_cli_path(p: &Path) -> PathBuf {
    if p.exists() {
        return p.to_path_buf();
    }
    let s = p.to_string_lossy();
    let trimmed = s.trim_start_matches("./").trim_start_matches(".\\");
    resolve_app_path(trimmed)
}

fn resolve_best_local_llm(args: &CliArgs, settings: &UserSettings) -> PathBuf {
    if let Some(explicit) = &args.llm_model {
        return resolve_cli_path(explicit);
    }
    match args.llm_preset {
        LlmPresetArg::BilgeMini => {
            return resolve_cli_path(&PathBuf::from(DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH));
        }
        LlmPresetArg::WspV3 => {
            return resolve_cli_path(&PathBuf::from(DEFAULT_KUMRU_WSP_V3_MODEL_PATH));
        }
        LlmPresetArg::Mini15l => {
            return resolve_cli_path(&PathBuf::from(DEFAULT_KUMRU_MINI_MODEL_PATH));
        }
        LlmPresetArg::Q8 => {
            return resolve_cli_path(&PathBuf::from(DEFAULT_KUMRU_MODEL_PATH));
        }
        LlmPresetArg::Auto => {}
    }

    let llm_dir = resolve_llm_dir();
    if !settings.selected_llm_file.trim().is_empty() {
        let raw = settings.selected_llm_file.trim();
        let direct = PathBuf::from(raw);
        if direct.is_absolute() && direct.is_file() {
            return direct;
        }
        let preferred = llm_dir.join(raw);
        if preferred.is_file() {
            return preferred;
        }
    }

    for candidate in [
        "ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        "ulanvamos-bilge-5b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
        "ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ3_M-imatrix.gguf",
        "kumru-2b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
        "kumru-2b-tr-autocomplete-wsp-v3-Q4_K_M-imatrix.gguf",
        "kumru-2b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        "kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
        "kumru-2b-tr-autocomplete-wsp-Q8_0.gguf",
        "kumru-2b-tr-autocomplete-Q8_0.gguf",
    ] {
        let p = llm_dir.join(candidate);
        if p.is_file() {
            return p;
        }
    }

    resolve_default_kumru_model_path()
}

fn resolve_best_embedding_model(args: &CliArgs, settings: &UserSettings) -> PathBuf {
    if let Some(explicit) = &args.embedding_model {
        return resolve_cli_path(explicit);
    }
    let llm_dir = resolve_llm_dir();
    if !settings.selected_rag_file.trim().is_empty() {
        let raw = settings.selected_rag_file.trim();
        let direct = PathBuf::from(raw);
        if direct.is_absolute() && direct.is_file() {
            return direct;
        }
        let preferred = llm_dir.join(raw);
        if preferred.is_file() {
            return preferred;
        }
    }
    for candidate in [
        "ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
        "ulanvamos-bilge-mini-13l-rag-Q3_K_M.gguf",
        "ulanvamos-bilge-mini-13l-rag-Q8_0.gguf",
        "ulanvamos-bilge-1b-rag-Q4_K_M.gguf",
        "ulanvamos-bilge-1b-rag-IQ4_XS.gguf",
        "ulanvamos-bilge-1b-rag-Q3_K_M.gguf",
        "bilge-embedding-1b-Q4_K_M.gguf",
    ] {
        let p = llm_dir.join(candidate);
        if p.is_file() {
            return p;
        }
    }
    resolve_default_embedding_model_path()
}

fn resolve_gemini_api_key(args: &CliArgs) -> Option<String> {
    args.gemini_api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var("GEMINI_API_KEY")
                .ok()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
        })
        .or_else(load_gemini_key)
}

fn semantic_timeouts(args: &CliArgs, server_path: &Path) -> (u64, u64) {
    match args.semantic_timeout_ms {
        Some(ms) => (ms, ms),
        None if runtime_uses_gpu(server_path) => (
            DAEMON_DEFAULT_SEMANTIC_AC_TIMEOUT_MS,
            DEFAULT_BATTERY_HARD_TIMEOUT_MS,
        ),
        None => (CPU_SEMANTIC_TIMEOUT_MS, CPU_SEMANTIC_TIMEOUT_MS),
    }
}

fn build_local_provider(
    args: &CliArgs,
    server_path: &Path,
    model_path: &Path,
    mode: SemanticMode,
) -> Arc<KumruSemanticProvider> {
    let (ac_ms, bat_ms) = semantic_timeouts(args, server_path);
    let llama_cfg = LlamaServerConfig {
        server_path: server_path.to_path_buf(),
        model_path: model_path.to_path_buf(),
        ..LlamaServerConfig::default()
    };
    let kumru_cfg = KumruConfig {
        mode,
        hard_timeout: Duration::from_millis(ac_ms),
        battery_hard_timeout: Duration::from_millis(bat_ms),
        n_predict: if runtime_uses_gpu(server_path) {
            GPU_N_PREDICT
        } else {
            DEFAULT_N_PREDICT
        },
        ..KumruConfig::default()
    };
    Arc::new(KumruSemanticProvider::with_managed_server(
        llama_cfg, kumru_cfg,
    ))
}

/// Mode for the local provider when `selected` is chosen in the settings. With Gemini selected it
/// must stay off, even if Gemini itself cannot run because no key is saved.
fn local_provider_mode(selected: SemanticMode) -> SemanticMode {
    match selected {
        SemanticMode::Auto | SemanticMode::On => selected,
        SemanticMode::Off | SemanticMode::Gemini => SemanticMode::Off,
    }
}

fn build_gemini_provider(args: &CliArgs, api_key: String) -> Arc<GeminiSemanticProvider> {
    let timeout_ms = args.semantic_timeout_ms.unwrap_or(DEFAULT_GEMINI_TIMEOUT_MS);
    Arc::new(GeminiSemanticProvider::new(GeminiConfig {
        api_key,
        model: args.gemini_model.clone(),
        timeout: Duration::from_millis(timeout_ms),
        min_request_interval: Duration::from_millis(args.gemini_min_interval_ms),
        ..GeminiConfig::default()
    }))
}

/// Returns `true` once the file chosen in settings exists (or nothing specific was chosen).
fn selection_ready(selected: &str) -> bool {
    let raw = selected.trim();
    raw.is_empty() || Path::new(raw).is_file() || resolve_llm_dir().join(raw).is_file()
}

fn show_error_dialog_if_gui(gui_mode: bool, msg: &str) {
    if !gui_mode {
        return;
    }
    #[cfg(windows)]
    {
        use windows::core::PCWSTR;
        use windows::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
        let title = crate::tray::to_wide_null("TR Flow — Başlatma Hatası");
        let body = crate::tray::to_wide_null(msg);
        unsafe {
            let _ = MessageBoxW(
                None,
                PCWSTR(body.as_ptr()),
                PCWSTR(title.as_ptr()),
                MB_OK | MB_ICONERROR,
            );
        }
    }
}

fn run_daemon(args: CliArgs, gui_mode: bool) -> Result<(), String> {
    enable_per_monitor_v2_dpi_awareness();

    // Enforce single-instance guard: double-clicking TRFlow.exe while already running opens the Dashboard!
    let _instance_guard = match SingleInstanceGuard::try_acquire() {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            if !args.minimized {
                let opened = wait_for_existing_instance_dashboard(
                    Duration::from_secs(3),
                    Duration::from_millis(100),
                );
                if opened {
                    info!("TR Flow is already running; opened existing dashboard window");
                } else {
                    warn!("TR Flow is already running, but dashboard URL was not ready within 3s");
                }
            }
            return Ok(());
        }
        Err(err) => {
            warn!(error = %err, "SingleInstanceGuard unavailable; continuing");
            return Err(err);
        }
    };

    // Load persisted user settings (CLI flags override persisted settings when explicitly passed)
    let settings_path = UserSettings::default_path();
    let mut user_settings = UserSettings::load_or_default(&settings_path);
    user_settings.launch_at_startup = is_windows_autostart_enabled();

    let model_dir = resolve_cli_path(&args.model_dir);
    info!(model_dir = %model_dir.display(), "Loading Turkish NLP model bundle");
    let engine = TurkishNlpEngine::open(&model_dir).map_err(|e| {
        format!(
            "Tier-1 Türkçe model paketi '{}' konumundan yüklenemedi: {e}\n\n\
             Lütfen 'artifacts/model' klasörünün TRFlow.exe yanında olduğundan emin olun.",
            model_dir.display()
        )
    })?;

    let profile_path = args
        .profile_db
        .clone()
        .unwrap_or_else(|| app_data_dir().join("style_profile.redb"));
    if let Some(parent) = profile_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("Profil dizini '{}' oluşturulamadı: {e}", parent.display())
            })?;
        }
    }
    let mut style = LocalStyleProfile::open(&profile_path)
        .map_err(|e| format!("Stil profili açılamadı: {e}"))?;
    style.start_new_session();

    let mut active_accept_key: AcceptKey = args
        .accept_key
        .map(AcceptKey::from)
        .or_else(|| parse_accept_key_id(&user_settings.accept_key))
        .unwrap_or(AcceptKey::Right);
    let semantic_mode: SemanticMode = args
        .semantic
        .map(SemanticMode::from)
        .or_else(|| parse_semantic_mode_key(&user_settings.semantic_mode))
        .unwrap_or(SemanticMode::Auto);
    let settle_delay_ms = args
        .settle_delay_ms
        .unwrap_or(user_settings.settle_delay_ms)
        .clamp(50, 1000);
    let deasciify_enabled = if args.no_deasciify {
        false
    } else {
        user_settings.deasciify_enabled
    };
    let mut dock_visible = if args.no_dock {
        false
    } else {
        user_settings.dock_visible
    };
    let mut auto_rag_enabled = if args.no_auto_rag {
        false
    } else {
        user_settings.auto_rag_enabled
    };

    let platform = WinPlatformAdapter::new()
        .map_err(|e| format!("Win32 platform adaptörü başlatılamadı: {e}"))?;
    platform.set_accept_key(active_accept_key);
    let tab_swallow_flag = platform.tab_swallow_flag();

    let mut renderer = Direct2DOverlayRenderer::new()
        .map_err(|e| format!("Direct2D overlay başlatılamadı: {e}"))?;
    renderer.set_badge_label(active_accept_key.badge_label());

    let semantic_pause_delay_ms = if semantic_mode == SemanticMode::Gemini {
        DEFAULT_GEMINI_PAUSE_DELAY_MS
    } else {
        DEFAULT_SEMANTIC_PAUSE_DELAY_MS
    };

    let mut config = DaemonConfig {
        settle_delay_ms,
        deasciify_enabled,
        inline_ghost_enabled: user_settings.inline_ghost_enabled,
        chain_suggestions: user_settings.chain_suggestions,
        semantic_mode,
        semantic_pause_delay_ms,
        ..DaemonConfig::default()
    };

    let mut controller = DaemonController::new(platform, engine, style, renderer, config.clone())
        .with_tab_swallow_flag(tab_swallow_flag)
        .with_style_aware_suggester(|eng, state, app, deasciify, style, limit| {
            eng.suggest_candidates_with_style(state, app, deasciify, Some(style), limit)
        })
        .with_render_mode_decider(overlay_ui::decide_render_mode);

    let llm_server_path = resolve_cli_path(&args.llm_server);
    let mut resolved_llm_model = resolve_best_local_llm(&args, &user_settings);
    let mut resolved_embedding_model = resolve_best_embedding_model(&args, &user_settings);

    let mut active_model_display = if semantic_mode == SemanticMode::Gemini {
        "Gemini".to_string()
    } else if semantic_mode == SemanticMode::Off || !resolved_llm_model.is_file() {
        "Tier-1".to_string()
    } else {
        friendly_model_label(&resolved_llm_model)
    };

    let (ac_timeout_ms, battery_timeout_ms) = if semantic_mode == SemanticMode::Gemini {
        let gemini_timeout_ms = args.semantic_timeout_ms.unwrap_or(DEFAULT_GEMINI_TIMEOUT_MS);
        let resolved_key = resolve_gemini_api_key(&args);

        if let Some(api_key) = resolved_key {
            controller = controller.with_gemini_provider(build_gemini_provider(&args, api_key));
        } else {
            warn!("--semantic gemini requested without GEMINI_API_KEY; using Tier-1");
            config.semantic_mode = SemanticMode::Off;
            controller.set_semantic_mode(SemanticMode::Off);
            active_model_display = "Tier-1".to_string();
        }
        (gemini_timeout_ms, gemini_timeout_ms)
    } else {
        let (ac_ms, bat_ms) = semantic_timeouts(&args, &llm_server_path);
        controller = controller.with_kumru_provider(build_local_provider(
            &args,
            &llm_server_path,
            &resolved_llm_model,
            semantic_mode,
        ));
        (ac_ms, bat_ms)
    };

    let (mut tray, tray_rx) = TrayService::spawn(
        controller.is_paused(),
        controller.is_deasciify_enabled(),
        active_accept_key.display_name_tr(),
    )
    .map_err(|e| format!("Sistem tepsisi başlatılamadı: {e}"))?;
    tray.set_semantic_backend_label(&active_model_display);
    tray.set_semantic_enabled(controller.is_semantic_enabled());
    tray.set_dock_visible(dock_visible);

    let notes_store = Arc::new(Mutex::new(PersonalNotesStore::open(
        PersonalNotesStore::default_path(),
    )));
    let mut metrics = SessionMetrics::default();

    // Start local Turkish Embedding RAG engine if model & server exist.
    let collect_rag_docs = |store: &Arc<Mutex<PersonalNotesStore>>| -> Vec<RagDocument> {
        store
            .lock()
            .map(|s| {
                s.list()
                    .into_iter()
                    .map(|n| RagDocument {
                        id: n.id,
                        title: n.title,
                        category: n.category,
                        content: n.content,
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let start_rag = |model: &Path| -> Option<Arc<TurkishRagEngine>> {
        if args.no_rag || !model.is_file() || !llm_server_path.is_file() {
            return None;
        }
        let rag_cfg = EmbeddingServerConfig {
            server_path: llm_server_path.clone(),
            model_path: model.to_path_buf(),
            ..EmbeddingServerConfig::default()
        };
        Some(TurkishRagEngine::start(rag_cfg, collect_rag_docs(&notes_store)))
    };
    let mut rag_engine = start_rag(&resolved_embedding_model);
    if let (Some(kumru), Some(rag)) = (controller.kumru_provider(), rag_engine.as_ref()) {
        kumru.set_rag_engine(Arc::clone(rag));
    }

    let model_manager = Arc::new(ModelManager::new(
        resolve_llm_dir(),
        llm_server_path.clone(),
        &resolved_llm_model,
        &resolved_embedding_model,
    ));

    // A model without the engine (e.g. after updating from v1.0): fetch the engine right away.
    if resolved_llm_model.is_file() || resolved_embedding_model.is_file() {
        if let Err(err) = model_manager.runtime().ensure_installed() {
            warn!(error = %err, "Could not start the local AI runtime installation");
        }
    }
    let mut reload_pending = !model_manager.runtime().is_present();
    let mut last_reload_check = Instant::now();

    let mut usage = UsageStore::open(UsageStore::default_path());
    let mut gemini_key = GeminiKeyStatus::check(&args);
    let update_checker = UpdateChecker::start();
    let snapshot_extras = |usage: &UsageStore, gemini_key: GeminiKeyStatus| SnapshotExtras {
        usage: usage.summary(local_day()),
        update: update_checker.status(),
        gemini_key,
    };

    let format_rag_status = |rag_opt: &Option<Arc<TurkishRagEngine>>| -> String {
        match rag_opt {
            None => "Ulanvamos-Bilge-Mini-13L RAG bulunamadı (Modeller sekmesinden indir)".to_string(),
            Some(rag) => {
                let st = rag.status();
                if st.healthy {
                    format!(
                        "{} aktif · {}/{} not indekslendi",
                        st.model_label, st.indexed_count, st.total_count
                    )
                } else if st.total_count == 0 {
                    format!("{} hazır · ilk notunu ekle", st.model_label)
                } else {
                    format!(
                        "{} başlatılıyor · {}/{} not",
                        st.model_label, st.indexed_count, st.total_count
                    )
                }
            }
        }
    };

    let auto_rag_count_of = |store: &Arc<Mutex<PersonalNotesStore>>| -> usize {
        store.lock().map(|s| s.auto_captured_count()).unwrap_or(0)
    };

    let build_dock_state = |ctrl: &DaemonController<_, _, _, _>,
                            visible: bool,
                            key: AcceptKey,
                            model_lbl: &str|
     -> DockState {
        let active_sugg = ctrl.active_suggestion();
        DockState {
            visible,
            paused: ctrl.is_paused(),
            ai_backend_label: model_lbl.to_string(),
            ai_active: ctrl.is_semantic_enabled(),
            app_category: ctrl.focus_state().app_category,
            accept_badge: key.badge_label().to_string(),
            active_suggestion_text: active_sugg.map(|s| s.display_text().to_string()),
            suggestion_source_label: active_sugg
                .map(|s| suggestion_source_label(s.source(), model_lbl)),
            confidence: active_sugg.map_or(0.0, |s| s.confidence()),
        }
    };

    let build_dashboard_snapshot = |ctrl: &DaemonController<_, _, _, _>,
                                    visible: bool,
                                    key: AcceptKey,
                                    m: &SessionMetrics,
                                    rag_text: String,
                                    auto_rag_on: bool,
                                    auto_count: usize,
                                    settings: &UserSettings,
                                    model_lbl: &str,
                                    extras: &SnapshotExtras|
     -> DashboardStateSnapshot {
        DashboardStateSnapshot {
            paused: ctrl.is_paused(),
            deasciify_enabled: ctrl.is_deasciify_enabled(),
            dock_visible: visible,
            inline_ghost_enabled: ctrl.config().inline_ghost_enabled,
            settle_delay_ms: ctrl.config().settle_delay_ms,
            accept_key_id: accept_key_id(key).to_string(),
            accept_key_label: key.display_name_tr().to_string(),
            accept_badge: key.badge_label().to_string(),
            semantic_mode_key: semantic_mode_key(ctrl.semantic_mode()).to_string(),
            semantic_mode_label: ctrl.semantic_mode().display_name_tr().to_string(),
            semantic_backend_label: model_lbl.to_string(),
            active_app_category: app_category_short_tr(ctrl.focus_state().app_category).to_string(),
            active_process: ctrl.focus_state().process_name.clone(),
            rag_status: rag_text,
            auto_rag_enabled: auto_rag_on,
            auto_rag_count: auto_count,
            launch_at_startup: settings.launch_at_startup,
            onboarding_dismissed: settings.onboarding_dismissed,
            active_model_name: model_lbl.to_string(),
            metrics: m.snapshot(),
            chain_suggestions: ctrl.config().chain_suggestions,
            usage: extras.usage.clone(),
            update: extras.update.clone(),
            gemini_key_set: extras.gemini_key.set,
            gemini_key_unreadable: extras.gemini_key.unreadable,
        }
    };

    let mut dock_window = match FloatingDockWindow::spawn(build_dock_state(
        &controller,
        dock_visible,
        active_accept_key,
        &active_model_display,
    )) {
        Ok(dock) => Some(dock),
        Err(err) => {
            warn!(error = %err, "Floating dock capsule failed to initialize; continuing without dock");
            None
        }
    };

    let should_open_dashboard = (gui_mode && !args.minimized) || args.open_dashboard;

    let (dashboard_server, dashboard_rx) = match DashboardServer::start_with_models(
        build_dashboard_snapshot(
            &controller,
            dock_visible,
            active_accept_key,
            &metrics,
            format_rag_status(&rag_engine),
            auto_rag_enabled,
            auto_rag_count_of(&notes_store),
            &user_settings,
            &active_model_display,
            &snapshot_extras(&usage, gemini_key),
        ),
        Arc::clone(&notes_store),
        Some(Arc::clone(&model_manager)),
    ) {
        Ok((srv, rx)) => {
            write_active_dashboard_url(&srv.url());
            if should_open_dashboard {
                srv.open_window();
            }
            (Some(srv), Some(rx))
        }
        Err(err) => {
            warn!(error = %err, "Management dashboard server failed to start");
            (None, None)
        }
    };

    if let Some(warning) = controller.check_startup_warnings() {
        tray.show_warning_balloon("Windows Metin Önerileri Uyarısı", &warning);
    }

    info!(
        gui_mode,
        active_model = %active_model_display,
        llm_model = %resolved_llm_model.display(),
        ac_timeout_ms,
        battery_timeout_ms,
        accept_key = active_accept_key.display_name_tr(),
        "TR Flow running"
    );

    let persist_settings = |s: &UserSettings| {
        if let Err(err) = s.save(&settings_path) {
            warn!(error = %err, "Failed to persist TR Flow settings.json");
        }
    };

    let poll_timeout = Duration::from_millis(15);
    let mut last_dashboard_sync = Instant::now();

    'event_loop: loop {
        let mut ui_dirty = false;

        while let Ok(cmd) = tray_rx.try_recv() {
            ui_dirty = true;
            match cmd {
                TrayCommand::OpenDashboard => {
                    if let Some(ref srv) = dashboard_server {
                        srv.update_state(build_dashboard_snapshot(
                            &controller,
                            dock_visible,
                            active_accept_key,
                            &metrics,
                            format_rag_status(&rag_engine),
                            auto_rag_enabled,
                            auto_rag_count_of(&notes_store),
                            &user_settings,
                            &active_model_display,
                            &snapshot_extras(&usage, gemini_key),
                        ));
                        srv.open_window();
                    }
                }
                TrayCommand::TogglePause => match controller.toggle_paused() {
                    Ok(paused) => tray.update_state(paused, controller.is_deasciify_enabled()),
                    Err(err) => warn!(error = %err, "Failed to toggle pause state"),
                },
                TrayCommand::ToggleDock => {
                    dock_visible = !dock_visible;
                    user_settings.dock_visible = dock_visible;
                    persist_settings(&user_settings);
                    tray.set_dock_visible(dock_visible);
                }
                TrayCommand::ToggleDeasciify => {
                    let enabled = controller.toggle_deasciify();
                    user_settings.deasciify_enabled = enabled;
                    persist_settings(&user_settings);
                    tray.update_state(controller.is_paused(), enabled);
                }
                TrayCommand::ToggleSemantic => {
                    let enabled = controller.toggle_semantic();
                    user_settings.semantic_mode =
                        semantic_mode_key(controller.semantic_mode()).to_string();
                    persist_settings(&user_settings);
                    tray.set_semantic_enabled(enabled);
                }
                TrayCommand::CycleAcceptKey => {
                    active_accept_key = active_accept_key.next();
                    user_settings.accept_key = accept_key_id(active_accept_key).to_string();
                    persist_settings(&user_settings);
                    controller.platform().set_accept_key(active_accept_key);
                    controller
                        .renderer_mut()
                        .set_badge_label(active_accept_key.badge_label());
                    tray.set_accept_key_label(active_accept_key.display_name_tr());
                }
                TrayCommand::ShowStatus => {
                    let summary = format!(
                        "{}\nAktif Model: {}\nTamamlama Tuşu: {}",
                        controller.status_summary(),
                        active_model_display,
                        active_accept_key.display_name_tr()
                    );
                    tray.show_status_dialog(&summary);
                }
                TrayCommand::ResetProfile => {
                    if let Err(err) = controller.reset_style_profile() {
                        warn!(error = %err, "Failed to reset style profile");
                    }
                }
                TrayCommand::Exit => {
                    info!("Exit requested from system tray");
                    break 'event_loop;
                }
            }
        }

        if let Some(ref rx) = dashboard_rx {
            while let Ok(cmd) = rx.try_recv() {
                ui_dirty = true;
                match cmd {
                    DashboardCommand::SetPaused(paused) => {
                        if let Err(err) = controller.set_paused(paused) {
                            warn!(error = %err, "Failed to set pause state from dashboard");
                        } else {
                            tray.update_state(paused, controller.is_deasciify_enabled());
                        }
                    }
                    DashboardCommand::SetDeasciify(enabled) => {
                        controller.set_deasciify_enabled(enabled);
                        user_settings.deasciify_enabled = enabled;
                        persist_settings(&user_settings);
                        tray.update_state(controller.is_paused(), enabled);
                    }
                    DashboardCommand::SetDockVisible(visible) => {
                        dock_visible = visible;
                        user_settings.dock_visible = visible;
                        persist_settings(&user_settings);
                        tray.set_dock_visible(visible);
                    }
                    DashboardCommand::SetInlineGhost(enabled) => {
                        controller.set_inline_ghost_enabled(enabled);
                        user_settings.inline_ghost_enabled = enabled;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetChainSuggestions(enabled) => {
                        controller.set_chain_suggestions(enabled);
                        user_settings.chain_suggestions = enabled;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetSettleDelayMs(ms) => {
                        controller.set_settle_delay_ms(ms);
                        user_settings.settle_delay_ms = ms;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetAcceptKey(id) => {
                        if let Some(key) = parse_accept_key_id(&id) {
                            active_accept_key = key;
                            user_settings.accept_key = id;
                            persist_settings(&user_settings);
                            controller.platform().set_accept_key(active_accept_key);
                            controller
                                .renderer_mut()
                                .set_badge_label(active_accept_key.badge_label());
                            tray.set_accept_key_label(active_accept_key.display_name_tr());
                        }
                    }
                    DashboardCommand::SetSemanticMode(mode_key) => {
                        if let Some(mode) = parse_semantic_mode_key(&mode_key) {
                            match mode {
                                SemanticMode::Off => {
                                    controller.set_semantic_mode(SemanticMode::Off);
                                    active_model_display = "Tier-1".to_string();
                                }
                                SemanticMode::Gemini => {
                                    // Always rebuilt, so a changed or deleted key is never reused.
                                    controller.set_semantic_mode(SemanticMode::Off);
                                    if let Some(api_key) = resolve_gemini_api_key(&args) {
                                        controller = controller
                                            .with_gemini_provider(build_gemini_provider(&args, api_key));
                                        active_model_display = "Gemini".to_string();
                                    } else {
                                        warn!("Dashboard switched to Gemini mode without an API key; keeping Tier-1");
                                        active_model_display =
                                            "Tier-1 (Gemini anahtarı yok)".to_string();
                                    }
                                }
                                SemanticMode::Auto | SemanticMode::On => {
                                    if controller.kumru_provider().is_some() {
                                        if resolved_llm_model.is_file() && llm_server_path.is_file()
                                        {
                                            controller.set_semantic_mode(mode);
                                            active_model_display =
                                                friendly_model_label(&resolved_llm_model);
                                        } else {
                                            controller.set_semantic_mode(SemanticMode::Off);
                                            active_model_display = "Tier-1".to_string();
                                        }
                                    } else {
                                        controller.set_semantic_mode(SemanticMode::Off);
                                        if resolved_llm_model.is_file() && llm_server_path.is_file()
                                        {
                                            let provider = build_local_provider(
                                                &args,
                                                &llm_server_path,
                                                &resolved_llm_model,
                                                mode,
                                            );
                                            if let Some(ref rag) = rag_engine {
                                                provider.set_rag_engine(Arc::clone(rag));
                                            }
                                            controller = controller.with_kumru_provider(provider);
                                            active_model_display =
                                                friendly_model_label(&resolved_llm_model);
                                        } else {
                                            active_model_display =
                                                "Tier-1".to_string();
                                        }
                                    }
                                }
                            }
                            user_settings.semantic_mode = mode_key;
                            persist_settings(&user_settings);
                            tray.set_semantic_backend_label(&active_model_display);
                            tray.set_semantic_enabled(controller.is_semantic_enabled());
                        }
                    }
                    DashboardCommand::SetAutoRag(enabled) => {
                        auto_rag_enabled = enabled;
                        user_settings.auto_rag_enabled = enabled;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetLaunchAtStartup(enabled) => {
                        if let Err(err) = set_windows_autostart(enabled) {
                            warn!(error = %err, "Failed to update Windows startup registry");
                        } else {
                            user_settings.launch_at_startup = enabled;
                            persist_settings(&user_settings);
                        }
                    }
                    DashboardCommand::SetTheme(theme) => {
                        user_settings.theme = theme;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::DismissOnboarding => {
                        user_settings.onboarding_dismissed = true;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SelectLlmModel(filename) => {
                        user_settings.selected_llm_file = filename;
                        persist_settings(&user_settings);
                        reload_pending = true;
                    }
                    DashboardCommand::SelectRagModel(filename) => {
                        user_settings.selected_rag_file = filename;
                        persist_settings(&user_settings);
                        reload_pending = true;
                    }
                    DashboardCommand::PreviewSuggestion { text, reply } => {
                        let resp = match controller.preview_text(&text) {
                            Some((sugg, latency_ms)) => {
                                let src =
                                    suggestion_source_label(sugg.source(), &active_model_display);
                                match sugg {
                                    Suggestion::AppendSuffix {
                                        suffix, confidence, ..
                                    } => PreviewResponse {
                                        display: suffix.clone(),
                                        suggestion: suffix,
                                        mode: "append".to_string(),
                                        backspaces: 0,
                                        source: src,
                                        latency_ms,
                                        confidence,
                                    },
                                    Suggestion::ReplaceCurrentWord {
                                        backspaces,
                                        replacement,
                                        display,
                                        confidence,
                                        ..
                                    } => PreviewResponse {
                                        suggestion: replacement,
                                        display,
                                        mode: "replace".to_string(),
                                        backspaces,
                                        source: src,
                                        latency_ms,
                                        confidence,
                                    },
                                }
                            }
                            None => PreviewResponse::default(),
                        };
                        let _ = reply.send(resp);
                    }
                    DashboardCommand::ResetProfile => {
                        if let Err(err) = controller.reset_style_profile() {
                            warn!(error = %err, "Failed to reset style profile from dashboard");
                        }
                    }
                    DashboardCommand::NotesUpdated => {
                        if let Some(ref rag) = rag_engine {
                            rag.sync_documents(collect_rag_docs(&notes_store));
                        }
                    }
                    DashboardCommand::SetGeminiKey { key, reply } => {
                        let saved = save_gemini_key(&key.0);
                        if saved.is_ok() {
                            let resolved = resolve_gemini_api_key(&args);
                            gemini_key = GeminiKeyStatus::check(&args);
                            let wants_gemini = user_settings.semantic_mode == "gemini";
                            match resolved {
                                Some(api_key) if wants_gemini => {
                                    controller = controller
                                        .with_gemini_provider(build_gemini_provider(&args, api_key));
                                    active_model_display = "Gemini".to_string();
                                }
                                None if controller.gemini_provider().is_some() => {
                                    controller.set_semantic_mode(SemanticMode::Off);
                                    active_model_display = "Tier-1".to_string();
                                }
                                _ => {}
                            }
                            tray.set_semantic_backend_label(&active_model_display);
                            tray.set_semantic_enabled(controller.is_semantic_enabled());
                        }
                        let _ = reply.send(saved);
                    }
                    DashboardCommand::ExportAllData { reply } => {
                        usage.absorb(&metrics, local_day());
                        let res = controller
                            .style()
                            .export_json()
                            .map_err(|e| format!("Stil profili dışa aktarılamadı: {e}"))
                            .and_then(|style_json| {
                                let style: serde_json::Value = serde_json::from_str(&style_json)
                                    .map_err(|e| format!("Stil profili okunamadı: {e}"))?;
                                let notes = notes_store
                                    .lock()
                                    .map_err(|_| "Not deposu kilitlenemedi".to_string())?
                                    .list();
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "stil_profili": style,
                                    "notlar_ve_yakalanan_cumleler": notes,
                                    "kullanim_istatistikleri": usage.export(),
                                    "ayarlar": &user_settings,
                                }))
                                .map_err(|e| format!("Veriler dışa aktarılamadı: {e}"))
                            });
                        let _ = reply.send(res);
                    }
                    DashboardCommand::ResetAllData { reply } => {
                        let mut errors: Vec<String> = Vec::new();
                        if let Err(e) = controller.reset_style_profile() {
                            errors.push(format!("Stil profili: {e}"));
                        }
                        controller.engine().clear_session_cache();
                        if let Err(e) = controller.forget_typing_context() {
                            errors.push(format!("Yazma bağlamı: {e}"));
                        }
                        let cleared = notes_store
                            .lock()
                            .map_err(|_| "Not deposu kilitlenemedi".to_string())
                            .and_then(|mut s| s.clear_all());
                        if let Err(e) = cleared {
                            errors.push(e);
                        }
                        if let Some(ref rag) = rag_engine {
                            rag.sync_documents(Vec::new());
                        }
                        if let Err(e) = delete_vector_cache() {
                            errors.push(format!("Vektör önbelleği: {e}"));
                        }
                        if let Err(e) = usage.clear(&mut metrics) {
                            errors.push(e);
                        }
                        if let Err(e) = save_gemini_key("") {
                            errors.push(e);
                        }
                        gemini_key = GeminiKeyStatus::check(&args);
                        if !gemini_key.set && controller.gemini_provider().is_some() {
                            controller.set_semantic_mode(SemanticMode::Off);
                            active_model_display = "Tier-1".to_string();
                            tray.set_semantic_backend_label(&active_model_display);
                            tray.set_semantic_enabled(false);
                        }
                        let _ = reply.send(if errors.is_empty() {
                            Ok(())
                        } else {
                            Err(errors.join("; "))
                        });
                    }
                }
            }
        }

        if let Some(action) = controller.platform_mut().recv_event_timeout(poll_timeout) {
            if auto_rag_enabled
                && !controller.is_paused()
                && controller.focus_state().can_suggest()
            {
                if let EditAction::WordBoundary { ch, .. } = &action {
                    if matches!(ch, '.' | '!' | '?' | '\n' | '\r') {
                        let raw_buf = controller.input_state().buffer();
                        let last_sentence = raw_buf
                            .rsplit(['\n', '\r', '.', '!', '?'])
                            .find(|s| !s.trim().is_empty())
                            .unwrap_or("")
                            .trim();
                        if !last_sentence.is_empty() {
                            let cat = app_category_short_tr(controller.focus_state().app_category);
                            let added = notes_store
                                .lock()
                                .ok()
                                .and_then(|mut s| s.add_auto_sentence(cat, last_sentence).ok())
                                .flatten()
                                .is_some();
                            if added {
                                if let Some(ref rag) = rag_engine {
                                    rag.sync_documents(collect_rag_docs(&notes_store));
                                }
                                ui_dirty = true;
                            }
                        }
                    }
                }
            }

            let started = Instant::now();
            match controller.handle_action(action) {
                Ok(outcome) => {
                    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                    match outcome {
                        ActionOutcome::SuggestionShown(_) => {
                            metrics.record_shown(elapsed_ms);
                            ui_dirty = true;
                        }
                        ActionOutcome::Accepted(ref sugg) => {
                            let saved = sugg.display_text().chars().count();
                            if controller.active_suggestion().is_some() {
                                metrics.record_shown_async();
                            }
                            let src =
                                suggestion_source_label(sugg.source(), &active_model_display);
                            let cat = app_category_short_tr(controller.focus_state().app_category);
                            metrics.record_accepted(sugg.display_text(), &src, cat, saved);
                            ui_dirty = true;
                        }
                        ActionOutcome::Undone(ref edit) => {
                            metrics.record_undone(edit.inserted_text.chars().count());
                            ui_dirty = true;
                        }
                        ActionOutcome::Dismissed => {
                            metrics.record_dismissed();
                            ui_dirty = true;
                        }
                        ActionOutcome::PrefixConsumed(_)
                        | ActionOutcome::Suppressed
                        | ActionOutcome::TabDeferredBeforeSettle => {
                            ui_dirty = true;
                        }
                        ActionOutcome::Paused | ActionOutcome::NoSuggestion => {}
                    }
                }
                Err(err) => {
                    warn!(error = %err, "Error handling edit action");
                }
            }
        }

        let now_ms = win_platform::monotonic_now_ms();
        controller.tick(now_ms);
        if controller.take_async_suggestion_shown() {
            metrics.record_shown_async();
            ui_dirty = true;
        }

        // On every pass, so activity is counted on the day it happened even around midnight or when
        // the dashboard could not start.
        usage.absorb(&metrics, local_day());
        usage.save_if_due();

        // Activate newly installed or selected models without a restart.
        if reload_pending && last_reload_check.elapsed() >= MODEL_RELOAD_INTERVAL {
            last_reload_check = Instant::now();
            if llm_server_path.is_file()
                && !model_manager.is_busy()
                && selection_ready(&user_settings.selected_llm_file)
                && selection_ready(&user_settings.selected_rag_file)
            {
                reload_pending = false;
                ui_dirty = true;
                resolved_llm_model = resolve_best_local_llm(&args, &user_settings);
                let new_rag = resolve_best_embedding_model(&args, &user_settings);
                if rag_engine.is_none() || new_rag != resolved_embedding_model {
                    if let Some(old) = rag_engine.take() {
                        old.shutdown();
                    }
                    resolved_embedding_model = new_rag;
                    rag_engine = start_rag(&resolved_embedding_model);
                }
                let mode = parse_semantic_mode_key(&user_settings.semantic_mode)
                    .unwrap_or(SemanticMode::Auto);
                let provider_mode = local_provider_mode(mode);
                let local_ready =
                    provider_mode != SemanticMode::Off && resolved_llm_model.is_file();
                // An idle provider (engine switched off) is replaced too: it would otherwise come
                // back later with the old model and a note search that has been shut down.
                if local_ready || controller.kumru_provider().is_some() {
                    // Free the old model's memory before the new one loads.
                    if let Some(old) = controller.kumru_provider() {
                        old.shutdown();
                    }
                    let provider = build_local_provider(
                        &args,
                        &llm_server_path,
                        &resolved_llm_model,
                        provider_mode,
                    );
                    if let Some(ref rag) = rag_engine {
                        provider.set_rag_engine(Arc::clone(rag));
                    }
                    controller = controller.with_kumru_provider(provider);
                    if local_ready {
                        active_model_display = friendly_model_label(&resolved_llm_model);
                    } else if provider_mode != SemanticMode::Off {
                        active_model_display = "Tier-1".to_string();
                    }
                    tray.set_semantic_backend_label(&active_model_display);
                    tray.set_semantic_enabled(controller.is_semantic_enabled());
                    info!(model = %resolved_llm_model.display(), "Local model activated without restart");
                }
                model_manager.mark_reloaded(&resolved_llm_model, &resolved_embedding_model);
            }
        }

        if let Some(ref mut dock) = dock_window {
            dock.update(build_dock_state(
                &controller,
                dock_visible,
                active_accept_key,
                &active_model_display,
            ));
        }

        if let Some(ref srv) = dashboard_server {
            if ui_dirty || last_dashboard_sync.elapsed() >= Duration::from_millis(300) {
                srv.update_state(build_dashboard_snapshot(
                    &controller,
                    dock_visible,
                    active_accept_key,
                    &metrics,
                    format_rag_status(&rag_engine),
                    auto_rag_enabled,
                    auto_rag_count_of(&notes_store),
                    &user_settings,
                    &active_model_display,
                    &snapshot_extras(&usage, gemini_key),
                ));
                last_dashboard_sync = Instant::now();
            }
        }
    }

    usage.absorb(&metrics, local_day());
    usage.flush();
    clear_active_dashboard_url();
    let _ = controller.set_paused(true);
    if let Err(err) = controller.style().flush() {
        warn!(error = %err, "Failed to flush style profile on shutdown");
    }
    tray.shutdown();
    info!("TR Flow stopped cleanly");
    Ok(())
}

/// Entrypoint invoked by both `daemon.exe` (`gui_mode = false`) and `TRFlow.exe` (`gui_mode = true`).
pub fn run_app(gui_mode: bool) -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    let args = CliArgs::parse();
    match run_daemon(args, gui_mode) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            error!("{}", msg);
            if !gui_mode {
                eprintln!("Hata: {msg}");
            }
            show_error_dialog_if_gui(gui_mode, &msg);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DEFAULT_SETTLE_DELAY_MS;

    #[test]
    fn cli_accept_key_and_presets_parse_cleanly() {
        let default_args = CliArgs::try_parse_from(["TRFlow"]).unwrap();
        assert_eq!(default_args.accept_key, None);
        assert_eq!(default_args.semantic, None);
        assert_eq!(default_args.llm_preset, LlmPresetArg::Auto);
        assert!(!default_args.minimized);

        let bilge_args = CliArgs::try_parse_from([
            "TRFlow",
            "--llm-preset",
            "bilge-mini",
            "--accept-key",
            "tab",
            "--minimized",
        ])
        .unwrap();
        assert_eq!(bilge_args.llm_preset, LlmPresetArg::BilgeMini);
        assert_eq!(bilge_args.accept_key, Some(AcceptKeyArg::Tab));
        assert!(bilge_args.minimized);

        let mini_args = CliArgs::try_parse_from([
            "TRFlow",
            "--llm-preset",
            "mini-15l",
            "--semantic",
            "on",
        ])
        .unwrap();
        assert_eq!(mini_args.llm_preset, LlmPresetArg::Mini15l);
        assert_eq!(mini_args.semantic, Some(SemanticModeArg::On));
    }

    #[test]
    fn local_provider_stays_off_while_gemini_is_selected() {
        assert_eq!(local_provider_mode(SemanticMode::Gemini), SemanticMode::Off);
        assert_eq!(local_provider_mode(SemanticMode::Off), SemanticMode::Off);
        assert_eq!(local_provider_mode(SemanticMode::Auto), SemanticMode::Auto);
        assert_eq!(local_provider_mode(SemanticMode::On), SemanticMode::On);
    }

    #[test]
    fn default_settle_delay_constant_is_150ms() {
        assert_eq!(DEFAULT_SETTLE_DELAY_MS, 150);
    }
}
