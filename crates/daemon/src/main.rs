//! System-wide Turkish autocomplete daemon entrypoint.
//!
//! Wires `WinPlatformAdapter`, `TurkishNlpEngine`, `LocalStyleProfile`, `Direct2DOverlayRenderer`,
//! `KumruSemanticProvider`, `DaemonController`, and `TrayService` into a single low-latency event loop.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use core_types::{EditAction, PlatformAdapter, StyleProfileStore, SuggestionSource};
use daemon::{
    enable_per_monitor_v2_dpi_awareness, ActionOutcome, DaemonConfig, DaemonController,
    DashboardCommand, DashboardServer, DashboardStateSnapshot, PersonalNotesStore, SessionMetrics,
    TrayCommand, TrayService,
};
use nlp_engine::TurkishNlpEngine;
use overlay_ui::{
    app_category_short_tr, Direct2DOverlayRenderer, DockState, FloatingDockWindow,
};
use semantic_llm::{
    resolve_default_embedding_model_path, resolve_default_kumru_model_path, EmbeddingServerConfig,
    GeminiConfig, GeminiSemanticProvider, KumruConfig, KumruSemanticProvider, LlamaServerConfig,
    RagDocument, SemanticMode, TurkishRagEngine, DEFAULT_BATTERY_HARD_TIMEOUT_MS,
    DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH, DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS,
    DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT_MS, DEFAULT_KUMRU_MINI_MODEL_PATH,
    DEFAULT_KUMRU_MODEL_PATH, DEFAULT_KUMRU_WSP_V3_MODEL_PATH, DEFAULT_LLAMA_SERVER_PATH,
};

/// Default AC-power `/completion` timeout (ms) used by the daemon when `--semantic-timeout-ms` is omitted.
const DAEMON_DEFAULT_SEMANTIC_AC_TIMEOUT_MS: u64 = 150;
use style_profile::LocalStyleProfile;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use win_platform::{AcceptKey, WinPlatformAdapter};

/// CLI value selector for the suggestion accept shortcut (`--accept-key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AcceptKeyArg {
    /// Unmodified Right Arrow (`→`) — non-conflicting default.
    Right,
    /// `Ctrl+Space`.
    CtrlSpace,
    /// Unmodified `Tab`.
    Tab,
    /// Either unmodified `Tab` or unmodified Right Arrow (`→`).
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
enum LlmPresetArg {
    /// Automatically pick the best downloaded model (`bilge-mini` -> `wsp-v3` -> `mini-15l` -> `q8`).
    Auto,
    /// Pruned & Deep-SVD-WSP `Ulanvamos-Bilge-Mini-5B` (`IQ4_XS` Turkish imatrix, 144K Bilge vocab).
    #[value(name = "bilge-mini")]
    BilgeMini,
    /// Kumru WSP (18L, Turkish imatrix Q4_K_M, 1.36 GB).
    WspV3,
    /// Structurally pruned Kumru Mini-15L (15L, Turkish imatrix IQ4_XS, 1.05 GB, lightest).
    #[value(name = "mini-15l")]
    Mini15l,
    /// Full 8-bit Kumru Q8_0 GGUF (2.35 GB).
    Q8,
}

/// CLI value selector for the Phase-2 semantic LLM layer (`--semantic <auto|on|off|gemini>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SemanticModeArg {
    /// Active only when on AC power (`GetSystemPowerStatus`) and `llama-server` is healthy;
    /// automatically falls back to Tier-1 on battery or failure.
    Auto,
    /// Always enabled whenever `llama-server` is healthy.
    On,
    /// Disabled (Tier-1 statistical/morphological engine only).
    Off,
    /// Cloud Gemini Interactions v1 API (fast, battery-friendly, zero local GPU load).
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

/// System-wide offline Turkish autocomplete daemon for Windows 10/11.
#[derive(Debug, Parser)]
#[command(name = "tr-autocomplete-daemon", version, about)]
struct CliArgs {
    /// Directory containing compiled model bundle files (`tr_lexicon.fst`, `tr_ascii.fst`,
    /// `tr_ascii_targets.bin`, `tr_ngram.bin`).
    #[arg(long, default_value = "./artifacts/model")]
    model_dir: PathBuf,

    /// Path to the DPAPI-encrypted `redb` style profile database.
    #[arg(long)]
    profile_db: Option<PathBuf>,

    /// Disable Turkish ASCII -> diacritic deasciifier suggestions at startup.
    #[arg(long, default_value_t = false)]
    no_deasciify: bool,

    /// Minimum milliseconds a suggestion must remain visible before the accept key accepts it.
    #[arg(long, default_value_t = daemon::DEFAULT_SETTLE_DELAY_MS)]
    settle_delay_ms: u64,

    /// Keyboard shortcut used to accept an active suggestion (`right`, `ctrl-space`, `tab`, `tab-or-right`).
    #[arg(long, value_enum, default_value_t = AcceptKeyArg::Right)]
    accept_key: AcceptKeyArg,

    /// Phase-2 semantic AI operating mode (`auto`, `on`, `off`, `gemini`).
    #[arg(long, value_enum, default_value_t = SemanticModeArg::Auto)]
    semantic: SemanticModeArg,

    /// Preset selector for local Kumru GGUF model (`auto`, `wsp-v3`, `mini-15l`, `q8`).
    /// Ignored when `--llm-model` is explicitly passed.
    #[arg(long, value_enum, default_value_t = LlmPresetArg::Auto)]
    llm_preset: LlmPresetArg,

    /// Explicit path to a quantized Kumru-2B GGUF model file (`-m`). Overrides `--llm-preset`.
    #[arg(long)]
    llm_model: Option<PathBuf>,

    /// Path to the prebuilt CUDA `llama-server.exe` binary.
    #[arg(long, default_value = DEFAULT_LLAMA_SERVER_PATH)]
    llm_server: PathBuf,

    /// Hard timeout (ms) for semantic requests. When omitted, defaults to 150 ms (AC) / 350 ms
    /// (battery) for Kumru, or 1500 ms for Gemini API.
    #[arg(long)]
    semantic_timeout_ms: Option<u64>,

    /// Gemini model identifier used with `--semantic gemini` (default: `gemini-3.5-flash-lite`).
    #[arg(long, default_value = DEFAULT_GEMINI_MODEL)]
    gemini_model: String,

    /// Gemini API key for `--semantic gemini` (optional; falls back to `GEMINI_API_KEY` env var).
    #[arg(long)]
    gemini_api_key: Option<String>,

    /// Minimum interval (ms) between consecutive outbound Gemini API requests (default: `1200`).
    #[arg(long, default_value_t = DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS)]
    gemini_min_interval_ms: u64,

    /// Start with the Wispr Flow floating bottom-center status capsule hidden.
    #[arg(long, default_value_t = false)]
    no_dock: bool,

    /// Automatically open the Wispr Flow desktop management dashboard window on startup.
    #[arg(long, default_value_t = false)]
    open_dashboard: bool,

    /// Explicit path to a Turkish embedding GGUF model (`Bilge-Mini-TR-RAG` / `Bilge-embedding-1B`).
    /// When omitted, automatically picks the best downloaded model.
    #[arg(long)]
    embedding_model: Option<PathBuf>,

    /// Disable the local Turkish Embedding RAG (`Bilge-embedding-1B`) engine.
    #[arg(long, default_value_t = false)]
    no_rag: bool,

    /// Disable automatic sentence capture into local RAG memory (manual notes still indexed).
    #[arg(long, default_value_t = false)]
    no_auto_rag: bool,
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

fn default_profile_db_path() -> PathBuf {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let mut path = PathBuf::from(local_app_data);
        path.push("TrAutocomplete");
        path.push("style_profile.redb");
        return path;
    }
    PathBuf::from("./artifacts/style_profile.redb")
}

fn run_daemon(args: CliArgs) -> Result<(), String> {
    enable_per_monitor_v2_dpi_awareness();

    info!(model_dir = %args.model_dir.display(), "Loading Turkish NLP model bundle");
    let engine = TurkishNlpEngine::open(&args.model_dir).map_err(|e| {
        format!(
            "Model paketi '{}' konumundan yüklenemedi: {e}",
            args.model_dir.display()
        )
    })?;

    let profile_path = args.profile_db.unwrap_or_else(default_profile_db_path);
    if let Some(parent) = profile_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Profil dizini '{}' oluşturulamadı: {e}",
                    parent.display()
                )
            })?;
        }
    }
    info!(profile_db = %profile_path.display(), "Opening DPAPI-encrypted local style profile");
    let mut style = LocalStyleProfile::open(&profile_path)
        .map_err(|e| format!("Stil profili açılamadı: {e}"))?;
    style.start_new_session();

    let mut active_accept_key: AcceptKey = args.accept_key.into();
    let semantic_mode: SemanticMode = args.semantic.into();

    let platform = WinPlatformAdapter::new()
        .map_err(|e| format!("Win32 platform adaptörü başlatılamadı: {e}"))?;
    platform.set_accept_key(active_accept_key);
    let tab_swallow_flag = platform.tab_swallow_flag();

    let mut renderer = Direct2DOverlayRenderer::new()
        .map_err(|e| format!("Direct2D overlay başlatılamadı: {e}"))?;
    renderer.set_badge_label(active_accept_key.badge_label());

    let semantic_pause_delay_ms = if semantic_mode == SemanticMode::Gemini {
        daemon::DEFAULT_GEMINI_PAUSE_DELAY_MS
    } else {
        daemon::DEFAULT_SEMANTIC_PAUSE_DELAY_MS
    };

    let mut config = DaemonConfig {
        settle_delay_ms: args.settle_delay_ms,
        deasciify_enabled: !args.no_deasciify,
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

    let (ac_timeout_ms, battery_timeout_ms) = if semantic_mode == SemanticMode::Gemini {
        let gemini_timeout_ms = args.semantic_timeout_ms.unwrap_or(DEFAULT_GEMINI_TIMEOUT_MS);
        let resolved_key = args
            .gemini_api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                std::env::var("GEMINI_API_KEY")
                    .ok()
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty())
            });

        if let Some(api_key) = resolved_key {
            let gemini_cfg = GeminiConfig {
                api_key,
                model: args.gemini_model.clone(),
                timeout: Duration::from_millis(gemini_timeout_ms),
                min_request_interval: Duration::from_millis(args.gemini_min_interval_ms),
                ..GeminiConfig::default()
            };
            let gemini = Arc::new(GeminiSemanticProvider::new(gemini_cfg));
            controller = controller.with_gemini_provider(gemini);
        } else {
            let msg = "Uyarı: --semantic gemini seçildi ancak Gemini API anahtarı bulunamadı.\n\
                       https://aistudio.google.com/apikey adresinden ücretsiz bir API anahtarı alıp\n\
                       `$env:GEMINI_API_KEY = \"...\"` ortam değişkenini ayarlayın (veya `--gemini-api-key` verin).\n\
                       Şimdilik yalnızca yerel Tier-1 otomatik tamamlama motoru ile devam ediliyor.";
            warn!("{msg}");
            eprintln!("{msg}");
            config.semantic_mode = SemanticMode::Off;
            controller.set_semantic_mode(SemanticMode::Off);
        }
        (gemini_timeout_ms, gemini_timeout_ms)
    } else {
        let resolved_llm_model = args.llm_model.clone().unwrap_or_else(|| match args.llm_preset {
            LlmPresetArg::Auto => resolve_default_kumru_model_path(),
            LlmPresetArg::BilgeMini => PathBuf::from(DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH),
            LlmPresetArg::WspV3 => PathBuf::from(DEFAULT_KUMRU_WSP_V3_MODEL_PATH),
            LlmPresetArg::Mini15l => PathBuf::from(DEFAULT_KUMRU_MINI_MODEL_PATH),
            LlmPresetArg::Q8 => PathBuf::from(DEFAULT_KUMRU_MODEL_PATH),
        });
        // Spawn out-of-process Kumru-2B supervision on a background thread so daemon startup is immediate.
        let llama_cfg = LlamaServerConfig {
            server_path: args.llm_server.clone(),
            model_path: resolved_llm_model.clone(),
            ..LlamaServerConfig::default()
        };
        let (ac_ms, bat_ms) = match args.semantic_timeout_ms {
            Some(ms) => (ms, ms),
            None => (
                DAEMON_DEFAULT_SEMANTIC_AC_TIMEOUT_MS,
                DEFAULT_BATTERY_HARD_TIMEOUT_MS,
            ),
        };
        let kumru_cfg = KumruConfig {
            mode: semantic_mode,
            hard_timeout: Duration::from_millis(ac_ms),
            battery_hard_timeout: Duration::from_millis(bat_ms),
            ..KumruConfig::default()
        };
        let kumru = Arc::new(KumruSemanticProvider::with_managed_server(
            llama_cfg, kumru_cfg,
        ));
        controller = controller.with_kumru_provider(kumru);
        (ac_ms, bat_ms)
    };

    let (mut tray, tray_rx) = TrayService::spawn(
        config.paused,
        config.deasciify_enabled,
        active_accept_key.display_name_tr(),
    )
    .map_err(|e| format!("Sistem tepsisi (tray) başlatılamadı: {e}"))?;
    let mut dock_visible = !args.no_dock;
    let mut auto_rag_enabled = !args.no_auto_rag && !args.no_rag;
    tray.set_dock_visible(dock_visible);
    tray.set_semantic_backend_label(controller.semantic_backend_label_tr());
    tray.set_semantic_enabled(controller.is_semantic_enabled());

    let mut metrics = SessionMetrics::default();
    let notes_store = Arc::new(Mutex::new(PersonalNotesStore::open(
        PersonalNotesStore::default_path(),
    )));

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

    let rag_engine: Option<Arc<TurkishRagEngine>> = if !args.no_rag {
        let resolved_emb = args
            .embedding_model
            .clone()
            .unwrap_or_else(resolve_default_embedding_model_path);
        let emb_cfg = EmbeddingServerConfig {
            server_path: args.llm_server.clone(),
            model_path: resolved_emb,
            ..EmbeddingServerConfig::default()
        };
        let rag = TurkishRagEngine::start(emb_cfg, collect_rag_docs(&notes_store));
        if let Some(kumru) = controller.kumru_provider() {
            kumru.set_rag_engine(Arc::clone(&rag));
        }
        Some(rag)
    } else {
        None
    };

    let format_rag_status = |rag_opt: &Option<Arc<TurkishRagEngine>>| -> String {
        match rag_opt {
            None => "Embedding RAG kapalı (--no-rag)".to_string(),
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

    let build_dock_state = |ctrl: &DaemonController<_, _, _, _>,
                            visible: bool,
                            key: AcceptKey|
     -> DockState {
        let active_sugg = ctrl.active_suggestion();
        let backend_label = ctrl.semantic_backend_label_tr();
        DockState {
            visible,
            paused: ctrl.is_paused(),
            ai_backend_label: backend_label.to_string(),
            ai_active: ctrl.is_semantic_enabled(),
            app_category: ctrl.focus_state().app_category,
            accept_badge: key.badge_label().to_string(),
            active_suggestion_text: active_sugg.map(|s| s.display_text().to_string()),
            suggestion_source_label: active_sugg
                .map(|s| suggestion_source_label(s.source(), backend_label)),
            confidence: active_sugg.map_or(0.0, |s| s.confidence()),
        }
    };

    let build_dashboard_snapshot = |ctrl: &DaemonController<_, _, _, _>,
                                    visible: bool,
                                    key: AcceptKey,
                                    m: &SessionMetrics,
                                    rag_text: String,
                                    auto_rag_on: bool,
                                    auto_count: usize|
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
            semantic_backend_label: ctrl.semantic_backend_label_tr().to_string(),
            active_app_category: app_category_short_tr(ctrl.focus_state().app_category).to_string(),
            active_process: ctrl.focus_state().process_name.clone(),
            rag_status: rag_text,
            auto_rag_enabled: auto_rag_on,
            auto_rag_count: auto_count,
            metrics: m.snapshot(),
        }
    };

    let auto_rag_count_of = |store: &Arc<Mutex<PersonalNotesStore>>| -> usize {
        store.lock().map(|s| s.auto_captured_count()).unwrap_or(0)
    };

    let mut dock_window = match FloatingDockWindow::spawn(build_dock_state(
        &controller,
        dock_visible,
        active_accept_key,
    )) {
        Ok(dock) => Some(dock),
        Err(err) => {
            warn!(error = %err, "Floating dock capsule failed to initialize; continuing without dock");
            None
        }
    };

    let (dashboard_server, dashboard_rx) = match DashboardServer::start(
        build_dashboard_snapshot(
            &controller,
            dock_visible,
            active_accept_key,
            &metrics,
            format_rag_status(&rag_engine),
            auto_rag_enabled,
            auto_rag_count_of(&notes_store),
        ),
        Arc::clone(&notes_store),
    ) {
        Ok((srv, rx)) => {
            if args.open_dashboard {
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
        deasciify = controller.is_deasciify_enabled(),
        dock_visible,
        dashboard_url = dashboard_server
            .as_ref()
            .map(DashboardServer::url)
            .unwrap_or_default(),
        semantic_backend = controller.semantic_backend_label_tr(),
        semantic_mode = controller.semantic_mode().display_name_tr(),
        semantic_pause_delay_ms = controller.config().semantic_pause_delay_ms,
        semantic_ac_timeout_ms = ac_timeout_ms,
        semantic_battery_timeout_ms = battery_timeout_ms,
        gemini_model = %args.gemini_model,
        gemini_min_interval_ms = args.gemini_min_interval_ms,
        llm_preset = ?args.llm_preset,
        llm_model = %args.llm_model.as_ref().map_or_else(|| resolve_default_kumru_model_path().display().to_string(), |p| p.display().to_string()),
        llm_server = %args.llm_server.display(),
        settle_delay_ms = controller.config().settle_delay_ms,
        accept_key = active_accept_key.display_name_tr(),
        "Turkish autocomplete daemon running"
    );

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
                        ));
                        srv.open_window();
                    }
                }
                TrayCommand::TogglePause => match controller.toggle_paused() {
                    Ok(paused) => {
                        tray.update_state(paused, controller.is_deasciify_enabled());
                    }
                    Err(err) => warn!(error = %err, "Failed to toggle pause state"),
                },
                TrayCommand::ToggleDock => {
                    dock_visible = !dock_visible;
                    tray.set_dock_visible(dock_visible);
                }
                TrayCommand::ToggleDeasciify => {
                    let enabled = controller.toggle_deasciify();
                    tray.update_state(controller.is_paused(), enabled);
                }
                TrayCommand::ToggleSemantic => {
                    let enabled = controller.toggle_semantic();
                    tray.set_semantic_enabled(enabled);
                }
                TrayCommand::CycleAcceptKey => {
                    active_accept_key = active_accept_key.next();
                    controller.platform().set_accept_key(active_accept_key);
                    controller
                        .renderer_mut()
                        .set_badge_label(active_accept_key.badge_label());
                    tray.set_accept_key_label(active_accept_key.display_name_tr());
                    info!(
                        accept_key = active_accept_key.display_name_tr(),
                        badge = active_accept_key.badge_label(),
                        "Accept key shortcut cycled from system tray"
                    );
                }
                TrayCommand::ShowStatus => {
                    let summary = format!(
                        "{}\nTamamlama Tuşu: {}",
                        controller.status_summary(),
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
                        tray.update_state(controller.is_paused(), enabled);
                    }
                    DashboardCommand::SetDockVisible(visible) => {
                        dock_visible = visible;
                        tray.set_dock_visible(visible);
                    }
                    DashboardCommand::SetInlineGhost(enabled) => {
                        controller.set_inline_ghost_enabled(enabled);
                    }
                    DashboardCommand::SetSettleDelayMs(ms) => {
                        controller.set_settle_delay_ms(ms);
                    }
                    DashboardCommand::SetAcceptKey(id) => {
                        if let Some(key) = parse_accept_key_id(&id) {
                            active_accept_key = key;
                            controller.platform().set_accept_key(active_accept_key);
                            controller
                                .renderer_mut()
                                .set_badge_label(active_accept_key.badge_label());
                            tray.set_accept_key_label(active_accept_key.display_name_tr());
                        }
                    }
                    DashboardCommand::SetSemanticMode(mode_key) => {
                        if let Some(mode) = parse_semantic_mode_key(&mode_key) {
                            controller.set_semantic_mode(mode);
                            tray.set_semantic_enabled(controller.is_semantic_enabled());
                        }
                    }
                    DashboardCommand::SetAutoRag(enabled) => {
                        auto_rag_enabled = enabled;
                        info!(auto_rag_enabled, "Auto-RAG sentence capture toggled");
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
                    DashboardCommand::ExportProfile { reply } => {
                        let res = controller
                            .style()
                            .export_json()
                            .map_err(|e| format!("Stil profili dışa aktarılamadı: {e}"));
                        let _ = reply.send(res);
                    }
                }
            }
        }

        if let Some(action) = controller.platform_mut().recv_event_timeout(poll_timeout) {
            // Auto-RAG sentence capture: on sentence terminator (`.`, `!`, `?`, `\n`, `\r`),
            // capture the completed sentence only when focus is verified non-password & non-denylisted.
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
                            let src = suggestion_source_label(
                                sugg.source(),
                                controller.semantic_backend_label_tr(),
                            );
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

        if let Some(ref mut dock) = dock_window {
            dock.update(build_dock_state(
                &controller,
                dock_visible,
                active_accept_key,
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
                ));
                last_dashboard_sync = Instant::now();
            }
        }
    }

    let _ = controller.set_paused(true);
    if let Err(err) = controller.style().flush() {
        warn!(error = %err, "Failed to flush style profile on shutdown");
    }
    tray.shutdown();
    info!("Turkish autocomplete daemon stopped cleanly");
    Ok(())
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let args = CliArgs::parse();
    match run_daemon(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            error!("{}", msg);
            eprintln!("Hata: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_accept_key_defaults_to_right_and_parses_all_variants() {
        let default_args = CliArgs::try_parse_from(["tr-autocomplete-daemon"]).unwrap();
        assert_eq!(AcceptKey::from(default_args.accept_key), AcceptKey::Right);
        assert_eq!(
            SemanticMode::from(default_args.semantic),
            SemanticMode::Auto
        );
        assert_eq!(default_args.llm_preset, LlmPresetArg::Auto);
        assert_eq!(default_args.llm_model, None);
        assert_eq!(
            default_args.llm_server,
            PathBuf::from(DEFAULT_LLAMA_SERVER_PATH)
        );

        let right_args =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--accept-key", "right"]).unwrap();
        assert_eq!(AcceptKey::from(right_args.accept_key), AcceptKey::Right);

        let ctrl_space_args =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--accept-key", "ctrl-space"])
                .unwrap();
        assert_eq!(
            AcceptKey::from(ctrl_space_args.accept_key),
            AcceptKey::CtrlSpace
        );

        let tab_args =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--accept-key", "tab"]).unwrap();
        assert_eq!(AcceptKey::from(tab_args.accept_key), AcceptKey::Tab);

        let both_args =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--accept-key", "tab-or-right"])
                .unwrap();
        assert_eq!(AcceptKey::from(both_args.accept_key), AcceptKey::TabOrRight);
    }

    #[test]
    fn cli_semantic_flags_parse_auto_on_off_and_paths() {
        let on_args = CliArgs::try_parse_from([
            "tr-autocomplete-daemon",
            "--semantic",
            "on",
            "--llm-model",
            "./custom/kumru.gguf",
            "--llm-server",
            "./custom/llama-server.exe",
        ])
        .unwrap();
        assert_eq!(SemanticMode::from(on_args.semantic), SemanticMode::On);
        assert_eq!(on_args.llm_model, Some(PathBuf::from("./custom/kumru.gguf")));
        assert_eq!(
            on_args.llm_server,
            PathBuf::from("./custom/llama-server.exe")
        );

        let mini_args = CliArgs::try_parse_from([
            "tr-autocomplete-daemon",
            "--llm-preset",
            "mini-15l",
        ])
        .unwrap();
        assert_eq!(mini_args.llm_preset, LlmPresetArg::Mini15l);

        let off_args =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--semantic", "off"]).unwrap();
        assert_eq!(SemanticMode::from(off_args.semantic), SemanticMode::Off);
        assert_eq!(off_args.semantic_timeout_ms, None);

        let timeout_args = CliArgs::try_parse_from([
            "tr-autocomplete-daemon",
            "--semantic",
            "on",
            "--semantic-timeout-ms",
            "250",
        ])
        .unwrap();
        assert_eq!(timeout_args.semantic_timeout_ms, Some(250));

        let gemini_args = CliArgs::try_parse_from([
            "tr-autocomplete-daemon",
            "--semantic",
            "gemini",
            "--gemini-model",
            "gemini-3.5-flash",
            "--gemini-api-key",
            "test-key-123",
            "--gemini-min-interval-ms",
            "2000",
        ])
        .unwrap();
        assert_eq!(
            SemanticMode::from(gemini_args.semantic),
            SemanticMode::Gemini
        );
        assert_eq!(gemini_args.gemini_model, "gemini-3.5-flash");
        assert_eq!(gemini_args.gemini_api_key.as_deref(), Some("test-key-123"));
        assert_eq!(gemini_args.gemini_min_interval_ms, 2000);

        let gemini_default =
            CliArgs::try_parse_from(["tr-autocomplete-daemon", "--semantic", "gemini"]).unwrap();
        assert_eq!(gemini_default.gemini_model, DEFAULT_GEMINI_MODEL);
        assert_eq!(gemini_default.gemini_api_key, None);
        assert_eq!(
            gemini_default.gemini_min_interval_ms,
            DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS
        );
    }
}
