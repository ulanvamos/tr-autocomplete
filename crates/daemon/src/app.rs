//! Unified TR Flow desktop application & daemon runner shared by:
//! - `TRFlow.exe` (native Windows GUI binary, `#![windows_subsystem = "windows"]`, zero CMD window)
//! - `daemon.exe` (console CLI binary for developers & live logs)

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use core_types::{
    OverlayRenderer, PlatformAdapter, StyleProfileStore, Suggestion, SuggestionEngine,
    SuggestionSource,
};
use nlp_engine::TurkishNlpEngine;
use overlay_ui::{
    app_category_short_tr, Direct2DOverlayRenderer, DockEvent, DockState, FloatingDockWindow,
};
use semantic_llm::{
    BuiltinProvider, BUILTIN_RULES,
    cloud_service, CloudService, CLOUD_SERVICES, CUSTOM_SERVICE_ID,
    delete_vector_cache, prune_vector_cache, resolve_default_embedding_model_path, resolve_default_kumru_model_path, EmbeddingServerConfig,
    CloudConfig, CloudSemanticProvider, KumruConfig, KumruSemanticProvider, LlamaServerConfig,
    RagDocument, SemanticMode, TurkishRagEngine, DEFAULT_BATTERY_HARD_TIMEOUT_MS,
    DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH, DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS,
    DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT_MS, DEFAULT_KUMRU_MINI_MODEL_PATH,
    DEFAULT_KUMRU_MODEL_PATH, DEFAULT_KUMRU_WSP_V3_MODEL_PATH, DEFAULT_LLAMA_SERVER_PATH,
    DEFAULT_N_PREDICT, GPU_N_PREDICT,
};
use style_profile::LocalStyleProfile;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use win_platform::{AcceptKey, ListOpenKey, WinPlatformAdapter};

use crate::apps::{AppInfo, RecentApps};
use crate::snippets::SnippetStore;
use crate::word_memory::{self, WordMemoryFile};
use crate::config::{
    DaemonConfig, DEFAULT_GEMINI_PAUSE_DELAY_MS, DEFAULT_SEMANTIC_PAUSE_DELAY_MS,
};
use crate::controller::{ActionOutcome, DaemonController};
use crate::dashboard::{
    CloudStatus, DashboardCommand, DashboardServer, DashboardStateSnapshot, PreviewResponse,
};
use crate::metrics::SessionMetrics;
use crate::models::ModelManager;
use crate::notes::PersonalNotesStore;
use crate::runtime::runtime_uses_gpu;
use crate::secure_file::{api_key_unreadable, load_api_key, save_api_key};
use crate::settings::{
    app_data_dir, clear_active_dashboard_url, friendly_model_label, is_windows_autostart_enabled,
    resolve_app_path, resolve_llm_dir, set_windows_autostart,
    wait_for_existing_instance_dashboard, write_active_dashboard_url, SingleInstanceGuard,
    UserSettings,
};
use crate::update::{Updater, UpdateStatus};
use crate::usage::{local_day, UsageStore, UsageSummary};
use crate::tray::{enable_per_monitor_v2_dpi_awareness, TrayCommand, TrayService};

/// Default AC-power `/completion` timeout (ms) used by the daemon when `--semantic-timeout-ms` is omitted.
/// Bilge-5B needs about 120 ms for four tokens on a 6 GB laptop GPU once warm, so 150 ms left no room.
const DAEMON_DEFAULT_SEMANTIC_AC_TIMEOUT_MS: u64 = 250;

/// `/completion` timeout (ms) without a GPU. A CPU answers in about 180-210 ms, so the GPU budget
/// would throw most suggestions away.
const CPU_SEMANTIC_TIMEOUT_MS: u64 = 450;

/// How often finished downloads and newly selected models are picked up.
const MODEL_RELOAD_INTERVAL: Duration = Duration::from_secs(1);
/// Minimum typing inactivity gap before advancing the 3-session promotion counter automatically.
const IDLE_SESSION_GAP: Duration = Duration::from_secs(30 * 60);
/// Periodic interval for flushing dirty DPAPI-encrypted memory files to disk.
const MEMORY_FLUSH_INTERVAL: Duration = Duration::from_secs(60);

/// Forgets all learned words, in memory and on disk. What can be deleted is, even if a part fails.
fn reset_learned<P, E, S, R>(
    controller: &mut DaemonController<P, E, S, R>,
    word_file: &mut Option<WordMemoryFile>,
) -> Result<(), String>
where
    P: PlatformAdapter,
    E: SuggestionEngine,
    S: StyleProfileStore,
    R: OverlayRenderer,
{
    let mut errors = Vec::new();
    if let Err(err) = controller.reset_style_profile() {
        errors.push(format!("Stil profili: {err}"));
    }
    let removed = match word_file {
        Some(file) => file.delete(),
        // The built-in model is not there, but its file from before may be.
        None => WordMemoryFile::delete_at(&WordMemoryFile::default_path()),
    };
    if let Err(err) = removed {
        errors.push(format!("Kelime hafızası: {err}"));
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join("; ")) }
}

/// How long the first note of the tray is left alone. The next one takes its place.
const NEXT_START_NOTE: Duration = Duration::from_secs(30);

#[derive(Debug, PartialEq, Eq)]
enum StartText {
    Consent,
    Warning(String),
}

/// A note of the tray icon, and how long after the start it is shown.
#[derive(Debug, PartialEq, Eq)]
struct StartNote {
    after: Duration,
    text: StartText,
}

/// What the tray icon says after the start, in order.
fn start_notes(asks_for_consent: bool, warning: Option<String>) -> VecDeque<StartNote> {
    // Someone who used TR Flow without ever agreeing must not find out by chance.
    let consent = asks_for_consent.then_some(StartText::Consent);
    consent
        .into_iter()
        .chain(warning.map(StartText::Warning))
        .enumerate()
        .map(|(i, text)| StartNote { after: NEXT_START_NOTE * i as u32, text })
        .collect()
}

/// Changes the service, its model, address or key, and what `cloud` says about them.
fn set_cloud(
    args: &CliArgs,
    settings: &mut UserSettings,
    cloud: &mut CloudChoice,
    service: &str,
    model: Option<String>,
    custom_url: Option<String>,
    key: Option<&str>,
) -> Result<(), String> {
    let changed = update_cloud_settings(settings, service, model, custom_url).and_then(|s| match key {
        Some(key) => save_api_key(s.id, key),
        None => Ok(()),
    });
    // At once: the page may ask for the list of models before the event loop comes round again.
    *cloud = CloudChoice::from_settings(args, settings);
    changed
}

/// Dashboard values that do not come from the controller.
struct SnapshotExtras {
    usage: UsageSummary,
    update: UpdateStatus,
    cloud: CloudStatus,
    recent_apps: Vec<AppInfo>,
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

    /// The small model that runs inside the app.
    #[arg(long, default_value = "./artifacts/tier15/trflow-30m-q8_0.gguf")]
    pub builtin_model: PathBuf,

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

    /// Wait for this process to end before starting (used after an update).
    #[arg(long, hide = true)]
    pub after: Option<u32>,

    /// Install the package this program was started from.
    #[arg(long, hide = true)]
    pub install: bool,

    /// Write why an installation failed to this file instead of showing it; the installer does.
    #[arg(long, hide = true)]
    pub report: Option<PathBuf>,

    /// Remove the installed TR Flow.
    #[arg(long, hide = true)]
    pub uninstall: bool,

    /// Second step of `--uninstall`, started from outside the installation folder.
    #[arg(long, hide = true)]
    pub finish_uninstall: Option<u32>,

    /// Delete the user's data too, with `--finish-uninstall`.
    #[arg(long, hide = true)]
    pub with_data: bool,
}

/// Goes back to `↑` for the list of alternatives if its key was just chosen for accepting.
fn free_accept_key(platform: &WinPlatformAdapter, settings: &mut UserSettings, accept: AcceptKey) {
    if ListOpenKey::from_id(&settings.list_key).is_some_and(|k| k.clashes_with(accept)) {
        settings.list_key = ListOpenKey::Up.id();
        platform.set_list_open_key(ListOpenKey::Up);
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

/// Internal names as the user knows them.
fn shown_name(label: &str) -> &str {
    match label {
        "Tier-1" => "Hafif motor",
        "Deasciify" => "Harf düzeltme",
        other => other,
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
        SuggestionSource::Snippet => "Kısayol".to_string(),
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
        "trflow-bilge-5b-wsp-IQ4_XS-imatrix.gguf",
        "trflow-bilge-5b-wsp-Q4_K_M-imatrix.gguf",
        "trflow-bilge-5b-wsp-IQ3_M-imatrix.gguf",
        "trflow-kumru-2b-wsp-Q4_K_M-imatrix.gguf",
        "trflow-kumru-2b-wsp-IQ4_XS-imatrix.gguf",
        "trflow-kumru-mini-15l-wsp-IQ4_XS-imatrix.gguf",
        "trflow-kumru-2b-wsp-Q8_0.gguf",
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
        "trflow-bilge-mini-13l-rag-Q4_K_M.gguf",
        "trflow-bilge-mini-13l-rag-Q3_K_M.gguf",
        "trflow-bilge-mini-13l-rag-Q8_0.gguf",
        "trflow-bilge-1b-rag-Q4_K_M.gguf",
        "trflow-bilge-1b-rag-IQ4_XS.gguf",
        "trflow-bilge-1b-rag-Q3_K_M.gguf",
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

/// Key for a cloud service. The command line and `GEMINI_API_KEY` only apply to Gemini.
fn resolve_api_key(args: &CliArgs, service: &str) -> Option<String> {
    let given = || {
        args.gemini_api_key
            .clone()
            .filter(|k| !k.trim().is_empty())
            .or_else(|| std::env::var("GEMINI_API_KEY").ok())
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
    };
    if service == "gemini" {
        given().or_else(|| load_api_key(service))
    } else {
        load_api_key(service)
    }
}

/// The cloud service chosen in the settings.
struct CloudChoice {
    service: &'static CloudService,
    model: String,
    custom_url: String,
    key: Option<String>,
    key_unreadable: bool,
    /// The user has agreed to the privacy text; until then no sentence is sent anywhere.
    agreed: bool,
}

impl CloudChoice {
    fn from_settings(args: &CliArgs, settings: &UserSettings) -> Self {
        let service = cloud_service(&settings.cloud_service).unwrap_or(&CLOUD_SERVICES[0]);
        let model = settings.cloud_models.get(service.id).cloned().unwrap_or_else(|| {
            if service.id == "gemini" {
                args.gemini_model.clone()
            } else {
                service.default_model.to_string()
            }
        });
        let key = resolve_api_key(args, service.id);
        let key_unreadable = key.is_none() && api_key_unreadable(service.id);
        Self {
            service,
            model,
            custom_url: settings.cloud_custom_url.clone(),
            key,
            key_unreadable,
            agreed: settings.onboarding_dismissed,
        }
    }

    /// A server on this computer may need no key; every other service does.
    fn is_ready(&self) -> bool {
        let keyless = self.service.id == CUSTOM_SERVICE_ID
            && self.service.completion_url(&self.custom_url).starts_with("http://");
        !self.model.is_empty()
            && (self.key.is_some() || keyless)
            && self.service.check_url(&self.custom_url).is_ok()
    }

    /// Name shown for the running engine.
    fn label(&self) -> String {
        if self.service.id == CUSTOM_SERVICE_ID {
            self.model.clone()
        } else {
            self.service.name.to_string()
        }
    }

    fn status(&self) -> CloudStatus {
        CloudStatus {
            service: self.service.id.to_string(),
            model: self.model.clone(),
            custom_url: self.custom_url.clone(),
            key_set: self.key.is_some(),
            key_unreadable: self.key_unreadable,
            ready: self.is_ready(),
        }
    }

    /// Returns `None` if a key, model or address is missing, or the user has not agreed yet.
    fn provider(&self, args: &CliArgs) -> Option<Arc<CloudSemanticProvider>> {
        if !self.agreed || !self.is_ready() {
            return None;
        }
        let timeout_ms = args.semantic_timeout_ms.unwrap_or(DEFAULT_GEMINI_TIMEOUT_MS);
        Some(Arc::new(CloudSemanticProvider::new(CloudConfig {
            api: self.service.api,
            api_key: self.key.clone().unwrap_or_default(),
            model: self.model.clone(),
            base_url: self.service.completion_url(&self.custom_url),
            timeout: Duration::from_millis(timeout_ms),
            min_request_interval: Duration::from_millis(args.gemini_min_interval_ms),
            ..CloudConfig::default()
        })))
    }
}

/// Applies a dashboard change to the cloud settings; nothing is changed if it is invalid.
fn update_cloud_settings(
    settings: &mut UserSettings,
    service: &str,
    model: Option<String>,
    custom_url: Option<String>,
) -> Result<&'static CloudService, String> {
    let service = cloud_service(service).ok_or("Bilinmeyen servis")?;
    if let Some(url) = custom_url {
        let url = url.trim().to_string();
        if let Some(custom) = cloud_service(CUSTOM_SERVICE_ID).filter(|_| !url.is_empty()) {
            custom.check_url(&url)?;
        }
        settings.cloud_custom_url = url;
    }
    if let Some(model) = model {
        settings
            .cloud_models
            .insert(service.id.to_string(), model.trim().to_string());
    }
    settings.cloud_service = service.id.to_string();
    Ok(service)
}

/// Tells the tray which program its "Öneriler (…)" entry switches.
fn show_last_app(tray: &TrayService, recent: &RecentApps, settings: &UserSettings) {
    tray.set_last_app(recent.latest().map(|app| {
        let enabled = !settings.disabled_apps.contains(app);
        (AppInfo::new(app).name, enabled)
    }));
}

/// Adds a word the user typed on the page to the word memory.
fn pin_word(
    agreed: bool,
    model: Option<&BuiltinProvider>,
    file: Option<&WordMemoryFile>,
    word: &str,
) -> Result<String, String> {
    if !agreed {
        return Err("Önce gizlilik metnini onaylaman gerekiyor; o zamana kadar kelime kaydedilmez."
            .to_string());
    }
    match (model, file) {
        (Some(model), Some(file)) => file.add(model, word),
        _ => Err("Yerleşik model hazır değil.".to_string()),
    }
}

/// Switches suggestions on or off for one program and remembers it.
fn set_app_enabled<P, E, S, R>(
    controller: &mut DaemonController<P, E, S, R>,
    settings: &mut UserSettings,
    tray: &TrayService,
    recent: &RecentApps,
    app: &str,
    enabled: bool,
) where
    P: PlatformAdapter,
    E: SuggestionEngine,
    S: StyleProfileStore,
    R: OverlayRenderer,
{
    let id = AppInfo::new(app).id;
    if let Err(err) = controller.set_app_enabled(&id, enabled) {
        warn!(error = %err, "Failed to switch suggestions for a program");
    }
    if enabled {
        settings.disabled_apps.remove(&id);
    } else {
        settings.disabled_apps.insert(id);
    }
    show_last_app(tray, recent, settings);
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

/// Mode for the local provider when `selected` is chosen in the settings. With the cloud selected it
/// must stay off, even if the cloud cannot run because no key is saved.
fn local_provider_mode(selected: SemanticMode) -> SemanticMode {
    match selected {
        SemanticMode::Auto | SemanticMode::On => selected,
        SemanticMode::Off | SemanticMode::Gemini => SemanticMode::Off,
    }
}

/// Returns `true` once the file chosen in settings exists (or nothing specific was chosen).
fn selection_ready(selected: &str) -> bool {
    let raw = selected.trim();
    raw.is_empty() || Path::new(raw).is_file() || resolve_llm_dir().join(raw).is_file()
}

/// Whether the window opens at the start. Also when Windows starts TR Flow minimized, as long as the
/// user has not `agreed`: the window asks for it, and a notification alone may never be seen.
fn opens_at_start(gui_mode: bool, args: &CliArgs, agreed: bool) -> bool {
    (gui_mode && (!args.minimized || !agreed)) || args.open_dashboard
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
    // Local AI is off for new users; whoever already has a model keeps using it.
    if !settings_path.is_file() && resolve_best_local_llm(&args, &user_settings).is_file() {
        user_settings.semantic_mode = "auto".to_string();
    }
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
        .or_else(|| AcceptKey::from_id(&user_settings.accept_key))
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
    let list_key = ListOpenKey::from_id(&user_settings.list_key)
        .filter(|k| !k.clashes_with(active_accept_key))
        .unwrap_or_default();
    user_settings.list_key = list_key.id();
    platform.set_list_open_key(list_key);
    let tab_swallow_flag = platform.tab_swallow_flag();
    let list_keys_flag = platform.list_keys_flag();

    let mut renderer = Direct2DOverlayRenderer::new()
        .map_err(|e| format!("Direct2D overlay başlatılamadı: {e}"))?;
    renderer.set_badge_label(&active_accept_key.badge_label());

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
        show_alternatives: user_settings.show_alternatives,
        semantic_mode,
        semantic_pause_delay_ms,
        ..DaemonConfig::default()
    };
    for app in &user_settings.disabled_apps {
        config.set_process_enabled(app, false);
    }

    let snippet_store = SnippetStore::open(SnippetStore::default_path());
    let mut controller = DaemonController::new(platform, engine, style, renderer, config.clone())
        .with_tab_swallow_flag(tab_swallow_flag)
        .with_list_keys_flag(list_keys_flag)
        .with_style_aware_suggester(|eng, state, app, deasciify, style, limit| {
            eng.suggest_candidates_with_style(state, app, deasciify, Some(style), limit)
        })
        .with_next_words(|eng, state, app, style, limit| {
            eng.predict_next_word_top_k(state, app, Some(style), limit)
        })
        .with_word_ends(|eng, state, app, deasciify, style, limit| {
            eng.word_ends_top_k(state, app, deasciify, Some(style), limit)
        })
        .with_render_mode_decider(overlay_ui::decide_render_mode)
        .with_snippets(snippet_store.shared());
    let snippet_store = Arc::new(Mutex::new(snippet_store));
    if !user_settings.onboarding_dismissed {
        info!("The user has not agreed to the privacy text yet; nothing typed is remembered");
        controller
            .set_remembering(false)
            .map_err(|e| format!("Hafıza kapatılamadı: {e}"))?;
    }
    let builtin_path = resolve_cli_path(&args.builtin_model);
    let mut word_file: Option<WordMemoryFile> = None;
    let builtin = match BuiltinProvider::open(&builtin_path, BUILTIN_RULES) {
        Ok(model) => {
            word_file = Some(WordMemoryFile::open(WordMemoryFile::default_path(), &model));
            Some(Arc::new(model))
        }
        Err(err) => {
            warn!(error = %err, "The built-in model is not available; using the dictionary alone");
            None
        }
    };
    if let Some(model) = &builtin {
        controller = controller.with_builtin_model(Arc::clone(model));
    }

    let llm_server_path = resolve_cli_path(&args.llm_server);
    let mut resolved_llm_model = resolve_best_local_llm(&args, &user_settings);
    let mut resolved_embedding_model = resolve_best_embedding_model(&args, &user_settings);

    let mut cloud = CloudChoice::from_settings(&args, &user_settings);
    let mut active_model_display = if semantic_mode == SemanticMode::Gemini {
        cloud.label()
    } else if semantic_mode == SemanticMode::Off || !resolved_llm_model.is_file() {
        "Tier-1".to_string()
    } else {
        friendly_model_label(&resolved_llm_model)
    };

    let (ac_timeout_ms, battery_timeout_ms) = if semantic_mode == SemanticMode::Gemini {
        let gemini_timeout_ms = args.semantic_timeout_ms.unwrap_or(DEFAULT_GEMINI_TIMEOUT_MS);
        if let Some(provider) = cloud.provider(&args) {
            controller = controller.with_cloud_provider(provider);
        } else {
            warn!("Cloud mode selected without a key or model; using Tier-1");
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
        &active_accept_key.display_name_tr(),
    )
    .map_err(|e| format!("Sistem tepsisi başlatılamadı: {e}"))?;
    tray.set_semantic_backend_label(shown_name(&active_model_display));
    tray.set_semantic_enabled(controller.is_semantic_enabled());
    tray.set_dock_visible(dock_visible);

    let notes_store = Arc::new(Mutex::new(PersonalNotesStore::open(
        PersonalNotesStore::default_path(),
    )));
    if let Some(ids) = notes_store.lock().ok().and_then(|s| s.known_ids()) {
        prune_vector_cache(&EmbeddingServerConfig::default().vector_cache_path, &ids);
    }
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
    let share_notes = |store: &Arc<Mutex<PersonalNotesStore>>| {
        if let Some(model) = builtin.as_ref().filter(|_| !args.no_rag) {
            let notes = collect_rag_docs(store);
            model.set_notes(notes.into_iter().map(|n| (n.id, n.title, n.content)).collect());
        }
    };
    share_notes(&notes_store);
    let attach_notes = |provider: &KumruSemanticProvider, rag: &Option<Arc<TurkishRagEngine>>| {
        if let Some(model) = builtin.as_ref().filter(|_| !args.no_rag) {
            provider.set_note_search(model.note_search());
        }
        if let Some(rag) = rag {
            provider.set_rag_engine(Arc::clone(rag));
        }
    };
    if let Some(kumru) = controller.kumru_provider() {
        attach_notes(kumru, &rag_engine);
    }

    let model_manager = Arc::new(ModelManager::new(
        resolve_llm_dir(),
        llm_server_path.clone(),
        &resolved_llm_model,
        &resolved_embedding_model,
    ));

    // The engine is only downloaded together with a model or on request, never at startup.
    let mut reload_pending = !model_manager.runtime().is_present();
    let mut last_reload_check = Instant::now();

    let mut usage = UsageStore::open(UsageStore::default_path());
    if !user_settings.onboarding_dismissed {
        usage.hold();
    }
    let updater = Updater::start();
    crate::install::remember_app_dir();
    #[cfg(windows)]
    crate::install::refresh_registration();
    let snapshot_extras = |usage: &UsageStore, cloud: &CloudChoice, apps: &RecentApps| SnapshotExtras {
        usage: usage.summary(local_day()),
        update: updater.status(),
        cloud: cloud.status(),
        recent_apps: apps.list(),
    };
    let mut recent_apps = RecentApps::default();

    let format_rag_status = |rag_opt: &Option<Arc<TurkishRagEngine>>| -> String {
        match rag_opt {
            None if builtin.is_some() => "Şimdilik hafif motor bakıyor.".to_string(),
            None => "Hafıza modeli kurulu değil.".to_string(),
            Some(rag) => {
                let st = rag.status();
                if st.healthy {
                    format!(
                        "{} çalışıyor, {}/{} not hazır",
                        st.model_label, st.indexed_count, st.total_count
                    )
                } else if st.total_count == 0 {
                    format!("{} hazır, ilk notunu ekle", st.model_label)
                } else {
                    format!(
                        "{} başlatılıyor, {}/{} not hazır",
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
            ai_backend_label: Some(model_lbl).filter(|l| *l != "Tier-1").unwrap_or_default().to_string(),
            ai_active: ctrl.is_semantic_enabled(),
            app_category: ctrl.focus_state().app_category,
            accept_badge: key.badge_label(),
            active_suggestion_text: active_sugg.map(|s| s.display_text().to_string()),
            suggestion_source_label: active_sugg
                .map(|s| suggestion_source_label(s.source(), model_lbl))
                .filter(|l| l != "Tier-1")
                .map(|l| shown_name(&l).to_string()),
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
            accept_key_id: key.id(),
            accept_key_label: key.display_name_tr(),
            accept_badge: key.badge_label(),
            // While a key or model is missing the light engine runs, but the choice stays visible.
            semantic_mode_key: if settings.semantic_mode == "gemini" && !extras.cloud.ready {
                "gemini"
            } else {
                semantic_mode_key(ctrl.semantic_mode())
            }
            .to_string(),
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
            show_alternatives: ctrl.config().show_alternatives,
            list_key_id: settings.list_key.clone(),
            list_key_badge: ListOpenKey::from_id(&settings.list_key).unwrap_or_default().badge_label(),
            usage: extras.usage.clone(),
            update: extras.update.clone(),
            cloud: extras.cloud.clone(),
            recent_apps: extras.recent_apps.clone(),
            disabled_apps: settings.disabled_apps.iter().map(|a| AppInfo::new(a)).collect(),
        }
    };

    let mut dock_window = match FloatingDockWindow::spawn(build_dock_state(
        &controller,
        dock_visible,
        active_accept_key,
        &active_model_display,
    ), user_settings.dock_place) {
        Ok(dock) => Some(dock),
        Err(err) => {
            warn!(error = %err, "Floating dock capsule failed to initialize; continuing without dock");
            None
        }
    };

    let should_open_dashboard = opens_at_start(gui_mode, &args, user_settings.onboarding_dismissed);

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
            &snapshot_extras(&usage, &cloud, &recent_apps),
        ),
        Arc::clone(&notes_store),
        Arc::clone(&snippet_store),
        Some(Arc::clone(&model_manager)),
    ) {
        Ok((srv, rx)) => {
            write_active_dashboard_url(&srv.url());
            let url = srv.url();
            crate::panel_window::listen_for_open_requests(move || {
                crate::dashboard::open_dashboard_window(&url);
            });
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

    let asks_for_consent =
        !user_settings.onboarding_dismissed && (args.minimized || !should_open_dashboard);
    let mut start_notes = start_notes(asks_for_consent, controller.check_startup_warnings());
    let started_at = Instant::now();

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

    let active_poll_timeout = Duration::from_millis(15);
    let idle_poll_timeout = Duration::from_millis(120);
    let mut last_dashboard_sync = Instant::now();
    let mut last_usage_day_check = Instant::now();
    let mut last_activity_at = Instant::now();
    let mut last_memory_flush = Instant::now();
    let mut last_metrics_sig = (0u64, 0u64, 0u64, 0u64);

    let mut restart: Option<PathBuf> = None;
    #[cfg(windows)]
    let quit_requested = crate::install::listen_for_quit();

    'event_loop: loop {
        let mut ui_dirty = false;
        let mut cloud_changed = false;

        #[cfg(windows)]
        if quit_requested.load(std::sync::atomic::Ordering::Acquire) {
            info!("Exit requested by an installation");
            break 'event_loop;
        }
        if let Some(exe) = updater.take_ready() {
            restart = Some(exe);
            break 'event_loop;
        }

        while start_notes.front().is_some_and(|note| started_at.elapsed() >= note.after) {
            match start_notes.pop_front().map(|note| note.text) {
                Some(StartText::Consent) => tray.show_note(
                    "TR Flow onayını bekliyor",
                    "Öneriler çalışıyor ama yazdıkların hatırlanmıyor. Onay ekranını açmak için bu simgeye tıkla.",
                ),
                Some(StartText::Warning(text)) => {
                    tray.show_warning_balloon("Windows Metin Önerileri Uyarısı", &text);
                }
                None => {}
            }
        }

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
                            &snapshot_extras(&usage, &cloud, &recent_apps),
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
                    user_settings.accept_key = active_accept_key.id();
                    free_accept_key(controller.platform(), &mut user_settings, active_accept_key);
                    persist_settings(&user_settings);
                    controller.platform().set_accept_key(active_accept_key);
                    controller
                        .renderer_mut()
                        .set_badge_label(&active_accept_key.badge_label());
                    tray.set_accept_key_label(&active_accept_key.display_name_tr());
                }
                TrayCommand::ToggleLastApp => {
                    if let Some(app) = recent_apps.latest().map(ToOwned::to_owned) {
                        let enabled = user_settings.disabled_apps.contains(&app);
                        set_app_enabled(&mut controller, &mut user_settings, &tray, &recent_apps, &app, enabled);
                        persist_settings(&user_settings);
                    }
                }
                TrayCommand::ShowStatus => {
                    let summary = format!(
                        "{}\nAktif Model: {}\nTamamlama Tuşu: {}",
                        controller.status_summary(),
                        shown_name(&active_model_display),
                        active_accept_key.display_name_tr()
                    );
                    tray.show_status_dialog(&summary);
                }
                TrayCommand::ResetProfile => {
                    if let Err(err) = reset_learned(&mut controller, &mut word_file) {
                        warn!(error = %err, "Failed to reset what was learned");
                        tray.show_note("Yazma stili tam silinemedi", &err);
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
                    DashboardCommand::SetShowAlternatives(enabled) => {
                        controller.set_show_alternatives(enabled);
                        user_settings.show_alternatives = enabled;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetListKey(id) => {
                        if let Some(key) =
                            ListOpenKey::from_id(&id).filter(|k| !k.clashes_with(active_accept_key))
                        {
                            user_settings.list_key = key.id();
                            persist_settings(&user_settings);
                            controller.platform().set_list_open_key(key);
                        }
                    }
                    DashboardCommand::SetSettleDelayMs(ms) => {
                        controller.set_settle_delay_ms(ms);
                        user_settings.settle_delay_ms = ms;
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::SetAcceptKey(id) => {
                        if let Some(key) = AcceptKey::from_id(&id) {
                            active_accept_key = key;
                            user_settings.accept_key = key.id();
                            free_accept_key(controller.platform(), &mut user_settings, key);
                            persist_settings(&user_settings);
                            controller.platform().set_accept_key(active_accept_key);
                            controller
                                .renderer_mut()
                                .set_badge_label(&active_accept_key.badge_label());
                            tray.set_accept_key_label(&active_accept_key.display_name_tr());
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
                                    if let Some(provider) = cloud.provider(&args) {
                                        controller = controller.with_cloud_provider(provider);
                                        active_model_display = cloud.label();
                                    } else {
                                        active_model_display = "Tier-1".to_string();
                                    }
                                }
                                SemanticMode::Auto | SemanticMode::On => {
                                    if resolved_llm_model.is_file() && !llm_server_path.is_file() {
                                        // Starts by itself once the user has installed the engine.
                                        reload_pending = true;
                                    }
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
                                            attach_notes(&provider, &rag_engine);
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
                            tray.set_semantic_backend_label(shown_name(&active_model_display));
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
                    DashboardCommand::InstallUpdate { reply } => {
                        let _ = reply.send(updater.install());
                    }
                    DashboardCommand::SetAppEnabled { app, enabled } => {
                        set_app_enabled(&mut controller, &mut user_settings, &tray, &recent_apps, &app, enabled);
                        persist_settings(&user_settings);
                    }
                    DashboardCommand::DismissOnboarding => {
                        user_settings.onboarding_dismissed = true;
                        persist_settings(&user_settings);
                        if let Err(err) = controller.set_remembering(true) {
                            warn!(error = %err, "Could not hide the suggestion");
                        }
                        usage.resume(&mut metrics);
                        cloud_changed = true;
                    }
                    DashboardCommand::SelectLlmModel(filename) => {
                        user_settings.selected_llm_file = filename;
                        // Picking a model is asking for it to be used.
                        if user_settings.semantic_mode == "off" {
                            user_settings.semantic_mode = "auto".to_string();
                        }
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
                    DashboardCommand::ResetProfile { reply } => {
                        let result = reset_learned(&mut controller, &mut word_file);
                        if let Err(ref err) = result {
                            warn!(error = %err, "Failed to reset what was learned");
                        }
                        let _ = reply.send(result);
                    }
                    DashboardCommand::NotesUpdated => {
                        if let Some(ref rag) = rag_engine {
                            rag.sync_documents(collect_rag_docs(&notes_store));
                        }
                        share_notes(&notes_store);
                    }
                    DashboardCommand::SetCloud {
                        service,
                        model,
                        custom_url,
                        key,
                        reply,
                    } => {
                        let changed = set_cloud(
                            &args,
                            &mut user_settings,
                            &mut cloud,
                            &service,
                            model,
                            custom_url,
                            key.as_ref().map(|key| key.0.as_str()),
                        );
                        persist_settings(&user_settings);
                        cloud_changed = true;
                        let _ = reply.send(changed);
                    }
                    DashboardCommand::ListCloudModels { reply } => {
                        let (service, url) = (cloud.service, cloud.custom_url.clone());
                        let key = cloud.key.clone().unwrap_or_default();
                        // Takes up to a few seconds; typing must not wait for it.
                        std::thread::spawn(move || {
                            let _ = reply.send(service.list_models(&url, &key));
                        });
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
                                let tier15_mem = controller
                                    .builtin_provider()
                                    .map(|b| word_memory::export(b));
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "stil_profili": style,
                                    "tier15_kelime_hafizasi": tier15_mem,
                                    "notlar_ve_yakalanan_cumleler": notes,
                                    "kisayollar": snippet_store.lock().map(|s| s.list()).unwrap_or_default(),
                                    "kullanim_istatistikleri": usage.export(),
                                    "ayarlar": &user_settings,
                                }))
                                .map_err(|e| format!("Veriler dışa aktarılamadı: {e}"))
                            });
                        let _ = reply.send(res);
                    }
                    DashboardCommand::GetWordMemory { reply } => {
                        let res = controller
                            .style()
                            .export_json()
                            .map_err(|e| format!("Stil profili okunamadı: {e}"))
                            .and_then(|style_json| {
                                let style: serde_json::Value = serde_json::from_str(&style_json)
                                    .map_err(|e| format!("Stil profili çözülemedi: {e}"))?;
                                let tier15_active = controller.builtin_provider().is_some();
                                let tier15 = controller
                                    .builtin_provider()
                                    .map(|b| b.memory_snapshot())
                                    .unwrap_or_default();
                                serde_json::to_string(&serde_json::json!({
                                    "tier15_active": tier15_active,
                                    "tier15": tier15,
                                    "problem": word_file.as_ref().and_then(WordMemoryFile::problem),
                                    "style": style,
                                }))
                                .map_err(|e| format!("Kelime hafızası hazırlanamadı: {e}"))
                            });
                        let _ = reply.send(res);
                    }
                    DashboardCommand::PinWord { word, reply } => {
                        let res = pin_word(
                            user_settings.onboarding_dismissed,
                            controller.builtin_provider().map(Arc::as_ref),
                            word_file.as_ref(),
                            &word,
                        );
                        let _ = reply.send(res);
                    }
                    DashboardCommand::ForgetWord { word, reply } => {
                        let removed = controller.forget_word(&word);
                        let mut err_msg: Option<String> = None;
                        if let Err(e) = controller.style().flush_if_dirty() {
                            err_msg = Some(format!("Stil profili güncellenemedi: {e}"));
                        }
                        if let (Some(model), Some(file)) =
                            (controller.builtin_provider(), &word_file)
                        {
                            if let Err(e) = file.save_forgotten(model) {
                                err_msg = Some(e);
                            }
                        }
                        let _ = reply.send(match err_msg {
                            Some(e) => Err(e),
                            None => Ok(removed),
                        });
                    }
                    DashboardCommand::ResetAllData { reply } => {
                        let mut errors: Vec<String> = Vec::new();
                        if let Err(e) = reset_learned(&mut controller, &mut word_file) {
                            errors.push(e);
                        }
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
                        let cleared = snippet_store
                            .lock()
                            .map_err(|_| "Kısayol deposu kilitlenemedi".to_string())
                            .and_then(|mut s| s.clear_all());
                        if let Err(e) = cleared {
                            errors.push(e);
                        }
                        // Notes that could not be deleted are still there.
                        if let Some(ref rag) = rag_engine {
                            rag.sync_documents(collect_rag_docs(&notes_store));
                        }
                        // The built-in model keeps a copy of its own.
                        share_notes(&notes_store);
                        if let Err(e) = delete_vector_cache() {
                            errors.push(format!("Vektör önbelleği: {e}"));
                        }
                        if let Err(e) = usage.clear(&mut metrics) {
                            errors.push(e);
                        }
                        for service in CLOUD_SERVICES {
                            if let Err(e) = save_api_key(service.id, "") {
                                errors.push(e);
                            }
                        }
                        cloud = CloudChoice::from_settings(&args, &user_settings);
                        if !cloud.is_ready() && controller.cloud_provider().is_some() {
                            controller.set_semantic_mode(SemanticMode::Off);
                            active_model_display = "Tier-1".to_string();
                            tray.set_semantic_backend_label(shown_name(&active_model_display));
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

        if cloud_changed {
            cloud = CloudChoice::from_settings(&args, &user_settings);
            if user_settings.semantic_mode == "gemini" {
                // Always rebuilt, so a changed or deleted key is never reused.
                controller.set_semantic_mode(SemanticMode::Off);
                if let Some(provider) = cloud.provider(&args) {
                    controller = controller.with_cloud_provider(provider);
                    active_model_display = cloud.label();
                } else {
                    active_model_display = "Tier-1".to_string();
                }
                tray.set_semantic_backend_label(shown_name(&active_model_display));
                tray.set_semantic_enabled(controller.is_semantic_enabled());
            }
        }

        let poll_timeout = if controller.active_suggestion().is_some()
            || reload_pending
            || last_activity_at.elapsed() < Duration::from_secs(2)
        {
            active_poll_timeout
        } else {
            idle_poll_timeout
        };
        if let Some(action) = controller.platform_mut().recv_event_timeout(poll_timeout) {
            if last_activity_at.elapsed() >= IDLE_SESSION_GAP {
                controller.start_new_session();
            }
            last_activity_at = Instant::now();
            // Read before the key is handled: Enter may move the focus and empty the buffer.
            let sentence = auto_rag_enabled
                .then(|| controller.finished_sentence(&action))
                .flatten();

            let started = Instant::now();
            let handled = controller.handle_action(action);
            if let Some((app, sentence)) = sentence {
                let added = notes_store
                    .lock()
                    .ok()
                    .and_then(|mut s| s.add_auto_sentence(app_category_short_tr(app), &sentence).ok())
                    .flatten()
                    .is_some();
                if added {
                    if let Some(ref rag) = rag_engine {
                        rag.sync_documents(collect_rag_docs(&notes_store));
                    }
                    share_notes(&notes_store);
                    ui_dirty = true;
                }
            }
            if recent_apps.note(&controller.focus_state().process_name) {
                show_last_app(&tray, &recent_apps, &user_settings);
            }
            match handled {
                Ok(outcome) => {
                    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                    match outcome {
                        ActionOutcome::SuggestionShown(_) => {
                            metrics.record_shown(elapsed_ms);
                            ui_dirty = true;
                        }
                        ActionOutcome::Accepted(ref sugg) => {
                            let snippet = sugg.source() == SuggestionSource::Snippet;
                            let saved = match sugg {
                                Suggestion::ReplaceCurrentWord {
                                    replacement,
                                    backspaces,
                                    ..
                                } if snippet => {
                                    replacement.chars().count().saturating_sub(*backspaces)
                                }
                                _ => sugg.display_text().chars().count(),
                            };
                            // Shortcuts often hold an address or a number; they are counted, not listed.
                            let listed = !snippet && user_settings.onboarding_dismissed;
                            let shown = if listed { sugg.display_text() } else { "" };
                            if controller.active_suggestion().is_some() {
                                metrics.record_shown_async();
                            }
                            let src =
                                suggestion_source_label(sugg.source(), &active_model_display);
                            let cat = app_category_short_tr(controller.focus_state().app_category);
                            metrics.record_accepted(shown, &src, cat, saved);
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
                        | ActionOutcome::SelectionMoved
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

        let metrics_sig = (
            metrics.suggestions_shown,
            metrics.accepted_count,
            metrics.undone_count,
            metrics.keystrokes_saved,
        );
        if metrics_sig != last_metrics_sig
            || last_usage_day_check.elapsed() >= Duration::from_secs(5)
        {
            last_metrics_sig = metrics_sig;
            last_usage_day_check = Instant::now();
            usage.absorb(&metrics, local_day());
        }
        usage.save_if_due();

        if last_memory_flush.elapsed() >= MEMORY_FLUSH_INTERVAL {
            last_memory_flush = Instant::now();
            if let Err(err) = controller.style().flush_in_background() {
                warn!(error = %err, "Failed periodic flush of style profile");
            }
            if let (Some(model), Some(file)) = (controller.builtin_provider(), &word_file) {
                if let Err(err) = file.save_in_background(model) {
                    warn!(error = %err, "Failed periodic flush of Tier-1.5 word memory");
                }
            }
        }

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
                    attach_notes(&provider, &rag_engine);
                    controller = controller.with_kumru_provider(provider);
                    if local_ready {
                        active_model_display = friendly_model_label(&resolved_llm_model);
                    } else if provider_mode != SemanticMode::Off {
                        active_model_display = "Tier-1".to_string();
                    }
                    tray.set_semantic_backend_label(shown_name(&active_model_display));
                    tray.set_semantic_enabled(controller.is_semantic_enabled());
                    info!(model = %resolved_llm_model.display(), "Local model activated without restart");
                }
                model_manager.mark_reloaded(&resolved_llm_model, &resolved_embedding_model);
            }
        }

        if let Some(ref mut dock) = dock_window {
            for event in dock.events() {
                match event {
                    DockEvent::Moved(place) => user_settings.dock_place = place,
                    DockEvent::Closed => {
                        dock_visible = false;
                        user_settings.dock_visible = false;
                        tray.set_dock_visible(false);
                        tray.show_note(
                            "Durum kapsülü gizlendi",
                            "Geri getirmek için bu simgeye sağ tıklayıp Durum Kapsülü'nü seç ya da Ayarlar'dan aç.",
                        );
                        ui_dirty = true;
                    }
                }
                persist_settings(&user_settings);
            }
            // On every pass: a suggestion that is gone is not an event, and an unchanged state costs
            // only the comparison.
            dock.update(build_dock_state(
                &controller,
                dock_visible,
                active_accept_key,
                &active_model_display,
            ));
        }

        if let Some(ref srv) = dashboard_server {
            let periodic_refresh = srv.has_recent_client(now_ms, 5_000)
                && last_dashboard_sync.elapsed() >= Duration::from_millis(300);
            if ui_dirty || periodic_refresh {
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
                    &snapshot_extras(&usage, &cloud, &recent_apps),
                ));
                last_dashboard_sync = Instant::now();
            }
        }
    }

    usage.absorb(&metrics, local_day());
    usage.flush();
    clear_active_dashboard_url();
    let _ = controller.set_paused(true);
    if let Err(err) = controller.style().flush_if_dirty() {
        warn!(error = %err, "Failed to flush style profile on shutdown");
    }
    if let (Some(model), Some(file)) = (controller.builtin_provider(), &word_file) {
        if let Err(err) = file.save(model) {
            warn!(error = %err, "Failed to flush Tier-1.5 word memory on shutdown");
        }
    }
    tray.shutdown();
    if let Some(exe) = restart {
        let started = std::process::Command::new(&exe)
            .args(["--open-dashboard", "--after", &std::process::id().to_string()])
            .spawn();
        if let Err(err) = started {
            return Err(format!("TR Flow güncellendi ama açılamadı: {err}"));
        }
    }
    info!("TR Flow stopped cleanly");
    Ok(())
}

/// Entrypoint invoked by both `daemon.exe` (`gui_mode = false`) and `TRFlow.exe` (`gui_mode = true`).
pub fn run_app(gui_mode: bool) -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    let args = CliArgs::parse();
    #[cfg(windows)]
    {
        let setup = if args.install {
            Some(crate::install::install())
        } else if args.uninstall {
            Some(crate::install::uninstall())
        } else {
            args.finish_uninstall
                .map(|parent| crate::install::finish_uninstall(parent, args.with_data))
        };
        if let Some(result) = setup {
            return match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(msg) => {
                    let told = args.report.is_some_and(|f| std::fs::write(f, &msg).is_ok());
                    if !told {
                        crate::install::show_error(&msg);
                    }
                    ExitCode::FAILURE
                }
            };
        }
        if let Some(pid) = args.after {
            crate::install::wait_for_exit(pid);
        }
    }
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
    fn no_word_is_added_before_the_user_agrees() {
        let err = pin_word(false, None, None, "zorbukale").unwrap_err();
        assert!(err.contains("onay"), "{err}");
        let err = pin_word(true, None, None, "zorbukale").unwrap_err();
        assert_eq!(err, "Yerleşik model hazır değil.");
    }

    #[test]
    fn the_question_for_consent_does_not_swallow_the_warning() {
        let texts = |consent, warning: Option<&str>| -> Vec<StartText> {
            start_notes(consent, warning.map(Into::into)).into_iter().map(|n| n.text).collect()
        };
        let warning = || StartText::Warning("uyarı".into());
        assert_eq!(texts(false, None), []);
        assert_eq!(texts(false, Some("uyarı")), [warning()]);
        assert_eq!(texts(true, None), [StartText::Consent]);
        assert_eq!(texts(true, Some("uyarı")), [StartText::Consent, warning()]);

        // The first at once, the second only when the first has had its time.
        let after: Vec<_> = start_notes(true, Some("uyarı".into())).iter().map(|n| n.after).collect();
        assert_eq!(after, [Duration::ZERO, NEXT_START_NOTE]);
    }

    #[test]
    fn a_changed_service_is_the_one_asked_for_its_models_right_away() {
        // With the key given like this, none is read from the disk.
        let args = CliArgs::try_parse_from(["TRFlow", "--gemini-api-key", "deneme"]).unwrap();
        let mut settings = UserSettings::default();
        let mut cloud = CloudChoice {
            service: cloud_service(CUSTOM_SERVICE_ID).unwrap(),
            model: "eski".into(),
            custom_url: "http://localhost:1/v1".into(),
            key: Some("eski".into()),
            key_unreadable: false,
            agreed: true,
        };
        let url = "http://localhost:2/v1";
        set_cloud(&args, &mut settings, &mut cloud, "gemini", Some("yeni".into()), Some(url.into()), None)
            .unwrap();
        assert_eq!((cloud.service.id, cloud.model.as_str()), ("gemini", "yeni"));
        assert_eq!((cloud.custom_url.as_str(), cloud.key.as_deref()), (url, Some("deneme")));
    }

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
    fn cloud_settings_change_only_when_valid_and_keep_a_model_per_service() {
        let mut s = UserSettings::default();
        assert!(update_cloud_settings(&mut s, "yok", None, None).is_err());
        let bad = Some("http://ornek.com/v1".to_string());
        assert!(update_cloud_settings(&mut s, CUSTOM_SERVICE_ID, None, bad.clone()).is_err());
        assert!(update_cloud_settings(&mut s, "openai", None, bad).is_err());
        assert_eq!(s, UserSettings::default());

        update_cloud_settings(&mut s, "openai", Some(" m1 ".into()), None).unwrap();
        update_cloud_settings(&mut s, "groq", Some("m2".into()), None).unwrap();
        assert_eq!(s.cloud_service, "groq");
        assert_eq!(s.cloud_models["openai"], "m1");
    }

    #[test]
    fn only_a_server_on_this_computer_works_without_a_key() {
        let choice = |id, url: &str, key: Option<&str>| CloudChoice {
            service: cloud_service(id).unwrap(),
            model: "m".into(),
            custom_url: url.into(),
            key: key.map(ToOwned::to_owned),
            key_unreadable: false,
            agreed: true,
        };
        assert!(choice(CUSTOM_SERVICE_ID, "http://localhost:11434/v1", None).is_ready());
        assert!(!choice(CUSTOM_SERVICE_ID, "https://ornek.com/v1", None).is_ready());
        assert!(choice(CUSTOM_SERVICE_ID, "https://ornek.com/v1", Some("k")).is_ready());
        assert!(!choice("openai", "", None).is_ready());
        assert!(choice("openai", "", Some("k")).is_ready());
    }

    #[test]
    fn the_window_opens_minimized_only_for_those_who_agreed() {
        let args = |list: &[&str]| CliArgs::try_parse_from(["TRFlow"].iter().chain(list)).unwrap();
        let (plain, minimized) = (args(&[]), args(&["--minimized"]));
        assert!(!opens_at_start(true, &minimized, true));
        assert!(opens_at_start(true, &minimized, false), "the question would go unseen");
        assert!(opens_at_start(true, &plain, true) && opens_at_start(true, &plain, false));
        // The command line program has no window of its own accord.
        assert!(!opens_at_start(false, &plain, false));
        assert!(opens_at_start(false, &args(&["--open-dashboard"]), true));
    }

    #[test]
    fn no_sentence_leaves_the_computer_before_the_user_agreed() {
        let args = CliArgs::try_parse_from(["TRFlow", "--gemini-api-key", "k"]).unwrap();
        let mut settings = UserSettings { semantic_mode: "gemini".into(), ..Default::default() };
        let choice = CloudChoice::from_settings(&args, &settings);
        assert!(choice.is_ready(), "the choice itself is kept and shown");
        assert!(choice.provider(&args).is_none());
        settings.onboarding_dismissed = true;
        assert!(CloudChoice::from_settings(&args, &settings).provider(&args).is_some());
    }

    #[test]
    fn local_provider_stays_off_while_the_cloud_is_selected() {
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
