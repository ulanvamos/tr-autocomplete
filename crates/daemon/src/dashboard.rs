//! Zero-dependency local HTTP server (`127.0.0.1`) serving the Wispr Flow-style
//! desktop management dashboard and JSON control API.
//!
//! Opens as a clean frameless desktop app window via `msedge.exe --app=...` (or Chrome
//! fallback), consuming 0 MB of browser RAM when closed.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::hardware::scan_system_and_recommend;
use crate::metrics::MetricsSnapshot;
use crate::models::{pick_local_gguf_dialog, ModelCatalogSpec, ModelManager, ModelRole};
use crate::notes::PersonalNotesStore;
use crate::update::UpdateStatus;
use crate::apps::AppInfo;
use crate::snippets::SnippetStore;
use crate::usage::UsageSummary;
use semantic_llm::CLOUD_SERVICES;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const FAVICON_PNG_256: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/trflow_brand_256.png"));
const FAVICON_PNG_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/trflow_tray.png"));
const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect x="3" y="3" width="58" height="58" rx="14" fill="#17211b"/><rect x="17" y="16" width="8.5" height="32" rx="2" fill="#fff"/><rect x="17" y="16" width="31" height="8" rx="2" fill="#fff"/><rect x="29.5" y="29" width="15.5" height="6.8" rx="2" fill="#b9ee1f"/><circle cx="43.5" cy="43.5" r="5.2" fill="#b9ee1f"/></svg>"##;
const MAX_BODY_BYTES: usize = 256 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const SESSION_TOKEN_PLACEHOLDER: &str = "__TRFLOW_TOKEN__";

/// Generates a 32-hex-character per-session CSRF/auth token using OS-seeded `RandomState`
/// mixed with process ID, wall-clock nanoseconds, and a monotonic counter.
fn generate_session_token() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();

    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(seq);
    h1.write_u128(nanos);
    h1.write_u32(pid);
    let lo = h1.finish();

    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(lo ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h2.write_u128(nanos.rotate_left(17));
    h2.write_u32(pid);
    let hi = h2.finish();

    format!("{hi:016x}{lo:016x}")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Live daemon state snapshot rendered by the dashboard UI (`GET /api/state`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DashboardStateSnapshot {
    pub paused: bool,
    pub deasciify_enabled: bool,
    pub dock_visible: bool,
    pub inline_ghost_enabled: bool,
    pub settle_delay_ms: u64,
    pub accept_key_id: String,
    pub accept_key_label: String,
    pub accept_badge: String,
    pub semantic_mode_key: String,
    pub semantic_mode_label: String,
    pub semantic_backend_label: String,
    pub active_app_category: String,
    pub active_process: String,
    pub rag_status: String,
    pub auto_rag_enabled: bool,
    pub auto_rag_count: usize,
    pub launch_at_startup: bool,
    pub onboarding_dismissed: bool,
    pub active_model_name: String,
    pub metrics: MetricsSnapshot,
    pub chain_suggestions: bool,
    pub show_alternatives: bool,
    pub list_key_id: String,
    pub list_key_badge: String,
    pub usage: UsageSummary,
    pub update: UpdateStatus,
    pub cloud: CloudStatus,
    /// Programs TR Flow was used in lately.
    pub recent_apps: Vec<AppInfo>,
    /// Programs the user switched TR Flow off for.
    pub disabled_apps: Vec<AppInfo>,
}

/// The user's own cloud API as chosen in the settings (never contains a key).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloudStatus {
    pub service: String,
    pub model: String,
    pub custom_url: String,
    pub key_set: bool,
    /// A key is saved but cannot be decrypted.
    pub key_unreadable: bool,
    /// Everything needed to send requests is there.
    pub ready: bool,
}

impl Default for DashboardStateSnapshot {
    fn default() -> Self {
        Self {
            paused: false,
            deasciify_enabled: true,
            dock_visible: true,
            inline_ghost_enabled: true,
            settle_delay_ms: crate::config::DEFAULT_SETTLE_DELAY_MS,
            accept_key_id: "right".to_string(),
            accept_key_label: "Sağ Ok (→)".to_string(),
            accept_badge: "→".to_string(),
            semantic_mode_key: "auto".to_string(),
            semantic_mode_label: "Otomatik".to_string(),
            semantic_backend_label: "Yerel AI".to_string(),
            active_app_category: "Genel".to_string(),
            active_process: String::new(),
            rag_status: "Bilge-Mini-13L RAG hazırlanıyor".to_string(),
            auto_rag_enabled: true,
            auto_rag_count: 0,
            launch_at_startup: false,
            onboarding_dismissed: false,
            active_model_name: "Tier-1".to_string(),
            metrics: MetricsSnapshot {
                suggestions_shown: 0,
                accepted_count: 0,
                undone_count: 0,
                dismissed_count: 0,
                keystrokes_saved: 0,
                acceptance_rate_pct: 0.0,
                p50_latency_ms: 0.0,
                p95_latency_ms: 0.0,
                recent_completions: Vec::new(),
            },
            chain_suggestions: true,
            show_alternatives: true,
            list_key_id: "up".to_string(),
            list_key_badge: "↑".to_string(),
            usage: UsageSummary::default(),
            update: UpdateStatus::default(),
            cloud: CloudStatus::default(),
            recent_apps: Vec::new(),
            disabled_apps: Vec::new(),
        }
    }
}

/// Live interactive sandbox suggestion preview response (`POST /api/preview`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreviewResponse {
    pub suggestion: String,
    pub display: String,
    pub mode: String,
    pub backspaces: usize,
    pub source: String,
    pub latency_ms: f32,
    pub confidence: f32,
}

/// API key whose debug output never reveals the value.
pub struct SecretString(pub String);

impl std::fmt::Debug for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretString(***)")
    }
}

/// Control commands emitted by the dashboard HTTP API back to the daemon event loop.
#[derive(Debug)]
pub enum DashboardCommand {
    SetPaused(bool),
    SetDeasciify(bool),
    SetDockVisible(bool),
    SetInlineGhost(bool),
    SetChainSuggestions(bool),
    SetShowAlternatives(bool),
    SetListKey(String),
    SetSettleDelayMs(u64),
    SetAcceptKey(String),
    SetSemanticMode(String),
    SetAutoRag(bool),
    SetLaunchAtStartup(bool),
    SetTheme(String),
    DismissOnboarding,
    /// Downloads and installs the newer version.
    InstallUpdate {
        reply: Sender<Result<(), String>>,
    },
    SetAppEnabled {
        app: String,
        enabled: bool,
    },
    SelectLlmModel(String),
    SelectRagModel(String),
    /// Forgets everything learned from typing.
    ResetProfile {
        reply: Sender<Result<(), String>>,
    },
    NotesUpdated,
    PreviewSuggestion {
        text: String,
        reply: Sender<PreviewResponse>,
    },
    /// Exports the style profile, notes, statistics and settings as JSON.
    ExportAllData {
        reply: Sender<Result<String, String>>,
    },
    /// Returns the combined learned word memory (Tier-1.5 contextual memory + style profile).
    GetWordMemory {
        reply: Sender<Result<String, String>>,
    },
    /// Explicitly adds and pins a user word into Tier-1.5 word memory.
    PinWord {
        word: String,
        reply: Sender<Result<String, String>>,
    },
    /// Forgets a single word from both style profile (including n-grams & hashes) and Tier-1.5 memory.
    ForgetWord {
        word: String,
        reply: Sender<Result<bool, String>>,
    },
    /// Deletes everything learned or saved about the user.
    ResetAllData {
        reply: Sender<Result<(), String>>,
    },
    /// Selects a cloud service and changes its model, address or key; `None` leaves a value as it
    /// is, an empty key deletes the saved one.
    SetCloud {
        service: String,
        model: Option<String>,
        custom_url: Option<String>,
        key: Option<SecretString>,
        reply: Sender<Result<(), String>>,
    },
    /// Asks the selected cloud service which models the saved key can use.
    ListCloudModels {
        reply: Sender<Result<Vec<String>, String>>,
    },
}

#[derive(Debug, Default, Deserialize)]
struct SettingsPatch {
    paused: Option<bool>,
    deasciify_enabled: Option<bool>,
    dock_visible: Option<bool>,
    inline_ghost_enabled: Option<bool>,
    chain_suggestions: Option<bool>,
    show_alternatives: Option<bool>,
    list_key: Option<String>,
    settle_delay_ms: Option<u64>,
    accept_key: Option<String>,
    semantic_mode: Option<String>,
    auto_rag_enabled: Option<bool>,
    launch_at_startup: Option<bool>,
    theme: Option<String>,
    onboarding_dismissed: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PreviewBody {
    text: String,
}

#[derive(Deserialize)]
struct CloudBody {
    service: String,
    model: Option<String>,
    custom_url: Option<String>,
    key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelIdBody {
    id: String,
}

#[derive(Debug, Deserialize)]
struct ApplyBundleBody {
    llm_id: Option<String>,
    rag_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BrowseModelBody {
    role: String,
}

#[derive(Debug, Deserialize)]
struct CreateNoteBody {
    title: String,
    #[serde(default)]
    category: String,
    content: String,
}

#[derive(Deserialize)]
struct AppEnabledBody {
    app: String,
    enabled: bool,
}

#[derive(Deserialize)]
struct SnippetBody {
    key: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct PinWordBody {
    word: String,
}

#[derive(Deserialize)]
struct ForgetWordBody {
    word: String,
}

/// Everything a request may read or change directly.
#[derive(Clone)]
struct DashboardStores {
    notes: Arc<Mutex<PersonalNotesStore>>,
    snippets: Arc<Mutex<SnippetStore>>,
    models: Option<Arc<ModelManager>>,
}

/// Running local HTTP dashboard server (`127.0.0.1:<port>`).
pub struct DashboardServer {
    port: u16,
    session_token: Arc<String>,
    shared_state: Arc<Mutex<DashboardStateSnapshot>>,
    last_client_ms: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl DashboardServer {
    /// Starts the local loopback HTTP server on an ephemeral port (`127.0.0.1:0`).
    pub fn start(
        initial_state: DashboardStateSnapshot,
        notes: Arc<Mutex<PersonalNotesStore>>,
        snippets: Arc<Mutex<SnippetStore>>,
    ) -> Result<(Self, Receiver<DashboardCommand>), String> {
        Self::start_with_models(initial_state, notes, snippets, None)
    }

    /// Starts the local loopback HTTP server with an optional [`ModelManager`] for the Model Hub.
    pub fn start_with_models(
        initial_state: DashboardStateSnapshot,
        notes: Arc<Mutex<PersonalNotesStore>>,
        snippets: Arc<Mutex<SnippetStore>>,
        models: Option<Arc<ModelManager>>,
    ) -> Result<(Self, Receiver<DashboardCommand>), String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Yönetim paneli sunucusu başlatılamadı: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("Yerel port okunamadı: {e}"))?
            .port();
        // Blocking accept = 0 Hz idle CPU wakeups; `Drop` wakes it via a loopback connect.

        let (cmd_tx, cmd_rx) = unbounded::<DashboardCommand>();
        let session_token = Arc::new(generate_session_token());
        let rendered_html = Arc::new(DASHBOARD_HTML.replace(
            SESSION_TOKEN_PLACEHOLDER,
            session_token.as_str(),
        ));
        let shared_state = Arc::new(Mutex::new(initial_state));
        let last_client_ms = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));

        let thread_token = Arc::clone(&session_token);
        let thread_html = Arc::clone(&rendered_html);
        let thread_state = Arc::clone(&shared_state);
        let thread_client_ms = Arc::clone(&last_client_ms);
        let thread_shutdown = Arc::clone(&shutdown);

        let worker = thread::Builder::new()
            .name("tr-autocomplete-dashboard".to_string())
            .spawn(move || {
                run_server_loop(
                    listener,
                    thread_token,
                    thread_html,
                    thread_state,
                    thread_client_ms,
                    DashboardStores {
                        notes,
                        snippets,
                        models,
                    },
                    cmd_tx,
                    thread_shutdown,
                );
            })
            .map_err(|e| format!("Yönetim paneli thread'i başlatılamadı: {e}"))?;

        info!(port, "Wispr Flow management dashboard listening on 127.0.0.1");

        Ok((
            Self {
                port,
                session_token,
                shared_state,
                last_client_ms,
                shutdown,
                worker: Some(worker),
            },
            cmd_rx,
        ))
    }

    /// Returns `true` if a dashboard UI client polled the server within the last `within_ms`.
    #[must_use]
    pub fn has_recent_client(&self, now_ms: u64, within_ms: u64) -> bool {
        let last = self.last_client_ms.load(Ordering::Relaxed);
        last != 0 && now_ms.saturating_sub(last) <= within_ms
    }

    /// Returns the loopback URL for opening the management dashboard.
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.port)
    }

    /// Returns the bound ephemeral TCP port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Returns the per-session `X-TRFlow-Token` required on mutating `POST`/`DELETE` requests.
    #[must_use]
    pub fn session_token(&self) -> &str {
        self.session_token.as_str()
    }

    /// Updates the live state snapshot served by `GET /api/state`.
    pub fn update_state(&self, snapshot: DashboardStateSnapshot) {
        if let Ok(mut guard) = self.shared_state.lock() {
            *guard = snapshot;
        }
    }

    /// Opens the dashboard in a clean frameless desktop app window (Edge/Chrome `--app` mode).
    pub fn open_window(&self) {
        open_dashboard_window(&self.url());
    }
}

impl Drop for DashboardServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Unblock blocking `TcpListener::accept()` immediately with a dummy loopback connect.
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Opens the dashboard in TR Flow's own window, or in a browser window if WebView2 is missing.
pub fn open_dashboard_window(url: &str) {
    #[cfg(windows)]
    {
        let (.., width, height, x, y) = compute_centered_window_geometry();
        let settings =
            crate::settings::UserSettings::load_or_default(&crate::settings::UserSettings::default_path());
        let browser_url = url.to_string();
        crate::panel_window::open(
            url,
            crate::panel_window::Placement { x, y, width, height },
            settings.theme == "dark",
            FAVICON_PNG_256,
            move || open_browser_window(&browser_url),
        );
    }
    #[cfg(not(windows))]
    open_browser_window(url);
}

/// Launches the dashboard URL in a centered Edge/Chrome `--app` desktop window with a clean
/// ~16:10 aspect ratio, dedicated profile dir (so window geometry & favicon stick), and a
/// post-launch Win32 centering + custom icon polisher.
pub fn open_browser_window(url: &str) {
    let (w_dip, h_dip, x_dip, y_dip, w_px, h_px, x_px, y_px) = compute_centered_window_geometry();
    let app_arg = format!("--app={url}");
    let size_arg = format!("--window-size={w_dip},{h_dip}");
    let pos_arg = format!("--window-position={x_dip},{y_dip}");
    let class_arg = "--class=TRFlow";
    let profile_dir = crate::settings::app_data_dir().join("AppWindowProfile");
    let _ = std::fs::create_dir_all(&profile_dir);
    let profile_arg = format!("--user-data-dir={}", profile_dir.display());

    let args: [&str; 7] = [
        &app_arg,
        &size_arg,
        &pos_arg,
        class_arg,
        &profile_arg,
        "--no-first-run",
        "--no-default-browser-check",
    ];

    let candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ];

    let mut launched = false;
    for exe in candidates {
        if std::path::Path::new(exe).exists() && Command::new(exe).args(args).spawn().is_ok() {
            launched = true;
            break;
        }
    }

    if !launched && Command::new("msedge").args(args).spawn().is_ok() {
        launched = true;
    }

    if launched {
        #[cfg(windows)]
        spawn_window_center_and_icon_polisher(x_px, y_px, w_px, h_px);
        return;
    }

    let _ = (x_px, y_px, w_px, h_px);
    if let Err(err) = Command::new("cmd").args(["/C", "start", "", url]).spawn() {
        warn!(error = %err, url, "Failed to open dashboard window");
    }
}

/// Computes centered desktop app geometry (both DIPs for Chromium flags and physical pixels for Win32).
fn compute_centered_window_geometry() -> (i32, i32, i32, i32, i32, i32, i32, i32) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::HiDpi::GetDpiForSystem;
        use windows::Win32::UI::WindowsAndMessaging::{
            SystemParametersInfoW, SPI_GETWORKAREA, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
        };

        let mut work = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        unsafe {
            let _ = SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some((&mut work as *mut RECT).cast()),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            );
        }
        let dpi = (unsafe { GetDpiForSystem() } as f32).max(96.0);
        let scale = dpi / 96.0;

        let work_w_px = (work.right - work.left).max(800);
        let work_h_px = (work.bottom - work.top).max(600);

        // Ideal modern desktop app aspect (~16:10): 1180x730 DIPs, clamped to 92% of work area
        let max_w_px = ((work_w_px as f32) * 0.92) as i32;
        let max_h_px = ((work_h_px as f32) * 0.90) as i32;
        let w_px = ((1180.0 * scale).round() as i32).min(max_w_px).max(920);
        let h_px = ((730.0 * scale).round() as i32).min(max_h_px).max(600);

        let x_px = work.left + (work_w_px - w_px) / 2;
        let y_px = work.top + (work_h_px - h_px) / 2;

        let w_dip = ((w_px as f32) / scale).round() as i32;
        let h_dip = ((h_px as f32) / scale).round() as i32;
        let x_dip = ((x_px as f32) / scale).round() as i32;
        let y_dip = ((y_px as f32) / scale).round() as i32;

        (w_dip, h_dip, x_dip, y_dip, w_px, h_px, x_px, y_px)
    }

    #[cfg(not(windows))]
    {
        (1180, 730, 140, 90, 1180, 730, 140, 90)
    }
}

/// Briefly polls for the newly opened `"TR Flow"` Edge/Chrome app window, centers it cleanly
/// on the primary work area, and stamps our custom original TR Flow icon onto its titlebar/taskbar.
#[cfg(windows)]
fn spawn_window_center_and_icon_polisher(x: i32, y: i32, w: i32, h: i32) {
    use windows::Win32::Foundation::{BOOL, HWND, LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateIconFromResourceEx, EnumWindows, GetWindowTextW, IsWindowVisible, SendMessageW,
        SetForegroundWindow, SetWindowPos, ICON_BIG, ICON_SMALL, LR_DEFAULTCOLOR, SWP_NOZORDER,
        WM_SETICON,
    };

    let _ = thread::Builder::new()
        .name("trflow-win-center".to_string())
        .spawn(move || {
            struct FindCtx {
                found: Option<HWND>,
            }
            unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
                if !IsWindowVisible(hwnd).as_bool() {
                    return BOOL(1);
                }
                let mut buf = [0u16; 128];
                let len = GetWindowTextW(hwnd, &mut buf);
                if len > 0 {
                    let title = String::from_utf16_lossy(&buf[..len as usize]);
                    if title == "TR Flow" || title.starts_with("TR Flow -") {
                        let ctx = &mut *(lparam.0 as *mut FindCtx);
                        ctx.found = Some(hwnd);
                        return BOOL(0);
                    }
                }
                BOOL(1)
            }

            let mut target: Option<HWND> = None;
            for _ in 0..35 {
                thread::sleep(Duration::from_millis(100));
                let mut ctx = FindCtx { found: None };
                unsafe {
                    let _ = EnumWindows(
                        Some(enum_proc),
                        LPARAM((&mut ctx as *mut FindCtx) as isize),
                    );
                }
                if ctx.found.is_some() {
                    target = ctx.found;
                    break;
                }
            }

            let Some(hwnd) = target else {
                return;
            };

            unsafe {
                let _ = SetWindowPos(hwnd, HWND::default(), x, y, w, h, SWP_NOZORDER);
                let _ = SetForegroundWindow(hwnd);

                if let Ok(small_ico) = CreateIconFromResourceEx(
                    FAVICON_PNG_32,
                    true,
                    0x0003_0000,
                    32,
                    32,
                    LR_DEFAULTCOLOR,
                ) {
                    let _ = SendMessageW(
                        hwnd,
                        WM_SETICON,
                        WPARAM(ICON_SMALL as usize),
                        LPARAM(small_ico.0 as isize),
                    );
                }
                if let Ok(big_ico) = CreateIconFromResourceEx(
                    FAVICON_PNG_256,
                    true,
                    0x0003_0000,
                    64,
                    64,
                    LR_DEFAULTCOLOR,
                ) {
                    let _ = SendMessageW(
                        hwnd,
                        WM_SETICON,
                        WPARAM(ICON_BIG as usize),
                        LPARAM(big_ico.0 as isize),
                    );
                }
            }
        });
}

struct ActiveConnectionGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_server_loop(
    listener: TcpListener,
    session_token: Arc<String>,
    rendered_html: Arc<String>,
    shared_state: Arc<Mutex<DashboardStateSnapshot>>,
    last_client_ms: Arc<AtomicU64>,
    stores: DashboardStores,
    cmd_tx: Sender<DashboardCommand>,
    shutdown: Arc<AtomicBool>,
) {
    let active_connections = Arc::new(AtomicUsize::new(0));

    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let prev = active_connections.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNECTIONS {
                    active_connections.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let _ = write_response(
                        &mut stream,
                        "503 Service Unavailable",
                        "application/json; charset=utf-8",
                        r#"{"error":"Sunucu meşgul, lütfen tekrar deneyin"}"#,
                    );
                    continue;
                }

                let conn_guard = ActiveConnectionGuard(Arc::clone(&active_connections));
                let conn_token = Arc::clone(&session_token);
                let conn_html = Arc::clone(&rendered_html);
                let conn_state = Arc::clone(&shared_state);
                let conn_client_ms = Arc::clone(&last_client_ms);
                let conn_stores = stores.clone();
                let conn_cmd_tx = cmd_tx.clone();

                let spawn_res = thread::Builder::new()
                    .name("tr-autocomplete-http".to_string())
                    .spawn(move || {
                        let _guard = conn_guard;
                        if let Err(err) = handle_connection(
                            stream,
                            conn_token.as_str(),
                            conn_html.as_str(),
                            &conn_state,
                            &conn_client_ms,
                            &conn_stores,
                            &conn_cmd_tx,
                        ) {
                            debug!(error = %err, "Dashboard HTTP connection handling error");
                        }
                    });

                if let Err(err) = spawn_res {
                    warn!(error = %err, "Failed to spawn dashboard HTTP worker thread");
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                warn!(error = %err, "Dashboard accept error");
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    session_token: &str,
    rendered_html: &str,
    shared_state: &Arc<Mutex<DashboardStateSnapshot>>,
    last_client_ms: &AtomicU64,
    stores: &DashboardStores,
    cmd_tx: &Sender<DashboardCommand>,
) -> std::io::Result<()> {
    let DashboardStores { notes, snippets, .. } = stores;
    let models = stores.models.as_deref();
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::with_capacity(128);
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");

    let mut content_length: usize = 0;
    let mut provided_token: Option<String> = None;
    let mut host: Option<String> = None;
    let mut line = String::with_capacity(128);
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            } else if key.eq_ignore_ascii_case("x-trflow-token") {
                provided_token = Some(v.trim().to_string());
            } else if key.eq_ignore_ascii_case("host") {
                host = Some(v.trim().to_string());
            }
        }
    }

    // A website could point its own domain at 127.0.0.1 (DNS rebinding) to read this page.
    if !host.as_deref().is_some_and(is_loopback_host) {
        return write_response(
            &mut stream,
            "403 Forbidden",
            "application/json; charset=utf-8",
            r#"{"error":"Geçersiz adres"}"#,
        );
    }

    if content_length > MAX_BODY_BYTES {
        return write_response(
            &mut stream,
            "413 Payload Too Large",
            "application/json; charset=utf-8",
            r#"{"error":"İstek boyutu çok büyük"}"#,
        );
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body_str = String::from_utf8_lossy(&body_bytes);

    if matches!(method, "POST" | "DELETE")
        || target.starts_with("/api/data/")
        || target.starts_with("/api/memory/")
    {
        let token_ok = provided_token
            .as_deref()
            .is_some_and(|tok| constant_time_eq(tok.as_bytes(), session_token.as_bytes()));
        if !token_ok {
            return write_response(
                &mut stream,
                "403 Forbidden",
                "application/json; charset=utf-8",
                r#"{"error":"Geçersiz veya eksik oturum belirteci"}"#,
            );
        }
    }

    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            last_client_ms.store(win_platform::monotonic_now_ms(), Ordering::Relaxed);
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", rendered_html)
        }
        ("GET", "/favicon.svg") => write_response(
            &mut stream,
            "200 OK",
            "image/svg+xml; charset=utf-8",
            FAVICON_SVG,
        ),
        ("GET", "/favicon.png") | ("GET", "/favicon.ico") => {
            write_binary_response(&mut stream, "200 OK", "image/png", FAVICON_PNG_256)
        }
        ("GET", "/api/hardware") => {
            let report = scan_system_and_recommend();
            let json = serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string());
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("GET", "/api/state") => {
            last_client_ms.store(win_platform::monotonic_now_ms(), Ordering::Relaxed);
            let snap = shared_state
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let json = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/settings") => {
            let patch: SettingsPatch = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    return write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        &format!(r#"{{"error":"Geçersiz JSON: {e}"}}"#),
                    );
                }
            };
            if let Some(v) = patch.paused {
                let _ = cmd_tx.send(DashboardCommand::SetPaused(v));
            }
            if let Some(v) = patch.deasciify_enabled {
                let _ = cmd_tx.send(DashboardCommand::SetDeasciify(v));
            }
            if let Some(v) = patch.dock_visible {
                let _ = cmd_tx.send(DashboardCommand::SetDockVisible(v));
            }
            if let Some(v) = patch.inline_ghost_enabled {
                let _ = cmd_tx.send(DashboardCommand::SetInlineGhost(v));
            }
            if let Some(v) = patch.chain_suggestions {
                let _ = cmd_tx.send(DashboardCommand::SetChainSuggestions(v));
            }
            if let Some(v) = patch.show_alternatives {
                let _ = cmd_tx.send(DashboardCommand::SetShowAlternatives(v));
            }
            if let Some(v) = patch.list_key {
                let _ = cmd_tx.send(DashboardCommand::SetListKey(v));
            }
            if let Some(v) = patch.settle_delay_ms {
                let _ = cmd_tx.send(DashboardCommand::SetSettleDelayMs(v.clamp(50, 500)));
            }
            if let Some(v) = patch.accept_key {
                let _ = cmd_tx.send(DashboardCommand::SetAcceptKey(v));
            }
            if let Some(v) = patch.semantic_mode {
                let _ = cmd_tx.send(DashboardCommand::SetSemanticMode(v));
            }
            if let Some(v) = patch.auto_rag_enabled {
                let _ = cmd_tx.send(DashboardCommand::SetAutoRag(v));
            }
            if let Some(v) = patch.launch_at_startup {
                let _ = cmd_tx.send(DashboardCommand::SetLaunchAtStartup(v));
            }
            if let Some(v) = patch.theme {
                let _ = cmd_tx.send(DashboardCommand::SetTheme(v));
            }
            if patch.onboarding_dismissed == Some(true) {
                let _ = cmd_tx.send(DashboardCommand::DismissOnboarding);
            }
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                r#"{"ok":true}"#,
            )
        }
        ("POST", "/api/preview") => {
            let body: PreviewBody = match serde_json::from_str(&body_str) {
                Ok(b) => b,
                Err(_) => {
                    return write_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &serde_json::to_string(&PreviewResponse::default()).unwrap_or_default(),
                    );
                }
            };
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::PreviewSuggestion {
                text: body.text,
                reply: tx,
            });
            let resp = rx
                .recv_timeout(Duration::from_millis(250))
                .unwrap_or_default();
            let json = serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string());
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("GET", "/api/models") => {
            if let Some(mgr) = models {
                let snap = mgr.snapshot();
                let json = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
                write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
            } else {
                write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    r#"{"llm_dir":"","llama_server_present":false,"active_llm_file":"","active_rag_file":"","models":[]}"#,
                )
            }
        }
        ("POST", "/api/models/download") => {
            let Ok(body) = serde_json::from_str::<ModelIdBody>(&body_str) else {
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    r#"{"error":"Geçersiz model isteği"}"#,
                );
            };
            match models.map(|m| {
                let spec = m
                    .find_spec(&body.id)
                    .ok_or_else(|| format!("Bilinmeyen model kimliği: {}", body.id))?;
                let first = !m.has_model(spec.role);
                m.start_download(&body.id)?;
                // The first model of its kind is put to use without another click.
                if first {
                    select_model(m, cmd_tx, &spec);
                }
                // One click brings the engine that runs the model along with it.
                m.runtime().ensure_installed()
            }) {
                Some(Ok(())) => write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    r#"{"ok":true}"#,
                ),
                Some(Err(err)) => write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": err }).to_string(),
                ),
                None => write_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json; charset=utf-8",
                    r#"{"error":"Model yöneticisi aktif değil"}"#,
                ),
            }
        }
        ("POST", "/api/runtime/install") => match models.map(|m| m.runtime().ensure_installed()) {
            Some(res) => write_result(&mut stream, res),
            None => write_result(&mut stream, Err("Model yöneticisi aktif değil".to_string())),
        },
        ("POST", "/api/models/cancel") => {
            if let (Some(mgr), Ok(body)) = (models, serde_json::from_str::<ModelIdBody>(&body_str))
            {
                mgr.cancel_download(&body.id);
            }
            write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                r#"{"ok":true}"#,
            )
        }
        ("POST", "/api/models/select") => {
            let Ok(body) = serde_json::from_str::<ModelIdBody>(&body_str) else {
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    r#"{"error":"Geçersiz model isteği"}"#,
                );
            };
            if let Some((mgr, spec)) = models.and_then(|m| m.find_spec(&body.id).map(|s| (m, s))) {
                select_model(mgr, cmd_tx, &spec);
                write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    r#"{"ok":true}"#,
                )
            } else {
                write_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json; charset=utf-8",
                    r#"{"error":"Model bulunamadı"}"#,
                )
            }
        }
        ("POST", "/api/models/refresh-catalog") => match models.map(|m| m.refresh_remote_catalog()) {
            Some(Ok(count)) => write_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                &serde_json::json!({ "ok": true, "count": count }).to_string(),
            ),
            Some(Err(err)) => write_response(
                &mut stream,
                "502 Bad Gateway",
                "application/json; charset=utf-8",
                &serde_json::json!({ "error": err }).to_string(),
            ),
            None => write_response(
                &mut stream,
                "503 Service Unavailable",
                "application/json; charset=utf-8",
                r#"{"error":"Model yöneticisi aktif değil"}"#,
            ),
        },
        ("POST", "/api/models/browse") => {
            let role = serde_json::from_str::<BrowseModelBody>(&body_str)
                .map(|b| b.role)
                .unwrap_or_else(|_| "llm".to_string());
            let is_rag = role.eq_ignore_ascii_case("rag");
            let title = if is_rag {
                "TR Flow — Yerel RAG Embedding (.gguf) Modeli Seç"
            } else {
                "TR Flow — Yerel Tamamlama (.gguf) Modeli Seç"
            };
            match pick_local_gguf_dialog(title) {
                Some(path) => {
                    let full = path.to_string_lossy().into_owned();
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&full)
                        .to_string();
                    if is_rag {
                        if let Some(mgr) = models {
                            mgr.set_pending_rag_file(full.clone());
                        }
                        let _ = cmd_tx.send(DashboardCommand::SelectRagModel(full.clone()));
                    } else {
                        if let Some(mgr) = models {
                            mgr.set_pending_llm_file(full.clone());
                        }
                        let _ = cmd_tx.send(DashboardCommand::SelectLlmModel(full.clone()));
                    }
                    let payload = serde_json::json!({
                        "ok": true,
                        "cancelled": false,
                        "path": full,
                        "filename": fname,
                    })
                    .to_string();
                    write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &payload)
                }
                None => write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    r#"{"ok":true,"cancelled":true}"#,
                ),
            }
        }
        ("POST", "/api/models/apply-bundle") => {
            let Ok(body) = serde_json::from_str::<ApplyBundleBody>(&body_str) else {
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    r#"{"error":"Geçersiz paket seçimi"}"#,
                );
            };

            let mut started_downloads: Vec<String> = Vec::new();
            let mut already_installed: Vec<String> = Vec::new();
            let mut errors: Vec<String> = Vec::new();

            // Validate BOTH llm_id and rag_id before mutating any settings or starting downloads.
            let validated_llm = match body.llm_id.as_deref() {
                Some(llm_id) => match models {
                    Some(mgr) => match mgr.find_spec(llm_id) {
                        Some(spec) if spec.role == ModelRole::Llm => Some((llm_id, spec)),
                        Some(_) => {
                            errors.push(format!("Geçersiz LLM model rolü: {llm_id}"));
                            None
                        }
                        None => {
                            errors.push(format!("LLM modeli bulunamadı: {llm_id}"));
                            None
                        }
                    },
                    None => {
                        errors.push("Model yöneticisi aktif değil".to_string());
                        None
                    }
                },
                None => None,
            };

            let validated_rag = match body.rag_id.as_deref() {
                Some(rag_id) => match models {
                    Some(mgr) => match mgr.find_spec(rag_id) {
                        Some(spec) if spec.role == ModelRole::Rag => Some((rag_id, spec)),
                        Some(_) => {
                            errors.push(format!("Geçersiz RAG model rolü: {rag_id}"));
                            None
                        }
                        None => {
                            errors.push(format!("RAG modeli bulunamadı: {rag_id}"));
                            None
                        }
                    },
                    None => {
                        if errors.is_empty() {
                            errors.push("Model yöneticisi aktif değil".to_string());
                        }
                        None
                    }
                },
                None => None,
            };

            if errors.is_empty() && (validated_llm.is_some() || validated_rag.is_some()) {
                if let Some(Err(err)) = models.map(|m| m.runtime().ensure_installed()) {
                    errors.push(err);
                }
            }

            if errors.is_empty() {
                let mut llm_ok = true;
                if let (Some(mgr), Some((llm_id, spec))) = (models, validated_llm) {
                    let effective = mgr
                        .effective_filename_for(llm_id)
                        .unwrap_or_else(|| spec.filename.clone());
                    let component_ok = if mgr.is_installed(llm_id) {
                        already_installed.push(spec.name.clone());
                        true
                    } else {
                        match mgr.start_download(llm_id) {
                            Ok(()) => {
                                started_downloads.push(spec.name.clone());
                                true
                            }
                            Err(err) => {
                                errors.push(err);
                                false
                            }
                        }
                    };
                    if component_ok {
                        mgr.set_pending_llm_file(effective.clone());
                        let _ = cmd_tx.send(DashboardCommand::SelectLlmModel(effective));
                        let _ = cmd_tx.send(DashboardCommand::SetSemanticMode("auto".to_string()));
                    } else {
                        llm_ok = false;
                    }
                } else if body.llm_id.is_none() {
                    // Ultra-light Tier-1-only bundle
                    let _ = cmd_tx.send(DashboardCommand::SetSemanticMode("off".to_string()));
                }

                if let (Some(mgr), Some((rag_id, spec))) = (models, validated_rag) {
                    let effective = mgr
                        .effective_filename_for(rag_id)
                        .unwrap_or_else(|| spec.filename.clone());
                    let component_ok = if mgr.is_installed(rag_id) {
                        already_installed.push(spec.name.clone());
                        true
                    } else {
                        match mgr.start_download(rag_id) {
                            Ok(()) => {
                                started_downloads.push(spec.name.clone());
                                true
                            }
                            Err(err) => {
                                errors.push(err);
                                false
                            }
                        }
                    };
                    if component_ok {
                        mgr.set_pending_rag_file(effective.clone());
                        let _ = cmd_tx.send(DashboardCommand::SelectRagModel(effective));
                        let _ = cmd_tx.send(DashboardCommand::SetAutoRag(true));
                    }
                } else if body.rag_id.is_none() && llm_ok {
                    let _ = cmd_tx.send(DashboardCommand::SetAutoRag(false));
                }

                if errors.is_empty() {
                    let _ = cmd_tx.send(DashboardCommand::DismissOnboarding);
                }
            }

            let payload = serde_json::json!({
                "ok": errors.is_empty(),
                "started_downloads": started_downloads,
                "already_installed": already_installed,
                "errors": errors,
            })
            .to_string();
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &payload)
        }
        ("POST", "/api/models/delete") => {
            let Ok(body) = serde_json::from_str::<ModelIdBody>(&body_str) else {
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    r#"{"error":"Geçersiz model isteği"}"#,
                );
            };
            match models.map(|m| m.delete_model(&body.id)) {
                Some(Ok(())) => write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    r#"{"ok":true}"#,
                ),
                Some(Err(err)) => write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": err }).to_string(),
                ),
                None => write_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json; charset=utf-8",
                    r#"{"error":"Model yöneticisi aktif değil"}"#,
                ),
            }
        }
        ("GET", "/api/notes") => {
            let q = extract_query_param(query, "q").unwrap_or_default();
            let list = notes
                .lock()
                .map(|store| {
                    if q.is_empty() {
                        store.list()
                    } else {
                        store.search(&q)
                    }
                })
                .unwrap_or_default();
            let json = serde_json::json!({ "notes": list }).to_string();
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/notes") => {
            let body: CreateNoteBody = match serde_json::from_str(&body_str) {
                Ok(b) => b,
                Err(e) => {
                    return write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        &format!(r#"{{"error":"Geçersiz not verisi: {e}"}}"#),
                    );
                }
            };
            let res = notes
                .lock()
                .map_err(|_| "Not deposu kilitlenemedi".to_string())
                .and_then(|mut store| store.add(body.title, body.category, body.content));
            match res {
                Ok(note) => {
                    let _ = cmd_tx.send(DashboardCommand::NotesUpdated);
                    let json = serde_json::to_string(&note).unwrap_or_else(|_| "{}".to_string());
                    write_response(
                        &mut stream,
                        "201 Created",
                        "application/json; charset=utf-8",
                        &json,
                    )
                }
                Err(msg) => {
                    let json = serde_json::json!({ "error": msg }).to_string();
                    write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        &json,
                    )
                }
            }
        }
        ("POST", "/api/notes/clear-auto") => {
            let res = notes
                .lock()
                .map_err(|_| "Not deposu kilitlenemedi".to_string())
                .and_then(|mut store| store.clear_auto_captured());
            match res {
                Ok(removed) => {
                    if removed > 0 {
                        let _ = cmd_tx.send(DashboardCommand::NotesUpdated);
                    }
                    write_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &serde_json::json!({ "ok": true, "removed": removed }).to_string(),
                    )
                }
                Err(msg) => write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": msg }).to_string(),
                ),
            }
        }
        ("DELETE", p) if p.starts_with("/api/notes/") => {
            let id_str = p.trim_start_matches("/api/notes/");
            let Ok(id) = id_str.parse::<u64>() else {
                return write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json; charset=utf-8",
                    r#"{"error":"Geçersiz not kimliği"}"#,
                );
            };
            let res = notes
                .lock()
                .map_err(|_| "Not deposu kilitlenemedi".to_string())
                .and_then(|mut store| store.delete(id));
            match res {
                Ok(removed) => {
                    if removed {
                        let _ = cmd_tx.send(DashboardCommand::NotesUpdated);
                    }
                    write_response(
                        &mut stream,
                        "200 OK",
                        "application/json; charset=utf-8",
                        &serde_json::json!({ "ok": true, "removed": removed }).to_string(),
                    )
                }
                Err(msg) => write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": msg }).to_string(),
                ),
            }
        }
        ("GET", "/api/data/export") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::ExportAllData { reply: tx });
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Ok(json)) => write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    &json,
                ),
                Ok(Err(err)) => write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": err }).to_string(),
                ),
                Err(_) => write_response(
                    &mut stream,
                    "504 Gateway Timeout",
                    "application/json; charset=utf-8",
                    r#"{"error":"Dışa aktarma zaman aşımına uğradı"}"#,
                ),
            }
        }
        ("POST", "/api/data/reset") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::ResetAllData { reply: tx });
            write_result(&mut stream, wait_reply(&rx))
        }
        ("POST", "/api/update/install") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::InstallUpdate { reply: tx });
            write_result(&mut stream, wait_reply(&rx))
        }
        ("POST", "/api/apps") => match serde_json::from_str::<AppEnabledBody>(&body_str) {
            Ok(body) if !body.app.trim().is_empty() => {
                let _ = cmd_tx.send(DashboardCommand::SetAppEnabled {
                    app: body.app,
                    enabled: body.enabled,
                });
                write_result(&mut stream, Ok(()))
            }
            _ => write_result(&mut stream, Err("Geçersiz istek".to_string())),
        },
        ("POST", "/api/snippets/list") => {
            let list = snippets.lock().map(|s| s.list()).unwrap_or_default();
            let json = serde_json::json!({ "snippets": list }).to_string();
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/snippets" | "/api/snippets/delete") => {
            let deleting = path.ends_with("/delete");
            let res = serde_json::from_str::<SnippetBody>(&body_str)
                .map_err(|_| "Geçersiz istek".to_string())
                .and_then(|body| {
                    let mut store = snippets
                        .lock()
                        .map_err(|_| "Kısayol deposu kilitlenemedi".to_string())?;
                    if deleting {
                        store.remove(&body.key).map(|_| ())
                    } else {
                        store.set(&body.key, &body.text)
                    }
                });
            write_result(&mut stream, res)
        }
        ("GET", "/api/cloud/services") => {
            let services: Vec<_> = CLOUD_SERVICES
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "id": s.id,
                        "name": s.name,
                        "default_model": s.default_model,
                        "key_page": s.key_page,
                    })
                })
                .collect();
            let json = serde_json::json!({ "services": services }).to_string();
            write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
        }
        ("POST", "/api/cloud") => match serde_json::from_str::<CloudBody>(&body_str) {
            Ok(body) => {
                let (tx, rx) = bounded(1);
                let _ = cmd_tx.send(DashboardCommand::SetCloud {
                    service: body.service,
                    model: body.model,
                    custom_url: body.custom_url,
                    key: body.key.map(SecretString),
                    reply: tx,
                });
                write_result(&mut stream, wait_reply(&rx))
            }
            Err(_) => write_result(&mut stream, Err("Geçersiz istek".to_string())),
        },
        ("POST", "/api/cloud/models") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::ListCloudModels { reply: tx });
            match rx.recv_timeout(Duration::from_secs(12)) {
                Ok(Ok(models)) => {
                    let json = serde_json::json!({ "models": models }).to_string();
                    write_response(&mut stream, "200 OK", "application/json; charset=utf-8", &json)
                }
                Ok(Err(err)) => write_result(&mut stream, Err(err)),
                Err(_) => write_result(&mut stream, Err("Sunucu zamanında yanıt vermedi".into())),
            }
        }
        ("POST", "/api/profile/reset") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::ResetProfile { reply: tx });
            write_result(&mut stream, wait_reply(&rx))
        }
        ("GET", "/api/memory/words") => {
            let (tx, rx) = bounded(1);
            let _ = cmd_tx.send(DashboardCommand::GetWordMemory { reply: tx });
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Ok(json)) => write_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    &json,
                ),
                Ok(Err(err)) => write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "application/json; charset=utf-8",
                    &serde_json::json!({ "error": err }).to_string(),
                ),
                Err(_) => write_response(
                    &mut stream,
                    "504 Gateway Timeout",
                    "application/json; charset=utf-8",
                    r#"{"error":"Kelime hafızası zamanında yanıt vermedi"}"#,
                ),
            }
        }
        ("POST", "/api/memory/words") => match serde_json::from_str::<PinWordBody>(&body_str) {
            Ok(body) => {
                let (tx, rx) = bounded(1);
                let _ = cmd_tx.send(DashboardCommand::PinWord {
                    word: body.word,
                    reply: tx,
                });
                match rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(Ok(word)) => write_response(
                        &mut stream,
                        "201 Created",
                        "application/json; charset=utf-8",
                        &serde_json::json!({ "ok": true, "word": word }).to_string(),
                    ),
                    Ok(Err(err)) => write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        &serde_json::json!({ "error": err }).to_string(),
                    ),
                    Err(_) => write_response(
                        &mut stream,
                        "504 Gateway Timeout",
                        "application/json; charset=utf-8",
                        r#"{"error":"Uygulama zamanında yanıt vermedi"}"#,
                    ),
                }
            }
            Err(_) => write_result(&mut stream, Err("Geçersiz istek".to_string())),
        },
        ("POST", "/api/memory/words/forget") => {
            match serde_json::from_str::<ForgetWordBody>(&body_str) {
                Ok(body) => {
                    let (tx, rx) = bounded(1);
                    let _ = cmd_tx.send(DashboardCommand::ForgetWord {
                        word: body.word,
                        reply: tx,
                    });
                    match rx.recv_timeout(Duration::from_secs(3)) {
                        Ok(Ok(removed)) => write_response(
                            &mut stream,
                            "200 OK",
                            "application/json; charset=utf-8",
                            &serde_json::json!({ "ok": true, "removed": removed }).to_string(),
                        ),
                        Ok(Err(err)) => write_result(&mut stream, Err(err)),
                        Err(_) => {
                            write_result(&mut stream, Err("Uygulama zamanında yanıt vermedi".into()))
                        }
                    }
                }
                Err(_) => write_result(&mut stream, Err("Geçersiz istek".to_string())),
            }
        }
        _ => write_response(
            &mut stream,
            "404 Not Found",
            "application/json; charset=utf-8",
            r#"{"error":"Bulunamadı"}"#,
        ),
    }
}

/// Accepts `127.0.0.1` and `localhost` with an optional port.
fn is_loopback_host(host: &str) -> bool {
    let name = host.rsplit_once(':').map_or(host, |(n, _)| n);
    name == "127.0.0.1" || name.eq_ignore_ascii_case("localhost")
}

fn wait_reply(rx: &Receiver<Result<(), String>>) -> Result<(), String> {
    rx.recv_timeout(Duration::from_secs(5))
        .unwrap_or_else(|_| Err("Uygulama zamanında yanıt vermedi".to_string()))
}

/// Puts a model to use; one that is still downloading starts when it is complete.
fn select_model(mgr: &ModelManager, cmd_tx: &Sender<DashboardCommand>, spec: &ModelCatalogSpec) {
    let file = mgr
        .effective_filename_for(&spec.id)
        .unwrap_or_else(|| spec.filename.clone());
    let command = match spec.role {
        ModelRole::Llm => {
            mgr.set_pending_llm_file(file.clone());
            DashboardCommand::SelectLlmModel(file)
        }
        ModelRole::Rag => {
            mgr.set_pending_rag_file(file.clone());
            DashboardCommand::SelectRagModel(file)
        }
    };
    let _ = cmd_tx.send(command);
}

fn write_result(stream: &mut TcpStream, res: Result<(), String>) -> std::io::Result<()> {
    match res {
        Ok(()) => write_response(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            r#"{"ok":true}"#,
        ),
        Err(err) => write_response(
            stream,
            "400 Bad Request",
            "application/json; charset=utf-8",
            &serde_json::json!({ "error": err }).to_string(),
        ),
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    write_binary_response(stream, status, content_type, body.as_bytes())
}

fn write_binary_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    // Close gracefully: dropping the socket straight away can make Windows reset the connection
    // before the browser has read the whole response.
    stream.shutdown(std::net::Shutdown::Write)?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let mut sink = [0u8; 512];
    while matches!(stream.read(&mut sink), Ok(n) if n > 0) {}
    Ok(())
}

fn extract_query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            return Some(percent_decode(v));
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_snippets(dir: &tempfile::TempDir) -> Arc<Mutex<SnippetStore>> {
        Arc::new(Mutex::new(SnippetStore::open(dir.path().join("snippets.dat"))))
    }

    fn http_request(port: u16, raw: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn dashboard_serves_html_state_settings_and_notes() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Arc::new(Mutex::new(PersonalNotesStore::open(
            dir.path().join("notes.json"),
        )));
        let (server, cmd_rx) =
            DashboardServer::start(DashboardStateSnapshot::default(), Arc::clone(&notes), test_snippets(&dir)).unwrap();
        let port = server.port();
        let token = server.session_token().to_string();
        assert_eq!(token.len(), 32);
        assert!(token.chars().all(|c| c.is_ascii_hexdigit()));

        // 1. HTML dashboard
        let html = http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(html.starts_with("HTTP/1.1 200 OK"));
        assert!(html.contains("TR Flow"));
        assert!(!html.contains(SESSION_TOKEN_PLACEHOLDER));

        // 2. Live state JSON
        let state_resp = http_request(port, "GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(state_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(state_resp.contains("\"accept_key_id\":\"right\""));

        // 3. Mutating POST/DELETE rejected without valid X-TRFlow-Token
        let patch = r#"{"paused":true,"dock_visible":false,"settle_delay_ms":200}"#;
        let post_no_token = format!(
            "POST /api/settings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            patch.len(),
            patch
        );
        let forbidden = http_request(port, &post_no_token);
        assert!(forbidden.starts_with("HTTP/1.1 403 Forbidden"));

        let post = |path: &str, body: &str| {
            http_request(
                port,
                &format!(
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };
        assert!(post("/api/snippets", r#"{"key":"adres","text":"Cadde 12"}"#).contains(" 200 "));
        assert!(post("/api/snippets", r#"{"key":"iki kelime","text":"x"}"#).contains(" 400 "));
        assert!(post("/api/snippets/list", "{}").contains(r#"{"adres":"Cadde 12"}"#));
        assert!(post("/api/snippets/delete", r#"{"key":"adres"}"#).contains(" 200 "));
        assert!(post("/api/snippets/list", "{}").contains(r#""snippets":{}"#));
        assert!(post("/api/apps", r#"{"app":"chrome.exe","enabled":false}"#).contains(" 200 "));
        assert!(matches!(
            cmd_rx.recv_timeout(Duration::from_secs(1)),
            Ok(DashboardCommand::SetAppEnabled { enabled: false, .. })
        ));

        let del_wrong_token = "DELETE /api/notes/1 HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: wrong\r\n\r\n";
        let forbidden_del = http_request(port, del_wrong_token);
        assert!(forbidden_del.starts_with("HTTP/1.1 403 Forbidden"));
        assert!(cmd_rx.try_recv().is_err());

        // 4. Settings command forwarding with valid token
        let post_settings = format!(
            "POST /api/settings HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{}",
            patch.len(),
            patch
        );
        let res = http_request(port, &post_settings);
        assert!(res.starts_with("HTTP/1.1 200 OK"));

        let mut cmds = Vec::new();
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(format!("{c:?}"));
        }
        assert!(cmds.iter().any(|c| c.contains("SetPaused(true)")));
        assert!(cmds.iter().any(|c| c.contains("SetDockVisible(false)")));
        assert!(cmds.iter().any(|c| c.contains("SetSettleDelayMs(200)")));

        // 5. Personal Notes CRUD with valid token
        let note_json = r#"{"title":"İstanbul Planı","category":"Teknik","content":"Bilge RAG testi"}"#;
        let post_note = format!(
            "POST /api/notes HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{}",
            note_json.len(),
            note_json
        );
        let created = http_request(port, &post_note);
        assert!(created.starts_with("HTTP/1.1 201 Created"));

        let list = http_request(
            port,
            "GET /api/notes?q=istanbul HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(list.contains("Bilge RAG testi"));

        let del_note = format!(
            "DELETE /api/notes/1 HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\n\r\n"
        );
        let deleted = http_request(port, &del_note);
        assert!(deleted.starts_with("HTTP/1.1 200 OK"));
    }

    #[test]
    fn rejects_foreign_hosts_and_unauthenticated_exports() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Arc::new(Mutex::new(PersonalNotesStore::open(
            dir.path().join("notes.dat"),
        )));
        let (server, cmd_rx) =
            DashboardServer::start(DashboardStateSnapshot::default(), notes, test_snippets(&dir)).unwrap();
        let port = server.port();
        let token = server.session_token().to_string();

        let evil = http_request(port, "GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n");
        assert!(evil.starts_with("HTTP/1.1 403"));
        assert!(!evil.contains(&token));
        let export = http_request(
            port,
            "GET /api/data/export HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\n",
        );
        assert!(export.starts_with("HTTP/1.1 403"));

        let worker = thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv_timeout(Duration::from_secs(3)) {
                match cmd {
                    DashboardCommand::SetCloud {
                        service,
                        model,
                        key,
                        reply,
                        ..
                    } => {
                        assert_eq!((service.as_str(), model), ("openai", None));
                        assert_eq!(key.unwrap().0, "abc");
                        reply.send(Ok(())).unwrap();
                    }
                    DashboardCommand::ListCloudModels { reply } => {
                        reply.send(Err("OpenAI bu anahtarı kabul etmedi".into())).unwrap();
                    }
                    DashboardCommand::ResetAllData { reply } => {
                        reply.send(Err("dosya kilitli".into())).unwrap();
                        break;
                    }
                    _ => {}
                }
            }
        });
        let post = |path: &str, body: &str| {
            http_request(
                port,
                &format!(
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };
        assert!(post("/api/cloud", r#"{"service":"openai","key":"abc"}"#).starts_with("HTTP/1.1 200"));
        let models = post("/api/cloud/models", "{}");
        assert!(models.starts_with("HTTP/1.1 400") && models.contains("kabul etmedi"));
        let reset = post("/api/data/reset", "{}");
        assert!(reset.starts_with("HTTP/1.1 400") && reset.contains("dosya kilitli"));
        worker.join().unwrap();
    }

    #[test]
    fn apply_bundle_validates_roles_and_disables_auto_rag_on_tier1_only() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Arc::new(Mutex::new(PersonalNotesStore::open(
            dir.path().join("notes.json"),
        )));
        let mgr = Arc::new(ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            std::path::Path::new(""),
            std::path::Path::new(""),
        ));
        let (server, cmd_rx) = DashboardServer::start_with_models(
            DashboardStateSnapshot::default(),
            Arc::clone(&notes),
            test_snippets(&dir),
            Some(Arc::clone(&mgr)),
        )
        .unwrap();
        let port = server.port();
        let token = server.session_token().to_string();

        // Unknown model ID -> ok:false, errors non-empty, zero commands emitted
        let bad_body = r#"{"llm_id":"nonexistent-model","rag_id":null}"#;
        let bad_req = format!(
            "POST /api/models/apply-bundle HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{}",
            bad_body.len(),
            bad_body
        );
        let bad_resp = http_request(port, &bad_req);
        assert!(bad_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(bad_resp.contains("\"ok\":false"));
        assert!(cmd_rx.try_recv().is_err());

        // Tier-1-only preset (llm_id: null, rag_id: null) -> SetSemanticMode("off"), SetAutoRag(false), DismissOnboarding
        let tier1_body = r#"{"llm_id":null,"rag_id":null}"#;
        let tier1_req = format!(
            "POST /api/models/apply-bundle HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{}",
            tier1_body.len(),
            tier1_body
        );
        let tier1_resp = http_request(port, &tier1_req);
        assert!(tier1_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(tier1_resp.contains("\"ok\":true"));

        let mut cmds = Vec::new();
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(format!("{c:?}"));
        }
        assert!(cmds.iter().any(|c| c.contains("SetSemanticMode(\"off\")")));
        assert!(cmds.iter().any(|c| c.contains("SetAutoRag(false)")));
        assert!(cmds.iter().any(|c| c.contains("DismissOnboarding")));
    }

    #[test]
    fn memory_words_endpoints_require_token_and_route_commands() {
        let dir = tempfile::tempdir().unwrap();
        let notes = Arc::new(Mutex::new(PersonalNotesStore::open(
            dir.path().join("notes.json"),
        )));
        let (server, cmd_rx) = DashboardServer::start(
            DashboardStateSnapshot::default(),
            Arc::clone(&notes),
            test_snippets(&dir),
        )
        .unwrap();
        let port = server.port();
        let token = server.session_token().to_string();

        // Missing token on GET /api/memory/words must be rejected (403)
        let unauth = http_request(
            port,
            "GET /api/memory/words HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 403"));

        let worker = std::thread::spawn(move || {
            for _ in 0..3 {
                match cmd_rx.recv_timeout(Duration::from_secs(2)).unwrap() {
                    DashboardCommand::GetWordMemory { reply } => {
                        reply
                            .send(Ok(r#"{"tier15_active":true,"tier15":{},"style":{}}"#.into()))
                            .unwrap();
                    }
                    DashboardCommand::PinWord { word, reply } => {
                        assert_eq!(word, "PoyrazAPI");
                        reply.send(Ok("PoyrazAPI".into())).unwrap();
                    }
                    DashboardCommand::ForgetWord { word, reply } => {
                        assert_eq!(word, "PoyrazAPI");
                        reply.send(Ok(true)).unwrap();
                    }
                    other => panic!("unexpected command: {other:?}"),
                }
            }
        });

        let get_resp = http_request(
            port,
            &format!("GET /api/memory/words HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\n\r\n"),
        );
        assert!(get_resp.starts_with("HTTP/1.1 200"));
        assert!(get_resp.contains("\"tier15_active\":true"));

        let pin_body = r#"{"word":"PoyrazAPI"}"#;
        let pin_resp = http_request(
            port,
            &format!(
                "POST /api/memory/words HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{pin_body}",
                pin_body.len()
            ),
        );
        assert!(pin_resp.starts_with("HTTP/1.1 201"));
        assert!(pin_resp.contains("\"word\":\"PoyrazAPI\""));

        let forget_body = r#"{"word":"PoyrazAPI"}"#;
        let forget_resp = http_request(
            port,
            &format!(
                "POST /api/memory/words/forget HTTP/1.1\r\nHost: localhost\r\nX-TRFlow-Token: {token}\r\nContent-Length: {}\r\n\r\n{forget_body}",
                forget_body.len()
            ),
        );
        assert!(forget_resp.starts_with("HTTP/1.1 200"));
        assert!(forget_resp.contains("\"removed\":true"));
        worker.join().unwrap();
    }

    #[test]
    fn the_privacy_text_names_shortcuts_and_updates() {
        let page = include_str!("dashboard.html");
        for part in [
            "metin kısayollarınız, otomatik yakalanan cümleleriniz",
            "güncellemeyi başlattığınızda yeni sürümü indirmek için GitHub'a",
            "SHA-256 ile doğrulanır",
            "Bu oturumda yazdıkların",
        ] {
            assert!(page.contains(part), "{part}");
        }
    }
}
