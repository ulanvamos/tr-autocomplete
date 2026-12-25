//! Persistent desktop user settings, executable-relative asset resolution,
//! Windows Start-at-Login registry integration, and single-instance mutex guard.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tracing::warn;

/// Default directory name under `%LOCALAPPDATA%` for TR Flow user data.
pub const APP_DATA_SUBDIR: &str = "TrAutocomplete";

/// Persisted user preferences saved automatically at `%LOCALAPPDATA%\TrAutocomplete\settings.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserSettings {
    /// Suggestion accept key identifier (`"right"`, `"ctrl-space"`, `"tab"`, `"tab-or-right"`).
    pub accept_key: String,
    /// Semantic AI mode (`"auto"`, `"on"`, `"off"`, or `"gemini"` for the user's own cloud API,
    /// whichever service it is; the name predates the other services).
    pub semantic_mode: String,
    /// Service used in the cloud mode, see [`semantic_llm::CLOUD_SERVICES`].
    pub cloud_service: String,
    /// Model picked for each service (missing = the service's default).
    pub cloud_models: BTreeMap<String, String>,
    /// Address of the `"custom"` service.
    pub cloud_custom_url: String,
    /// Preferred local LLM model filename inside `artifacts/llm/` (empty = automatic best).
    pub selected_llm_file: String,
    /// Preferred local RAG embedding model filename inside `artifacts/llm/` (empty = automatic best).
    pub selected_rag_file: String,
    /// Tab/accept settle delay in milliseconds (default `150`).
    pub settle_delay_ms: u64,
    /// Whether the Wispr Flow bottom-center floating capsule is visible.
    pub dock_visible: bool,
    /// Where the user has dragged the middle of the capsule, in screen pixels.
    pub dock_place: Option<(i32, i32)>,
    /// Whether Turkish ASCII -> diacritic deasciification is enabled.
    pub deasciify_enabled: bool,
    /// Whether inline ghost text rendering at line end is enabled.
    pub inline_ghost_enabled: bool,
    /// Whether automatic PII-filtered RAG sentence capture is enabled.
    pub auto_rag_enabled: bool,
    /// Suggest the next word right after accepting one.
    pub chain_suggestions: bool,
    /// Let `↑` open a list of alternatives to the suggestion shown.
    pub show_alternatives: bool,
    /// Key that opens that list, as in `ListOpenKey::id`.
    pub list_key: String,
    /// Lowercase executable names TR Flow stays silent in.
    pub disabled_apps: BTreeSet<String>,
    /// Dashboard visual theme (`"light"` or `"dark"`).
    pub theme: String,
    /// Whether TR Flow launches minimized automatically on Windows sign-in.
    pub launch_at_startup: bool,
    /// Whether the first-run setup banner has been dismissed by the user.
    pub onboarding_dismissed: bool,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            accept_key: "right".to_string(),
            semantic_mode: "off".to_string(),
            cloud_service: "gemini".to_string(),
            cloud_models: BTreeMap::new(),
            cloud_custom_url: String::new(),
            selected_llm_file: String::new(),
            selected_rag_file: String::new(),
            settle_delay_ms: crate::config::DEFAULT_SETTLE_DELAY_MS,
            dock_visible: true,
            dock_place: None,
            deasciify_enabled: true,
            inline_ghost_enabled: true,
            auto_rag_enabled: true,
            chain_suggestions: true,
            show_alternatives: true,
            list_key: "up".to_string(),
            disabled_apps: BTreeSet::new(),
            theme: "light".to_string(),
            launch_at_startup: false,
            onboarding_dismissed: false,
        }
    }
}

impl UserSettings {
    /// Returns the default user settings JSON file path (`%LOCALAPPDATA%\TrAutocomplete\settings.json`).
    #[must_use]
    pub fn default_path() -> PathBuf {
        app_data_dir().join("settings.json")
    }

    /// Loads persisted settings from disk, returning [`UserSettings::default`] if absent or invalid.
    #[must_use]
    pub fn load_or_default(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(mut s) => {
                s.settle_delay_ms = s.settle_delay_ms.clamp(50, 1000);
                // Files from before this setting existed: local AI was on by default then.
                if !raw.contains("\"semantic_mode\"") {
                    s.semantic_mode = "auto".to_string();
                }
                s
            }
            Err(err) => {
                warn!(path = %path.display(), error = %err, "Failed to parse settings.json; using defaults");
                Self::default()
            }
        }
    }

    /// Atomically saves settings to disk (write `.tmp` then rename).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Ayar klasörü oluşturulamadı: {e}"))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Ayarlar JSON'a çevrilemedi: {e}"))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json.as_bytes())
            .map_err(|e| format!("Geçici ayar dosyası yazılamadı: {e}"))?;
        let _ = fs::remove_file(path);
        fs::rename(&tmp, path).map_err(|e| format!("Ayar dosyası kaydedilemedi: {e}"))?;
        Ok(())
    }
}

/// Returns `%LOCALAPPDATA%\TrAutocomplete` (or `./artifacts` fallback).
#[must_use]
pub fn app_data_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        return PathBuf::from(home).join("Library/Application Support/TRFlow");
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join(APP_DATA_SUBDIR);
        }
    }
    PathBuf::from("./artifacts")
}

/// Resolves an application asset path (e.g. `artifacts/model`, `artifacts/llm`,
/// `artifacts/llm/llama/llama-server.exe`) so `TRFlow.exe` works cleanly regardless of
/// working directory (Desktop shortcut, Start Menu, `dist/TRFlow/`, or `target/release/`).
#[must_use]
pub fn resolve_app_path(relative: &str) -> PathBuf {
    let rel = Path::new(relative);
    if rel.is_absolute() || rel.exists() {
        return rel.to_path_buf();
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            // 0. TRFlow.app/Contents/MacOS/TRFlow -> TRFlow.app/Contents/Resources/artifacts/...
            #[cfg(target_os = "macos")]
            {
                let p0 = exe_dir.join("../Resources").join(rel);
                if p0.exists() {
                    return p0;
                }
            }
            // 1. Sibling of TRFlow.exe (portable dist/TRFlow/artifacts/...)
            let p1 = exe_dir.join(rel);
            if p1.exists() {
                return p1;
            }
            // 2. Two levels up (target/release/TRFlow.exe -> repo root/artifacts/...)
            if let Some(parent) = exe_dir.parent().and_then(Path::parent) {
                let p2 = parent.join(rel);
                if p2.exists() {
                    return p2;
                }
            }
        }
    }

    // 3. Fallback inside %LOCALAPPDATA%\TrAutocomplete
    let app_p = app_data_dir().join(rel);
    if app_p.exists() {
        return app_p;
    }

    // Nothing is ever added to TRFlow.app, whose signature covers everything in it.
    #[cfg(target_os = "macos")]
    if rel.starts_with("artifacts") {
        return app_p;
    }

    // Default to exe-adjacent path when creating new directories (e.g. model downloads)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if exe_dir.join("artifacts").exists() {
                return exe_dir.join(rel);
            }
            if let Some(root) = exe_dir.parent().and_then(Path::parent) {
                if root.join("artifacts").exists() {
                    return root.join(rel);
                }
            }
        }
    }

    rel.to_path_buf()
}

/// Resolves the directory where downloaded GGUF models are stored (`artifacts/llm`).
#[must_use]
pub fn resolve_llm_dir() -> PathBuf {
    let dir = resolve_app_path("artifacts/llm");
    if !dir.exists() {
        let _ = fs::create_dir_all(&dir);
    }
    dir
}

/// Formats a concise Turkish UI display label for a local GGUF model filename.
#[must_use]
pub fn friendly_model_label(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.contains("bilge-5b") || fname.contains("bilge-mini-5b") {
        "TRFlow-Bilge-5B WSP".to_string()
    } else if fname.contains("mini-15l") {
        "TRFlow-Kumru-Mini-15L WSP".to_string()
    } else if fname.contains("kumru") && fname.contains("wsp") {
        "TRFlow-Kumru-2B WSP".to_string()
    } else if fname.contains("kumru") {
        "Kumru-2B".to_string()
    } else if !fname.is_empty() {
        "Yerel AI".to_string()
    } else {
        "Tier-1".to_string()
    }
}

/// Reads whether `TRFlow` is currently registered in `HKCU\...\Run`.
#[must_use]
pub fn is_windows_autostart_enabled() -> bool {
    #[cfg(windows)]
    {
        use windows::core::w;
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_SZ};

        let mut size: u32 = 0;
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run"),
                w!("TRFlow"),
                RRF_RT_REG_SZ,
                None,
                None,
                Some(&mut size),
            )
        };
        status == ERROR_SUCCESS && size > 2
    }
    #[cfg(target_os = "macos")]
    {
        crate::mac::starts_at_login()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        false
    }
}

/// Enables or disables automatic Windows startup (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run\TRFlow`).
pub fn set_windows_autostart(enabled: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("Uygulama yolu okunamadı: {e}"))?;
    write_autostart(enabled.then_some(exe.as_path()))
}

/// Makes Windows start the program at `exe` on sign-in.
pub fn set_autostart_for(exe: &Path) -> Result<(), String> {
    write_autostart(Some(exe))
}

fn write_autostart(exe: Option<&Path>) -> Result<(), String> {
    #[cfg(windows)]
    {
        use tracing::info;
        use windows::core::w;
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{
            RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
            KEY_SET_VALUE, REG_SZ,
        };

        let mut hkey = HKEY::default();
        let open_res = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run"),
                0,
                KEY_SET_VALUE,
                &mut hkey,
            )
        };
        if open_res != ERROR_SUCCESS {
            return Err(format!("Windows Run kayıt defteri açılamadı: {open_res:?}"));
        }

        let result = if let Some(exe) = exe {
            let cmd = format!("\"{}\" --minimized", exe.display());
            let wide: Vec<u16> = cmd.encode_utf16().chain(std::iter::once(0)).collect();
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), wide.len() * 2)
            };
            let set_res =
                unsafe { RegSetValueExW(hkey, w!("TRFlow"), 0, REG_SZ, Some(bytes)) };
            if set_res == ERROR_SUCCESS {
                info!(command = %cmd, "Enabled Windows startup for TR Flow");
                Ok(())
            } else {
                Err(format!("Başlangıç kaydı yazılamadı: {set_res:?}"))
            }
        } else {
            let del_res = unsafe { RegDeleteValueW(hkey, w!("TRFlow")) };
            // ERROR_FILE_NOT_FOUND (2) is fine when already disabled.
            if del_res == ERROR_SUCCESS || del_res.0 == 2 {
                info!("Disabled Windows startup for TR Flow");
                Ok(())
            } else {
                Err(format!("Başlangıç kaydı silinemedi: {del_res:?}"))
            }
        };

        unsafe {
            let _ = RegCloseKey(hkey);
        }
        result
    }
    #[cfg(target_os = "macos")]
    {
        crate::mac::set_starts_at_login(exe)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = exe;
        Ok(())
    }
}

/// Path storing the active loopback dashboard URL so a second launch of `TRFlow.exe`
/// immediately opens the running instance's dashboard instead of spawning a duplicate hook.
#[must_use]
pub fn active_dashboard_url_file() -> PathBuf {
    app_data_dir().join("active_dashboard.url")
}

/// Writes the active dashboard URL for single-instance handoff.
pub fn write_active_dashboard_url(url: &str) {
    let path = active_dashboard_url_file();
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let _ = fs::write(path, url.as_bytes());
}

/// Clears the active dashboard URL marker on clean exit.
pub fn clear_active_dashboard_url() {
    let _ = fs::remove_file(active_dashboard_url_file());
}

/// Guard holding a Windows named mutex, elsewhere a locked file, preventing duplicate keyboard-hook
/// instances.
pub struct SingleInstanceGuard {
    #[cfg(windows)]
    handle: windows::Win32::Foundation::HANDLE,
    #[cfg(not(windows))]
    _file: fs::File,
}

impl SingleInstanceGuard {
    /// Attempts to acquire the single-instance mutex.
    ///
    /// Returns `Ok(Some(guard))` if this is the primary instance, or `Ok(None)` if another
    /// instance of TR Flow is already running (in which case callers should wake its dashboard).
    pub fn try_acquire() -> Result<Option<Self>, String> {
        #[cfg(windows)]
        {
            use windows::core::w;
            use windows::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS};
            use windows::Win32::System::Threading::CreateMutexW;

            let handle = unsafe { CreateMutexW(None, false, w!("Local\\TRFlow_SingleInstance_v1")) }
                .map_err(|e| format!("Tek-örnek kilidi oluşturulamadı: {e}"))?;
            let last_err = unsafe { GetLastError() };
            if last_err == ERROR_ALREADY_EXISTS {
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return Ok(None);
            }
            Ok(Some(Self { handle }))
        }
        #[cfg(not(windows))]
        {
            let dir = app_data_dir();
            fs::create_dir_all(&dir).map_err(|e| format!("Veri klasörü oluşturulamadı: {e}"))?;
            Self::lock(&dir.join("trflow.lock"))
        }
    }
}

#[cfg(not(windows))]
impl SingleInstanceGuard {
    /// The system lets go of the lock when the process ends, however that happens.
    fn lock(path: &Path) -> Result<Option<Self>, String> {
        let file = fs::File::create(path).map_err(|e| format!("Kilit dosyası açılamadı: {e}"))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(e)) => Err(format!("Kilit alınamadı: {e}")),
        }
    }
}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

fn read_valid_dashboard_url(path: &Path) -> Option<String> {
    let url = fs::read_to_string(path).ok()?;
    let trimmed = url.trim();
    if trimmed.starts_with("http://127.0.0.1:") {
        Some(trimmed.to_string())
    } else {
        None
    }
}

fn wait_for_dashboard_url_file(
    path: &Path,
    timeout: std::time::Duration,
    poll_interval: std::time::Duration,
) -> Option<String> {
    if let Some(url) = read_valid_dashboard_url(path) {
        return Some(url);
    }
    let deadline = std::time::Instant::now() + timeout;
    let step = poll_interval.max(std::time::Duration::from_millis(10));
    while std::time::Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        std::thread::sleep(step.min(remaining));
        if let Some(url) = read_valid_dashboard_url(path) {
            return Some(url);
        }
    }
    None
}

/// Shows the window of the running instance; versions before 1.2.1 only have the page to open.
fn open_running_instance(url: &str) {
    #[cfg(any(windows, target_os = "macos"))]
    if crate::panel_window::request_open() {
        return;
    }
    crate::dashboard::open_browser_window(url);
}

/// If another instance is already running, opens its live dashboard URL and returns `true`.
#[must_use]
pub fn wake_existing_instance_dashboard() -> bool {
    let path = active_dashboard_url_file();
    if let Some(url) = read_valid_dashboard_url(&path) {
        open_running_instance(&url);
        return true;
    }
    false
}

/// Polls for an existing running instance's active dashboard URL up to `timeout`
/// (checking every `poll_interval`), opening its dashboard window once ready.
#[must_use]
pub fn wait_for_existing_instance_dashboard(
    timeout: std::time::Duration,
    poll_interval: std::time::Duration,
) -> bool {
    let path = active_dashboard_url_file();
    if let Some(url) = wait_for_dashboard_url_file(&path, timeout, poll_interval) {
        open_running_instance(&url);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[cfg(not(windows))]
    #[test]
    fn only_one_copy_runs_at_a_time() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("trflow.lock");
        let first = SingleInstanceGuard::lock(&path).unwrap();
        assert!(first.is_some());
        assert!(SingleInstanceGuard::lock(&path).unwrap().is_none());
        drop(first);
        assert!(SingleInstanceGuard::lock(&path).unwrap().is_some());
    }

    #[test]
    fn local_ai_is_off_for_new_users_only() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.json");
        assert_eq!(UserSettings::load_or_default(&path).semantic_mode, "off");
        fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        assert_eq!(UserSettings::load_or_default(&path).semantic_mode, "auto");
        fs::write(&path, r#"{"semantic_mode":"on"}"#).unwrap();
        assert_eq!(UserSettings::load_or_default(&path).semantic_mode, "on");
    }

    #[test]
    fn settings_round_trip_and_clamp() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("settings.json");

        let s = UserSettings {
            accept_key: "tab".to_string(),
            semantic_mode: "on".to_string(),
            selected_llm_file: "trflow-bilge-5b-wsp-IQ4_XS-imatrix.gguf".to_string(),
            selected_rag_file: "trflow-bilge-mini-13l-rag-Q4_K_M.gguf".to_string(),
            settle_delay_ms: 210,
            chain_suggestions: false,
            show_alternatives: false,
            list_key: "119".to_string(),
            disabled_apps: BTreeSet::from(["chrome.exe".to_string()]),
            dock_visible: false,
            dock_place: Some((-300, 40)),
            deasciify_enabled: true,
            inline_ghost_enabled: false,
            auto_rag_enabled: true,
            theme: "dark".to_string(),
            launch_at_startup: true,
            onboarding_dismissed: true,
            cloud_service: "openai".to_string(),
            cloud_models: BTreeMap::from([("openai".to_string(), "m1".to_string())]),
            cloud_custom_url: "http://localhost:11434/v1".to_string(),
        };
        s.save(&path).expect("save settings");
        let loaded = UserSettings::load_or_default(&path);
        assert_eq!(loaded, s);
    }

    #[test]
    fn friendly_model_labels_cover_all_tiers() {
        assert_eq!(
            friendly_model_label(Path::new(
                "./artifacts/llm/trflow-bilge-5b-wsp-IQ4_XS-imatrix.gguf"
            )),
            "TRFlow-Bilge-5B WSP"
        );
        assert_eq!(
            friendly_model_label(Path::new(
                "./artifacts/llm/trflow-kumru-2b-wsp-Q4_K_M-imatrix.gguf"
            )),
            "TRFlow-Kumru-2B WSP"
        );
        assert_eq!(
            friendly_model_label(Path::new(
                "./artifacts/llm/trflow-kumru-mini-15l-wsp-IQ4_XS-imatrix.gguf"
            )),
            "TRFlow-Kumru-Mini-15L WSP"
        );
    }

    #[test]
    fn wait_for_dashboard_url_file_polls_until_ready_and_times_out_cleanly() {
        let dir = tempdir().expect("tempdir");
        let url_path = dir.path().join("active_dashboard.url");

        // Times out when file never appears
        assert_eq!(
            wait_for_dashboard_url_file(
                &url_path,
                std::time::Duration::from_millis(60),
                std::time::Duration::from_millis(15),
            ),
            None
        );

        // Succeeds when another thread writes the URL shortly after
        let writer_path = url_path.clone();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            let _ = fs::write(&writer_path, "http://127.0.0.1:45678/");
        });
        let found = wait_for_dashboard_url_file(
            &url_path,
            std::time::Duration::from_millis(500),
            std::time::Duration::from_millis(15),
        );
        handle.join().unwrap();
        assert_eq!(found.as_deref(), Some("http://127.0.0.1:45678/"));
    }
}
