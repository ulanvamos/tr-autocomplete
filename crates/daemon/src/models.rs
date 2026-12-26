//! Dynamic Turkish AI Model Hub, remote `catalog/models.json` sync, 1-click resumable
//! Hugging Face downloader, and native Windows local `.gguf` file picker.
//!
//! Catalog updates (new models, renamed GGUFs, new quantizations) are pulled live from
//! `https://raw.githubusercontent.com/ulanvamos/tr-autocomplete/main/catalog/models.json`
//! and cached at `%LOCALAPPDATA%\TrAutocomplete\models_catalog.json` — zero `.exe` rebuild required.

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::runtime::{sha256_file_cancellable, RuntimeManager, RuntimeStatus};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Compile-time embedded fallback catalog (`catalog/models.json`) for 100% offline first runs.
pub const EMBEDDED_CATALOG_JSON: &str = include_str!("../../../catalog/models.json");

/// Live GitHub raw catalog URL fetched in the background so model updates never require an `.exe` rebuild.
pub const REMOTE_CATALOG_URL: &str =
    "https://raw.githubusercontent.com/ulanvamos/tr-autocomplete/main/catalog/models.json";

/// Kind of local Turkish AI model in the TR Flow catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    /// Phase-2 next-word completion LLM (`llama-server`).
    Llm,
    /// Personal Auto-RAG semantic embedding model (`llama-server --embedding`).
    Rag,
}

/// Dynamic catalog entry describing one verified GGUF quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogSpec {
    pub id: String,
    pub family_id: String,
    pub family_name: String,
    pub name: String,
    pub subtitle: String,
    pub badge: String,
    pub quant: String,
    pub quant_note: String,
    #[serde(default)]
    pub recommended: bool,
    pub role: ModelRole,
    pub filename: String,
    #[serde(default)]
    pub alias_filename: Option<String>,
    pub expected_bytes: u64,
    /// Lowercase hex SHA-256 of the file; verified after download when present.
    #[serde(default)]
    pub sha256: Option<String>,
    pub vram_hint: String,
    pub license_note: String,
    pub url: String,
}

/// Top-level JSON envelope stored in `catalog/models.json` and `%LOCALAPPDATA%\TrAutocomplete\models_catalog.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogFile {
    #[serde(default = "default_catalog_version")]
    pub version: u32,
    #[serde(default)]
    pub updated_at: String,
    pub models: Vec<ModelCatalogSpec>,
}

fn default_catalog_version() -> u32 {
    1
}

/// Live status of an individual catalog quantization returned by `GET /api/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelItemStatus {
    pub id: String,
    pub family_id: String,
    pub family_name: String,
    pub name: String,
    pub subtitle: String,
    pub badge: String,
    pub quant: String,
    pub quant_note: String,
    pub recommended: bool,
    pub role: ModelRole,
    pub filename: String,
    pub vram_hint: String,
    pub license_note: String,
    pub expected_mb: u64,
    pub installed: bool,
    pub installed_mb: u64,
    pub active: bool,
    pub pending_restart: bool,
    pub downloading: bool,
    pub progress_pct: f32,
    pub speed_mb_s: f32,
    pub error: Option<String>,
}

/// Full snapshot returned by `GET /api/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsSnapshot {
    pub llm_dir: String,
    pub llama_server_present: bool,
    pub runtime: RuntimeStatus,
    pub catalog_source: String,
    pub catalog_updated_at: String,
    pub active_llm_file: String,
    pub active_rag_file: String,
    pub pending_llm_file: Option<String>,
    pub pending_rag_file: Option<String>,
    pub custom_llm_path: Option<String>,
    pub custom_rag_path: Option<String>,
    pub models: Vec<ModelItemStatus>,
}

#[derive(Debug, Clone)]
struct DownloadState {
    active: bool,
    downloaded_bytes: u64,
    expected_bytes: u64,
    speed_mb_s: f32,
    error: Option<String>,
    cancel_flag: Arc<AtomicBool>,
}

#[derive(Debug, Clone)]
struct LoadedCatalog {
    source: String,
    updated_at: String,
    models: Vec<ModelCatalogSpec>,
}

/// Thread-safe manager tracking dynamic catalog entries, custom local `.gguf` files,
/// disk presence, and background Hugging Face downloads.
pub struct ModelManager {
    llm_dir: PathBuf,
    runtime: RuntimeManager,
    catalog_cache_path: PathBuf,
    catalog: Arc<RwLock<LoadedCatalog>>,
    active_llm_file: Arc<Mutex<String>>,
    active_rag_file: Arc<Mutex<String>>,
    pending_llm_file: Arc<Mutex<Option<String>>>,
    pending_rag_file: Arc<Mutex<Option<String>>>,
    downloads: Arc<Mutex<HashMap<String, DownloadState>>>,
    workers: Arc<Mutex<HashMap<String, JoinHandle<()>>>>,
    artifact_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
}

impl ModelManager {
    /// Creates a new manager targeting `llm_dir` and `llama_server_path`, loading the best
    /// available local/cached/embedded catalog and triggering a non-blocking remote refresh.
    #[must_use]
    pub fn new(
        llm_dir: PathBuf,
        llama_server_path: PathBuf,
        active_llm_path: &Path,
        active_rag_path: &Path,
    ) -> Self {
        let catalog_cache_path = crate::settings::app_data_dir().join("models_catalog.json");
        let loaded = load_initial_catalog(&catalog_cache_path);

        let active_llm = active_llm_path.to_string_lossy().into_owned();
        let active_rag = active_rag_path.to_string_lossy().into_owned();

        let mgr = Self {
            llm_dir,
            runtime: RuntimeManager::new(
                llama_server_path,
                crate::hardware::scan_system_and_recommend().profile.vram_mb,
            ),
            catalog_cache_path,
            catalog: Arc::new(RwLock::new(loaded)),
            active_llm_file: Arc::new(Mutex::new(active_llm)),
            active_rag_file: Arc::new(Mutex::new(active_rag)),
            pending_llm_file: Arc::new(Mutex::new(None)),
            pending_rag_file: Arc::new(Mutex::new(None)),
            downloads: Arc::new(Mutex::new(HashMap::new())),
            workers: Arc::new(Mutex::new(HashMap::new())),
            artifact_locks: Arc::new(Mutex::new(HashMap::new())),
        };
        mgr.spawn_background_catalog_refresh();
        mgr
    }

    /// Creates a manager for unit tests without touching remote network or `%LOCALAPPDATA%`.
    #[cfg(test)]
    #[must_use]
    pub fn new_offline_for_test(
        llm_dir: PathBuf,
        llama_server_path: PathBuf,
        active_llm_path: &Path,
        active_rag_path: &Path,
    ) -> Self {
        let parsed = parse_catalog_json(EMBEDDED_CATALOG_JSON).expect("embedded catalog valid");
        Self {
            llm_dir: llm_dir.clone(),
            runtime: RuntimeManager::new(llama_server_path, 0),
            catalog_cache_path: llm_dir.join("models_catalog.json"),
            catalog: Arc::new(RwLock::new(LoadedCatalog {
                source: "embedded".to_string(),
                updated_at: parsed.updated_at,
                models: parsed.models,
            })),
            active_llm_file: Arc::new(Mutex::new(active_llm_path.to_string_lossy().into_owned())),
            active_rag_file: Arc::new(Mutex::new(active_rag_path.to_string_lossy().into_owned())),
            pending_llm_file: Arc::new(Mutex::new(None)),
            pending_rag_file: Arc::new(Mutex::new(None)),
            downloads: Arc::new(Mutex::new(HashMap::new())),
            workers: Arc::new(Mutex::new(HashMap::new())),
            artifact_locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Spawns a non-blocking startup refresh from GitHub `catalog/models.json`.
    fn spawn_background_catalog_refresh(&self) {
        let catalog = Arc::clone(&self.catalog);
        let cache_path = self.catalog_cache_path.clone();
        let _ = thread::Builder::new()
            .name("trflow-catalog-sync".to_string())
            .spawn(move || {
                if let Ok(updated) = fetch_and_cache_remote_catalog(&cache_path) {
                    if let Ok(mut guard) = catalog.write() {
                        *guard = updated;
                    }
                }
            });
    }

    /// Synchronously refreshes the model catalog from GitHub `catalog/models.json` on user request.
    pub fn refresh_remote_catalog(&self) -> Result<usize, String> {
        let updated = fetch_and_cache_remote_catalog(&self.catalog_cache_path)?;
        let count = updated.models.len();
        if let Ok(mut guard) = self.catalog.write() {
            *guard = updated;
        }
        Ok(count)
    }

    /// Returns the `llama-server.exe` installer.
    #[must_use]
    pub fn runtime(&self) -> &RuntimeManager {
        &self.runtime
    }

    /// Returns `true` while any model or the runtime is being downloaded.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.runtime.status().installing
            || self
                .downloads
                .lock()
                .is_ok_and(|d| d.values().any(|st| st.active))
    }

    /// Records the models started by a live reload. A selection made while the reload was running
    /// stays pending until it is loaded itself.
    pub fn mark_reloaded(&self, llm: &Path, rag: &Path) {
        self.set_active_llm_file(llm.to_string_lossy().into_owned());
        self.set_active_rag_file(rag.to_string_lossy().into_owned());
        for (pending, loaded) in [(&self.pending_llm_file, llm), (&self.pending_rag_file, rag)] {
            if let Ok(mut g) = pending.lock() {
                if g.as_deref().is_some_and(|p| self.llm_dir.join(p) == loaded) {
                    *g = None;
                }
            }
        }
    }

    /// Looks up a catalog spec by `id` in the live catalog.
    #[must_use]
    pub fn find_spec(&self, id: &str) -> Option<ModelCatalogSpec> {
        self.catalog
            .read()
            .ok()?
            .models
            .iter()
            .find(|m| m.id == id)
            .cloned()
    }

    /// Updates the displayed running active LLM path/filename (startup / tests).
    pub fn set_active_llm_file(&self, path_or_filename: String) {
        if let Ok(mut g) = self.active_llm_file.lock() {
            *g = path_or_filename;
        }
    }

    /// Updates the displayed running active RAG path/filename (startup / tests).
    pub fn set_active_rag_file(&self, path_or_filename: String) {
        if let Ok(mut g) = self.active_rag_file.lock() {
            *g = path_or_filename;
        }
    }

    /// Records an LLM selection that will take effect on next restart (clears if matching active).
    pub fn set_pending_llm_file(&self, path_or_filename: String) {
        let active_raw = self
            .active_llm_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let next = if path_or_filename.trim().is_empty()
            || same_model_selection(&self.llm_dir, &active_raw, &path_or_filename)
        {
            None
        } else {
            Some(path_or_filename)
        };
        if let Ok(mut g) = self.pending_llm_file.lock() {
            *g = next;
        }
    }

    /// Records a RAG selection that will take effect on next restart (clears if matching active).
    pub fn set_pending_rag_file(&self, path_or_filename: String) {
        let active_raw = self
            .active_rag_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let next = if path_or_filename.trim().is_empty()
            || same_model_selection(&self.llm_dir, &active_raw, &path_or_filename)
        {
            None
        } else {
            Some(path_or_filename)
        };
        if let Ok(mut g) = self.pending_rag_file.lock() {
            *g = next;
        }
    }

    /// Returns a per-artifact lock keyed by canonical filename (case-insensitive) to serialize
    /// download startup, final publication, and deletion.
    fn artifact_lock(&self, filename: &str) -> Arc<Mutex<()>> {
        let key = filename.to_ascii_lowercase();
        let mut map = self
            .artifact_locks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    /// Resolves the on-disk path (checking canonical filename first, then optional legacy alias).
    /// Rejects truncated or partial files by validating against `spec.expected_bytes`.
    /// Whether a model of this kind is in use or has been chosen already.
    pub fn has_model(&self, role: ModelRole) -> bool {
        let (active, pending) = match role {
            ModelRole::Llm => (&self.active_llm_file, &self.pending_llm_file),
            ModelRole::Rag => (&self.active_rag_file, &self.pending_rag_file),
        };
        let chosen = pending.lock().is_ok_and(|g| g.is_some());
        let active = active.lock().map(|g| g.clone()).unwrap_or_default();
        chosen
            || (!active.trim().is_empty()
                && (Path::new(&active).is_file() || self.llm_dir.join(&active).is_file()))
    }

    fn resolve_installed_file(&self, spec: &ModelCatalogSpec) -> Option<(PathBuf, String, u64)> {
        if validate_catalog_filename(&spec.filename).is_ok() {
            let primary = self.llm_dir.join(&spec.filename);
            if let Ok(meta) = fs::metadata(&primary) {
                if primary.is_file() && canonical_size_valid(meta.len(), spec.expected_bytes) {
                    return Some((primary, spec.filename.clone(), meta.len()));
                }
            }
        }
        if let Some(ref alias) = spec.alias_filename {
            if validate_catalog_filename(alias).is_ok() {
                let alt = self.llm_dir.join(alias);
                if let Ok(meta) = fs::metadata(&alt) {
                    if alt.is_file() && alias_size_valid(meta.len(), spec.expected_bytes) {
                        return Some((alt, alias.clone(), meta.len()));
                    }
                }
            }
        }
        None
    }

    /// Returns the actual filename to persist when selecting a catalog ID (alias-aware).
    #[must_use]
    pub fn effective_filename_for(&self, id: &str) -> Option<String> {
        let spec = self.find_spec(id)?;
        if let Some((_, fname, _)) = self.resolve_installed_file(&spec) {
            Some(fname)
        } else {
            Some(spec.filename)
        }
    }

    /// Returns whether a catalog ID is already present on disk.
    #[must_use]
    pub fn is_installed(&self, id: &str) -> bool {
        self.find_spec(id)
            .and_then(|spec| self.resolve_installed_file(&spec))
            .is_some()
    }

    /// Builds a fresh snapshot of all catalog models, custom local paths, disk presence, and downloads.
    #[must_use]
    pub fn snapshot(&self) -> ModelsSnapshot {
        let active_llm_raw = self
            .active_llm_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let active_rag_raw = self
            .active_rag_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let pending_llm_raw = self
            .pending_llm_file
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let pending_rag_raw = self
            .pending_rag_file
            .lock()
            .ok()
            .and_then(|g| g.clone());

        let active_llm_name = file_basename(&active_llm_raw);
        let active_rag_name = file_basename(&active_rag_raw);
        let pending_llm_name = pending_llm_raw.as_deref().map(file_basename);
        let pending_rag_name = pending_rag_raw.as_deref().map(file_basename);

        let dl_map = self
            .downloads
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let cat = self
            .catalog
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| load_embedded_catalog());

        let mut any_catalog_llm_active = false;
        let mut any_catalog_rag_active = false;
        let mut any_catalog_llm_pending = false;
        let mut any_catalog_rag_pending = false;

        let models: Vec<ModelItemStatus> = cat
            .models
            .iter()
            .map(|spec| {
                let installed_hit = self.resolve_installed_file(spec);
                let installed = installed_hit.is_some();
                let installed_bytes = installed_hit.as_ref().map_or(0, |(_, _, b)| *b);
                let matches_spec = |name: &str| -> bool {
                    name.eq_ignore_ascii_case(&spec.filename)
                        || spec
                            .alias_filename
                            .as_deref()
                            .is_some_and(|a| name.eq_ignore_ascii_case(a))
                };
                let active = match spec.role {
                    ModelRole::Llm => {
                        let a = installed && matches_spec(&active_llm_name);
                        if a {
                            any_catalog_llm_active = true;
                        }
                        a
                    }
                    ModelRole::Rag => {
                        let a = installed && matches_spec(&active_rag_name);
                        if a {
                            any_catalog_rag_active = true;
                        }
                        a
                    }
                };
                let pending_restart = match spec.role {
                    ModelRole::Llm => {
                        let p = !active
                            && pending_llm_name
                                .as_deref()
                                .is_some_and(matches_spec);
                        if p {
                            any_catalog_llm_pending = true;
                        }
                        p
                    }
                    ModelRole::Rag => {
                        let p = !active
                            && pending_rag_name
                                .as_deref()
                                .is_some_and(matches_spec);
                        if p {
                            any_catalog_rag_pending = true;
                        }
                        p
                    }
                };

                let (downloading, progress_pct, speed_mb_s, error) =
                    if let Some(dl) = dl_map.get(&spec.id) {
                        let pct = if dl.expected_bytes > 0 {
                            ((dl.downloaded_bytes as f64 / dl.expected_bytes as f64) * 100.0)
                                .clamp(0.0, 99.9) as f32
                        } else {
                            0.0
                        };
                        (
                            dl.active,
                            if installed { 100.0 } else { pct },
                            dl.speed_mb_s,
                            dl.error.clone(),
                        )
                    } else {
                        (false, if installed { 100.0 } else { 0.0 }, 0.0, None)
                    };

                ModelItemStatus {
                    id: spec.id.clone(),
                    family_id: spec.family_id.clone(),
                    family_name: spec.family_name.clone(),
                    name: spec.name.clone(),
                    subtitle: spec.subtitle.clone(),
                    badge: spec.badge.clone(),
                    quant: spec.quant.clone(),
                    quant_note: spec.quant_note.clone(),
                    recommended: spec.recommended,
                    role: spec.role,
                    filename: spec.filename.clone(),
                    vram_hint: spec.vram_hint.clone(),
                    license_note: spec.license_note.clone(),
                    expected_mb: spec.expected_bytes / (1024 * 1024),
                    installed,
                    installed_mb: installed_bytes / (1024 * 1024),
                    active,
                    pending_restart,
                    downloading,
                    progress_pct,
                    speed_mb_s,
                    error,
                }
            })
            .collect();

        let custom_llm_path = if !any_catalog_llm_pending
            && pending_llm_raw
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty() && Path::new(p).is_file())
        {
            pending_llm_raw.clone()
        } else if !any_catalog_llm_active
            && !active_llm_raw.trim().is_empty()
            && Path::new(&active_llm_raw).is_file()
        {
            Some(active_llm_raw.clone())
        } else {
            None
        };
        let custom_rag_path = if !any_catalog_rag_pending
            && pending_rag_raw
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty() && Path::new(p).is_file())
        {
            pending_rag_raw.clone()
        } else if !any_catalog_rag_active
            && !active_rag_raw.trim().is_empty()
            && Path::new(&active_rag_raw).is_file()
        {
            Some(active_rag_raw.clone())
        } else {
            None
        };

        ModelsSnapshot {
            llm_dir: self.llm_dir.display().to_string(),
            llama_server_present: self.runtime.is_present(),
            runtime: self.runtime.status(),
            catalog_source: cat.source,
            catalog_updated_at: cat.updated_at,
            active_llm_file: active_llm_name,
            active_rag_file: active_rag_name,
            pending_llm_file: pending_llm_name,
            pending_rag_file: pending_rag_name,
            custom_llm_path,
            custom_rag_path,
            models,
        }
    }

    /// Starts a resumable background Hugging Face download via Windows built-in `curl.exe`.
    pub fn start_download(&self, id: &str) -> Result<(), String> {
        let spec = self
            .find_spec(id)
            .ok_or_else(|| format!("Bilinmeyen model kimliği: {id}"))?;
        validate_catalog_filename(&spec.filename)?;
        validate_catalog_url(&spec.url)?;

        let artifact_lock = self.artifact_lock(&spec.filename);
        let _artifact_guard = artifact_lock
            .lock()
            .map_err(|_| "Model dosya kilidi alınamadı".to_string())?;

        if self.resolve_installed_file(&spec).is_some() {
            return Ok(());
        }
        let final_path = self.llm_dir.join(&spec.filename);
        fs::create_dir_all(&self.llm_dir)
            .map_err(|e| format!("Model klasörü oluşturulamadı: {e}"))?;

        let part_name = part_filename_for(&spec);
        let part_path = self.llm_dir.join(&part_name);

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut map = self
                .downloads
                .lock()
                .map_err(|_| "Model indirme kilidi alınamadı".to_string())?;
            if let Some(existing) = map.get(id) {
                if existing.active {
                    return Ok(());
                }
            }
            cleanup_stale_part_files(&self.llm_dir, &spec.filename, &part_name)?;
            map.insert(
                id.to_string(),
                DownloadState {
                    active: true,
                    downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
                    expected_bytes: spec.expected_bytes,
                    speed_mb_s: 0.0,
                    error: None,
                    cancel_flag: Arc::clone(&cancel_flag),
                },
            );
        }

        if let Some(prev) = self.workers.lock().ok().and_then(|mut w| w.remove(id)) {
            let _ = prev.join();
        }

        let url = spec.url.clone();
        let model_id = spec.id.clone();
        let expected_bytes = spec.expected_bytes;
        let expected_sha256 = spec.sha256.clone();
        let downloads = Arc::clone(&self.downloads);
        let worker_artifact_lock = Arc::clone(&artifact_lock);

        let spawn_res = thread::Builder::new()
            .name(format!("trflow-dl-{}", spec.id))
            .spawn(move || {
                let finish = || {
                    let published = publish_download(
                        &part_path,
                        &final_path,
                        expected_bytes,
                        expected_sha256.as_deref(),
                        &worker_artifact_lock,
                        &cancel_flag,
                    );
                    match published {
                        Ok(done) => {
                            info!(model = %model_id, done, "Model download finished");
                            if let Ok(mut g) = downloads.lock() {
                                g.remove(&model_id);
                            }
                        }
                        Err(msg) => {
                            warn!(model = %model_id, "{msg}");
                            set_dl_error(&downloads, &model_id, msg);
                        }
                    }
                };

                // Cancelled while the finished file was being checked: only the check is left.
                if expected_bytes > 0
                    && fs::metadata(&part_path).is_ok_and(|m| m.len() == expected_bytes)
                {
                    finish();
                    return;
                }

                info!(model = %model_id, url = %url, "Starting background GGUF download");
                let mut cmd = Command::new("curl.exe");
                cmd.args([
                    "-L",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--continue-at",
                    "-",
                    "-o",
                ])
                .arg(&part_path)
                .arg("--")
                .arg(&url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());

                #[cfg(windows)]
                {
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }

                let mut child = match cmd.spawn() {
                    Ok(c) => c,
                    Err(e) => {
                        set_dl_error(
                            &downloads,
                            &model_id,
                            format!("curl.exe başlatılamadı: {e}"),
                        );
                        return;
                    }
                };

                let mut last_bytes = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                let mut last_tick = Instant::now();

                loop {
                    if cancel_flag.load(Ordering::Acquire) {
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Ok(mut g) = downloads.lock() {
                            g.remove(&model_id);
                        }
                        info!(model = %model_id, "Model download cancelled by user");
                        return;
                    }

                    let cur_bytes = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                    let elapsed = last_tick.elapsed().as_secs_f32().max(0.1);
                    let delta = cur_bytes.saturating_sub(last_bytes);
                    let speed = (delta as f32 / (1024.0 * 1024.0)) / elapsed;
                    last_bytes = cur_bytes;
                    last_tick = Instant::now();

                    if let Ok(mut g) = downloads.lock() {
                        if let Some(st) = g.get_mut(&model_id) {
                            st.downloaded_bytes = cur_bytes;
                            st.expected_bytes = expected_bytes.max(cur_bytes);
                            st.speed_mb_s = (speed * 10.0).round() / 10.0;
                        }
                    }

                    match child.try_wait() {
                        Ok(Some(status)) => {
                            if status.success() {
                                finish();
                            } else {
                                let msg = format!(
                                    "İndirme başarısız (kod {:?}). İnternet bağlantını kontrol edip tekrar dene.",
                                    status.code()
                                );
                                warn!(model = %model_id, "{msg}");
                                set_dl_error(&downloads, &model_id, msg);
                            }
                            return;
                        }
                        Ok(None) => thread::sleep(Duration::from_millis(300)),
                        Err(e) => {
                            set_dl_error(
                                &downloads,
                                &model_id,
                                format!("İndirme izleme hatası: {e}"),
                            );
                            return;
                        }
                    }
                }
            });

        match spawn_res {
            Ok(handle) => {
                if let Ok(mut w) = self.workers.lock() {
                    w.insert(id.to_string(), handle);
                }
                Ok(())
            }
            Err(e) => {
                if let Ok(mut g) = self.downloads.lock() {
                    g.remove(id);
                }
                Err(format!("İndirme iş parçacığı başlatılamadı: {e}"))
            }
        }
    }

    /// Cancels an active download (keeping `.part` so a later retry resumes cleanly).
    pub fn cancel_download(&self, id: &str) {
        if let Ok(g) = self.downloads.lock() {
            if let Some(st) = g.get(id) {
                st.cancel_flag.store(true, Ordering::Release);
            }
        }
    }

    /// Deletes a downloaded GGUF (and any matching/stale `.part` or alias files) from disk.
    /// Cancels and waits for any active download worker to exit and release file handles first.
    pub fn delete_model(&self, id: &str) -> Result<(), String> {
        let spec = self
            .find_spec(id)
            .ok_or_else(|| format!("Bilinmeyen model kimliği: {id}"))?;
        validate_catalog_filename(&spec.filename)?;
        if let Some(ref alias) = spec.alias_filename {
            validate_catalog_filename(alias)?;
        }

        let artifact_lock = self.artifact_lock(&spec.filename);
        let _artifact_guard = loop {
            self.cancel_download(id);
            let handle = self.workers.lock().ok().and_then(|mut w| w.remove(id));
            if let Some(h) = handle {
                let _ = h.join();
            }
            let guard = artifact_lock
                .lock()
                .map_err(|_| "Model dosya kilidi alınamadı".to_string())?;
            let still_has_worker = self
                .workers
                .lock()
                .ok()
                .is_some_and(|w| w.contains_key(id));
            let still_active = self
                .downloads
                .lock()
                .ok()
                .is_some_and(|d| d.get(id).is_some_and(|st| st.active));
            if !still_has_worker && !still_active {
                break guard;
            }
            drop(guard);
        };

        if let Ok(mut d) = self.downloads.lock() {
            d.remove(id);
        }

        let mut errors: Vec<String> = Vec::new();
        if let Err(e) = remove_all_part_files(&self.llm_dir, &spec.filename) {
            errors.push(e);
        }

        let final_path = self.llm_dir.join(&spec.filename);
        if let Err(e) = remove_file_ignoring_not_found(&final_path) {
            errors.push(format!("{}: {e}", spec.filename));
        }

        if let Some(ref alias) = spec.alias_filename {
            let alt = self.llm_dir.join(alias);
            if let Err(e) = remove_file_ignoring_not_found(&alt) {
                errors.push(format!("{alias}: {e}"));
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "Model silinemedi (kullanımda olabilir): {}",
                errors.join("; ")
            ))
        }
    }
}

/// Validates that a catalog model filename (or alias) is a safe single `.gguf` basename.
fn validate_catalog_filename(name: &str) -> Result<(), String> {
    if name.is_empty() || name.trim() != name {
        return Err("Geçersiz katalog dosya adı: boş veya kenar boşluklu".to_string());
    }
    if name.chars().any(char::is_control) {
        return Err(format!("Geçersiz katalog dosya adı (kontrol karakteri): {name}"));
    }
    if name.contains('/') || name.contains('\\') || name.contains(':') || name.contains("..") {
        return Err(format!("Güvensiz katalog dosya yolu reddedildi: {name}"));
    }
    let path = Path::new(name);
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => {
            return Err(format!(
                "Katalog dosya adı yalnızca tek bir dosya adı olmalıdır: {name}"
            ));
        }
    }
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || name.len() <= 5 {
        return Err(format!(
            "Katalog dosya adı geçerli bir .gguf uzantısına sahip olmalıdır: {name}"
        ));
    }
    Ok(())
}

/// Validates that a catalog download URL uses HTTPS on the allowed Hugging Face origin
/// and cannot be interpreted as a `curl.exe` CLI flag.
fn validate_catalog_url(url: &str) -> Result<(), String> {
    if url.is_empty() {
        return Err("Katalog indirme URL'si boş".to_string());
    }
    if url.starts_with('-') {
        return Err(format!("Güvensiz katalog URL'si ('-' ile başlayamaz): {url}"));
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!(
            "Güvensiz katalog URL'si (boşluk/kontrol karakteri içeriyor): {url}"
        ));
    }
    const ALLOWED_PREFIX: &str = "https://huggingface.co/";
    if !url.starts_with(ALLOWED_PREFIX) {
        return Err(format!(
            "Yalnızca https://huggingface.co/ kaynaklı URL'lere izin verilir: {url}"
        ));
    }
    let rest = &url[ALLOWED_PREFIX.len()..];
    if rest.is_empty() || rest.starts_with('/') || rest.starts_with('?') || rest.starts_with('#') {
        return Err(format!("Eksik Hugging Face dosya yolu: {url}"));
    }
    Ok(())
}

/// Deterministic 64-bit FNV-1a fingerprint binding a `.part` file to `(url, expected_bytes)`.
fn artifact_fingerprint(url: &str, expected_bytes: u64) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for &b in url.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(FNV_PRIME);
    for b in expected_bytes.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("{hash:016x}")
}

/// Returns the fingerprinted partial download filename `<filename>.<hash>.part`.
fn part_filename_for(spec: &ModelCatalogSpec) -> String {
    let fp = artifact_fingerprint(&spec.url, spec.expected_bytes);
    format!("{}.{fp}.part", spec.filename)
}

/// Validates on-disk size for a canonical `spec.filename` artifact.
fn canonical_size_valid(actual_bytes: u64, expected_bytes: u64) -> bool {
    if expected_bytes > 0 {
        actual_bytes == expected_bytes
    } else {
        actual_bytes > 10 * 1024 * 1024
    }
}

/// Validates on-disk size for a legacy `spec.alias_filename` artifact.
fn alias_size_valid(actual_bytes: u64, expected_bytes: u64) -> bool {
    if expected_bytes > 0 {
        let min_bytes = (expected_bytes.saturating_mul(9) / 10)
            .min(expected_bytes)
            .max(100 * 1024 * 1024);
        actual_bytes >= min_bytes
    } else {
        actual_bytes > 100 * 1024 * 1024
    }
}

/// Checks a finished download and moves it into place. Returns `Ok(false)` if it was cancelled, in
/// which case the partial file is kept. The checksum of a multi-gigabyte file takes a while, so it
/// is computed before taking the artifact lock and stops when the download is cancelled.
fn publish_download(
    part_path: &Path,
    final_path: &Path,
    expected_bytes: u64,
    expected_sha256: Option<&str>,
    artifact_lock: &Mutex<()>,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let actual_bytes = fs::metadata(part_path)
        .map_err(|e| format!("İndirilen geçici dosya okunamadı: {e}"))?
        .len();
    if !canonical_size_valid(actual_bytes, expected_bytes) {
        return Err(format!(
            "İndirilen dosya boyutu beklenenle uyuşmuyor ({actual_bytes} / {expected_bytes} bayt). Dosya bozuk veya eksik olabilir."
        ));
    }
    if let Some(expected) = expected_sha256 {
        let Some(actual) = sha256_file_cancellable(part_path, cancel)? else {
            return Ok(false);
        };
        if !actual.eq_ignore_ascii_case(expected.trim()) {
            let _ = fs::remove_file(part_path);
            return Err(
                "İndirilen model doğrulanamadı (SHA-256 uyuşmuyor). Dosya silindi, tekrar dene."
                    .to_string(),
            );
        }
    }

    let _publish_guard = artifact_lock.lock().unwrap_or_else(|e| e.into_inner());
    if cancel.load(Ordering::Acquire) {
        return Ok(false);
    }
    remove_file_ignoring_not_found(final_path)
        .map_err(|e| format!("Eski model dosyası kaldırılamadı: {e}"))?;
    fs::rename(part_path, final_path).map_err(|e| format!("Dosya taşınamadı: {e}"))?;
    Ok(true)
}

fn file_basename(raw: &str) -> String {
    Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw)
        .to_string()
}

fn same_model_selection(llm_dir: &Path, active_raw: &str, candidate: &str) -> bool {
    let a = active_raw.trim();
    let c = candidate.trim();
    if a.is_empty() || c.is_empty() {
        return false;
    }
    if a.eq_ignore_ascii_case(c) {
        return true;
    }
    let a_path = if Path::new(a).is_absolute() {
        PathBuf::from(a)
    } else {
        llm_dir.join(a)
    };
    let c_path = if Path::new(c).is_absolute() {
        PathBuf::from(c)
    } else {
        llm_dir.join(c)
    };
    a_path
        .to_string_lossy()
        .eq_ignore_ascii_case(&c_path.to_string_lossy())
}

fn is_part_file_for(entry_name: &str, canonical_filename: &str) -> bool {
    let entry_lower = entry_name.to_ascii_lowercase();
    let canon_lower = canonical_filename.to_ascii_lowercase();
    if entry_lower == format!("{canon_lower}.part") {
        return true;
    }
    entry_lower.starts_with(&format!("{canon_lower}.")) && entry_lower.ends_with(".part")
}

fn remove_file_ignoring_not_found(path: &Path) -> Result<(), std::io::Error> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Removes stale `.part` files belonging to `canonical_filename` whose name does not match `keep_part_name`.
fn cleanup_stale_part_files(
    llm_dir: &Path,
    canonical_filename: &str,
    keep_part_name: &str,
) -> Result<(), String> {
    let entries = match fs::read_dir(llm_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("Model klasörü okunamadı: {e}")),
    };
    let mut errors = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_part_file_for(&name, canonical_filename) && !name.eq_ignore_ascii_case(keep_part_name) {
            if let Err(e) = remove_file_ignoring_not_found(&entry.path()) {
                errors.push(format!("{name}: {e}"));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Eski kısmi indirme dosyaları temizlenemedi: {}",
            errors.join("; ")
        ))
    }
}

/// Removes all `.part` files belonging to `canonical_filename` (both fingerprinted and legacy).
fn remove_all_part_files(llm_dir: &Path, canonical_filename: &str) -> Result<(), String> {
    let entries = match fs::read_dir(llm_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("Model klasörü okunamadı: {e}")),
    };
    let mut errors = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_part_file_for(&name, canonical_filename) {
            if let Err(e) = remove_file_ignoring_not_found(&entry.path()) {
                errors.push(format!("{name}: {e}"));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

fn parse_catalog_json(raw: &str) -> Result<ModelCatalogFile, String> {
    let parsed: ModelCatalogFile =
        serde_json::from_str(raw).map_err(|e| format!("Katalog JSON hatası: {e}"))?;
    if parsed.models.is_empty() {
        return Err("Katalog boş".to_string());
    }
    for model in &parsed.models {
        if model.id.trim().is_empty() {
            return Err("Katalog model kimliği boş".to_string());
        }
        validate_catalog_filename(&model.filename)?;
        if let Some(ref alias) = model.alias_filename {
            validate_catalog_filename(alias)?;
        }
        validate_catalog_url(&model.url)?;
    }
    Ok(parsed)
}

fn load_embedded_catalog() -> LoadedCatalog {
    let parsed = parse_catalog_json(EMBEDDED_CATALOG_JSON).expect("embedded catalog/models.json");
    LoadedCatalog {
        source: "yerleşik".to_string(),
        updated_at: parsed.updated_at,
        models: parsed.models,
    }
}

/// The list this version came with if it is newer than `other`, e.g. right after an update while
/// GitHub still has the list of the version before.
fn not_older_than_own(other: LoadedCatalog) -> LoadedCatalog {
    let own = load_embedded_catalog();
    // Dates like 2026-12-25 sort as text.
    if other.updated_at < own.updated_at {
        own
    } else {
        other
    }
}

fn load_initial_catalog(cache_path: &Path) -> LoadedCatalog {
    // 1. Local editable `catalog/models.json` beside the app (if user/dev placed one)
    let local_override = crate::settings::resolve_app_path("catalog/models.json");
    if local_override.is_file() {
        if let Ok(raw) = fs::read_to_string(&local_override) {
            if let Ok(parsed) = parse_catalog_json(&raw) {
                return LoadedCatalog {
                    source: "yerel".to_string(),
                    updated_at: parsed.updated_at,
                    models: parsed.models,
                };
            }
        }
    }

    // 2. Cached remote catalog in %LOCALAPPDATA%\TrAutocomplete\models_catalog.json
    if cache_path.is_file() {
        if let Ok(raw) = fs::read_to_string(cache_path) {
            if let Ok(parsed) = parse_catalog_json(&raw) {
                return not_older_than_own(LoadedCatalog {
                    source: "önbellek".to_string(),
                    updated_at: parsed.updated_at,
                    models: parsed.models,
                });
            }
        }
    }

    // 3. Embedded compile-time fallback
    load_embedded_catalog()
}

fn fetch_and_cache_remote_catalog(cache_path: &Path) -> Result<LoadedCatalog, String> {
    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-fsSL",
        "--max-time",
        "8",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--",
        REMOTE_CATALOG_URL,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd
        .output()
        .map_err(|e| format!("Katalog indirilemedi: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "Uzak katalog erişilemedi (kod {:?})",
            output.status.code()
        ));
    }

    let raw = String::from_utf8_lossy(&output.stdout).into_owned();
    let parsed = parse_catalog_json(&raw)?;

    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = cache_path.with_extension("json.tmp");
    if fs::write(&tmp, raw.as_bytes()).is_ok() {
        let _ = fs::rename(&tmp, cache_path);
    }

    info!(
        count = parsed.models.len(),
        updated_at = %parsed.updated_at,
        "Synced live model catalog from GitHub"
    );
    Ok(not_older_than_own(LoadedCatalog {
        source: "güncel".to_string(),
        updated_at: parsed.updated_at,
        models: parsed.models,
    }))
}

/// Opens the native Windows File Explorer open-file dialog filtered to `*.gguf` files.
/// Zero external crates; runs directly via `comdlg32.dll::GetOpenFileNameW`.
#[cfg(windows)]
#[must_use]
pub fn pick_local_gguf_dialog(title: &str) -> Option<PathBuf> {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct OpenFileNameW {
        lStructSize: u32,
        hwndOwner: isize,
        hInstance: isize,
        lpstrFilter: *const u16,
        lpstrCustomFilter: *mut u16,
        nMaxCustFilter: u32,
        nFilterIndex: u32,
        lpstrFile: *mut u16,
        nMaxFile: u32,
        lpstrFileTitle: *mut u16,
        nMaxFileTitle: u32,
        lpstrInitialDir: *const u16,
        lpstrTitle: *const u16,
        Flags: u32,
        nFileOffset: u16,
        nFileExtension: u16,
        lpstrDefExt: *const u16,
        lCustData: isize,
        lpfnHook: isize,
        lpTemplateName: *const u16,
        pvReserved: *mut core::ffi::c_void,
        dwReserved: u32,
        FlagsEx: u32,
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
    }

    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;

    let filter: Vec<u16> = "GGUF Modelleri (*.gguf)\0*.gguf\0Tüm Dosyalar (*.*)\0*.*\0\0"
        .encode_utf16()
        .collect();
    let title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let mut file_buf = vec![0u16; 4096];

    let mut ofn = OpenFileNameW {
        lStructSize: std::mem::size_of::<OpenFileNameW>() as u32,
        hwndOwner: 0,
        hInstance: 0,
        lpstrFilter: filter.as_ptr(),
        lpstrCustomFilter: std::ptr::null_mut(),
        nMaxCustFilter: 0,
        nFilterIndex: 1,
        lpstrFile: file_buf.as_mut_ptr(),
        nMaxFile: file_buf.len() as u32,
        lpstrFileTitle: std::ptr::null_mut(),
        nMaxFileTitle: 0,
        lpstrInitialDir: std::ptr::null(),
        lpstrTitle: title_w.as_ptr(),
        Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        nFileOffset: 0,
        nFileExtension: 0,
        lpstrDefExt: std::ptr::null(),
        lCustData: 0,
        lpfnHook: 0,
        lpTemplateName: std::ptr::null(),
        pvReserved: std::ptr::null_mut(),
        dwReserved: 0,
        FlagsEx: 0,
    };

    let ok = unsafe { GetOpenFileNameW(&mut ofn) };
    if ok == 0 {
        return None;
    }
    let len = file_buf
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(file_buf.len());
    let path_str = String::from_utf16_lossy(&file_buf[..len]);
    let p = PathBuf::from(path_str);
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

#[cfg(not(windows))]
#[must_use]
pub fn pick_local_gguf_dialog(_title: &str) -> Option<PathBuf> {
    None
}

fn set_dl_error(downloads: &Arc<Mutex<HashMap<String, DownloadState>>>, id: &str, msg: String) {
    if let Ok(mut g) = downloads.lock() {
        if let Some(st) = g.get_mut(id) {
            st.active = false;
            st.speed_mb_s = 0.0;
            st.error = Some(msg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn only_the_first_model_is_chosen_by_itself() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &dir.path().join("yok.gguf"),
            Path::new(""),
        );
        assert!(!mgr.has_model(ModelRole::Llm) && !mgr.has_model(ModelRole::Rag));
        mgr.set_pending_llm_file("inen.gguf".into());
        assert!(mgr.has_model(ModelRole::Llm) && !mgr.has_model(ModelRole::Rag));
        fs::write(dir.path().join("var.gguf"), b"x").unwrap();
        mgr.set_active_rag_file("var.gguf".into());
        assert!(mgr.has_model(ModelRole::Rag));
    }

    #[test]
    fn catalog_exposes_all_llm_and_rag_quantizations_and_detects_active_pending_and_custom() {
        let dir = tempdir().expect("tempdir");
        let parsed = parse_catalog_json(EMBEDDED_CATALOG_JSON).expect("embedded catalog");
        let bilge_spec = parsed
            .models
            .iter()
            .find(|m| m.id == "bilge-5b-iq4xs")
            .unwrap();
        let rag_spec = parsed
            .models
            .iter()
            .find(|m| m.id == "bilge-1b-rag-q4km")
            .unwrap();

        let bilge_path = dir.path().join(&bilge_spec.filename);
        let f = fs::File::create(&bilge_path).expect("create");
        f.set_len(bilge_spec.expected_bytes).expect("set_len");

        let rag_alias_name = rag_spec.alias_filename.as_deref().unwrap();
        let rag_alias = dir.path().join(rag_alias_name);
        let rf = fs::File::create(&rag_alias).expect("create rag");
        rf.set_len(rag_spec.expected_bytes).expect("set_len rag");

        let mgr = ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &bilge_path,
            &rag_alias,
        );
        let snap = mgr.snapshot();
        assert_eq!(
            snap.models.iter().filter(|m| m.role == ModelRole::Llm).count(),
            8
        );
        assert_eq!(
            snap.models.iter().filter(|m| m.role == ModelRole::Rag).count(),
            6
        );
        assert!(snap.custom_llm_path.is_none());
        assert!(snap.pending_llm_file.is_none());
        assert!(snap.pending_rag_file.is_none());

        let bilge = snap.models.iter().find(|m| m.id == "bilge-5b-iq4xs").unwrap();
        assert!(bilge.installed);
        assert!(bilge.active);
        assert!(!bilge.pending_restart);

        let rag = snap.models.iter().find(|m| m.id == "bilge-1b-rag-q4km").unwrap();
        assert!(rag.installed);
        assert!(rag.active);
        assert!(!rag.pending_restart);

        // Selecting a different model marks it pending_restart without overwriting running active
        let kumru_spec = parsed
            .models
            .iter()
            .find(|m| m.id == "kumru-2b-q4km")
            .unwrap();
        mgr.set_pending_llm_file(kumru_spec.filename.clone());
        let snap_pending = mgr.snapshot();
        assert_eq!(
            snap_pending.pending_llm_file.as_deref(),
            Some(kumru_spec.filename.as_str())
        );
        let bilge_after = snap_pending
            .models
            .iter()
            .find(|m| m.id == "bilge-5b-iq4xs")
            .unwrap();
        assert!(bilge_after.active);
        assert!(!bilge_after.pending_restart);
        let kumru_after = snap_pending
            .models
            .iter()
            .find(|m| m.id == "kumru-2b-q4km")
            .unwrap();
        assert!(!kumru_after.active);
        assert!(kumru_after.pending_restart);

        // Re-selecting the running active model clears pending_llm_file
        mgr.set_pending_llm_file(bilge_spec.filename.clone());
        let snap_cleared = mgr.snapshot();
        assert!(snap_cleared.pending_llm_file.is_none());

        // Switching to a custom arbitrary local .gguf surfaces custom_llm_path cleanly
        let custom_path = dir.path().join("my-custom-qwen3.gguf");
        fs::write(&custom_path, b"gguf").expect("write custom");
        mgr.set_active_llm_file(custom_path.to_string_lossy().into_owned());
        let snap2 = mgr.snapshot();
        assert_eq!(
            snap2.custom_llm_path.as_deref(),
            Some(custom_path.to_string_lossy().as_ref())
        );
    }

    #[test]
    fn reload_keeps_a_selection_made_meanwhile() {
        let dir = tempdir().expect("tempdir");
        let mgr = ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            Path::new(""),
            Path::new(""),
        );
        mgr.set_pending_llm_file("yeni.gguf".to_string());
        mgr.set_pending_rag_file("rag.gguf".to_string());
        mgr.mark_reloaded(&dir.path().join("eski.gguf"), &dir.path().join("rag.gguf"));
        let snap = mgr.snapshot();
        assert_eq!(snap.active_llm_file, "eski.gguf");
        assert_eq!(snap.pending_llm_file.as_deref(), Some("yeni.gguf"));
        assert_eq!(snap.pending_rag_file, None);
        mgr.mark_reloaded(&dir.path().join("yeni.gguf"), &dir.path().join("rag.gguf"));
        assert_eq!(mgr.snapshot().pending_llm_file, None);
    }

    #[test]
    fn finished_downloads_are_verified_without_holding_the_lock() {
        const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let dir = tempdir().expect("tempdir");
        let (part, done) = (dir.path().join("m.part"), dir.path().join("m.gguf"));
        let lock = Mutex::new(());
        let (run, stop) = (AtomicBool::new(false), AtomicBool::new(true));
        let write = |bytes: &[u8]| fs::write(&part, bytes).unwrap();

        // Cancelled: the finished part file stays for the next attempt.
        write(b"abc");
        assert_eq!(publish_download(&part, &done, 3, Some(ABC), &lock, &stop), Ok(false));
        assert!(part.exists() && !done.exists());

        // A wrong checksum is found even while something else holds the lock.
        write(b"abd");
        {
            let _held = lock.lock().unwrap();
            assert!(publish_download(&part, &done, 3, Some(ABC), &lock, &run).is_err());
        }
        assert!(!part.exists());

        write(b"abcd");
        assert!(publish_download(&part, &done, 3, Some(ABC), &lock, &run).is_err());
        write(b"abc");
        assert_eq!(publish_download(&part, &done, 3, Some(ABC), &lock, &run), Ok(true));
        assert!(!part.exists() && done.exists());
    }

    #[test]
    fn truncated_gguf_files_are_not_treated_as_installed() {
        let dir = tempdir().expect("tempdir");
        let parsed = parse_catalog_json(EMBEDDED_CATALOG_JSON).expect("embedded catalog");
        let bilge_spec = parsed
            .models
            .iter()
            .find(|m| m.id == "bilge-5b-iq4xs")
            .unwrap();
        let rag_spec = parsed
            .models
            .iter()
            .find(|m| m.id == "bilge-1b-rag-q4km")
            .unwrap();

        // 12 MiB truncated canonical and alias files must be rejected
        let bilge_path = dir.path().join(&bilge_spec.filename);
        let f = fs::File::create(&bilge_path).expect("create");
        f.set_len(12 * 1024 * 1024).expect("set_len");

        let rag_alias = dir
            .path()
            .join(rag_spec.alias_filename.as_deref().unwrap());
        let rf = fs::File::create(&rag_alias).expect("create rag");
        rf.set_len(12 * 1024 * 1024).expect("set_len rag");

        let mgr = ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &bilge_path,
            &rag_alias,
        );
        assert!(!mgr.is_installed("bilge-5b-iq4xs"));
        assert!(!mgr.is_installed("bilge-1b-rag-q4km"));
    }

    #[test]
    fn catalog_validation_rejects_unsafe_paths_and_urls() {
        for bad_name in [
            "",
            "   ",
            "../evil.gguf",
            "..\\evil.gguf",
            "sub/model.gguf",
            "sub\\model.gguf",
            "C:model.gguf",
            "C:\\Windows\\model.gguf",
            "model.exe",
            ".gguf",
            "model.gguf.bak",
            "model\n.gguf",
        ] {
            assert!(
                validate_catalog_filename(bad_name).is_err(),
                "expected filename rejection for {bad_name:?}"
            );
        }
        assert!(validate_catalog_filename("valid-model-Q4_K_M.gguf").is_ok());

        for bad_url in [
            "",
            "-o",
            "--config=evil",
            "http://huggingface.co/org/repo/resolve/main/a.gguf",
            "file:///C:/Windows/win.ini",
            "https://evil.example/model.gguf",
            "https://huggingface.co@evil.example/model.gguf",
            "https://huggingface.co/",
            "https://huggingface.co/org/repo/model.gguf --output evil",
            "https://huggingface.co/org/repo/model.gguf\n",
        ] {
            assert!(
                validate_catalog_url(bad_url).is_err(),
                "expected URL rejection for {bad_url:?}"
            );
        }
        assert!(
            validate_catalog_url(
                "https://huggingface.co/ulanvamos/repo/resolve/main/model.gguf"
            )
            .is_ok()
        );

        // parse_catalog_json rejects malicious alias_filename and URL
        let bad_json = EMBEDDED_CATALOG_JSON.replace(
            "ulanvamos-bilge-1b-rag-Q4_K_M.gguf",
            "..\\\\..\\\\evil.gguf",
        );
        assert!(parse_catalog_json(&bad_json).is_err());

        let bad_url_json = EMBEDDED_CATALOG_JSON.replace(
            "https://huggingface.co/",
            "http://huggingface.co/",
        );
        assert!(parse_catalog_json(&bad_url_json).is_err());
    }

    #[test]
    fn an_older_list_from_github_does_not_replace_the_one_in_the_app() {
        let own = load_embedded_catalog();
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("models_catalog.json");
        let with_date = |date: &str| {
            let raw = EMBEDDED_CATALOG_JSON
                .replace(&own.updated_at, date)
                .replace("TRFlow-Bilge", "Eski-Bilge");
            fs::write(&cache, raw).unwrap();
            load_initial_catalog(&cache)
        };
        assert_eq!(with_date("2026-12-23").source, "yerleşik");
        // A correction published on the same day or later does.
        assert_eq!(with_date(&own.updated_at).source, "önbellek");
        assert!(with_date("2027-01-02").models[0].name.starts_with("Eski-Bilge"));
    }

    #[test]
    fn every_large_model_is_named_and_trimmed_for_tr_flow() {
        for model in load_embedded_catalog().models {
            assert!(model.name.starts_with("TRFlow-"), "{}", model.name);
            assert!(model.role != ModelRole::Llm || model.name.contains(" WSP "), "{}", model.name);
            assert!(model.url.contains("/ulanvamos/TRFlow-"), "{}", model.url);
        }
    }

    #[test]
    fn part_fingerprint_and_cleanup_handle_stale_and_delete_model() {
        let dir = tempdir().expect("tempdir");
        let parsed = parse_catalog_json(EMBEDDED_CATALOG_JSON).expect("embedded catalog");
        let spec = parsed
            .models
            .iter()
            .find(|m| m.id == "bilge-1b-rag-q4km")
            .unwrap();

        let fp1 = artifact_fingerprint(&spec.url, spec.expected_bytes);
        let fp2 = artifact_fingerprint(&spec.url, spec.expected_bytes + 1);
        assert_eq!(fp1.len(), 16);
        assert_ne!(fp1, fp2);

        let keep_name = part_filename_for(spec);
        let keep_path = dir.path().join(&keep_name);
        let stale_hashed = dir
            .path()
            .join(format!("{}.{fp2}.part", spec.filename));
        let stale_legacy = dir.path().join(format!("{}.part", spec.filename));

        fs::write(&keep_path, b"keep").unwrap();
        fs::write(&stale_hashed, b"stale1").unwrap();
        fs::write(&stale_legacy, b"stale2").unwrap();

        cleanup_stale_part_files(dir.path(), &spec.filename, &keep_name).unwrap();
        assert!(keep_path.exists());
        assert!(!stale_hashed.exists());
        assert!(!stale_legacy.exists());

        // delete_model removes matching .part, stale .part, final file, and alias file
        let final_path = dir.path().join(&spec.filename);
        let alias_path = dir
            .path()
            .join(spec.alias_filename.as_deref().unwrap());
        fs::write(&stale_legacy, b"stale").unwrap();
        fs::write(&final_path, b"final").unwrap();
        fs::write(&alias_path, b"alias").unwrap();

        let mgr = ModelManager::new_offline_for_test(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &final_path,
            &alias_path,
        );
        mgr.delete_model(&spec.id).expect("delete_model succeeds");
        assert!(!keep_path.exists());
        assert!(!stale_legacy.exists());
        assert!(!final_path.exists());
        assert!(!alias_path.exists());
    }
}
