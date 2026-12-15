//! Local Turkish AI Model Hub & 1-click resumable Hugging Face downloader.
//!
//! Uses Windows' built-in `curl.exe` (`CREATE_NO_WINDOW`) in a background thread so TR Flow
//! remains 100% zero-C++/OpenSSL dependency while streaming multi-GB GGUF downloads with
//! live MB/s progress, cancellation, resume (`--continue-at -`), and atomic `.part -> .gguf` commit.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Kind of local Turkish AI model in the TR Flow catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    /// Phase-2 next-word completion LLM (`llama-server`).
    Llm,
    /// Personal Auto-RAG semantic embedding model (`llama-server --embedding`).
    Rag,
}

/// Static catalog entry describing a verified local Turkish GGUF model on Hugging Face.
#[derive(Debug, Clone)]
pub struct ModelCatalogSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub subtitle: &'static str,
    pub badge: &'static str,
    pub role: ModelRole,
    pub filename: &'static str,
    pub expected_bytes: u64,
    pub vram_hint: &'static str,
    pub license_note: &'static str,
    pub url: &'static str,
}

/// Curated catalog of TR Flow's official 100% Turkish GGUF models.
pub const MODEL_CATALOG: &[ModelCatalogSpec] = &[
    ModelCatalogSpec {
        id: "bilge-5b-iq4",
        name: "Ulanvamos-Bilge-5B WSP",
        subtitle: "144K Bilge sözlüğü · Tek tokende tam Türkçe kelime (1.81× Kumru) · Pro Mod",
        badge: "Önerilen · Pro",
        role: ModelRole::Llm,
        filename: "ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        expected_bytes: 2_963_527_434, // ~2.76 GB
        vram_hint: "~3.0 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf/resolve/main/ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "kumru-wsp-q4",
        name: "Kumru-2B WSP",
        subtitle: "18 katman · Dengeli hız ve doğruluk · Çoğu laptop GPU'sunda akıcı",
        badge: "Dengeli",
        role: ModelRole::Llm,
        filename: "kumru-2b-tr-autocomplete-wsp-v3-Q4_K_M-imatrix.gguf",
        expected_bytes: 1_460_288_880, // ~1.36 GB
        vram_hint: "1.5 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf/resolve/main/kumru-2b-tr-autocomplete-wsp-v3-Q4_K_M-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "kumru-mini-15l",
        name: "Kumru-Mini-15L",
        subtitle: "15 katman budanmış + damıtılmış · En düşük VRAM ve pil dostu",
        badge: "Ultra Hafif",
        role: ModelRole::Llm,
        filename: "kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
        expected_bytes: 1_127_428_915, // ~1.05 GB
        vram_hint: "1.18 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf/resolve/main/kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-13l-rag",
        name: "Ulanvamos-Bilge-Mini-13L RAG",
        subtitle: "13 katman Türkçe kişisel hafıza & Auto-RAG embedding (%100 Recall@3)",
        badge: "Hafıza · RAG",
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
        expected_bytes: 755_078_656, // ~720 MB
        vram_hint: "~0.85 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf/resolve/main/ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
    },
];

/// Live status of an individual catalog model returned by `GET /api/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelItemStatus {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub badge: String,
    pub role: ModelRole,
    pub filename: String,
    pub vram_hint: String,
    pub license_note: String,
    pub expected_mb: u64,
    pub installed: bool,
    pub installed_mb: u64,
    pub active: bool,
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
    pub active_llm_file: String,
    pub active_rag_file: String,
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

/// Thread-safe manager tracking installed GGUFs and background Hugging Face downloads.
pub struct ModelManager {
    llm_dir: PathBuf,
    llama_server_path: PathBuf,
    active_llm_file: Arc<Mutex<String>>,
    active_rag_file: Arc<Mutex<String>>,
    downloads: Arc<Mutex<HashMap<String, DownloadState>>>,
}

impl ModelManager {
    /// Creates a new manager targeting `llm_dir` and `llama_server_path`.
    #[must_use]
    pub fn new(
        llm_dir: PathBuf,
        llama_server_path: PathBuf,
        active_llm_path: &Path,
        active_rag_path: &Path,
    ) -> Self {
        let active_llm = active_llm_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let active_rag = active_rag_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        Self {
            llm_dir,
            llama_server_path,
            active_llm_file: Arc::new(Mutex::new(active_llm)),
            active_rag_file: Arc::new(Mutex::new(active_rag)),
            downloads: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Looks up a catalog spec by `id`.
    #[must_use]
    pub fn find_spec(id: &str) -> Option<&'static ModelCatalogSpec> {
        MODEL_CATALOG.iter().find(|m| m.id == id)
    }

    /// Updates the displayed active LLM filename (after user switches model).
    pub fn set_active_llm_file(&self, filename: String) {
        if let Ok(mut g) = self.active_llm_file.lock() {
            *g = filename;
        }
    }

    /// Returns the full path inside `llm_dir` for a catalog model ID.
    #[must_use]
    pub fn model_path_for(&self, id: &str) -> Option<PathBuf> {
        Self::find_spec(id).map(|spec| self.llm_dir.join(spec.filename))
    }

    /// Builds a fresh snapshot of all catalog models, disk presence, and active downloads.
    #[must_use]
    pub fn snapshot(&self) -> ModelsSnapshot {
        let active_llm = self
            .active_llm_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let active_rag = self
            .active_rag_file
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let dl_map = self
            .downloads
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let models = MODEL_CATALOG
            .iter()
            .map(|spec| {
                let path = self.llm_dir.join(spec.filename);
                let installed_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let installed = path.is_file() && installed_bytes > 10 * 1024 * 1024;
                let active = match spec.role {
                    ModelRole::Llm => installed && active_llm.eq_ignore_ascii_case(spec.filename),
                    ModelRole::Rag => installed && active_rag.eq_ignore_ascii_case(spec.filename),
                };

                let (downloading, progress_pct, speed_mb_s, error) =
                    if let Some(dl) = dl_map.get(spec.id) {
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
                    id: spec.id.to_string(),
                    name: spec.name.to_string(),
                    subtitle: spec.subtitle.to_string(),
                    badge: spec.badge.to_string(),
                    role: spec.role,
                    filename: spec.filename.to_string(),
                    vram_hint: spec.vram_hint.to_string(),
                    license_note: spec.license_note.to_string(),
                    expected_mb: spec.expected_bytes / (1024 * 1024),
                    installed,
                    installed_mb: installed_bytes / (1024 * 1024),
                    active,
                    downloading,
                    progress_pct,
                    speed_mb_s,
                    error,
                }
            })
            .collect();

        ModelsSnapshot {
            llm_dir: self.llm_dir.display().to_string(),
            llama_server_present: self.llama_server_path.is_file(),
            active_llm_file: active_llm,
            active_rag_file: active_rag,
            models,
        }
    }

    /// Starts a resumable background Hugging Face download via Windows built-in `curl.exe`.
    pub fn start_download(&self, id: &str) -> Result<(), String> {
        let spec = Self::find_spec(id)
            .ok_or_else(|| format!("Bilinmeyen model kimliği: {id}"))?;
        let final_path = self.llm_dir.join(spec.filename);
        if final_path.is_file() {
            return Ok(());
        }
        fs::create_dir_all(&self.llm_dir)
            .map_err(|e| format!("Model klasörü oluşturulamadı: {e}"))?;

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
            map.insert(
                id.to_string(),
                DownloadState {
                    active: true,
                    downloaded_bytes: 0,
                    expected_bytes: spec.expected_bytes,
                    speed_mb_s: 0.0,
                    error: None,
                    cancel_flag: Arc::clone(&cancel_flag),
                },
            );
        }

        let part_path = self.llm_dir.join(format!("{}.part", spec.filename));
        let url = spec.url.to_string();
        let model_id = spec.id.to_string();
        let expected_bytes = spec.expected_bytes;
        let downloads = Arc::clone(&self.downloads);

        thread::Builder::new()
            .name(format!("trflow-dl-{}", spec.id))
            .spawn(move || {
                info!(model = %model_id, url = %url, "Starting background GGUF download");
                let mut cmd = Command::new("curl.exe");
                cmd.args([
                    "-L",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--continue-at",
                    "-",
                    "-o",
                ])
                .arg(&part_path)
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
                                let _ = fs::remove_file(&final_path);
                                match fs::rename(&part_path, &final_path) {
                                    Ok(()) => {
                                        info!(model = %model_id, path = %final_path.display(), "Model download completed");
                                        if let Ok(mut g) = downloads.lock() {
                                            g.remove(&model_id);
                                        }
                                    }
                                    Err(e) => {
                                        set_dl_error(
                                            &downloads,
                                            &model_id,
                                            format!("Dosya taşınamadı: {e}"),
                                        );
                                    }
                                }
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
                            set_dl_error(&downloads, &model_id, format!("İndirme izleme hatası: {e}"));
                            return;
                        }
                    }
                }
            })
            .map_err(|e| format!("İndirme iş parçacığı başlatılamadı: {e}"))?;

        Ok(())
    }

    /// Cancels an active download (keeping `.part` so a later retry resumes cleanly).
    pub fn cancel_download(&self, id: &str) {
        if let Ok(g) = self.downloads.lock() {
            if let Some(st) = g.get(id) {
                st.cancel_flag.store(true, Ordering::Release);
            }
        }
    }

    /// Deletes a downloaded GGUF (and any partial `.part` file) from disk.
    pub fn delete_model(&self, id: &str) -> Result<(), String> {
        let spec = Self::find_spec(id)
            .ok_or_else(|| format!("Bilinmeyen model kimliği: {id}"))?;
        self.cancel_download(id);
        let final_path = self.llm_dir.join(spec.filename);
        let part_path = self.llm_dir.join(format!("{}.part", spec.filename));
        if part_path.exists() {
            let _ = fs::remove_file(&part_path);
        }
        if final_path.exists() {
            fs::remove_file(&final_path)
                .map_err(|e| format!("Model silinemedi (kullanımda olabilir): {e}"))?;
        }
        Ok(())
    }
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
    fn catalog_snapshot_detects_installed_and_active_models() {
        let dir = tempdir().expect("tempdir");
        let bilge_path = dir
            .path()
            .join("ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf");
        // Write >10 MB sparse-like file to pass sanity threshold? Let's test small vs real
        let f = fs::File::create(&bilge_path).expect("create");
        f.set_len(12 * 1024 * 1024).expect("set_len");

        let mgr = ModelManager::new(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &bilge_path,
            Path::new(""),
        );
        let snap = mgr.snapshot();
        assert_eq!(snap.models.len(), MODEL_CATALOG.len());
        let bilge = snap.models.iter().find(|m| m.id == "bilge-5b-iq4").unwrap();
        assert!(bilge.installed);
        assert!(bilge.active);
        assert_eq!(bilge.progress_pct, 100.0);
    }
}
