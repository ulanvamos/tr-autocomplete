//! Local Turkish AI Model Hub & 1-click resumable Hugging Face downloader.
//!
//! Exposes every verified GGUF quantization across both Completion LLMs (shown in the
//! **Modeller** tab) and Turkish Auto-RAG Embedding models (shown in the **Hafıza & Notlar** tab),
//! using Windows' built-in `curl.exe` (`CREATE_NO_WINDOW`) for zero-C++/OpenSSL resumable downloads.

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

/// Static catalog entry describing one verified GGUF quantization on Hugging Face.
#[derive(Debug, Clone)]
pub struct ModelCatalogSpec {
    pub id: &'static str,
    pub family_id: &'static str,
    pub family_name: &'static str,
    pub name: &'static str,
    pub subtitle: &'static str,
    pub badge: &'static str,
    pub quant: &'static str,
    pub quant_note: &'static str,
    pub recommended: bool,
    pub role: ModelRole,
    pub filename: &'static str,
    pub alias_filename: Option<&'static str>,
    pub expected_bytes: u64,
    pub vram_hint: &'static str,
    pub license_note: &'static str,
    pub url: &'static str,
}

/// Complete verified catalog of TR Flow's 100% Turkish GGUF models & every quantization.
pub const MODEL_CATALOG: &[ModelCatalogSpec] = &[
    // =========================================================================
    // LLM FAMILY 1: Ulanvamos-Bilge-5B WSP (3 quantizations)
    // =========================================================================
    ModelCatalogSpec {
        id: "bilge-5b-q4km",
        family_id: "bilge-5b",
        family_name: "Ulanvamos-Bilge-5B WSP",
        name: "Ulanvamos-Bilge-5B WSP · Q4_K_M",
        subtitle: "144K Bilge sözlüğü · 24 katman + Woodbury MLP + Derin SVD WSP · 1.81× Kumru",
        badge: "Pro · Amiral Gemisi",
        quant: "Q4_K_M",
        quant_note: "En yüksek 4-bit hassasiyet · 6–8 GB+ GPU",
        recommended: false,
        role: ModelRole::Llm,
        filename: "ulanvamos-bilge-5b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
        alias_filename: None,
        expected_bytes: 3_229_721_120,
        vram_hint: "~3.4 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf/resolve/main/ulanvamos-bilge-5b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-5b-iq4xs",
        family_id: "bilge-5b",
        family_name: "Ulanvamos-Bilge-5B WSP",
        name: "Ulanvamos-Bilge-5B WSP · IQ4_XS",
        subtitle: "144K Bilge sözlüğü · 24 katman + Woodbury MLP + Derin SVD WSP · 1.81× Kumru",
        badge: "Pro · Amiral Gemisi",
        quant: "IQ4_XS",
        quant_note: "Önerilen · 6 GB GPU + RAG dengesi",
        recommended: true,
        role: ModelRole::Llm,
        filename: "ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        alias_filename: None,
        expected_bytes: 2_958_451_232,
        vram_hint: "~3.0 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf/resolve/main/ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-5b-iq3m",
        family_id: "bilge-5b",
        family_name: "Ulanvamos-Bilge-5B WSP",
        name: "Ulanvamos-Bilge-5B WSP · IQ3_M",
        subtitle: "144K Bilge sözlüğü · 24 katman + Woodbury MLP + Derin SVD WSP · 1.81× Kumru",
        badge: "Pro · Amiral Gemisi",
        quant: "IQ3_M",
        quant_note: "Kompakt 3-bit imatrix · 4–6 GB GPU",
        recommended: false,
        role: ModelRole::Llm,
        filename: "ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ3_M-imatrix.gguf",
        alias_filename: None,
        expected_bytes: 2_557_432_352,
        vram_hint: "~2.7 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-5b-tr-autocomplete-wsp-gguf/resolve/main/ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ3_M-imatrix.gguf",
    },
    // =========================================================================
    // LLM FAMILY 2: Kumru-2B WSP (4 quantizations)
    // =========================================================================
    ModelCatalogSpec {
        id: "kumru-2b-q8",
        family_id: "kumru-2b",
        family_name: "Kumru-2B WSP",
        name: "Kumru-2B WSP · Q8_0",
        subtitle: "18 katman · Tam Türkçe WSP modeli · 4 GB+ GPU'larda hızlı yanıt",
        badge: "Dengeli",
        quant: "Q8_0",
        quant_note: "Tam 8-bit kayıpsız hassasiyet",
        recommended: false,
        role: ModelRole::Llm,
        filename: "kumru-2b-tr-autocomplete-wsp-Q8_0.gguf",
        alias_filename: Some("kumru-2b-tr-autocomplete-Q8_0.gguf"),
        expected_bytes: 2_526_041_344,
        vram_hint: "~2.6 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf/resolve/main/kumru-2b-tr-autocomplete-wsp-Q8_0.gguf",
    },
    ModelCatalogSpec {
        id: "kumru-2b-q5km",
        family_id: "kumru-2b",
        family_name: "Kumru-2B WSP",
        name: "Kumru-2B WSP · Q5_K_M",
        subtitle: "18 katman · Tam Türkçe WSP modeli · 4 GB+ GPU'larda hızlı yanıt",
        badge: "Dengeli",
        quant: "Q5_K_M",
        quant_note: "Yüksek 5-bit kalite · Dengeli boyut",
        recommended: false,
        role: ModelRole::Llm,
        filename: "kumru-2b-tr-autocomplete-wsp-Q5_K_M.gguf",
        alias_filename: Some("kumru-2b-tr-autocomplete-Q5_K_M.gguf"),
        expected_bytes: 1_697_240_320,
        vram_hint: "~1.8 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-2b-tr-autocomplete-gguf/resolve/main/kumru-2b-tr-autocomplete-wsp-Q5_K_M.gguf",
    },
    ModelCatalogSpec {
        id: "kumru-2b-q4km",
        family_id: "kumru-2b",
        family_name: "Kumru-2B WSP",
        name: "Kumru-2B WSP · Q4_K_M",
        subtitle: "18 katman · Tam Türkçe WSP modeli · 4 GB+ GPU'larda hızlı yanıt",
        badge: "Dengeli",
        quant: "Q4_K_M",
        quant_note: "Önerilen · İmatrix 4-bit en iyi hız/kalite",
        recommended: true,
        role: ModelRole::Llm,
        filename: "kumru-2b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
        alias_filename: Some("kumru-2b-tr-autocomplete-wsp-v3-Q4_K_M-imatrix.gguf"),
        expected_bytes: 1_458_558_400,
        vram_hint: "~1.5 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf/resolve/main/kumru-2b-tr-autocomplete-wsp-Q4_K_M-imatrix.gguf",
    },
    ModelCatalogSpec {
        id: "kumru-2b-iq4xs",
        family_id: "kumru-2b",
        family_name: "Kumru-2B WSP",
        name: "Kumru-2B WSP · IQ4_XS",
        subtitle: "18 katman · Tam Türkçe WSP modeli · 4 GB+ GPU'larda hızlı yanıt",
        badge: "Dengeli",
        quant: "IQ4_XS",
        quant_note: "Daha hafif 4-bit imatrix",
        recommended: false,
        role: ModelRole::Llm,
        filename: "kumru-2b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
        alias_filename: Some("kumru-2b-tr-autocomplete-wsp-v3-IQ4_XS-imatrix.gguf"),
        expected_bytes: 1_313_289_664,
        vram_hint: "~1.4 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf/resolve/main/kumru-2b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf",
    },
    // =========================================================================
    // LLM FAMILY 3: Kumru-Mini-15L WSP (1 ultra-compact pruned quantization)
    // =========================================================================
    ModelCatalogSpec {
        id: "kumru-mini-15l-iq4xs",
        family_id: "kumru-mini-15l",
        family_name: "Kumru-Mini-15L WSP",
        name: "Kumru-Mini-15L WSP · IQ4_XS",
        subtitle: "15 katman budanmış + damıtılmış · En düşük VRAM ve pil dostu",
        badge: "Ultra Hafif",
        quant: "IQ4_XS",
        quant_note: "Önerilen · 1.18 GB VRAM · Pil dostu",
        recommended: true,
        role: ModelRole::Llm,
        filename: "kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
        alias_filename: None,
        expected_bytes: 1_129_484_160,
        vram_hint: "~1.18 GB VRAM",
        license_note: "Apache-2.0 (vngrs/Kumru-2B-Base)",
        url: "https://huggingface.co/ulanvamos/kumru-mini-tr-autocomplete-gguf/resolve/main/kumru-mini-15l-tr-autocomplete-IQ4_XS-imatrix.gguf",
    },
    // =========================================================================
    // RAG FAMILY 1: Ulanvamos-Bilge-Mini-13L RAG (3 quantizations — Hafıza & Notlar sekmesinde!)
    // =========================================================================
    ModelCatalogSpec {
        id: "bilge-13l-rag-q8",
        family_id: "bilge-13l-rag",
        family_name: "Ulanvamos-Bilge-Mini-13L RAG",
        name: "Ulanvamos-Bilge-Mini-13L RAG · Q8_0",
        subtitle: "13 katman budanmış + 8K Türkçe çiftle damıtılmış Auto-RAG (%100 Recall@3)",
        badge: "Önerilen RAG",
        quant: "Q8_0",
        quant_note: "Kayıpsız 8-bit vektör hassasiyeti",
        recommended: false,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-mini-13l-rag-Q8_0.gguf",
        alias_filename: None,
        expected_bytes: 1_159_213_120,
        vram_hint: "~1.3 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf/resolve/main/ulanvamos-bilge-mini-13l-rag-Q8_0.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-13l-rag-q4km",
        family_id: "bilge-13l-rag",
        family_name: "Ulanvamos-Bilge-Mini-13L RAG",
        name: "Ulanvamos-Bilge-Mini-13L RAG · Q4_K_M",
        subtitle: "13 katman budanmış + 8K Türkçe çiftle damıtılmış Auto-RAG (%100 Recall@3)",
        badge: "Önerilen RAG",
        quant: "Q4_K_M",
        quant_note: "Önerilen · Hız & boyut dengesi",
        recommended: true,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
        alias_filename: None,
        expected_bytes: 720_050_240,
        vram_hint: "~0.85 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf/resolve/main/ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-13l-rag-q3km",
        family_id: "bilge-13l-rag",
        family_name: "Ulanvamos-Bilge-Mini-13L RAG",
        name: "Ulanvamos-Bilge-Mini-13L RAG · Q3_K_M",
        subtitle: "13 katman budanmış + 8K Türkçe çiftle damıtılmış Auto-RAG (%100 Recall@3)",
        badge: "Önerilen RAG",
        quant: "Q3_K_M",
        quant_note: "En kompakt RAG · 4–6 GB GPU dostu",
        recommended: false,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-mini-13l-rag-Q3_K_M.gguf",
        alias_filename: None,
        expected_bytes: 625_752_128,
        vram_hint: "~0.72 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-mini-13l-rag-gguf/resolve/main/ulanvamos-bilge-mini-13l-rag-Q3_K_M.gguf",
    },
    // =========================================================================
    // RAG FAMILY 2: Ulanvamos-Bilge-1B RAG (Full 16L, 3 quantizations)
    // =========================================================================
    ModelCatalogSpec {
        id: "bilge-1b-rag-q4km",
        family_id: "bilge-1b-rag",
        family_name: "Ulanvamos-Bilge-1B RAG (Tam 16L)",
        name: "Ulanvamos-Bilge-1B RAG · Q4_K_M",
        subtitle: "Tam 16 katman · Yerel llama.cpp bilge pre-tokenizer ile orijinal 2048-boyut",
        badge: "Tam 16 Katman",
        quant: "Q4_K_M",
        quant_note: "Önerilen tam 16L sürüm",
        recommended: true,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-1b-rag-Q4_K_M.gguf",
        alias_filename: Some("bilge-embedding-1b-Q4_K_M.gguf"),
        expected_bytes: 831_921_792,
        vram_hint: "~0.95 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-1b-rag-gguf/resolve/main/ulanvamos-bilge-1b-rag-Q4_K_M.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-1b-rag-iq4xs",
        family_id: "bilge-1b-rag",
        family_name: "Ulanvamos-Bilge-1B RAG (Tam 16L)",
        name: "Ulanvamos-Bilge-1B RAG · IQ4_XS",
        subtitle: "Tam 16 katman · Yerel llama.cpp bilge pre-tokenizer ile orijinal 2048-boyut",
        badge: "Tam 16 Katman",
        quant: "IQ4_XS",
        quant_note: "Kompakt 4-bit tam 16L",
        recommended: false,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-1b-rag-IQ4_XS.gguf",
        alias_filename: None,
        expected_bytes: 772_611_712,
        vram_hint: "~0.88 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-1b-rag-gguf/resolve/main/ulanvamos-bilge-1b-rag-IQ4_XS.gguf",
    },
    ModelCatalogSpec {
        id: "bilge-1b-rag-q3km",
        family_id: "bilge-1b-rag",
        family_name: "Ulanvamos-Bilge-1B RAG (Tam 16L)",
        name: "Ulanvamos-Bilge-1B RAG · Q3_K_M",
        subtitle: "Tam 16 katman · Yerel llama.cpp bilge pre-tokenizer ile orijinal 2048-boyut",
        badge: "Tam 16 Katman",
        quant: "Q3_K_M",
        quant_note: "En hafif tam 16L",
        recommended: false,
        role: ModelRole::Rag,
        filename: "ulanvamos-bilge-1b-rag-Q3_K_M.gguf",
        alias_filename: None,
        expected_bytes: 715_071_104,
        vram_hint: "~0.80 GB VRAM",
        license_note: "Bilge ile geliştirilmiştir (bilge-community-1.0)",
        url: "https://huggingface.co/ulanvamos/ulanvamos-bilge-1b-rag-gguf/resolve/main/ulanvamos-bilge-1b-rag-Q3_K_M.gguf",
    },
];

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

    /// Updates the displayed active RAG filename (after user switches RAG model).
    pub fn set_active_rag_file(&self, filename: String) {
        if let Ok(mut g) = self.active_rag_file.lock() {
            *g = filename;
        }
    }

    /// Resolves the on-disk path (checking canonical filename first, then optional legacy alias).
    fn resolve_installed_file(&self, spec: &ModelCatalogSpec) -> Option<(PathBuf, String, u64)> {
        let primary = self.llm_dir.join(spec.filename);
        if let Ok(meta) = fs::metadata(&primary) {
            if primary.is_file() && meta.len() > 10 * 1024 * 1024 {
                return Some((primary, spec.filename.to_string(), meta.len()));
            }
        }
        if let Some(alias) = spec.alias_filename {
            let alt = self.llm_dir.join(alias);
            if let Ok(meta) = fs::metadata(&alt) {
                if alt.is_file() && meta.len() > 10 * 1024 * 1024 {
                    return Some((alt, alias.to_string(), meta.len()));
                }
            }
        }
        None
    }

    /// Returns the actual filename to persist when selecting a catalog ID (alias-aware).
    #[must_use]
    pub fn effective_filename_for(&self, id: &str) -> Option<String> {
        let spec = Self::find_spec(id)?;
        if let Some((_, fname, _)) = self.resolve_installed_file(spec) {
            Some(fname)
        } else {
            Some(spec.filename.to_string())
        }
    }

    /// Returns whether a catalog ID is already present on disk.
    #[must_use]
    pub fn is_installed(&self, id: &str) -> bool {
        Self::find_spec(id)
            .and_then(|spec| self.resolve_installed_file(spec))
            .is_some()
    }

    /// Returns the full path inside `llm_dir` for a catalog model ID.
    #[must_use]
    pub fn model_path_for(&self, id: &str) -> Option<PathBuf> {
        let spec = Self::find_spec(id)?;
        if let Some((path, _, _)) = self.resolve_installed_file(spec) {
            Some(path)
        } else {
            Some(self.llm_dir.join(spec.filename))
        }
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
                let installed_hit = self.resolve_installed_file(spec);
                let installed = installed_hit.is_some();
                let installed_bytes = installed_hit.as_ref().map_or(0, |(_, _, b)| *b);
                let matches_active = |active_name: &str| -> bool {
                    active_name.eq_ignore_ascii_case(spec.filename)
                        || spec
                            .alias_filename
                            .is_some_and(|a| active_name.eq_ignore_ascii_case(a))
                };
                let active = match spec.role {
                    ModelRole::Llm => installed && matches_active(&active_llm),
                    ModelRole::Rag => installed && matches_active(&active_rag),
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
                    family_id: spec.family_id.to_string(),
                    family_name: spec.family_name.to_string(),
                    name: spec.name.to_string(),
                    subtitle: spec.subtitle.to_string(),
                    badge: spec.badge.to_string(),
                    quant: spec.quant.to_string(),
                    quant_note: spec.quant_note.to_string(),
                    recommended: spec.recommended,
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
        if self.resolve_installed_file(spec).is_some() {
            return Ok(());
        }
        let final_path = self.llm_dir.join(spec.filename);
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
                            set_dl_error(
                                &downloads,
                                &model_id,
                                format!("İndirme izleme hatası: {e}"),
                            );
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

    /// Deletes a downloaded GGUF (and any partial `.part` or alias file) from disk.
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
        if let Some(alias) = spec.alias_filename {
            let alt = self.llm_dir.join(alias);
            if alt.exists() {
                fs::remove_file(&alt)
                    .map_err(|e| format!("Model silinemedi (kullanımda olabilir): {e}"))?;
            }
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
    fn catalog_exposes_all_llm_and_rag_quantizations_and_detects_active() {
        let dir = tempdir().expect("tempdir");
        let bilge_path = dir
            .path()
            .join("ulanvamos-bilge-5b-tr-autocomplete-wsp-IQ4_XS-imatrix.gguf");
        let f = fs::File::create(&bilge_path).expect("create");
        f.set_len(12 * 1024 * 1024).expect("set_len");

        let rag_alias = dir.path().join("bilge-embedding-1b-Q4_K_M.gguf");
        let rf = fs::File::create(&rag_alias).expect("create rag");
        rf.set_len(12 * 1024 * 1024).expect("set_len rag");

        let mgr = ModelManager::new(
            dir.path().to_path_buf(),
            dir.path().join("llama-server.exe"),
            &bilge_path,
            &rag_alias,
        );
        let snap = mgr.snapshot();
        assert_eq!(snap.models.len(), MODEL_CATALOG.len());
        assert_eq!(
            snap.models.iter().filter(|m| m.role == ModelRole::Llm).count(),
            8
        );
        assert_eq!(
            snap.models.iter().filter(|m| m.role == ModelRole::Rag).count(),
            6
        );

        let bilge = snap.models.iter().find(|m| m.id == "bilge-5b-iq4xs").unwrap();
        assert!(bilge.installed);
        assert!(bilge.active);

        let rag = snap.models.iter().find(|m| m.id == "bilge-1b-rag-q4km").unwrap();
        assert!(rag.installed);
        assert!(rag.active);
    }
}
