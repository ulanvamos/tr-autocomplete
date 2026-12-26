//! Pure-Rust local Turkish Embedding RAG engine powered by TÜBİTAK BİLGEM `Bilge-embedding-1B`
//! running out-of-process via `llama-server.exe --embedding`.
//!
//! Zero C++/Python/ONNX dependencies: communicates over localhost HTTP/1.1 (`std::net::TcpStream`),
//! caches L2-normalized note vectors on disk, and injects the top matching personal note snippets
//! into `Kumru-2B-Base`'s prompt context.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{is_common_word, tr_to_lowercase, CoreError};
use crossbeam_channel::{unbounded, Receiver, RecvTimeoutError, Sender};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::server::{allocate_free_local_port, CREATE_NO_WINDOW_FLAG, DEFAULT_LLAMA_SERVER_PATH};

/// Default fallback path to a local Bilge GGUF model.
pub const DEFAULT_EMBEDDING_MODEL_PATH: &str = "./artifacts/llm/trflow-bilge-mini-13l-rag-Q4_K_M.gguf";

/// Preferred path to the pruned & distilled 13-layer `TRFlow-Bilge-Mini-13L-RAG` (`Q4_K_M`, 720 MB).
pub const DEFAULT_BILGE_MINI_13L_Q4_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-mini-13l-rag-Q4_K_M.gguf";

/// Ultra-compact path to `TRFlow-Bilge-Mini-13L-RAG` (`Q3_K_M`, 626 MB).
pub const DEFAULT_BILGE_MINI_13L_Q3_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-mini-13l-rag-Q3_K_M.gguf";

/// Preferred path to the 16-layer `TRFlow-Bilge-1B-RAG` (`Q4_K_M`, 793 MB, native `bilge` pre-tokenizer).
pub const DEFAULT_BILGE_MINI_Q4_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-1b-rag-Q4_K_M.gguf";

/// Compact path to 16-layer `TRFlow-Bilge-1B-RAG` (`Q3_K_M`, 682 MB).
pub const DEFAULT_BILGE_MINI_IQ4_MODEL_PATH: &str =
    "./artifacts/llm/trflow-bilge-1b-rag-Q3_K_M.gguf";

/// Resolves the best available local Turkish embedding GGUF in priority order:
/// 1. `trflow-bilge-mini-13l-rag-Q4_K_M.gguf` (720 MB, 13L pruned + InfoNCE distilled, recommended)
/// 2. `trflow-bilge-mini-13l-rag-Q3_K_M.gguf` (626 MB, 13L ultra-compact)
/// 3. `trflow-bilge-mini-13l-rag-Q8_0.gguf` (1.16 GB, 13L full 8-bit)
/// 4. `trflow-bilge-1b-rag-Q4_K_M.gguf` (793 MB, 16L native `bilge` pre-tokenizer)
/// 5. `trflow-bilge-1b-rag-IQ4_XS.gguf` (737 MB)
/// 6. `trflow-bilge-1b-rag-Q3_K_M.gguf` (682 MB)
/// 7. Legacy local filenames (`ulanvamos-bilge-*`, `bilge-mini-13l-tr-rag-*.gguf`, `bilge-embedding-1b-*.gguf`)
#[must_use]
pub fn resolve_default_embedding_model_path() -> PathBuf {
    for candidate in [
        DEFAULT_BILGE_MINI_13L_Q4_MODEL_PATH,
        DEFAULT_BILGE_MINI_13L_Q3_MODEL_PATH,
        "./artifacts/llm/trflow-bilge-mini-13l-rag-Q8_0.gguf",
        DEFAULT_BILGE_MINI_Q4_MODEL_PATH,
        "./artifacts/llm/trflow-bilge-1b-rag-IQ4_XS.gguf",
        DEFAULT_BILGE_MINI_IQ4_MODEL_PATH,
        "./artifacts/llm/ulanvamos-bilge-mini-13l-rag-Q4_K_M.gguf",
        "./artifacts/llm/ulanvamos-bilge-mini-13l-rag-Q3_K_M.gguf",
        "./artifacts/llm/ulanvamos-bilge-mini-13l-rag-Q8_0.gguf",
        "./artifacts/llm/ulanvamos-bilge-1b-rag-Q4_K_M.gguf",
        "./artifacts/llm/ulanvamos-bilge-1b-rag-IQ4_XS.gguf",
        "./artifacts/llm/ulanvamos-bilge-1b-rag-Q3_K_M.gguf",
        "./artifacts/llm/bilge-mini-13l-tr-rag-Q4_K_M.gguf",
        "./artifacts/llm/bilge-embedding-1b-tr-rag-Q4_K_M.gguf",
        "./artifacts/llm/bilge-embedding-1b-Q4_K_M.gguf",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from(DEFAULT_EMBEDDING_MODEL_PATH)
}

/// Minimum cosine similarity required for a personal note to be injected into Kumru's prompt.
pub const DEFAULT_RAG_MIN_SIMILARITY: f32 = 0.36;

/// Maximum time budget (ms) for a single live query embedding call before gracefully skipping RAG.
pub const DEFAULT_RAG_QUERY_TIMEOUT_MS: u64 = 90;

/// Maximum cached query->context entries kept in RAM for 0 ms repeat lookups.
const QUERY_CACHE_CAPACITY: usize = 32;

/// A personal memory document to be indexed by the Turkish Embedding RAG engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagDocument {
    pub id: u64,
    pub title: String,
    pub category: String,
    pub content: String,
}

impl RagDocument {
    /// Canonical text representation fed into `Bilge-embedding-1B`.
    #[must_use]
    pub fn embedding_text(&self) -> String {
        format!("{}: {}", self.title.trim(), self.content.trim())
    }

    /// Lightweight content fingerprint to avoid re-embedding unchanged notes.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        // Deterministic 64-bit FNV-1a hash
        let mut h: u64 = 0xcbf29ce484222325;
        for b in self
            .title
            .as_bytes()
            .iter()
            .chain(b"\0")
            .chain(self.category.as_bytes())
            .chain(b"\0")
            .chain(self.content.as_bytes())
        {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
}

/// Ranked RAG retrieval hit returned by [`TurkishRagEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct RagMatch {
    pub id: u64,
    pub title: String,
    pub snippet: String,
    pub score: f32,
}

/// Live status snapshot exposed to the management dashboard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagStatusSnapshot {
    pub enabled: bool,
    pub healthy: bool,
    pub model_label: String,
    pub indexed_count: usize,
    pub total_count: usize,
}

/// Configuration for the out-of-process `llama-server.exe --embedding` daemon.
#[derive(Debug, Clone)]
pub struct EmbeddingServerConfig {
    pub server_path: PathBuf,
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub n_gpu_layers: i32,
    pub ctx_size: u32,
    pub startup_timeout: Duration,
    pub vector_cache_path: PathBuf,
}

impl Default for EmbeddingServerConfig {
    fn default() -> Self {
        let vector_cache_path = if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let mut p = PathBuf::from(local);
            p.push("TrAutocomplete");
            p.push("bilge_note_vectors.dat");
            p
        } else {
            PathBuf::from("./artifacts/bilge_note_vectors.dat")
        };

        Self {
            server_path: PathBuf::from(DEFAULT_LLAMA_SERVER_PATH),
            model_path: resolve_default_embedding_model_path(),
            host: "127.0.0.1".to_string(),
            port: allocate_free_local_port().unwrap_or(18089),
            n_gpu_layers: 99,
            ctx_size: 512,
            startup_timeout: Duration::from_secs(20),
            vector_cache_path,
        }
    }
}

/// Pure-Rust localhost HTTP/1.1 client for `llama-server --embedding`.
#[derive(Debug, Clone)]
pub struct LlamaEmbeddingClient {
    host: String,
    port: u16,
}

impl LlamaEmbeddingClient {
    #[must_use]
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }

    #[must_use]
    pub fn check_health(&self, timeout: Duration) -> bool {
        let Ok((status, _)) = self.http_request("GET", "/health", "", timeout) else {
            return false;
        };
        status == 200
    }

    /// Computes an L2-normalized embedding vector for `text` via `POST /embedding`.
    pub fn embed(&self, text: &str, timeout: Duration) -> Result<Vec<f32>, CoreError> {
        let body = serde_json::json!({ "content": text }).to_string();
        let (status, resp_body) = self.http_request("POST", "/embedding", &body, timeout)?;
        if status != 200 {
            return Err(CoreError::InvalidFormat(format!(
                "Bilge /embedding HTTP {status}: {}",
                resp_body.chars().take(160).collect::<String>()
            )));
        }
        let mut vec = parse_embedding_response(&resp_body)?;
        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn http_request(
        &self,
        method: &str,
        path: &str,
        body: &str,
        timeout: Duration,
    ) -> Result<(u16, String), CoreError> {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.port);
        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| CoreError::InvalidFormat(format!("Bilge connect error: {e}")))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let req = if body.is_empty() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
                self.host, self.port
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                self.host,
                self.port,
                body.len()
            )
        };
        stream
            .write_all(req.as_bytes())
            .map_err(|e| CoreError::InvalidFormat(format!("Bilge write error: {e}")))?;

        let mut raw = Vec::with_capacity(8192);
        stream
            .read_to_end(&mut raw)
            .map_err(|e| CoreError::InvalidFormat(format!("Bilge read error: {e}")))?;
        let raw_str = String::from_utf8_lossy(&raw);
        let Some((head, resp_body)) = raw_str.split_once("\r\n\r\n") else {
            return Err(CoreError::InvalidFormat("Malformed HTTP response from Bilge".into()));
        };
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(500);
        Ok((status, resp_body.to_string()))
    }
}

/// Parses both modern `llama.cpp` (`[{"index":0,"embedding":[[...]]}]`) and legacy
/// (`{"embedding":[...]}`) JSON responses from `POST /embedding`.
pub fn parse_embedding_response(json_str: &str) -> Result<Vec<f32>, CoreError> {
    let val: serde_json::Value = serde_json::from_str(json_str)
        .map_err(|e| CoreError::InvalidFormat(format!("Invalid Bilge embedding JSON: {e}")))?;

    // Format 1: [{"index": 0, "embedding": [[f32, ...]]}] or [{"embedding": [f32, ...]}]
    if let Some(arr) = val.as_array() {
        if let Some(first) = arr.first() {
            if let Some(emb) = first.get("embedding") {
                if let Some(vec) = extract_f32_vec(emb) {
                    return Ok(vec);
                }
            }
        }
    }

    // Format 2: {"embedding": [f32, ...]} or {"embedding": [[f32, ...]]}
    if let Some(emb) = val.get("embedding") {
        if let Some(vec) = extract_f32_vec(emb) {
            return Ok(vec);
        }
    }

    // Format 3: OpenAI-compatible {"data": [{"embedding": [f32, ...]}]}
    if let Some(emb) = val
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .and_then(|item| item.get("embedding"))
    {
        if let Some(vec) = extract_f32_vec(emb) {
            return Ok(vec);
        }
    }

    Err(CoreError::InvalidFormat(
        "Unrecognized embedding vector format from llama-server".into(),
    ))
}

fn extract_f32_vec(val: &serde_json::Value) -> Option<Vec<f32>> {
    let arr = val.as_array()?;
    if arr.is_empty() {
        return None;
    }
    if let Some(inner) = arr.first().and_then(|v| v.as_array()) {
        let out: Vec<f32> = inner
            .iter()
            .filter_map(|x| x.as_f64().map(|f| f as f32))
            .collect();
        return (!out.is_empty()).then_some(out);
    }
    let out: Vec<f32> = arr
        .iter()
        .filter_map(|x| x.as_f64().map(|f| f as f32))
        .collect();
    (!out.is_empty()).then_some(out)
}

/// Normalizes `v` in-place to unit L2 norm.
pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Computes cosine similarity between two equal-length vectors (8-way unrolled for SIMD/FMA).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = [0.0f32; 8];
    let mut na = [0.0f32; 8];
    let mut nb = [0.0f32; 8];
    let ((ca, a_rest), (cb, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut dot_r = 0.0f32;
    let mut na_r = 0.0f32;
    let mut nb_r = 0.0f32;
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        dot_r += x * y;
        na_r += x * x;
        nb_r += y * y;
    }
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            dot[i] += x[i] * y[i];
            na[i] += x[i] * x[i];
            nb[i] += y[i] * y[i];
        }
    }
    let dot_s = dot.iter().sum::<f32>() + dot_r;
    let na_s = na.iter().sum::<f32>() + na_r;
    let nb_s = nb.iter().sum::<f32>() + nb_r;
    let denom = (na_s * nb_s).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot_s / denom).clamp(-1.0, 1.0)
    }
}

struct EmbeddingServerProcess {
    config: EmbeddingServerConfig,
    child: Option<Child>,
    client: LlamaEmbeddingClient,
    last_spawn_attempt: Option<Instant>,
}

impl EmbeddingServerProcess {
    fn new(config: EmbeddingServerConfig) -> Self {
        let client = LlamaEmbeddingClient::new(config.host.clone(), config.port);
        Self {
            config,
            child: None,
            client,
            last_spawn_attempt: None,
        }
    }

    fn is_available_on_disk(&self) -> bool {
        self.config.server_path.is_file() && self.config.model_path.is_file()
    }

    fn ensure_healthy(&mut self) -> bool {
        if !self.is_available_on_disk() {
            return false;
        }
        if let Some(ref mut child) = self.child {
            if matches!(child.try_wait(), Ok(Some(_))) {
                self.child = None;
            } else if self.client.check_health(Duration::from_millis(120)) {
                return true;
            }
        }

        if let Some(last) = self.last_spawn_attempt {
            if last.elapsed() < Duration::from_secs(5) {
                return self.client.check_health(Duration::from_millis(120));
            }
        }
        self.last_spawn_attempt = Some(Instant::now());

        let mut cmd = Command::new(&self.config.server_path);
        cmd.arg("-m")
            .arg(&self.config.model_path)
            .arg("--embedding")
            .arg("--pooling")
            .arg("mean")
            .arg("-c")
            .arg(self.config.ctx_size.to_string())
            .arg("-ngl")
            .arg(self.config.n_gpu_layers.to_string())
            .arg("--host")
            .arg(&self.config.host)
            .arg("-np")
            .arg("1")
            .arg("-b")
            .arg("512")
            .arg("-ub")
            .arg("512")
            .arg("--no-webui")
            .arg("--port")
            .arg(self.config.port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
        }

        match cmd.spawn() {
            Ok(child) => {
                crate::child_guard::end_with_this_process(&child);
                info!(
                    model = %self.config.model_path.display(),
                    port = self.config.port,
                    "Spawned Bilge-embedding-1B llama-server (--embedding)"
                );
                self.child = Some(child);
                let deadline = Instant::now() + self.config.startup_timeout;
                while Instant::now() < deadline {
                    if self.client.check_health(Duration::from_millis(200)) {
                        info!(port = self.config.port, "Bilge-embedding-1B server is healthy");
                        return true;
                    }
                    thread::sleep(Duration::from_millis(150));
                }
                warn!("Bilge-embedding-1B server did not become healthy before timeout");
                false
            }
            Err(err) => {
                warn!(error = %err, "Failed to spawn Bilge-embedding-1B llama-server");
                false
            }
        }
    }

    fn kill(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for EmbeddingServerProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedVectorEntry {
    fingerprint: u64,
    vector: Vec<f32>,
}

#[derive(Debug, Default)]
struct RagStoreInner {
    docs: Vec<RagDocument>,
    vectors: HashMap<u64, CachedVectorEntry>,
    query_cache: HashMap<String, Option<String>>,
    /// Vectors were removed since the last save.
    vectors_removed: bool,
}

impl RagStoreInner {
    /// Stores the vector unless the note was deleted or edited while it was being embedded.
    fn store_vector(&mut self, doc: &RagDocument, vector: Vec<f32>) -> bool {
        let fingerprint = doc.fingerprint();
        let current = self
            .docs
            .iter()
            .any(|d| d.id == doc.id && d.fingerprint() == fingerprint);
        if current {
            self.vectors.insert(
                doc.id,
                CachedVectorEntry {
                    fingerprint,
                    vector,
                },
            );
        }
        current
    }
}

enum RagCmd {
    SyncDocs,
    Shutdown,
}

/// Thread-safe Turkish Embedding RAG engine combining TÜBİTAK BİLGEM `Bilge-embedding-1B`
/// with disk-cached personal note vectors and a Turkish lexical fallback.
pub struct TurkishRagEngine {
    enabled: bool,
    model_label: String,
    healthy: Arc<AtomicBool>,
    client: LlamaEmbeddingClient,
    inner: Arc<Mutex<RagStoreInner>>,
    cmd_tx: Sender<RagCmd>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl TurkishRagEngine {
    /// Spawns the managed `Bilge-embedding-1B` background indexing worker (non-blocking startup).
    pub fn start(config: EmbeddingServerConfig, initial_docs: Vec<RagDocument>) -> Arc<Self> {
        let client = LlamaEmbeddingClient::new(config.host.clone(), config.port);
        let healthy = Arc::new(AtomicBool::new(false));

        let cached_vectors = load_vector_cache(&config.vector_cache_path);
        let model_label = config
            .model_path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| s.to_ascii_lowercase().contains("mini"))
            .map_or_else(
                || "TRFlow-Bilge-1B-RAG".to_string(),
                |_| "TRFlow-Bilge-Mini-13L-RAG".to_string(),
            );
        let inner = Arc::new(Mutex::new(RagStoreInner {
            docs: initial_docs.clone(),
            vectors: cached_vectors,
            query_cache: HashMap::new(),
            vectors_removed: false,
        }));

        let (cmd_tx, cmd_rx) = unbounded::<RagCmd>();
        let worker_healthy = Arc::clone(&healthy);
        let worker_inner = Arc::clone(&inner);
        let cache_path = config.vector_cache_path.clone();

        let handle = thread::Builder::new()
            .name("tr-autocomplete-bilge-rag".to_string())
            .spawn(move || {
                run_rag_worker(config, cache_path, worker_healthy, worker_inner, cmd_rx);
            })
            .ok();

        if !initial_docs.is_empty() {
            let _ = cmd_tx.send(RagCmd::SyncDocs);
        }

        Arc::new(Self {
            enabled: true,
            model_label,
            healthy,
            client,
            inner,
            cmd_tx,
            worker: Mutex::new(handle),
        })
    }

    /// Creates an in-memory RAG engine with precomputed vectors (for deterministic unit tests).
    #[cfg(test)]
    pub fn from_in_memory_for_test(
        docs: Vec<RagDocument>,
        vectors: HashMap<u64, Vec<f32>>,
    ) -> Arc<Self> {
        let mut map = HashMap::new();
        for d in &docs {
            if let Some(v) = vectors.get(&d.id) {
                let mut norm = v.clone();
                l2_normalize(&mut norm);
                map.insert(
                    d.id,
                    CachedVectorEntry {
                        fingerprint: d.fingerprint(),
                        vector: norm,
                    },
                );
            }
        }
        let (cmd_tx, _rx) = unbounded();
        Arc::new(Self {
            enabled: true,
            model_label: "Bilge-embedding-1B".to_string(),
            healthy: Arc::new(AtomicBool::new(false)),
            client: LlamaEmbeddingClient::new("127.0.0.1", 0),
            inner: Arc::new(Mutex::new(RagStoreInner {
                docs,
                vectors: map,
                query_cache: HashMap::new(),
                vectors_removed: false,
            })),
            cmd_tx,
            worker: Mutex::new(None),
        })
    }

    /// Updates the personal documents list and triggers background embedding indexing.
    pub fn sync_documents(&self, docs: Vec<RagDocument>) {
        if let Ok(mut g) = self.inner.lock() {
            let valid_ids: HashSet<u64> = docs.iter().map(|d| d.id).collect();
            let before = g.vectors.len();
            g.vectors.retain(|id, _| valid_ids.contains(id));
            g.vectors_removed |= g.vectors.len() != before;
            g.docs = docs;
            g.query_cache.clear();
        }
        let _ = self.cmd_tx.send(RagCmd::SyncDocs);
    }

    /// Returns live RAG status for the dashboard UI.
    #[must_use]
    pub fn status(&self) -> RagStatusSnapshot {
        let (total_count, indexed_count) = self
            .inner
            .lock()
            .map(|g| {
                let indexed = g
                    .docs
                    .iter()
                    .filter(|d| {
                        g.vectors
                            .get(&d.id)
                            .is_some_and(|v| v.fingerprint == d.fingerprint())
                    })
                    .count();
                (g.docs.len(), indexed)
            })
            .unwrap_or((0, 0));

        RagStatusSnapshot {
            enabled: self.enabled,
            healthy: self.healthy.load(Ordering::Acquire),
            model_label: self.model_label.clone(),
            indexed_count,
            total_count,
        }
    }

    /// Retrieves top-K matching personal note snippets for `query` and formats them as a compact
    /// context prefix for `Kumru-2B-Base`.
    #[must_use]
    pub fn retrieve_context(&self, query: &str, top_k: usize, max_chars: usize) -> Option<String> {
        let trimmed = query.trim();
        if trimmed.chars().count() < 4 || top_k == 0 {
            return None;
        }

        // Fast path: check in-RAM query cache (0 ms repeat lookups) & skip if zero notes.
        let cache_key = tr_to_lowercase(trimmed);
        if let Ok(g) = self.inner.lock() {
            if g.docs.is_empty() {
                return None;
            }
            if let Some(cached) = g.query_cache.get(&cache_key) {
                return cached.clone();
            }
        }

        let query_vec = if self.healthy.load(Ordering::Acquire) {
            self.client
                .embed(trimmed, Duration::from_millis(DEFAULT_RAG_QUERY_TIMEOUT_MS))
                .ok()
        } else {
            None
        };

        let matches = self.rank_documents(trimmed, query_vec.as_deref(), top_k);
        let result = if matches.is_empty() {
            None
        } else {
            let mut out = String::new();
            for m in matches {
                let line = format!("{}: {}\n", m.title, m.snippet);
                if out.chars().count() + line.chars().count() > max_chars && !out.is_empty() {
                    break;
                }
                out.push_str(&line);
            }
            (!out.is_empty()).then_some(out)
        };

        if let Ok(mut g) = self.inner.lock() {
            if g.query_cache.len() >= QUERY_CACHE_CAPACITY {
                g.query_cache.clear();
            }
            g.query_cache.insert(cache_key, result.clone());
        }
        result
    }

    /// Hybrid ranking combining Bilge neural cosine similarity with Turkish prefix/stem
    /// lexical overlap (Reciprocal-Rank + weighted fusion) so proper nouns, project names,
    /// and suffixed Turkish words (`Anka'yı`, `Docker'da`) are never missed.
    #[must_use]
    pub fn rank_documents(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<RagMatch> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };

        let mut q_tokens = tokenize_turkish(query);
        q_tokens.retain(|t| !is_common_word(t));
        let mut neural_scores: HashMap<u64, f32> = HashMap::new();
        let mut lexical_scores: HashMap<u64, f32> = HashMap::new();

        if let Some(qvec) = query_vec {
            for doc in &guard.docs {
                if let Some(entry) = guard.vectors.get(&doc.id) {
                    if entry.fingerprint == doc.fingerprint() {
                        let sim = cosine_similarity(qvec, &entry.vector);
                        if sim >= DEFAULT_RAG_MIN_SIMILARITY {
                            neural_scores.insert(doc.id, sim);
                        }
                    }
                }
            }
        }

        if !q_tokens.is_empty() {
            for doc in &guard.docs {
                let d_tokens = tokenize_turkish(&doc.embedding_text());
                if d_tokens.is_empty() {
                    continue;
                }
                let hits = q_tokens
                    .iter()
                    .filter(|qt| {
                        d_tokens.iter().any(|dt| {
                            dt == *qt
                                || (qt.len() >= 4 && dt.starts_with(qt.as_str()))
                                || (dt.len() >= 4 && qt.starts_with(dt.as_str()))
                        })
                    })
                    .count();
                if hits > 0 {
                    let lex = (hits as f32) / (q_tokens.len().max(1) as f32);
                    if lex >= 0.25 {
                        lexical_scores.insert(doc.id, lex);
                    }
                }
            }
        }

        // Compute RRF ranks for hybrid fusion
        let mut neural_ranked: Vec<(u64, f32)> = neural_scores.iter().map(|(&id, &s)| (id, s)).collect();
        neural_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let neural_rank_map: HashMap<u64, usize> = neural_ranked
            .iter()
            .enumerate()
            .map(|(idx, (id, _))| (*id, idx + 1))
            .collect();

        let mut lex_ranked: Vec<(u64, f32)> = lexical_scores.iter().map(|(&id, &s)| (id, s)).collect();
        lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let lex_rank_map: HashMap<u64, usize> = lex_ranked
            .iter()
            .enumerate()
            .map(|(idx, (id, _))| (*id, idx + 1))
            .collect();

        let mut scored: Vec<RagMatch> = Vec::new();
        for doc in &guard.docs {
            let n_score = neural_scores.get(&doc.id).copied();
            let l_score = lexical_scores.get(&doc.id).copied();
            if n_score.is_none() && l_score.is_none() {
                continue;
            }
            // If neural embeddings are active, require either strong neural match or strong lexical match (>=0.40)
            if query_vec.is_some() && n_score.is_none() && l_score.unwrap_or(0.0) < 0.40 {
                continue;
            }

            let rrf_n = neural_rank_map
                .get(&doc.id)
                .map_or(0.0, |&r| 1.0 / (20.0 + r as f32));
            let rrf_l = lex_rank_map
                .get(&doc.id)
                .map_or(0.0, |&r| 1.0 / (20.0 + r as f32));
            let combined = 0.65 * n_score.unwrap_or(0.0)
                + 0.25 * l_score.unwrap_or(0.0)
                + 2.0 * (rrf_n + 0.5 * rrf_l);

            scored.push(RagMatch {
                id: doc.id,
                title: doc.title.clone(),
                snippet: truncate_snippet(&doc.content, 160),
                score: combined,
            });
        }

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(top_k);
        scored
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(RagCmd::Shutdown);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for TurkishRagEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_rag_worker(
    config: EmbeddingServerConfig,
    cache_path: PathBuf,
    healthy: Arc<AtomicBool>,
    inner: Arc<Mutex<RagStoreInner>>,
    cmd_rx: Receiver<RagCmd>,
) {
    let mut server = EmbeddingServerProcess::new(config);

    // Only spawn the embedding server if model file exists on disk.
    let mut dirty = true;

    loop {
        let wait = if dirty {
            Duration::from_millis(500)
        } else {
            Duration::from_millis(1_500)
        };
        match cmd_rx.recv_timeout(wait) {
            Ok(RagCmd::SyncDocs) => {
                dirty = true;
            }
            Ok(RagCmd::Shutdown) | Err(RecvTimeoutError::Disconnected) => {
                server.kill();
                healthy.store(false, Ordering::Release);
                break;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }

        // Deleted notes must also disappear from the on-disk vector cache.
        // Clone outside the lock so DPAPI encryption + disk I/O never stalls live RAG queries.
        let vectors_to_save = inner.lock().ok().and_then(|mut g| {
            std::mem::take(&mut g.vectors_removed).then(|| g.vectors.clone())
        });
        if let Some(vecs) = vectors_to_save {
            save_vector_cache(&cache_path, &vecs);
        }

        let pending_docs: Vec<RagDocument> = inner
            .lock()
            .map(|g| {
                g.docs
                    .iter()
                    .filter(|d| {
                        !g.vectors
                            .get(&d.id)
                            .is_some_and(|v| v.fingerprint == d.fingerprint())
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        // Keep Bilge server warm if model exists and there are notes (or pending notes).
        let total_docs = inner.lock().map(|g| g.docs.len()).unwrap_or(0);
        if total_docs == 0 && !dirty {
            continue;
        }

        let is_ok = server.ensure_healthy();
        healthy.store(is_ok, Ordering::Release);
        if !is_ok {
            continue;
        }

        if pending_docs.is_empty() {
            dirty = false;
            continue;
        }

        let mut updated = false;
        for doc in pending_docs {
            match server
                .client
                .embed(&doc.embedding_text(), Duration::from_secs(5))
            {
                Ok(vec) => {
                    if let Ok(mut g) = inner.lock() {
                        updated |= g.store_vector(&doc, vec);
                    }
                    debug!(note_id = doc.id, title = %doc.title, "Indexed personal note with Bilge-embedding-1B");
                }
                Err(err) => {
                    warn!(note_id = doc.id, error = %err, "Failed to embed note with Bilge-embedding-1B");
                }
            }
        }

        if updated {
            if let Ok(g) = inner.lock() {
                save_vector_cache(&cache_path, &g.vectors);
            }
        }
        dirty = false;
    }
}

fn load_vector_cache(path: &Path) -> HashMap<u64, CachedVectorEntry> {
    // v1.0 stored this cache as plain JSON; re-save it encrypted and drop the old file.
    let legacy = path.with_extension("json");
    if let Ok(raw) = fs::read_to_string(&legacy) {
        let map = serde_json::from_str(&raw).unwrap_or_default();
        save_vector_cache(path, &map);
        let _ = fs::remove_file(&legacy);
        return map;
    }
    fs::read(path)
        .ok()
        .and_then(|cipher| style_profile::unprotect(&cipher).ok())
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .unwrap_or_default()
}

/// Removes from the vector cache at `path` everything that belongs to none of the `known` notes.
/// Works without the embedding model, so vectors of dropped notes go away in every setup.
pub fn prune_vector_cache(path: &Path, known: &[u64]) {
    let mut map = load_vector_cache(path);
    let before = map.len();
    map.retain(|id, _| known.contains(id));
    if map.len() != before {
        info!(removed = before - map.len(), "Removed vectors of notes that no longer exist");
        save_vector_cache(path, &map);
    }
}

/// Deletes the default on-disk note vector cache.
pub fn delete_vector_cache() -> std::io::Result<()> {
    let path = EmbeddingServerConfig::default().vector_cache_path;
    for p in [path.with_extension("json"), path] {
        match fs::remove_file(p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

fn save_vector_cache(path: &Path, map: &HashMap<u64, CachedVectorEntry>) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let cipher = serde_json::to_vec(map)
        .ok()
        .and_then(|json| style_profile::protect(&json).ok());
    if let Some(cipher) = cipher {
        let tmp = path.with_extension("tmp");
        if fs::write(&tmp, cipher).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
}

fn truncate_snippet(text: &str, max_chars: usize) -> String {
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= max_chars {
        return single_line;
    }
    let mut out: String = single_line.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn tokenize_turkish(text: &str) -> Vec<String> {
    tr_to_lowercase(text)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(ToOwned::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modern_and_legacy_llama_embedding_formats() {
        let modern = r#"[{"index":0,"embedding":[[0.6, 0.8]]}]"#;
        let v1 = parse_embedding_response(modern).unwrap();
        assert_eq!(v1, vec![0.6, 0.8]);

        let legacy = r#"{"embedding":[3.0, 4.0]}"#;
        let mut v2 = parse_embedding_response(legacy).unwrap();
        l2_normalize(&mut v2);
        assert!((v2[0] - 0.6).abs() < 1e-5);
        assert!((v2[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn common_words_alone_do_not_match_a_note() {
        let engine = TurkishRagEngine::from_in_memory_for_test(
            vec![RagDocument {
                id: 1,
                title: "Anka projesi".into(),
                category: "iş".into(),
                content: "Teslim tarihi için cuma gününe kadar vaktimiz var".into(),
            }],
            HashMap::new(),
        );
        assert!(engine.rank_documents("bunun için sana ne kadar", None, 1).is_empty());
        assert_eq!(engine.rank_documents("anka teslim", None, 1).len(), 1);
    }

    #[test]
    fn vector_cache_is_encrypted_and_old_json_is_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.dat");
        let old = dir.path().join("v.json");
        fs::write(&old, r#"{"3":{"fingerprint":9,"vector":[0.5,0.25]}}"#).unwrap();
        assert_eq!(load_vector_cache(&path)[&3].vector, vec![0.5, 0.25]);
        assert!(!old.exists());
        assert!(!fs::read(&path).unwrap().windows(6).any(|w| w == b"vector"));
        assert_eq!(load_vector_cache(&path)[&3].fingerprint, 9);
    }

    #[test]
    fn vector_of_a_note_deleted_meanwhile_is_not_stored() {
        let doc = RagDocument {
            id: 1,
            title: "Not".into(),
            category: "Genel".into(),
            content: "silinecek".into(),
        };
        let mut store = RagStoreInner {
            docs: vec![doc.clone()],
            ..RagStoreInner::default()
        };
        assert!(store.store_vector(&doc, vec![1.0]));
        store.docs.clear();
        store.vectors.clear();
        assert!(!store.store_vector(&doc, vec![1.0]));
        assert!(store.vectors.is_empty());
    }

    #[test]
    fn cosine_ranking_and_turkish_lexical_fallback_work() {
        let docs = vec![
            RagDocument {
                id: 1,
                title: "İstanbul Sprint Raporu".into(),
                category: "İş / E-posta".into(),
                content: "Bu hafta Bilge RAG entegrasyonu tamamlandı ve test edildi.".into(),
            },
            RagDocument {
                id: 2,
                title: "Alışveriş Listesi".into(),
                category: "Kişisel".into(),
                content: "Süt, ekmek, kahve çekirdeği alınacak.".into(),
            },
        ];

        let mut vecs = HashMap::new();
        vecs.insert(1, vec![0.95, 0.05]);
        vecs.insert(2, vec![0.05, 0.95]);

        let engine = TurkishRagEngine::from_in_memory_for_test(docs, vecs);

        // 1. Neural cosine similarity ranking
        let hits = engine.rank_documents("sprint raporu", Some(&[0.98, 0.02]), 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 1);
        assert!(hits[0].score > 0.95);

        // 2. Turkish-aware lexical fallback (İ -> i)
        let lex_hits = engine.rank_documents("istanbul sprint", None, 1);
        assert_eq!(lex_hits.len(), 1);
        assert_eq!(lex_hits[0].id, 1);
    }

    #[test]
    fn pruning_removes_only_vectors_of_unknown_notes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.dat");
        let entry = CachedVectorEntry { fingerprint: 1, vector: vec![0.5] };
        save_vector_cache(&path, &HashMap::from([(1, entry.clone()), (2, entry)]));
        prune_vector_cache(&path, &[1, 7]);
        assert_eq!(load_vector_cache(&path).keys().copied().collect::<Vec<_>>(), [1]);

        fs::write(&path, b"bozuk").unwrap();
        prune_vector_cache(&path, &[1]);
        assert_eq!(fs::read(&path).unwrap(), b"bozuk");
    }
}
