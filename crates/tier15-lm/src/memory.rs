//! Personalized contextual word memory & OOV lexicon for Tier 1.5.
//!
//! Uses the 30M model's 384-dim final hidden state (`state.xb`, captured for free before `lm_head`)
//! together with optional exact previous-word transitions and a two-tier privacy lifecycle:
//! - **Session RAM tier:** Activates inside the active session only once a word is seen at least
//!   `min_session_count` times (default 2, preventing single typos from being suggested).
//! - **Promoted tier (DPAPI-encrypted by caller):** Words seen in >= 3 distinct sessions (or
//!   explicitly pinned by the user) persist durably. Unpromoted words are NEVER serialized in
//!   plaintext — only salted 128-bit hashes track cross-restart session counts inside the blob.

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::{is_apostrophe, is_common_word, tr_to_lowercase};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Minimum distinct sessions required before an organic word promotes to durable storage.
pub const MEMORY_MIN_SESSIONS_FOR_PROMOTION: usize = 3;

const MEMORY_SCHEMA_VERSION: u32 = 1;
const MAX_PROMOTED_ENTRIES: usize = 2_000;
const MAX_STAGING_ENTRIES: usize = 512;
const MAX_STAGING_HASHES: usize = 16_384;
const MAX_REJECT_ENTRIES: usize = 512;
const MAX_PREV_WORDS_PER_ENTRY: usize = 8;
const KNN_TEMPERATURE: f32 = 0.08;

/// Which contextual signal drives next-word & mid-word memory scoring (also used for ablation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryMode {
    /// Neural kNN-LM (384-dim `state.xb`) + exact previous-word transitions + OOV prefix.
    Hybrid,
    /// Pure neural kNN-LM (384-dim `state.xb`) + OOV prefix (no lexical bigram signal).
    KnnOnly,
    /// Pure lexical personal lexicon + exact previous-word transitions + OOV prefix (no vectors).
    LexicalOnly,
}

/// Tunable hyperparameters for [`ContextualWordMemory`].
#[derive(Debug, Clone, Copy)]
pub struct MemoryConfig {
    pub mode: MemoryMode,
    /// Max quantized 384-dim context prototypes kept per `(app, word)`.
    pub max_prototypes: usize,
    /// Cosine similarity threshold above which a new context merges into an existing prototype.
    pub merge_cosine: f32,
    /// Minimum cosine similarity for a context prototype to contribute kNN mass.
    pub min_knn_sim: f32,
    /// Maximum kNN interpolation weight `lambda` for promoted/pinned entries.
    pub max_lambda_promoted: f32,
    /// Maximum kNN interpolation weight `lambda` for session-only RAM entries.
    pub max_lambda_session: f32,
    /// Minimum times an unpromoted, unpinned word must appear before being suggested (typo guard).
    pub min_session_count: u32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            mode: MemoryMode::Hybrid,
            max_prototypes: 3,
            merge_cosine: 0.72,
            min_knn_sim: 0.52,
            max_lambda_promoted: 0.40,
            max_lambda_session: 0.28,
            min_session_count: 2,
        }
    }
}

/// Compact `i8`-quantized prototype of the model's 384-dim pre-LM-head hidden state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedContext {
    pub vec_i8: Vec<i8>,
    pub norm: f32,
    pub hits: u32,
}

impl QuantizedContext {
    pub fn from_unit_f32(vec: &[f32]) -> Option<Self> {
        if vec.is_empty() {
            return None;
        }
        let mut q = Vec::with_capacity(vec.len());
        let mut norm2 = 0.0f32;
        for &v in vec {
            let clamped = (v * 127.0).round().clamp(-127.0, 127.0) as i8;
            let f = clamped as f32;
            norm2 += f * f;
            q.push(clamped);
        }
        let norm = norm2.sqrt();
        (norm > 1e-6).then_some(Self { vec_i8: q, norm, hits: 1 })
    }

    #[inline]
    pub fn cosine_with_unit_f32(&self, unit_query: &[f32]) -> f32 {
        if self.vec_i8.len() != unit_query.len() || self.norm <= 1e-6 {
            return 0.0;
        }
        let mut sums = [0.0f32; 8];
        let (cq, cv) = (unit_query.chunks_exact(8), self.vec_i8.chunks_exact(8));
        let rest: f32 = cq
            .remainder()
            .iter()
            .zip(cv.remainder())
            .map(|(&q, &v)| q * (v as f32))
            .sum();
        for (q, v) in cq.zip(cv) {
            for i in 0..8 {
                sums[i] += q[i] * (v[i] as f32);
            }
        }
        let dot = sums.iter().sum::<f32>() + rest;
        (dot / self.norm).clamp(-1.0, 1.0)
    }

    pub fn merge_unit_f32(&mut self, unit_vec: &[f32]) {
        if self.vec_i8.len() != unit_vec.len() || self.norm <= 1e-6 {
            return;
        }
        let w_old = self.hits.min(16) as f32;
        let inv_old = 1.0 / self.norm;
        let mut norm2 = 0.0f32;
        let blended: Vec<f32> = self
            .vec_i8
            .iter()
            .zip(unit_vec)
            .map(|(&oq, &nv)| {
                let v = (oq as f32) * inv_old * w_old + nv;
                norm2 += v * v;
                v
            })
            .collect();
        let inv_n = 1.0 / norm2.sqrt().max(1e-12);
        let mut q_norm2 = 0.0f32;
        for (dst, v) in self.vec_i8.iter_mut().zip(blended) {
            let q = ((v * inv_n) * 127.0).round().clamp(-127.0, 127.0) as i8;
            q_norm2 += (q as f32) * (q as f32);
            *dst = q;
        }
        self.norm = q_norm2.sqrt().max(1e-6);
        self.hits = self.hits.saturating_add(1);
    }
}

/// A single learned word record stored per `(app_tag, lower)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordEntry {
    pub word: String,
    pub lower: String,
    pub app_tag: u8,
    pub count: u32,
    pub accepted: u32,
    pub rejected: u32,
    pub last_session: u64,
    pub pinned: bool,
    pub contexts: Vec<QuantizedContext>,
    #[serde(default)]
    pub prev_words: Vec<(String, u32)>,
}

impl WordEntry {
    fn add_context(&mut self, unit_vec: &[f32], cfg: &MemoryConfig) {
        if unit_vec.is_empty() || cfg.max_prototypes == 0 || cfg.mode == MemoryMode::LexicalOnly {
            return;
        }
        if let Some((best_i, best_sim)) = self
            .contexts
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.cosine_with_unit_f32(unit_vec)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            if best_sim >= cfg.merge_cosine {
                self.contexts[best_i].merge_unit_f32(unit_vec);
                return;
            }
        }
        let Some(fresh) = QuantizedContext::from_unit_f32(unit_vec) else {
            return;
        };
        if self.contexts.len() < cfg.max_prototypes {
            self.contexts.push(fresh);
        } else if let Some((min_i, _)) = self.contexts.iter().enumerate().min_by_key(|(_, c)| c.hits)
        {
            self.contexts[min_i] = fresh;
        }
    }

    fn add_prev_word(&mut self, prev: Option<&str>) {
        let Some((_, prev_low)) = prev.and_then(sanitize_memory_word) else {
            return;
        };
        if let Some((_, cnt)) = self.prev_words.iter_mut().find(|(w, _)| w == &prev_low) {
            *cnt = cnt.saturating_add(1);
            return;
        }
        if self.prev_words.len() < MAX_PREV_WORDS_PER_ENTRY {
            self.prev_words.push((prev_low, 1));
        } else if let Some((min_i, _)) = self.prev_words.iter().enumerate().min_by_key(|(_, (_, c))| *c) {
            self.prev_words[min_i] = (prev_low, 1);
        }
    }

    fn prev_word_hits(&self, prev_lower: &str) -> u32 {
        self.prev_words
            .iter()
            .find(|(w, _)| w == prev_lower)
            .map_or(0, |(_, c)| *c)
    }

    fn best_context_sim(&self, unit_query: &[f32]) -> f32 {
        if unit_query.is_empty() || self.contexts.is_empty() {
            return 0.0;
        }
        self.contexts
            .iter()
            .map(|c| c.cosine_with_unit_f32(unit_query))
            .fold(0.0f32, f32::max)
    }

    fn quality(&self, current_session: u64) -> f32 {
        let base = 1.0
            + 0.35 * (self.count as f32).ln_1p()
            + 0.55 * (self.accepted as f32).ln_1p()
            + if self.pinned { 0.85 } else { 0.0 };
        let a = self.accepted as f32;
        let r = self.rejected as f32;
        let accept_ratio = (a + 1.0) / (a + r + 1.0);
        let gap = current_session.saturating_sub(self.last_session) as f32;
        let recency = if self.pinned { 1.0 } else { 1.0 / (1.0 + 0.015 * gap) };
        (base * accept_ratio * recency).max(0.05)
    }

    fn is_heavily_rejected(&self) -> bool {
        !self.pinned && self.rejected >= 2 && self.rejected > self.accepted.saturating_mul(2)
    }

    fn reject_multiplier(&self) -> f32 {
        if self.pinned || self.rejected == 0 {
            return 1.0;
        }
        let net = self.rejected.saturating_sub(self.accepted);
        if net == 0 { 1.0 } else { (1.0 / (1.0 + 0.65 * net as f32)).clamp(0.15, 1.0) }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct SessionTracker {
    sessions: [u64; MEMORY_MIN_SESSIONS_FOR_PROMOTION],
    seen_len: u8,
    count: u32,
    last_session: u64,
}

impl SessionTracker {
    fn record(&mut self, session: u64) -> bool {
        self.count = self.count.saturating_add(1);
        self.last_session = session;
        let len = (self.seen_len as usize).min(MEMORY_MIN_SESSIONS_FOR_PROMOTION);
        if !self.sessions[..len].contains(&session) && len < MEMORY_MIN_SESSIONS_FOR_PROMOTION {
            self.sessions[len] = session;
            self.seen_len = (len + 1) as u8;
        }
        (self.seen_len as usize) >= MEMORY_MIN_SESSIONS_FOR_PROMOTION
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedWordMemory {
    schema_version: u32,
    salt: [u8; 16],
    current_session: u64,
    promoted: Vec<WordEntry>,
    staging_hashes: Vec<([u8; 16], SessionTracker)>,
    rejections: Vec<([u8; 16], u32, u64)>,
}

/// A candidate word returned by [`ContextualWordMemory`] for fusion with Tier-1.5 logits.
#[derive(Debug, Clone)]
pub struct MemoryCandidate {
    pub word: String,
    pub lower: String,
    pub prob: f32,
    pub context_sim: f32,
    pub count: u32,
    pub promoted: bool,
    pub pinned: bool,
}

/// Result of querying [`ContextualWordMemory`] for the current typing slot.
#[derive(Debug, Clone, Default)]
pub struct MemoryQueryResult {
    pub lambda: f32,
    pub candidates: Vec<MemoryCandidate>,
    pub rejections: HashMap<String, f32>,
}

/// Dashboard / export representation of a learned word across apps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordMemorySummaryItem {
    pub word: String,
    pub lower: String,
    pub count: u32,
    pub accepted: u32,
    pub rejected: u32,
    pub contexts: usize,
    pub pinned: bool,
    pub promoted: bool,
    pub sessions_seen: u8,
    pub sessions_required: u8,
    pub apps: Vec<u8>,
    pub is_oov: bool,
}

/// Aggregated snapshot of the Tier-1.5 personal word memory for UI display and JSON export.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WordMemorySnapshot {
    pub current_session: u64,
    pub promoted_count: usize,
    pub session_count: usize,
    pub total_contexts: usize,
    pub oov_count: usize,
    pub promoted: Vec<WordMemorySummaryItem>,
    pub session: Vec<WordMemorySummaryItem>,
}

struct MemoryState {
    salt: [u8; 16],
    current_session: u64,
    promoted: HashMap<(u8, String), WordEntry>,
    staging: HashMap<(u8, String), WordEntry>,
    staging_hashes: HashMap<[u8; 16], SessionTracker>,
    persisted_rejects: HashMap<[u8; 16], (u32, u64)>,
    session_rejects: HashMap<(u8, String), u32>,
}

impl Default for MemoryState {
    fn default() -> Self {
        Self {
            salt: generate_salt(),
            current_session: 1,
            promoted: HashMap::new(),
            staging: HashMap::new(),
            staging_hashes: HashMap::new(),
            persisted_rejects: HashMap::new(),
            session_rejects: HashMap::new(),
        }
    }
}

/// Thread-safe kNN-LM contextual neural word memory & personal OOV lexicon.
pub struct ContextualWordMemory {
    config: MemoryConfig,
    state: RwLock<MemoryState>,
    dirty: AtomicBool,
    has_rejections: AtomicBool,
}

impl Default for ContextualWordMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextualWordMemory {
    pub fn new() -> Self {
        Self::with_config(MemoryConfig::default())
    }

    pub fn with_config(config: MemoryConfig) -> Self {
        Self {
            config,
            state: RwLock::new(MemoryState::default()),
            dirty: AtomicBool::new(false),
            has_rejections: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn has_rejections(&self) -> bool {
        self.has_rejections.load(Ordering::Acquire)
    }

    pub fn config(&self) -> MemoryConfig {
        self.config
    }

    /// Loads durable promoted entries and salted staging hashes from a `bincode` payload,
    /// advancing `current_session` by 1 so each process startup naturally begins a new session.
    pub fn load_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        let persisted: PersistedWordMemory = bincode::deserialize(bytes)
            .map_err(|e| format!("Tier-1.5 kelime hafızası çözülemedi: {e}"))?;
        if persisted.schema_version != MEMORY_SCHEMA_VERSION {
            return Err(format!("Desteklenmeyen kelime hafızası sürümü: {}", persisted.schema_version));
        }
        let mut guard = self.state.write().map_err(|_| "Kelime hafızası kilitlenemedi".to_string())?;
        guard.salt = persisted.salt;
        guard.current_session = persisted.current_session.saturating_add(1).max(1);
        guard.promoted = persisted.promoted.into_iter().map(|e| ((e.app_tag, e.lower.clone()), e)).collect();
        guard.staging.clear();
        guard.staging_hashes = persisted.staging_hashes.into_iter().collect();
        guard.persisted_rejects = persisted.rejections.into_iter().map(|(h, c, s)| (h, (c, s))).collect();
        guard.session_rejects.clear();
        let any_rej = !guard.persisted_rejects.is_empty()
            || guard.promoted.values().any(|e| e.rejected > 0);
        self.has_rejections.store(any_rej, Ordering::Release);
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// Serializes promoted entries + salted staging hashes to binary bytes (DPAPI-encrypted by caller).
    /// Unpromoted word text and context vectors in `staging` are NEVER serialized, and `prev_words`
    /// inside promoted entries are filtered to promoted-only words so once-seen words never leak.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let guard = self.state.read().map_err(|_| "Kelime hafızası okunamadı".to_string())?;
        let promoted_lowers: HashSet<&str> =
            guard.promoted.values().map(|e| e.lower.as_str()).collect();
        let promoted: Vec<WordEntry> = guard
            .promoted
            .values()
            .map(|e| {
                let mut cloned = e.clone();
                cloned
                    .prev_words
                    .retain(|(w, _)| promoted_lowers.contains(w.as_str()));
                cloned
            })
            .collect();
        let payload = PersistedWordMemory {
            schema_version: MEMORY_SCHEMA_VERSION,
            salt: guard.salt,
            current_session: guard.current_session,
            promoted,
            staging_hashes: guard.staging_hashes.iter().map(|(&k, &v)| (k, v)).collect(),
            rejections: guard.persisted_rejects.iter().map(|(&k, &(c, s))| (k, c, s)).collect(),
        };
        bincode::serialize(&payload)
            .map_err(|e| format!("Tier-1.5 kelime hafızası serileştirilemedi: {e}"))
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_clean(&self) {
        self.dirty.store(false, Ordering::Release);
    }

    pub fn start_new_session(&self) {
        if let Ok(mut guard) = self.state.write() {
            guard.current_session = guard.current_session.saturating_add(1).max(1);
            self.dirty.store(true, Ordering::Release);
        }
    }

    pub fn current_session(&self) -> u64 {
        self.state.read().map(|g| g.current_session).unwrap_or(1)
    }

    pub fn reset(&self) {
        if let Ok(mut guard) = self.state.write() {
            *guard = MemoryState::default();
            self.has_rejections.store(false, Ordering::Release);
            self.dirty.store(true, Ordering::Release);
        }
    }

    /// Observes a typed or accepted word with its 384-dim unit context vector and optional previous word.
    pub fn observe_word(
        &self,
        raw_word: &str,
        context_vec: &[f32],
        prev_word: Option<&str>,
        app_tag: u8,
        accepted: bool,
    ) -> bool {
        let Some((clean_word, lower)) = sanitize_memory_word(raw_word) else {
            return false;
        };
        // Common Turkish function words ("bir", "ve", "için", ...) are already well-modeled by
        // the 30M base weights; skip them so personal memory focuses on meaningful user vocabulary.
        if is_common_word(&lower) {
            return false;
        }
        let Ok(mut guard) = self.state.write() else {
            return false;
        };

        let session = guard.current_session;
        let key = (app_tag, lower.clone());
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);

        if let Some(entry) = guard.promoted.get_mut(&key) {
            entry.count = entry.count.saturating_add(1);
            if accepted {
                entry.accepted = entry.accepted.saturating_add(1);
            }
            entry.last_session = session;
            if should_update_display_casing(&entry.word, &clean_word) {
                entry.word = clean_word;
            }
            entry.add_context(context_vec, &self.config);
            entry.add_prev_word(prev_word);
            self.dirty.store(true, Ordering::Release);
            return true;
        }

        let mut tracker = guard.staging_hashes.get(&hash_key).copied().unwrap_or_default();
        let ready = tracker.record(session);

        let entry = guard.staging.entry(key.clone()).or_insert_with(|| WordEntry {
            word: clean_word.clone(),
            lower: lower.clone(),
            app_tag,
            count: 0,
            accepted: 0,
            rejected: 0,
            last_session: session,
            pinned: false,
            contexts: Vec::new(),
            prev_words: Vec::new(),
        });
        entry.count = entry.count.saturating_add(1).max(tracker.count);
        if accepted {
            entry.accepted = entry.accepted.saturating_add(1);
        }
        entry.last_session = session;
        if should_update_display_casing(&entry.word, &clean_word) {
            entry.word = clean_word;
        }
        entry.add_context(context_vec, &self.config);
        entry.add_prev_word(prev_word);

        if ready {
            guard.staging_hashes.remove(&hash_key);
            if let Some(mut promoted_entry) = guard.staging.remove(&key) {
                if let Some((r, _)) = guard.persisted_rejects.remove(&hash_key) {
                    promoted_entry.rejected = promoted_entry.rejected.saturating_add(r);
                }
                if let Some(r) = guard.session_rejects.remove(&key) {
                    promoted_entry.rejected = promoted_entry.rejected.saturating_add(r);
                }
                guard.promoted.insert(key, promoted_entry);
                prune_map(&mut guard.promoted, MAX_PROMOTED_ENTRIES, |e| {
                    (e.pinned, e.last_session, e.count + e.accepted * 2)
                });
            }
        } else {
            guard.staging_hashes.insert(hash_key, tracker);
            prune_map(&mut guard.staging_hashes, MAX_STAGING_HASHES, |t| {
                (false, t.seen_len as u64, t.last_session.min(u32::MAX as u64) as u32)
            });
            prune_map(&mut guard.staging, MAX_STAGING_ENTRIES, |e| {
                (false, e.last_session, e.count)
            });
        }

        self.dirty.store(true, Ordering::Release);
        true
    }

    /// Explicitly pins a user-added word directly into durable promoted memory.
    pub fn pin_word(
        &self,
        raw_word: &str,
        context_vec: &[f32],
        prev_word: Option<&str>,
        app_tag: u8,
    ) -> Result<String, String> {
        let Some((clean_word, lower)) = sanitize_memory_word(raw_word) else {
            return Err("Geçerli bir kelime girin (en az 2 harf, boşluksuz).".to_string());
        };
        let mut guard = self.state.write().map_err(|_| "Kelime hafızası kilitlenemedi".to_string())?;
        let session = guard.current_session;
        let key = (app_tag, lower.clone());
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);

        guard.staging_hashes.remove(&hash_key);
        guard.persisted_rejects.remove(&hash_key);
        guard.session_rejects.remove(&key);
        let staged = guard.staging.remove(&key);

        let entry = guard.promoted.entry(key).or_insert_with(|| {
            staged.map_or_else(
                || WordEntry {
                    word: clean_word.clone(),
                    lower: lower.clone(),
                    app_tag,
                    count: 1,
                    accepted: 1,
                    rejected: 0,
                    last_session: session,
                    pinned: true,
                    contexts: Vec::new(),
                    prev_words: Vec::new(),
                },
                |mut s| {
                    s.pinned = true;
                    s.rejected = 0;
                    s
                },
            )
        });
        entry.word = clean_word.clone();
        entry.pinned = true;
        entry.rejected = 0;
        entry.last_session = session;
        entry.count = entry.count.max(1);
        entry.add_context(context_vec, &self.config);
        entry.add_prev_word(prev_word);
        prune_map(&mut guard.promoted, MAX_PROMOTED_ENTRIES, |e| {
            (e.pinned, e.last_session, e.count + e.accepted * 2)
        });

        self.dirty.store(true, Ordering::Release);
        Ok(clean_word)
    }

    pub fn record_rejected(&self, raw_word: &str, app_tag: u8) {
        let Some((_, lower)) = sanitize_memory_word(raw_word) else {
            return;
        };
        let Ok(mut guard) = self.state.write() else {
            return;
        };
        let session = guard.current_session;
        let key = (app_tag, lower.clone());
        if let Some(entry) = guard.promoted.get_mut(&key) {
            entry.rejected = entry.rejected.saturating_add(1);
            entry.last_session = session;
            self.has_rejections.store(true, Ordering::Release);
            self.dirty.store(true, Ordering::Release);
            return;
        }
        if let Some(entry) = guard.staging.get_mut(&key) {
            entry.rejected = entry.rejected.saturating_add(1);
            entry.last_session = session;
        }
        *guard.session_rejects.entry(key).or_insert(0) += 1;
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);
        let p = guard.persisted_rejects.entry(hash_key).or_insert((0, session));
        p.0 = p.0.saturating_add(1);
        p.1 = session;
        prune_map(&mut guard.persisted_rejects, MAX_REJECT_ENTRIES, |&(c, s)| (false, s, c));
        self.has_rejections.store(true, Ordering::Release);
        self.dirty.store(true, Ordering::Release);
    }

    /// Undoes the most recent single observation of `raw_word` when the user immediately backspaces
    /// across a word boundary to fix a typo.
    pub fn retract_recent_word(&self, raw_word: &str, app_tag: u8) {
        let Some((_, lower)) = sanitize_memory_word(raw_word) else {
            return;
        };
        let Ok(mut guard) = self.state.write() else {
            return;
        };
        let key = (app_tag, lower.clone());
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);
        if let Some(entry) = guard.staging.get_mut(&key) {
            if entry.count <= 1 {
                guard.staging.remove(&key);
                if let Some(t) = guard.staging_hashes.get_mut(&hash_key) {
                    if t.count <= 1 {
                        guard.staging_hashes.remove(&hash_key);
                    } else {
                        t.count -= 1;
                    }
                }
            } else {
                entry.count -= 1;
                if let Some(t) = guard.staging_hashes.get_mut(&hash_key) {
                    t.count = t.count.saturating_sub(1);
                }
            }
            self.dirty.store(true, Ordering::Release);
        } else if let Some(entry) = guard.promoted.get_mut(&key) {
            if !entry.pinned && entry.count > 1 {
                entry.count -= 1;
                self.dirty.store(true, Ordering::Release);
            }
        }
    }

    /// Removes a word across all apps from promoted, staging, hashes, and rejections.
    pub fn forget_word(&self, raw_word: &str) -> bool {
        let trimmed = raw_word.trim();
        if trimmed.is_empty() {
            return false;
        }
        let lower = tr_to_lowercase(trimmed);
        let Ok(mut guard) = self.state.write() else {
            return false;
        };
        let mut removed = false;
        let before = guard.promoted.len();
        guard.promoted.retain(|(_, w), _| w != &lower);
        removed |= guard.promoted.len() < before;
        let before = guard.staging.len();
        guard.staging.retain(|(_, w), _| w != &lower);
        removed |= guard.staging.len() < before;
        let before = guard.session_rejects.len();
        guard.session_rejects.retain(|(_, w), _| w != &lower);
        removed |= guard.session_rejects.len() < before;
        for entry in guard.promoted.values_mut() {
            let before_prev = entry.prev_words.len();
            entry.prev_words.retain(|(w, _)| w != &lower);
            removed |= entry.prev_words.len() < before_prev;
        }
        for entry in guard.staging.values_mut() {
            let before_prev = entry.prev_words.len();
            entry.prev_words.retain(|(w, _)| w != &lower);
            removed |= entry.prev_words.len() < before_prev;
        }
        let salt = guard.salt;
        for app_tag in 0u8..=4u8 {
            let h = keyed_hash(&salt, app_tag, &lower);
            removed |= guard.staging_hashes.remove(&h).is_some();
            removed |= guard.persisted_rejects.remove(&h).is_some();
        }
        if removed {
            self.dirty.store(true, Ordering::Release);
        }
        removed
    }

    pub fn query(
        &self,
        context_vec: &[f32],
        app_tag: u8,
        typed_lower: &str,
        prev_word: Option<&str>,
        limit: usize,
    ) -> MemoryQueryResult {
        let Ok(guard) = self.state.read() else {
            return MemoryQueryResult::default();
        };
        if guard.promoted.is_empty() && guard.staging.is_empty() && guard.session_rejects.is_empty()
        {
            return MemoryQueryResult::default();
        }
        let session = guard.current_session;
        let prev_lower = prev_word.and_then(|p| sanitize_memory_word(p).map(|(_, l)| l));

        let mut rejections: HashMap<String, f32> = HashMap::new();
        for ((ea, lower), &rej) in &guard.session_rejects {
            if *ea == app_tag || *ea == 0 {
                let m = (1.0 / (1.0 + 0.65 * rej as f32)).clamp(0.15, 1.0);
                rejections.entry(lower.clone()).and_modify(|v| *v = v.min(m)).or_insert(m);
            }
        }
        for ((ea, lower), entry) in &guard.promoted {
            if (*ea == app_tag || *ea == 0) && entry.rejected > 0 {
                let m = entry.reject_multiplier();
                if m < 1.0 {
                    rejections.entry(lower.clone()).and_modify(|v| *v = v.min(m)).or_insert(m);
                }
            }
        }

        if typed_lower.is_empty() {
            self.query_next_word(&guard, context_vec, app_tag, prev_lower.as_deref(), session, limit, rejections)
        } else {
            self.query_prefix(&guard, context_vec, app_tag, typed_lower, prev_lower.as_deref(), session, limit, rejections)
        }
    }

    pub fn rejection_factor_for(&self, lower: &str, app_tag: u8) -> f32 {
        let Ok(guard) = self.state.read() else {
            return 1.0;
        };
        if let Some(e) = guard.promoted.get(&(app_tag, lower.to_string())) {
            return e.reject_multiplier();
        }
        if let Some(&r) = guard.session_rejects.get(&(app_tag, lower.to_string())) {
            return (1.0 / (1.0 + 0.65 * r as f32)).clamp(0.15, 1.0);
        }
        if !guard.persisted_rejects.is_empty() {
            let h = keyed_hash(&guard.salt, app_tag, lower);
            if let Some(&(r, _)) = guard.persisted_rejects.get(&h) {
                return (1.0 / (1.0 + 0.65 * r as f32)).clamp(0.15, 1.0);
            }
        }
        1.0
    }

    fn is_eligible(&self, entry: &WordEntry, is_promoted: bool) -> bool {
        if entry.is_heavily_rejected() {
            return false;
        }
        if is_promoted || entry.pinned || entry.accepted > 0 {
            return true;
        }
        // Typo guard: unpromoted session words must appear at least `min_session_count` times.
        entry.count >= self.config.min_session_count
    }

    #[allow(clippy::too_many_arguments)]
    fn query_next_word(
        &self,
        guard: &MemoryState,
        context_vec: &[f32],
        app_tag: u8,
        prev_lower: Option<&str>,
        session: u64,
        limit: usize,
        rejections: HashMap<String, f32>,
    ) -> MemoryQueryResult {
        if limit == 0 {
            return MemoryQueryResult { lambda: 0.0, candidates: Vec::new(), rejections };
        }
        let use_knn = self.config.mode != MemoryMode::LexicalOnly && !context_vec.is_empty();
        let use_lex = self.config.mode != MemoryMode::KnnOnly && prev_lower.is_some();

        // Map lower -> (display, signal_strength [0..1], weight, promoted, count, strong, pinned)
        let mut hits: HashMap<&str, (&str, f32, f32, bool, u32, bool, bool)> = HashMap::new();
        for (entry, is_promoted) in guard.promoted.values().map(|e| (e, true)).chain(guard.staging.values().map(|e| (e, false))) {
            if !self.is_eligible(entry, is_promoted) {
                continue;
            }
            let knn_sim = if use_knn { entry.best_context_sim(context_vec) } else { 0.0 };
            let lex_hits = if use_lex {
                prev_lower.map_or(0, |p| entry.prev_word_hits(p))
            } else {
                0
            };
            // Convert exact prev-word bigram hits into a comparable similarity-scale signal.
            let lex_sim = if lex_hits >= 2 {
                (0.62 + 0.08 * (lex_hits as f32).ln()).min(0.84)
            } else if lex_hits == 1 && (is_promoted || entry.pinned) {
                0.56
            } else {
                0.0
            };
            let sim = match self.config.mode {
                MemoryMode::KnnOnly => knn_sim,
                MemoryMode::LexicalOnly => lex_sim,
                MemoryMode::Hybrid => knn_sim.max(lex_sim) + if knn_sim >= self.config.min_knn_sim && lex_hits > 0 { 0.06 } else { 0.0 },
            };
            // Unpromoted session-only entries require near-identical context match (`>= 0.90`) at
            // 0-letter word boundaries so random single-session coincidences never degrade general LM accuracy.
            let min_sim_req = if is_promoted || entry.pinned {
                self.config.min_knn_sim
            } else {
                if entry.count < 2 && entry.accepted == 0 {
                    continue;
                }
                0.90
            };
            if sim < min_sim_req {
                continue;
            }
            let app_mul = if entry.app_tag == app_tag { 1.0 } else if entry.app_tag == 0 || entry.pinned { 0.85 } else { 0.68 };
            let tier_mul = if is_promoted { 1.0 } else { 0.72 };
            let weight = app_mul * tier_mul * entry.quality(session);
            let strong = entry.pinned || entry.accepted > 0;
            hits.entry(entry.lower.as_str())
                .and_modify(|cur| {
                    if sim > cur.1 || (sim == cur.1 && entry.app_tag == app_tag) {
                        cur.0 = entry.word.as_str();
                        cur.1 = sim;
                    }
                    cur.2 += weight;
                    cur.3 |= is_promoted;
                    cur.4 = cur.4.max(entry.count);
                    cur.5 |= strong;
                    cur.6 |= entry.pinned;
                })
                .or_insert((entry.word.as_str(), sim, weight, is_promoted, entry.count, strong, entry.pinned));
        }

        if hits.is_empty() {
            return MemoryQueryResult { lambda: 0.0, candidates: Vec::new(), rejections };
        }
        let mut ranked: Vec<_> = hits.into_iter().map(|(l, v)| (l, v.0, v.1, v.2, v.3, v.4, v.5, v.6)).collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
        ranked.truncate(limit.max(8));

        let max_sim = ranked[0].2;
        let mut weights = Vec::with_capacity(ranked.len());
        let mut sum_w = 0.0f32;
        for &(_, _, sim, w, _, _, _, _) in &ranked {
            let s = ((sim - max_sim) / KNN_TEMPERATURE).exp() * w;
            weights.push(s);
            sum_w += s;
        }
        if sum_w <= 1e-12 {
            return MemoryQueryResult { lambda: 0.0, candidates: Vec::new(), rejections };
        }

        let top_promoted = ranked[0].4;
        let top_pinned = ranked[0].7;
        let top_floor = if top_promoted || top_pinned { self.config.min_knn_sim } else { 0.90 };
        let sim_ramp = ((max_sim - top_floor) / (0.98 - top_floor).max(0.05)).clamp(0.0, 1.0);
        let ev = if ranked[0].6 { 1.0 } else { (ranked[0].5 as f32) / (ranked[0].5 as f32 + 1.5) };
        let cap = if top_promoted { self.config.max_lambda_promoted } else { self.config.max_lambda_session };
        let lambda = (cap * sim_ramp * ev).clamp(0.0, cap);

        let mut candidates: Vec<MemoryCandidate> = ranked
            .into_iter()
            .zip(weights)
            .map(|((lower, word, sim, _, promoted, count, _, pinned), w)| MemoryCandidate {
                word: word.to_string(),
                lower: lower.to_string(),
                prob: w / sum_w,
                context_sim: sim,
                count,
                promoted,
                pinned,
            })
            .collect();
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        candidates.truncate(limit);
        MemoryQueryResult { lambda, candidates, rejections }
    }

    #[allow(clippy::too_many_arguments)]
    fn query_prefix(
        &self,
        guard: &MemoryState,
        context_vec: &[f32],
        app_tag: u8,
        typed_lower: &str,
        prev_lower: Option<&str>,
        session: u64,
        limit: usize,
        rejections: HashMap<String, f32>,
    ) -> MemoryQueryResult {
        let typed_chars = typed_lower.chars().count();
        if typed_chars < 2 || limit == 0 {
            return MemoryQueryResult { lambda: 0.0, candidates: Vec::new(), rejections };
        }
        let use_knn = self.config.mode != MemoryMode::LexicalOnly && !context_vec.is_empty();
        let use_lex = self.config.mode != MemoryMode::KnnOnly && prev_lower.is_some();

        // Map lower -> (display, mass, best_sim, count, promoted, pinned)
        let mut matches: HashMap<&str, (&str, f32, f32, u32, bool, bool)> = HashMap::new();
        for (entry, is_promoted) in guard.promoted.values().map(|e| (e, true)).chain(guard.staging.values().map(|e| (e, false))) {
            if !self.is_eligible(entry, is_promoted) {
                continue;
            }
            if entry.lower.as_str() == typed_lower || !entry.lower.starts_with(typed_lower) {
                continue;
            }
            let sim = if use_knn { entry.best_context_sim(context_vec) } else { 0.0 };
            let lex_hits = if use_lex { prev_lower.map_or(0, |p| entry.prev_word_hits(p)) } else { 0 };
            let sim_req = if is_promoted || entry.pinned {
                self.config.min_knn_sim
            } else {
                0.90
            };
            let has_ctx = sim >= sim_req || (is_promoted && lex_hits >= 2);
            let coverage = (typed_chars as f32) / (entry.lower.chars().count().max(typed_chars) as f32);
            // Require >= 3 typed letters for promoted words; for unpromoted uncontextualized
            // session words, require >= 3 observations and >= 50% word coverage so shared Turkish
            // stems (e.g. "çalış...", "gönd...") never cause false-positive completions.
            if !has_ctx && !entry.pinned {
                if is_promoted && typed_chars < 3 {
                    continue;
                }
                if !is_promoted && (entry.count < 4 || typed_chars < 4 || coverage < 0.50) {
                    continue;
                }
            }
            let app_mul = if entry.app_tag == app_tag { 1.0 } else if entry.app_tag == 0 || entry.pinned { 0.85 } else { 0.70 };
            let ctx_mul = if sim >= sim_req {
                1.0 + 3.0 * ((sim - sim_req) / (0.90 - sim_req).max(0.05)).clamp(0.0, 1.0)
            } else {
                1.0
            } + if lex_hits > 0 { 0.6 * (lex_hits as f32).ln_1p() } else { 0.0 };
            let base_mass = if entry.pinned { 0.045 } else if is_promoted { 0.028 } else { 0.018 };
            let mass = base_mass * app_mul * ctx_mul * entry.quality(session).min(3.5) * (0.65 + 0.70 * coverage);
            matches
                .entry(entry.lower.as_str())
                .and_modify(|cur| {
                    if mass > cur.1 { cur.0 = entry.word.as_str(); cur.1 = mass; }
                    cur.2 = cur.2.max(sim);
                    cur.3 = cur.3.max(entry.count);
                    cur.4 |= is_promoted;
                    cur.5 |= entry.pinned;
                })
                .or_insert((entry.word.as_str(), mass, sim, entry.count, is_promoted, entry.pinned));
        }

        let mut candidates: Vec<MemoryCandidate> = matches
            .into_iter()
            .map(|(lower, (word, mass, sim, count, promoted, pinned))| MemoryCandidate {
                word: word.to_string(),
                lower: lower.to_string(),
                prob: mass.min(0.45),
                context_sim: sim,
                count,
                promoted,
                pinned,
            })
            .collect();
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        candidates.truncate(limit);
        MemoryQueryResult { lambda: 0.0, candidates, rejections }
    }

    /// Builds a clean UI/export snapshot, marking which words are OOV relative to `is_in_base_vocab`.
    pub fn snapshot<F>(&self, is_in_base_vocab: F) -> WordMemorySnapshot
    where
        F: Fn(&str) -> bool,
    {
        let Ok(guard) = self.state.read() else {
            return WordMemorySnapshot::default();
        };
        let aggregate = |entries: &HashMap<(u8, String), WordEntry>, promoted_flag: bool| -> Vec<WordMemorySummaryItem> {
            let mut by_lower: HashMap<&str, WordMemorySummaryItem> = HashMap::new();
            for entry in entries.values() {
                let sessions_seen = if promoted_flag || entry.pinned {
                    MEMORY_MIN_SESSIONS_FOR_PROMOTION as u8
                } else {
                    let h = keyed_hash(&guard.salt, entry.app_tag, &entry.lower);
                    guard.staging_hashes.get(&h).map_or(1, |t| t.seen_len.max(1))
                };
                by_lower
                    .entry(entry.lower.as_str())
                    .and_modify(|item| {
                        item.count = item.count.saturating_add(entry.count);
                        item.accepted = item.accepted.saturating_add(entry.accepted);
                        item.rejected = item.rejected.saturating_add(entry.rejected);
                        item.contexts += entry.contexts.len();
                        item.pinned |= entry.pinned;
                        item.sessions_seen = item.sessions_seen.max(sessions_seen);
                        if !item.apps.contains(&entry.app_tag) { item.apps.push(entry.app_tag); }
                        if should_update_display_casing(&item.word, &entry.word) { item.word = entry.word.clone(); }
                    })
                    .or_insert_with(|| WordMemorySummaryItem {
                        word: entry.word.clone(),
                        lower: entry.lower.clone(),
                        count: entry.count,
                        accepted: entry.accepted,
                        rejected: entry.rejected,
                        contexts: entry.contexts.len(),
                        pinned: entry.pinned,
                        promoted: promoted_flag,
                        sessions_seen,
                        sessions_required: MEMORY_MIN_SESSIONS_FOR_PROMOTION as u8,
                        apps: vec![entry.app_tag],
                        is_oov: !is_in_base_vocab(&entry.lower),
                    });
            }
            let mut list: Vec<_> = by_lower.into_values().collect();
            list.sort_by(|a, b| b.pinned.cmp(&a.pinned).then_with(|| b.count.cmp(&a.count)).then_with(|| a.lower.cmp(&b.lower)));
            list
        };

        let promoted = aggregate(&guard.promoted, true);
        let promoted_lowers: HashSet<&str> = promoted.iter().map(|i| i.lower.as_str()).collect();
        let mut session = aggregate(&guard.staging, false);
        session.retain(|i| !promoted_lowers.contains(i.lower.as_str()));

        let total_contexts = promoted.iter().chain(&session).map(|i| i.contexts).sum();
        let oov_count = promoted.iter().chain(&session).filter(|i| i.is_oov).count();
        WordMemorySnapshot {
            current_session: guard.current_session,
            promoted_count: promoted.len(),
            session_count: session.len(),
            total_contexts,
            oov_count,
            promoted,
            session,
        }
    }
}

/// Cleans and validates a word before entering Tier-1.5 word memory (defense-in-depth alongside PII filter).
pub fn sanitize_memory_word(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim().trim_matches(|c: char| !c.is_alphanumeric() && !is_apostrophe(c));
    let char_count = trimmed.chars().count();
    if !(2..=40).contains(&char_count) || trimmed.chars().any(char::is_whitespace) {
        return None;
    }
    if trimmed.contains("://") || trimmed.contains('@') {
        return None;
    }
    let (mut alpha, mut digit) = (0usize, 0usize);
    for ch in trimmed.chars() {
        if ch.is_alphabetic() { alpha += 1; }
        else if ch.is_ascii_digit() { digit += 1; }
        else if !is_apostrophe(ch) && ch != '-' && ch != '_' { return None; }
    }
    if alpha < 2 || digit > alpha {
        return None;
    }
    Some((trimmed.to_string(), tr_to_lowercase(trimmed)))
}

fn should_update_display_casing(existing: &str, candidate: &str) -> bool {
    let ex_up = existing.chars().any(char::is_uppercase);
    let ca_up = candidate.chars().any(char::is_uppercase);
    let ca_all_up = candidate.chars().filter(|c| c.is_alphabetic()).all(char::is_uppercase);
    !ex_up && ca_up && !ca_all_up
}

fn generate_salt() -> [u8; 16] {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let pid = std::process::id();
    let mut r1 = RandomState::new().build_hasher();
    r1.write_u128(nanos);
    let mut r2 = RandomState::new().build_hasher();
    r2.write_u32(pid);
    let mut h = Sha256::new();
    h.update(b"trflow-tier15-mem-salt-v1:");
    h.update(r1.finish().to_le_bytes());
    h.update(r2.finish().to_le_bytes());
    h.update(nanos.to_le_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize()[..16]);
    out
}

fn keyed_hash(salt: &[u8; 16], app_tag: u8, lower: &str) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(salt);
    h.update([app_tag]);
    h.update(lower.as_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize()[..16]);
    out
}

fn prune_map<K, V, F>(map: &mut HashMap<K, V>, max_len: usize, rank_fn: F)
where
    K: Eq + std::hash::Hash + Clone,
    F: Fn(&V) -> (bool, u64, u32),
{
    // Batch-prune with 25% hysteresis (amortized O(1) instead of sorting on every insert).
    let high_water = max_len + (max_len / 4).max(32);
    if map.len() < high_water {
        return;
    }
    let mut victims: Vec<(K, (bool, u64, u32))> = map.iter().map(|(k, v)| (k.clone(), rank_fn(v))).collect();
    let drop_count = map.len() - max_len;
    victims.select_nth_unstable_by_key(drop_count, |(_, rank)| *rank);
    for (k, (pinned, _, _)) in victims.into_iter().take(drop_count) {
        if !pinned {
            map.remove(&k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(dim: usize, hot: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[hot % dim] = 1.0;
        v
    }

    fn unit_mix(dim: usize, a: usize, b: usize, wa: f32, wb: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[a % dim] = wa;
        v[b % dim] = wb;
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v { *x /= n; }
        v
    }

    #[test]
    fn typo_guard_blocks_single_occurrence_and_promotes_on_session_three() {
        let mem = ContextualWordMemory::new();
        let ctx = unit_vec(384, 7);

        // Single typo in session 1 must NOT be suggested yet!
        assert!(mem.observe_word("PoyrazAPI", &ctx, Some("servis"), 4, false));
        assert!(mem.query(&ctx, 4, "", Some("servis"), 5).candidates.is_empty());
        assert!(mem.query(&ctx, 4, "poyr", Some("servis"), 5).candidates.is_empty());

        // Repeated occurrence (3x in tight context) in session 1 activates session-instant RAM memory!
        assert!(mem.observe_word("PoyrazAPI", &ctx, Some("servis"), 4, false));
        assert!(mem.observe_word("PoyrazAPI", &ctx, Some("servis"), 4, false));
        let res1 = mem.query(&ctx, 4, "", Some("servis"), 5);
        assert!(res1.lambda > 0.0);
        assert_eq!(res1.candidates[0].word, "PoyrazAPI");
        assert!(!res1.candidates[0].promoted);

        // Serialized bytes before session 3 MUST NOT contain plaintext unpromoted word!
        let bytes_s1 = mem.to_bytes().expect("serialize s1");
        assert!(!bytes_s1.windows(b"PoyrazAPI".len()).any(|w| w == b"PoyrazAPI" || w == b"poyrazapi"));

        // Restart -> Session 2
        let mem2 = ContextualWordMemory::new();
        mem2.load_bytes(&bytes_s1).expect("load s1");
        assert_eq!(mem2.current_session(), 2);
        assert!(mem2.observe_word("PoyrazAPI", &ctx, Some("servis"), 4, false));
        let bytes_s2 = mem2.to_bytes().expect("serialize s2");
        assert!(!bytes_s2.windows(b"PoyrazAPI".len()).any(|w| w == b"PoyrazAPI" || w == b"poyrazapi"));

        // Restart -> Session 3 -> PROMOTED!
        let mem3 = ContextualWordMemory::new();
        mem3.load_bytes(&bytes_s2).expect("load s2");
        assert_eq!(mem3.current_session(), 3);
        assert!(mem3.observe_word("PoyrazAPI", &ctx, Some("servis"), 4, false));
        let res3 = mem3.query(&ctx, 4, "", Some("servis"), 5);
        assert!(res3.candidates[0].promoted);
        assert!(res3.lambda > res1.lambda, "promoted lambda {} should exceed session lambda {}", res3.lambda, res1.lambda);

        // Restart -> Session 4 -> survives reload!
        let bytes_s3 = mem3.to_bytes().expect("serialize s3");
        let mem4 = ContextualWordMemory::new();
        mem4.load_bytes(&bytes_s3).expect("load s3");
        let res4 = mem4.query(&ctx, 4, "", Some("servis"), 5);
        assert_eq!(res4.candidates[0].word, "PoyrazAPI");
        assert!(res4.candidates[0].promoted);
    }

    #[test]
    fn context_clustering_and_prefix_oov_completion() {
        let mem = ContextualWordMemory::new();
        let ctx_a = unit_mix(384, 1, 2, 0.9, 0.4);
        let ctx_a2 = unit_mix(384, 1, 2, 0.85, 0.5);
        let ctx_b = unit_vec(384, 200);

        mem.pin_word("VadiDB", &ctx_a, Some("sunucu"), 4).expect("pin");
        mem.observe_word("VadiDB", &ctx_a2, Some("sunucu"), 4, true);
        mem.observe_word("VadiDB", &ctx_b, Some("kümeye"), 4, false);

        let snap = mem.snapshot(|_| false);
        assert_eq!(snap.promoted_count, 1);
        assert_eq!(snap.promoted[0].contexts, 2);
        assert!(snap.promoted[0].is_oov);

        let unrelated = unit_vec(384, 300);
        let pref = mem.query(&unrelated, 4, "vadi", None, 5);
        assert_eq!(pref.candidates.len(), 1);
        assert_eq!(pref.candidates[0].word, "VadiDB");
    }

    #[test]
    fn rejections_dampen_and_forget_removes_word() {
        let mem = ContextualWordMemory::new();
        let ctx = unit_vec(384, 12);
        mem.observe_word("selamlar", &ctx, None, 1, false);
        mem.observe_word("selamlar", &ctx, None, 1, false);
        mem.record_rejected("selamlar", 1);
        mem.record_rejected("selamlar", 1);

        assert!(mem.query(&ctx, 1, "", None, 5).candidates.is_empty());
        assert!(mem.rejection_factor_for("selamlar", 1) < 0.5);
        assert!(mem.forget_word("selamlar"));
        assert_eq!(mem.rejection_factor_for("selamlar", 1), 1.0);
    }

    #[test]
    fn prev_words_never_leak_unpromoted_word_and_forget_cleans_all_references() {
        let mem = ContextualWordMemory::new();
        let ctx = unit_vec(384, 3);
        // Promote "ilettim" and "eskiproje" across 3 sessions
        for _ in 0..3 {
            mem.observe_word("ilettim", &ctx, None, 1, false);
            mem.observe_word("EskiProje", &ctx, None, 1, false);
            mem.start_new_session();
        }
        // Observe an unpromoted once-seen word right before promoted "ilettim"
        mem.observe_word("GizliProjeAdi", &unit_vec(384, 4), None, 1, false);
        mem.observe_word("ilettim", &ctx, Some("GizliProjeAdi"), 1, false);
        // Also observe promoted "EskiProje" right before "ilettim"
        mem.observe_word("ilettim", &ctx, Some("EskiProje"), 1, false);

        let bytes = mem.to_bytes().expect("serialize");
        assert!(
            !bytes.windows(b"gizliprojeadi".len()).any(|w| w == b"gizliprojeadi"),
            "once-seen unpromoted word leaked into serialized prev_words!"
        );
        assert!(
            bytes.windows(b"eskiproje".len()).any(|w| w == b"eskiproje"),
            "promoted word should be present before forget"
        );

        // Forget both words: neither may remain in any prev_words or serialized blob
        assert!(mem.forget_word("GizliProjeAdi"));
        assert!(mem.forget_word("EskiProje"));
        let bytes_after = mem.to_bytes().expect("serialize after forget");
        assert!(!bytes_after.windows(b"gizliprojeadi".len()).any(|w| w == b"gizliprojeadi"));
        assert!(!bytes_after.windows(b"eskiproje".len()).any(|w| w == b"eskiproje"));
    }
}
