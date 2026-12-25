//! Personalized lexical word memory & OOV lexicon for Tier 1.5.
//!
//! Tracks the user's personal words (proper nouns, project names, acronyms, technical terms)
//! together with exact previous-word transitions using a two-tier privacy lifecycle:
//! - **Session RAM tier:** Activates inside the active session only after repeated use
//!   (blocking single typos from ever being suggested).
//! - **Promoted tier (DPAPI-encrypted by caller):** Words seen in >= 3 distinct sessions (or
//!   explicitly pinned by the user) persist durably. Unpromoted words are NEVER serialized in
//!   plaintext — only salted 128-bit hashes track cross-restart session counts inside the blob.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::{is_apostrophe, is_common_word, plain_word_cow, tr_to_lowercase};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Minimum distinct sessions required before an organic word promotes to durable storage.
pub const MEMORY_MIN_SESSIONS_FOR_PROMOTION: usize = 3;

const MEMORY_SCHEMA_VERSION: u32 = 1;
const MAX_PROMOTED_ENTRIES: usize = 2_000;
const MAX_STAGING_ENTRIES: usize = 2_048;
const MAX_STAGING_HASHES: usize = 16_384;
const MAX_REJECT_ENTRIES: usize = 512;
const MAX_PREV_WORDS_PER_ENTRY: usize = 8;
const SOFTMAX_TEMPERATURE: f32 = 0.08;
const MIN_BIGRAM_SCORE: f32 = 0.62;

/// Hyperparameters for [`WordMemory`].
#[derive(Debug, Clone, Copy)]
pub struct MemoryConfig {
    /// Maximum bigram interpolation weight `lambda` for promoted/pinned entries.
    pub max_lambda_promoted: f32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_lambda_promoted: 0.36,
        }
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
    #[serde(default)]
    pub prev_words: Vec<(String, u32)>,
}

impl WordEntry {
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
        } else if let Some((min_i, _)) =
            self.prev_words.iter().enumerate().min_by_key(|(_, (_, c))| *c)
        {
            self.prev_words[min_i] = (prev_low, 1);
        }
    }

    /// How often the word followed `prev`.
    fn hits_after(&self, prev: &str) -> u32 {
        self.prev_words.iter().find(|(w, _)| w == prev).map_or(0, |(_, hits)| *hits)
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
        let recency = if self.pinned {
            1.0
        } else {
            1.0 / (1.0 + 0.015 * gap)
        };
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
        if net == 0 {
            1.0
        } else {
            (1.0 / (1.0 + 0.65 * net as f32)).clamp(0.15, 1.0)
        }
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

/// A candidate word returned by [`WordMemory`] for fusion with Tier-1.5 logits.
#[derive(Debug, Clone)]
pub struct MemoryCandidate {
    pub word: String,
    pub lower: String,
    pub prob: f32,
    pub count: u32,
    pub promoted: bool,
    pub pinned: bool,
}

/// Result of querying [`WordMemory`] for the current typing slot.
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
    pub pinned: bool,
    pub promoted: bool,
    pub is_oov: bool,
    pub sessions_seen: u8,
    pub sessions_required: u8,
}

/// Full UI snapshot combining durable promoted words and current-session staging words.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WordMemorySnapshot {
    pub current_session: u64,
    pub promoted_count: usize,
    pub session_count: usize,
    pub oov_count: usize,
    pub promoted: Vec<WordMemorySummaryItem>,
    pub session: Vec<WordMemorySummaryItem>,
}

/// The lowercased word and the kind of app. Maps with it are sorted, so words with the same
/// beginning stand together.
type WordKey = (String, u8);

#[derive(Debug)]
struct MemoryState {
    salt: [u8; 16],
    current_session: u64,
    promoted: BTreeMap<WordKey, WordEntry>,
    /// Volatile RAM-only staging entries for the current session (never persisted in plaintext).
    staging: BTreeMap<WordKey, WordEntry>,
    /// Salted 128-bit hashes persisted inside the DPAPI blob so 3-session promotion survives restarts.
    staging_hashes: HashMap<[u8; 16], SessionTracker>,
    /// Rejections persisted by salted hash (for base-LM words not promoted into `promoted`).
    persisted_rejects: HashMap<[u8; 16], (u32, u64)>,
    /// Volatile plaintext lookup of rejected words from the current session.
    session_rejects: HashMap<WordKey, u32>,
    /// Promoted words by the word they followed at least twice. Kept up while typing; an entry may
    /// be outdated, so what it points to is checked again.
    followers: HashMap<String, BTreeSet<WordKey>>,
}

impl MemoryState {
    fn new_empty() -> Self {
        Self {
            salt: generate_salt(),
            current_session: 1,
            promoted: BTreeMap::new(),
            staging: BTreeMap::new(),
            staging_hashes: HashMap::new(),
            persisted_rejects: HashMap::new(),
            session_rejects: HashMap::new(),
            followers: HashMap::new(),
        }
    }

    /// Notes which words the promoted word `key` has followed.
    fn index_followers(&mut self, key: &WordKey) {
        let Some(entry) = self.promoted.get(key) else {
            return;
        };
        for (prev, _) in entry.prev_words.iter().filter(|(_, hits)| *hits >= 2) {
            match self.followers.get_mut(prev) {
                Some(words) if words.contains(key) => {}
                Some(words) => _ = words.insert(key.clone()),
                None => _ = self.followers.insert(prev.clone(), BTreeSet::from([key.clone()])),
            }
        }
    }

    /// Starts the index over, after words were removed.
    fn reindex(&mut self) {
        self.followers.clear();
        let keys: Vec<WordKey> = self.promoted.keys().cloned().collect();
        for key in &keys {
            self.index_followers(key);
        }
    }

    fn limit_promoted(&mut self) {
        let surplus = surplus(self.promoted.iter(), MAX_PROMOTED_ENTRIES, |e| {
            (e.pinned, e.last_session, e.count + e.accepted * 2)
        });
        if !surplus.is_empty() {
            for key in surplus {
                self.promoted.remove(&key);
            }
            self.reindex();
        }
    }

    /// Takes one rejection of a word back. Returns `true` if there was one.
    fn forgive(&mut self, key: &WordKey, hash_key: &[u8; 16]) -> bool {
        let mut changed = false;
        if let Some(count) = self.session_rejects.get_mut(key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.session_rejects.remove(key);
            }
            changed = true;
        }
        if let Some((count, _)) = self.persisted_rejects.get_mut(hash_key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.persisted_rejects.remove(hash_key);
            }
            changed = true;
        }
        for map in [&mut self.promoted, &mut self.staging] {
            if let Some(entry) = map.get_mut(key).filter(|e| e.rejected > 0) {
                entry.rejected -= 1;
                changed = true;
            }
        }
        changed
    }
}

/// Thread-safe personalized lexical word memory for Tier-1.5.
pub struct WordMemory {
    config: MemoryConfig,
    state: RwLock<MemoryState>,
    dirty: AtomicBool,
    has_rejections: AtomicBool,
}

impl Default for WordMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl WordMemory {
    pub fn new() -> Self {
        Self::with_config(MemoryConfig::default())
    }

    pub fn with_config(config: MemoryConfig) -> Self {
        Self {
            config,
            state: RwLock::new(MemoryState::new_empty()),
            dirty: AtomicBool::new(false),
            has_rejections: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn config(&self) -> MemoryConfig {
        self.config
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_rejections(&self) -> bool {
        self.has_rejections.load(Ordering::Acquire)
    }

    pub fn mark_clean(&self) {
        self.dirty.store(false, Ordering::Release);
    }

    /// For a caller that marked the memory clean but could not save it after all.
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub fn current_session(&self) -> u64 {
        self.state.read().map_or(1, |s| s.current_session)
    }

    /// Advances the session counter (called on startup and after long idle gaps).
    pub fn start_new_session(&self) -> u64 {
        let Ok(mut guard) = self.state.write() else {
            return 1;
        };
        guard.current_session = guard.current_session.saturating_add(1).max(1);
        self.dirty.store(true, Ordering::Release);
        guard.current_session
    }

    /// Clears everything in RAM (both promoted and volatile staging). Caller must also delete disk file.
    pub fn reset(&self) {
        if let Ok(mut guard) = self.state.write() {
            *guard = MemoryState::new_empty();
            self.has_rejections.store(false, Ordering::Release);
            self.dirty.store(true, Ordering::Release);
        }
    }

    /// Serializes ONLY promoted words (with `prev_words` restricted to promoted entries), salted
    /// staging hashes, and salted rejection hashes. Unpromoted words NEVER appear in plaintext.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let guard = self
            .state
            .read()
            .map_err(|_| "word memory lock poisoned".to_string())?;
        let promoted_lowers: HashSet<&str> =
            guard.promoted.values().map(|e| e.lower.as_str()).collect();
        let promoted: Vec<WordEntry> = guard
            .promoted
            .values()
            .cloned()
            .map(|mut e| {
                e.prev_words
                    .retain(|(prev, _)| promoted_lowers.contains(prev.as_str()));
                e
            })
            .collect();
        let payload = PersistedWordMemory {
            schema_version: MEMORY_SCHEMA_VERSION,
            salt: guard.salt,
            current_session: guard.current_session,
            promoted,
            staging_hashes: guard.staging_hashes.iter().map(|(&k, &v)| (k, v)).collect(),
            rejections: guard
                .persisted_rejects
                .iter()
                .map(|(&k, &(c, s))| (k, c, s))
                .collect(),
        };
        bincode::serialize(&payload).map_err(|e| format!("word memory serialize failed: {e}"))
    }

    /// Loads persisted bytes produced by [`Self::to_bytes`] and advances the session counter for
    /// this new run.
    pub fn load_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        let payload: PersistedWordMemory =
            bincode::deserialize(bytes).map_err(|e| format!("word memory deserialize failed: {e}"))?;
        if payload.schema_version != MEMORY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported word memory schema version: {}",
                payload.schema_version
            ));
        }
        let mut guard = self
            .state
            .write()
            .map_err(|_| "word memory lock poisoned".to_string())?;
        guard.salt = payload.salt;
        guard.current_session = payload.current_session.saturating_add(1);
        guard.promoted.clear();
        let mut any_rejects = !payload.rejections.is_empty();
        for e in payload.promoted {
            if e.rejected > 0 {
                any_rejects = true;
            }
            guard.promoted.insert((e.lower.clone(), e.app_tag), e);
        }
        guard.staging.clear();
        guard.session_rejects.clear();
        guard.staging_hashes = payload.staging_hashes.into_iter().collect();
        guard.persisted_rejects = payload
            .rejections
            .into_iter()
            .map(|(k, c, s)| (k, (c, s)))
            .collect();
        guard.reindex();
        self.has_rejections.store(any_rejects, Ordering::Release);
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// Records a word typed or accepted by the user.
    ///
    /// Caller MUST already have passed `raw_word` through `style_profile::is_sensitive_or_pii`.
    pub fn observe_word(
        &self,
        raw_word: &str,
        prev_word: Option<&str>,
        app_tag: u8,
        accepted: bool,
    ) -> bool {
        let Some((clean_word, lower)) = sanitize_memory_word(raw_word) else {
            return false;
        };
        let Ok(mut guard) = self.state.write() else {
            return false;
        };
        let session = guard.current_session;
        let key = (lower.clone(), app_tag);
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);
        if accepted && guard.forgive(&key, &hash_key) {
            self.dirty.store(true, Ordering::Release);
        }
        if is_common_word(&lower) {
            return false;
        }

        if let Some(entry) = guard.promoted.get_mut(&key) {
            entry.count = entry.count.saturating_add(1);
            if accepted {
                entry.accepted = entry.accepted.saturating_add(1);
            }
            entry.last_session = session;
            if should_update_display_casing(&entry.word, &clean_word) {
                entry.word = clean_word;
            }
            entry.add_prev_word(prev_word);
            guard.index_followers(&key);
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
        entry.add_prev_word(prev_word);

        if ready {
            guard.staging_hashes.remove(&hash_key);
            if let Some(mut promoted_entry) = guard.staging.remove(&key) {
                // The kept count includes this session's, which the entry has counted as well.
                guard.session_rejects.remove(&key);
                if let Some((r, _)) = guard.persisted_rejects.remove(&hash_key) {
                    promoted_entry.rejected = promoted_entry.rejected.max(r);
                }
                guard.promoted.insert(key.clone(), promoted_entry);
                guard.index_followers(&key);
                guard.limit_promoted();
            }
        } else {
            guard.staging_hashes.insert(hash_key, tracker);
            let old = surplus(guard.staging_hashes.iter(), MAX_STAGING_HASHES, |t| {
                (
                    false,
                    t.seen_len as u64,
                    t.last_session.min(u32::MAX as u64) as u32,
                )
            });
            for key in old {
                guard.staging_hashes.remove(&key);
            }
            let old = surplus(guard.staging.iter(), MAX_STAGING_ENTRIES, |e| {
                (false, e.last_session, e.count)
            });
            for key in old {
                guard.staging.remove(&key);
            }
        }

        self.dirty.store(true, Ordering::Release);
        true
    }

    /// Explicitly pins a user-added word directly into durable promoted memory.
    pub fn pin_word(&self, raw_word: &str, app_tag: u8) -> Result<String, String> {
        let Some((clean_word, lower)) = sanitize_memory_word(raw_word) else {
            return Err("Geçerli bir kelime girin (en az 2 harf, boşluksuz).".to_string());
        };
        let mut guard = self
            .state
            .write()
            .map_err(|_| "Kelime hafızası kilitlenemedi".to_string())?;
        let session = guard.current_session;
        let key = (lower.clone(), app_tag);
        let hash_key = keyed_hash(&guard.salt, app_tag, &lower);

        guard.staging_hashes.remove(&hash_key);
        guard.persisted_rejects.remove(&hash_key);
        guard.session_rejects.remove(&key);
        let staged = guard.staging.remove(&key);

        let entry = guard.promoted.entry(key.clone()).or_insert_with(|| {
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
        guard.index_followers(&key);
        guard.limit_promoted();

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
        let key = (lower.clone(), app_tag);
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
        let old = surplus(guard.persisted_rejects.iter(), MAX_REJECT_ENTRIES, |&(c, s)| {
            (false, s, c)
        });
        for key in old {
            guard.persisted_rejects.remove(&key);
        }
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
        let key = (lower.clone(), app_tag);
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

    /// Removes a word across all apps from promoted, staging, `prev_words`, hashes, and rejections.
    pub fn forget_word(&self, raw_word: &str) -> bool {
        let lower = tr_to_lowercase(&plain_word_cow(raw_word));
        if lower.is_empty() {
            return false;
        }
        let Ok(mut guard) = self.state.write() else {
            return false;
        };
        let mut removed = false;
        let before = guard.promoted.len();
        guard.promoted.retain(|(w, _), _| w != &lower);
        removed |= guard.promoted.len() < before;
        let before = guard.staging.len();
        guard.staging.retain(|(w, _), _| w != &lower);
        removed |= guard.staging.len() < before;
        let before = guard.session_rejects.len();
        guard.session_rejects.retain(|(w, _), _| w != &lower);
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
            guard.reindex();
            self.dirty.store(true, Ordering::Release);
        }
        removed
    }

    pub fn query(
        &self,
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
        let prev_lower = prev_word.and_then(|p| sanitize_memory_word(p).map(|(_, l)| l));

        let mut rejections: HashMap<String, f32> = HashMap::new();
        if self.has_rejections() {
            for ((lower, ea), &rej) in &guard.session_rejects {
                if *ea == app_tag || *ea == 0 {
                    let m = (1.0 / (1.0 + 0.65 * rej as f32)).clamp(0.15, 1.0);
                    rejections
                        .entry(lower.clone())
                        .and_modify(|v| *v = v.min(m))
                        .or_insert(m);
                }
            }
            for ((lower, ea), entry) in &guard.promoted {
                if (*ea == app_tag || *ea == 0) && entry.rejected > 0 {
                    let m = entry.reject_multiplier();
                    if m < 1.0 {
                        rejections
                            .entry(lower.clone())
                            .and_modify(|v| *v = v.min(m))
                            .or_insert(m);
                    }
                }
            }
        }

        if typed_lower.is_empty() {
            self.query_next_word(&guard, app_tag, prev_lower.as_deref(), limit, rejections)
        } else {
            self.query_prefix(
                &guard,
                app_tag,
                typed_lower,
                prev_lower.as_deref(),
                limit,
                rejections,
            )
        }
    }

    pub fn rejection_factor_for(&self, lower: &str, app_tag: u8) -> f32 {
        let Ok(guard) = self.state.read() else {
            return 1.0;
        };
        if let Some(e) = guard.promoted.get(&(lower.to_string(), app_tag)) {
            return e.reject_multiplier();
        }
        if let Some(&r) = guard.session_rejects.get(&(lower.to_string(), app_tag)) {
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

    fn query_next_word(
        &self,
        state: &MemoryState,
        app_tag: u8,
        prev_lower: Option<&str>,
        limit: usize,
        rejections: HashMap<String, f32>,
    ) -> MemoryQueryResult {
        let Some(prev) = prev_lower else {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        };
        let Some(postings) = state.followers.get(prev) else {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        };
        if limit == 0 || postings.is_empty() {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        }

        // Map lower -> (display, score, weight, promoted, count, pinned)
        let mut hits: HashMap<&str, (&str, f32, f32, bool, u32, bool)> = HashMap::new();
        for entry in postings.iter().filter_map(|key| state.promoted.get(key)) {
            let lex_hits = entry.hits_after(prev);
            if lex_hits < 2 || entry.is_heavily_rejected() {
                continue;
            }
            let score = (MIN_BIGRAM_SCORE + 0.08 * (lex_hits as f32).ln()).min(0.84);
            let app_mul = if entry.app_tag == app_tag {
                1.0
            } else if entry.app_tag == 0 || entry.pinned {
                0.85
            } else {
                0.68
            };
            let weight = app_mul * entry.quality(state.current_session);
            hits.entry(entry.lower.as_str())
                .and_modify(|cur| {
                    if score > cur.1 || (score == cur.1 && entry.app_tag == app_tag) {
                        cur.0 = entry.word.as_str();
                        cur.1 = score;
                    }
                    cur.2 += weight;
                    cur.4 = cur.4.max(entry.count);
                    cur.5 |= entry.pinned;
                })
                .or_insert((
                    entry.word.as_str(),
                    score,
                    weight,
                    true,
                    entry.count,
                    entry.pinned,
                ));
        }

        if hits.is_empty() {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        }
        let mut ranked: Vec<_> = hits
            .into_iter()
            .map(|(l, v)| (l, v.0, v.1, v.2, v.3, v.4, v.5))
            .collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2));
        // Keep top 24 hits in the softmax denominator so high-fanout bigrams naturally lower
        // `top.prob` (concentration gate) instead of being artificially sharpened.
        ranked.truncate(limit.max(24));

        let max_score = ranked[0].2;
        let mut weights = Vec::with_capacity(ranked.len());
        let mut sum_w = 0.0f32;
        for &(_, _, score, w, _, _, _) in &ranked {
            let s = ((score - max_score) / SOFTMAX_TEMPERATURE).exp() * w;
            weights.push(s);
            sum_w += s;
        }
        if sum_w <= 1e-12 {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        }

        let mut candidates: Vec<MemoryCandidate> = ranked
            .into_iter()
            .zip(weights)
            .map(|((lower, word, _, _, promoted, count, pinned), w)| MemoryCandidate {
                word: word.to_string(),
                lower: lower.to_string(),
                prob: w / sum_w,
                count,
                promoted,
                pinned,
            })
            .collect();
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));

        let top = &candidates[0];
        let ramp = ((max_score - MIN_BIGRAM_SCORE) / (0.92 - MIN_BIGRAM_SCORE)).clamp(0.0, 1.0);
        let ev = if top.pinned {
            1.0
        } else {
            (top.count as f32) / (top.count as f32 + 1.5)
        };
        // Concentration gate: when a generic prev_word precedes many words equally, collapse lambda.
        let conc = ((top.prob - 0.25) / 0.45).clamp(0.0, 1.0);
        let cap = self.config.max_lambda_promoted;
        let lambda = (cap * ramp * ev * conc).clamp(0.0, cap);

        candidates.truncate(limit);
        MemoryQueryResult {
            lambda,
            candidates,
            rejections,
        }
    }

    fn query_prefix<'a>(
        &self,
        state: &'a MemoryState,
        app_tag: u8,
        typed_lower: &str,
        prev_lower: Option<&str>,
        limit: usize,
        rejections: HashMap<String, f32>,
    ) -> MemoryQueryResult {
        let typed_chars = typed_lower.chars().count();
        if typed_chars < 2 || limit == 0 {
            return MemoryQueryResult {
                lambda: 0.0,
                candidates: Vec::new(),
                rejections,
            };
        }
        let from = (typed_lower.to_string(), 0);
        let same_beginning = |map: &'a BTreeMap<WordKey, WordEntry>| {
            map.range(from.clone()..)
                .map(|(_, entry)| entry)
                .take_while(|entry| entry.lower.starts_with(typed_lower))
        };
        let entries = same_beginning(&state.promoted)
            .map(|e| (true, e))
            .chain(same_beginning(&state.staging).map(|e| (false, e)));

        let prev_is_informative = prev_lower.is_some_and(|p| !is_common_word(p));

        // Map lower -> (display, mass, count, promoted, pinned)
        let mut matches: HashMap<&str, (&str, f32, u32, bool, bool)> = HashMap::new();
        for (promoted, entry) in entries {
            if entry.lower == typed_lower || entry.is_heavily_rejected() {
                continue;
            }
            let coverage = (typed_chars as f32) / (entry.lower.chars().count() as f32);
            if !entry.pinned {
                if promoted && (typed_chars < 3 || coverage < 0.45) {
                    continue;
                }
                if !promoted && (entry.count < 4 || typed_chars < 4 || coverage < 0.50) {
                    continue;
                }
            }
            let lex_hits = prev_lower.map_or(0, |p| entry.hits_after(p));
            let app_mul = if entry.app_tag == app_tag {
                1.0
            } else if entry.app_tag == 0 || entry.pinned {
                0.85
            } else {
                0.70
            };
            let ctx_mul = 1.0
                + if prev_is_informative && lex_hits >= 2 {
                    0.6 * (lex_hits as f32).ln_1p()
                } else {
                    0.0
                };
            let base_mass = if entry.pinned {
                0.045
            } else if promoted {
                0.028
            } else {
                0.018
            };
            let mass = base_mass
                * app_mul
                * ctx_mul
                * entry.quality(state.current_session).min(3.5)
                * (0.65 + 0.70 * coverage);
            matches
                .entry(entry.lower.as_str())
                .and_modify(|cur| {
                    if mass > cur.1 {
                        cur.0 = entry.word.as_str();
                        cur.1 = mass;
                    }
                    cur.2 = cur.2.max(entry.count);
                    cur.3 |= promoted;
                    cur.4 |= entry.pinned;
                })
                .or_insert((
                    entry.word.as_str(),
                    mass,
                    entry.count,
                    promoted,
                    entry.pinned,
                ));
        }

        let mut candidates: Vec<MemoryCandidate> = matches
            .into_iter()
            .map(|(lower, (word, mass, count, promoted, pinned))| MemoryCandidate {
                word: word.to_string(),
                lower: lower.to_string(),
                prob: mass.min(0.45),
                count,
                promoted,
                pinned,
            })
            .collect();
        candidates.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        candidates.truncate(limit);
        MemoryQueryResult {
            lambda: 0.0,
            candidates,
            rejections,
        }
    }

    /// Builds a clean UI/export snapshot, marking which words are OOV relative to `is_in_base_vocab`.
    pub fn snapshot<F>(&self, is_in_base_vocab: F) -> WordMemorySnapshot
    where
        F: Fn(&str) -> bool,
    {
        let Ok(guard) = self.state.read() else {
            return WordMemorySnapshot::default();
        };
        let aggregate = |entries: &BTreeMap<WordKey, WordEntry>,
                         promoted_flag: bool|
         -> Vec<WordMemorySummaryItem> {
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
                        item.pinned |= entry.pinned;
                        item.sessions_seen = item.sessions_seen.max(sessions_seen);
                        if should_update_display_casing(&item.word, &entry.word) {
                            item.word = entry.word.clone();
                        }
                    })
                    .or_insert_with(|| WordMemorySummaryItem {
                        word: entry.word.clone(),
                        lower: entry.lower.clone(),
                        count: entry.count,
                        accepted: entry.accepted,
                        rejected: entry.rejected,
                        pinned: entry.pinned,
                        promoted: promoted_flag,
                        is_oov: !is_in_base_vocab(&entry.lower),
                        sessions_seen,
                        sessions_required: MEMORY_MIN_SESSIONS_FOR_PROMOTION as u8,
                    });
            }
            let mut list: Vec<WordMemorySummaryItem> = by_lower.into_values().collect();
            list.sort_by(|a, b| {
                b.pinned
                    .cmp(&a.pinned)
                    .then_with(|| b.count.cmp(&a.count))
                    .then_with(|| a.lower.cmp(&b.lower))
            });
            list
        };

        let promoted = aggregate(&guard.promoted, true);
        let session = aggregate(&guard.staging, false);
        let oov_count = promoted.iter().chain(&session).filter(|i| i.is_oov).count();
        WordMemorySnapshot {
            current_session: guard.current_session,
            promoted_count: promoted.len(),
            session_count: session.len(),
            oov_count,
            promoted,
            session,
        }
    }
}

/// Validates and trims a candidate word for Tier-1.5 personal memory, returning `(display, lower)`.
pub fn sanitize_memory_word(raw: &str) -> Option<(String, String)> {
    let plain = plain_word_cow(raw.trim_matches(|c: char| !c.is_alphanumeric()));
    let trimmed = plain.as_ref();
    let char_count = trimmed.chars().count();
    if !(2..=40).contains(&char_count) || trimmed.chars().any(char::is_whitespace) {
        return None;
    }
    if trimmed.contains("://") || trimmed.contains('@') {
        return None;
    }
    let (mut alpha, mut digit) = (0usize, 0usize);
    for ch in trimmed.chars() {
        if ch.is_alphabetic() {
            alpha += 1;
        } else if ch.is_ascii_digit() {
            digit += 1;
        } else if !is_apostrophe(ch) && ch != '-' && ch != '_' {
            return None;
        }
    }
    if alpha < 2 || digit > alpha {
        return None;
    }
    Some((trimmed.to_string(), tr_to_lowercase(trimmed)))
}

fn should_update_display_casing(existing: &str, incoming: &str) -> bool {
    let inc_has_upper = incoming.chars().any(char::is_uppercase);
    let ext_has_upper = existing.chars().any(char::is_uppercase);
    let inc_has_mixed = incoming.chars().skip(1).any(char::is_uppercase);
    let ext_has_mixed = existing.chars().skip(1).any(char::is_uppercase);
    (inc_has_mixed && !ext_has_mixed) || (inc_has_upper && !ext_has_upper)
}

fn generate_salt() -> [u8; 16] {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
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

/// The lowest ranked keys that are too many, none of them pinned (the first part of the rank).
/// Empty until there are 25% too many, so that not every new word costs a pass over all.
fn surplus<'a, K, V, F>(
    items: impl ExactSizeIterator<Item = (&'a K, &'a V)>,
    max_len: usize,
    rank_fn: F,
) -> Vec<K>
where
    K: Clone + 'a,
    V: 'a,
    F: Fn(&V) -> (bool, u64, u32),
{
    let len = items.len();
    if len < max_len + (max_len / 4).max(32) {
        return Vec::new();
    }
    let mut ranked: Vec<_> = items.map(|(k, v)| (k, rank_fn(v))).collect();
    let drop_count = len - max_len;
    ranked.select_nth_unstable_by_key(drop_count, |(_, rank)| *rank);
    ranked.truncate(drop_count);
    ranked.into_iter().filter(|(_, rank)| !rank.0).map(|(k, _)| k.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typo_guard_blocks_single_occurrence_and_promotes_on_session_three() {
        let mem = WordMemory::new();

        // Single typo in session 1 must NOT be suggested yet.
        assert!(mem.observe_word("PoyrazAPI", Some("servis"), 4, false));
        assert!(mem.query(4, "", Some("servis"), 5).candidates.is_empty());
        assert!(mem.query(4, "poyra", Some("servis"), 5).candidates.is_empty());

        // Repeated occurrence (4x in session 1) activates session-instant RAM memory.
        assert!(mem.observe_word("PoyrazAPI", Some("servis"), 4, false));
        assert!(mem.observe_word("PoyrazAPI", Some("servis"), 4, false));
        assert!(mem.observe_word("PoyrazAPI", Some("servis"), 4, false));
        let res1 = mem.query(4, "poyra", Some("servis"), 5);
        assert!(!res1.candidates.is_empty());
        assert_eq!(res1.candidates[0].word, "PoyrazAPI");
        assert!(!res1.candidates[0].promoted);

        // Serialized bytes before session 3 MUST NOT contain plaintext unpromoted word.
        let bytes_s1 = mem.to_bytes().expect("serialize s1");
        assert!(
            !bytes_s1
                .windows(b"PoyrazAPI".len())
                .any(|w| w == b"PoyrazAPI" || w == b"poyrazapi")
        );

        // Restart -> Session 2
        let mem2 = WordMemory::new();
        mem2.load_bytes(&bytes_s1).expect("load s1");
        assert_eq!(mem2.current_session(), 2);
        assert!(mem2.observe_word("PoyrazAPI", Some("servis"), 4, false));
        let bytes_s2 = mem2.to_bytes().expect("serialize s2");
        assert!(
            !bytes_s2
                .windows(b"PoyrazAPI".len())
                .any(|w| w == b"PoyrazAPI" || w == b"poyrazapi")
        );

        // Restart -> Session 3 -> PROMOTED!
        let mem3 = WordMemory::new();
        mem3.load_bytes(&bytes_s2).expect("load s2");
        assert_eq!(mem3.current_session(), 3);
        assert!(mem3.observe_word("PoyrazAPI", Some("servis"), 4, false));
        assert!(mem3.observe_word("PoyrazAPI", Some("servis"), 4, false));
        let res3 = mem3.query(4, "", Some("servis"), 5);
        assert!(!res3.candidates.is_empty());
        assert!(res3.candidates[0].promoted);
        assert!(res3.lambda > 0.0, "promoted bigram should yield positive lambda");

        // Restart -> Session 4 -> survives reload!
        let bytes_s3 = mem3.to_bytes().expect("serialize s3");
        let mem4 = WordMemory::new();
        mem4.load_bytes(&bytes_s3).expect("load s3");
        let res4 = mem4.query(4, "poyra", Some("servis"), 5);
        assert_eq!(res4.candidates[0].word, "PoyrazAPI");
        assert!(res4.candidates[0].promoted);
    }

    #[test]
    fn pinned_word_completes_oov_prefix() {
        let mem = WordMemory::new();
        mem.pin_word("VadiDB", 4).expect("pin");
        let snap = mem.snapshot(|_| false);
        assert_eq!(snap.promoted_count, 1);
        assert!(snap.promoted[0].is_oov);

        let pref = mem.query(4, "vadi", None, 5);
        assert_eq!(pref.candidates.len(), 1);
        assert_eq!(pref.candidates[0].word, "VadiDB");
        assert!(pref.candidates[0].pinned);
    }

    #[test]
    fn rejections_dampen_and_forget_removes_word() {
        let mem = WordMemory::new();
        mem.observe_word("selamlar", None, 1, false);
        mem.observe_word("selamlar", None, 1, false);
        mem.record_rejected("selamlar", 1);
        mem.record_rejected("selamlar", 1);

        assert!(mem.query(1, "", None, 5).candidates.is_empty());
        assert!(mem.rejection_factor_for("selamlar", 1) < 0.5);
        assert!(mem.forget_word("selamlar"));
        assert_eq!(mem.rejection_factor_for("selamlar", 1), 1.0);
    }

    #[test]
    fn prev_words_never_leak_unpromoted_word_and_forget_cleans_all_references() {
        let mem = WordMemory::new();
        // Promote "ilettim" and "EskiProje" across 3 sessions.
        for _ in 0..3 {
            mem.observe_word("ilettim", None, 1, false);
            mem.observe_word("EskiProje", None, 1, false);
            mem.start_new_session();
        }
        // Observe an unpromoted once-seen word right before promoted "ilettim".
        mem.observe_word("GizliProjeAdi", None, 1, false);
        mem.observe_word("ilettim", Some("GizliProjeAdi"), 1, false);
        // Also observe promoted "EskiProje" right before "ilettim".
        mem.observe_word("ilettim", Some("EskiProje"), 1, false);

        let bytes = mem.to_bytes().expect("serialize");
        assert!(
            !bytes
                .windows(b"gizliprojeadi".len())
                .any(|w| w == b"gizliprojeadi"),
            "once-seen unpromoted word leaked into serialized prev_words!"
        );
        assert!(
            bytes.windows(b"eskiproje".len()).any(|w| w == b"eskiproje"),
            "promoted word should be present before forget"
        );

        // Forget both words: neither may remain in any prev_words or serialized blob.
        assert!(mem.forget_word("GizliProjeAdi"));
        assert!(mem.forget_word("EskiProje"));
        let bytes_after = mem.to_bytes().expect("serialize after forget");
        assert!(
            !bytes_after
                .windows(b"gizliprojeadi".len())
                .any(|w| w == b"gizliprojeadi")
        );
        assert!(
            !bytes_after
                .windows(b"eskiproje".len())
                .any(|w| w == b"eskiproje")
        );
    }

    #[test]
    fn full_2000_word_query_stays_fast() {
        let m = WordMemory::new();
        for _s in 0..3 {
            for i in 0..2000 {
                let tag: String = (0..5)
                    .map(|d| (b'a' + ((i / 10usize.pow(d)) % 10) as u8) as char)
                    .collect();
                let prev = if i % 200 == 0 {
                    "rapor".to_string()
                } else {
                    format!("onceki{}", i % 200)
                };
                m.observe_word(&format!("kelime{tag}x"), Some(&prev), 1, false);
            }
            m.start_new_session();
        }
        let mut next_ms: Vec<f64> = (0..200)
            .map(|_| {
                let a = std::time::Instant::now();
                std::hint::black_box(m.query(1, "", Some("rapor"), 16));
                a.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        next_ms.sort_by(f64::total_cmp);
        let mut pref_ms: Vec<f64> = (0..200)
            .map(|_| {
                let a = std::time::Instant::now();
                std::hint::black_box(m.query(1, "kel", Some("rapor"), 16));
                a.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        pref_ms.sort_by(f64::total_cmp);
        eprintln!(
            "FULL_2000 promoted={} next_p50={:.3}ms next_p95={:.3}ms pref_p50={:.3}ms pref_p95={:.3}ms",
            m.snapshot(|_| false).promoted_count,
            next_ms[100],
            next_ms[190],
            pref_ms[100],
            pref_ms[190]
        );
        assert!(pref_ms[100] < 0.5, "prefix P50 too slow: {:.3}ms", pref_ms[100]);
        assert!(next_ms[100] < 0.5, "next-word P50 too slow: {:.3}ms", next_ms[100]);
    }

    #[test]
    fn accepting_a_word_makes_up_for_rejecting_it() {
        // A common word is never stored, a rare one is staged, a pinned or old one is promoted.
        for (word, promote) in [("için", false), ("zorbukale", false), ("zorbukale", true)] {
            let mem = WordMemory::new();
            if promote {
                for _ in 0..3 {
                    mem.observe_word(word, None, 1, false);
                    mem.start_new_session();
                }
            }
            for _ in 0..5 {
                mem.record_rejected(word, 1);
            }
            let rejected = mem.rejection_factor_for(word, 1);
            assert!(rejected < 0.3, "{word}: {rejected}");
            mem.observe_word(word, None, 1, true);
            assert!(mem.rejection_factor_for(word, 1) > rejected, "{word}");
            for _ in 0..5 {
                mem.observe_word(word, None, 1, true);
            }
            assert_eq!(mem.rejection_factor_for(word, 1), 1.0, "{word}");
            let again = WordMemory::new();
            again.load_bytes(&mem.to_bytes().unwrap()).unwrap();
            assert_eq!(again.rejection_factor_for(word, 1), 1.0, "{word} after a restart");
        }
    }

    #[test]
    fn a_rejection_counts_once_when_the_word_is_promoted() {
        let mem = WordMemory::new();
        mem.observe_word("zorbukale", None, 1, false);
        mem.record_rejected("zorbukale", 1);
        for _ in 0..2 {
            mem.start_new_session();
            mem.observe_word("zorbukale", None, 1, false);
        }
        assert_eq!(mem.snapshot(|_| false).promoted[0].rejected, 1);
    }

    #[test]
    fn a_word_added_by_hand_is_found_among_many_neighbours() {
        let mem = WordMemory::new();
        for i in 0..70 {
            let tail: String = [i / 10, i % 10].map(|d| (b'a' + d as u8) as char).iter().collect();
            mem.pin_word(&format!("karabasan{tail}"), 1).unwrap();
        }
        mem.pin_word("Karsuna", 1).unwrap();
        let found = mem.query(1, "kar", None, 100).candidates;
        assert!(found.iter().any(|c| c.word == "Karsuna"));
    }

    #[test]
    fn typing_with_a_full_memory_stays_fast() {
        let mem = WordMemory::new();
        let word = |i: usize| -> String {
            let tag = (0..4).map(|d| (b'a' + ((i / 10usize.pow(d)) % 10) as u8) as char);
            format!("kelime{}x", tag.collect::<String>())
        };
        for _ in 0..3 {
            for i in 0..2000 {
                mem.observe_word(&word(i), Some(&word(i % 50)), 1, false);
            }
            mem.start_new_session();
        }
        // Every word learned is followed by a question about the next one.
        let mut took: Vec<_> = (0..200)
            .map(|i| {
                let started = std::time::Instant::now();
                mem.observe_word(&word(i * 7), Some("rapor"), 1, false);
                std::hint::black_box(mem.query(1, "", Some(&word(3)), 16));
                started.elapsed()
            })
            .collect();
        took.sort();
        eprintln!("median {:?}, slowest {:?}", took[100], took[199]);
        assert!(took[100].as_micros() < 150, "median {:?}", took[100]);
    }
}
