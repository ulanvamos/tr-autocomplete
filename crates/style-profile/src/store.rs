//! 3-Session Promotion Gate and adaptive per-app Turkish style profile store.
//!
//! - Every token passes [`crate::pii::is_sensitive_or_pii`] before entering volatile staging.
//! - New unigrams, bigrams `(app, w1 -> w2)`, and trigrams `(app, w1, w2 -> w3)` stay in
//!   volatile in-memory staging until observed in **at least 3 distinct sessions**.
//! - Only promoted entries are serialized with `bincode`, encrypted with Windows DPAPI
//!   ([`crate::dpapi`]), and persisted into `redb` so zero plaintext user words exist on disk.

use std::borrow::Cow;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::{
    plain_word_cow, tr_to_lowercase_cow, AppCategory, CoreError, StyleProfileStore,
};
use redb::{Database, TableDefinition, TableError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::{debug, warn};

use crate::background::BackgroundWrite;
use crate::{dpapi, pii};

/// Minimum number of distinct sessions a token or n-gram must appear in before promotion.
pub const MIN_SESSIONS_FOR_PROMOTION: usize = 3;

/// What 1.5.0 writes and reads. The profile keeps this form, so going back to it works.
const PROFILE_SCHEMA_VERSION: u32 = 1;
/// Written only by unreleased builds, with the pending hashes in the same record.
const COMBINED_SCHEMA_VERSION: u32 = 2;
/// Dedicated unigram hash budget so heavy n-gram volume never crowds out single words.
const MAX_STAGING_UNI_HASHES: usize = 16_384;
/// Dedicated bigram/trigram hash budget.
const MAX_STAGING_NGRAM_HASHES: usize = 16_384;
/// Most learned words, pairs and triples. Those not used for longest go first.
const MAX_PROMOTED_WORDS: usize = 10_000;
const MAX_PROMOTED_NGRAMS: usize = 20_000;
/// Most words, pairs and triples of this session that are not learned yet, each.
const MAX_STAGED: usize = 20_000;

/// How much is kept of one kind of entry.
#[derive(Clone, Copy)]
struct Limits {
    promoted: usize,
    hashes: usize,
}
const WORD_LIMITS: Limits =
    Limits { promoted: MAX_PROMOTED_WORDS, hashes: MAX_STAGING_UNI_HASHES };
const NGRAM_LIMITS: Limits =
    Limits { promoted: MAX_PROMOTED_NGRAMS, hashes: MAX_STAGING_NGRAM_HASHES };

const PROFILE_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("style_profile_v1");
const KEY_PROFILE_BLOB: &str = "encrypted_profile_blob";
/// What is not yet learned lives in a record of its own that 1.5.0 does not look at.
const KEY_PENDING_BLOB: &str = "encrypted_pending_blob";

/// Weight multipliers applied per n-gram order in [`LocalStyleProfile::score_boost`].
const UNIGRAM_ORDER_WEIGHT: f32 = 1.0;
const BIGRAM_ORDER_WEIGHT: f32 = 1.5;
const TRIGRAM_ORDER_WEIGHT: f32 = 2.0;

const MIN_SCORE_BOOST: f32 = -3.0;
const MAX_SCORE_BOOST: f32 = 5.0;

/// Internal error type for style profile persistence operations.
#[derive(Debug, Error)]
pub enum StyleProfileError {
    #[error("redb storage error: {0}")]
    Database(String),

    #[error("profile serialization error: {0}")]
    Serialization(String),

    #[error("profile I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<StyleProfileError> for CoreError {
    fn from(err: StyleProfileError) -> Self {
        match err {
            StyleProfileError::Database(msg) => CoreError::Storage(msg),
            StyleProfileError::Serialization(msg) => CoreError::Serialization(msg),
            StyleProfileError::Io(io_err) => CoreError::Io(io_err),
        }
    }
}

/// Volatile in-memory staging state for entries that have not yet met the 3-session gate.
///
/// Never persisted to disk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StagingEntry {
    pub seen_sessions: HashSet<u64>,
    pub count: u32,
}

/// Compact zero-heap-allocation staging counter (only ever tracks up to `MIN_SESSIONS_FOR_PROMOTION` sessions).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct CompactStagingEntry {
    sessions: [u64; MIN_SESSIONS_FOR_PROMOTION],
    seen_len: u8,
    count: u32,
}

impl CompactStagingEntry {
    #[inline]
    fn record(&mut self, session: u64) -> bool {
        self.count = self.count.saturating_add(1);
        let len = (self.seen_len as usize).min(MIN_SESSIONS_FOR_PROMOTION);
        if !self.sessions[..len].contains(&session) && len < MIN_SESSIONS_FOR_PROMOTION {
            self.sessions[len] = session;
            self.seen_len = (len + 1) as u8;
        }
        (self.seen_len as usize) >= MIN_SESSIONS_FOR_PROMOTION
    }

    #[inline]
    fn latest_session(&self) -> u64 {
        let len = (self.seen_len as usize).min(MIN_SESSIONS_FOR_PROMOTION);
        self.sessions[..len].iter().copied().max().unwrap_or(0)
    }
}

/// Persistent promoted entry stored in memory and encrypted on disk inside `redb`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedEntry {
    pub count: u32,
    pub accepted: u32,
    pub rejected: u32,
    pub last_session: u64,
}

// Transparent key wrappers preserving 100% bincode v1 schema compatibility while enabling
// zero-allocation borrowed HashMap lookups via `Borrow<dyn ...Ref>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
struct UnigramKey((AppCategory, String));

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
struct BigramKey((AppCategory, String, String));

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
struct TrigramKey((AppCategory, String, String, String));

trait UniKeyRef {
    fn parts(&self) -> (AppCategory, &str);
}
impl UniKeyRef for UnigramKey {
    #[inline]
    fn parts(&self) -> (AppCategory, &str) {
        (self.0 .0, self.0 .1.as_str())
    }
}
impl UniKeyRef for (AppCategory, &str) {
    #[inline]
    fn parts(&self) -> (AppCategory, &str) {
        (self.0, self.1)
    }
}
impl<'a> std::borrow::Borrow<dyn UniKeyRef + 'a> for UnigramKey {
    #[inline]
    fn borrow(&self) -> &(dyn UniKeyRef + 'a) {
        self
    }
}
impl PartialEq for dyn UniKeyRef + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}
impl Eq for dyn UniKeyRef + '_ {}
impl std::hash::Hash for dyn UniKeyRef + '_ {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (app, w) = self.parts();
        app.hash(state);
        w.hash(state);
    }
}

trait BiKeyRef {
    fn parts(&self) -> (AppCategory, &str, &str);
}
impl BiKeyRef for BigramKey {
    #[inline]
    fn parts(&self) -> (AppCategory, &str, &str) {
        (self.0 .0, self.0 .1.as_str(), self.0 .2.as_str())
    }
}
impl BiKeyRef for (AppCategory, &str, &str) {
    #[inline]
    fn parts(&self) -> (AppCategory, &str, &str) {
        (self.0, self.1, self.2)
    }
}
impl<'a> std::borrow::Borrow<dyn BiKeyRef + 'a> for BigramKey {
    #[inline]
    fn borrow(&self) -> &(dyn BiKeyRef + 'a) {
        self
    }
}
impl PartialEq for dyn BiKeyRef + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}
impl Eq for dyn BiKeyRef + '_ {}
impl std::hash::Hash for dyn BiKeyRef + '_ {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (app, p, w) = self.parts();
        app.hash(state);
        p.hash(state);
        w.hash(state);
    }
}

trait TriKeyRef {
    fn parts(&self) -> (AppCategory, &str, &str, &str);
}
impl TriKeyRef for TrigramKey {
    #[inline]
    fn parts(&self) -> (AppCategory, &str, &str, &str) {
        (
            self.0 .0,
            self.0 .1.as_str(),
            self.0 .2.as_str(),
            self.0 .3.as_str(),
        )
    }
}
impl TriKeyRef for (AppCategory, &str, &str, &str) {
    #[inline]
    fn parts(&self) -> (AppCategory, &str, &str, &str) {
        (self.0, self.1, self.2, self.3)
    }
}
impl<'a> std::borrow::Borrow<dyn TriKeyRef + 'a> for TrigramKey {
    #[inline]
    fn borrow(&self) -> &(dyn TriKeyRef + 'a) {
        self
    }
}
impl PartialEq for dyn TriKeyRef + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}
impl Eq for dyn TriKeyRef + '_ {}
impl std::hash::Hash for dyn TriKeyRef + '_ {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (app, p2, p1, w) = self.parts();
        app.hash(state);
        p2.hash(state);
        p1.hash(state);
        w.hash(state);
    }
}

#[derive(Debug, Default)]
struct VolatileStaging {
    unigrams: HashMap<UnigramKey, CompactStagingEntry>,
    bigrams: HashMap<BigramKey, CompactStagingEntry>,
    trigrams: HashMap<TrigramKey, CompactStagingEntry>,
    /// In-memory rejection counts for non-promoted (e.g. base-lexicon) suggestions.
    /// Never persisted to disk so the 3-session persistence rule is strictly preserved.
    unpromoted_unigram_rejects: HashMap<UnigramKey, u32>,
    unpromoted_bigram_rejects: HashMap<BigramKey, u32>,
    unpromoted_trigram_rejects: HashMap<TrigramKey, u32>,
}

impl VolatileStaging {
    fn clear(&mut self) {
        self.unigrams.clear();
        self.bigrams.clear();
        self.trigrams.clear();
        self.unpromoted_unigram_rejects.clear();
        self.unpromoted_bigram_rejects.clear();
        self.unpromoted_trigram_rejects.clear();
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PromotedData {
    unigrams: HashMap<UnigramKey, PromotedEntry>,
    bigrams: HashMap<BigramKey, PromotedEntry>,
    trigrams: HashMap<TrigramKey, PromotedEntry>,
}

impl PromotedData {
    /// Drops entries an earlier, laxer filter let in. Returns `true` if there were any.
    fn drop_sensitive(&mut self) -> bool {
        let clean = |word: &str| !pii::is_sensitive_or_pii(word);
        let before = (self.unigrams.len(), self.bigrams.len(), self.trigrams.len());
        self.unigrams.retain(|k, _| clean(&k.0 .1));
        self.bigrams.retain(|k, _| clean(&k.0 .1) && clean(&k.0 .2));
        self.trigrams
            .retain(|k, _| clean(&k.0 .1) && clean(&k.0 .2) && clean(&k.0 .3));
        before != (self.unigrams.len(), self.bigrams.len(), self.trigrams.len())
    }

    /// Joins entries that differ only in how the apostrophe was typed, so forgetting finds them
    /// all. Returns `true` if any was not spelled the way words are kept now.
    fn unify_spelling(&mut self) -> bool {
        fn respell<K: Eq + std::hash::Hash>(
            map: &mut HashMap<K, PromotedEntry>,
            words: impl Fn(&mut K) -> Vec<&mut String>,
        ) -> bool {
            let mut changed = false;
            let old = std::mem::take(map);
            for (mut key, entry) in old {
                for word in words(&mut key) {
                    let plain = normalize_token_cow(word).into_owned();
                    if plain != *word {
                        *word = plain;
                        changed = true;
                    }
                }
                map.entry(key)
                    .and_modify(|e| {
                        e.count = e.count.saturating_add(entry.count);
                        e.accepted = e.accepted.saturating_add(entry.accepted);
                        e.rejected = e.rejected.saturating_add(entry.rejected);
                        e.last_session = e.last_session.max(entry.last_session);
                    })
                    .or_insert(entry);
            }
            changed
        }
        let uni = respell(&mut self.unigrams, |k| vec![&mut k.0 .1]);
        let bi = respell(&mut self.bigrams, |k| vec![&mut k.0 .1, &mut k.0 .2]);
        let tri =
            respell(&mut self.trigrams, |k| vec![&mut k.0 .1, &mut k.0 .2, &mut k.0 .3]);
        uni || bi || tri
    }

    fn clear(&mut self) {
        self.unigrams.clear();
        self.bigrams.clear();
        self.trigrams.clear();
    }
}

/// Payload of the profile record, encrypted before it is written.
#[derive(Debug, Serialize, Deserialize)]
struct PersistedProfile {
    schema_version: u32,
    current_session: u64,
    promoted: PromotedData,
}

/// The same as [`PersistedProfile`] byte for byte, without a copy of the data.
#[derive(Serialize)]
struct PersistedProfileRef<'a> {
    schema_version: u32,
    current_session: u64,
    promoted: &'a PromotedData,
}

/// Words seen in fewer sessions than it takes, as salted 128-bit hashes with their counters. The
/// words themselves are never written. Encrypted like the profile.
#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedPending {
    /// Session of the profile this was saved with.
    current_session: u64,
    staging_salt: [u8; 16],
    staging_uni_hashes: HashMap<[u8; 16], CompactStagingEntry>,
    staging_ngram_hashes: HashMap<[u8; 16], CompactStagingEntry>,
}

#[derive(Serialize)]
struct PersistedPendingRef<'a> {
    current_session: u64,
    staging_salt: [u8; 16],
    staging_uni_hashes: &'a HashMap<[u8; 16], CompactStagingEntry>,
    staging_ngram_hashes: &'a HashMap<[u8; 16], CompactStagingEntry>,
}

/// [`COMBINED_SCHEMA_VERSION`], read only.
#[derive(Debug, Serialize, Deserialize)]
struct CombinedProfile {
    schema_version: u32,
    current_session: u64,
    staging_salt: [u8; 16],
    promoted: PromotedData,
    staging_uni_hashes: HashMap<[u8; 16], CompactStagingEntry>,
    staging_ngram_hashes: HashMap<[u8; 16], CompactStagingEntry>,
}

/// Human-readable JSON export structure (promoted entries only; sorted deterministically).
#[derive(Debug, Serialize)]
struct ExportedProfile {
    schema_version: u32,
    current_session: u64,
    unigrams: Vec<ExportedUnigram>,
    bigrams: Vec<ExportedBigram>,
    trigrams: Vec<ExportedTrigram>,
}

#[derive(Debug, Serialize)]
struct ExportedUnigram {
    app: AppCategory,
    word: String,
    count: u32,
    accepted: u32,
    rejected: u32,
    last_session: u64,
}

#[derive(Debug, Serialize)]
struct ExportedBigram {
    app: AppCategory,
    prev: String,
    word: String,
    count: u32,
    accepted: u32,
    rejected: u32,
    last_session: u64,
}

#[derive(Debug, Serialize)]
struct ExportedTrigram {
    app: AppCategory,
    prev2: String,
    prev1: String,
    word: String,
    count: u32,
    accepted: u32,
    rejected: u32,
    last_session: u64,
}

/// Local, privacy-hardened, per-application Turkish style profile store.
///
/// Uses fast in-memory `HashMap` lookups for sub-0.1ms `score_boost` reranking and
/// DPAPI-encrypted `redb` storage for durable local persistence.
pub struct LocalStyleProfile {
    db: Option<Arc<Database>>,
    current_session: u64,
    staging_salt: [u8; 16],
    staging: VolatileStaging,
    staging_uni_hashes: HashMap<[u8; 16], CompactStagingEntry>,
    staging_ngram_hashes: HashMap<[u8; 16], CompactStagingEntry>,
    promoted: PromotedData,
    dirty: Arc<AtomicBool>,
    background: BackgroundWrite,
}

impl LocalStyleProfile {
    /// Opens (or creates) a DPAPI-encrypted `redb`-backed style profile at `db_path`.
    ///
    /// If an existing profile blob is present, it is decrypted via Windows DPAPI and loaded.
    /// Opening an existing profile advances `current_session` by 1 so each process run
    /// naturally starts a new session.
    pub fn open(db_path: &Path) -> Result<Self, CoreError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent).map_err(StyleProfileError::Io)?;
            }
        }

        let db = Database::create(db_path)
            .map_err(|e| StyleProfileError::Database(format!("open redb failed: {e}")))?;

        let loaded = load_records(&db)?;
        if loaded.is_none() {
            // Ensure the profile table exists on first creation without fsyncing on every warm boot.
            let write_txn = db
                .begin_write()
                .map_err(|e| StyleProfileError::Database(format!("begin write failed: {e}")))?;
            write_txn
                .open_table(PROFILE_TABLE)
                .map_err(|e| StyleProfileError::Database(format!("open table failed: {e}")))?;
            write_txn
                .commit()
                .map_err(|e| StyleProfileError::Database(format!("commit init failed: {e}")))?;
        }

        let mut profile = Self::in_memory()?;
        if let Some((mut persisted, pending)) = loaded {
            let dropped = persisted.promoted.drop_sensitive();
            let respelled = persisted.promoted.unify_spelling();
            let combined = persisted.schema_version != PROFILE_SCHEMA_VERSION;
            profile.current_session = persisted.current_session.saturating_add(1).max(1);
            profile.promoted = persisted.promoted;
            // An older version can delete or restart the profile without knowing about the pending
            // words. Then those belong to something the user wanted gone.
            if let Some(p) = pending.filter(|p| p.current_session <= persisted.current_session) {
                profile.staging_salt = p.staging_salt;
                profile.staging_uni_hashes = p.staging_uni_hashes;
                profile.staging_ngram_hashes = p.staging_ngram_hashes;
            }
            profile.dirty = Arc::new(AtomicBool::new(dropped || respelled || combined));
            debug!(
                unigrams = profile.promoted.unigrams.len(),
                bigrams = profile.promoted.bigrams.len(),
                trigrams = profile.promoted.trigrams.len(),
                pending = profile.staging_uni_hashes.len() + profile.staging_ngram_hashes.len(),
                session = profile.current_session,
                "loaded encrypted style profile"
            );
        }
        profile.db = Some(Arc::new(db));
        Ok(profile)
    }

    /// Creates an in-memory style profile with no disk backing (for tests and headless replay).
    pub fn in_memory() -> Result<Self, CoreError> {
        Ok(Self {
            db: None,
            current_session: 1,
            staging_salt: generate_staging_salt(),
            staging: VolatileStaging::default(),
            staging_uni_hashes: HashMap::new(),
            staging_ngram_hashes: HashMap::new(),
            promoted: PromotedData::default(),
            dirty: Arc::default(),
            background: BackgroundWrite::default(),
        })
    }

    /// Encrypts the learned words and, in a record of its own, the pending hashes, and writes both
    /// at once. No-op for [`Self::in_memory`] profiles.
    pub fn flush(&self) -> Result<(), CoreError> {
        let Some(db) = self.db.as_ref() else {
            self.dirty.store(false, Ordering::Relaxed);
            return Ok(());
        };

        self.background.wait();
        write_records(db, &self.serialized()?)?;
        self.dirty.store(false, Ordering::Relaxed);
        debug!(
            unigrams = self.promoted.unigrams.len(),
            bigrams = self.promoted.bigrams.len(),
            trigrams = self.promoted.trigrams.len(),
            "flushed encrypted style profile to redb"
        );
        Ok(())
    }

    /// Like [`Self::flush_if_dirty`], but only copies the data now and leaves encrypting and
    /// writing to another thread. If that fails, the next call tries again.
    pub fn flush_in_background(&self) -> Result<(), CoreError> {
        let Some(db) = self.db.as_ref().filter(|_| self.dirty.load(Ordering::Acquire)) else {
            return Ok(());
        };
        if self.background.is_busy() {
            return Ok(());
        }
        let records = self.serialized()?;
        self.dirty.store(false, Ordering::Release);
        let (db, dirty) = (Arc::clone(db), Arc::clone(&self.dirty));
        let started = self.background.start(move || {
            if let Err(err) = write_records(&db, &records) {
                warn!(error = %err, "style profile could not be saved; trying again later");
                dirty.store(true, Ordering::Release);
            }
        });
        if !started {
            self.dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// The profile and what is pending, not yet encrypted.
    fn serialized(&self) -> Result<Records, CoreError> {
        Ok(Records {
            profile: encoded(&PersistedProfileRef {
                schema_version: PROFILE_SCHEMA_VERSION,
                current_session: self.current_session,
                promoted: &self.promoted,
            })?,
            pending: encoded(&PersistedPendingRef {
                current_session: self.current_session,
                staging_salt: self.staging_salt,
                staging_uni_hashes: &self.staging_uni_hashes,
                staging_ngram_hashes: &self.staging_ngram_hashes,
            })?,
        })
    }

    /// Flushes to disk only when promoted data has changed since the last flush.
    pub fn flush_if_dirty(&self) -> Result<(), CoreError> {
        // A failed write in the background makes it dirty again.
        self.background.wait();
        if self.dirty.load(Ordering::Acquire) {
            self.flush()
        } else {
            Ok(())
        }
    }

    /// Returns `true` if `word` has passed the 3-session gate and is persisted for `app`.
    pub fn is_persisted_word(&self, app: AppCategory, word: &str) -> bool {
        if self.promoted.unigrams.is_empty() {
            return false;
        }
        let raw = word.trim();
        if raw.is_empty() || pii::is_sensitive_or_pii(raw) {
            return false;
        }
        let norm = normalize_token_cow(raw);
        if norm.is_empty() {
            return false;
        }
        let key: &(dyn UniKeyRef + '_) = &(app, norm.as_ref());
        self.promoted.unigrams.contains_key(key)
    }

    /// Returns `true` if bigram `(app, prev -> word)` has passed the 3-session gate.
    pub fn is_persisted_bigram(&self, app: AppCategory, prev: &str, word: &str) -> bool {
        if self.promoted.bigrams.is_empty() {
            return false;
        }
        let Some(p) = sanitize_and_normalize_cow(prev) else {
            return false;
        };
        let Some(w) = sanitize_and_normalize_cow(word) else {
            return false;
        };
        let key: &(dyn BiKeyRef + '_) = &(app, p.as_ref(), w.as_ref());
        self.promoted.bigrams.contains_key(key)
    }

    /// Returns `true` if trigram `(app, prev2, prev1 -> word)` has passed the 3-session gate.
    pub fn is_persisted_trigram(
        &self,
        app: AppCategory,
        prev2: &str,
        prev1: &str,
        word: &str,
    ) -> bool {
        if self.promoted.trigrams.is_empty() {
            return false;
        }
        let Some(p2) = sanitize_and_normalize_cow(prev2) else {
            return false;
        };
        let Some(p1) = sanitize_and_normalize_cow(prev1) else {
            return false;
        };
        let Some(w) = sanitize_and_normalize_cow(word) else {
            return false;
        };
        let key: &(dyn TriKeyRef + '_) = &(app, p2.as_ref(), p1.as_ref(), w.as_ref());
        self.promoted.trigrams.contains_key(key)
    }

    /// Returns `true` if `word` is currently sitting in volatile staging for `app`.
    pub fn is_staged_word(&self, app: AppCategory, word: &str) -> bool {
        if self.staging.unigrams.is_empty() {
            return false;
        }
        let Some(norm) = sanitize_and_normalize_cow(word) else {
            return false;
        };
        let key: &(dyn UniKeyRef + '_) = &(app, norm.as_ref());
        self.staging.unigrams.contains_key(key)
    }

    /// Returns the active monotonic session counter.
    #[inline]
    pub fn current_session(&self) -> u64 {
        self.current_session
    }

    /// Returns `(unigrams, bigrams, trigrams)` counts currently promoted.
    pub fn promoted_counts(&self) -> (usize, usize, usize) {
        (
            self.promoted.unigrams.len(),
            self.promoted.bigrams.len(),
            self.promoted.trigrams.len(),
        )
    }

    /// Returns `(unigrams, bigrams, trigrams)` counts currently in volatile staging.
    pub fn staging_counts(&self) -> (usize, usize, usize) {
        (
            self.staging.unigrams.len(),
            self.staging.bigrams.len(),
            self.staging.trigrams.len(),
        )
    }

    /// Takes one rejection of a word that is not learned yet back, now that it was accepted.
    fn forgive<K: Eq + std::hash::Hash>(rejects: &mut HashMap<K, u32>, key: &K) {
        if let Some(count) = rejects.get_mut(key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                rejects.remove(key);
            }
        }
    }

    /// Observes a single key against promoted/staging maps + salted cross-session hash counters,
    /// enforcing the 3-session gate even across process restarts without writing unpromoted plaintext.
    #[allow(clippy::too_many_arguments)]
    fn observe_key<'a, K>(
        promoted: &'a mut HashMap<K, PromotedEntry>,
        staging: &mut HashMap<K, CompactStagingEntry>,
        staging_hashes: &mut HashMap<[u8; 16], CompactStagingEntry>,
        limits: Limits,
        unpromoted_rejects: &mut HashMap<K, u32>,
        key: K,
        hash_key: [u8; 16],
        current_session: u64,
        dirty: &AtomicBool,
    ) -> Option<&'a mut PromotedEntry>
    where
        K: Eq + std::hash::Hash + Clone,
    {
        if promoted.contains_key(&key) {
            let entry = promoted.get_mut(&key)?;
            entry.count = entry.count.saturating_add(1);
            entry.last_session = current_session;
            dirty.store(true, Ordering::Relaxed);
            return Some(entry);
        }

        let mut tracker = staging_hashes
            .get(&hash_key)
            .copied()
            .or_else(|| staging.get(&key).copied())
            .unwrap_or_default();
        let should_promote = tracker.record(current_session);
        dirty.store(true, Ordering::Relaxed);

        if should_promote {
            staging_hashes.remove(&hash_key);
            staging.remove(&key);
            let prior_rejects = unpromoted_rejects.remove(&key).unwrap_or(0);
            limit(promoted, limits.promoted, |e| (e.last_session, e.count + e.accepted * 2));
            let entry = promoted.entry(key).or_insert(PromotedEntry {
                count: tracker.count,
                accepted: 0,
                rejected: prior_rejects,
                last_session: current_session,
            });
            return Some(entry);
        }

        staging_hashes.insert(hash_key, tracker);
        limit(staging_hashes, limits.hashes, staged_rank);
        staging.insert(key, tracker);
        limit(staging, MAX_STAGED, staged_rank);
        None
    }
}

impl Drop for LocalStyleProfile {
    fn drop(&mut self) {
        self.background.wait();
        if self.db.is_some() && self.dirty.load(Ordering::Relaxed) {
            if let Err(err) = self.flush() {
                warn!(error = %err, "failed to flush style profile on drop");
            }
        }
    }
}

impl StyleProfileStore for LocalStyleProfile {
    fn record_word(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        let Some(norm_word) = sanitize_and_normalize(word) else {
            return;
        };

        let session = self.current_session;
        let salt = self.staging_salt;

        // 1. Unigram
        let uni_hash = hash_unigram(&salt, app, &norm_word);
        Self::observe_key(
            &mut self.promoted.unigrams,
            &mut self.staging.unigrams,
            &mut self.staging_uni_hashes,
            WORD_LIMITS,
            &mut self.staging.unpromoted_unigram_rejects,
            UnigramKey((app, norm_word.clone())),
            uni_hash,
            session,
            &self.dirty,
        );

        // 2. Bigram & Trigram (prev_words is chronological: [..., prev2, prev1])
        let Some(prev1_raw) = prev_words.last() else {
            return;
        };
        let Some(prev1) = sanitize_and_normalize(prev1_raw) else {
            return;
        };

        let bi_hash = hash_bigram(&salt, app, &prev1, &norm_word);
        Self::observe_key(
            &mut self.promoted.bigrams,
            &mut self.staging.bigrams,
            &mut self.staging_ngram_hashes,
            NGRAM_LIMITS,
            &mut self.staging.unpromoted_bigram_rejects,
            BigramKey((app, prev1.clone(), norm_word.clone())),
            bi_hash,
            session,
            &self.dirty,
        );

        if prev_words.len() >= 2 {
            let prev2_raw = &prev_words[prev_words.len() - 2];
            if let Some(prev2) = sanitize_and_normalize(prev2_raw) {
                let tri_hash = hash_trigram(&salt, app, &prev2, &prev1, &norm_word);
                Self::observe_key(
                    &mut self.promoted.trigrams,
                    &mut self.staging.trigrams,
                    &mut self.staging_ngram_hashes,
                    NGRAM_LIMITS,
                    &mut self.staging.unpromoted_trigram_rejects,
                    TrigramKey((app, prev2, prev1, norm_word)),
                    tri_hash,
                    session,
                    &self.dirty,
                );
            }
        }
    }

    fn record_accepted(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        let Some(norm_word) = sanitize_and_normalize(word) else {
            return;
        };

        let session = self.current_session;
        let salt = self.staging_salt;

        // Unigram: enforce 3-session promotion gate; boost accepted counter directly on hit.
        let uni_hash = hash_unigram(&salt, app, &norm_word);
        let uni_key = UnigramKey((app, norm_word.clone()));
        Self::forgive(&mut self.staging.unpromoted_unigram_rejects, &uni_key);
        if let Some(entry) = Self::observe_key(
            &mut self.promoted.unigrams,
            &mut self.staging.unigrams,
            &mut self.staging_uni_hashes,
            WORD_LIMITS,
            &mut self.staging.unpromoted_unigram_rejects,
            uni_key,
            uni_hash,
            session,
            &self.dirty,
        ) {
            entry.accepted = entry.accepted.saturating_add(1);
            entry.last_session = session;
            self.dirty.store(true, Ordering::Relaxed);
        }

        // Bigram & Trigram
        let Some(prev1_raw) = prev_words.last() else {
            return;
        };
        let Some(prev1) = sanitize_and_normalize(prev1_raw) else {
            return;
        };

        let bi_hash = hash_bigram(&salt, app, &prev1, &norm_word);
        let bi_key = BigramKey((app, prev1.clone(), norm_word.clone()));
        Self::forgive(&mut self.staging.unpromoted_bigram_rejects, &bi_key);
        if let Some(entry) = Self::observe_key(
            &mut self.promoted.bigrams,
            &mut self.staging.bigrams,
            &mut self.staging_ngram_hashes,
            NGRAM_LIMITS,
            &mut self.staging.unpromoted_bigram_rejects,
            bi_key,
            bi_hash,
            session,
            &self.dirty,
        ) {
            entry.accepted = entry.accepted.saturating_add(1);
            entry.last_session = session;
            self.dirty.store(true, Ordering::Relaxed);
        }

        if prev_words.len() >= 2 {
            let prev2_raw = &prev_words[prev_words.len() - 2];
            if let Some(prev2) = sanitize_and_normalize(prev2_raw) {
                let tri_hash = hash_trigram(&salt, app, &prev2, &prev1, &norm_word);
                let tri_key = TrigramKey((app, prev2, prev1, norm_word));
                Self::forgive(&mut self.staging.unpromoted_trigram_rejects, &tri_key);
                if let Some(entry) = Self::observe_key(
                    &mut self.promoted.trigrams,
                    &mut self.staging.trigrams,
                    &mut self.staging_ngram_hashes,
                    NGRAM_LIMITS,
                    &mut self.staging.unpromoted_trigram_rejects,
                    tri_key,
                    tri_hash,
                    session,
                    &self.dirty,
                ) {
                    entry.accepted = entry.accepted.saturating_add(1);
                    entry.last_session = session;
                    self.dirty.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    fn record_rejected(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        let Some(norm_word) = sanitize_and_normalize(word) else {
            return;
        };

        let session = self.current_session;

        // Unigram
        let uni_ref: &(dyn UniKeyRef + '_) = &(app, norm_word.as_str());
        if let Some(entry) = self.promoted.unigrams.get_mut(uni_ref) {
            entry.rejected = entry.rejected.saturating_add(1);
            entry.last_session = session;
            self.dirty.store(true, Ordering::Relaxed);
        } else if let Some(counter) = self.staging.unpromoted_unigram_rejects.get_mut(uni_ref) {
            *counter = counter.saturating_add(1);
        } else {
            self.staging
                .unpromoted_unigram_rejects
                .insert(UnigramKey((app, norm_word.clone())), 1);
        }

        // Bigram & Trigram
        let Some(prev1_raw) = prev_words.last() else {
            return;
        };
        let Some(prev1) = sanitize_and_normalize(prev1_raw) else {
            return;
        };

        let bi_ref: &(dyn BiKeyRef + '_) = &(app, prev1.as_str(), norm_word.as_str());
        if let Some(entry) = self.promoted.bigrams.get_mut(bi_ref) {
            entry.rejected = entry.rejected.saturating_add(1);
            entry.last_session = session;
            self.dirty.store(true, Ordering::Relaxed);
        } else if let Some(counter) = self.staging.unpromoted_bigram_rejects.get_mut(bi_ref) {
            *counter = counter.saturating_add(1);
        } else {
            self.staging
                .unpromoted_bigram_rejects
                .insert(BigramKey((app, prev1.clone(), norm_word.clone())), 1);
        }

        if prev_words.len() >= 2 {
            let prev2_raw = &prev_words[prev_words.len() - 2];
            if let Some(prev2) = sanitize_and_normalize(prev2_raw) {
                let tri_ref: &(dyn TriKeyRef + '_) =
                    &(app, prev2.as_str(), prev1.as_str(), norm_word.as_str());
                if let Some(entry) = self.promoted.trigrams.get_mut(tri_ref) {
                    entry.rejected = entry.rejected.saturating_add(1);
                    entry.last_session = session;
                    self.dirty.store(true, Ordering::Relaxed);
                } else if let Some(counter) =
                    self.staging.unpromoted_trigram_rejects.get_mut(tri_ref)
                {
                    *counter = counter.saturating_add(1);
                } else {
                    self.staging
                        .unpromoted_trigram_rejects
                        .insert(TrigramKey((app, prev2, prev1, norm_word)), 1);
                }
            }
        }
    }

    fn score_boost(&self, app: AppCategory, prev_words: &[String], candidate: &str) -> f32 {
        let has_uni =
            !self.promoted.unigrams.is_empty() || !self.staging.unpromoted_unigram_rejects.is_empty();
        let has_bi =
            !self.promoted.bigrams.is_empty() || !self.staging.unpromoted_bigram_rejects.is_empty();
        let has_tri = !self.promoted.trigrams.is_empty()
            || !self.staging.unpromoted_trigram_rejects.is_empty();

        // Ultra-fast O(1) short-circuit when profile has no entries yet (0 allocs, 0 PII scans!).
        if !has_uni && !has_bi && !has_tri {
            return 0.0;
        }

        let cand_trimmed = candidate.trim();
        if cand_trimmed.is_empty() {
            return 0.0;
        }
        let norm_cand = normalize_token_cow(cand_trimmed);
        if norm_cand.is_empty() {
            return 0.0;
        }

        let mut total = 0.0f32;
        let mut any_hit = false;

        // 1. Unigram contribution (zero-allocation borrowed lookup!)
        if has_uni {
            let uni_key: &(dyn UniKeyRef + '_) = &(app, norm_cand.as_ref());
            if let Some(entry) = self.promoted.unigrams.get(uni_key) {
                total += compute_entry_boost(entry, UNIGRAM_ORDER_WEIGHT);
                any_hit = true;
            } else if let Some(&rejects) = self.staging.unpromoted_unigram_rejects.get(uni_key) {
                total -= unpromoted_reject_penalty(rejects, UNIGRAM_ORDER_WEIGHT);
                any_hit = true;
            }
        }

        // 2. Bigram & Trigram contribution (only touched when maps are non-empty!)
        if has_bi || has_tri {
            if let Some(prev1_raw) = prev_words.last() {
                let p1_trimmed = prev1_raw.trim();
                if !p1_trimmed.is_empty() {
                    let prev1 = normalize_token_cow(p1_trimmed);
                    if !prev1.is_empty() {
                        let mut p1_hit = false;
                        if has_bi {
                            let bi_key: &(dyn BiKeyRef + '_) =
                                &(app, prev1.as_ref(), norm_cand.as_ref());
                            if let Some(entry) = self.promoted.bigrams.get(bi_key) {
                                if !pii::is_sensitive_or_pii(p1_trimmed) {
                                    total += compute_entry_boost(entry, BIGRAM_ORDER_WEIGHT);
                                    any_hit = true;
                                    p1_hit = true;
                                }
                            } else if let Some(&rejects) =
                                self.staging.unpromoted_bigram_rejects.get(bi_key)
                            {
                                if !pii::is_sensitive_or_pii(p1_trimmed) {
                                    total -= unpromoted_reject_penalty(rejects, BIGRAM_ORDER_WEIGHT);
                                    any_hit = true;
                                    p1_hit = true;
                                }
                            }
                        }

                        if has_tri && prev_words.len() >= 2 {
                            let p2_trimmed = prev_words[prev_words.len() - 2].trim();
                            if !p2_trimmed.is_empty() {
                                let prev2 = normalize_token_cow(p2_trimmed);
                                if !prev2.is_empty() {
                                    let tri_key: &(dyn TriKeyRef + '_) = &(
                                        app,
                                        prev2.as_ref(),
                                        prev1.as_ref(),
                                        norm_cand.as_ref(),
                                    );
                                    if let Some(entry) = self.promoted.trigrams.get(tri_key) {
                                        if (p1_hit || !pii::is_sensitive_or_pii(p1_trimmed))
                                            && !pii::is_sensitive_or_pii(p2_trimmed)
                                        {
                                            total +=
                                                compute_entry_boost(entry, TRIGRAM_ORDER_WEIGHT);
                                            any_hit = true;
                                        }
                                    } else if let Some(&rejects) =
                                        self.staging.unpromoted_trigram_rejects.get(tri_key)
                                    {
                                        if (p1_hit || !pii::is_sensitive_or_pii(p1_trimmed))
                                            && !pii::is_sensitive_or_pii(p2_trimmed)
                                        {
                                            total -= unpromoted_reject_penalty(
                                                rejects,
                                                TRIGRAM_ORDER_WEIGHT,
                                            );
                                            any_hit = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Verify candidate PII only on a map hit (PII never enters maps, so this preserves
        // exact edge-case behavior for mixed-case secrets whose lowercase form might be in map).
        if !any_hit || pii::is_sensitive_or_pii(cand_trimmed) {
            return 0.0;
        }

        total.clamp(MIN_SCORE_BOOST, MAX_SCORE_BOOST)
    }

    fn start_new_session(&mut self) {
        self.current_session = self.current_session.saturating_add(1);
    }

    fn forget_word(&mut self, word: &str) -> bool {
        let trimmed = word.trim();
        if trimmed.is_empty() {
            return false;
        }
        let norm = normalize_token_cow(trimmed);
        if norm.is_empty() {
            return false;
        }
        let target = norm.as_ref();
        let salt = self.staging_salt;

        let mut removed = false;

        let before = self.promoted.unigrams.len();
        self.promoted.unigrams.retain(|UnigramKey((_, w)), _| w != target);
        removed |= self.promoted.unigrams.len() < before;

        let before = self.promoted.bigrams.len();
        self.promoted
            .bigrams
            .retain(|BigramKey((_, p, w)), _| p != target && w != target);
        removed |= self.promoted.bigrams.len() < before;

        let before = self.promoted.trigrams.len();
        self.promoted
            .trigrams
            .retain(|TrigramKey((_, p2, p1, w)), _| p2 != target && p1 != target && w != target);
        removed |= self.promoted.trigrams.len() < before;

        // Clear matching RAM staging entries AND persisted hashes.
        for app in ALL_APPS {
            let h = hash_unigram(&salt, app, target);
            removed |= self.staging_uni_hashes.remove(&h).is_some();
        }
        let before = self.staging.unigrams.len();
        self.staging.unigrams.retain(|UnigramKey((_, w)), _| w != target);
        removed |= self.staging.unigrams.len() < before;

        let before = self.staging.bigrams.len();
        self.staging
            .bigrams
            .retain(|BigramKey((_, p, w)), _| p != target && w != target);
        removed |= self.staging.bigrams.len() < before;

        let before = self.staging.trigrams.len();
        self.staging
            .trigrams
            .retain(|TrigramKey((_, p2, p1, w)), _| p2 != target && p1 != target && w != target);
        removed |= self.staging.trigrams.len() < before;

        // Prior-session bigram/trigram hashes cannot be inverted to check whether they contain
        // `target`; clearing pending ngram hashes guarantees a forgotten word can never promote
        // via a stale cross-session bigram/trigram counter while keeping unrelated unigrams intact.
        if !self.staging_ngram_hashes.is_empty() {
            self.staging_ngram_hashes.clear();
            removed = true;
        }

        let before = self.staging.unpromoted_unigram_rejects.len();
        self.staging
            .unpromoted_unigram_rejects
            .retain(|UnigramKey((_, w)), _| w != target);
        removed |= self.staging.unpromoted_unigram_rejects.len() < before;

        let before = self.staging.unpromoted_bigram_rejects.len();
        self.staging
            .unpromoted_bigram_rejects
            .retain(|BigramKey((_, p, w)), _| p != target && w != target);
        removed |= self.staging.unpromoted_bigram_rejects.len() < before;

        let before = self.staging.unpromoted_trigram_rejects.len();
        self.staging
            .unpromoted_trigram_rejects
            .retain(|TrigramKey((_, p2, p1, w)), _| p2 != target && p1 != target && w != target);
        removed |= self.staging.unpromoted_trigram_rejects.len() < before;

        if removed {
            self.dirty.store(true, Ordering::Relaxed);
        }
        removed
    }

    fn reset(&mut self) -> Result<(), CoreError> {
        self.background.wait();
        // If the file cannot be changed now, the next flush writes the empty profile over it.
        self.dirty.store(true, Ordering::Relaxed);
        self.staging.clear();
        self.staging_uni_hashes.clear();
        self.staging_ngram_hashes.clear();
        self.staging_salt = generate_staging_salt();
        self.promoted.clear();
        self.current_session = 1;

        if let Some(db) = self.db.as_ref() {
            let write_txn = db
                .begin_write()
                .map_err(|e| StyleProfileError::Database(format!("begin reset write failed: {e}")))?;
            {
                let mut table = write_txn
                    .open_table(PROFILE_TABLE)
                    .map_err(|e| StyleProfileError::Database(format!("open table failed: {e}")))?;
                for key in [KEY_PROFILE_BLOB, KEY_PENDING_BLOB] {
                    table.remove(key).map_err(|e| {
                        StyleProfileError::Database(format!("remove blob failed: {e}"))
                    })?;
                }
            }
            write_txn
                .commit()
                .map_err(|e| StyleProfileError::Database(format!("commit reset failed: {e}")))?;
        }

        self.dirty.store(false, Ordering::Relaxed);
        Ok(())
    }

    fn export_json(&self) -> Result<String, CoreError> {
        let mut unigrams: Vec<ExportedUnigram> = self
            .promoted
            .unigrams
            .iter()
            .map(|(UnigramKey((app, word)), e)| ExportedUnigram {
                app: *app,
                word: word.clone(),
                count: e.count,
                accepted: e.accepted,
                rejected: e.rejected,
                last_session: e.last_session,
            })
            .collect();
        unigrams.sort_by(|a, b| (app_sort_key(a.app), &a.word).cmp(&(app_sort_key(b.app), &b.word)));

        let mut bigrams: Vec<ExportedBigram> = self
            .promoted
            .bigrams
            .iter()
            .map(|(BigramKey((app, prev, word)), e)| ExportedBigram {
                app: *app,
                prev: prev.clone(),
                word: word.clone(),
                count: e.count,
                accepted: e.accepted,
                rejected: e.rejected,
                last_session: e.last_session,
            })
            .collect();
        bigrams.sort_by(|a, b| {
            (app_sort_key(a.app), &a.prev, &a.word).cmp(&(app_sort_key(b.app), &b.prev, &b.word))
        });

        let mut trigrams: Vec<ExportedTrigram> = self
            .promoted
            .trigrams
            .iter()
            .map(|(TrigramKey((app, prev2, prev1, word)), e)| ExportedTrigram {
                app: *app,
                prev2: prev2.clone(),
                prev1: prev1.clone(),
                word: word.clone(),
                count: e.count,
                accepted: e.accepted,
                rejected: e.rejected,
                last_session: e.last_session,
            })
            .collect();
        trigrams.sort_by(|a, b| {
            (app_sort_key(a.app), &a.prev2, &a.prev1, &a.word).cmp(&(
                app_sort_key(b.app),
                &b.prev2,
                &b.prev1,
                &b.word,
            ))
        });

        let exported = ExportedProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            current_session: self.current_session,
            unigrams,
            bigrams,
            trigrams,
        };

        serde_json::to_string_pretty(&exported)
            .map_err(|e| StyleProfileError::Serialization(format!("json export failed: {e}")).into())
    }
}

/// Filters raw token via PII/secret detector BEFORE Turkish normalization.
#[inline]
fn sanitize_and_normalize(raw: &str) -> Option<String> {
    sanitize_and_normalize_cow(raw).map(Cow::into_owned)
}

#[inline]
fn sanitize_and_normalize_cow(raw: &str) -> Option<Cow<'_, str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || pii::is_sensitive_or_pii(trimmed) {
        return None;
    }
    let normalized = normalize_token_cow(trimmed);
    if normalized.is_empty() {
        return None;
    }
    Some(normalized)
}

/// Zero-allocation Turkish normalization returning `Cow::Borrowed` for already-normalized tokens.
#[inline]
fn normalize_token_cow(token: &str) -> Cow<'_, str> {
    match plain_word_cow(token) {
        Cow::Borrowed(s) => tr_to_lowercase_cow(s),
        Cow::Owned(s) => match tr_to_lowercase_cow(&s) {
            Cow::Borrowed(_) => Cow::Owned(s),
            Cow::Owned(low) => Cow::Owned(low),
        },
    }
}

/// Computes smooth, acceptance/rejection-weighted reranking boost for a promoted entry.
#[inline]
fn compute_entry_boost(entry: &PromotedEntry, order_weight: f32) -> f32 {
    let freq_term = (entry.count as f32).ln_1p() * 0.25;
    let accept_term = (entry.accepted as f32).ln_1p() * 0.40;
    let positive_base = freq_term + accept_term;

    if entry.rejected == 0 {
        return positive_base * order_weight;
    }

    let a = entry.accepted as f32;
    let r = entry.rejected as f32;
    // Smooth acceptance ratio in (0, 1]: approaches 1 when accepted >> rejected, 0 when rejected >> accepted.
    let accept_ratio = (a + 1.0) / (a + r + 1.0);
    let dampened_positive = positive_base * accept_ratio;
    let reject_penalty = r.ln_1p() * 0.55 * (1.0 - accept_ratio);

    (dampened_positive - reject_penalty) * order_weight
}

#[inline]
fn unpromoted_reject_penalty(rejects: u32, order_weight: f32) -> f32 {
    (rejects as f32).ln_1p() * 0.35 * order_weight
}

#[inline]
fn app_sort_key(app: AppCategory) -> u8 {
    match app {
        AppCategory::General => 0,
        AppCategory::Chat => 1,
        AppCategory::Email => 2,
        AppCategory::Docs => 3,
        AppCategory::Tech => 4,
    }
}

const ALL_APPS: [AppCategory; 5] = [
    AppCategory::General,
    AppCategory::Chat,
    AppCategory::Email,
    AppCategory::Docs,
    AppCategory::Tech,
];

fn generate_staging_salt() -> [u8; 16] {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u128(nanos);
    let r1 = h1.finish();
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u32(pid);
    let r2 = h2.finish();

    let mut hasher = Sha256::new();
    hasher.update(b"trflow-style-staging-salt-v2:");
    hasher.update(r1.to_le_bytes());
    hasher.update(r2.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

fn hash_parts(salt: &[u8; 16], tag: u8, app: AppCategory, parts: &[&str]) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(salt);
    hasher.update([tag, app_sort_key(app)]);
    for p in parts {
        hasher.update((p.len() as u32).to_le_bytes());
        hasher.update(p.as_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

#[inline]
fn hash_unigram(salt: &[u8; 16], app: AppCategory, word: &str) -> [u8; 16] {
    hash_parts(salt, 1, app, &[word])
}

#[inline]
fn hash_bigram(salt: &[u8; 16], app: AppCategory, prev: &str, word: &str) -> [u8; 16] {
    hash_parts(salt, 2, app, &[prev, word])
}

#[inline]
fn hash_trigram(salt: &[u8; 16], app: AppCategory, prev2: &str, prev1: &str, word: &str) -> [u8; 16] {
    hash_parts(salt, 3, app, &[prev2, prev1, word])
}

/// Removes the lowest ranked entries that are too many. Does nothing until there are 25% too many,
/// so that not every new word costs a pass over all.
fn limit<K, V, R>(map: &mut HashMap<K, V>, max_len: usize, rank: impl Fn(&V) -> R)
where
    K: Eq + std::hash::Hash + Clone,
    R: Ord + Copy,
{
    if map.len() < max_len + (max_len / 4).max(64) {
        return;
    }
    let drop_count = map.len() - max_len;
    let mut ranked: Vec<(&K, R)> = map.iter().map(|(k, v)| (k, rank(v))).collect();
    ranked.select_nth_unstable_by_key(drop_count, |(_, rank)| *rank);
    let victims: Vec<K> = ranked[..drop_count].iter().map(|(k, _)| (*k).clone()).collect();
    for key in victims {
        map.remove(&key);
    }
}

/// Fewest sessions first, so what is about to be learned survives a lot of one-time words.
fn staged_rank(entry: &CompactStagingEntry) -> (u8, u64, u32) {
    (entry.seen_len, entry.latest_session(), entry.count)
}

/// Both records before encryption.
struct Records {
    profile: Vec<u8>,
    pending: Vec<u8>,
}

fn encoded<T: Serialize>(payload: &T) -> Result<Vec<u8>, CoreError> {
    bincode::serialize(payload).map_err(|e| {
        StyleProfileError::Serialization(format!("bincode serialize failed: {e}")).into()
    })
}

/// Encrypts both records and writes them at once.
fn write_records(db: &Database, records: &Records) -> Result<(), CoreError> {
    let profile = dpapi::protect(&records.profile)?;
    let pending = dpapi::protect(&records.pending)?;
    let write_txn = db
        .begin_write()
        .map_err(|e| StyleProfileError::Database(format!("begin write failed: {e}")))?;
    {
        let mut table = write_txn
            .open_table(PROFILE_TABLE)
            .map_err(|e| StyleProfileError::Database(format!("open table failed: {e}")))?;
        for (key, blob) in [(KEY_PROFILE_BLOB, &profile), (KEY_PENDING_BLOB, &pending)] {
            table
                .insert(key, blob.as_slice())
                .map_err(|e| StyleProfileError::Database(format!("insert blob failed: {e}")))?;
        }
    }
    write_txn
        .commit()
        .map_err(|e| StyleProfileError::Database(format!("commit flush failed: {e}")).into())
}

fn decoded<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, CoreError> {
    bincode::deserialize(bytes).map_err(|e| {
        StyleProfileError::Serialization(format!("bincode deserialize failed: {e}")).into()
    })
}

/// Reads the profile and what is pending beside it; `None` if there is no profile.
fn load_records(
    db: &Database,
) -> Result<Option<(PersistedProfile, Option<PersistedPending>)>, CoreError> {
    let read_txn = db
        .begin_read()
        .map_err(|e| StyleProfileError::Database(format!("begin read failed: {e}")))?;
    let table = match read_txn.open_table(PROFILE_TABLE) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(e) => {
            return Err(StyleProfileError::Database(format!("open read table failed: {e}")).into())
        }
    };
    let record = |key: &str| -> Result<Option<Vec<u8>>, CoreError> {
        let guard = table
            .get(key)
            .map_err(|e| StyleProfileError::Database(format!("read blob failed: {e}")))?;
        guard.map(|g| dpapi::unprotect(g.value())).transpose()
    };

    let Some(bytes) = record(KEY_PROFILE_BLOB)? else {
        return Ok(None);
    };
    let version = bytes
        .first_chunk::<4>()
        .map(|b| u32::from_le_bytes(*b))
        .ok_or_else(|| StyleProfileError::Serialization("profile blob too short".into()))?;
    match version {
        PROFILE_SCHEMA_VERSION => {
            // Losing what is pending costs a few sessions of learning, not the profile.
            let pending = record(KEY_PENDING_BLOB)
                .and_then(|b| b.map(|b| decoded(&b)).transpose())
                .unwrap_or_else(|err| {
                    warn!(error = %err, "Pending words could not be read; counting starts again");
                    None
                });
            Ok(Some((decoded(&bytes)?, pending)))
        }
        COMBINED_SCHEMA_VERSION => {
            let all: CombinedProfile = decoded(&bytes)?;
            Ok(Some((
                PersistedProfile {
                    schema_version: all.schema_version,
                    current_session: all.current_session,
                    promoted: all.promoted,
                },
                Some(PersistedPending {
                    current_session: all.current_session,
                    staging_salt: all.staging_salt,
                    staging_uni_hashes: all.staging_uni_hashes,
                    staging_ngram_hashes: all.staging_ngram_hashes,
                }),
            )))
        }
        other => Err(CoreError::InvalidFormat(format!(
            "unsupported style profile schema version: {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn promote_word(
        profile: &mut LocalStyleProfile,
        app: AppCategory,
        prev: &[String],
        word: &str,
    ) {
        profile.record_word(app, prev, word);
        profile.start_new_session();
        profile.record_word(app, prev, word);
        profile.start_new_session();
        profile.record_word(app, prev, word);
    }

    #[test]
    fn three_session_promotion_gate_and_encrypted_persistence() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("profile.redb");

        let word = "görüşürüz";
        let prev = vec!["yarın".to_string(), "İstanbul'da".to_string()];

        {
            let mut profile = LocalStyleProfile::open(&db_path).expect("open new profile");

            // Session 1 (even repeated multiple times in same session -> NOT promoted)
            profile.record_word(AppCategory::Chat, &prev, word);
            profile.record_word(AppCategory::Chat, &prev, word);
            assert!(profile.is_staged_word(AppCategory::Chat, word));
            assert!(!profile.is_persisted_word(AppCategory::Chat, word));
            assert_eq!(profile.score_boost(AppCategory::Chat, &prev, word), 0.0);

            // Session 2 -> still NOT promoted
            profile.start_new_session();
            profile.record_word(AppCategory::Chat, &prev, word);
            assert!(profile.is_staged_word(AppCategory::Chat, word));
            assert!(!profile.is_persisted_word(AppCategory::Chat, word));
            assert_eq!(profile.score_boost(AppCategory::Chat, &prev, word), 0.0);

            // Flush before session 3: volatile staging must NOT be persisted
            profile.flush().expect("flush before promotion");

            // Session 3 -> PROMOTED!
            profile.start_new_session();
            profile.record_word(AppCategory::Chat, &prev, word);
            assert!(!profile.is_staged_word(AppCategory::Chat, word));
            assert!(profile.is_persisted_word(AppCategory::Chat, word));
            assert!(profile.is_persisted_bigram(AppCategory::Chat, "İstanbul'da", word));
            assert!(profile.is_persisted_trigram(
                AppCategory::Chat,
                "yarın",
                "İstanbul'da",
                word
            ));

            let boost = profile.score_boost(AppCategory::Chat, &prev, word);
            assert!(boost > 0.0, "expected positive boost after promotion, got {boost}");

            // Trigram + bigram + unigram context boost must beat bare unigram boost
            let unigram_only_boost = profile.score_boost(AppCategory::Chat, &[], word);
            assert!(boost > unigram_only_boost);

            profile.flush().expect("flush after promotion");
        }

        // Verify raw redb bytes on disk contain ZERO plaintext Turkish words
        let raw_bytes = std::fs::read(&db_path).expect("read raw redb file");
        for needle in ["görüşürüz", "istanbul'da", "İstanbul", "yarın"] {
            let needle_bytes = needle.as_bytes();
            assert!(
                !raw_bytes.windows(needle_bytes.len()).any(|w| w == needle_bytes),
                "raw redb file leaked plaintext token '{needle}' on disk!"
            );
        }

        // Reload from encrypted redb and verify promoted entries & score_boost survive
        {
            let reloaded = LocalStyleProfile::open(&db_path).expect("reopen profile");
            assert!(reloaded.is_persisted_word(AppCategory::Chat, "GÖRÜŞÜRÜZ"));
            assert!(reloaded.is_persisted_bigram(AppCategory::Chat, "istanbul'da", word));
            assert!(reloaded.is_persisted_trigram(
                AppCategory::Chat,
                "YARIN",
                "İSTANBUL'DA",
                word
            ));
            assert!(reloaded.score_boost(AppCategory::Chat, &prev, word) > 0.0);
        }
    }

    #[test]
    fn pii_never_enters_staging_or_persistent_store() {
        let mut profile = LocalStyleProfile::in_memory().expect("in-memory profile");
        let sensitive_tokens = [
            "10000000146",                      // valid TCKN
            "12345678901",                      // 11-digit numeric
            "TR330006100519786457841326",       // valid TR IBAN
            "4532-0151-1283-0366",              // Luhn card
            "sk-proj-secret1234567890",         // API key
            "k9J2mP4qR7sT1vW5xY8zB3cD6fG0hL9n", // high-entropy 32-char token
            "849201",                           // OTP
            "https://gizli.example.com/token",  // URL
            "user@example.com",                 // email
            "P@ssw0rd!",                        // mixed password
        ];

        for token in sensitive_tokens {
            promote_word(&mut profile, AppCategory::General, &[], token);
            assert!(
                !profile.is_staged_word(AppCategory::General, token),
                "PII token '{token}' leaked into staging"
            );
            assert!(
                !profile.is_persisted_word(AppCategory::General, token),
                "PII token '{token}' leaked into promoted store"
            );
            assert_eq!(profile.score_boost(AppCategory::General, &[], token), 0.0);
        }

        // Also ensure sensitive prev_words do not leak into bigram/trigram keys
        let sensitive_prev = vec!["10000000146".to_string()];
        promote_word(&mut profile, AppCategory::General, &sensitive_prev, "numaram");
        assert!(profile.is_persisted_word(AppCategory::General, "numaram"));
        let (_, bigrams, trigrams) = profile.promoted_counts();
        assert_eq!(bigrams, 0);
        assert_eq!(trigrams, 0);

        let exported = profile.export_json().expect("export json");
        assert!(!exported.contains("10000000146"));
        assert!(!exported.contains("TR330006100519786457841326"));
        assert!(!exported.contains("sk-proj-"));
    }

    #[test]
    fn app_category_isolation_and_turkish_case_folding() {
        let mut profile = LocalStyleProfile::in_memory().expect("in-memory");

        // Promote Turkish dotted/dotless-I words in Chat only
        promote_word(&mut profile, AppCategory::Chat, &[], "IŞIK");
        promote_word(&mut profile, AppCategory::Chat, &[], "İSTANBUL");

        // Turkish casing must match ışık (not isik) and istanbul (not ıstanbul)
        assert!(profile.is_persisted_word(AppCategory::Chat, "ışık"));
        assert!(!profile.is_persisted_word(AppCategory::Chat, "isik"));
        assert!(profile.is_persisted_word(AppCategory::Chat, "istanbul"));

        // Chat entries must NOT bleed into Email, Docs, General, or Tech
        assert!(profile.score_boost(AppCategory::Chat, &[], "ışık") > 0.0);
        assert_eq!(profile.score_boost(AppCategory::Email, &[], "ışık"), 0.0);
        assert_eq!(profile.score_boost(AppCategory::Docs, &[], "ışık"), 0.0);
        assert_eq!(profile.score_boost(AppCategory::General, &[], "ışık"), 0.0);
        assert_eq!(profile.score_boost(AppCategory::Tech, &[], "ışık"), 0.0);

        assert!(!profile.is_persisted_word(AppCategory::Email, "ışık"));

        // Promote formal closing in Email only
        promote_word(&mut profile, AppCategory::Email, &[], "saygılarımla");
        assert!(profile.score_boost(AppCategory::Email, &[], "saygılarımla") > 0.0);
        assert_eq!(profile.score_boost(AppCategory::Chat, &[], "saygılarımla"), 0.0);
    }

    #[test]
    fn accept_and_reject_weight_adaptation() {
        let mut profile = LocalStyleProfile::in_memory().expect("in-memory");
        let prev = vec!["teşekkür".to_string()];
        promote_word(&mut profile, AppCategory::Email, &prev, "ederim");

        let base = profile.score_boost(AppCategory::Email, &prev, "ederim");
        assert!(base > 0.0);

        // Accepting increases boost smoothly
        profile.record_accepted(AppCategory::Email, &prev, "ederim");
        let after_one_accept = profile.score_boost(AppCategory::Email, &prev, "ederim");
        assert!(after_one_accept > base);

        profile.record_accepted(AppCategory::Email, &prev, "ederim");
        let after_two_accepts = profile.score_boost(AppCategory::Email, &prev, "ederim");
        assert!(after_two_accepts > after_one_accept);

        // Repeated rejections dampen smoothly and eventually turn negative
        profile.record_rejected(AppCategory::Email, &prev, "ederim");
        let after_one_reject = profile.score_boost(AppCategory::Email, &prev, "ederim");
        assert!(after_one_reject < after_two_accepts);

        for _ in 0..8 {
            profile.record_rejected(AppCategory::Email, &prev, "ederim");
        }
        let after_many_rejects = profile.score_boost(AppCategory::Email, &prev, "ederim");
        assert!(
            after_many_rejects < 0.0,
            "expected negative boost after repeated rejections, got {after_many_rejects}"
        );

        // Rejecting an unpromoted base-lexicon word dampens it without persisting it
        profile.record_rejected(AppCategory::Chat, &[], "selamlar");
        assert!(!profile.is_persisted_word(AppCategory::Chat, "selamlar"));
        assert!(profile.score_boost(AppCategory::Chat, &[], "selamlar") < 0.0);
    }

    #[test]
    fn reset_and_export_json() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("reset_test.redb");

        {
            let mut profile = LocalStyleProfile::open(&db_path).expect("open");
            promote_word(&mut profile, AppCategory::Tech, &["rust".into()], "derleyici");
            profile.record_word(AppCategory::Tech, &[], "gecici"); // session 3 only -> staged

            let json = profile.export_json().expect("export json");
            let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
            assert_eq!(parsed["unigrams"].as_array().unwrap().len(), 1);
            assert_eq!(parsed["unigrams"][0]["word"], "derleyici");
            assert_eq!(parsed["bigrams"].as_array().unwrap().len(), 1);
            // Staged word must not appear in export_json
            assert!(!json.contains("gecici"));

            profile.flush().expect("flush");
            profile.reset().expect("reset");

            assert!(!profile.is_persisted_word(AppCategory::Tech, "derleyici"));
            assert_eq!(profile.promoted_counts(), (0, 0, 0));
            assert_eq!(profile.staging_counts(), (0, 0, 0));
            assert_eq!(profile.score_boost(AppCategory::Tech, &[], "derleyici"), 0.0);

            let empty_json = profile.export_json().expect("export after reset");
            let parsed_empty: serde_json::Value =
                serde_json::from_str(&empty_json).expect("valid json");
            assert!(parsed_empty["unigrams"].as_array().unwrap().is_empty());
        }

        // Reopen after reset: disk blob must also be cleared
        let reopened = LocalStyleProfile::open(&db_path).expect("reopen after reset");
        assert_eq!(reopened.promoted_counts(), (0, 0, 0));
        assert!(!reopened.is_persisted_word(AppCategory::Tech, "derleyici"));
    }

    #[test]
    fn staging_is_volatile_and_drop_auto_flushes_promoted_entries() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("auto_flush.redb");

        {
            let mut profile = LocalStyleProfile::open(&db_path).expect("open");

            // Seen only in sessions 1 & 2 -> remains volatile staging
            profile.record_word(AppCategory::Docs, &[], "taslak");
            profile.start_new_session();
            profile.record_word(AppCategory::Docs, &[], "taslak");
            assert!(profile.is_staged_word(AppCategory::Docs, "taslak"));
            assert!(!profile.is_persisted_word(AppCategory::Docs, "taslak"));

            // Promoted across 3 sessions, then dropped WITHOUT explicit flush()
            promote_word(&mut profile, AppCategory::Docs, &[], "belge");
            assert!(profile.is_persisted_word(AppCategory::Docs, "belge"));
        }

        let reopened = LocalStyleProfile::open(&db_path).expect("reopen");
        assert!(reopened.is_persisted_word(AppCategory::Docs, "belge"));
        assert!(!reopened.is_persisted_word(AppCategory::Docs, "taslak"));
        assert!(!reopened.is_staged_word(AppCategory::Docs, "taslak"));
    }

    #[test]
    fn record_accepted_respects_three_session_gate() {
        let mut profile = LocalStyleProfile::in_memory().expect("in-memory");

        profile.record_accepted(AppCategory::Chat, &[], "eyvallah");
        assert!(!profile.is_persisted_word(AppCategory::Chat, "eyvallah"));
        assert_eq!(profile.score_boost(AppCategory::Chat, &[], "eyvallah"), 0.0);

        profile.start_new_session();
        profile.record_accepted(AppCategory::Chat, &[], "eyvallah");
        assert!(!profile.is_persisted_word(AppCategory::Chat, "eyvallah"));
        assert_eq!(profile.score_boost(AppCategory::Chat, &[], "eyvallah"), 0.0);

        profile.start_new_session();
        profile.record_accepted(AppCategory::Chat, &[], "eyvallah");
        assert!(profile.is_persisted_word(AppCategory::Chat, "eyvallah"));
        assert!(profile.score_boost(AppCategory::Chat, &[], "eyvallah") > 0.0);
    }

    #[test]
    fn score_boost_lookup_is_fast() {
        let mut profile = LocalStyleProfile::in_memory().expect("in-memory");
        let prev = vec!["yarın".to_string(), "sabah".to_string()];
        promote_word(&mut profile, AppCategory::General, &prev, "toplantı");

        let start = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..1_000 {
            acc += profile.score_boost(AppCategory::General, &prev, "toplantı");
        }
        let elapsed = start.elapsed();
        assert!(acc > 0.0);
        // 1,000 lookups should comfortably finish well under 100ms (<0.1ms per lookup)
        assert!(
            elapsed.as_millis() < 100,
            "1000 score_boost calls took {:?} (expected <100ms)",
            elapsed
        );
    }

    #[test]
    fn word_promotes_across_three_process_restarts_without_plaintext_staging() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("restarts.redb");
        let prev = vec!["yarın".to_string(), "ofiste".to_string()];

        // Process run 1
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("run 1");
            p.record_word(AppCategory::Email, &prev, "buluşalım");
            assert!(!p.is_persisted_word(AppCategory::Email, "buluşalım"));
        }
        // Raw redb bytes after run 1 must not contain plaintext unpromoted word
        let raw1 = std::fs::read(&db_path).expect("read raw1");
        assert!(
            !raw1.windows("buluşalım".len()).any(|w| w == "buluşalım".as_bytes()),
            "unpromoted word leaked in plaintext after run 1"
        );

        // Process run 2
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("run 2");
            assert!(!p.is_persisted_word(AppCategory::Email, "buluşalım"));
            p.record_word(AppCategory::Email, &prev, "buluşalım");
            assert!(!p.is_persisted_word(AppCategory::Email, "buluşalım"));
        }
        let raw2 = std::fs::read(&db_path).expect("read raw2");
        assert!(
            !raw2.windows("buluşalım".len()).any(|w| w == "buluşalım".as_bytes()),
            "unpromoted word leaked in plaintext after run 2"
        );

        // Process run 3 -> must promote!
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("run 3");
            p.record_word(AppCategory::Email, &prev, "buluşalım");
            assert!(
                p.is_persisted_word(AppCategory::Email, "buluşalım"),
                "word observed across 3 separate process runs must promote"
            );
            assert!(p.is_persisted_bigram(AppCategory::Email, "ofiste", "buluşalım"));
            assert!(p.is_persisted_trigram(AppCategory::Email, "yarın", "ofiste", "buluşalım"));
        }

        // Process run 4 -> promoted entries survive reload
        let p4 = LocalStyleProfile::open(&db_path).expect("run 4");
        assert!(p4.is_persisted_word(AppCategory::Email, "buluşalım"));
        assert!(p4.is_persisted_bigram(AppCategory::Email, "ofiste", "buluşalım"));
        assert!(p4.is_persisted_trigram(AppCategory::Email, "yarın", "ofiste", "buluşalım"));
    }

    #[test]
    fn forget_word_clears_promoted_staged_ngrams_and_hashes() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("forget.redb");
        let prev = vec!["yarın".to_string(), "sabah".to_string()];

        {
            let mut p = LocalStyleProfile::open(&db_path).expect("open");
            promote_word(&mut p, AppCategory::Chat, &prev, "görüşürüz");
            // Stage another word in run 1 & run 2
            p.record_word(AppCategory::Chat, &[], "bekleyen");
            p.start_new_session();
            p.record_word(AppCategory::Chat, &[], "bekleyen");

            assert!(p.is_persisted_word(AppCategory::Chat, "görüşürüz"));
            assert!(p.is_persisted_bigram(AppCategory::Chat, "sabah", "görüşürüz"));
            assert!(p.is_persisted_trigram(AppCategory::Chat, "yarın", "sabah", "görüşürüz"));

            assert!(p.forget_word("GÖRÜŞÜRÜZ"));
            assert!(!p.is_persisted_word(AppCategory::Chat, "görüşürüz"));
            assert!(!p.is_persisted_bigram(AppCategory::Chat, "sabah", "görüşürüz"));
            assert!(!p.is_persisted_trigram(AppCategory::Chat, "yarın", "sabah", "görüşürüz"));

            // Forget staged word -> must also wipe its cross-session staging hash
            assert!(p.forget_word("bekleyen"));
            assert!(!p.is_staged_word(AppCategory::Chat, "bekleyen"));
            p.flush().expect("flush");
        }

        // Reopen: "bekleyen" seen once more must NOT promote because its prior hashes were wiped!
        let mut p2 = LocalStyleProfile::open(&db_path).expect("reopen");
        assert!(!p2.is_persisted_word(AppCategory::Chat, "görüşürüz"));
        p2.record_word(AppCategory::Chat, &[], "bekleyen");
        assert!(
            !p2.is_persisted_word(AppCategory::Chat, "bekleyen"),
            "forgotten staged word should not promote from cleared hashes"
        );
    }

    #[test]
    fn forget_word_clears_prior_session_ngram_hashes_without_dropping_unrelated_unigrams() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("forget_ngram_hashes.redb");

        // Sessions 1 & 2: observe "gizli proje" and unrelated "normal"
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("s1");
            p.record_word(AppCategory::Chat, &["gizli".into()], "proje");
            p.record_word(AppCategory::Chat, &[], "normal");
        }
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("s2");
            p.record_word(AppCategory::Chat, &["gizli".into()], "proje");
            p.record_word(AppCategory::Chat, &[], "normal");
        }
        // Session 3: forget "gizli" BEFORE typing anything (staging RAM is empty!)
        {
            let mut p = LocalStyleProfile::open(&db_path).expect("s3");
            assert!(p.forget_word("gizli"));
            // Now type both again: "gizli -> proje" bigram must NOT promote, while unrelated "normal" DOES!
            p.record_word(AppCategory::Chat, &["gizli".into()], "proje");
            p.record_word(AppCategory::Chat, &[], "normal");
            assert!(
                !p.is_persisted_bigram(AppCategory::Chat, "gizli", "proje"),
                "prior-session bigram hash containing forgotten word must not promote"
            );
            assert!(
                p.is_persisted_word(AppCategory::Chat, "normal"),
                "unrelated unigram cross-session hash should remain intact"
            );
        }
    }

    const APP: AppCategory = AppCategory::General;

    fn record(path: &Path, key: &str) -> Option<Vec<u8>> {
        let db = Database::create(path).unwrap();
        let read = db.begin_read().unwrap();
        let table = read.open_table(PROFILE_TABLE).unwrap();
        let blob = table.get(key).unwrap().map(|g| g.value().to_vec());
        blob.map(|b| dpapi::unprotect(&b).unwrap())
    }

    fn put_record<T: Serialize>(path: &Path, key: &str, payload: &T) {
        let db = Database::create(path).unwrap();
        let write = db.begin_write().unwrap();
        let blob = dpapi::protect(&encoded(payload).unwrap()).unwrap();
        write.open_table(PROFILE_TABLE).unwrap().insert(key, blob.as_slice()).unwrap();
        write.commit().unwrap();
    }

    fn promoted_word(word: &str) -> PromotedData {
        let mut data = PromotedData::default();
        let entry = PromotedEntry { count: 5, accepted: 2, rejected: 0, last_session: 4 };
        data.unigrams.insert(UnigramKey((APP, word.into())), entry);
        data
    }

    #[test]
    fn the_profile_record_keeps_the_form_of_1_5_0() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        // Written by 1.5.0.
        let old = PersistedProfile {
            schema_version: 1,
            current_session: 4,
            promoted: promoted_word("merhaba"),
        };
        put_record(&path, KEY_PROFILE_BLOB, &old);

        let mut profile = LocalStyleProfile::open(&path).unwrap();
        assert_eq!(profile.current_session(), 5);
        assert!(profile.is_persisted_word(APP, "merhaba"));
        profile.record_word(APP, &[], "poyraz");
        profile.flush().unwrap();
        drop(profile);

        // 1.5.0 reads these three fields and accepts only version 1. Nothing may follow them.
        let bytes = record(&path, KEY_PROFILE_BLOB).unwrap();
        let read: PersistedProfile = bincode::deserialize(&bytes).unwrap();
        assert_eq!((read.schema_version, read.current_session), (1, 5));
        assert_eq!(read.promoted.unigrams.len(), 1);
        assert_eq!(bincode::serialize(&read).unwrap().len(), bytes.len());
        assert!(record(&path, KEY_PENDING_BLOB).is_some());

        // Back in this version, what was pending goes on.
        let profile = LocalStyleProfile::open(&path).unwrap();
        assert_eq!(profile.staging_uni_hashes.len(), 1);
    }

    #[test]
    fn a_combined_record_of_an_unreleased_build_is_split() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        let salt = [7; 16];
        let mut seen = CompactStagingEntry::default();
        seen.record(8);
        let combined = CombinedProfile {
            schema_version: COMBINED_SCHEMA_VERSION,
            current_session: 9,
            staging_salt: salt,
            promoted: promoted_word("merhaba"),
            staging_uni_hashes: HashMap::from([(hash_unigram(&salt, APP, "poyraz"), seen)]),
            staging_ngram_hashes: HashMap::new(),
        };
        put_record(&path, KEY_PROFILE_BLOB, &combined);

        LocalStyleProfile::open(&path).unwrap().flush_if_dirty().unwrap();
        assert_eq!(record(&path, KEY_PROFILE_BLOB).unwrap()[..4], [1, 0, 0, 0]);
        let mut profile = LocalStyleProfile::open(&path).unwrap();
        assert!(profile.is_persisted_word(APP, "merhaba"));
        profile.record_word(APP, &[], "poyraz");
        profile.start_new_session();
        profile.record_word(APP, &[], "poyraz");
        assert!(profile.is_persisted_word(APP, "poyraz"), "the session before counts");
    }

    #[test]
    fn forgetting_and_resetting_clean_both_records() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        let pending = |path: &Path| -> PersistedPending {
            bincode::deserialize(&record(path, KEY_PENDING_BLOB).unwrap()).unwrap()
        };
        let mut profile = LocalStyleProfile::open(&path).unwrap();
        profile.record_word(APP, &["bugün".into()], "poyraz");
        profile.flush().unwrap();
        drop(profile);
        assert_eq!(pending(&path).staging_uni_hashes.len(), 1);

        let mut profile = LocalStyleProfile::open(&path).unwrap();
        assert!(profile.forget_word("poyraz"));
        profile.flush_if_dirty().unwrap();
        drop(profile);
        let left = pending(&path);
        assert!(left.staging_uni_hashes.is_empty() && left.staging_ngram_hashes.is_empty());

        let mut profile = LocalStyleProfile::open(&path).unwrap();
        profile.record_word(APP, &[], "poyraz");
        profile.flush().unwrap();
        profile.reset().unwrap();
        drop(profile);
        assert_eq!(record(&path, KEY_PROFILE_BLOB), None);
        assert_eq!(record(&path, KEY_PENDING_BLOB), None);
    }

    #[test]
    fn pending_words_do_not_survive_a_reset_done_in_an_older_version() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        let seen_in_session = |session: u64| {
            put_record(
                &path,
                KEY_PENDING_BLOB,
                &PersistedPending {
                    current_session: session,
                    staging_salt: [7; 16],
                    staging_uni_hashes: HashMap::from([([1; 16], CompactStagingEntry::default())]),
                    staging_ngram_hashes: HashMap::new(),
                },
            );
        };
        // 1.5.0 deletes only the record it knows.
        seen_in_session(9);
        assert!(LocalStyleProfile::open(&path).unwrap().staging_uni_hashes.is_empty());
        // Then it starts counting from one again.
        let fresh = PersistedProfile {
            schema_version: 1,
            current_session: 1,
            promoted: promoted_word("merhaba"),
        };
        put_record(&path, KEY_PROFILE_BLOB, &fresh);
        seen_in_session(9);
        let profile = LocalStyleProfile::open(&path).unwrap();
        assert!(profile.staging_uni_hashes.is_empty());
        assert!(profile.is_persisted_word(APP, "merhaba"));
    }

    #[test]
    fn heavy_writer_promotes_unigram_across_sparse_sessions_without_sort_stall() {
        let mut p = LocalStyleProfile::in_memory().expect("in-memory");
        let name = |i: usize| -> String {
            (0..6)
                .map(|d| (b'a' + ((i / 10usize.pow(d)) % 10) as u8) as char)
                .collect()
        };
        let mut n = 0usize;
        let started = std::time::Instant::now();
        for round in 0..5 {
            // Simulate restart: volatile RAM staging is wiped every session.
            p.staging.clear();
            if round % 2 == 0 {
                p.record_word(AppCategory::Chat, &[], "poyraz");
            }
            for _ in 0..2_000 {
                let prev = [format!("k{}", name(n)), format!("k{}", name(n + 1))];
                p.record_word(AppCategory::Chat, &prev, &format!("k{}", name(n + 2)));
                n += 1;
            }
            p.start_new_session();
        }
        assert!(
            p.is_persisted_word(AppCategory::Chat, "poyraz"),
            "word seen in sessions 1, 3, and 5 must promote even with 2,000 new words/session"
        );
        assert!(
            started.elapsed().as_secs() < 5,
            "heavy writer loop took {:?} (expected < 5s)",
            started.elapsed()
        );
    }

    #[test]
    fn opening_drops_words_the_filter_no_longer_lets_in() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("style.redb");
        let app = AppCategory::General;
        let key = |w: &str| UnigramKey((app, w.to_string()));
        let mut old = LocalStyleProfile::open(&path).unwrap();
        for word in ["12345678901'in", "toplantı"] {
            old.promoted.unigrams.insert(key(word), PromotedEntry::default());
        }
        old.promoted.bigrams.insert(
            BigramKey((app, "12345678901'in".into(), "kaydı".into())),
            PromotedEntry::default(),
        );
        old.flush().unwrap();
        drop(old);

        for _ in 0..2 {
            let profile = LocalStyleProfile::open(&path).unwrap();
            assert_eq!(profile.promoted_counts(), (1, 0, 0));
            assert!(profile.is_persisted_word(app, "toplantı"));
            profile.flush_if_dirty().unwrap();
            assert!(!profile.dirty.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn old_spellings_of_the_apostrophe_are_joined_on_opening() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        let mut promoted = promoted_word("kerem'in");
        promoted.unigrams.extend(promoted_word("kerem'in'").unigrams);
        promoted.unigrams.extend(promoted_word("'kerem\u{2019}in").unigrams);
        let old = PersistedProfile { schema_version: 1, current_session: 4, promoted };
        put_record(&path, KEY_PROFILE_BLOB, &old);
        let mut profile = LocalStyleProfile::open(&path).unwrap();
        assert_eq!(profile.promoted.unigrams[&UnigramKey((APP, "kerem'in".into()))].count, 15);
        assert!(profile.forget_word("Kerem\u{2019}in"));
        assert_eq!(profile.promoted_counts(), (0, 0, 0));
    }

    #[test]
    fn accepting_a_word_makes_up_for_rejecting_it() {
        let mut p = LocalStyleProfile::in_memory().unwrap();
        let prev = ["bu".to_string(), "senin".to_string()];
        for _ in 0..3 {
            p.record_rejected(APP, &prev, "için");
        }
        assert!(p.score_boost(APP, &prev, "için") < 0.0);
        for _ in 0..3 {
            p.record_accepted(APP, &prev, "için");
        }
        assert_eq!(p.score_boost(APP, &prev, "için"), 0.0);
    }

    #[test]
    fn a_write_in_the_background_is_not_lost_and_never_overtakes_a_reset() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("p.redb");
        let mut profile = LocalStyleProfile::open(&path).unwrap();
        profile.promoted = promoted_word("merhaba");
        profile.dirty.store(true, Ordering::Relaxed);
        profile.flush_in_background().unwrap();
        // Closed at once, with something new since the copy was made.
        profile.record_word(APP, &[], "merhaba");
        drop(profile);
        let mut profile = LocalStyleProfile::open(&path).unwrap();
        assert_eq!(profile.promoted.unigrams[&UnigramKey((APP, "merhaba".into()))].count, 6);

        profile.record_word(APP, &[], "merhaba");
        profile.flush_in_background().unwrap();
        profile.reset().unwrap();
        drop(profile);
        assert_eq!(record(&path, KEY_PROFILE_BLOB), None);

        let mut profile = LocalStyleProfile::open(&path).unwrap();
        profile.promoted = promoted_word("merhaba");
        profile.dirty.store(true, Ordering::Relaxed);
        profile.flush_in_background().unwrap();
        assert!(profile.forget_word("merhaba"));
        profile.flush_if_dirty().unwrap();
        drop(profile);
        assert_eq!(LocalStyleProfile::open(&path).unwrap().promoted_counts(), (0, 0, 0));
    }

    #[test]
    fn the_profile_does_not_grow_without_end() {
        let mut p = LocalStyleProfile::in_memory().unwrap();
        p.current_session = 9;
        let word = |i: usize| -> String {
            (0..6).map(|d| (b'a' + ((i / 10usize.pow(d)) % 10) as u8) as char).collect()
        };
        let entry = |last_session| PromotedEntry { count: 3, last_session, ..Default::default() };
        for i in 0..MAX_PROMOTED_NGRAMS * 2 {
            let (a, b) = (word(i), word(i + 1));
            p.promoted.unigrams.insert(UnigramKey((APP, a.clone())), entry(1));
            p.promoted.bigrams.insert(BigramKey((APP, a.clone(), b.clone())), entry(1));
            p.promoted.trigrams.insert(TrigramKey((APP, a.clone(), b.clone(), a.clone())), entry(1));
            p.staging.unigrams.insert(UnigramKey((APP, a.clone())), Default::default());
            p.staging.bigrams.insert(BigramKey((APP, a.clone(), b.clone())), Default::default());
            p.staging.trigrams.insert(TrigramKey((APP, a.clone(), b, a)), Default::default());
        }
        p.promoted.unigrams.insert(UnigramKey((APP, "poyraz".into())), entry(9));
        for _ in 0..3 {
            p.record_word(APP, &["dün".into(), "akşam".into()], "geldim");
            p.start_new_session();
        }
        let (words, pairs, triples) = p.promoted_counts();
        assert!(words <= MAX_PROMOTED_WORDS + 1, "{words}");
        assert!(pairs <= MAX_PROMOTED_NGRAMS + 1 && triples <= MAX_PROMOTED_NGRAMS + 1);
        let (words, pairs, triples) = p.staging_counts();
        assert!(words <= MAX_STAGED + 1 && pairs <= MAX_STAGED + 1 && triples <= MAX_STAGED + 1);
        for kept in ["poyraz", "geldim"] {
            assert!(p.is_persisted_word(APP, kept), "{kept}");
        }
    }
}
