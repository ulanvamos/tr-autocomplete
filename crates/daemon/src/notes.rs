//! Local Personal Memory / Notes store (`personal_notes.dat`, DPAPI-encrypted).
//!
//! Stores user templates, project glossary notes, and frequently reused Turkish context locally
//! on disk. Plaintext `personal_notes.json` files from v1.0 are encrypted on first open. Designed as the direct document source for the upcoming Turkish Embedding RAG layer
//! (`Bilge-embedding-1B` / `turkish-e5-large`).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::tr_to_lowercase;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::secure_file::{self, Stored};
use style_profile::{is_sensitive_or_pii, is_valid_luhn_card, is_valid_tr_iban};

/// Maximum number of rolling auto-captured sentences kept in local RAG memory.
pub const MAX_AUTO_CAPTURED_NOTES: usize = 500;

/// Minimum word count required before an auto-captured sentence enters RAG memory.
pub const MIN_AUTO_CAPTURE_WORDS: usize = 5;

/// A single personal memory / context note saved by the user or auto-captured safely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonalNote {
    pub id: u64,
    pub title: String,
    pub category: String,
    pub content: String,
    pub created_at_unix: u64,
    #[serde(default)]
    pub auto_captured: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct NotesFilePayload {
    next_id: u64,
    notes: Vec<PersonalNote>,
}

/// Encrypted local store for user personal memory notes.
#[derive(Debug)]
pub struct PersonalNotesStore {
    path: PathBuf,
    next_id: u64,
    notes: Vec<PersonalNote>,
}

impl PersonalNotesStore {
    /// Returns the default `%LOCALAPPDATA%\TrAutocomplete\personal_notes.dat` path.
    #[must_use]
    pub fn default_path() -> PathBuf {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let mut path = PathBuf::from(local_app_data);
            path.push("TrAutocomplete");
            path.push("personal_notes.dat");
            return path;
        }
        PathBuf::from("./artifacts/personal_notes.dat")
    }

    /// Loads an existing notes file or initializes an empty store at `path`.
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        if let Some((payload, was_plain)) = load_payload(&path) {
            let store = Self::from_payload(path, payload);
            if was_plain {
                if let Err(err) = store.save() {
                    warn!(error = %err, "Could not encrypt existing notes file");
                }
            }
            return store;
        }

        let legacy = path.with_extension("json");
        if legacy != path && !path.exists() {
            if let Some((payload, _)) = load_payload(&legacy) {
                let store = Self::from_payload(path, payload);
                // Only drop the plaintext once the encrypted copy is proven readable.
                let migrated = store.save().and_then(|()| match load_payload(&store.path) {
                    Some((p, false)) if p.notes == store.notes => secure_file::remove(&legacy),
                    _ => Err("Şifreli kopya doğrulanamadı".to_string()),
                });
                if let Err(err) = migrated {
                    warn!(error = %err, "Notes migration incomplete; plaintext file kept");
                }
                return store;
            }
        }
        Self::from_payload(path, NotesFilePayload::default())
    }

    fn from_payload(path: PathBuf, payload: NotesFilePayload) -> Self {
        let min_next = payload
            .notes
            .iter()
            .map(|n| n.id.saturating_add(1))
            .max()
            .unwrap_or(1);
        Self {
            path,
            next_id: payload.next_id.max(min_next),
            notes: payload.notes,
        }
    }

    /// Permanently deletes every note, including the file on disk.
    pub fn clear_all(&mut self) -> Result<(), String> {
        self.notes.clear();
        // Try all of them even if one fails. Unreadable files that were set aside may still hold
        // personal text.
        secure_file::remove(&self.path)
            .and(secure_file::remove(&self.path.with_extension("json")))
            .and(secure_file::remove_set_aside(&self.path))
    }

    /// Returns all notes ordered newest-first.
    #[must_use]
    pub fn list(&self) -> Vec<PersonalNote> {
        let mut out = self.notes.clone();
        out.sort_by_key(|a| std::cmp::Reverse(a.id));
        out
    }

    /// Returns total note count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.notes.len()
    }

    /// Returns whether the store has no notes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    /// Adds a new note and persists to disk.
    pub fn add(
        &mut self,
        title: impl Into<String>,
        category: impl Into<String>,
        content: impl Into<String>,
    ) -> Result<PersonalNote, String> {
        let title = title.into().trim().to_string();
        let content = content.into().trim().to_string();
        let category_raw = category.into();
        let category = if category_raw.trim().is_empty() {
            "Genel".to_string()
        } else {
            category_raw.trim().to_string()
        };

        if title.is_empty() || content.is_empty() {
            return Err("Başlık ve içerik boş olamaz.".to_string());
        }

        let created_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let note = PersonalNote {
            id: self.next_id,
            title,
            category,
            content,
            created_at_unix,
            auto_captured: false,
        };
        self.next_id = self.next_id.saturating_add(1);
        self.notes.push(note.clone());
        self.save()?;
        Ok(note)
    }

    /// Safely captures a finished user sentence into rolling RAG memory after strict PII,
    /// length, and deduplication filtering. Returns `Ok(None)` if filtered or duplicate.
    pub fn add_auto_sentence(
        &mut self,
        category: &str,
        raw_sentence: &str,
    ) -> Result<Option<PersonalNote>, String> {
        let cleaned = raw_sentence
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let char_len = cleaned.chars().count();
        if !(24..=360).contains(&char_len) {
            return Ok(None);
        }

        let words: Vec<&str> = cleaned.split_whitespace().collect();
        if words.len() < MIN_AUTO_CAPTURE_WORDS {
            return Ok(None);
        }

        // Strict privacy gate: check every token with PII/secret filter, plus full-sentence
        // spaced IBAN / credit card checks (avoiding false-positive entropy flags on normal sentences).
        if is_valid_tr_iban(&cleaned)
            || is_valid_luhn_card(&cleaned)
            || words.iter().any(|w| {
                let trimmed = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '@' && c != ':' && c != '/');
                !trimmed.is_empty() && is_sensitive_or_pii(trimmed)
            })
        {
            return Ok(None);
        }

        let norm_new = tr_to_lowercase(&cleaned);
        if self
            .notes
            .iter()
            .any(|n| tr_to_lowercase(&n.content) == norm_new)
        {
            return Ok(None);
        }

        let created_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let cat = if category.trim().is_empty() {
            "Genel"
        } else {
            category.trim()
        };

        let note = PersonalNote {
            id: self.next_id,
            title: format!("Otomatik · {cat}"),
            category: cat.to_string(),
            content: cleaned,
            created_at_unix,
            auto_captured: true,
        };
        self.next_id = self.next_id.saturating_add(1);
        self.notes.push(note.clone());

        // Enforce rolling cap on auto-captured notes without touching manual notes.
        let mut auto_count = self.notes.iter().filter(|n| n.auto_captured).count();
        if auto_count > MAX_AUTO_CAPTURED_NOTES {
            let mut to_drop = auto_count - MAX_AUTO_CAPTURED_NOTES;
            self.notes.retain(|n| {
                if n.auto_captured && to_drop > 0 {
                    to_drop -= 1;
                    false
                } else {
                    true
                }
            });
            auto_count = self.notes.iter().filter(|n| n.auto_captured).count();
            let _ = auto_count;
        }

        self.save()?;
        Ok(Some(note))
    }

    /// Removes all auto-captured sentences while preserving manually added personal notes.
    pub fn clear_auto_captured(&mut self) -> Result<usize, String> {
        let before = self.notes.len();
        self.notes.retain(|n| !n.auto_captured);
        let removed = before.saturating_sub(self.notes.len());
        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    /// Returns the number of auto-captured RAG sentences currently stored.
    #[must_use]
    pub fn auto_captured_count(&self) -> usize {
        self.notes.iter().filter(|n| n.auto_captured).count()
    }

    /// Deletes a note by ID and persists to disk. Returns `true` if a note was removed.
    pub fn delete(&mut self, id: u64) -> Result<bool, String> {
        let before = self.notes.len();
        self.notes.retain(|n| n.id != id);
        let removed = self.notes.len() < before;
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    /// Turkish-aware case-insensitive substring search over note titles and contents.
    #[must_use]
    pub fn search(&self, query: &str) -> Vec<PersonalNote> {
        let needle = tr_to_lowercase(query.trim());
        if needle.is_empty() {
            return self.list();
        }
        self.list()
            .into_iter()
            .filter(|n| {
                tr_to_lowercase(&n.title).contains(&needle)
                    || tr_to_lowercase(&n.content).contains(&needle)
                    || tr_to_lowercase(&n.category).contains(&needle)
            })
            .collect()
    }

    fn save(&self) -> Result<(), String> {
        #[derive(Serialize)]
        struct NotesFilePayloadRef<'a> {
            next_id: u64,
            notes: &'a [PersonalNote],
        }
        let payload = NotesFilePayloadRef {
            next_id: self.next_id,
            notes: &self.notes,
        };
        let json = serde_json::to_vec(&payload)
            .map_err(|e| format!("Notlar JSON olarak serileştirilemedi: {e}"))?;
        secure_file::write_encrypted(&self.path, &json)
    }
}

/// The last sentence in the typing buffer, unless its beginning is missing. After the caret has
/// moved, the buffer starts with the space behind the first word it did not read.
#[must_use]
pub fn last_sentence(buffer: &str) -> Option<&str> {
    let piece = buffer
        .rsplit(['\n', '\r', '.', '!', '?'])
        .find(|s| !s.trim().is_empty())?;
    let cut_off = piece.as_ptr() == buffer.as_ptr() && piece.starts_with(char::is_whitespace);
    (!cut_off).then(|| piece.trim())
}

/// Loads a notes file; the flag is `true` when it was still plaintext. An unreadable file is
/// moved aside instead of being overwritten by the next save.
fn load_payload(path: &Path) -> Option<(NotesFilePayload, bool)> {
    let parsed = match secure_file::read(path) {
        Ok(None) => return None,
        Ok(Some(Stored::Encrypted(b))) => serde_json::from_slice(&b).map(|p| (p, false)),
        Ok(Some(Stored::Plain(b))) => serde_json::from_slice(&b).map(|p| (p, true)),
        Err(err) => {
            warn!(error = %err, "Notes file could not be read");
            let _ = secure_file::set_aside(path);
            return None;
        }
    };
    match parsed {
        Ok(v) => Some(v),
        Err(err) => {
            warn!(error = %err, "Notes file is corrupt");
            let _ = secure_file::set_aside(path);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn notes_crud_and_turkish_case_insensitive_search() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.json");

        let mut store = PersonalNotesStore::open(&path);
        assert!(store.is_empty());

        let n1 = store
            .add("İSTANBUL Toplantı Notu", "İş / E-posta", "Pazartesi saat 10:00'da Iğdır projesi")
            .unwrap();
        let n2 = store
            .add("Docker Komutları", "Teknik", "docker compose up -d")
            .unwrap();
        assert_eq!(store.len(), 2);

        // Turkish İ -> i and I -> ı matching
        let hits_i = store.search("istanbul");
        assert_eq!(hits_i.len(), 1);
        assert_eq!(hits_i[0].id, n1.id);

        let hits_dotless = store.search("ığdır");
        assert_eq!(hits_dotless.len(), 1);
        assert_eq!(hits_dotless[0].id, n1.id);

        // Reload from disk
        let mut reloaded = PersonalNotesStore::open(&path);
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.delete(n2.id).unwrap());
        assert_eq!(reloaded.len(), 1);
    }

    #[test]
    fn plaintext_notes_are_migrated_encrypted_and_removed() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("personal_notes.json");
        fs::write(
            &old,
            r#"{"next_id":8,"notes":[{"id":7,"title":"Başlık","category":"Genel","content":"gizli içerik","created_at_unix":1}]}"#,
        )
        .unwrap();
        let path = dir.path().join("personal_notes.dat");
        let mut store = PersonalNotesStore::open(&path);
        assert_eq!(store.list()[0].content, "gizli içerik");
        assert!(!old.exists());
        assert!(!fs::read(&path).unwrap().windows(5).any(|w| w == b"gizli"));
        assert_eq!(PersonalNotesStore::open(&path).len(), 1);
        store.clear_all().unwrap();
        assert!(!path.exists());
        assert!(PersonalNotesStore::open(&path).is_empty());
    }

    #[test]
    fn corrupt_notes_file_is_kept_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        fs::write(&path, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        let mut store = PersonalNotesStore::open(&path);
        assert!(store.is_empty());
        let kept = fs::read_dir(dir.path()).unwrap().flatten().next().unwrap();
        assert!(kept.file_name().to_string_lossy().contains("bozuk-"));
        store.clear_all().unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_sentence_without_its_beginning_is_not_captured() {
        assert_eq!(last_sentence("Yarın gel"), Some("Yarın gel"));
        assert_eq!(last_sentence("Olur. Yarın gel"), Some("Yarın gel"));
        assert_eq!(last_sentence(" sabah gel"), None);
        assert_eq!(last_sentence(" sabah gel. Sonra ara"), Some("Sonra ara"));
        assert_eq!(last_sentence(""), None);
    }

    #[test]
    fn auto_capture_filters_pii_deduplicates_and_preserves_manual_notes() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = PersonalNotesStore::open(dir.path().join("notes.json"));

        store
            .add("Manuel Not", "Genel", "Bu manuel not asla silinmemeli.")
            .unwrap();

        // Too short (<5 words)
        assert!(store
            .add_auto_sentence("Sohbet", "merhaba nasılsın")
            .unwrap()
            .is_none());

        // Contains Turkish TCKN (10000000146 is valid checksum TCKN) -> must be blocked!
        assert!(store
            .add_auto_sentence("E-posta", "Benim kimlik numaram 10000000146 olarak kayıtlı.")
            .unwrap()
            .is_none());

        // Clean Turkish sentence -> accepted
        let added = store
            .add_auto_sentence(
                "E-posta",
                "Yarın sabah saat onda Anka projesi toplantısı yapılacak.",
            )
            .unwrap();
        assert!(added.is_some());
        assert_eq!(store.auto_captured_count(), 1);

        // Exact duplicate -> ignored
        assert!(store
            .add_auto_sentence(
                "E-posta",
                "Yarın sabah saat onda Anka projesi toplantısı yapılacak.",
            )
            .unwrap()
            .is_none());

        // Clear only auto-captured notes -> manual note stays intact
        let removed = store.clear_auto_captured().unwrap();
        assert_eq!(removed, 1);
        assert_eq!(store.len(), 1);
        assert_eq!(store.auto_captured_count(), 0);
    }
}
