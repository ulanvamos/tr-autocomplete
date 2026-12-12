//! Local Personal Memory / Notes store (`personal_notes.json`).
//!
//! Stores user templates, project glossary notes, and frequently reused Turkish context locally
//! on disk. Designed as the direct document source for the upcoming Turkish Embedding RAG layer
//! (`Bilge-embedding-1B` / `turkish-e5-large`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::tr_to_lowercase;
use serde::{Deserialize, Serialize};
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

/// JSON-persisted local store for user personal memory notes.
#[derive(Debug)]
pub struct PersonalNotesStore {
    path: PathBuf,
    next_id: u64,
    notes: Vec<PersonalNote>,
}

impl PersonalNotesStore {
    /// Returns the default `%LOCALAPPDATA%\TrAutocomplete\personal_notes.json` path.
    #[must_use]
    pub fn default_path() -> PathBuf {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let mut path = PathBuf::from(local_app_data);
            path.push("TrAutocomplete");
            path.push("personal_notes.json");
            return path;
        }
        PathBuf::from("./artifacts/personal_notes.json")
    }

    /// Loads an existing notes file or initializes an empty store at `path`.
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(payload) = serde_json::from_str::<NotesFilePayload>(&raw) {
                let next_id = payload.next_id.max(
                    payload
                        .notes
                        .iter()
                        .map(|n| n.id.saturating_add(1))
                        .max()
                        .unwrap_or(1),
                );
                return Self {
                    path,
                    next_id,
                    notes: payload.notes,
                };
            }
        }
        Self {
            path,
            next_id: 1,
            notes: Vec::new(),
        }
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
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Not dizini oluşturulamadı: {e}"))?;
            }
        }
        let payload = NotesFilePayload {
            next_id: self.next_id,
            notes: self.notes.clone(),
        };
        let json = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("Notlar JSON olarak serileştirilemedi: {e}"))?;
        let tmp = self.path.with_extension("json.tmp");
        fs::write(&tmp, json).map_err(|e| format!("Geçici not dosyası yazılamadı: {e}"))?;
        fs::rename(&tmp, &self.path).map_err(|e| format!("Not dosyası güncellenemedi: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
