//! Local Personal Memory / Notes store (`personal_notes.dat`, DPAPI-encrypted).
//!
//! Stores user templates, project glossary notes, and frequently reused Turkish context locally
//! on disk. Plaintext `personal_notes.json` files from v1.0 are encrypted on first open. Designed as the direct document source for the upcoming Turkish Embedding RAG layer
//! (`Bilge-embedding-1B` / `turkish-e5-large`).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use core_types::{is_sentence_mark, tr_to_lowercase};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::secure_file::{self, ReadError, Stored};
use style_profile::{
    is_sensitive_chunk, is_sensitive_or_pii, is_valid_luhn_card, is_valid_tr_iban, names_a_password,
};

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
    disk: DiskState,
}

/// What [`PersonalNotesStore::open`] found on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiskState {
    /// The notes in memory are all there are.
    Read,
    /// Nothing was read: no file yet, or a damaged one that was moved aside.
    Empty,
    /// The file is there but could not be opened. Saving would destroy what it holds.
    Blocked,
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
            let mut store = Self::from_payload(path, payload, DiskState::Read);
            let purged = store.purge_sensitive_auto_captured();
            if was_plain || purged > 0 {
                if let Err(err) = store.save() {
                    warn!(error = %err, "Could not rewrite existing notes file");
                }
            }
            return store;
        }

        let legacy = path.with_extension("json");
        if legacy != path && !path.exists() {
            if let Some((payload, _)) = load_payload(&legacy) {
                let mut store = Self::from_payload(path, payload, DiskState::Read);
                store.purge_sensitive_auto_captured();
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
        // A damaged file has been moved aside by now; one that is still there could not be opened.
        let disk = if path.exists() { DiskState::Blocked } else { DiskState::Empty };
        Self::from_payload(path, NotesFilePayload::default(), disk)
    }

    /// Drops the automatically captured sentences today's filter would not let in. Notes the user
    /// wrote stay as they are. Returns how many were dropped.
    fn purge_sensitive_auto_captured(&mut self) -> usize {
        let before = self.notes.len();
        self.notes
            .retain(|n| !n.auto_captured || !old_capture_is_sensitive(&n.content));
        before - self.notes.len()
    }

    /// The ids of all notes, or `None` when the file could not be read and there may be others.
    #[must_use]
    pub fn known_ids(&self) -> Option<Vec<u64>> {
        (self.disk == DiskState::Read).then(|| self.notes.iter().map(|n| n.id).collect())
    }

    fn from_payload(path: PathBuf, payload: NotesFilePayload, disk: DiskState) -> Self {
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
            disk,
        }
    }

    /// Permanently deletes every note, including the file on disk. If that one cannot be deleted, the
    /// notes stay visible: they would be back at the next start.
    pub fn clear_all(&mut self) -> Result<(), String> {
        // Try all of them even if one fails. Unreadable files that were set aside may still hold
        // personal text.
        let removed = secure_file::remove(&self.path);
        if removed.is_ok() {
            self.notes.clear();
            self.disk = DiskState::Read;
        }
        removed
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
        if let Err(err) = self.save() {
            self.notes.pop();
            return Err(err);
        }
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

        if sentence_contains_pii(&cleaned) {
            return Ok(None);
        }

        // Sentences captured by 1.5.0 have no closing mark.
        let plain = |text: &str| tr_to_lowercase(text.trim_end_matches(is_sentence_mark));
        let norm_new = plain(&cleaned);
        if self
            .notes
            .iter()
            .any(|n| plain(&n.content) == norm_new)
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
        let saved = self.notes.clone();
        self.notes.push(note.clone());

        // Enforce rolling cap on auto-captured notes without touching manual notes.
        let auto_count = self.auto_captured_count();
        let mut to_drop = auto_count.saturating_sub(MAX_AUTO_CAPTURED_NOTES);
        self.notes.retain(|n| {
            let drop = n.auto_captured && to_drop > 0;
            to_drop -= usize::from(drop);
            !drop
        });

        if let Err(err) = self.save() {
            self.notes = saved;
            return Err(err);
        }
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
        if self.disk == DiskState::Blocked {
            return Err("Not dosyası açılamadı, üzerine yazılmadı. TR Flow'u yeniden başlat.".to_string());
        }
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

/// `true` if a sentence holds an ID, a card, a password, an address or the like.
#[must_use]
pub fn sentence_contains_pii(sentence: &str) -> bool {
    is_valid_tr_iban(sentence)
        || is_valid_luhn_card(sentence)
        || names_a_password(sentence)
        || sentence.split_whitespace().any(is_sensitive_chunk)
}

/// [`sentence_contains_pii`] for a stored sentence. 1.5.0 cut the closing mark off, so a last word
/// that would be a password with it counts as one.
fn old_capture_is_sensitive(content: &str) -> bool {
    sentence_contains_pii(content)
        || (!content.ends_with(is_sentence_mark)
            && content
                .split_whitespace()
                .next_back()
                .is_some_and(|last| is_sensitive_or_pii(&format!("{last}!"))))
}

/// Loads a notes file; the flag is `true` when it was still plaintext. An unreadable file is
/// left alone; a damaged one is moved aside instead of being overwritten by the next save.
fn load_payload(path: &Path) -> Option<(NotesFilePayload, bool)> {
    let parsed = match secure_file::read(path) {
        Ok(None) => return None,
        Ok(Some(Stored::Encrypted(b))) => serde_json::from_slice(&b).map(|p| (p, false)),
        Ok(Some(Stored::Plain(b))) => serde_json::from_slice(&b).map(|p| (p, true)),
        Err(ReadError::Unreadable(err)) => {
            warn!(error = %err, "Notes file could not be read");
            return None;
        }
        Err(ReadError::Damaged(err)) => {
            warn!(error = %err, "Notes file could not be decrypted");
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
    fn notes_that_could_not_be_deleted_stay_visible() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        let mut store = PersonalNotesStore::open(&path);
        store.add("Başlık", "Genel", "Bu not duruyor.").unwrap();
        // A directory in place of the file makes the deletion fail.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(store.clear_all().is_err());
        assert_eq!(store.list()[0].content, "Bu not duruyor.");

        fs::remove_dir(&path).unwrap();
        store.clear_all().unwrap();
        assert!(store.is_empty());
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

    fn auto_note(id: u64, content: &str) -> PersonalNote {
        PersonalNote {
            id,
            title: "Otomatik · Sohbet".into(),
            category: "Sohbet".into(),
            content: content.into(),
            created_at_unix: id,
            auto_captured: true,
        }
    }

    #[test]
    fn sentences_with_secrets_in_any_spelling_are_not_captured() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = PersonalNotesStore::open(dir.path().join("notes.dat"));
        for bad in [
            "Yeni sistem için girişim artık Zumrut2026!",
            "Yeni sistem için girişim #Zumrut2026 olarak kaydedildi.",
            "Yeni sistem için girişim \"Zumrut2026!\" olarak kaydedildi.",
            "Yeni sisteme girmek için şifrem:Zumrut2026! yazman gerekiyor.",
            "Yeni sistemin şifresi artık zumrut2026 olarak değişti.",
            "Kimlik numarası 12345678901'in kaydı sisteme açıldı.",
            "Kimlik numaram 123 456 789 01 olarak sisteme girildi.",
            "Beni yarın (+905321234567) numarasından arayabilir misin?",
            "Paranı TR33 0006 1005 1978 6457 8413 26 hesabına yolladım.",
            "Yeni şirket alan adımız gizliportal.com olarak açıldı.",
            "Belgelere gizliportal.com, sonra da postadan bakarsın.",
        ] {
            assert!(store.add_auto_sentence("Sohbet", bad).unwrap().is_none(), "{bad}");
        }
        for good in [
            "Toplantı yarın saat 15.30'da 3.katta yapılacak.",
            "Bütçe planı 2026'nın ilk çeyreğinde onaylandı.",
            "Yeni sürüm Windows11 üzerinde sorunsuz çalışıyor.",
            "Şifremi unuttum, bana yeniden gönderir misin?",
        ] {
            assert!(store.add_auto_sentence("E-posta", good).unwrap().is_some(), "{good}");
        }
    }

    #[test]
    fn a_sentence_captured_by_an_older_version_is_not_captured_twice() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = PersonalNotesStore::open(dir.path().join("notes.dat"));
        store.notes.push(auto_note(1, "Yarın sabah ekip toplantısı yapılacak"));
        let again = store.add_auto_sentence("Sohbet", "Yarın sabah ekip toplantısı yapılacak.");
        assert_eq!(again.unwrap(), None);
    }

    #[test]
    fn opening_drops_old_captures_with_secrets_and_keeps_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        let mut own = auto_note(1, "Referans 12345678901'in notu");
        own.auto_captured = false;
        let payload = NotesFilePayload {
            next_id: 9,
            notes: vec![
                own,
                auto_note(2, "Kimlik numarası 12345678901'in kaydı açıldı"),
                auto_note(3, "Yeni sisteme girişim artık Zumrut2026"),
                auto_note(4, "Yarın sabah saat onda ekip toplantısı yapılacak"),
            ],
        };
        secure_file::write_encrypted(&path, &serde_json::to_vec(&payload).unwrap()).unwrap();

        for _ in 0..2 {
            let store = PersonalNotesStore::open(&path);
            assert_eq!(store.known_ids(), Some(vec![1, 4]));
        }
        let Some(Stored::Encrypted(raw)) = secure_file::read(&path).unwrap() else { panic!() };
        let raw = String::from_utf8(raw).unwrap();
        assert!(!raw.contains("Zumrut2026") && !raw.contains("Kimlik"));
    }

    #[cfg(windows)]
    #[test]
    fn a_locked_notes_file_is_never_written_over() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        PersonalNotesStore::open(&path).add("Not", "", "elle yazdığım not").unwrap();
        let lock = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let mut store = PersonalNotesStore::open(&path);
        assert_eq!(store.known_ids(), None);
        drop(lock);
        assert!(store.add("Yeni", "", "içerik").is_err());
        assert!(store.is_empty(), "a note that was not saved must not look saved");
        assert_eq!(PersonalNotesStore::open(&path).list()[0].content, "elle yazdığım not");
    }

    #[test]
    fn a_damaged_file_gives_no_reason_to_drop_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        fs::write(&path, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        assert_eq!(PersonalNotesStore::open(&path).known_ids(), None);
    }

    #[test]
    fn a_sentence_that_was_not_saved_is_not_kept_in_memory_either() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        let mut store = PersonalNotesStore::open(&path);
        for id in 0..MAX_AUTO_CAPTURED_NOTES as u64 {
            store.notes.push(auto_note(id, &format!("Eski cümle {id}")));
        }
        // A folder in place of the file makes saving fail.
        fs::create_dir(&path).unwrap();
        let before = store.list();
        let added = store.add_auto_sentence("Sohbet", "Yarın sabah ekip toplantısı yapılacak.");
        assert!(added.is_err());
        assert_eq!(store.list(), before);
    }

    #[cfg(windows)]
    #[test]
    fn only_a_damaged_file_is_moved_aside() {
        use std::os::windows::fs::OpenOptionsExt;
        const SHARE_DELETE: u32 = 4;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal_notes.dat");
        PersonalNotesStore::open(&path).add("Not", "", "elle yazdığım not").unwrap();
        // This lock forbids reading but would allow renaming.
        let lock = fs::OpenOptions::new().read(true).share_mode(SHARE_DELETE).open(&path).unwrap();
        assert!(PersonalNotesStore::open(&path).is_empty());
        drop(lock);
        assert_eq!(PersonalNotesStore::open(&path).list()[0].content, "elle yazdığım not");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
