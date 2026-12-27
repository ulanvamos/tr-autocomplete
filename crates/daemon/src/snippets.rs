//! Text shortcuts: typing `;adres` offers the text saved under `adres`. Stored encrypted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use core_types::snippet::{SnippetMap, TRIGGER};
use core_types::tr_to_lowercase;
use tracing::warn;

use crate::secure_file::{self, ReadError, Stored};

const MAX_KEY_CHARS: usize = 24;
const MAX_TEXT_CHARS: usize = 1000;
const MAX_SNIPPETS: usize = 200;

/// Encrypted shortcut store (`snippets.dat`).
#[derive(Debug)]
pub struct SnippetStore {
    path: PathBuf,
    shared: SnippetMap,
    /// The file is there but could not be opened. Saving would destroy what it holds.
    blocked: bool,
}

impl SnippetStore {
    /// Returns `%LOCALAPPDATA%\TrAutocomplete\snippets.dat`.
    #[must_use]
    pub fn default_path() -> PathBuf {
        crate::settings::app_data_dir().join("snippets.dat")
    }

    /// Opens the store. It starts empty if the file cannot be used: a damaged one is moved aside,
    /// one that cannot be opened stays and is not written over.
    #[must_use]
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let loaded = match secure_file::read(&path) {
            Ok(None) => Ok(BTreeMap::new()),
            Ok(Some(Stored::Encrypted(bytes) | Stored::Plain(bytes))) => {
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())
            }
            Err(ReadError::Damaged(e)) => Err(e),
            Err(ReadError::Unreadable(e)) => {
                warn!(error = %e, "Text shortcuts could not be opened");
                return Self { path, shared: SnippetMap::default(), blocked: true };
            }
        };
        let mut blocked = false;
        let items = loaded.unwrap_or_else(|err| {
            warn!(error = %err, "Text shortcuts could not be loaded");
            blocked = secure_file::set_aside(&path).is_err();
            BTreeMap::new()
        });
        Self {
            path,
            blocked,
            shared: Arc::new(RwLock::new(items)),
        }
    }

    /// Live view for the typing loop.
    #[must_use]
    pub fn shared(&self) -> SnippetMap {
        Arc::clone(&self.shared)
    }

    /// All shortcuts, sorted by name.
    #[must_use]
    pub fn list(&self) -> BTreeMap<String, String> {
        self.shared.read().map(|m| m.clone()).unwrap_or_default()
    }

    /// Adds or replaces a shortcut.
    pub fn set(&mut self, key: &str, text: &str) -> Result<(), String> {
        let key = clean_key(key)?;
        // A line break would send the message in most chat apps.
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            return Err("Kısayolun yazacağı metin boş olamaz".into());
        }
        if text.chars().count() > MAX_TEXT_CHARS {
            return Err(format!("Metin en fazla {MAX_TEXT_CHARS} karakter olabilir"));
        }
        let mut items = self.list();
        if items.len() >= MAX_SNIPPETS && !items.contains_key(&key) {
            return Err(format!("En fazla {MAX_SNIPPETS} kısayol eklenebilir"));
        }
        items.insert(key, text);
        self.replace(items)
    }

    /// Deletes a shortcut; returns whether it existed.
    pub fn remove(&mut self, key: &str) -> Result<bool, String> {
        self.check_writable()?;
        let mut items = self.list();
        let existed = items.remove(key).is_some();
        if existed {
            self.replace(items)?;
        }
        Ok(existed)
    }

    /// Permanently deletes every shortcut, including the file.
    pub fn clear_all(&mut self) -> Result<(), String> {
        let removed = secure_file::remove(&self.path);
        // What is still in the file would be back at the next start, so it stays visible.
        if removed.is_ok() {
            if let Ok(mut live) = self.shared.write() {
                live.clear();
            }
        }
        self.blocked &= removed.is_err();
        removed.and(secure_file::remove_set_aside(&self.path))
    }

    fn check_writable(&self) -> Result<(), String> {
        if self.blocked {
            return Err(
                "Kısayol dosyası açılamadı, üzerine yazılmadı. TR Flow'u yeniden başlat.".into()
            );
        }
        Ok(())
    }

    /// Saves first, so what is offered while typing is always what is on disk.
    fn replace(&mut self, items: BTreeMap<String, String>) -> Result<(), String> {
        self.check_writable()?;
        let json = serde_json::to_vec(&items).map_err(|e| format!("Kısayollar yazılamadı: {e}"))?;
        secure_file::write_encrypted(&self.path, &json)?;
        *self
            .shared
            .write()
            .map_err(|_| "Kısayol deposu kilitlenemedi".to_string())? = items;
        Ok(())
    }
}

fn clean_key(key: &str) -> Result<String, String> {
    let key = tr_to_lowercase(key.trim().trim_start_matches(TRIGGER));
    if key.is_empty() || key.chars().count() > MAX_KEY_CHARS || !key.chars().all(char::is_alphanumeric)
    {
        return Err(format!(
            "Kısayol adı boşluksuz olmalı, yalnızca harf ve rakam içermeli (en fazla {MAX_KEY_CHARS})"
        ));
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_validates_encrypts_and_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snippets.dat");
        let mut s = SnippetStore::open(&path);
        assert!(s.set("iki kelime", "x").is_err());
        assert!(s.set("bos", " \n ").is_err());
        s.set(";ADRES", "Bir\nİki").unwrap();
        assert_eq!(s.list()["adres"], "Bir İki");
        let raw = std::fs::read(&path).unwrap();
        assert!(!raw.windows(3).any(|w| w == b"Bir"));

        let mut again = SnippetStore::open(&path);
        assert_eq!(again.list(), s.list());
        assert!(again.remove("adres").unwrap());
        assert!(!again.remove("adres").unwrap());
        again.set("a1", "x").unwrap();
        again.clear_all().unwrap();
        assert!(!path.exists() && again.shared().read().unwrap().is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn a_locked_file_is_left_alone_and_changes_say_so() {
        use std::os::windows::fs::OpenOptionsExt;
        const SHARE_DELETE: u32 = 4;
        // The second kind of lock forbids reading but would allow renaming.
        for share in [0, SHARE_DELETE] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("snippets.dat");
            SnippetStore::open(&path).set("adres", "Cadde 12").unwrap();
            let lock =
                std::fs::OpenOptions::new().read(true).share_mode(share).open(&path).unwrap();
            let mut store = SnippetStore::open(&path);
            drop(lock);
            assert!(store.set("yeni", "x").is_err());
            assert!(store.remove("adres").is_err());
            assert!(store.list().is_empty(), "what was not saved is not offered");
            assert_eq!(SnippetStore::open(&path).list()["adres"], "Cadde 12");
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

            // Deleting everything is what the user asked for, and starts afresh.
            store.clear_all().unwrap();
            store.set("yeni", "x").unwrap();
            assert_eq!(SnippetStore::open(&path).list().len(), 1);
        }
    }

    #[test]
    fn shortcuts_that_could_not_be_deleted_stay_visible() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snippets.dat");
        let mut store = SnippetStore::open(&path);
        store.set("adres", "Cadde 12").unwrap();
        // A directory in place of the file makes the deletion fail.
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        assert!(store.clear_all().is_err());
        assert_eq!(store.list()["adres"], "Cadde 12");

        std::fs::remove_dir(&path).unwrap();
        store.clear_all().unwrap();
        assert!(store.list().is_empty());
    }

    #[test]
    fn a_damaged_file_is_kept_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snippets.dat");
        std::fs::write(&path, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        let mut store = SnippetStore::open(&path);
        store.set("yeni", "x").unwrap();
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.len() == 2 && names.iter().any(|n| n.contains("bozuk-")), "{names:?}");
    }
}
