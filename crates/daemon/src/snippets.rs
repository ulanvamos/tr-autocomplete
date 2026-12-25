//! Text shortcuts: typing `;adres` offers the text saved under `adres`. Stored encrypted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use core_types::snippet::{SnippetMap, TRIGGER};
use core_types::tr_to_lowercase;
use tracing::warn;

use crate::secure_file::{self, Stored};

const MAX_KEY_CHARS: usize = 24;
const MAX_TEXT_CHARS: usize = 1000;
const MAX_SNIPPETS: usize = 200;

/// Encrypted shortcut store (`snippets.dat`).
#[derive(Debug)]
pub struct SnippetStore {
    path: PathBuf,
    shared: SnippetMap,
}

impl SnippetStore {
    /// Returns `%LOCALAPPDATA%\TrAutocomplete\snippets.dat`.
    #[must_use]
    pub fn default_path() -> PathBuf {
        crate::settings::app_data_dir().join("snippets.dat")
    }

    /// Opens the store. An unreadable file is kept aside and the store starts empty.
    #[must_use]
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let loaded = match secure_file::read(&path) {
            Ok(None) => Ok(BTreeMap::new()),
            Ok(Some(Stored::Encrypted(bytes) | Stored::Plain(bytes))) => {
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())
            }
            Err(e) => Err(e.to_string()),
        };
        let items = loaded.unwrap_or_else(|err| {
            warn!(error = %err, "Text shortcuts could not be loaded");
            let _ = secure_file::set_aside(&path);
            BTreeMap::new()
        });
        Self {
            path,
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
        let mut items = self.list();
        let existed = items.remove(key).is_some();
        if existed {
            self.replace(items)?;
        }
        Ok(existed)
    }

    /// Permanently deletes every shortcut, including the file.
    pub fn clear_all(&mut self) -> Result<(), String> {
        if let Ok(mut live) = self.shared.write() {
            live.clear();
        }
        secure_file::remove(&self.path).and(secure_file::remove_set_aside(&self.path))
    }

    /// Saves first, so what is offered while typing is always what is on disk.
    fn replace(&mut self, items: BTreeMap<String, String>) -> Result<(), String> {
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
}
