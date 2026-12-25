//! Small DPAPI-encrypted files under `%LOCALAPPDATA%\TrAutocomplete`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::warn;

/// Marks files written by [`write_encrypted`] so older plaintext files are recognised.
const MAGIC: &[u8] = b"TRFLOW-DPAPI-1\n";

/// Contents of a file that may still be in the old plaintext format.
#[derive(Debug, PartialEq, Eq)]
pub enum Stored {
    Encrypted(Vec<u8>),
    Plain(Vec<u8>),
}

/// Reads `path`, decrypting it when it carries the encryption marker. `Ok(None)` if missing.
pub fn read(path: &Path) -> Result<Option<Stored>, String> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("Dosya okunamadı: {e}")),
    };
    match bytes.strip_prefix(MAGIC) {
        Some(cipher) => style_profile::unprotect(cipher)
            .map(|p| Some(Stored::Encrypted(p)))
            .map_err(|e| format!("Şifreli dosya çözülemedi: {e}")),
        None => Ok(Some(Stored::Plain(bytes))),
    }
}

/// Encrypts `plaintext` for the current Windows user and atomically replaces `path`.
pub fn write_encrypted(path: &Path, plaintext: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("Klasör oluşturulamadı: {e}"))?;
    }
    let cipher =
        style_profile::protect(plaintext).map_err(|e| format!("Veri şifrelenemedi: {e}"))?;
    let mut out = Vec::with_capacity(MAGIC.len() + cipher.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&cipher);
    let tmp = temp_path(path);
    let written = fs::write(&tmp, out)
        .map_err(|e| format!("Geçici dosya yazılamadı: {e}"))
        .and_then(|()| fs::rename(&tmp, path).map_err(|e| format!("Dosya güncellenemedi: {e}")));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

/// Returns a temp name next to `path` that no other target or concurrent write shares.
fn temp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    path.with_file_name(name)
}

const SET_ASIDE_TAG: &str = "bozuk-";

/// Moves an unreadable file out of the way so the next save cannot destroy it.
pub fn set_aside(path: &Path) -> std::io::Result<()> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    fs::rename(path, path.with_extension(format!("{SET_ASIDE_TAG}{stamp}")))
}

/// Deletes every copy of `path` created by [`set_aside`].
pub fn remove_set_aside(path: &Path) -> Result<(), String> {
    let (Some(dir), Some(stem)) = (path.parent(), path.file_stem()) else {
        return Ok(());
    };
    let prefix = format!("{}.{SET_ASIDE_TAG}", stem.to_string_lossy());
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            remove(&entry.path())?;
        }
    }
    Ok(())
}

/// Deletes `path`, treating a missing file as success.
pub fn remove(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{} silinemedi: {e}", path.display())),
    }
}

fn gemini_key_path() -> PathBuf {
    crate::settings::app_data_dir().join("gemini_key.dat")
}

/// Loads the saved Gemini API key, if any.
#[must_use]
pub fn load_gemini_key() -> Option<String> {
    load_key_from(&gemini_key_path())
}

/// Returns `true` if a key is saved but cannot be decrypted (e.g. the Windows password was reset).
#[must_use]
pub fn gemini_key_unreadable() -> bool {
    key_unreadable(&gemini_key_path())
}

/// Saves the Gemini API key encrypted; an empty key deletes the saved one.
pub fn save_gemini_key(key: &str) -> Result<(), String> {
    save_key_to(&gemini_key_path(), key)
}

fn key_unreadable(path: &Path) -> bool {
    read(path).is_err()
}

fn load_key_from(path: &Path) -> Option<String> {
    match read(path) {
        Ok(Some(Stored::Encrypted(b))) => {
            String::from_utf8(b).ok().filter(|k| !k.trim().is_empty())
        }
        Ok(_) => None,
        Err(err) => {
            warn!(error = %err, "Saved Gemini key cannot be read; it has to be entered again");
            None
        }
    }
}

fn save_key_to(path: &Path, key: &str) -> Result<(), String> {
    let key = key.trim();
    if key.is_empty() {
        return remove(path);
    }
    if key.len() > 256 || !key.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("API anahtarı geçersiz karakter içeriyor".to_string());
    }
    write_encrypted(path, key.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_roundtrip_hides_plaintext_and_detects_old_files() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.dat");
        assert_eq!(read(&p).unwrap(), None);
        write_encrypted(&p, "gizli cümle".as_bytes()).unwrap();
        let raw = fs::read(&p).unwrap();
        assert!(!raw.windows(5).any(|w| w == b"gizli"));
        assert_eq!(
            read(&p).unwrap(),
            Some(Stored::Encrypted("gizli cümle".as_bytes().to_vec()))
        );
        fs::write(&p, b"{}").unwrap();
        assert_eq!(read(&p).unwrap(), Some(Stored::Plain(b"{}".to_vec())));
    }

    #[test]
    fn same_stem_targets_and_repeated_writes_never_share_a_temp_file() {
        let a = temp_path(Path::new("dir/data.dat"));
        let b = temp_path(Path::new("dir/data.json"));
        assert_ne!(a, b);
        assert_ne!(a, temp_path(Path::new("dir/data.dat")));
        assert_eq!(a.parent(), Some(Path::new("dir")));

        let dir = tempfile::tempdir().unwrap();
        write_encrypted(&dir.path().join("data.dat"), b"x").unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn gemini_key_is_validated_saved_and_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("k.dat");
        assert!(save_key_to(&p, "bad\r\nHeader: x").is_err());
        save_key_to(&p, " test-key-123 ").unwrap();
        assert_eq!(load_key_from(&p).as_deref(), Some("test-key-123"));
        assert!(!key_unreadable(&p));

        fs::write(&p, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        assert_eq!(load_key_from(&p), None);
        assert!(key_unreadable(&p));

        save_key_to(&p, "").unwrap();
        assert!(!p.exists());
        assert!(!key_unreadable(&p));
    }
}
