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

/// Why a file that exists gave no contents.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadError {
    /// It could not be opened, for example because another program holds it. It may be fine.
    Unreadable(String),
    /// It was read but cannot be decrypted.
    Damaged(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Unreadable(why) | Self::Damaged(why)) = self;
        f.write_str(why)
    }
}

impl From<ReadError> for String {
    fn from(err: ReadError) -> Self {
        err.to_string()
    }
}

/// Reads `path`, decrypting it when it carries the encryption marker. `Ok(None)` if missing.
pub fn read(path: &Path) -> Result<Option<Stored>, ReadError> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ReadError::Unreadable(format!("Dosya okunamadı: {e}"))),
    };
    match bytes.strip_prefix(MAGIC) {
        Some(cipher) => style_profile::unprotect(cipher)
            .map(|p| Some(Stored::Encrypted(p)))
            .map_err(|e| ReadError::Damaged(format!("Şifreli dosya çözülemedi: {e}"))),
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
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    // Renaming replaces an existing file, so every copy needs its own name.
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    fs::rename(
        path,
        path.with_extension(format!("{SET_ASIDE_TAG}{stamp}-{unique}")),
    )
}

/// Deletes every copy of `path` created by [`set_aside`]. A copy that cannot be deleted does not
/// stop the others; the first error is returned.
pub fn remove_set_aside(path: &Path) -> Result<(), String> {
    let (Some(dir), Some(stem)) = (path.parent(), path.file_stem()) else {
        return Ok(());
    };
    let prefix = format!("{}.{SET_ASIDE_TAG}", stem.to_string_lossy());
    let mut result = Ok(());
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            result = result.and(remove(&entry.path()));
        }
    }
    result
}

/// Deletes `path`, treating a missing file as success.
pub fn remove(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{} silinemedi: {e}", path.display())),
    }
}

fn api_key_path(service: &str) -> PathBuf {
    crate::settings::app_data_dir().join(format!("{service}_key.dat"))
}

/// Loads the saved API key of a cloud service, if any.
#[must_use]
pub fn load_api_key(service: &str) -> Option<String> {
    load_key_from(&api_key_path(service))
}

/// Returns `true` if a key file exists but holds no usable key (e.g. after a Windows password reset).
#[must_use]
pub fn api_key_unreadable(service: &str) -> bool {
    key_unreadable(&api_key_path(service))
}

/// Saves the API key of a cloud service encrypted; an empty key deletes the saved one.
pub fn save_api_key(service: &str, key: &str) -> Result<(), String> {
    save_key_to(&api_key_path(service), key)
}

fn key_unreadable(path: &Path) -> bool {
    read_key(path).is_err()
}

fn load_key_from(path: &Path) -> Option<String> {
    read_key(path).unwrap_or_else(|err| {
        warn!(error = %err, "Saved API key cannot be read; it has to be entered again");
        None
    })
}

/// Reads the key; `Ok(None)` only if none is saved. The key was never stored unencrypted, so a
/// plaintext file is damaged.
fn read_key(path: &Path) -> Result<Option<String>, String> {
    let bytes = match read(path)? {
        None => return Ok(None),
        Some(Stored::Encrypted(b)) => b,
        Some(Stored::Plain(_)) => return Err("Anahtar dosyası şifreli değil".to_string()),
    };
    match String::from_utf8(bytes) {
        Ok(key) if !key.trim().is_empty() => Ok(Some(key)),
        _ => Err("Anahtar dosyası bozuk".to_string()),
    }
}

fn save_key_to(path: &Path, key: &str) -> Result<(), String> {
    let key = key.trim();
    if key.is_empty() {
        return remove(path);
    }
    if key.len() > 512 || !key.bytes().all(|b| b.is_ascii_graphic()) {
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
    fn set_aside_copies_never_replace_each_other_and_are_all_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("n.dat");
        for i in 0..5 {
            fs::write(&p, [i]).unwrap();
            set_aside(&p).unwrap();
        }
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 5);

        // A directory cannot be deleted as a file; it sorts before the copies.
        fs::create_dir(dir.path().join("n.bozuk-0")).unwrap();
        assert!(remove_set_aside(&p).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn api_key_is_validated_saved_and_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("k.dat");
        assert!(save_key_to(&p, "bad\r\nHeader: x").is_err());
        save_key_to(&p, " test-key-123 ").unwrap();
        assert_eq!(load_key_from(&p).as_deref(), Some("test-key-123"));
        assert!(!key_unreadable(&p));

        fs::write(&p, b"TRFLOW-DPAPI-1\nbozuk").unwrap();
        assert_eq!(load_key_from(&p), None);
        assert!(key_unreadable(&p));
        fs::write(&p, b"plain-key").unwrap();
        assert_eq!(load_key_from(&p), None);
        assert!(key_unreadable(&p));

        save_key_to(&p, "").unwrap();
        assert!(!p.exists());
        assert!(!key_unreadable(&p));
    }
}
