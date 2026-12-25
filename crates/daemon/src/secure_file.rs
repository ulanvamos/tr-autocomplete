//! Small DPAPI-encrypted files under `%LOCALAPPDATA%\TrAutocomplete`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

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
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, out).map_err(|e| format!("Geçici dosya yazılamadı: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("Dosya güncellenemedi: {e}"))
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

/// Saves the Gemini API key encrypted; an empty key deletes the saved one.
pub fn save_gemini_key(key: &str) -> Result<(), String> {
    save_key_to(&gemini_key_path(), key)
}

fn load_key_from(path: &Path) -> Option<String> {
    match read(path) {
        Ok(Some(Stored::Encrypted(b))) => {
            String::from_utf8(b).ok().filter(|k| !k.trim().is_empty())
        }
        _ => None,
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
    fn gemini_key_is_validated_saved_and_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("k.dat");
        assert!(save_key_to(&p, "bad\r\nHeader: x").is_err());
        save_key_to(&p, " test-key-123 ").unwrap();
        assert_eq!(load_key_from(&p).as_deref(), Some("test-key-123"));
        save_key_to(&p, "").unwrap();
        assert!(!p.exists());
    }
}
