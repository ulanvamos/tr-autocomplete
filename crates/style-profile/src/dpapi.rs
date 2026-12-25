//! Local encryption: Windows DPAPI (`CryptProtectData` / `CryptUnprotectData`), and on macOS a key in
//! the keychain.
//!
//! Ensures user style profile blobs stored in `redb` are encrypted under the current
//! Windows user's DPAPI master key with `CRYPTPROTECT_UI_FORBIDDEN`, so zero plaintext
//! user vocabulary ever touches disk.

use core_types::CoreError;

/// Application-specific entropy binding DPAPI ciphertext to this style profile format.
const APP_ENTROPY: &[u8] = b"tr-autocomplete::style-profile::dpapi::v1";

#[cfg(windows)]
mod imp {
    use core_types::CoreError;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    use super::APP_ENTROPY;

    /// RAII guard guaranteeing `LocalFree` is invoked on buffers allocated by Windows DPAPI.
    struct LocalMemGuard(*mut u8);

    impl Drop for LocalMemGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `CryptProtectData` or `CryptUnprotectData`
                // and must be freed via `LocalFree` per Win32 DPAPI contract.
                unsafe {
                    let _ = LocalFree(HLOCAL(self.0.cast()));
                }
            }
        }
    }

    pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, CoreError> {
        let cb_data = u32::try_from(plaintext.len())
            .map_err(|_| CoreError::Storage("DPAPI plaintext exceeds u32::MAX bytes".into()))?;

        // Win32 `CryptProtectData` requires a non-null `pbData` pointer even when `cbData == 0`.
        let mut empty_sentinel: u8 = 0;
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: cb_data,
            pbData: if plaintext.is_empty() {
                &mut empty_sentinel
            } else {
                plaintext.as_ptr().cast_mut()
            },
        };

        let entropy_blob = CRYPT_INTEGER_BLOB {
            cbData: APP_ENTROPY.len() as u32,
            pbData: APP_ENTROPY.as_ptr().cast_mut(),
        };

        let mut out_blob = CRYPT_INTEGER_BLOB::default();

        // SAFETY: `in_blob` and `entropy_blob` reference valid slices for the duration of
        // the call; `out_blob` is stack-allocated and its `pbData` is freed by `LocalMemGuard`.
        unsafe {
            CryptProtectData(
                &in_blob,
                PCWSTR::null(),
                Some(&entropy_blob),
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        }
        .map_err(|e| CoreError::Storage(format!("DPAPI CryptProtectData failed: {e}")))?;

        let _guard = LocalMemGuard(out_blob.pbData);
        if out_blob.cbData == 0 || out_blob.pbData.is_null() {
            return Ok(Vec::new());
        }

        // SAFETY: DPAPI returned success with `out_blob.cbData` valid initialized bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
        };
        Ok(bytes)
    }

    pub fn unprotect(ciphertext: &[u8]) -> Result<Vec<u8>, CoreError> {
        if ciphertext.is_empty() {
            return Err(CoreError::Storage(
                "DPAPI CryptUnprotectData failed: empty ciphertext".into(),
            ));
        }

        let cb_data = u32::try_from(ciphertext.len())
            .map_err(|_| CoreError::Storage("DPAPI ciphertext exceeds u32::MAX bytes".into()))?;

        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: cb_data,
            pbData: ciphertext.as_ptr().cast_mut(),
        };

        let entropy_blob = CRYPT_INTEGER_BLOB {
            cbData: APP_ENTROPY.len() as u32,
            pbData: APP_ENTROPY.as_ptr().cast_mut(),
        };

        let mut out_blob = CRYPT_INTEGER_BLOB::default();

        // SAFETY: `in_blob` and `entropy_blob` reference valid slices for the duration of
        // the call; `out_blob` is stack-allocated and its `pbData` is freed by `LocalMemGuard`.
        unsafe {
            CryptUnprotectData(
                &in_blob,
                None,
                Some(&entropy_blob),
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        }
        .map_err(|e| CoreError::Storage(format!("DPAPI CryptUnprotectData failed: {e}")))?;

        let _guard = LocalMemGuard(out_blob.pbData);
        if out_blob.cbData == 0 || out_blob.pbData.is_null() {
            return Ok(Vec::new());
        }

        // SAFETY: DPAPI returned success with `out_blob.cbData` valid initialized bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
        };
        Ok(bytes)
    }
}

/// ChaCha20-Poly1305 with a random key that macOS keeps in the user's keychain.
#[cfg(target_os = "macos")]
mod imp {
    use std::sync::Mutex;

    use chacha20poly1305::aead::{Aead, AeadCore, KeyInit, OsRng, Payload};
    use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
    use core_types::CoreError;
    use security_framework::passwords::{get_generic_password, set_generic_password};

    use super::APP_ENTROPY;

    const SERVICE: &str = "TR Flow";
    const ACCOUNT: &str = "kisisel-veri-anahtari";
    const MAGIC: &[u8; 4] = b"TRK1";
    const NONCE_LEN: usize = 12;
    /// `errSecItemNotFound`. Any other failure must not lead to a new key: the old one may only be
    /// out of reach, and everything encrypted with it would be lost.
    const NOT_FOUND: i32 = -25300;

    fn failed(what: &str, err: impl std::fmt::Display) -> CoreError {
        CoreError::Storage(format!("{what}: {err}"))
    }

    fn load_key() -> Result<Key, CoreError> {
        // Tests of a debug build must not touch the keychain of the person who runs them.
        if cfg!(debug_assertions) && std::env::var_os("TRFLOW_USE_KEYCHAIN").is_none() {
            if std::env::var_os("TRFLOW_REFUSE_KEY").is_some() {
                return Err(failed("keychain", "refused"));
            }
            return Ok(*Key::from_slice(&[7; 32]));
        }
        match get_generic_password(SERVICE, ACCOUNT) {
            Ok(key) if key.len() == 32 => Ok(*Key::from_slice(&key)),
            Ok(_) => Err(failed("keychain", "the stored key has a wrong length")),
            Err(err) if err.code() == NOT_FOUND => {
                let key = ChaCha20Poly1305::generate_key(&mut OsRng);
                set_generic_password(SERVICE, ACCOUNT, &key).map_err(|e| failed("keychain", e))?;
                Ok(key)
            }
            Err(err) => Err(failed("keychain", err)),
        }
    }

    fn cipher() -> Result<ChaCha20Poly1305, CoreError> {
        static KEY: Mutex<Option<Result<Key, String>>> = Mutex::new(None);
        // Held while asking, so that two threads never create two keys. A refusal counts until the
        // next start: macOS would ask the user again for every file.
        let mut key = KEY.lock().unwrap_or_else(|e| e.into_inner());
        match key.get_or_insert_with(|| load_key().map_err(|e| e.to_string())) {
            Ok(key) => Ok(ChaCha20Poly1305::new(key)),
            Err(err) => Err(CoreError::Storage(err.clone())),
        }
    }

    pub fn key_unavailable() -> bool {
        cipher().is_err()
    }

    pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, CoreError> {
        let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
        let sealed = cipher()?
            .encrypt(&nonce, Payload { msg: plaintext, aad: APP_ENTROPY })
            .map_err(|e| failed("encryption", e))?;
        Ok([MAGIC.as_slice(), nonce.as_slice(), &sealed].concat())
    }

    pub fn unprotect(ciphertext: &[u8]) -> Result<Vec<u8>, CoreError> {
        let (nonce, sealed) = ciphertext
            .strip_prefix(MAGIC)
            .and_then(|rest| rest.split_at_checked(NONCE_LEN))
            .ok_or_else(|| failed("decryption", "not encrypted by TR Flow"))?;
        cipher()?
            .decrypt(Nonce::from_slice(nonce), Payload { msg: sealed, aad: APP_ENTROPY })
            .map_err(|e| failed("decryption", e))
    }
}

/// Whether nothing can be encrypted or decrypted until the next start, because the user or macOS has
/// refused the key. Files that cannot be read then are not damaged. Never the case on Windows.
#[must_use]
pub fn key_unavailable() -> bool {
    #[cfg(target_os = "macos")]
    return imp::key_unavailable();
    #[cfg(not(target_os = "macos"))]
    false
}

/// Encrypts `plaintext` so that only this user of this computer can read it.
pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, CoreError> {
    imp::protect(plaintext)
}

/// Decrypts what [`protect`] returned.
pub fn unprotect(ciphertext: &[u8]) -> Result<Vec<u8>, CoreError> {
    imp::unprotect(ciphertext)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpapi_roundtrip_encrypts_and_decrypts() {
        let plaintext = "İstanbul'da görüşürüz, teşekkürler!".as_bytes();
        let ciphertext = protect(plaintext).expect("protect should succeed");

        assert_ne!(ciphertext.as_slice(), plaintext);
        assert!(
            !ciphertext
                .windows(plaintext.len())
                .any(|w| w == plaintext),
            "ciphertext must not contain plaintext bytes"
        );

        let recovered = unprotect(&ciphertext).expect("unprotect should succeed");
        assert_eq!(recovered.as_slice(), plaintext);
    }

    #[test]
    fn dpapi_handles_empty_payload_and_rejects_corrupt_ciphertext() {
        let empty_ct = protect(b"").expect("protect empty should succeed");
        let empty_pt = unprotect(&empty_ct).expect("unprotect empty should succeed");
        assert!(empty_pt.is_empty());

        assert!(unprotect(b"").is_err());
        assert!(unprotect(b"not-a-valid-dpapi-blob").is_err());

        let mut changed = protect(b"metin").unwrap();
        *changed.last_mut().unwrap() ^= 1;
        assert!(unprotect(&changed).is_err());
    }
}
