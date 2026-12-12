//! Local encryption wrapper using Windows DPAPI (`CryptProtectData` / `CryptUnprotectData`).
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

/// Non-Windows fallback obfuscation layer (used only if compiled outside Windows;
/// Windows builds always use real Win32 DPAPI above).
#[cfg(not(windows))]
mod imp {
    use core_types::CoreError;

    use super::APP_ENTROPY;

    const FALLBACK_MAGIC: &[u8; 4] = b"NFB1";

    pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, CoreError> {
        let mut out = Vec::with_capacity(FALLBACK_MAGIC.len() + plaintext.len());
        out.extend_from_slice(FALLBACK_MAGIC);
        for (i, &b) in plaintext.iter().enumerate() {
            let mask = APP_ENTROPY[i % APP_ENTROPY.len()].wrapping_add((i as u8).wrapping_mul(31));
            out.push(b ^ mask);
        }
        Ok(out)
    }

    pub fn unprotect(ciphertext: &[u8]) -> Result<Vec<u8>, CoreError> {
        let payload = ciphertext.strip_prefix(FALLBACK_MAGIC).ok_or_else(|| {
            CoreError::Storage("non-windows fallback unprotect: invalid header".into())
        })?;
        let mut out = Vec::with_capacity(payload.len());
        for (i, &b) in payload.iter().enumerate() {
            let mask = APP_ENTROPY[i % APP_ENTROPY.len()].wrapping_add((i as u8).wrapping_mul(31));
            out.push(b ^ mask);
        }
        Ok(out)
    }
}

/// Encrypts `plaintext` using Windows DPAPI (`CryptProtectData` with `CRYPTPROTECT_UI_FORBIDDEN`).
pub fn protect(plaintext: &[u8]) -> Result<Vec<u8>, CoreError> {
    imp::protect(plaintext)
}

/// Decrypts `ciphertext` previously produced by [`protect`] using Windows DPAPI
/// (`CryptUnprotectData` with `CRYPTPROTECT_UI_FORBIDDEN`).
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
    }
}
