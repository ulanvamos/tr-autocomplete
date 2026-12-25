//! CSR binary layout definitions for `tr_ngram.bin` and `tr_ascii_targets.bin`.

use core_types::AppCategory;
use serde::{Deserialize, Serialize};

use crate::error::ModelFormatError;

/// Standard bundle filenames inside a model directory.
pub const FILE_LEXICON_FST: &str = "tr_lexicon.fst";
pub const FILE_ASCII_FST: &str = "tr_ascii.fst";
pub const FILE_ASCII_TARGETS: &str = "tr_ascii_targets.bin";
pub const FILE_NGRAM_BIN: &str = "tr_ngram.bin";

/// Magic bytes for `tr_ngram.bin`.
pub const NGRAM_MAGIC: &[u8; 8] = b"TRNG0001";
/// Legacy v1 format version for `tr_ngram.bin`.
pub const NGRAM_VERSION_V1: u32 = 1;
/// Current format version for `tr_ngram.bin` (v2 adds Kneser-Ney continuation & backoff tables).
pub const NGRAM_VERSION: u32 = 2;
/// Size in bytes of the 8-byte-aligned `tr_ngram.bin` header.
pub const NGRAM_HEADER_SIZE: usize = 112;

/// Magic bytes for `tr_ascii_targets.bin`.
pub const ASCII_TARGETS_MAGIC: &[u8; 8] = b"TRAS0001";
/// Format version for `tr_ascii_targets.bin`.
pub const ASCII_TARGETS_VERSION: u32 = 1;
/// Size in bytes of the 8-byte-aligned `tr_ascii_targets.bin` header.
pub const ASCII_TARGETS_HEADER_SIZE: usize = 16;

/// Domain bitmask flags stored in N-gram and deasciifier entries.
pub const DOMAIN_GENERAL: u16 = 1;
pub const DOMAIN_CHAT: u16 = 2;
pub const DOMAIN_FORMAL: u16 = 4;
pub const DOMAIN_TECH: u16 = 8;
pub const DOMAIN_ALL: u16 = DOMAIN_GENERAL | DOMAIN_CHAT | DOMAIN_FORMAL | DOMAIN_TECH;

/// Maps an [`AppCategory`] to its corresponding `DOMAIN_*` bitflag.
#[inline]
pub const fn domain_flag_for(app: AppCategory) -> u16 {
    match app {
        AppCategory::General => DOMAIN_GENERAL,
        AppCategory::Chat => DOMAIN_CHAT,
        AppCategory::Email | AppCategory::Docs => DOMAIN_FORMAL,
        AppCategory::Tech => DOMAIN_TECH,
    }
}

/// Bigram transition entry (8 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BigramEntry {
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
}

/// Sorted trigram lookup key indexing into the trigram entries array (16 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TrigramKey {
    pub w1: u32,
    pub w2: u32,
    pub start: u32,
    pub end: u32,
}

/// Trigram transition entry (8 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TrigramEntry {
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
}

/// Sorted fourgram transition entry for binary search by `(w1, w2, w3)` (24 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FourgramEntry {
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<BigramEntry>() == 8);
const _: () = assert!(std::mem::align_of::<BigramEntry>() == 4);
const _: () = assert!(std::mem::size_of::<TrigramKey>() == 16);
const _: () = assert!(std::mem::align_of::<TrigramKey>() == 4);
const _: () = assert!(std::mem::size_of::<TrigramEntry>() == 8);
const _: () = assert!(std::mem::align_of::<TrigramEntry>() == 4);
const _: () = assert!(std::mem::size_of::<FourgramEntry>() == 24);
const _: () = assert!(std::mem::align_of::<FourgramEntry>() == 4);

/// Parsed header of `tr_ngram.bin` (all offsets are 8-byte aligned, little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramHeader {
    pub version: u32,
    pub vocab_size: u32,
    pub word_bytes_len: u64,
    pub bigram_count: u64,
    pub trigram_key_count: u64,
    pub trigram_entry_count: u64,
    pub fourgram_count: u64,
    pub word_offsets_off: u64,
    pub word_bytes_off: u64,
    pub bigram_offsets_off: u64,
    pub bigrams_off: u64,
    pub trigram_keys_off: u64,
    pub trigram_entries_off: u64,
    pub fourgrams_off: u64,
}

impl NgramHeader {
    pub fn to_le_bytes(&self) -> [u8; NGRAM_HEADER_SIZE] {
        let mut buf = [0u8; NGRAM_HEADER_SIZE];
        buf[0..8].copy_from_slice(NGRAM_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[16..24].copy_from_slice(&self.word_bytes_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.bigram_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.trigram_key_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.trigram_entry_count.to_le_bytes());
        buf[48..56].copy_from_slice(&self.fourgram_count.to_le_bytes());
        buf[56..64].copy_from_slice(&self.word_offsets_off.to_le_bytes());
        buf[64..72].copy_from_slice(&self.word_bytes_off.to_le_bytes());
        buf[72..80].copy_from_slice(&self.bigram_offsets_off.to_le_bytes());
        buf[80..88].copy_from_slice(&self.bigrams_off.to_le_bytes());
        buf[88..96].copy_from_slice(&self.trigram_keys_off.to_le_bytes());
        buf[96..104].copy_from_slice(&self.trigram_entries_off.to_le_bytes());
        buf[104..112].copy_from_slice(&self.fourgrams_off.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, ModelFormatError> {
        if bytes.len() < NGRAM_HEADER_SIZE {
            return Err(ModelFormatError::Corrupted(format!(
                "{FILE_NGRAM_BIN} shorter than header ({} < {NGRAM_HEADER_SIZE})",
                bytes.len()
            )));
        }
        if &bytes[0..8] != NGRAM_MAGIC {
            return Err(ModelFormatError::InvalidMagic {
                file: FILE_NGRAM_BIN,
            });
        }
        let version = read_u32_le(bytes, 8);
        if version != NGRAM_VERSION && version != NGRAM_VERSION_V1 {
            return Err(ModelFormatError::UnsupportedVersion {
                file: FILE_NGRAM_BIN,
                found: version,
                expected: NGRAM_VERSION,
            });
        }
        Ok(Self {
            version,
            vocab_size: read_u32_le(bytes, 12),
            word_bytes_len: read_u64_le(bytes, 16),
            bigram_count: read_u64_le(bytes, 24),
            trigram_key_count: read_u64_le(bytes, 32),
            trigram_entry_count: read_u64_le(bytes, 40),
            fourgram_count: read_u64_le(bytes, 48),
            word_offsets_off: read_u64_le(bytes, 56),
            word_bytes_off: read_u64_le(bytes, 64),
            bigram_offsets_off: read_u64_le(bytes, 72),
            bigrams_off: read_u64_le(bytes, 80),
            trigram_keys_off: read_u64_le(bytes, 88),
            trigram_entries_off: read_u64_le(bytes, 96),
            fourgrams_off: read_u64_le(bytes, 104),
        })
    }
}

/// Parsed header of `tr_ascii_targets.bin` (16 bytes, 8-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsciiTargetsHeader {
    pub version: u32,
    pub entry_count: u32,
}

impl AsciiTargetsHeader {
    pub fn to_le_bytes(&self) -> [u8; ASCII_TARGETS_HEADER_SIZE] {
        let mut buf = [0u8; ASCII_TARGETS_HEADER_SIZE];
        buf[0..8].copy_from_slice(ASCII_TARGETS_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.entry_count.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, ModelFormatError> {
        if bytes.len() < ASCII_TARGETS_HEADER_SIZE {
            return Err(ModelFormatError::Corrupted(format!(
                "{FILE_ASCII_TARGETS} shorter than header ({} < {ASCII_TARGETS_HEADER_SIZE})",
                bytes.len()
            )));
        }
        if &bytes[0..8] != ASCII_TARGETS_MAGIC {
            return Err(ModelFormatError::InvalidMagic {
                file: FILE_ASCII_TARGETS,
            });
        }
        let version = read_u32_le(bytes, 8);
        if version != ASCII_TARGETS_VERSION {
            return Err(ModelFormatError::UnsupportedVersion {
                file: FILE_ASCII_TARGETS,
                found: version,
                expected: ASCII_TARGETS_VERSION,
            });
        }
        Ok(Self {
            version,
            entry_count: read_u32_le(bytes, 12),
        })
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// Aligns `offset` up to the next multiple of 8 bytes.
#[inline]
pub const fn align8(offset: u64) -> u64 {
    (offset + 7) & !7
}

/// Minimum log-probability floor (`ln(1e-6)`) used by [`encode_prob_q16`] and [`decode_prob_q16`].
const MIN_PROB_LN: f64 = -13.815_510_557_964_274;
const MIN_PROB_LN_F32: f32 = -13.815_511;

/// Quantizes a probability `p` in `(0.0, 1.0]` log-linearly into `1..=65535` (`0` if `p <= 0.0`).
#[inline]
pub fn encode_prob_q16(prob: f64) -> u16 {
    if prob <= 0.0 {
        return 0;
    }
    let p = prob.clamp(1e-6, 1.0);
    let norm = ((p.ln() - MIN_PROB_LN) / (-MIN_PROB_LN)).clamp(0.0, 1.0);
    (norm * 65_534.0).round() as u16 + 1
}

/// Dequantizes a log-linear `q16` score (`1..=65535`) back into a linear probability in `[1e-6, 1.0]`.
#[inline]
pub fn decode_prob_q16(q: u16) -> f32 {
    use std::sync::OnceLock;
    static LUT: OnceLock<Box<[f32; 65_536]>> = OnceLock::new();
    let table = LUT.get_or_init(|| {
        let mut arr = Box::new([0.0f32; 65_536]);
        for i in 1..=65_535usize {
            let norm = ((i - 1) as f32) / 65_534.0;
            arr[i] = (MIN_PROB_LN_F32 * (1.0 - norm)).exp().clamp(1e-6, 1.0);
        }
        arr
    });
    table[q as usize]
}

/// Quantizes a Kneser-Ney backoff weight `gamma` in `[0.0, 1.0]` linearly into `0..=65535`.
#[inline]
pub fn encode_backoff_q16(gamma: f64) -> u16 {
    (gamma.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

/// Dequantizes a linear `q16` backoff weight (`0..=65535`) back into `[0.0, 1.0]`.
#[inline]
pub fn decode_backoff_q16(q: u16) -> f32 {
    (q as f32) / 65_535.0
}

/// Dequantizes a 10-bit `log2(1 + ppm)` lexicon score (`0..=1023`) back into a linear unigram
/// probability `ppm / 1_000_000.0` in `[0.0, 1.0]`.
#[inline]
pub fn decode_ppm_q10(q10: u16) -> f32 {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 1024]> = OnceLock::new();
    let table = LUT.get_or_init(|| {
        const MAX_LOG2: f32 = 19.931_57; // log2(1_000_001.0)
        let mut arr = [0.0f32; 1024];
        for (i, slot) in arr.iter_mut().enumerate().skip(1) {
            let log_val = (i as f32 / 1023.0) * MAX_LOG2;
            let ppm = (log_val.exp2() - 1.0).max(0.0);
            *slot = (ppm / 1_000_000.0).clamp(1e-7, 1.0);
        }
        arr
    });
    table[q10.min(1023) as usize]
}
