//! 64-bit packed FST lexicon metadata and ASCII deasciifier reference packing.

use core_types::AppCategory;
use serde::{Deserialize, Serialize};

/// Maximum representable 20-bit word identifier (`0..=1_048_575`).
pub const MAX_WORD_ID: u32 = (1 << 20) - 1;

/// Maximum representable 10-bit domain PPM score (`0..=1023`).
pub const MAX_PPM_SCORE: u16 = (1 << 10) - 1;

/// Maximum number of Turkish diacritic targets per ASCII-folded key.
pub const MAX_ASCII_TARGETS: u8 = 4;

/// Lexicon flag: word is a proper noun (e.g. `istanbul`, `ankara`).
pub const IS_PROPER_NOUN: u8 = 1;
/// Lexicon flag: word is a synthetic technical/Turkish inflected form (e.g. `docker'ı`).
pub const IS_TECH_SYNTHETIC: u8 = 2;
/// Lexicon flag: word contains a Turkish word-internal apostrophe (`'`).
pub const HAS_APOSTROPHE: u8 = 4;
/// Reserved lexicon flag bit.
pub const RESERVED: u8 = 8;

const WORD_ID_MASK: u64 = 0x000F_FFFF;
const PPM_MASK: u64 = 0x03FF;
const FLAGS_MASK: u64 = 0x0F;

const GENERAL_SHIFT: u32 = 20;
const CHAT_SHIFT: u32 = 30;
const FORMAL_SHIFT: u32 = 40;
const TECH_SHIFT: u32 = 50;
const FLAGS_SHIFT: u32 = 60;

/// 64-bit packed value stored inside `tr_lexicon.fst`.
///
/// Bit layout (LSB -> MSB):
/// - `[0..20]`  (20 bits): `word_id` (`0..=1_048_575`)
/// - `[20..30]` (10 bits): `general_ppm` (`0..=1023`)
/// - `[30..40]` (10 bits): `chat_ppm` (`0..=1023`)
/// - `[40..50]` (10 bits): `formal_ppm` (`0..=1023`)
/// - `[50..60]` (10 bits): `tech_ppm` (`0..=1023`)
/// - `[60..64]` ( 4 bits): `flags` (`IS_PROPER_NOUN=1 | IS_TECH_SYNTHETIC=2 | HAS_APOSTROPHE=4 | RESERVED=8`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct LexiconMeta {
    pub word_id: u32,
    pub general_ppm: u16,
    pub chat_ppm: u16,
    pub formal_ppm: u16,
    pub tech_ppm: u16,
    pub flags: u8,
}

impl LexiconMeta {
    /// Packs all fields into a single `u64`, clamping out-of-range values to their bit widths
    /// so overflow can never corrupt adjacent bitfields.
    #[inline]
    pub const fn pack(self) -> u64 {
        let wid = if self.word_id > MAX_WORD_ID {
            MAX_WORD_ID
        } else {
            self.word_id
        } as u64;
        let gen = if self.general_ppm > MAX_PPM_SCORE {
            MAX_PPM_SCORE
        } else {
            self.general_ppm
        } as u64;
        let chat = if self.chat_ppm > MAX_PPM_SCORE {
            MAX_PPM_SCORE
        } else {
            self.chat_ppm
        } as u64;
        let formal = if self.formal_ppm > MAX_PPM_SCORE {
            MAX_PPM_SCORE
        } else {
            self.formal_ppm
        } as u64;
        let tech = if self.tech_ppm > MAX_PPM_SCORE {
            MAX_PPM_SCORE
        } else {
            self.tech_ppm
        } as u64;
        let flags = (self.flags as u64) & FLAGS_MASK;

        wid | (gen << GENERAL_SHIFT)
            | (chat << CHAT_SHIFT)
            | (formal << FORMAL_SHIFT)
            | (tech << TECH_SHIFT)
            | (flags << FLAGS_SHIFT)
    }

    /// Unpacks a 64-bit FST value into [`LexiconMeta`].
    #[inline]
    pub const fn unpack(raw: u64) -> Self {
        Self {
            word_id: (raw & WORD_ID_MASK) as u32,
            general_ppm: ((raw >> GENERAL_SHIFT) & PPM_MASK) as u16,
            chat_ppm: ((raw >> CHAT_SHIFT) & PPM_MASK) as u16,
            formal_ppm: ((raw >> FORMAL_SHIFT) & PPM_MASK) as u16,
            tech_ppm: ((raw >> TECH_SHIFT) & PPM_MASK) as u16,
            flags: ((raw >> FLAGS_SHIFT) & FLAGS_MASK) as u8,
        }
    }

    /// Returns the domain-appropriate 10-bit PPM score for `app`.
    #[inline]
    pub const fn score_for(&self, app: AppCategory) -> u16 {
        match app {
            AppCategory::General => self.general_ppm,
            AppCategory::Chat => self.chat_ppm,
            AppCategory::Email | AppCategory::Docs => self.formal_ppm,
            AppCategory::Tech => self.tech_ppm,
        }
    }

    #[inline]
    pub const fn is_proper_noun(&self) -> bool {
        (self.flags & IS_PROPER_NOUN) != 0
    }

    #[inline]
    pub const fn is_tech_synthetic(&self) -> bool {
        (self.flags & IS_TECH_SYNTHETIC) != 0
    }

    #[inline]
    pub const fn has_apostrophe(&self) -> bool {
        (self.flags & HAS_APOSTROPHE) != 0
    }
}

/// Packs an entry index `offset` into `tr_ascii_targets.bin` and a target `count` (clamped to
/// `0..=4`) into a 64-bit FST value for `tr_ascii.fst`.
#[inline]
pub const fn pack_ascii_ref(offset: u32, count: u8) -> u64 {
    let clamped = if count > MAX_ASCII_TARGETS {
        MAX_ASCII_TARGETS
    } else {
        count
    };
    ((clamped as u64) << 32) | (offset as u64)
}

/// Unpacks `(offset, count)` from a 64-bit value stored in `tr_ascii.fst` (`count` clamped to `4`).
#[inline]
pub const fn unpack_ascii_ref(raw: u64) -> (u32, u8) {
    let offset = (raw & 0xFFFF_FFFF) as u32;
    let raw_count = ((raw >> 32) & 0xFF) as u8;
    let count = if raw_count > MAX_ASCII_TARGETS {
        MAX_ASCII_TARGETS
    } else {
        raw_count
    };
    (offset, count)
}

/// Single candidate target stored inside `tr_ascii_targets.bin` (8 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AsciiTargetEntry {
    pub word_id: u32,
    pub prior_q16: u16,
    pub domain_flags: u16,
}

const _: () = assert!(std::mem::size_of::<AsciiTargetEntry>() == 8);
const _: () = assert!(std::mem::align_of::<AsciiTargetEntry>() == 4);

/// Resolved deasciifier candidate returned by [`crate::ModelBundleReader::deasciify_candidates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeasciifyCandidate<'a> {
    pub word_id: u32,
    pub word: &'a str,
    pub prior_q16: u16,
    pub domain_flags: u16,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_meta_roundtrip_and_domain_scores() {
        let meta = LexiconMeta {
            word_id: 1_048_575,
            general_ppm: 900,
            chat_ppm: 1023,
            formal_ppm: 512,
            tech_ppm: 777,
            flags: IS_PROPER_NOUN | HAS_APOSTROPHE,
        };
        let packed = meta.pack();
        let unpacked = LexiconMeta::unpack(packed);
        assert_eq!(unpacked, meta);
        assert_eq!(unpacked.score_for(AppCategory::General), 900);
        assert_eq!(unpacked.score_for(AppCategory::Chat), 1023);
        assert_eq!(unpacked.score_for(AppCategory::Email), 512);
        assert_eq!(unpacked.score_for(AppCategory::Docs), 512);
        assert_eq!(unpacked.score_for(AppCategory::Tech), 777);
        assert!(unpacked.is_proper_noun());
        assert!(!unpacked.is_tech_synthetic());
        assert!(unpacked.has_apostrophe());
    }

    #[test]
    fn lexicon_meta_clamps_overflow_without_corrupting_neighbors() {
        let overflow = LexiconMeta {
            word_id: u32::MAX,
            general_ppm: u16::MAX,
            chat_ppm: 42,
            formal_ppm: 2048,
            tech_ppm: 7,
            flags: 0xFF,
        };
        let unpacked = LexiconMeta::unpack(overflow.pack());
        assert_eq!(unpacked.word_id, MAX_WORD_ID);
        assert_eq!(unpacked.general_ppm, MAX_PPM_SCORE);
        assert_eq!(unpacked.chat_ppm, 42);
        assert_eq!(unpacked.formal_ppm, MAX_PPM_SCORE);
        assert_eq!(unpacked.tech_ppm, 7);
        assert_eq!(unpacked.flags, 0x0F);
    }

    #[test]
    fn ascii_ref_pack_unpack_and_clamp() {
        assert_eq!(unpack_ascii_ref(pack_ascii_ref(123_456, 3)), (123_456, 3));
        assert_eq!(
            unpack_ascii_ref(pack_ascii_ref(u32::MAX, 99)),
            (u32::MAX, MAX_ASCII_TARGETS)
        );
        assert_eq!(unpack_ascii_ref(pack_ascii_ref(0, 0)), (0, 0));
    }
}
