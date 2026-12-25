//! Zero-copy memory-mapped reader for `tr_lexicon.fst`, `tr_ascii.fst`,
//! `tr_ascii_targets.bin`, and CSR `tr_ngram.bin`.

use std::cmp::Reverse;
use std::fs::File;
use std::path::Path;

use core_types::AppCategory;
use fst::{IntoStreamer, Map, Streamer};
use memmap2::Mmap;

use crate::error::ModelFormatError;
use crate::lexicon::{unpack_ascii_ref, AsciiTargetEntry, DeasciifyCandidate, LexiconMeta};
use crate::ngram::{
    align8, decode_backoff_q16, decode_prob_q16, AsciiTargetsHeader, BigramEntry, FourgramEntry,
    NgramHeader, TrigramEntry, TrigramKey, ASCII_TARGETS_HEADER_SIZE, FILE_ASCII_FST,
    FILE_ASCII_TARGETS, FILE_LEXICON_FST, FILE_NGRAM_BIN, NGRAM_VERSION,
};

#[derive(Debug, Clone, Copy)]
struct Section {
    offset: usize,
    count: usize,
}

/// Zero-copy, memory-mapped model bundle reader with upfront structural & alignment validation.
pub struct ModelBundleReader {
    lexicon: Map<Mmap>,
    ascii: Map<Mmap>,
    ascii_targets_mmap: Mmap,
    ascii_targets_sec: Section,
    ngram_mmap: Mmap,
    ngram_version: u32,
    vocab_size: usize,
    word_offsets_sec: Section,
    word_bytes_sec: Section,
    bigram_offsets_sec: Section,
    bigrams_sec: Section,
    trigram_keys_sec: Section,
    trigram_entries_sec: Section,
    fourgrams_sec: Section,
    unigram_kn_sec: Section,
    bigram_backoff_sec: Section,
    trigram_backoff_sec: Section,
}

impl ModelBundleReader {
    /// Opens and validates all 4 files in a model bundle directory via read-only `mmap`.
    pub fn open(dir: &Path) -> Result<Self, ModelFormatError> {
        if !cfg!(target_endian = "little") {
            return Err(ModelFormatError::UnsupportedEndian);
        }

        let lexicon_mmap = map_readonly(&dir.join(FILE_LEXICON_FST))?;
        let lexicon = Map::new(lexicon_mmap)?;

        let ascii_mmap = map_readonly(&dir.join(FILE_ASCII_FST))?;
        let ascii = Map::new(ascii_mmap)?;

        let ascii_targets_mmap = map_readonly(&dir.join(FILE_ASCII_TARGETS))?;
        let ascii_header = AsciiTargetsHeader::from_le_bytes(&ascii_targets_mmap)?;
        let ascii_targets_sec = validate_typed_section::<AsciiTargetEntry>(
            &ascii_targets_mmap,
            ASCII_TARGETS_HEADER_SIZE as u64,
            ascii_header.entry_count as u64,
            "ascii_targets",
        )?;

        let ngram_mmap = map_readonly(&dir.join(FILE_NGRAM_BIN))?;
        let header = NgramHeader::from_le_bytes(&ngram_mmap)?;
        let vocab_size = header.vocab_size as usize;
        let vocab_plus_one = (vocab_size as u64)
            .checked_add(1)
            .ok_or_else(|| ModelFormatError::Corrupted("vocab_size overflow".into()))?;

        let word_offsets_sec = validate_typed_section::<u32>(
            &ngram_mmap,
            header.word_offsets_off,
            vocab_plus_one,
            "word_offsets",
        )?;
        let word_bytes_sec = validate_byte_section(
            &ngram_mmap,
            header.word_bytes_off,
            header.word_bytes_len,
            "word_bytes",
        )?;
        let bigram_offsets_sec = validate_typed_section::<u32>(
            &ngram_mmap,
            header.bigram_offsets_off,
            vocab_plus_one,
            "bigram_offsets",
        )?;
        let bigrams_sec = validate_typed_section::<BigramEntry>(
            &ngram_mmap,
            header.bigrams_off,
            header.bigram_count,
            "bigrams",
        )?;
        let trigram_keys_sec = validate_typed_section::<TrigramKey>(
            &ngram_mmap,
            header.trigram_keys_off,
            header.trigram_key_count,
            "trigram_keys",
        )?;
        let trigram_entries_sec = validate_typed_section::<TrigramEntry>(
            &ngram_mmap,
            header.trigram_entries_off,
            header.trigram_entry_count,
            "trigram_entries",
        )?;
        let fourgrams_sec = validate_typed_section::<FourgramEntry>(
            &ngram_mmap,
            header.fourgrams_off,
            header.fourgram_count,
            "fourgrams",
        )?;

        let (unigram_kn_sec, bigram_backoff_sec, trigram_backoff_sec) =
            if header.version >= NGRAM_VERSION {
                let fg_end = header.fourgrams_off
                    + header.fourgram_count * (std::mem::size_of::<FourgramEntry>() as u64);
                let uni_kn_off = align8(fg_end);
                let uni_sec = validate_typed_section::<u16>(
                    &ngram_mmap,
                    uni_kn_off,
                    header.vocab_size as u64,
                    "unigram_kn",
                )?;
                let bi_bo_off = align8(uni_kn_off + (header.vocab_size as u64) * 2);
                let bi_bo_sec = validate_typed_section::<u16>(
                    &ngram_mmap,
                    bi_bo_off,
                    header.vocab_size as u64,
                    "bigram_backoff",
                )?;
                let tri_bo_off = align8(bi_bo_off + (header.vocab_size as u64) * 2);
                let tri_bo_sec = validate_typed_section::<u16>(
                    &ngram_mmap,
                    tri_bo_off,
                    header.trigram_key_count,
                    "trigram_backoff",
                )?;
                (uni_sec, bi_bo_sec, tri_bo_sec)
            } else {
                let empty = Section {
                    offset: 0,
                    count: 0,
                };
                (empty, empty, empty)
            };

        let reader = Self {
            lexicon,
            ascii,
            ascii_targets_mmap,
            ascii_targets_sec,
            ngram_mmap,
            ngram_version: header.version,
            vocab_size,
            word_offsets_sec,
            word_bytes_sec,
            bigram_offsets_sec,
            bigrams_sec,
            trigram_keys_sec,
            trigram_entries_sec,
            fourgrams_sec,
            unigram_kn_sec,
            bigram_backoff_sec,
            trigram_backoff_sec,
        };

        reader.validate_invariants()?;
        Ok(reader)
    }

    /// Format version of `tr_ngram.bin` (`1` for legacy Stupid Backoff, `2` for Kneser-Ney).
    #[inline]
    pub fn ngram_version(&self) -> u32 {
        self.ngram_version
    }

    /// Number of words in the vocabulary (`0..vocab_size()`).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// O(1) zero-copy lookup of a word string by `word_id`.
    #[inline]
    pub fn word(&self, word_id: u32) -> Option<&str> {
        let idx = word_id as usize;
        if idx >= self.vocab_size {
            return None;
        }
        let offsets = self.word_offsets();
        let start = offsets[idx] as usize;
        let end = offsets[idx + 1] as usize;
        let bytes = &self.ngram_mmap
            [self.word_bytes_sec.offset + start..self.word_bytes_sec.offset + end];
        // SAFETY: `validate_invariants()` validated the entire `word_bytes` section as valid UTF-8
        // and verified every `word_offsets` entry lies on a valid UTF-8 char boundary at open time.
        unsafe { Some(std::str::from_utf8_unchecked(bytes)) }
    }

    /// Exact lookup in `tr_lexicon.fst` returning unpacked 64-bit [`LexiconMeta`].
    #[inline]
    pub fn lookup_lexicon(&self, word_lower_nfc: &str) -> Option<LexiconMeta> {
        self.lexicon
            .get(word_lower_nfc.as_bytes())
            .map(LexiconMeta::unpack)
    }

    /// Streams lexicon entries matching `prefix_lower_nfc` in lexicographical order, invoking
    /// `callback(word, meta)` for up to `max_visit` matches (stopping early if `callback` returns
    /// `false`).
    pub fn for_each_prefix<F>(&self, prefix_lower_nfc: &str, max_visit: usize, mut callback: F)
    where
        F: FnMut(&str, LexiconMeta) -> bool,
    {
        if max_visit == 0 {
            return;
        }
        let prefix_bytes = prefix_lower_nfc.as_bytes();
        let mut stream = self.lexicon.range().ge(prefix_bytes).into_stream();
        let mut visited = 0usize;

        while let Some((k, v)) = stream.next() {
            if !k.starts_with(prefix_bytes) {
                break;
            }
            if let Ok(word) = std::str::from_utf8(k) {
                visited += 1;
                if !callback(word, LexiconMeta::unpack(v)) || visited >= max_visit {
                    break;
                }
            }
        }
    }

    /// Prefix search over `tr_lexicon.fst` returning up to `limit` matches in lexicographical order.
    pub fn prefix_search(&self, prefix_lower_nfc: &str, limit: usize) -> Vec<(String, LexiconMeta)> {
        let mut results = Vec::with_capacity(limit.min(64));
        self.for_each_prefix(prefix_lower_nfc, limit, |word, meta| {
            results.push((word.to_owned(), meta));
            results.len() < limit
        });
        results
    }

    /// Prefix search scanning up to `max_scan` lexicon matches and returning the top `limit`
    /// ranked by `meta.score_for(app)` descending (ties broken by `general_ppm` then lexicographically).
    pub fn prefix_search_top_k(
        &self,
        prefix_lower_nfc: &str,
        app: AppCategory,
        limit: usize,
        max_scan: usize,
    ) -> Vec<(String, LexiconMeta)> {
        if limit == 0 || max_scan == 0 {
            return Vec::new();
        }
        // Keep only the top `limit` Copy entries in a min-heap (zero String allocs during scan!).
        // FST keys arrive in strict UTF-8 lexicographical order, so `seq` preserves exact tie order.
        #[derive(Clone, Copy, Eq, PartialEq)]
        struct HeapItem {
            score: u16,
            general_ppm: u16,
            seq: u32,
            meta: LexiconMeta,
        }
        impl Ord for HeapItem {
            #[inline]
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                // Min-heap root is the WORST candidate so it can be evicted in O(log k).
                (other.score, other.general_ppm, self.seq).cmp(&(
                    self.score,
                    self.general_ppm,
                    other.seq,
                ))
            }
        }
        impl PartialOrd for HeapItem {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        let prefix_bytes = prefix_lower_nfc.as_bytes();
        let mut stream = self.lexicon.range().ge(prefix_bytes).into_stream();
        let mut heap: std::collections::BinaryHeap<HeapItem> =
            std::collections::BinaryHeap::with_capacity(limit.min(64) + 1);
        let mut visited = 0u32;

        while let Some((k, v)) = stream.next() {
            if !k.starts_with(prefix_bytes) {
                break;
            }
            let meta = LexiconMeta::unpack(v);
            let item = HeapItem {
                score: meta.score_for(app),
                general_ppm: meta.general_ppm,
                seq: visited,
                meta,
            };
            visited += 1;
            if heap.len() < limit {
                heap.push(item);
            } else if let Some(mut worst) = heap.peek_mut() {
                // `item < *worst` means `item` is BETTER than the current worst entry in the min-heap.
                if item < *worst {
                    *worst = item;
                }
            }
            if visited as usize >= max_scan {
                break;
            }
        }

        let mut winners: Vec<HeapItem> = heap.into_vec();
        winners.sort_unstable_by(|a, b| {
            (Reverse(a.score), Reverse(a.general_ppm), a.seq).cmp(&(
                Reverse(b.score),
                Reverse(b.general_ppm),
                b.seq,
            ))
        });
        winners
            .into_iter()
            .filter_map(|w| self.word(w.meta.word_id).map(|s| (s.to_owned(), w.meta)))
            .collect()
    }

    /// O(1) zero-copy bigram slice for preceding word `w1`.
    #[inline]
    pub fn bigrams(&self, w1: u32) -> &[BigramEntry] {
        let idx = w1 as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let offsets = self.bigram_offsets();
        let start = offsets[idx] as usize;
        let end = offsets[idx + 1] as usize;
        &self.all_bigrams()[start..end]
    }

    /// O(1) Kneser-Ney unigram continuation probability `P_KN1(word_id)` in `[0.0, 1.0]`.
    #[inline]
    pub fn unigram_kn_prob(&self, word_id: u32) -> f32 {
        let idx = word_id as usize;
        let table = self.all_unigram_kn();
        if idx < table.len() {
            decode_prob_q16(table[idx])
        } else {
            1.0 / (self.vocab_size.max(1) as f32)
        }
    }

    /// O(1) Kneser-Ney bigram backoff weight `gamma_2(w1)` in `[0.0, 1.0]`.
    #[inline]
    pub fn bigram_backoff(&self, w1: u32) -> f32 {
        let idx = w1 as usize;
        let table = self.all_bigram_backoff();
        if idx < table.len() {
            decode_backoff_q16(table[idx])
        } else {
            0.40
        }
    }

    /// O(log N) binary search zero-copy trigram slice for `(w1, w2)`.
    #[inline]
    pub fn trigrams(&self, w1: u32, w2: u32) -> &[TrigramEntry] {
        self.trigrams_with_backoff(w1, w2).0
    }

    /// O(log N) binary search returning both the zero-copy trigram slice for `(w1, w2)`
    /// and its Kneser-Ney backoff weight `gamma_3(w1, w2)` in `[0.0, 1.0]`.
    #[inline]
    pub fn trigrams_with_backoff(&self, w1: u32, w2: u32) -> (&[TrigramEntry], f32) {
        let keys = self.all_trigram_keys();
        match keys.binary_search_by_key(&(w1, w2), |k| (k.w1, k.w2)) {
            Ok(pos) => {
                let key = keys[pos];
                let slice = &self.all_trigram_entries()[key.start as usize..key.end as usize];
                let bo_table = self.all_trigram_backoff();
                let gamma = if pos < bo_table.len() {
                    decode_backoff_q16(bo_table[pos])
                } else {
                    0.38
                };
                (slice, gamma)
            }
            Err(_) => (&[], 1.0),
        }
    }

    /// O(log N) binary search zero-copy fourgram slice for `(w1, w2, w3)`.
    #[inline]
    pub fn fourgrams(&self, w1: u32, w2: u32, w3: u32) -> &[FourgramEntry] {
        self.fourgrams_with_backoff(w1, w2, w3).0
    }

    /// O(log N) binary search returning both the zero-copy fourgram slice for `(w1, w2, w3)`
    /// and its Kneser-Ney backoff weight `gamma_4(w1, w2, w3)` in `[0.0, 1.0]`.
    #[inline]
    pub fn fourgrams_with_backoff(&self, w1: u32, w2: u32, w3: u32) -> (&[FourgramEntry], f32) {
        let entries = self.all_fourgrams();
        let target = (w1, w2, w3);
        let start = entries.partition_point(|e| (e.w1, e.w2, e.w3) < target);
        if start >= entries.len() {
            return (&[], 1.0);
        }
        let first = &entries[start];
        if (first.w1, first.w2, first.w3) != target {
            return (&[], 1.0);
        }
        let tail = &entries[start..];
        // Fourgram runs are typically 1..16 elements; check linearly before binary-searching.
        let mut count = 1usize;
        while count < tail.len() && count < 16 {
            let e = &tail[count];
            if (e.w1, e.w2, e.w3) != target {
                break;
            }
            count += 1;
        }
        if count == 16 && count < tail.len() {
            count += tail[count..].partition_point(|e| (e.w1, e.w2, e.w3) == target);
        }
        let slice = &tail[..count];
        let gamma = if (first._pad & 0xFFFF) != 0 {
            decode_backoff_q16((first._pad & 0xFFFF) as u16)
        } else {
            0.35
        };
        (slice, gamma)
    }

    /// Resolves raw deasciifier target entries directly from a packed FST value (`(offset, count)`).
    #[inline]
    pub fn deasciify_raw_from_ref(&self, raw_ref: u64) -> &[AsciiTargetEntry] {
        let (offset, count) = unpack_ascii_ref(raw_ref);
        let start = offset as usize;
        let end = start.saturating_add(count as usize);
        let all = self.all_ascii_targets();
        if end <= all.len() {
            &all[start..end]
        } else {
            &[]
        }
    }

    /// Looks up raw deasciifier target entries for an ASCII-folded lowercase word.
    #[inline]
    pub fn deasciify_raw(&self, ascii_lower: &str) -> &[AsciiTargetEntry] {
        let Some(raw_ref) = self.ascii.get(ascii_lower.as_bytes()) else {
            return &[];
        };
        self.deasciify_raw_from_ref(raw_ref)
    }

    /// Zero-allocation iterator over resolved Turkish diacritic candidates.
    #[inline]
    pub fn deasciify_candidates_iter(
        &self,
        ascii_lower: &str,
    ) -> impl Iterator<Item = DeasciifyCandidate<'_>> {
        self.deasciify_raw(ascii_lower).iter().filter_map(|e| {
            self.word(e.word_id).map(|word| DeasciifyCandidate {
                word_id: e.word_id,
                word,
                prior_q16: e.prior_q16,
                domain_flags: e.domain_flags,
            })
        })
    }

    /// Zero-allocation helper returning the highest-prior deasciifier candidate (if any).
    #[inline]
    pub fn deasciify_first(&self, ascii_lower: &str) -> Option<DeasciifyCandidate<'_>> {
        self.deasciify_candidates_iter(ascii_lower).next()
    }

    /// Looks up resolved Turkish diacritic candidates for an ASCII-folded lowercase word.
    pub fn deasciify_candidates(&self, ascii_lower: &str) -> Vec<DeasciifyCandidate<'_>> {
        self.deasciify_raw(ascii_lower)
            .iter()
            .filter_map(|entry| {
                let word = self.word(entry.word_id)?;
                Some(DeasciifyCandidate {
                    word_id: entry.word_id,
                    word,
                    prior_q16: entry.prior_q16,
                    domain_flags: entry.domain_flags,
                })
            })
            .collect()
    }

    /// Direct read-only access to the underlying lexicon FST.
    #[inline]
    pub fn lexicon_fst(&self) -> &Map<Mmap> {
        &self.lexicon
    }

    /// Direct read-only access to the underlying ASCII deasciifier FST.
    #[inline]
    pub fn ascii_fst(&self) -> &Map<Mmap> {
        &self.ascii
    }

    #[inline]
    fn word_offsets(&self) -> &[u32] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.word_offsets_sec) }
    }

    #[inline]
    fn bigram_offsets(&self) -> &[u32] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.bigram_offsets_sec) }
    }

    #[inline]
    fn all_bigrams(&self) -> &[BigramEntry] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.bigrams_sec) }
    }

    #[inline]
    fn all_trigram_keys(&self) -> &[TrigramKey] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.trigram_keys_sec) }
    }

    #[inline]
    fn all_trigram_entries(&self) -> &[TrigramEntry] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.trigram_entries_sec) }
    }

    #[inline]
    fn all_fourgrams(&self) -> &[FourgramEntry] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.fourgrams_sec) }
    }

    #[inline]
    fn all_unigram_kn(&self) -> &[u16] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.unigram_kn_sec) }
    }

    #[inline]
    fn all_bigram_backoff(&self) -> &[u16] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.bigram_backoff_sec) }
    }

    #[inline]
    fn all_trigram_backoff(&self) -> &[u16] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ngram_mmap, self.trigram_backoff_sec) }
    }

    #[inline]
    fn all_ascii_targets(&self) -> &[AsciiTargetEntry] {
        // SAFETY: Alignment, bounds, and endianness verified in `open()`.
        unsafe { cast_section(&self.ascii_targets_mmap, self.ascii_targets_sec) }
    }

    fn validate_invariants(&self) -> Result<(), ModelFormatError> {
        // 1. Validate word_bytes UTF-8 and monotonic word_offsets on char boundaries
        let word_bytes = &self.ngram_mmap
            [self.word_bytes_sec.offset..self.word_bytes_sec.offset + self.word_bytes_sec.count];
        let word_str = std::str::from_utf8(word_bytes)
            .map_err(|e| ModelFormatError::Corrupted(format!("word_bytes not UTF-8: {e}")))?;

        let word_offsets = self.word_offsets();
        if word_offsets[0] != 0 || (word_offsets[self.vocab_size] as usize) != word_bytes.len() {
            return Err(ModelFormatError::Corrupted(
                "word_offsets endpoints do not match word_bytes length".into(),
            ));
        }
        let mut prev = 0u32;
        for &off in word_offsets {
            if off < prev || !word_str.is_char_boundary(off as usize) {
                return Err(ModelFormatError::Corrupted(
                    "word_offsets non-monotonic or not on UTF-8 char boundary".into(),
                ));
            }
            prev = off;
        }

        // 2. Validate bigram_offsets monotonic and bounded by bigrams.len()
        let bigram_offsets = self.bigram_offsets();
        let bigrams_len = self.bigrams_sec.count;
        if bigram_offsets[0] != 0 || (bigram_offsets[self.vocab_size] as usize) != bigrams_len {
            return Err(ModelFormatError::Corrupted(
                "bigram_offsets endpoints do not match bigram_count".into(),
            ));
        }
        let mut prev_bi = 0u32;
        for &off in bigram_offsets {
            if off < prev_bi {
                return Err(ModelFormatError::Corrupted(
                    "bigram_offsets non-monotonic".into(),
                ));
            }
            prev_bi = off;
        }

        // 3. Validate trigram_keys sorted strictly by (w1, w2) and slice bounds
        let tri_keys = self.all_trigram_keys();
        let tri_entries_len = self.trigram_entries_sec.count;
        let mut prev_key: Option<(u32, u32)> = None;
        for k in tri_keys {
            let cur = (k.w1, k.w2);
            if let Some(p) = prev_key {
                if cur <= p {
                    return Err(ModelFormatError::Corrupted(
                        "trigram_keys not strictly sorted by (w1, w2)".into(),
                    ));
                }
            }
            if k.start > k.end || (k.end as usize) > tri_entries_len {
                return Err(ModelFormatError::Corrupted(
                    "trigram_key range out of bounds".into(),
                ));
            }
            prev_key = Some(cur);
        }

        // 4. Validate fourgrams sorted non-decreasing by (w1, w2, w3)
        let fourgrams = self.all_fourgrams();
        let mut prev_fg: Option<(u32, u32, u32)> = None;
        for f in fourgrams {
            let cur = (f.w1, f.w2, f.w3);
            if let Some(p) = prev_fg {
                if cur < p {
                    return Err(ModelFormatError::Corrupted(
                        "fourgrams not sorted by (w1, w2, w3)".into(),
                    ));
                }
            }
            prev_fg = Some(cur);
        }

        Ok(())
    }
}

fn map_readonly(path: &Path) -> Result<Mmap, ModelFormatError> {
    let file = File::open(path)?;
    // SAFETY: Model bundle files are opened read-only and treated as immutable binary snapshots.
    let mmap = unsafe { Mmap::map(&file)? };
    Ok(mmap)
}

fn validate_byte_section(
    mmap: &Mmap,
    offset: u64,
    len: u64,
    name: &'static str,
) -> Result<Section, ModelFormatError> {
    if !offset.is_multiple_of(8) {
        return Err(ModelFormatError::Unaligned(format!(
            "{name} offset {offset} is not 8-byte aligned"
        )));
    }
    let off = usize::try_from(offset)
        .map_err(|_| ModelFormatError::Corrupted(format!("{name} offset overflow")))?;
    let count = usize::try_from(len)
        .map_err(|_| ModelFormatError::Corrupted(format!("{name} length overflow")))?;
    let end = off
        .checked_add(count)
        .ok_or_else(|| ModelFormatError::Corrupted(format!("{name} end overflow")))?;
    if end > mmap.len() {
        return Err(ModelFormatError::Corrupted(format!(
            "{name} section [{off}..{end}] exceeds file length {}",
            mmap.len()
        )));
    }
    Ok(Section { offset: off, count })
}

fn validate_typed_section<T>(
    mmap: &Mmap,
    offset: u64,
    count: u64,
    name: &'static str,
) -> Result<Section, ModelFormatError> {
    if !offset.is_multiple_of(8) {
        return Err(ModelFormatError::Unaligned(format!(
            "{name} offset {offset} is not 8-byte aligned"
        )));
    }
    let off = usize::try_from(offset)
        .map_err(|_| ModelFormatError::Corrupted(format!("{name} offset overflow")))?;
    let elem_count = usize::try_from(count)
        .map_err(|_| ModelFormatError::Corrupted(format!("{name} count overflow")))?;
    let byte_len = elem_count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| ModelFormatError::Corrupted(format!("{name} byte size overflow")))?;
    let end = off
        .checked_add(byte_len)
        .ok_or_else(|| ModelFormatError::Corrupted(format!("{name} end overflow")))?;
    if end > mmap.len() {
        return Err(ModelFormatError::Corrupted(format!(
            "{name} section [{off}..{end}] exceeds file length {}",
            mmap.len()
        )));
    }
    let ptr = (mmap.as_ptr() as usize) + off;
    if !ptr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(ModelFormatError::Unaligned(format!(
            "{name} pointer not aligned for {}",
            std::any::type_name::<T>()
        )));
    }
    Ok(Section {
        offset: off,
        count: elem_count,
    })
}

/// # Safety
/// Caller must have validated `section` alignment, bounds, POD layout, and little-endian host.
#[inline]
unsafe fn cast_section<T>(mmap: &Mmap, section: Section) -> &[T] {
    if section.count == 0 {
        return &[];
    }
    let ptr = mmap.as_ptr().add(section.offset) as *const T;
    std::slice::from_raw_parts(ptr, section.count)
}
