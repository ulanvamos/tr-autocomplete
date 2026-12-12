//! Builder/writer that emits `tr_lexicon.fst`, `tr_ascii.fst`, `tr_ascii_targets.bin`,
//! and 8-byte-aligned CSR `tr_ngram.bin`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use fst::MapBuilder;

use crate::error::ModelFormatError;
use crate::lexicon::{
    pack_ascii_ref, AsciiTargetEntry, LexiconMeta, MAX_ASCII_TARGETS, MAX_WORD_ID,
};
use crate::ngram::{
    align8, decode_ppm_q10, encode_backoff_q16, encode_prob_q16, AsciiTargetsHeader, BigramEntry,
    FourgramEntry, NgramHeader, TrigramEntry, TrigramKey, ASCII_TARGETS_VERSION, FILE_ASCII_FST,
    FILE_ASCII_TARGETS, FILE_LEXICON_FST, FILE_NGRAM_BIN, NGRAM_HEADER_SIZE, NGRAM_VERSION,
};

/// Input record for a single vocabulary word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabEntry {
    pub word: String,
    pub general_ppm: u16,
    pub chat_ppm: u16,
    pub formal_ppm: u16,
    pub tech_ppm: u16,
    pub flags: u8,
}

/// Input record for a bigram `(w1 -> next_word)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BigramInput {
    pub w1: u32,
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
}

/// Input record for a trigram `(w1, w2 -> next_word)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrigramInput {
    pub w1: u32,
    pub w2: u32,
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
}

/// Input record for a fourgram `(w1, w2, w3 -> next_word)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FourgramInput {
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
    pub next_word: u32,
    pub score_q16: u16,
    pub domain_flags: u16,
}

/// Summary statistics returned after writing a model bundle directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelBundleStats {
    pub vocab_size: usize,
    pub bigram_count: usize,
    pub trigram_key_count: usize,
    pub trigram_entry_count: usize,
    pub fourgram_count: usize,
    pub ascii_key_count: usize,
    pub ascii_target_count: usize,
}

/// Builds and writes a validated binary model bundle (`tr_lexicon.fst`, `tr_ascii.fst`,
/// `tr_ascii_targets.bin`, `tr_ngram.bin`) to a target directory.
#[derive(Debug, Default)]
pub struct ModelBundleWriter {
    vocab: Vec<VocabEntry>,
    word_to_id: HashMap<String, u32>,
    bigrams: Vec<BigramInput>,
    trigrams: Vec<TrigramInput>,
    fourgrams: Vec<FourgramInput>,
    ascii_mappings: BTreeMap<String, Vec<AsciiTargetEntry>>,
    unigram_kn_q16: HashMap<u32, u16>,
    bigram_backoff_q16: HashMap<u32, u16>,
    trigram_backoff_q16: HashMap<(u32, u32), u16>,
    fourgram_backoff_q16: HashMap<(u32, u32, u32), u16>,
}

impl ModelBundleWriter {
    /// Creates an empty [`ModelBundleWriter`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a vocabulary word and returns its assigned 20-bit `word_id`.
    ///
    /// Rejects duplicate keys and vocabularies exceeding `MAX_WORD_ID + 1` (`1_048_576`).
    pub fn add_word(&mut self, entry: VocabEntry) -> Result<u32, ModelFormatError> {
        let max_vocab = (MAX_WORD_ID as usize) + 1;
        if self.vocab.len() >= max_vocab {
            return Err(ModelFormatError::VocabTooLarge {
                size: self.vocab.len() + 1,
                max: max_vocab,
            });
        }
        if self.word_to_id.contains_key(&entry.word) {
            return Err(ModelFormatError::DuplicateKey(entry.word));
        }
        let id = self.vocab.len() as u32;
        self.word_to_id.insert(entry.word.clone(), id);
        self.vocab.push(entry);
        Ok(id)
    }

    /// Looks up the assigned `word_id` for a previously added vocabulary word.
    pub fn word_id(&self, word: &str) -> Option<u32> {
        self.word_to_id.get(word).copied()
    }

    /// Adds a bigram transition.
    pub fn add_bigram(&mut self, bigram: BigramInput) {
        self.bigrams.push(bigram);
    }

    /// Adds a trigram transition.
    pub fn add_trigram(&mut self, trigram: TrigramInput) {
        self.trigrams.push(trigram);
    }

    /// Adds a fourgram transition.
    pub fn add_fourgram(&mut self, fourgram: FourgramInput) {
        self.fourgrams.push(fourgram);
    }

    /// Sets the quantized Kneser-Ney unigram continuation probability `P_KN1(word_id)`.
    pub fn set_unigram_kn(&mut self, word_id: u32, prob_q16: u16) {
        self.unigram_kn_q16.insert(word_id, prob_q16);
    }

    /// Sets the quantized Kneser-Ney bigram backoff weight `gamma_2(w1)` in `0..=65535`.
    pub fn set_bigram_backoff(&mut self, w1: u32, gamma_q16: u16) {
        self.bigram_backoff_q16.insert(w1, gamma_q16);
    }

    /// Sets the quantized Kneser-Ney trigram backoff weight `gamma_3(w1, w2)` in `0..=65535`.
    pub fn set_trigram_backoff(&mut self, w1: u32, w2: u32, gamma_q16: u16) {
        self.trigram_backoff_q16.insert((w1, w2), gamma_q16);
    }

    /// Sets the quantized Kneser-Ney fourgram backoff weight `gamma_4(w1, w2, w3)` in `0..=65535`.
    pub fn set_fourgram_backoff(&mut self, w1: u32, w2: u32, w3: u32, gamma_q16: u16) {
        self.fourgram_backoff_q16.insert((w1, w2, w3), gamma_q16);
    }

    /// Registers ASCII-folded key -> Turkish target candidates (up to 4 highest-prior targets
    /// are kept when writing).
    pub fn add_ascii_mapping(
        &mut self,
        ascii_key: impl Into<String>,
        targets: Vec<AsciiTargetEntry>,
    ) {
        self.ascii_mappings
            .entry(ascii_key.into())
            .or_default()
            .extend(targets);
    }

    /// Validates all references and writes the 4 bundle files into `dir` (creating `dir` if needed).
    pub fn write_to_dir(&self, dir: &Path) -> Result<ModelBundleStats, ModelFormatError> {
        fs::create_dir_all(dir)?;
        let vocab_size = self.vocab.len();

        self.validate_word_ids(vocab_size)?;

        // 1. Write tr_lexicon.fst (sorted lexicographically by UTF-8 bytes)
        self.write_lexicon_fst(&dir.join(FILE_LEXICON_FST))?;

        // 2. Write tr_ascii.fst & tr_ascii_targets.bin
        let (ascii_key_count, ascii_target_count) =
            self.write_ascii_files(&dir.join(FILE_ASCII_FST), &dir.join(FILE_ASCII_TARGETS))?;

        // 3. Write CSR tr_ngram.bin
        let (bigram_count, trigram_key_count, trigram_entry_count, fourgram_count) =
            self.write_ngram_bin(&dir.join(FILE_NGRAM_BIN))?;

        Ok(ModelBundleStats {
            vocab_size,
            bigram_count,
            trigram_key_count,
            trigram_entry_count,
            fourgram_count,
            ascii_key_count,
            ascii_target_count,
        })
    }

    fn validate_word_ids(&self, vocab_size: usize) -> Result<(), ModelFormatError> {
        let check = |wid: u32| -> Result<(), ModelFormatError> {
            if (wid as usize) >= vocab_size {
                Err(ModelFormatError::InvalidWordId {
                    word_id: wid,
                    vocab_size,
                })
            } else {
                Ok(())
            }
        };

        for b in &self.bigrams {
            check(b.w1)?;
            check(b.next_word)?;
        }
        for t in &self.trigrams {
            check(t.w1)?;
            check(t.w2)?;
            check(t.next_word)?;
        }
        for f in &self.fourgrams {
            check(f.w1)?;
            check(f.w2)?;
            check(f.w3)?;
            check(f.next_word)?;
        }
        for targets in self.ascii_mappings.values() {
            for target in targets {
                check(target.word_id)?;
            }
        }
        Ok(())
    }

    fn write_lexicon_fst(&self, path: &Path) -> Result<(), ModelFormatError> {
        let mut items: Vec<(&str, u64)> = self
            .vocab
            .iter()
            .enumerate()
            .map(|(idx, entry)| {
                let meta = LexiconMeta {
                    word_id: idx as u32,
                    general_ppm: entry.general_ppm,
                    chat_ppm: entry.chat_ppm,
                    formal_ppm: entry.formal_ppm,
                    tech_ppm: entry.tech_ppm,
                    flags: entry.flags,
                };
                (entry.word.as_str(), meta.pack())
            })
            .collect();

        items.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

        let wtr = BufWriter::new(File::create(path)?);
        let mut builder = MapBuilder::new(wtr)?;
        for (word, packed) in items {
            builder.insert(word.as_bytes(), packed)?;
        }
        builder.finish()?;
        Ok(())
    }

    fn write_ascii_files(
        &self,
        fst_path: &Path,
        targets_path: &Path,
    ) -> Result<(usize, usize), ModelFormatError> {
        let mut all_targets: Vec<AsciiTargetEntry> = Vec::new();
        let fst_wtr = BufWriter::new(File::create(fst_path)?);
        let mut fst_builder = MapBuilder::new(fst_wtr)?;
        let mut key_count = 0usize;

        // BTreeMap iterates in sorted UTF-8 byte order (String::cmp == byte order).
        for (ascii_key, raw_targets) in &self.ascii_mappings {
            if raw_targets.is_empty() {
                continue;
            }
            let mut deduped: Vec<AsciiTargetEntry> = raw_targets.clone();
            deduped.sort_unstable_by_key(|t| (Reverse(t.prior_q16), t.word_id));
            // Deduplicate by word_id keeping highest prior
            let mut unique: Vec<AsciiTargetEntry> = Vec::with_capacity(MAX_ASCII_TARGETS as usize);
            for t in deduped {
                if !unique.iter().any(|u| u.word_id == t.word_id) {
                    unique.push(t);
                    if unique.len() == MAX_ASCII_TARGETS as usize {
                        break;
                    }
                }
            }

            let offset = u32::try_from(all_targets.len()).map_err(|_| {
                ModelFormatError::Corrupted("ascii targets exceed u32 capacity".into())
            })?;
            let count = unique.len() as u8;
            all_targets.extend_from_slice(&unique);
            fst_builder.insert(ascii_key.as_bytes(), pack_ascii_ref(offset, count))?;
            key_count += 1;
        }
        fst_builder.finish()?;

        let mut target_wtr = BufWriter::new(File::create(targets_path)?);
        let header = AsciiTargetsHeader {
            version: ASCII_TARGETS_VERSION,
            entry_count: u32::try_from(all_targets.len()).map_err(|_| {
                ModelFormatError::Corrupted("ascii target count exceeds u32".into())
            })?,
        };
        target_wtr.write_all(&header.to_le_bytes())?;
        for entry in &all_targets {
            target_wtr.write_all(&entry.word_id.to_le_bytes())?;
            target_wtr.write_all(&entry.prior_q16.to_le_bytes())?;
            target_wtr.write_all(&entry.domain_flags.to_le_bytes())?;
        }
        target_wtr.flush()?;

        Ok((key_count, all_targets.len()))
    }

    fn write_ngram_bin(
        &self,
        path: &Path,
    ) -> Result<(usize, usize, usize, usize), ModelFormatError> {
        let vocab_size = self.vocab.len();

        // 1. Word string table
        let mut word_offsets: Vec<u32> = Vec::with_capacity(vocab_size + 1);
        let mut word_bytes: Vec<u8> = Vec::new();
        word_offsets.push(0);
        for entry in &self.vocab {
            word_bytes.extend_from_slice(entry.word.as_bytes());
            let off = u32::try_from(word_bytes.len()).map_err(|_| {
                ModelFormatError::Corrupted("word_bytes exceeds u32 capacity".into())
            })?;
            word_offsets.push(off);
        }

        // 2. CSR Bigrams
        let mut bigram_buckets: Vec<Vec<BigramEntry>> = vec![Vec::new(); vocab_size];
        for b in &self.bigrams {
            bigram_buckets[b.w1 as usize].push(BigramEntry {
                next_word: b.next_word,
                score_q16: b.score_q16,
                domain_flags: b.domain_flags,
            });
        }
        let mut bigram_offsets: Vec<u32> = Vec::with_capacity(vocab_size + 1);
        let mut bigrams: Vec<BigramEntry> = Vec::with_capacity(self.bigrams.len());
        bigram_offsets.push(0);
        for mut bucket in bigram_buckets {
            bucket.sort_unstable_by_key(|e| (Reverse(e.score_q16), e.next_word));
            bigrams.extend(bucket);
            let off = u32::try_from(bigrams.len()).map_err(|_| {
                ModelFormatError::Corrupted("bigram count exceeds u32 capacity".into())
            })?;
            bigram_offsets.push(off);
        }

        // 3. Sorted Trigram keys + CSR entries
        let mut trigram_map: BTreeMap<(u32, u32), Vec<TrigramEntry>> = BTreeMap::new();
        for t in &self.trigrams {
            trigram_map
                .entry((t.w1, t.w2))
                .or_default()
                .push(TrigramEntry {
                    next_word: t.next_word,
                    score_q16: t.score_q16,
                    domain_flags: t.domain_flags,
                });
        }
        let mut trigram_keys: Vec<TrigramKey> = Vec::with_capacity(trigram_map.len());
        let mut trigram_entries: Vec<TrigramEntry> = Vec::with_capacity(self.trigrams.len());
        for ((w1, w2), mut entries) in trigram_map {
            entries.sort_unstable_by_key(|e| (Reverse(e.score_q16), e.next_word));
            let start = u32::try_from(trigram_entries.len()).map_err(|_| {
                ModelFormatError::Corrupted("trigram entry count exceeds u32 capacity".into())
            })?;
            trigram_entries.extend(entries);
            let end = u32::try_from(trigram_entries.len()).map_err(|_| {
                ModelFormatError::Corrupted("trigram entry count exceeds u32 capacity".into())
            })?;
            trigram_keys.push(TrigramKey { w1, w2, start, end });
        }

        // 4. Sorted Fourgrams (storing Kneser-Ney gamma_4 backoff weight in low 16 bits of `_pad`)
        let default_fg_gamma = encode_backoff_q16(0.35) as u32;
        let mut fourgrams: Vec<FourgramEntry> = self
            .fourgrams
            .iter()
            .map(|f| {
                let gamma_q16 = self
                    .fourgram_backoff_q16
                    .get(&(f.w1, f.w2, f.w3))
                    .map(|&g| g as u32)
                    .unwrap_or(default_fg_gamma);
                FourgramEntry {
                    w1: f.w1,
                    w2: f.w2,
                    w3: f.w3,
                    next_word: f.next_word,
                    score_q16: f.score_q16,
                    domain_flags: f.domain_flags,
                    _pad: gamma_q16,
                }
            })
            .collect();
        fourgrams.sort_unstable_by_key(|e| (e.w1, e.w2, e.w3, Reverse(e.score_q16), e.next_word));

        // 5. Kneser-Ney v2 tables: unigram_kn_q16[vocab_size], bigram_backoff_q16[vocab_size],
        //    trigram_backoff_q16[trigram_keys.len()]
        let mut in_degree: Vec<u32> = vec![0; vocab_size];
        for b in &bigrams {
            if (b.next_word as usize) < vocab_size {
                in_degree[b.next_word as usize] += 1;
            }
        }
        let total_bigrams_f = (bigrams.len().max(1)) as f64;
        let mut unigram_kn_vec: Vec<u16> = Vec::with_capacity(vocab_size);
        let mut bigram_backoff_vec: Vec<u16> = Vec::with_capacity(vocab_size);
        let default_bi_gamma_has = encode_backoff_q16(0.40);
        let default_bi_gamma_empty = encode_backoff_q16(1.0);

        for wid in 0..vocab_size {
            let wid_u32 = wid as u32;
            let kn1 = self.unigram_kn_q16.get(&wid_u32).copied().unwrap_or_else(|| {
                let p_cont = (in_degree[wid] as f64) / total_bigrams_f;
                let p_uni = decode_ppm_q10(self.vocab[wid].general_ppm) as f64;
                let blended = if in_degree[wid] > 0 {
                    0.80 * p_cont + 0.20 * p_uni
                } else {
                    p_uni.max(1e-6)
                };
                encode_prob_q16(blended)
            });
            unigram_kn_vec.push(kn1);

            let has_bi = bigram_offsets[wid + 1] > bigram_offsets[wid];
            let gamma2 = self
                .bigram_backoff_q16
                .get(&wid_u32)
                .copied()
                .unwrap_or(if has_bi {
                    default_bi_gamma_has
                } else {
                    default_bi_gamma_empty
                });
            bigram_backoff_vec.push(gamma2);
        }

        let default_tri_gamma = encode_backoff_q16(0.38);
        let trigram_backoff_vec: Vec<u16> = trigram_keys
            .iter()
            .map(|k| {
                self.trigram_backoff_q16
                    .get(&(k.w1, k.w2))
                    .copied()
                    .unwrap_or(default_tri_gamma)
            })
            .collect();

        // Compute 8-byte-aligned section offsets
        let mut cursor = NGRAM_HEADER_SIZE as u64;

        let word_offsets_off = align8(cursor);
        cursor = word_offsets_off + (word_offsets.len() as u64) * 4;

        let word_bytes_off = align8(cursor);
        cursor = word_bytes_off + (word_bytes.len() as u64);

        let bigram_offsets_off = align8(cursor);
        cursor = bigram_offsets_off + (bigram_offsets.len() as u64) * 4;

        let bigrams_off = align8(cursor);
        cursor = bigrams_off + (bigrams.len() as u64) * (std::mem::size_of::<BigramEntry>() as u64);

        let trigram_keys_off = align8(cursor);
        cursor = trigram_keys_off
            + (trigram_keys.len() as u64) * (std::mem::size_of::<TrigramKey>() as u64);

        let trigram_entries_off = align8(cursor);
        cursor = trigram_entries_off
            + (trigram_entries.len() as u64) * (std::mem::size_of::<TrigramEntry>() as u64);

        let fourgrams_off = align8(cursor);

        let header = NgramHeader {
            version: NGRAM_VERSION,
            vocab_size: vocab_size as u32,
            word_bytes_len: word_bytes.len() as u64,
            bigram_count: bigrams.len() as u64,
            trigram_key_count: trigram_keys.len() as u64,
            trigram_entry_count: trigram_entries.len() as u64,
            fourgram_count: fourgrams.len() as u64,
            word_offsets_off,
            word_bytes_off,
            bigram_offsets_off,
            bigrams_off,
            trigram_keys_off,
            trigram_entries_off,
            fourgrams_off,
        };

        let mut wtr = BufWriter::new(File::create(path)?);
        let mut written = 0u64;

        wtr.write_all(&header.to_le_bytes())?;
        written += NGRAM_HEADER_SIZE as u64;

        write_padding(&mut wtr, &mut written, word_offsets_off)?;
        for off in &word_offsets {
            wtr.write_all(&off.to_le_bytes())?;
            written += 4;
        }

        write_padding(&mut wtr, &mut written, word_bytes_off)?;
        wtr.write_all(&word_bytes)?;
        written += word_bytes.len() as u64;

        write_padding(&mut wtr, &mut written, bigram_offsets_off)?;
        for off in &bigram_offsets {
            wtr.write_all(&off.to_le_bytes())?;
            written += 4;
        }

        write_padding(&mut wtr, &mut written, bigrams_off)?;
        for b in &bigrams {
            wtr.write_all(&b.next_word.to_le_bytes())?;
            wtr.write_all(&b.score_q16.to_le_bytes())?;
            wtr.write_all(&b.domain_flags.to_le_bytes())?;
            written += 8;
        }

        write_padding(&mut wtr, &mut written, trigram_keys_off)?;
        for k in &trigram_keys {
            wtr.write_all(&k.w1.to_le_bytes())?;
            wtr.write_all(&k.w2.to_le_bytes())?;
            wtr.write_all(&k.start.to_le_bytes())?;
            wtr.write_all(&k.end.to_le_bytes())?;
            written += 16;
        }

        write_padding(&mut wtr, &mut written, trigram_entries_off)?;
        for t in &trigram_entries {
            wtr.write_all(&t.next_word.to_le_bytes())?;
            wtr.write_all(&t.score_q16.to_le_bytes())?;
            wtr.write_all(&t.domain_flags.to_le_bytes())?;
            written += 8;
        }

        write_padding(&mut wtr, &mut written, fourgrams_off)?;
        for f in &fourgrams {
            wtr.write_all(&f.w1.to_le_bytes())?;
            wtr.write_all(&f.w2.to_le_bytes())?;
            wtr.write_all(&f.w3.to_le_bytes())?;
            wtr.write_all(&f.next_word.to_le_bytes())?;
            wtr.write_all(&f.score_q16.to_le_bytes())?;
            wtr.write_all(&f.domain_flags.to_le_bytes())?;
            wtr.write_all(&f._pad.to_le_bytes())?;
            written += 24;
        }

        let unigram_kn_off = align8(written);
        write_padding(&mut wtr, &mut written, unigram_kn_off)?;
        for &q in &unigram_kn_vec {
            wtr.write_all(&q.to_le_bytes())?;
            written += 2;
        }

        let bigram_backoff_off = align8(written);
        write_padding(&mut wtr, &mut written, bigram_backoff_off)?;
        for &q in &bigram_backoff_vec {
            wtr.write_all(&q.to_le_bytes())?;
            written += 2;
        }

        let trigram_backoff_off = align8(written);
        write_padding(&mut wtr, &mut written, trigram_backoff_off)?;
        for &q in &trigram_backoff_vec {
            wtr.write_all(&q.to_le_bytes())?;
        }

        wtr.flush()?;

        Ok((
            bigrams.len(),
            trigram_keys.len(),
            trigram_entries.len(),
            fourgrams.len(),
        ))
    }
}

fn write_padding<W: Write>(
    wtr: &mut W,
    written: &mut u64,
    target_off: u64,
) -> Result<(), ModelFormatError> {
    if target_off > *written {
        let pad = (target_off - *written) as usize;
        const ZEROS: [u8; 8] = [0u8; 8];
        let mut remaining = pad;
        while remaining > 0 {
            let chunk = remaining.min(ZEROS.len());
            wtr.write_all(&ZEROS[..chunk])?;
            remaining -= chunk;
        }
        *written = target_off;
    }
    Ok(())
}
