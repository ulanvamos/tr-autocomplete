//! OOM-safe two-pass 64-shard corpus counter and `ModelBundleWriter` pipeline.
//!
//! - **Pass 1**: Streams all configured domain sources and synthetic generators, counting per-domain
//!   unigrams and selecting the top `<= max_vocab` `WordId`s with balanced 10-bit `log2(1 + ppm)`
//!   scores and profanity-filtered ASCII deasciifier targets.
//! - **Pass 2**: Streams `WordId` bigrams, trigrams, and fourgrams into 64 binary temporary shard
//!   files (`w1 % 64`) inside a `tempfile::TempDir` so RAM usage remains bounded on huge corpora.
//! - **Reduce**: Loads, sorts, aggregates, PMI-filters (4-grams), and prunes each shard `0..64`
//!   sequentially before writing `tr_lexicon.fst`, `tr_ascii.fst`, `tr_ascii_targets.bin`, and
//!   `tr_ngram.bin`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use core_types::ascii_fold_tr;
use model_format::{
    encode_backoff_q16, encode_prob_q16, BigramInput, FourgramInput, ModelBundleStats,
    ModelBundleWriter, ModelFormatError, TrigramInput, VocabEntry, DOMAIN_GENERAL, HAS_APOSTROPHE,
    IS_PROPER_NOUN, IS_TECH_SYNTHETIC, MAX_WORD_ID,
};
use thiserror::Error;
use tracing::info;

use crate::clean::{
    clean_sentence_segments, filter_deasciifier_targets, is_valid_clean_token,
    load_heldout_hashes, matches_tech_keyword_filter, ppm_to_q10, read_tech_terms_file,
    read_zemberek_dict, sentence_hash64, sentence_hash64_tokens, stream_corpus_file, CorpusFormat,
    Domain, StreamStats,
};
use crate::seed::{bootstrap_core_turkish_lexicon, bootstrap_seed_sentences};
use crate::tech_synth::{
    generate_synthetic_tech_phrases, generate_synthetic_tech_words, SyntheticTechPhrase,
};

/// Number of disk shards partitioned by `w1 % NUM_SHARDS` in Pass 2.
pub const NUM_SHARDS: usize = 64;

const TAG_BIGRAM: u8 = 2;
const TAG_TRIGRAM: u8 = 3;
const TAG_FOURGRAM: u8 = 4;

const MAX_BIGRAMS_PER_W1: usize = 64;
const MAX_TRIGRAMS_PER_CTX: usize = 32;
const MAX_FOURGRAMS_PER_CTX: usize = 16;

/// Errors raised during corpus building.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("model format error: {0}")]
    ModelFormat(#[from] ModelFormatError),
    #[error("configuration error: {0}")]
    Config(String),
}

/// Complete configuration for building a model bundle.
#[derive(Debug, Clone)]
pub struct BuildConfig {
    pub general_paths: Vec<PathBuf>,
    pub formal_paths: Vec<PathBuf>,
    pub chat_paths: Vec<PathBuf>,
    pub tech_paths: Vec<PathBuf>,
    pub zemberek_dict: Option<PathBuf>,
    pub tech_terms_path: Option<PathBuf>,
    pub exclude_heldout_dir: Option<PathBuf>,
    pub out_dir: PathBuf,
    pub bootstrap_seed: bool,
    pub max_vocab: usize,
    pub min_unigram: u64,
    pub min_bigram: u64,
    pub min_trigram: u64,
    pub min_fourgram: u64,
    pub min_fourgram_pmi: f64,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            general_paths: Vec::new(),
            formal_paths: Vec::new(),
            chat_paths: Vec::new(),
            tech_paths: Vec::new(),
            zemberek_dict: None,
            tech_terms_path: None,
            exclude_heldout_dir: None,
            out_dir: PathBuf::from("./artifacts/model"),
            bootstrap_seed: false,
            max_vocab: 500_000,
            min_unigram: 2,
            min_bigram: 10,
            min_trigram: 15,
            min_fourgram: 25,
            min_fourgram_pmi: 0.5,
        }
    }
}

/// Build completion report returned by [`build_model_bundle`].
#[derive(Debug, Clone)]
pub struct BuildReport {
    pub bundle_stats: ModelBundleStats,
    pub domain_token_totals: [u64; 4],
    pub invalid_utf8_lines_dropped: u64,
    pub shards_written_records: u64,
}

#[derive(Debug, Default, Clone)]
struct UnigramAcc {
    counts: [u64; 4],
    proper_votes: u64,
    total_votes: u64,
    flags: u8,
    protected: bool,
}

impl UnigramAcc {
    #[inline]
    fn total_count(&self) -> u64 {
        self.counts[0]
            .saturating_add(self.counts[1])
            .saturating_add(self.counts[2])
            .saturating_add(self.counts[3])
    }
}

/// Converts a smoothed conditional probability `count / (ctx_total + 1)` to a quantized `u16`
/// score in `1..=65535` (higher is more probable).
pub fn prob_to_q16(count: u64, ctx_total: u64) -> u16 {
    if count == 0 {
        return 1;
    }
    let denom = (ctx_total as f64) + 1.0;
    let p = ((count as f64) / denom).clamp(1e-6, 1.0);
    const MIN_LN: f64 = -13.815_510_557_964_274; // ln(1e-6)
    let norm = ((p.ln() - MIN_LN) / (-MIN_LN)).clamp(0.0, 1.0);
    (norm * 65_534.0).round() as u16 + 1
}

/// Executes the complete two-pass 64-shard build pipeline and writes the 4 model bundle files
/// into `config.out_dir`.
pub fn build_model_bundle(config: &BuildConfig) -> Result<BuildReport, BuildError> {
    let has_any_source = config.bootstrap_seed
        || !config.general_paths.is_empty()
        || !config.formal_paths.is_empty()
        || !config.chat_paths.is_empty()
        || !config.tech_paths.is_empty()
        || config.zemberek_dict.is_some();

    if !has_any_source {
        return Err(BuildError::Config(
            "no corpus inputs provided; pass --bootstrap-seed or at least one of --general/--formal/--chat/--tech/--zemberek-dict".into(),
        ));
    }

    let max_vocab = config
        .max_vocab
        .clamp(1, (MAX_WORD_ID as usize) + 1);

    // Optional external tech terms + built-in 500+ synthetic TR+EN vocabulary & phrases.
    let extra_tech_terms = match &config.tech_terms_path {
        Some(path) => read_tech_terms_file(path)?,
        None => Vec::new(),
    };
    let synth_words = generate_synthetic_tech_words(&extra_tech_terms);
    let synth_phrases = generate_synthetic_tech_phrases();

    let excluded_hashes: HashSet<u64> = match &config.exclude_heldout_dir {
        Some(dir) => {
            let h = load_heldout_hashes(dir)?;
            info!(
                dir = %dir.display(),
                excluded_hashes = h.len(),
                "Loaded held-out sentence hashes excluded from training"
            );
            h
        }
        None => HashSet::new(),
    };

    // =========================================================================
    // PASS 1: Stream all inputs -> per-domain unigram counts -> top <= max_vocab
    // =========================================================================
    let mut unigrams: HashMap<String, UnigramAcc> = HashMap::with_capacity(65_536);
    let mut domain_totals = [0u64; 4];
    let mut invalid_utf8_dropped = 0u64;

    // 1a. Stream external corpus files
    invalid_utf8_dropped += pass1_stream_files(
        &config.general_paths,
        CorpusFormat::LeipzigOrPlain,
        Domain::General,
        &excluded_hashes,
        &mut unigrams,
        &mut domain_totals,
    )?;
    invalid_utf8_dropped += pass1_stream_files(
        &config.formal_paths,
        CorpusFormat::LeipzigOrPlain,
        Domain::Formal,
        &excluded_hashes,
        &mut unigrams,
        &mut domain_totals,
    )?;
    invalid_utf8_dropped += pass1_stream_files(
        &config.chat_paths,
        CorpusFormat::ChatOrTatoeba,
        Domain::Chat,
        &excluded_hashes,
        &mut unigrams,
        &mut domain_totals,
    )?;
    invalid_utf8_dropped += pass1_stream_files(
        &config.tech_paths,
        CorpusFormat::FineWebJsonlOrPlain,
        Domain::Tech,
        &excluded_hashes,
        &mut unigrams,
        &mut domain_totals,
    )?;

    // 1b. Optional Zemberek root lexicon (Apache-2.0)
    if let Some(zemberek_path) = &config.zemberek_dict {
        let roots = read_zemberek_dict(zemberek_path)?;
        let baseline = config.min_unigram.max(2);
        for word in roots {
            let acc = unigrams.entry(word).or_default();
            acc.counts[Domain::General.as_index()] += baseline;
            acc.total_votes += baseline;
            acc.protected = true;
            domain_totals[Domain::General.as_index()] += baseline;
        }
    }

    // 1c. Built-in (+ optional extended) synthetic TR+EN technical vocabulary & phrases
    for sw in &synth_words {
        let acc = unigrams.entry(sw.word.clone()).or_default();
        acc.counts[Domain::Tech.as_index()] += sw.weight;
        acc.total_votes += sw.weight;
        acc.flags |= sw.flags;
        acc.protected = true;
        domain_totals[Domain::Tech.as_index()] += sw.weight;
    }
    for phrase in &synth_phrases {
        let w = phrase.weight as u64;
        for tok in &phrase.tokens {
            if is_valid_clean_token(tok) {
                let acc = unigrams.entry(tok.clone()).or_default();
                acc.counts[Domain::Tech.as_index()] += w;
                acc.total_votes += w;
                if tok.contains('\'') {
                    acc.flags |= HAS_APOSTROPHE;
                }
                domain_totals[Domain::Tech.as_index()] += w;
            }
        }
    }

    // 1d. Offline rich --bootstrap-seed dataset
    let seed_sentences = if config.bootstrap_seed {
        let sents = bootstrap_seed_sentences();
        for s in &sents {
            ingest_unigrams_sentence(
                s.text,
                s.domain,
                s.weight as u64,
                &mut unigrams,
                &mut domain_totals,
            );
        }
        for &core_word in bootstrap_core_turkish_lexicon() {
            if is_valid_clean_token(core_word) {
                let acc = unigrams.entry(core_word.to_owned()).or_default();
                let w = 4u64;
                acc.counts[Domain::General.as_index()] += w;
                acc.total_votes += w;
                acc.protected = true;
                domain_totals[Domain::General.as_index()] += w;
            }
        }
        sents
    } else {
        Vec::new()
    };

    // Rank and select top `<= max_vocab` words using domain-balanced PPM scores.
    struct ScoredWord {
        word: String,
        general_ppm: u16,
        chat_ppm: u16,
        formal_ppm: u16,
        tech_ppm: u16,
        flags: u8,
        total_count: u64,
        rank_score: u32,
    }

    let mut candidates: Vec<ScoredWord> = Vec::with_capacity(unigrams.len());
    for (word, acc) in unigrams {
        let total = acc.total_count();
        if total < config.min_unigram && !acc.protected {
            continue;
        }
        let general_ppm = ppm_to_q10(acc.counts[0], domain_totals[0]);
        let chat_ppm = ppm_to_q10(acc.counts[1], domain_totals[1]);
        let formal_ppm = ppm_to_q10(acc.counts[2], domain_totals[2]);
        let tech_ppm = ppm_to_q10(acc.counts[3], domain_totals[3]);

        let max_ppm = general_ppm
            .max(chat_ppm)
            .max(formal_ppm)
            .max(tech_ppm) as u32;
        let sum_ppm = (general_ppm as u32)
            + (chat_ppm as u32)
            + (formal_ppm as u32)
            + (tech_ppm as u32);
        let rank_score = max_ppm * 3 + sum_ppm;

        let mut flags = acc.flags;
        if word.contains('\'') {
            flags |= HAS_APOSTROPHE;
        }
        if (flags & IS_TECH_SYNTHETIC) == 0 && acc.proper_votes * 2 > acc.total_votes {
            flags |= IS_PROPER_NOUN;
        }

        candidates.push(ScoredWord {
            word,
            general_ppm,
            chat_ppm,
            formal_ppm,
            tech_ppm,
            flags,
            total_count: total,
            rank_score,
        });
    }

    candidates.sort_unstable_by(|a, b| {
        (Reverse(a.rank_score), Reverse(a.total_count), a.word.as_str()).cmp(&(
            Reverse(b.rank_score),
            Reverse(b.total_count),
            b.word.as_str(),
        ))
    });
    candidates.truncate(max_vocab);

    let mut writer = ModelBundleWriter::new();
    let mut word_to_id: HashMap<String, u32> = HashMap::with_capacity(candidates.len());
    let mut word_unigram_totals: Vec<u64> = Vec::with_capacity(candidates.len());
    let mut ascii_groups: BTreeMap<String, Vec<(u32, String, u16, u16)>> = BTreeMap::new();

    for c in candidates {
        let wid = writer.add_word(VocabEntry {
            word: c.word.clone(),
            general_ppm: c.general_ppm,
            chat_ppm: c.chat_ppm,
            formal_ppm: c.formal_ppm,
            tech_ppm: c.tech_ppm,
            flags: c.flags,
        })?;
        word_to_id.insert(c.word.clone(), wid);
        word_unigram_totals.push(c.total_count);

        let folded = ascii_fold_tr(&c.word);
        let max_ppm = c
            .general_ppm
            .max(c.chat_ppm)
            .max(c.formal_ppm)
            .max(c.tech_ppm) as u32;
        let avg_ppm = ((c.general_ppm as u32)
            + (c.chat_ppm as u32)
            + (c.formal_ppm as u32)
            + (c.tech_ppm as u32))
            / 4;
        let combined = (max_ppm * 3 + avg_ppm) / 4;
        let prior_q16 = ((combined * 65_534) / 1023 + 1).min(65_535) as u16;

        let mut domain_flags = 0u16;
        if c.general_ppm > 0 {
            domain_flags |= Domain::General.flag();
        }
        if c.chat_ppm > 0 {
            domain_flags |= Domain::Chat.flag();
        }
        if c.formal_ppm > 0 {
            domain_flags |= Domain::Formal.flag();
        }
        if c.tech_ppm > 0 {
            domain_flags |= Domain::Tech.flag();
        }
        if domain_flags == 0 {
            domain_flags = DOMAIN_GENERAL;
        }

        let has_circumflex = c
            .word
            .chars()
            .any(|ch| matches!(ch, 'â' | 'î' | 'û'));
        if has_circumflex && (c.word.chars().count() <= 4 || c.total_count < 25) {
            continue;
        }

        ascii_groups
            .entry(folded)
            .or_default()
            .push((wid, c.word, prior_q16, domain_flags));
    }

    // Register profanity-filtered ASCII deasciifier mappings (only for keys having >= 1 diacritic target).
    for (ascii_key, group) in &ascii_groups {
        let has_diacritic_target = group.iter().any(|(_, w, _, _)| w != ascii_key);
        if !has_diacritic_target {
            continue;
        }
        let borrowed: Vec<(u32, &str, u16, u16)> = group
            .iter()
            .map(|(id, w, prior, flags)| (*id, w.as_str(), *prior, *flags))
            .collect();
        let filtered = filter_deasciifier_targets(ascii_key, borrowed);
        if !filtered.is_empty() {
            writer.add_ascii_mapping(ascii_key.clone(), filtered);
        }
    }
    drop(ascii_groups);

    info!(
        vocab_size = word_to_id.len(),
        general_tokens = domain_totals[0],
        chat_tokens = domain_totals[1],
        formal_tokens = domain_totals[2],
        tech_tokens = domain_totals[3],
        "Pass 1 complete; starting Pass 2 64-shard streaming"
    );

    // =========================================================================
    // PASS 2: Stream WordId N-grams into 64 binary temporary shard files
    // =========================================================================
    let shard_dir = tempfile::tempdir()?;
    let shard_paths: Vec<PathBuf> = (0..NUM_SHARDS)
        .map(|i| shard_dir.path().join(format!("shard_{i:02}.bin")))
        .collect();

    let shards_written_records = {
        let mut shard_writers: Vec<BufWriter<File>> = Vec::with_capacity(NUM_SHARDS);
        for p in &shard_paths {
            shard_writers.push(BufWriter::with_capacity(16 * 1024, File::create(p)?));
        }
        let mut total_records = 0u64;

        total_records += pass2_stream_files(
            &config.general_paths,
            CorpusFormat::LeipzigOrPlain,
            Domain::General,
            &excluded_hashes,
            &word_to_id,
            &mut shard_writers,
        )?;
        total_records += pass2_stream_files(
            &config.formal_paths,
            CorpusFormat::LeipzigOrPlain,
            Domain::Formal,
            &excluded_hashes,
            &word_to_id,
            &mut shard_writers,
        )?;
        total_records += pass2_stream_files(
            &config.chat_paths,
            CorpusFormat::ChatOrTatoeba,
            Domain::Chat,
            &excluded_hashes,
            &word_to_id,
            &mut shard_writers,
        )?;
        total_records += pass2_stream_files(
            &config.tech_paths,
            CorpusFormat::FineWebJsonlOrPlain,
            Domain::Tech,
            &excluded_hashes,
            &word_to_id,
            &mut shard_writers,
        )?;

        // Synthetic TR+EN phrases into Domain::Tech
        total_records += emit_synthetic_phrases_to_shards(
            &synth_phrases,
            &word_to_id,
            &mut shard_writers,
        )?;

        // Offline bootstrap seed sentences
        for s in &seed_sentences {
            total_records += emit_sentence_to_shards(
                s.text,
                s.domain,
                s.weight,
                &word_to_id,
                &mut shard_writers,
            )?;
        }

        for w in &mut shard_writers {
            w.flush()?;
        }
        total_records
    };

    // Free word_to_id map before shard reduction to keep peak RAM minimal.
    drop(word_to_id);

    // =========================================================================
    // REDUCE PHASE: Sequentially sort, aggregate, MKN-smooth & entropy-prune shards 0..63
    // =========================================================================
    let grand_total_tokens = domain_totals.iter().sum::<u64>().max(1) as f64;
    let mut continuation_counts: Vec<u32> = vec![0; word_unigram_totals.len()];

    for path in &shard_paths {
        reduce_single_shard(
            path,
            config,
            &word_unigram_totals,
            grand_total_tokens,
            &mut continuation_counts,
            &mut writer,
        )?;
    }

    // Populate global Kneser-Ney unigram continuation distribution P_KN1(w)
    let total_cont: u64 = continuation_counts.iter().map(|&c| c as u64).sum::<u64>().max(1);
    for (wid, &cont) in continuation_counts.iter().enumerate() {
        let p_cont = (cont as f64) / (total_cont as f64);
        let uni_cnt = word_unigram_totals.get(wid).copied().unwrap_or(1).max(1) as f64;
        let p_uni = uni_cnt / grand_total_tokens;
        let p_kn1 = if cont > 0 {
            0.85 * p_cont + 0.15 * p_uni
        } else {
            p_uni
        };
        writer.set_unigram_kn(wid as u32, encode_prob_q16(p_kn1));
    }
    drop(continuation_counts);

    // Explicitly drop tempdir to remove all 64 shard files before finishing.
    drop(shard_dir);

    let bundle_stats = writer.write_to_dir(&config.out_dir)?;
    info!(
        vocab = bundle_stats.vocab_size,
        bigrams = bundle_stats.bigram_count,
        trigram_keys = bundle_stats.trigram_key_count,
        trigrams = bundle_stats.trigram_entry_count,
        fourgrams = bundle_stats.fourgram_count,
        ascii_keys = bundle_stats.ascii_key_count,
        "Model bundle written successfully"
    );

    Ok(BuildReport {
        bundle_stats,
        domain_token_totals: domain_totals,
        invalid_utf8_lines_dropped: invalid_utf8_dropped,
        shards_written_records,
    })
}

fn pass1_stream_files(
    paths: &[PathBuf],
    format: CorpusFormat,
    domain: Domain,
    excluded_hashes: &HashSet<u64>,
    unigrams: &mut HashMap<String, UnigramAcc>,
    domain_totals: &mut [u64; 4],
) -> Result<u64, BuildError> {
    let mut dropped = 0u64;
    for path in paths {
        let stats: StreamStats = stream_corpus_file(path, format, |sentence| {
            if !excluded_hashes.is_empty() && excluded_hashes.contains(&sentence_hash64(sentence)) {
                return;
            }
            ingest_unigrams_sentence_filtered(
                sentence,
                domain,
                1,
                excluded_hashes,
                unigrams,
                domain_totals,
            );
        })?;
        dropped += stats.invalid_utf8_dropped;
    }
    Ok(dropped)
}

fn ingest_unigrams_sentence(
    sentence: &str,
    domain: Domain,
    weight: u64,
    unigrams: &mut HashMap<String, UnigramAcc>,
    domain_totals: &mut [u64; 4],
) {
    let empty = HashSet::new();
    ingest_unigrams_sentence_filtered(sentence, domain, weight, &empty, unigrams, domain_totals);
}

fn ingest_unigrams_sentence_filtered(
    sentence: &str,
    domain: Domain,
    weight: u64,
    excluded_hashes: &HashSet<u64>,
    unigrams: &mut HashMap<String, UnigramAcc>,
    domain_totals: &mut [u64; 4],
) {
    let d_idx = domain.as_index();
    let also_tech = domain != Domain::Tech && matches_tech_keyword_filter(sentence);
    let tech_idx = Domain::Tech.as_index();
    for seg in clean_sentence_segments(sentence) {
        if !excluded_hashes.is_empty() && excluded_hashes.contains(&sentence_hash64_tokens(&seg)) {
            continue;
        }
        for tok in seg {
            let acc = unigrams.entry(tok.word).or_default();
            acc.counts[d_idx] += weight;
            acc.total_votes += weight;
            if tok.is_proper_hint {
                acc.proper_votes += weight;
            }
            domain_totals[d_idx] += weight;
            if also_tech {
                acc.counts[tech_idx] += weight;
                acc.total_votes += weight;
                domain_totals[tech_idx] += weight;
            }
        }
    }
}

fn pass2_stream_files(
    paths: &[PathBuf],
    format: CorpusFormat,
    domain: Domain,
    excluded_hashes: &HashSet<u64>,
    word_to_id: &HashMap<String, u32>,
    shard_writers: &mut [BufWriter<File>],
) -> Result<u64, BuildError> {
    let mut written = 0u64;
    let mut write_err: Option<io::Error> = None;

    for path in paths {
        stream_corpus_file(path, format, |sentence| {
            if write_err.is_some() {
                return;
            }
            if !excluded_hashes.is_empty() && excluded_hashes.contains(&sentence_hash64(sentence)) {
                return;
            }
            match emit_sentence_to_shards_filtered(
                sentence,
                domain,
                1,
                excluded_hashes,
                word_to_id,
                shard_writers,
            ) {
                Ok(n) => written += n,
                Err(e) => write_err = Some(e),
            }
        })?;
        if let Some(e) = write_err {
            return Err(BuildError::Io(e));
        }
    }
    Ok(written)
}

fn emit_synthetic_phrases_to_shards(
    phrases: &[SyntheticTechPhrase],
    word_to_id: &HashMap<String, u32>,
    shard_writers: &mut [BufWriter<File>],
) -> io::Result<u64> {
    let mut written = 0u64;
    let mask = Domain::Tech.mask_u8();
    for phrase in phrases {
        let ids: Vec<Option<u32>> = phrase
            .tokens
            .iter()
            .map(|t| word_to_id.get(t).copied())
            .collect();
        written += write_id_windows_to_shards(&ids, mask, phrase.weight, shard_writers)?;
    }
    Ok(written)
}

fn emit_sentence_to_shards(
    sentence: &str,
    domain: Domain,
    weight: u32,
    word_to_id: &HashMap<String, u32>,
    shard_writers: &mut [BufWriter<File>],
) -> io::Result<u64> {
    let empty = HashSet::new();
    emit_sentence_to_shards_filtered(sentence, domain, weight, &empty, word_to_id, shard_writers)
}

fn emit_sentence_to_shards_filtered(
    sentence: &str,
    domain: Domain,
    weight: u32,
    excluded_hashes: &HashSet<u64>,
    word_to_id: &HashMap<String, u32>,
    shard_writers: &mut [BufWriter<File>],
) -> io::Result<u64> {
    let mut written = 0u64;
    let mut mask = domain.mask_u8();
    if domain != Domain::Tech && matches_tech_keyword_filter(sentence) {
        mask |= Domain::Tech.mask_u8();
    }
    for seg in clean_sentence_segments(sentence) {
        if !excluded_hashes.is_empty() && excluded_hashes.contains(&sentence_hash64_tokens(&seg)) {
            continue;
        }
        let ids: Vec<Option<u32>> = seg
            .iter()
            .map(|t| word_to_id.get(&t.word).copied())
            .collect();
        written += write_id_windows_to_shards(&ids, mask, weight, shard_writers)?;
    }
    Ok(written)
}

fn write_id_windows_to_shards(
    ids: &[Option<u32>],
    domain_mask: u8,
    weight: u32,
    shard_writers: &mut [BufWriter<File>],
) -> io::Result<u64> {
    let mut written = 0u64;
    let mut run: Vec<u32> = Vec::with_capacity(ids.len());

    for &opt in ids {
        if let Some(id) = opt {
            run.push(id);
        } else {
            written += flush_contiguous_run(&run, domain_mask, weight, shard_writers)?;
            run.clear();
        }
    }
    written += flush_contiguous_run(&run, domain_mask, weight, shard_writers)?;
    Ok(written)
}

fn flush_contiguous_run(
    run: &[u32],
    domain_mask: u8,
    weight: u32,
    shard_writers: &mut [BufWriter<File>],
) -> io::Result<u64> {
    let mut written = 0u64;
    let len = run.len();
    if len < 2 {
        return Ok(0);
    }

    // Bigrams
    for i in 0..(len - 1) {
        let w1 = run[i];
        let w2 = run[i + 1];
        let shard = &mut shard_writers[(w1 as usize) % NUM_SHARDS];
        let mut rec = [0u8; 14];
        rec[0] = TAG_BIGRAM;
        rec[1] = domain_mask;
        rec[2..6].copy_from_slice(&w1.to_le_bytes());
        rec[6..10].copy_from_slice(&w2.to_le_bytes());
        rec[10..14].copy_from_slice(&weight.to_le_bytes());
        shard.write_all(&rec)?;
        written += 1;
    }

    // Trigrams
    if len >= 3 {
        for i in 0..(len - 2) {
            let w1 = run[i];
            let w2 = run[i + 1];
            let w3 = run[i + 2];
            let shard = &mut shard_writers[(w1 as usize) % NUM_SHARDS];
            let mut rec = [0u8; 18];
            rec[0] = TAG_TRIGRAM;
            rec[1] = domain_mask;
            rec[2..6].copy_from_slice(&w1.to_le_bytes());
            rec[6..10].copy_from_slice(&w2.to_le_bytes());
            rec[10..14].copy_from_slice(&w3.to_le_bytes());
            rec[14..18].copy_from_slice(&weight.to_le_bytes());
            shard.write_all(&rec)?;
            written += 1;
        }
    }

    // Fourgrams
    if len >= 4 {
        for i in 0..(len - 3) {
            let w1 = run[i];
            let w2 = run[i + 1];
            let w3 = run[i + 2];
            let w4 = run[i + 3];
            let shard = &mut shard_writers[(w1 as usize) % NUM_SHARDS];
            let mut rec = [0u8; 22];
            rec[0] = TAG_FOURGRAM;
            rec[1] = domain_mask;
            rec[2..6].copy_from_slice(&w1.to_le_bytes());
            rec[6..10].copy_from_slice(&w2.to_le_bytes());
            rec[10..14].copy_from_slice(&w3.to_le_bytes());
            rec[14..18].copy_from_slice(&w4.to_le_bytes());
            rec[18..22].copy_from_slice(&weight.to_le_bytes());
            shard.write_all(&rec)?;
            written += 1;
        }
    }

    Ok(written)
}

/// Estimates Modified Kneser-Ney discounts `(D1, D2, D3+)` from empirical count-of-counts
/// `(n1, n2, n3, n4)` following Chen & Goodman (1998), with safe clamping on small shards.
fn estimate_mkn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
    if n1 == 0 || n2 == 0 {
        return (0.55, 0.95, 1.25);
    }
    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let y = n1_f / (n1_f + 2.0 * n2_f);
    let d1 = (1.0 - 2.0 * y * (n2_f / n1_f)).clamp(0.35, 0.85);
    let d2 = if n3 > 0 {
        (2.0 - 3.0 * y * ((n3 as f64) / n2_f)).clamp(0.65, 1.35)
    } else {
        1.00
    };
    let d3_plus = if n3 > 0 && n4 > 0 {
        (3.0 - 4.0 * y * ((n4 as f64) / (n3 as f64))).clamp(0.85, 1.65)
    } else {
        1.25
    };
    (d1, d2, d3_plus)
}

#[inline]
fn mkn_discount_for(count: u64, d1: f64, d2: f64, d3_plus: f64) -> f64 {
    match count {
        0 => 0.0,
        1 => d1,
        2 => d2,
        _ => d3_plus,
    }
}

fn reduce_single_shard(
    path: &PathBuf,
    config: &BuildConfig,
    word_unigram_totals: &[u64],
    grand_total_tokens: f64,
    continuation_counts: &mut [u32],
    writer: &mut ModelBundleWriter,
) -> io::Result<()> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(());
    }
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let mut bigrams: Vec<(u32, u32, u8, u32)> = Vec::new();
    let mut trigrams: Vec<(u32, u32, u32, u8, u32)> = Vec::new();
    let mut fourgrams: Vec<(u32, u32, u32, u32, u8, u32)> = Vec::new();

    let mut tag_buf = [0u8; 2];
    loop {
        match reader.read_exact(&mut tag_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let tag = tag_buf[0];
        let mask = tag_buf[1];
        match tag {
            TAG_BIGRAM => {
                let mut body = [0u8; 12];
                reader.read_exact(&mut body)?;
                let w1 = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                let w2 = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let wt = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                bigrams.push((w1, w2, mask, wt));
            }
            TAG_TRIGRAM => {
                let mut body = [0u8; 16];
                reader.read_exact(&mut body)?;
                let w1 = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                let w2 = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let w3 = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                let wt = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
                trigrams.push((w1, w2, w3, mask, wt));
            }
            TAG_FOURGRAM => {
                let mut body = [0u8; 20];
                reader.read_exact(&mut body)?;
                let w1 = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                let w2 = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let w3 = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                let w4 = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
                let wt = u32::from_le_bytes([body[16], body[17], body[18], body[19]]);
                fourgrams.push((w1, w2, w3, w4, mask, wt));
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unexpected shard record tag {other}"),
                ));
            }
        }
    }

    reduce_bigrams(
        &mut bigrams,
        config.min_bigram,
        word_unigram_totals,
        grand_total_tokens,
        continuation_counts,
        writer,
    );
    drop(bigrams);

    reduce_trigrams(
        &mut trigrams,
        config.min_trigram,
        word_unigram_totals,
        grand_total_tokens,
        writer,
    );
    drop(trigrams);

    reduce_fourgrams(
        &mut fourgrams,
        config.min_fourgram,
        config.min_fourgram_pmi,
        word_unigram_totals,
        grand_total_tokens,
        writer,
    );

    Ok(())
}

fn reduce_bigrams(
    records: &mut [(u32, u32, u8, u32)],
    min_bigram: u64,
    word_unigram_totals: &[u64],
    grand_total_tokens: f64,
    continuation_counts: &mut [u32],
    writer: &mut ModelBundleWriter,
) {
    if records.is_empty() {
        return;
    }
    records.sort_unstable_by_key(|&(w1, w2, _, _)| (w1, w2));

    // Estimate Modified Kneser-Ney discounts for bigrams on this shard
    let (mut g_n1, mut g_n2, mut g_n3, mut g_n4) = (0u64, 0u64, 0u64, 0u64);
    {
        let mut j = 0usize;
        while j < records.len() {
            let (w1, w2) = (records[j].0, records[j].1);
            let mut cnt = 0u64;
            while j < records.len() && records[j].0 == w1 && records[j].1 == w2 {
                cnt += records[j].3 as u64;
                j += 1;
            }
            if let Some(slot) = continuation_counts.get_mut(w2 as usize) {
                *slot = slot.saturating_add(1);
            }
            match cnt {
                1 => g_n1 += 1,
                2 => g_n2 += 1,
                3 => g_n3 += 1,
                4 => g_n4 += 1,
                _ => {}
            }
        }
    }
    let (d1, d2, d3_plus) = estimate_mkn_discounts(g_n1, g_n2, g_n3, g_n4);

    let mut i = 0usize;
    while i < records.len() {
        let w1 = records[i].0;
        let mut ctx_total = 0u64;
        let (mut c_n1, mut c_n2, mut c_n3p) = (0u64, 0u64, 0u64);
        let mut raw_entries: Vec<(u32, u64, u16)> = Vec::new();

        while i < records.len() && records[i].0 == w1 {
            let w2 = records[i].1;
            let mut count = 0u64;
            let mut flags = 0u16;
            while i < records.len() && records[i].0 == w1 && records[i].1 == w2 {
                count += records[i].3 as u64;
                flags |= records[i].2 as u16;
                i += 1;
            }
            ctx_total += count;
            match count {
                1 => c_n1 += 1,
                2 => c_n2 += 1,
                _ => c_n3p += 1,
            }
            raw_entries.push((w2, count, flags));
        }

        if ctx_total == 0 {
            continue;
        }
        let ctx_f = ctx_total as f64;
        let mut gamma =
            ((d1 * (c_n1 as f64) + d2 * (c_n2 as f64) + d3_plus * (c_n3p as f64)) / ctx_f)
                .clamp(0.02, 0.98);

        // Compute discounted MKN probability alpha_2(w2 | w1) and apply count + relative-entropy pruning
        let mut kept: Vec<(u32, u64, f64, f64, u16)> = Vec::new();
        for (w2, count, flags) in raw_entries {
            let disc = mkn_discount_for(count, d1, d2, d3_plus);
            let alpha = ((count as f64 - disc).max(0.05)) / ctx_f;
            if count < min_bigram {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            let uni_w2 = word_unigram_totals
                .get(w2 as usize)
                .copied()
                .unwrap_or(1)
                .max(1) as f64;
            let p_w2 = (uni_w2 / grand_total_tokens).max(1e-8);
            let backoff_p = (gamma * p_w2).max(1e-9);
            // Relative entropy (KL) contribution in bits
            let delta_h = (count as f64) * ((alpha + backoff_p) / backoff_p).log2();
            // Prune low-count accidental co-occurrences of very common unigrams unless count >= min_bigram + 2
            if count == min_bigram && min_bigram >= 2 && delta_h < 0.85 {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            kept.push((w2, count, alpha, delta_h, flags));
        }

        if kept.is_empty() {
            writer.set_bigram_backoff(w1, encode_backoff_q16(1.0));
            continue;
        }

        // Rank by discounted MKN probability (breaking ties by relative entropy contribution)
        kept.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });

        if kept.len() > MAX_BIGRAMS_PER_W1 {
            for &(_, _, pruned_alpha, _, _) in &kept[MAX_BIGRAMS_PER_W1..] {
                gamma = (gamma + pruned_alpha).min(0.995);
            }
            kept.truncate(MAX_BIGRAMS_PER_W1);
        }

        writer.set_bigram_backoff(w1, encode_backoff_q16(gamma));

        for (w2, _cnt, alpha, _dh, flags) in kept {
            writer.add_bigram(BigramInput {
                w1,
                next_word: w2,
                score_q16: encode_prob_q16(alpha),
                domain_flags: flags,
            });
        }
    }
}

fn reduce_trigrams(
    records: &mut [(u32, u32, u32, u8, u32)],
    min_trigram: u64,
    word_unigram_totals: &[u64],
    grand_total_tokens: f64,
    writer: &mut ModelBundleWriter,
) {
    if records.is_empty() {
        return;
    }
    records.sort_unstable_by_key(|&(w1, w2, w3, _, _)| (w1, w2, w3));

    let (mut g_n1, mut g_n2, mut g_n3, mut g_n4) = (0u64, 0u64, 0u64, 0u64);
    {
        let mut j = 0usize;
        while j < records.len() {
            let (w1, w2, w3) = (records[j].0, records[j].1, records[j].2);
            let mut cnt = 0u64;
            while j < records.len()
                && records[j].0 == w1
                && records[j].1 == w2
                && records[j].2 == w3
            {
                cnt += records[j].4 as u64;
                j += 1;
            }
            match cnt {
                1 => g_n1 += 1,
                2 => g_n2 += 1,
                3 => g_n3 += 1,
                4 => g_n4 += 1,
                _ => {}
            }
        }
    }
    let (d1, d2, d3_plus) = estimate_mkn_discounts(g_n1, g_n2, g_n3, g_n4);

    let mut i = 0usize;
    while i < records.len() {
        let w1 = records[i].0;
        let w2 = records[i].1;
        let mut ctx_total = 0u64;
        let (mut c_n1, mut c_n2, mut c_n3p) = (0u64, 0u64, 0u64);
        let mut raw_entries: Vec<(u32, u64, u16)> = Vec::new();

        while i < records.len() && records[i].0 == w1 && records[i].1 == w2 {
            let w3 = records[i].2;
            let mut count = 0u64;
            let mut flags = 0u16;
            while i < records.len()
                && records[i].0 == w1
                && records[i].1 == w2
                && records[i].2 == w3
            {
                count += records[i].4 as u64;
                flags |= records[i].3 as u16;
                i += 1;
            }
            ctx_total += count;
            match count {
                1 => c_n1 += 1,
                2 => c_n2 += 1,
                _ => c_n3p += 1,
            }
            raw_entries.push((w3, count, flags));
        }

        if ctx_total == 0 {
            continue;
        }
        let ctx_f = ctx_total as f64;
        let mut gamma =
            ((d1 * (c_n1 as f64) + d2 * (c_n2 as f64) + d3_plus * (c_n3p as f64)) / ctx_f)
                .clamp(0.02, 0.98);

        let mut kept: Vec<(u32, u64, f64, f64, u16)> = Vec::new();
        for (w3, count, flags) in raw_entries {
            let disc = mkn_discount_for(count, d1, d2, d3_plus);
            let alpha = ((count as f64 - disc).max(0.05)) / ctx_f;
            if count < min_trigram {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            let uni_w3 = word_unigram_totals
                .get(w3 as usize)
                .copied()
                .unwrap_or(1)
                .max(1) as f64;
            let p_w3 = (uni_w3 / grand_total_tokens).max(1e-8);
            let backoff_p = (gamma * p_w3).max(1e-9);
            let delta_h = (count as f64) * ((alpha + backoff_p) / backoff_p).log2();
            if count == min_trigram && min_trigram >= 3 && delta_h < 1.25 {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            kept.push((w3, count, alpha, delta_h, flags));
        }

        if kept.is_empty() {
            continue;
        }
        kept.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        if kept.len() > MAX_TRIGRAMS_PER_CTX {
            for &(_, _, pruned_alpha, _, _) in &kept[MAX_TRIGRAMS_PER_CTX..] {
                gamma = (gamma + pruned_alpha).min(0.995);
            }
            kept.truncate(MAX_TRIGRAMS_PER_CTX);
        }

        writer.set_trigram_backoff(w1, w2, encode_backoff_q16(gamma));

        for (w3, _cnt, alpha, _dh, flags) in kept {
            writer.add_trigram(TrigramInput {
                w1,
                w2,
                next_word: w3,
                score_q16: encode_prob_q16(alpha),
                domain_flags: flags,
            });
        }
    }
}

fn reduce_fourgrams(
    records: &mut [(u32, u32, u32, u32, u8, u32)],
    min_fourgram: u64,
    min_pmi: f64,
    word_unigram_totals: &[u64],
    grand_total_tokens: f64,
    writer: &mut ModelBundleWriter,
) {
    if records.is_empty() {
        return;
    }
    records.sort_unstable_by_key(|&(w1, w2, w3, w4, _, _)| (w1, w2, w3, w4));

    let (mut g_n1, mut g_n2, mut g_n3, mut g_n4) = (0u64, 0u64, 0u64, 0u64);
    {
        let mut j = 0usize;
        while j < records.len() {
            let (w1, w2, w3, w4) = (records[j].0, records[j].1, records[j].2, records[j].3);
            let mut cnt = 0u64;
            while j < records.len()
                && records[j].0 == w1
                && records[j].1 == w2
                && records[j].2 == w3
                && records[j].3 == w4
            {
                cnt += records[j].5 as u64;
                j += 1;
            }
            match cnt {
                1 => g_n1 += 1,
                2 => g_n2 += 1,
                3 => g_n3 += 1,
                4 => g_n4 += 1,
                _ => {}
            }
        }
    }
    let (d1, d2, d3_plus) = estimate_mkn_discounts(g_n1, g_n2, g_n3, g_n4);

    let mut i = 0usize;
    while i < records.len() {
        let w1 = records[i].0;
        let w2 = records[i].1;
        let w3 = records[i].2;
        let mut ctx_total = 0u64;
        let (mut c_n1, mut c_n2, mut c_n3p) = (0u64, 0u64, 0u64);
        let mut raw_entries: Vec<(u32, u64, u16)> = Vec::new();

        while i < records.len()
            && records[i].0 == w1
            && records[i].1 == w2
            && records[i].2 == w3
        {
            let w4 = records[i].3;
            let mut count = 0u64;
            let mut flags = 0u16;
            while i < records.len()
                && records[i].0 == w1
                && records[i].1 == w2
                && records[i].2 == w3
                && records[i].3 == w4
            {
                count += records[i].5 as u64;
                flags |= records[i].4 as u16;
                i += 1;
            }
            ctx_total += count;
            match count {
                1 => c_n1 += 1,
                2 => c_n2 += 1,
                _ => c_n3p += 1,
            }
            raw_entries.push((w4, count, flags));
        }

        if ctx_total == 0 {
            continue;
        }
        let ctx_f = ctx_total as f64;
        let mut gamma =
            ((d1 * (c_n1 as f64) + d2 * (c_n2 as f64) + d3_plus * (c_n3p as f64)) / ctx_f)
                .clamp(0.02, 0.98);

        let mut kept: Vec<(u32, u64, f64, f64, u16)> = Vec::new();
        for (w4, cnt, flags) in raw_entries {
            let disc = mkn_discount_for(cnt, d1, d2, d3_plus);
            let alpha = ((cnt as f64 - disc).max(0.05)) / ctx_f;
            if cnt < min_fourgram {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            let p_cond = (cnt as f64) / ctx_f;
            let unigram_w4 = word_unigram_totals
                .get(w4 as usize)
                .copied()
                .unwrap_or(1)
                .max(1) as f64;
            let p_w4 = (unigram_w4 / grand_total_tokens).max(1e-9);
            let pmi = (p_cond / p_w4).log2();
            let backoff_p = (gamma * p_w4).max(1e-9);
            let delta_h = (cnt as f64) * ((alpha + backoff_p) / backoff_p).log2();
            if pmi < min_pmi || (cnt == min_fourgram && min_fourgram >= 3 && delta_h < 1.50) {
                gamma = (gamma + alpha).min(0.995);
                continue;
            }
            kept.push((w4, cnt, alpha, delta_h, flags));
        }

        if kept.is_empty() {
            continue;
        }

        kept.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        if kept.len() > MAX_FOURGRAMS_PER_CTX {
            for &(_, _, pruned_alpha, _, _) in &kept[MAX_FOURGRAMS_PER_CTX..] {
                gamma = (gamma + pruned_alpha).min(0.995);
            }
            kept.truncate(MAX_FOURGRAMS_PER_CTX);
        }

        writer.set_fourgram_backoff(w1, w2, w3, encode_backoff_q16(gamma));

        for (w4, _cnt, alpha, _dh, flags) in kept {
            writer.add_fourgram(FourgramInput {
                w1,
                w2,
                w3,
                next_word: w4,
                score_q16: encode_prob_q16(alpha),
                domain_flags: flags,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_format::ModelBundleReader;
    use tempfile::{tempdir, NamedTempFile};

    #[test]
    fn sharded_64_pass_counts_bigrams_trigrams_fourgrams_accurately() {
        let mut corpus_file = NamedTempFile::new().unwrap();
        for _ in 0..12 {
            writeln!(corpus_file, "1\tBugün hava çok güzel oldu.").unwrap();
        }
        for _ in 0..8 {
            writeln!(corpus_file, "2\tBilgilerinize sunarım saygılarımla.").unwrap();
        }
        corpus_file.flush().unwrap();

        let out_dir = tempdir().unwrap();
        let cfg = BuildConfig {
            general_paths: vec![corpus_file.path().to_path_buf()],
            out_dir: out_dir.path().to_path_buf(),
            min_unigram: 1,
            min_bigram: 5,
            min_trigram: 5,
            min_fourgram: 5,
            min_fourgram_pmi: 0.1,
            ..BuildConfig::default()
        };

        let report = build_model_bundle(&cfg).expect("build bundle");
        assert!(report.shards_written_records > 0);
        assert!(report.bundle_stats.bigram_count > 0);
        assert!(report.bundle_stats.trigram_entry_count > 0);
        assert!(report.bundle_stats.fourgram_count > 0);

        let reader = ModelBundleReader::open(out_dir.path()).expect("open bundle");
        let id_bugun = reader.lookup_lexicon("bugün").unwrap().word_id;
        let id_hava = reader.lookup_lexicon("hava").unwrap().word_id;
        let id_cok = reader.lookup_lexicon("çok").unwrap().word_id;
        let id_guzel = reader.lookup_lexicon("güzel").unwrap().word_id;
        let id_oldu = reader.lookup_lexicon("oldu").unwrap().word_id;

        let bi = reader.bigrams(id_bugun);
        assert!(bi.iter().any(|e| e.next_word == id_hava));

        let tri = reader.trigrams(id_bugun, id_hava);
        assert!(tri.iter().any(|e| e.next_word == id_cok));

        let fg = reader.fourgrams(id_bugun, id_hava, id_cok);
        assert!(fg.iter().any(|e| e.next_word == id_guzel));

        let tri2 = reader.trigrams(id_cok, id_guzel);
        assert!(tri2.iter().any(|e| e.next_word == id_oldu));
    }

    #[test]
    fn zemberek_and_tech_terms_and_multidomain_files_integrate_cleanly() {
        let mut zemberek = NamedTempFile::new().unwrap();
        writeln!(zemberek, "# Apache-2.0 Zemberek sample").unwrap();
        writeln!(zemberek, "kelebek [P:Noun]").unwrap();
        writeln!(zemberek, "kitaplık [P:Noun]").unwrap();
        zemberek.flush().unwrap();

        let mut tech_terms = NamedTempFile::new().unwrap();
        writeln!(tech_terms, "# extra tech terms").unwrap();
        writeln!(tech_terms, "hypervisorx").unwrap();
        tech_terms.flush().unwrap();

        let mut chat = NamedTempFile::new().unwrap();
        writeln!(chat, "10\teng\tHello world should be skipped").unwrap();
        writeln!(chat, "11\ttur\tMerhaba nasılsın bugün çok güzel").unwrap();
        writeln!(chat, "12\ttur\tMerhaba nasılsın bugün çok güzel").unwrap();
        chat.flush().unwrap();

        let out_dir = tempdir().unwrap();
        let cfg = BuildConfig {
            chat_paths: vec![chat.path().to_path_buf()],
            zemberek_dict: Some(zemberek.path().to_path_buf()),
            tech_terms_path: Some(tech_terms.path().to_path_buf()),
            out_dir: out_dir.path().to_path_buf(),
            min_unigram: 1,
            min_bigram: 2,
            min_trigram: 2,
            min_fourgram: 2,
            ..BuildConfig::default()
        };

        build_model_bundle(&cfg).expect("build bundle");
        let reader = ModelBundleReader::open(out_dir.path()).expect("open bundle");
        assert!(reader.lookup_lexicon("kelebek").is_some());
        assert!(reader.lookup_lexicon("kitaplık").is_some());
        assert!(reader.lookup_lexicon("hypervisorx").is_some());
        assert!(reader.lookup_lexicon("hypervisorx'ı").is_some() || reader.lookup_lexicon("hypervisorx'i").is_some() || reader.lookup_lexicon("hypervisorx'u").is_some());
        // Non-Turkish Tatoeba line skipped
        assert!(reader.lookup_lexicon("hello").is_none());
    }
}
