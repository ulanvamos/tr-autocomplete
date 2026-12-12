//! Strict 4-gate Data QA verification (`--verify <model-dir>`) for built model bundles.
//!
//! Gates:
//! 1. **OOV coverage**: Held-out 4-domain Turkish sentences (`>= 85%` coverage required).
//! 2. **Zero-noise audit**: Iterates EVERY key in `tr_lexicon.fst` and `tr_ascii.fst` and fails
//!    immediately on any mojibake (`þ, ý, ð, Þ, Ý, Ð`), combining dot (`\u{0307}`), 11-digit PII
//!    sequence, URL fragment (`http`, `www.`), or profanity violation.
//! 3. **Context disambiguation**:
//!    - `"çok güzel "` -> `oldu` scores strictly higher than `öldü`
//!    - `"trafik kazasında "` -> `öldü` scores strictly higher than `oldu`
//!    - `"bilgilerinize "` in `Email` (`DOMAIN_FORMAL`) -> `sunarım` is `#1`
//! 4. **Tech apostrophe prefix check**: `"docker'"` returns `docker'ı`/`docker'da` and `"pr'"`
//!    returns `pr'ı` in `< 1 ms`.

use std::path::Path;
use std::time::{Duration, Instant};

use core_types::{tokenize_turkish_lower, AppCategory};
use model_format::{domain_flag_for, ModelBundleReader, ModelFormatError};
use thiserror::Error;

use crate::clean::{
    has_combining_dot, has_eleven_digit_sequence, has_mojibake, is_profane_word, is_url_fragment,
};

/// Minimum required OOV coverage percentage on the held-out 4-domain evaluation set.
pub const MIN_COVERAGE_PCT: f64 = 85.0;

/// Maximum allowed latency for Gate 4 tech apostrophe prefix queries.
pub const MAX_TECH_PREFIX_LATENCY: Duration = Duration::from_millis(1);

/// Errors emitted when a model bundle fails QA verification.
#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("failed to open model bundle: {0}")]
    ModelFormat(#[from] ModelFormatError),
    #[error("Gate 1 (OOV coverage) failed: {actual:.2}% < {required:.2}% (OOV tokens: {oov_sample:?})")]
    LowCoverage {
        actual: f64,
        required: f64,
        oov_sample: Vec<String>,
    },
    #[error("Gate 2 (Zero-noise audit) failed in {fst_name} on key '{key}': {reason}")]
    NoiseDetected {
        fst_name: &'static str,
        key: String,
        reason: String,
    },
    #[error("Gate 3 (Context disambiguation) failed: {0}")]
    ContextDisambiguation(String),
    #[error("Gate 4 (Tech apostrophe check) failed: {0}")]
    TechApostrophe(String),
}

/// Summary report returned on a passing `--verify` run.
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub vocab_size: usize,
    pub lexicon_keys_audited: usize,
    pub ascii_keys_audited: usize,
    pub coverage_pct: f64,
    pub covered_tokens: usize,
    pub total_tokens: usize,
    pub docker_prefix_us: u128,
    pub pr_prefix_us: u128,
}

/// Runs all 4 strict QA gates on the model bundle located in `model_dir`.
pub fn verify_model_dir(model_dir: &Path) -> Result<VerifyReport, VerifyError> {
    let reader = ModelBundleReader::open(model_dir)?;

    // Gate 1: Held-out 4-domain OOV coverage
    let (covered_tokens, total_tokens, oov_sample) = run_gate1_oov_coverage(&reader);
    let coverage_pct = if total_tokens == 0 {
        0.0
    } else {
        (covered_tokens as f64) * 100.0 / (total_tokens as f64)
    };
    if coverage_pct < MIN_COVERAGE_PCT {
        return Err(VerifyError::LowCoverage {
            actual: coverage_pct,
            required: MIN_COVERAGE_PCT,
            oov_sample,
        });
    }

    // Gate 2: Exhaustive zero-noise audit over tr_lexicon.fst and tr_ascii.fst
    let (lexicon_keys_audited, ascii_keys_audited) = run_gate2_zero_noise_audit(&reader)?;

    // Gate 3: Context disambiguation checks
    run_gate3_context_disambiguation(&reader)?;

    // Gate 4: Tech apostrophe prefix lookup + latency check (< 1 ms)
    let (docker_prefix_us, pr_prefix_us) = run_gate4_tech_apostrophe(&reader)?;

    Ok(VerifyReport {
        vocab_size: reader.vocab_size(),
        lexicon_keys_audited,
        ascii_keys_audited,
        coverage_pct,
        covered_tokens,
        total_tokens,
        docker_prefix_us,
        pr_prefix_us,
    })
}

/// Held-out 4-domain Turkish evaluation sentences.
const HELDOUT_SENTENCES: &[(&str, &str)] = &[
    // General
    ("general", "Bugün İstanbul'da hava çok güzel ve sokaklar sakin."),
    ("general", "Yeni kitabı okudum, şehrin merkezinde kahve içtik."),
    ("general", "Türkçe klavye ile hızlı ve doğru metin yazmak kolay."),
    ("general", "Güncelleme sonrasında sistem performansı ve güvenlik arttı."),
    // Chat
    ("chat", "Merhaba nasılsın, bugün her şey çok güzel oldu."),
    ("chat", "Tamamdır görüşürüz, birazdan geliyorum teşekkürler."),
    ("chat", "İyi akşamlar hocam, kolay gelsin sıkıntı yok."),
    ("chat", "Bi şey soracağım, yarın sabah erken geleceğim."),
    // Formal / Email
    ("formal", "Güncel raporu bilgilerinize sunarım, saygılarımla."),
    ("formal", "Toplantı notlarını iletiyorum, geri dönüşünüzü bekliyorum."),
    ("formal", "İyi çalışmalar dilerim, belgeleri ek olarak paylaşıyorum."),
    ("formal", "Sürücü trafik kazasında öldü ve yolcu hastanede hayatını kaybetti."),
    // Tech / TR+EN
    ("tech", "Docker'ı ayağa kaldırdım, PR'ı merge edelim."),
    ("tech", "API'nin latency değerini debug ediyorum ve cache'i temizledik."),
    ("tech", "Commit attım, branch'i refactor edelim sonra deploy ettik."),
    ("tech", "Database'de index ekledim, pipeline'ı yeniden çalıştırdım."),
];

fn run_gate1_oov_coverage(reader: &ModelBundleReader) -> (usize, usize, Vec<String>) {
    let mut covered = 0usize;
    let mut total = 0usize;
    let mut oov = Vec::new();

    for &(_domain, sentence) in HELDOUT_SENTENCES {
        for tok in tokenize_turkish_lower(sentence) {
            total += 1;
            if reader.lookup_lexicon(&tok).is_some() {
                covered += 1;
            } else if oov.len() < 20 && !oov.contains(&tok) {
                oov.push(tok);
            }
        }
    }

    (covered, total, oov)
}

fn run_gate2_zero_noise_audit(reader: &ModelBundleReader) -> Result<(usize, usize), VerifyError> {
    // 2a. Audit EVERY key in tr_lexicon.fst
    let mut lex_count = 0usize;
    let mut lex_violation: Option<(String, String)> = None;

    reader.for_each_prefix("", usize::MAX, |key, _meta| {
        lex_count += 1;
        if let Some(reason) = audit_lexicon_key(key) {
            lex_violation = Some((key.to_owned(), reason));
            return false;
        }
        true
    });

    if let Some((key, reason)) = lex_violation {
        return Err(VerifyError::NoiseDetected {
            fst_name: "tr_lexicon.fst",
            key,
            reason,
        });
    }

    // 2b. Audit EVERY key in tr_ascii.fst via full FST automaton DFS traversal
    let mut ascii_count = 0usize;
    let mut ascii_violation: Option<(String, String)> = None;

    for_each_ascii_fst_key(reader, |key| {
        ascii_count += 1;
        if let Some(reason) = audit_ascii_key_and_targets(reader, key) {
            ascii_violation = Some((key.to_owned(), reason));
            return false;
        }
        true
    });

    if let Some((key, reason)) = ascii_violation {
        return Err(VerifyError::NoiseDetected {
            fst_name: "tr_ascii.fst",
            key,
            reason,
        });
    }

    // Explicit regression check for dangerous `sik` collision:
    // lexicon must NOT contain profane `sik`, and deasciifier for `sik` must only return clean words.
    if reader.lookup_lexicon("sik").is_some() {
        return Err(VerifyError::NoiseDetected {
            fst_name: "tr_lexicon.fst",
            key: "sik".into(),
            reason: "profanity blocklist violation".into(),
        });
    }
    let sik_targets = reader.deasciify_candidates("sik");
    for cand in &sik_targets {
        if is_profane_word(cand.word) {
            return Err(VerifyError::NoiseDetected {
                fst_name: "tr_ascii.fst",
                key: "sik".into(),
                reason: format!("maps to blocked profane target '{}'", cand.word),
            });
        }
    }

    Ok((lex_count, ascii_count))
}

fn audit_lexicon_key(key: &str) -> Option<String> {
    if has_mojibake(key) {
        return Some("contains mojibake character".into());
    }
    if has_combining_dot(key) {
        return Some("contains stray combining dot U+0307".into());
    }
    if has_eleven_digit_sequence(key) {
        return Some("contains 11-digit PII number sequence".into());
    }
    if is_url_fragment(key) {
        return Some("contains URL fragment".into());
    }
    if is_profane_word(key) {
        return Some("matches profanity blocklist".into());
    }
    None
}

fn audit_ascii_key_and_targets(reader: &ModelBundleReader, key: &str) -> Option<String> {
    if has_mojibake(key) {
        return Some("contains mojibake character".into());
    }
    if has_combining_dot(key) {
        return Some("contains stray combining dot U+0307".into());
    }
    if has_eleven_digit_sequence(key) {
        return Some("contains 11-digit PII number sequence".into());
    }
    if is_url_fragment(key) {
        return Some("contains URL fragment".into());
    }

    let targets = reader.deasciify_candidates(key);
    if targets.is_empty() {
        return Some("has zero resolved targets in tr_ascii_targets.bin".into());
    }
    for cand in &targets {
        if let Some(reason) = audit_lexicon_key(cand.word) {
            return Some(format!("target '{}' failed audit: {reason}", cand.word));
        }
    }
    // If an ASCII-folded key itself collides with a profanity spelling (e.g. `sik` -> `sık`),
    // ensure it strictly maps ONLY to clean Turkish diacritic targets (`word != key`).
    if is_profane_word(key) && targets.iter().any(|t| t.word == key) {
        return Some("profane ASCII key maps to profane identity target".into());
    }
    None
}

/// Traverses EVERY key stored in `reader.ascii_fst()` in lexicographical byte order via
/// DFS over the underlying raw FST automaton (bounded depth <= max key length).
fn for_each_ascii_fst_key<F>(reader: &ModelBundleReader, mut callback: F)
where
    F: FnMut(&str) -> bool,
{
    let raw_fst = reader.ascii_fst().as_fst();
    let mut key_buf: Vec<u8> = Vec::with_capacity(64);
    let root = raw_fst.root();
    if root.is_final() && !callback("") {
        return;
    }
    let mut stack: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(64);
    let root_edges: Vec<(u8, usize)> = root.transitions().map(|t| (t.inp, t.addr)).collect();
    stack.push((0, root_edges));

    while let Some((idx, edges)) = stack.last_mut() {
        if *idx < edges.len() {
            let (inp, addr) = edges[*idx];
            *idx += 1;
            key_buf.push(inp);
            let next_node = raw_fst.node(addr);
            if next_node.is_final() {
                if let Ok(key_str) = std::str::from_utf8(&key_buf) {
                    if !callback(key_str) {
                        return;
                    }
                }
            }
            let child_edges: Vec<(u8, usize)> =
                next_node.transitions().map(|t| (t.inp, t.addr)).collect();
            stack.push((0, child_edges));
        } else {
            stack.pop();
            key_buf.pop();
        }
    }
}

fn score_next_word(
    reader: &ModelBundleReader,
    context: &[&str],
    candidate: &str,
    app: AppCategory,
) -> Option<u64> {
    let cand_meta = reader.lookup_lexicon(candidate)?;
    let cand_id = cand_meta.word_id;
    let domain_bit = domain_flag_for(app);

    let mut total_score = cand_meta.score_for(app) as u64;

    if context.len() >= 2 {
        if let (Some(m1), Some(m2)) = (
            reader.lookup_lexicon(context[context.len() - 2]),
            reader.lookup_lexicon(context[context.len() - 1]),
        ) {
            if let Some(tri) = reader
                .trigrams(m1.word_id, m2.word_id)
                .iter()
                .find(|e| e.next_word == cand_id)
            {
                let bonus = if (tri.domain_flags & domain_bit) != 0 {
                    20_000
                } else {
                    0
                };
                total_score += (tri.score_q16 as u64) * 16 + bonus;
            }
        }
    }

    if let Some(&last_word) = context.last() {
        if let Some(m_last) = reader.lookup_lexicon(last_word) {
            if let Some(bi) = reader
                .bigrams(m_last.word_id)
                .iter()
                .find(|e| e.next_word == cand_id)
            {
                let bonus = if (bi.domain_flags & domain_bit) != 0 {
                    5_000
                } else {
                    0
                };
                total_score += (bi.score_q16 as u64) * 4 + bonus;
            }
        }
    }

    Some(total_score)
}

fn run_gate3_context_disambiguation(reader: &ModelBundleReader) -> Result<(), VerifyError> {
    // 3a. After "çok güzel " -> "oldu" MUST outscore "öldü"
    let oldu_happy = score_next_word(reader, &["çok", "güzel"], "oldu", AppCategory::Chat)
        .ok_or_else(|| {
            VerifyError::ContextDisambiguation("'oldu' missing from lexicon".into())
        })?;
    let oldu_sad_in_happy = score_next_word(reader, &["çok", "güzel"], "öldü", AppCategory::Chat)
        .ok_or_else(|| {
            VerifyError::ContextDisambiguation("'öldü' missing from lexicon".into())
        })?;
    if oldu_happy <= oldu_sad_in_happy {
        return Err(VerifyError::ContextDisambiguation(format!(
            "after 'çok güzel ': expected 'oldu' ({oldu_happy}) > 'öldü' ({oldu_sad_in_happy})"
        )));
    }

    // 3b. After "trafik kazasında " -> "öldü" MUST outscore "oldu"
    let oldu_in_crash = score_next_word(
        reader,
        &["trafik", "kazasında"],
        "oldu",
        AppCategory::General,
    )
    .ok_or_else(|| VerifyError::ContextDisambiguation("'oldu' missing from lexicon".into()))?;
    let olume_in_crash = score_next_word(
        reader,
        &["trafik", "kazasında"],
        "öldü",
        AppCategory::General,
    )
    .ok_or_else(|| VerifyError::ContextDisambiguation("'öldü' missing from lexicon".into()))?;
    if olume_in_crash <= oldu_in_crash {
        return Err(VerifyError::ContextDisambiguation(format!(
            "after 'trafik kazasında ': expected 'öldü' ({olume_in_crash}) > 'oldu' ({oldu_in_crash})"
        )));
    }

    // 3c. After "bilgilerinize " in Email (DOMAIN_FORMAL) -> "sunarım" MUST be #1
    let bilg_meta = reader.lookup_lexicon("bilgilerinize").ok_or_else(|| {
        VerifyError::ContextDisambiguation("'bilgilerinize' missing from lexicon".into())
    })?;
    let formal_bit = domain_flag_for(AppCategory::Email);
    let bigrams = reader.bigrams(bilg_meta.word_id);
    if bigrams.is_empty() {
        return Err(VerifyError::ContextDisambiguation(
            "no bigram continuations found after 'bilgilerinize'".into(),
        ));
    }

    let top = bigrams
        .iter()
        .max_by_key(|b| {
            let domain_bonus = if (b.domain_flags & formal_bit) != 0 {
                100_000u64
            } else {
                0
            };
            let word_formal = reader
                .word(b.next_word)
                .and_then(|w| reader.lookup_lexicon(w))
                .map_or(0u64, |m| m.score_for(AppCategory::Email) as u64);
            domain_bonus + (b.score_q16 as u64) * 16 + word_formal
        })
        .and_then(|b| reader.word(b.next_word))
        .unwrap_or("<invalid>");

    if top != "sunarım" {
        return Err(VerifyError::ContextDisambiguation(format!(
            "after 'bilgilerinize ' in Email: expected #1 to be 'sunarım', got '{top}'"
        )));
    }

    Ok(())
}

fn run_gate4_tech_apostrophe(reader: &ModelBundleReader) -> Result<(u128, u128), VerifyError> {
    let t0 = Instant::now();
    let docker_hits = reader.prefix_search_top_k("docker'", AppCategory::Tech, 16, 64);
    let docker_elapsed = t0.elapsed();

    let has_docker_acc = docker_hits
        .iter()
        .any(|(w, m)| w == "docker'ı" && m.is_tech_synthetic() && m.has_apostrophe());
    let has_docker_loc = docker_hits
        .iter()
        .any(|(w, m)| w == "docker'da" && m.is_tech_synthetic() && m.has_apostrophe());
    if !has_docker_acc || !has_docker_loc {
        return Err(VerifyError::TechApostrophe(format!(
            "prefix 'docker\\'' missing expected forms ('docker\\'ı', 'docker\\'da'); got: {:?}",
            docker_hits.iter().map(|(w, _)| w).collect::<Vec<_>>()
        )));
    }
    if docker_elapsed >= MAX_TECH_PREFIX_LATENCY {
        return Err(VerifyError::TechApostrophe(format!(
            "prefix 'docker\\'' took {:?} (>= 1 ms)",
            docker_elapsed
        )));
    }

    let t1 = Instant::now();
    let pr_hits = reader.prefix_search_top_k("pr'", AppCategory::Tech, 16, 64);
    let pr_elapsed = t1.elapsed();

    let has_pr_acc = pr_hits
        .iter()
        .any(|(w, m)| w == "pr'ı" && m.is_tech_synthetic() && m.has_apostrophe());
    if !has_pr_acc {
        return Err(VerifyError::TechApostrophe(format!(
            "prefix 'pr\\'' missing expected form 'pr\\'ı'; got: {:?}",
            pr_hits.iter().map(|(w, _)| w).collect::<Vec<_>>()
        )));
    }
    if pr_elapsed >= MAX_TECH_PREFIX_LATENCY {
        return Err(VerifyError::TechApostrophe(format!(
            "prefix 'pr\\'' took {:?} (>= 1 ms)",
            pr_elapsed
        )));
    }

    Ok((docker_elapsed.as_micros(), pr_elapsed.as_micros()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sharded::{build_model_bundle, BuildConfig};
    use model_format::{ModelBundleWriter, VocabEntry};
    use tempfile::tempdir;

    #[test]
    fn bootstrap_seed_and_verify_roundtrip_passes_all_gates() {
        let dir = tempdir().unwrap();
        let cfg = BuildConfig {
            out_dir: dir.path().to_path_buf(),
            bootstrap_seed: true,
            min_unigram: 1,
            min_bigram: 2,
            min_trigram: 2,
            min_fourgram: 2,
            ..BuildConfig::default()
        };

        build_model_bundle(&cfg).expect("bootstrap seed build");
        let report = verify_model_dir(dir.path()).expect("verify must pass all 4 QA gates");
        assert!(report.coverage_pct >= MIN_COVERAGE_PCT);
        assert!(report.lexicon_keys_audited > 1000);
        assert!(report.ascii_keys_audited > 50);
        assert!(report.docker_prefix_us < 1_000);
        assert!(report.pr_prefix_us < 1_000);
    }

    #[test]
    fn verify_rejects_mojibake_and_profanity_in_lexicon() {
        for bad_word in [
            "þeker",
            "i\u{0307}stanbul",
            "tc12345678901",
            "www.example.com",
            "http://example.com",
            "sik",
        ] {
            let dir = tempdir().unwrap();
            let mut w = ModelBundleWriter::new();
            w.add_word(VocabEntry {
                word: bad_word.into(),
                general_ppm: 500,
                chat_ppm: 500,
                formal_ppm: 500,
                tech_ppm: 500,
                flags: 0,
            })
            .unwrap();
            w.write_to_dir(dir.path()).unwrap();

            let reader = ModelBundleReader::open(dir.path()).unwrap();
            let res = run_gate2_zero_noise_audit(&reader);
            assert!(
                matches!(res, Err(VerifyError::NoiseDetected { .. })),
                "expected Gate 2 to reject '{bad_word}', got {res:?}"
            );
        }
    }

    #[test]
    fn bootstrap_seed_deasciifier_collisions_and_clean_sik() {
        let dir = tempdir().unwrap();
        let cfg = BuildConfig {
            out_dir: dir.path().to_path_buf(),
            bootstrap_seed: true,
            min_unigram: 1,
            min_bigram: 2,
            min_trigram: 2,
            min_fourgram: 2,
            ..BuildConfig::default()
        };
        build_model_bundle(&cfg).expect("build");
        let reader = ModelBundleReader::open(dir.path()).expect("open");

        // `sik` must NOT exist in lexicon; deasciifier must return `sık` and never `sik`
        assert!(reader.lookup_lexicon("sik").is_none());
        let sik_cands: Vec<&str> = reader
            .deasciify_candidates("sik")
            .into_iter()
            .map(|c| c.word)
            .collect();
        assert!(sik_cands.contains(&"sık"), "sik -> {sik_cands:?}");
        assert!(!sik_cands.contains(&"sik"), "sik -> {sik_cands:?}");

        // `oldu` must offer both `oldu` and `öldü`
        let oldu_cands: Vec<&str> = reader
            .deasciify_candidates("oldu")
            .into_iter()
            .map(|c| c.word)
            .collect();
        assert!(oldu_cands.contains(&"oldu") && oldu_cands.contains(&"öldü"));

        // Standard Turkish ASCII->diacritic mappings
        for (ascii, expected) in [
            ("cok", "çok"),
            ("tesekkurler", "teşekkürler"),
            ("gorusuruz", "görüşürüz"),
            ("turkce", "türkçe"),
            ("guzel", "güzel"),
        ] {
            let cands: Vec<&str> = reader
                .deasciify_candidates(ascii)
                .into_iter()
                .map(|c| c.word)
                .collect();
            assert!(
                cands.contains(&expected),
                "expected '{ascii}' -> '{expected}', got {cands:?}"
            );
        }
    }
}
