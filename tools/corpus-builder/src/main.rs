//! Offline Turkish corpus builder CLI producing FST lexicon, deasciifier, and CSR N-gram bundles.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgAction, Parser};
use corpus_builder::clean::build_heldout_testset;
use corpus_builder::sharded::{build_model_bundle, BuildConfig};
use corpus_builder::verify::verify_model_dir;
use tracing_subscriber::EnvFilter;

/// Offline Turkish corpus builder & Data QA verifier for `tr-autocomplete`.
#[derive(Debug, Parser)]
#[command(
    name = "corpus-builder",
    version,
    about = "Build and verify zero-copy Turkish FST lexicon, deasciifier, and CSR N-gram bundles"
)]
struct Cli {
    /// General domain corpora (Leipzig CC-BY 4.0 TSV/txt or clean Turkish Wikipedia txt).
    #[arg(long = "general", value_name = "PATH", num_args = 1.., action = ArgAction::Append)]
    general: Vec<PathBuf>,

    /// Formal / news / email domain corpora (Leipzig news/formal TSV/txt).
    #[arg(long = "formal", value_name = "PATH", num_args = 1.., action = ArgAction::Append)]
    formal: Vec<PathBuf>,

    /// Chat / informal domain corpora (OpenSubtitles / Tatoeba CC-BY txt or TSV).
    #[arg(long = "chat", value_name = "PATH", num_args = 1.., action = ArgAction::Append)]
    chat: Vec<PathBuf>,

    /// Tech domain corpora (FineWeb-2 TR ODC-BY JSONL `{"text": ...}` with tech filter, or plain txt).
    #[arg(long = "tech", value_name = "PATH", num_args = 1.., action = ArgAction::Append)]
    tech: Vec<PathBuf>,

    /// Optional Apache-2.0 Zemberek root lexicon file.
    #[arg(long = "zemberek-dict", value_name = "PATH")]
    zemberek_dict: Option<PathBuf>,

    /// Optional external list of technical terms extending the built-in 500+ set (e.g. to 3,000+).
    #[arg(long = "tech-terms", value_name = "PATH")]
    tech_terms: Option<PathBuf>,

    /// Output directory for `tr_lexicon.fst`, `tr_ascii.fst`, `tr_ascii_targets.bin`, `tr_ngram.bin`.
    #[arg(long = "out-dir", value_name = "DIR", default_value = "./artifacts/model")]
    out_dir: PathBuf,

    /// Maximum vocabulary size (capped at 20-bit WordId limit).
    #[arg(long = "max-vocab", default_value_t = 500_000)]
    max_vocab: usize,

    /// Minimum unigram count to retain (default: 2; auto-lowered to 1 in --bootstrap-seed mode).
    #[arg(long = "min-unigram")]
    min_unigram: Option<u64>,

    /// Minimum bigram count to retain (default: 10; auto-lowered to 2 in --bootstrap-seed mode).
    #[arg(long = "min-bigram")]
    min_bigram: Option<u64>,

    /// Minimum trigram count to retain (default: 15; auto-lowered to 2 in --bootstrap-seed mode).
    #[arg(long = "min-trigram")]
    min_trigram: Option<u64>,

    /// Minimum fourgram count to retain (default: 25; auto-lowered to 2 in --bootstrap-seed mode).
    #[arg(long = "min-fourgram")]
    min_fourgram: Option<u64>,

    /// Build from the rich offline 4-domain Turkish seed dataset (dev & CI).
    #[arg(long = "bootstrap-seed", default_value_t = false)]
    bootstrap_seed: bool,

    /// Strict Data QA verification mode: verify an existing model bundle directory and exit 0/1.
    #[arg(long = "verify", value_name = "MODEL_DIR")]
    verify: Option<PathBuf>,

    /// Build a held-out 4-domain evaluation dataset (`chat.txt`, `email_formal.txt`, `tech.txt`,
    /// `general.txt`) split by deterministic sentence hash into `DIR` and exit.
    #[arg(long = "build-heldout", value_name = "DIR")]
    build_heldout: Option<PathBuf>,

    /// Number of held-out sentences per domain when `--build-heldout` is used (default: 2000).
    #[arg(long = "heldout-per-domain", default_value_t = 2_000)]
    heldout_per_domain: usize,

    /// Directory of held-out `.txt` files whose sentence hashes must be strictly excluded from training.
    #[arg(long = "exclude-heldout", value_name = "DIR")]
    exclude_heldout: Option<PathBuf>,
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();

    let cli = Cli::parse();

    if let Some(model_dir) = cli.verify {
        match verify_model_dir(&model_dir) {
            Ok(report) => {
                println!("QA VERIFY PASS: {}", model_dir.display());
                println!(
                    "  Gate 1 (OOV coverage):      {:.2}% ({}/{} tokens covered)",
                    report.coverage_pct, report.covered_tokens, report.total_tokens
                );
                println!(
                    "  Gate 2 (Zero-noise audit):  PASS ({} lexicon keys, {} ascii keys audited)",
                    report.lexicon_keys_audited, report.ascii_keys_audited
                );
                println!(
                    "  Gate 3 (Disambiguation):    PASS (çok güzel->oldu, trafik kazasında->öldü, bilgilerinize->sunarım)"
                );
                println!(
                    "  Gate 4 (Tech apostrophe):   PASS (docker': {} us, pr': {} us; both < 1000 us)",
                    report.docker_prefix_us, report.pr_prefix_us
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("QA VERIFY FAIL ({}): {err}", model_dir.display());
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(heldout_dir) = cli.build_heldout {
        match build_heldout_testset(
            &cli.general,
            &cli.formal,
            &cli.chat,
            &cli.tech,
            &heldout_dir,
            cli.heldout_per_domain,
        ) {
            Ok([chat_n, formal_n, tech_n, gen_n]) => {
                println!("HELDOUT DATASET BUILT: {}", heldout_dir.display());
                println!("  chat.txt:         {} sentences", chat_n);
                println!("  email_formal.txt: {} sentences", formal_n);
                println!("  tech.txt:         {} sentences", tech_n);
                println!("  general.txt:      {} sentences", gen_n);
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("HELDOUT BUILD FAILED: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (def_uni, def_bi, def_tri, def_fg) = if cli.bootstrap_seed {
        (1u64, 2u64, 2u64, 2u64)
    } else {
        (2u64, 10u64, 15u64, 25u64)
    };

    let exclude_heldout_dir = cli.exclude_heldout.or_else(|| {
        if !cli.bootstrap_seed {
            let default_dir = PathBuf::from("./data/heldout");
            if default_dir.exists() {
                return Some(default_dir);
            }
        }
        None
    });

    let config = BuildConfig {
        general_paths: cli.general,
        formal_paths: cli.formal,
        chat_paths: cli.chat,
        tech_paths: cli.tech,
        zemberek_dict: cli.zemberek_dict,
        tech_terms_path: cli.tech_terms,
        exclude_heldout_dir,
        out_dir: cli.out_dir.clone(),
        bootstrap_seed: cli.bootstrap_seed,
        max_vocab: cli.max_vocab,
        min_unigram: cli.min_unigram.unwrap_or(def_uni),
        min_bigram: cli.min_bigram.unwrap_or(def_bi),
        min_trigram: cli.min_trigram.unwrap_or(def_tri),
        min_fourgram: cli.min_fourgram.unwrap_or(def_fg),
        min_fourgram_pmi: 0.5,
    };

    match build_model_bundle(&config) {
        Ok(report) => {
            let s = report.bundle_stats;
            println!("MODEL BUILD COMPLETE: {}", cli.out_dir.display());
            println!("  Vocab size:          {}", s.vocab_size);
            println!("  ASCII keys/targets:  {} / {}", s.ascii_key_count, s.ascii_target_count);
            println!("  Bigrams:             {}", s.bigram_count);
            println!(
                "  Trigrams (keys/ent): {} / {}",
                s.trigram_key_count, s.trigram_entry_count
            );
            println!("  Fourgrams:           {}", s.fourgram_count);
            println!(
                "  Domain tokens:       general={}, chat={}, formal={}, tech={}",
                report.domain_token_totals[0],
                report.domain_token_totals[1],
                report.domain_token_totals[2],
                report.domain_token_totals[3]
            );
            println!("  Shard records:       {}", report.shards_written_records);
            println!("  Invalid UTF-8 lines: {}", report.invalid_utf8_lines_dropped);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("MODEL BUILD FAILED: {err}");
            ExitCode::FAILURE
        }
    }
}
