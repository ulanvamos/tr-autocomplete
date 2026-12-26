//! Paired sentence-level bootstrap comparison of two `replay_eval --per-sentence-out`
//! JSONL files.
//!
//! Both files must contain the same sentences (same ids, scenario ids and texts). Each
//! bootstrap replicate draws one set of sentence indices and evaluates the metric on the
//! resampled totals of both runs, so the reported interval is for `B - A`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use serde::Serialize;

#[allow(dead_code)]
#[path = "../bootstrap.rs"]
mod bootstrap;

use bootstrap::{
    paired_bootstrap_summary, PairedBootstrapSummary, RatioMetric, SentenceCounts,
    SentenceRecord, BOOTSTRAP_SEED,
};

/// Compares two per-sentence JSONL outputs with a paired sentence-level bootstrap.
#[derive(Debug, Parser)]
#[command(name = "replay_compare", version, about)]
struct CliArgs {
    /// Baseline per-sentence JSONL (`replay_eval --per-sentence-out`, run A).
    a: PathBuf,

    /// Candidate per-sentence JSONL (`replay_eval --per-sentence-out`, run B).
    b: PathBuf,

    /// Number of paired bootstrap replicates.
    #[arg(long, default_value_t = 1000)]
    bootstrap: usize,

    /// Bootstrap PRNG seed (decimal or `0x` hex); same seed and same sentences reproduce
    /// the same intervals.
    #[arg(long, default_value_t = BOOTSTRAP_SEED, value_parser = parse_seed)]
    seed: u64,

    /// Emit the comparison as JSON instead of a text table.
    #[arg(long, default_value_t = false)]
    json: bool,
}

fn parse_seed(raw: &str) -> Result<u64, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed '{raw}': {e}"))
    } else {
        raw.parse::<u64>()
            .map_err(|e| format!("invalid seed '{raw}': {e}"))
    }
}

#[derive(Serialize)]
struct CompareJson<'a> {
    a: String,
    b: String,
    #[serde(flatten)]
    summary: &'a PairedBootstrapSummary,
}

fn read_records(path: &Path) -> Result<Vec<SentenceRecord>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    let mut records = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let record: SentenceRecord = serde_json::from_str(trimmed).map_err(|e| {
            format!(
                "Invalid JSONL in '{}' at line {}: {e}",
                path.display(),
                line_idx + 1
            )
        })?;
        records.push(record);
    }
    if records.is_empty() {
        return Err(format!("'{}' contains no sentence records", path.display()));
    }
    Ok(records)
}

fn index_by_id(
    records: Vec<SentenceRecord>,
    path: &Path,
) -> Result<BTreeMap<String, SentenceRecord>, String> {
    let mut map = BTreeMap::new();
    for record in records {
        if map.contains_key(&record.id) {
            return Err(format!(
                "Duplicate sentence id '{}' in '{}'",
                record.id,
                path.display()
            ));
        }
        map.insert(record.id.clone(), record);
    }
    Ok(map)
}

fn preview(ids: &[&str]) -> String {
    let shown: Vec<&str> = ids.iter().take(3).copied().collect();
    if ids.len() > shown.len() {
        format!("{}, ...", shown.join(", "))
    } else {
        shown.join(", ")
    }
}

/// Loads both JSONL files, verifies the sentence sets match exactly (ids, scenario ids,
/// indices and texts), and returns the counters in the same id-sorted order for A and B.
fn load_paired(
    a_path: &Path,
    b_path: &Path,
) -> Result<(Vec<SentenceCounts>, Vec<SentenceCounts>), String> {
    let a_map = index_by_id(read_records(a_path)?, a_path)?;
    let b_map = index_by_id(read_records(b_path)?, b_path)?;

    let only_in_a: Vec<&str> = a_map
        .keys()
        .filter(|id| !b_map.contains_key(*id))
        .map(String::as_str)
        .collect();
    let only_in_b: Vec<&str> = b_map
        .keys()
        .filter(|id| !a_map.contains_key(*id))
        .map(String::as_str)
        .collect();
    if !only_in_a.is_empty() || !only_in_b.is_empty() {
        return Err(format!(
            "Sentence id sets differ between '{}' and '{}': {} only in A [{}], {} only in B [{}]",
            a_path.display(),
            b_path.display(),
            only_in_a.len(),
            preview(&only_in_a),
            only_in_b.len(),
            preview(&only_in_b),
        ));
    }

    let mut a_counts = Vec::with_capacity(a_map.len());
    let mut b_counts = Vec::with_capacity(b_map.len());
    for (id, a) in &a_map {
        let Some(b) = b_map.get(id) else {
            unreachable!("id sets already verified equal");
        };
        if a.scenario_id != b.scenario_id || a.index != b.index {
            return Err(format!(
                "Sentence id '{id}' disagrees on scenario/index: A=({}#{}), B=({}#{})",
                a.scenario_id, a.index, b.scenario_id, b.index
            ));
        }
        if a.text != b.text {
            return Err(format!(
                "Sentence text differs for id '{id}': A={:?}, B={:?}",
                a.text, b.text
            ));
        }
        a_counts.push(a.counts);
        b_counts.push(b.counts);
    }
    Ok((a_counts, b_counts))
}

fn format_comparison(
    a_path: &Path,
    b_path: &Path,
    summary: &PairedBootstrapSummary,
) -> String {
    let mut out = String::new();
    out.push_str("=== Esli Bootstrap Karsilastirma (B - A) ===\n");
    out.push_str(&format!("A: {}\n", a_path.display()));
    out.push_str(&format!("B: {}\n", b_path.display()));
    out.push_str(&format!(
        "Cumle={}, B={}, tohum={}\n",
        summary.sentences, summary.replicates, summary.seed
    ));
    out.push_str(&format!(
        "{:<32} {:>10} {:>10} {:>12} {:>10} {:>10}\n",
        "Metrik", "A", "B", "Fark(B-A)", "Alt95", "Ust95"
    ));
    for metric in RatioMetric::ALL {
        let Some(diff) = summary.metrics.get(metric.name()) else {
            continue;
        };
        out.push_str(&format!(
            "{:<32} {:>10.4} {:>10.4} {:>12.4} {:>10.4} {:>10.4}\n",
            metric.name(),
            diff.a,
            diff.b,
            diff.diff,
            diff.ci_low,
            diff.ci_high
        ));
    }
    out
}

fn run(args: &CliArgs) -> Result<(), String> {
    if args.bootstrap == 0 {
        return Err("--bootstrap must be at least 1".to_string());
    }
    let (a_counts, b_counts) = load_paired(&args.a, &args.b)?;
    let summary = paired_bootstrap_summary(&a_counts, &b_counts, args.bootstrap, args.seed);
    if args.json {
        let payload = CompareJson {
            a: args.a.display().to_string(),
            b: args.b.display().to_string(),
            summary: &summary,
        };
        let json = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("Failed to serialize JSON comparison: {e}"))?;
        println!("{json}");
    } else {
        print!("{}", format_comparison(&args.a, &args.b, &summary));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = CliArgs::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_jsonl(path: &Path, records: &[SentenceRecord]) {
        let mut out = String::new();
        for record in records {
            out.push_str(&serde_json::to_string(record).unwrap());
            out.push('\n');
        }
        std::fs::write(path, out).unwrap();
    }

    fn record(id: &str, scenario: &str, index: usize, text: &str, counts: SentenceCounts) -> SentenceRecord {
        SentenceRecord {
            id: id.to_string(),
            scenario_id: scenario.to_string(),
            index,
            text: text.to_string(),
            counts,
        }
    }

    fn counts(shown: u64, accepted: u64) -> SentenceCounts {
        SentenceCounts {
            suggestions_shown: shown,
            suggestions_accepted: accepted,
            ..SentenceCounts::default()
        }
    }

    #[test]
    fn paired_comparison_uses_same_sentences_and_reports_difference() {
        let dir = tempfile::tempdir().unwrap();
        let a_path = dir.path().join("a.jsonl");
        let b_path = dir.path().join("b.jsonl");
        write_jsonl(
            &a_path,
            &[
                record("chat#0", "chat", 0, "merhaba dunya", counts(1, 0)),
                record("chat#1", "chat", 1, "gunaydin", counts(3, 1)),
            ],
        );
        write_jsonl(
            &b_path,
            &[
                record("chat#1", "chat", 1, "gunaydin", counts(3, 3)),
                record("chat#0", "chat", 0, "merhaba dunya", counts(1, 1)),
            ],
        );
        let (a, b) = load_paired(&a_path, &b_path).unwrap();
        // Order is id-sorted for both runs: chat#0 then chat#1.
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 2);
        let summary = paired_bootstrap_summary(&a, &b, 200, BOOTSTRAP_SEED);
        let acc = &summary.metrics["acceptance_rate_percent"];
        assert!((acc.a - 25.0).abs() < 1e-9);
        assert!((acc.b - 100.0).abs() < 1e-9);
        assert!((acc.diff - 75.0).abs() < 1e-9);
        assert!(acc.ci_low <= acc.ci_high);
    }

    #[test]
    fn load_paired_rejects_mismatched_sets_and_texts() {
        let dir = tempfile::tempdir().unwrap();
        let a_path = dir.path().join("a.jsonl");
        let b_path = dir.path().join("b.jsonl");
        write_jsonl(
            &a_path,
            &[record("chat#0", "chat", 0, "bir iki", counts(2, 1))],
        );
        write_jsonl(
            &b_path,
            &[record("chat#1", "chat", 1, "bir iki", counts(2, 2))],
        );
        let err = load_paired(&a_path, &b_path).unwrap_err();
        assert!(err.contains("Sentence id sets differ"), "{err}");

        write_jsonl(
            &b_path,
            &[record("chat#0", "chat", 0, "bir uc", counts(2, 2))],
        );
        let err = load_paired(&a_path, &b_path).unwrap_err();
        assert!(err.contains("Sentence text differs"), "{err}");

        write_jsonl(
            &b_path,
            &[
                record("chat#0", "chat", 0, "bir iki", counts(2, 2)),
                record("chat#0", "chat", 0, "bir iki", counts(2, 2)),
            ],
        );
        let err = load_paired(&a_path, &b_path).unwrap_err();
        assert!(err.contains("Duplicate sentence id"), "{err}");
    }

    #[test]
    fn seed_parser_accepts_decimal_and_hex() {
        assert_eq!(parse_seed("42").unwrap(), 42);
        assert_eq!(parse_seed("0x2a").unwrap(), 42);
        assert_eq!(parse_seed("0x5452464C32303236").unwrap(), BOOTSTRAP_SEED);
        assert!(parse_seed("xyz").is_err());
    }
}
