//! Standalone CPU benchmark for our pure-Rust in-process Tier-1.5 30M GGUF model.
//!
//! Measures:
//! 1. Real pure-CPU per-word incremental latency (P50 / P95 / mean ms) with ZERO `llama-server.exe`
//! 2. Exact Next-Word Top-1 & Top-3 accuracy across `data/heldout` & `data/dev`
//! 3. Gated precision / coverage (low FAR)
//! 4. Built-in 384-dim RAG personal-note retrieval + in-context completion test

use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use core_types::tr_to_lowercase;
use tier15_lm::{EmbeddedRagStore, NextWords, Tier15Model};

#[derive(Debug, Parser)]
#[command(name = "tier15-bench")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    eval_dir: PathBuf,
    #[arg(long, default_value_t = 100)]
    limit: usize,
    #[arg(long, default_value_t = 2)]
    threads: usize,
}

fn clean_tok(s: &str) -> String {
    let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric());
    tr_to_lowercase(trimmed)
}

fn main() {
    let args = Args::parse();
    let t_load = Instant::now();
    let model = Tier15Model::open(&args.model, args.threads).expect("failed to open GGUF");
    println!(
        "Loaded Tier-1.5 GGUF in {:.1} ms | layers={} d={} heads={}/{} inter={} vocab={} threads={}",
        t_load.elapsed().as_secs_f64() * 1000.0,
        model.config.num_layers,
        model.config.hidden_size,
        model.config.num_heads,
        model.config.num_kv_heads,
        model.config.intermediate_size,
        model.config.vocab_size,
        args.threads
    );

    let mut state = model.new_state();
    for file in ["chat.txt", "email_formal.txt", "tech.txt", "general.txt"] {
        let p = args.eval_dir.join(file);
        if !p.exists() {
            continue;
        }
        let content = std::fs::read_to_string(&p).unwrap_or_default();
        let lines: Vec<&str> = content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(args.limit)
            .collect();
        if lines.len() <= 2 {
            continue;
        }

        let mut total = 0usize;
        let mut top1 = 0usize;
        let mut top3 = 0usize;
        let mut gated_shown = 0usize;
        let mut gated_hit = 0usize;
        let mut lats_ms: Vec<f64> = Vec::new();
        let mut tok_evals = 0usize;

        for line in &lines {
            state.clear();
            let words: Vec<&str> = line.split_whitespace().collect();
            for i in 1..words.len() {
                let target = clean_tok(words[i]);
                if target.chars().count() < 2 {
                    continue;
                }
                let prompt = words[..i].join(" ");
                let t0 = Instant::now();
                let out = model.next_words(&mut state, &prompt, 3);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                lats_ms.push(ms);
                tok_evals += out.tokens_read;
                total += 1;

                let words = complete_words(&model, &out);
                let preds: Vec<String> = words.iter().map(|(w, _)| w.clone()).collect();
                let hit1 = preds.first().is_some_and(|w| *w == target);
                if hit1 {
                    top1 += 1;
                }
                if preds.iter().take(3).any(|w| *w == target) {
                    top3 += 1;
                }
                if let Some((_, p)) = words.first() {
                    if *p >= 0.30 && p - words.get(1).map_or(0.0, |w| w.1) >= 0.10
                    {
                        gated_shown += 1;
                        if hit1 {
                            gated_hit += 1;
                        }
                    }
                }
            }
        }

        lats_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = lats_ms.get(lats_ms.len() / 2).copied().unwrap_or(0.0);
        let p95 = lats_ms
            .get((lats_ms.len() * 95) / 100)
            .copied()
            .unwrap_or(0.0);
        let mean_toks = (tok_evals as f64) / (total.max(1) as f64);
        println!(
            "{file:18} sents={:3} slots={:4} | Top1={:5.1}% Top3={:5.1}% | Gated(cov={:4.1}% prec={:5.1}%) | CPU P50={:5.2}ms P95={:5.2}ms (avg {:.2} tok/step)",
            lines.len(),
            total,
            top1 as f64 / total.max(1) as f64 * 100.0,
            top3 as f64 / total.max(1) as f64 * 100.0,
            gated_shown as f64 / total.max(1) as f64 * 100.0,
            gated_hit as f64 / gated_shown.max(1) as f64 * 100.0,
            p50,
            p95,
            mean_toks
        );
    }

    // Built-in Zero-Server 384-dim RAG End-to-End Test!
    println!("\n=== Built-in 384-dim Embedded RAG Test (Zero External Server) ===");
    let rag = EmbeddedRagStore::new(model.clone());
    rag.upsert_note(1, "Adım", "Benim adım Abdullah Kasım Özkan");
    rag.upsert_note(2, "Proje", "TR Flow Türkçe klavye otomatik tamamlama motoru Rust ile yazılıyor.");
    rag.upsert_note(3, "Toplantı", "Haftalık ekip toplantımız Çarşamba saat 14:00'te başlıyor.");

    for q in [
        "Merhaba benim adım",
        "Bu hafta TR Flow projesi",
        "Haftalık toplantımız",
    ] {
        state.clear();
        let prefix = rag.retrieve_context(q, 2, 240);
        let full = match &prefix {
            Some(p) => format!("{p}{q}"),
            None => q.to_string(),
        };
        let t0 = Instant::now();
        let out = model.next_words(&mut state, &full, 3);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let top: Vec<String> = complete_words(&model, &out)
            .iter()
            .take(3)
            .map(|c| format!("{}({:.0}%)", c.0, c.1 * 100.0))
            .collect();
        println!(
            "  query={q:?} | rag_hit={} | top3=[{}] ({:.1} ms)",
            prefix.is_some(),
            top.join(", "),
            ms
        );
    }
}

/// Lowercase words with the probability that exactly this word comes next, best first.
fn complete_words(model: &Tier15Model, next: &NextWords) -> Vec<(String, f32)> {
    let mut words: Vec<(String, f32)> = Vec::new();
    for p in model.pieces(next, "", 20).pieces {
        let word = tr_to_lowercase(&p.word);
        let prob = p.prob * p.whole.unwrap_or(0.6);
        match words.iter_mut().find(|(w, _)| *w == word) {
            Some(same) => same.1 += prob,
            None => words.push((word, prob)),
        }
    }
    words.sort_by(|a, b| b.1.total_cmp(&a.1));
    words
}
