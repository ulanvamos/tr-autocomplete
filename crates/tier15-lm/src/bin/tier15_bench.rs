//! Standalone CPU benchmark for our pure-Rust in-process Tier-1.5 30M GGUF model.
//!
//! Measures:
//! 1. Real pure-CPU per-word incremental latency (P50 / P95 / mean ms) with ZERO `llama-server.exe`
//! 2. Exact Next-Word Top-1 & Top-3 accuracy across `data/heldout` & `data/dev`
//! 3. Gated precision / coverage (low FAR)
//! 4. Built-in 384-dim RAG personal-note retrieval + in-context completion test

use std::path::PathBuf;
use std::process;
use std::time::Instant;

use clap::Parser;
use core_types::tr_to_lowercase;
use tier15_lm::{EmbeddedRagStore, NextWords, Tier15Model, WordMemory};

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
    #[arg(long, default_value_t = 3)]
    follow: usize,
    #[arg(long, default_value_t = 15)]
    warmup: usize,
    #[arg(long, value_enum, default_value = "next-boundary")]
    mode: BenchMode,
    #[arg(long, value_parser = parse_affinity_mask)]
    affinity: Option<u64>,
    #[arg(long)]
    benchmark_only: bool,
}

fn parse_affinity_mask(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex affinity '{s}': {e}"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|e| format!("invalid affinity '{s}': {e}"))
    }
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum BenchMode {
    NextBoundary,
    MidWord,
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetProcessAffinityMask(process: *mut std::ffi::c_void, mask: usize) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn GetProcessAffinityMask(
        process: *mut std::ffi::c_void,
        process_mask: *mut usize,
        system_mask: *mut usize,
    ) -> i32;
}

#[cfg(target_os = "windows")]
#[link(name = "psapi")]
unsafe extern "system" {
    fn GetProcessMemoryInfo(
        process: *mut std::ffi::c_void,
        info: *mut ProcessMemoryCounters,
        size: u32,
    ) -> i32;
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

fn clean_tok(s: &str) -> String {
    let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric());
    tr_to_lowercase(trimmed)
}

fn main() {
    let args = Args::parse();
    #[cfg(target_os = "windows")]
    if let Some(mask) = args.affinity {
        let process = unsafe { GetCurrentProcess() };
        let ok = unsafe { SetProcessAffinityMask(process, mask as usize) };
        if ok == 0 {
            eprintln!("SetProcessAffinityMask failed");
            process::exit(2);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let process = unsafe { GetCurrentProcess() };
        let mut process_mask = 0usize;
        let mut system_mask = 0usize;
        let ok = unsafe { GetProcessAffinityMask(process, &mut process_mask, &mut system_mask) };
        if ok != 0 {
            println!(
                "AFFINITY requested={} process=0x{:X} system=0x{:X}",
                args.affinity
                    .map(|mask| format!("0x{mask:X}"))
                    .unwrap_or_else(|| "default".to_string()),
                process_mask,
                system_mask
            );
        }
    }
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
    println!(
        "TOKEN_INDEX word_index={} word_cont={}",
        model
            .tokenizer
            .tokens
            .iter()
            .filter(|t| t.is_space_word_start)
            .count(),
        model
            .tokenizer
            .tokens
            .iter()
            .filter(|t| t.is_word_cont)
            .count()
    );
    let mut eval_lines: Vec<String> = Vec::new();
    for file in ["chat.txt", "email_formal.txt", "tech.txt", "general.txt"] {
        let p = args.eval_dir.join(file);
        if !p.exists() {
            continue;
        }
        let content = std::fs::read_to_string(&p).unwrap_or_default();
        for line in content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(args.limit)
        {
            eval_lines.push(line.to_string());
        }
    }

    let mut benchmark_state = model.new_state();
    let first_word_next = model.next_words(&mut benchmark_state, "\n", args.follow);
    let word_memory = WordMemory::new();

    // Warmup pass (excluded from recorded timings) so mmap pages, thread pool, and clocks stabilize.
    let warmup_sents = args.warmup.min(eval_lines.len());
    for line in eval_lines.iter().take(warmup_sents) {
        benchmark_state.clear();
        let words: Vec<&str> = line.split_whitespace().collect();
        for i in 1..words.len() {
            let prompt = words[..i].join(" ");
            let next = model.next_words(&mut benchmark_state, &prompt, args.follow);
            if matches!(args.mode, BenchMode::MidWord) {
                let word = words[i];
                for char_count in 1..=word.chars().count() {
                    let typed: String = word.chars().take(char_count).collect();
                    let _ = model.pieces_with_memory(
                        &next,
                        &typed,
                        40,
                        Some(&word_memory),
                        0,
                        Some(words[i - 1]),
                    );
                }
            }
        }
    }

    let mut lats_ms: Vec<f64> = Vec::new();
    let mut call_count = 0usize;
    let mut total_tokens_read = 0usize;
    for line in &eval_lines {
        match args.mode {
            BenchMode::NextBoundary => {
                // Mirrors `BuiltinProvider`: sentence-start ("\n") is precomputed once at model
                // load (`first_word_next`); live calls occur only at word boundaries `i >= 1`.
                benchmark_state.clear();
                let words: Vec<&str> = line.split_whitespace().collect();
                for i in 1..words.len() {
                    let prompt = words[..i].join(" ");
                    let t0 = Instant::now();
                    let out = model.next_words(&mut benchmark_state, &prompt, args.follow);
                    lats_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    total_tokens_read += out.tokens_read;
                    call_count += 1;
                }
            }
            BenchMode::MidWord => {
                benchmark_state.clear();
                let words: Vec<&str> = line.split_whitespace().collect();
                for i in 0..words.len() {
                    let computed;
                    let next_ref: &NextWords = if i == 0 {
                        &first_word_next
                    } else {
                        let prompt = words[..i].join(" ");
                        computed = model.next_words(&mut benchmark_state, &prompt, args.follow);
                        &computed
                    };
                    let word = words[i];
                    for char_count in 1..=word.chars().count() {
                        if i == 0 && char_count == 1 {
                            continue;
                        }
                        let typed: String = word.chars().take(char_count).collect();
                        let t0 = Instant::now();
                        let _ = model.pieces_with_memory(
                            next_ref,
                            &typed,
                            40,
                            Some(&word_memory),
                            0,
                            i.checked_sub(1).map(|previous| words[previous]),
                        );
                        lats_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                        call_count += 1;
                    }
                }
            }
        }
    }
    lats_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&lats_ms, 50);
    let p95 = percentile(&lats_ms, 95);
    let p99 = percentile(&lats_ms, 99);
    let mean = if lats_ms.is_empty() {
        0.0
    } else {
        lats_ms.iter().sum::<f64>() / lats_ms.len() as f64
    };
    let max_ms = lats_ms.last().copied().unwrap_or(0.0);
    let avg_tok = if call_count > 0 {
        total_tokens_read as f64 / call_count as f64
    } else {
        0.0
    };
    println!(
        "BENCH mode={:?} follow={} warmup_sents={} sents={} calls={} avg_tok={:.2} P50={:.3} ms P95={:.3} ms P99={:.3} ms mean={:.3} ms max={:.3} ms",
        args.mode,
        args.follow,
        warmup_sents,
        eval_lines.len(),
        call_count,
        avg_tok,
        p50,
        p95,
        p99,
        mean,
        max_ms
    );
    #[cfg(target_os = "windows")]
    {
        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let process = unsafe { GetCurrentProcess() };
        let ok = unsafe {
            GetProcessMemoryInfo(
                process,
                &mut counters,
                std::mem::size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        if ok != 0 {
            println!(
                "RSS_WORKING_SET={:.1} MiB RSS_PEAK={:.1} MiB",
                counters.working_set_size as f64 / 1048576.0,
                counters.peak_working_set_size as f64 / 1048576.0
            );
        }
    }
    if args.benchmark_only {
        return;
    }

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
                let out = model.next_words(&mut state, &prompt, args.follow);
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
        let out = model.next_words(&mut state, &full, args.follow);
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
fn percentile(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) * pct) / 100;
    sorted[index.min(sorted.len() - 1)]
}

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
