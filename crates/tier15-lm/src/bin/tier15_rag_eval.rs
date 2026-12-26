//! Three-way personal RAG comparison benchmark (Step 1c):
//! - (a) Current `EmbeddedRagStore` (`shared > 0.0` lexical gate + 30M `closs` rerank)
//! - (b) 30M `closs` with `shared > 0.0` gate disabled (pure cosine + unfiltered hybrid)
//! - (c) Zero-neural `BM25 + Turkish character 3/4-gram` (`Bm25CharNgramStore`)

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use clap::Parser;
use sha2::{Digest, Sha256};
use tier15_lm::{rag_lexical_overlap, Bm25CharNgramStore, EmbeddedRagStore, Tier15Model};

#[derive(Debug, Parser)]
#[command(name = "tier15-rag-eval")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long, default_value_t = 2)]
    threads: usize,
    #[arg(long, value_parser = parse_affinity_mask)]
    affinity: Option<u64>,
    #[arg(long, default_value_t = 5)]
    neural_repeats: usize,
    #[arg(long, default_value_t = 200)]
    lexical_repeats: usize,
    #[arg(long, default_value_t = false)]
    per_query: bool,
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

#[derive(Debug, Clone)]
struct NoteItem {
    id: u64,
    title: String,
    body: String,
}

#[derive(Debug, Clone)]
struct QueryItem {
    id: String,
    group: String,
    target_note_id: u64,
    query: String,
}

#[derive(Debug, Clone)]
struct RagDataset {
    notes: Vec<NoteItem>,
    queries: Vec<QueryItem>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn percentile(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx.min(sorted.len() - 1)]
}

type QueryOutcome = (String, String, u64, Vec<(u64, f32)>);

struct MethodMetrics {
    name: &'static str,
    para_hit1: usize,
    para_hit3: usize,
    para_n: usize,
    shared_hit1: usize,
    shared_hit3: usize,
    shared_n: usize,
    p50_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
    per_query: Vec<QueryOutcome>,
}

fn eval_method<F>(
    name: &'static str,
    queries: &[QueryItem],
    repeats: usize,
    mut run_query: F,
) -> MethodMetrics
where
    F: FnMut(&str) -> Vec<(u64, f32)>,
{
    // Warmup
    for q in queries.iter().take(4) {
        let _ = run_query(&q.query);
    }

    let mut per_query = Vec::with_capacity(queries.len());
    let mut para_hit1 = 0usize;
    let mut para_hit3 = 0usize;
    let mut para_n = 0usize;
    let mut shared_hit1 = 0usize;
    let mut shared_hit3 = 0usize;
    let mut shared_n = 0usize;

    for q in queries {
        let ranked = run_query(&q.query);
        let h1 = ranked.first().is_some_and(|(id, _)| *id == q.target_note_id);
        let h3 = ranked.iter().take(3).any(|(id, _)| *id == q.target_note_id);
        if q.group == "paraphrase" {
            para_n += 1;
            if h1 {
                para_hit1 += 1;
            }
            if h3 {
                para_hit3 += 1;
            }
        } else {
            shared_n += 1;
            if h1 {
                shared_hit1 += 1;
            }
            if h3 {
                shared_hit3 += 1;
            }
        }
        per_query.push((q.id.clone(), q.group.clone(), q.target_note_id, ranked));
    }

    let mut lats = Vec::with_capacity(queries.len() * repeats.max(1));
    for _ in 0..repeats.max(1) {
        for q in queries {
            let t0 = Instant::now();
            let _ = std::hint::black_box(run_query(&q.query));
            lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = lats.iter().sum::<f64>() / lats.len().max(1) as f64;

    MethodMetrics {
        name,
        para_hit1,
        para_hit3,
        para_n,
        shared_hit1,
        shared_hit3,
        shared_n,
        p50_ms: percentile(&lats, 50),
        p95_ms: percentile(&lats, 95),
        mean_ms,
        per_query,
    }
}

fn main() {
    let args = Args::parse();

    #[cfg(target_os = "windows")]
    if let Some(mask) = args.affinity {
        let process = unsafe { GetCurrentProcess() };
        if unsafe { SetProcessAffinityMask(process, mask as usize) } == 0 {
            eprintln!("SetProcessAffinityMask failed");
            process::exit(2);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let process = unsafe { GetCurrentProcess() };
        let mut pmask = 0usize;
        let mut smask = 0usize;
        if unsafe { GetProcessAffinityMask(process, &mut pmask, &mut smask) } != 0 {
            println!("AFFINITY process=0x{pmask:X} system=0x{smask:X}");
        }
    }

    let raw = fs::read(&args.dataset).expect("failed to read dataset");
    let ds_sha = sha256_hex(&raw);
    let text = String::from_utf8(raw).expect("dataset must be UTF-8");
    let dataset = parse_dataset(&text).expect("failed to parse RAG dataset JSON");

    println!(
        "DATASET sha256={ds_sha} notes={} queries={}",
        dataset.notes.len(),
        dataset.queries.len()
    );

    // Programmatic overlap invariant check against `rag.rs`'s exact lexical gate.
    let note_map: HashMap<u64, &NoteItem> = dataset.notes.iter().map(|n| (n.id, n)).collect();
    let mut para_leaks = 0usize;
    let mut shared_empty = 0usize;
    for q in &dataset.queries {
        let n = note_map[&q.target_note_id];
        let ov = rag_lexical_overlap(&q.query, &n.title, &n.body);
        if q.group == "paraphrase" && ov > 0.0 {
            eprintln!("LEAK in paraphrase query {}: overlap={ov}", q.id);
            para_leaks += 1;
        }
        if q.group == "shared" && ov == 0.0 {
            eprintln!("EMPTY overlap in shared query {}", q.id);
            shared_empty += 1;
        }
    }
    println!("OVERLAP_CHECK para_leaks={para_leaks} shared_empty={shared_empty}");
    assert_eq!(para_leaks, 0, "paraphrase queries must have 0 rag_lexical_overlap");
    assert_eq!(shared_empty, 0, "shared queries must have >0 rag_lexical_overlap");

    let t_load = Instant::now();
    let model = Tier15Model::open(&args.model, args.threads).expect("failed to open GGUF");
    println!(
        "MODEL loaded_ms={:.1} layers={} d={} vocab={} threads={}",
        t_load.elapsed().as_secs_f64() * 1000.0,
        model.config.num_layers,
        model.config.hidden_size,
        model.config.vocab_size,
        args.threads
    );

    let docs: Vec<(u64, String, String)> = dataset
        .notes
        .iter()
        .map(|n| (n.id, n.title.clone(), n.body.clone()))
        .collect();

    let rag_store = EmbeddedRagStore::new(model);
    let t_idx_neural = Instant::now();
    rag_store.sync_notes(&docs);
    let idx_neural_ms = t_idx_neural.elapsed().as_secs_f64() * 1000.0;

    let mut lex_store = Bm25CharNgramStore::new();
    let t_idx_lex = Instant::now();
    lex_store.index_notes(&docs);
    let idx_lex_ms = t_idx_lex.elapsed().as_secs_f64() * 1000.0;
    println!(
        "INDEX_TIME neural_total={idx_neural_ms:.2} ms ({:.2} ms/note) | bm25_char_total={idx_lex_ms:.3} ms",
        idx_neural_ms / docs.len().max(1) as f64
    );

    let results = vec![
        eval_method(
            "(a1) EmbeddedRagStore mevcut (shared>0 + closs, >=0.30)",
            &dataset.queries,
            args.neural_repeats,
            |q| rag_store.rank_current(q, 3, true),
        ),
        eval_method(
            "(a2) EmbeddedRagStore (shared>0 + closs, esiksiz)",
            &dataset.queries,
            args.neural_repeats,
            |q| rag_store.rank_current(q, 3, false),
        ),
        eval_method(
            "(b1) 30M closs kapisiz (saf kosinus)",
            &dataset.queries,
            args.neural_repeats,
            |q| rag_store.rank_unfiltered_closs(q, 3, false),
        ),
        eval_method(
            "(b2) 30M closs kapisiz + sozcuk hibrit (0.55c+0.45s)",
            &dataset.queries,
            args.neural_repeats,
            |q| rag_store.rank_unfiltered_closs(q, 3, true),
        ),
        eval_method(
            "(c)  BM25 + Turkce char 3/4-gram (0 noral)",
            &dataset.queries,
            args.lexical_repeats,
            |q| lex_store.rank(q, 3),
        ),
        eval_method(
            "(c1) Yalniz BM25 (tani)",
            &dataset.queries,
            args.lexical_repeats,
            |q| lex_store.rank_bm25_only(q, 3),
        ),
        eval_method(
            "(c2) Yalniz char 3/4-gram (tani)",
            &dataset.queries,
            args.lexical_repeats,
            |q| lex_store.rank_char_ngram_only(q, 3),
        ),
    ];

    println!("\n=== SUMMARY ===");
    for r in &results {
        let tot_n = r.para_n + r.shared_n;
        let tot_h1 = r.para_hit1 + r.shared_hit1;
        let tot_h3 = r.para_hit3 + r.shared_hit3;
        println!(
            "{:<54} | Para H@1={:2}/{:2} ({:5.1}%) H@3={:2}/{:2} ({:5.1}%) | Shared H@1={:2}/{:2} ({:5.1}%) H@3={:2}/{:2} ({:5.1}%) | All H@1={:2}/{:2} H@3={:2}/{:2} | P50={:6.3}ms P95={:6.3}ms mean={:6.3}ms",
            r.name,
            r.para_hit1,
            r.para_n,
            100.0 * r.para_hit1 as f64 / r.para_n.max(1) as f64,
            r.para_hit3,
            r.para_n,
            100.0 * r.para_hit3 as f64 / r.para_n.max(1) as f64,
            r.shared_hit1,
            r.shared_n,
            100.0 * r.shared_hit1 as f64 / r.shared_n.max(1) as f64,
            r.shared_hit3,
            r.shared_n,
            100.0 * r.shared_hit3 as f64 / r.shared_n.max(1) as f64,
            tot_h1,
            tot_n,
            tot_h3,
            tot_n,
            r.p50_ms,
            r.p95_ms,
            r.mean_ms
        );
    }

    if args.per_query {
        println!("\n=== PER-QUERY TOP-3 (a1, b1, b2, c) ===");
        let a1 = &results[0].per_query;
        let b1 = &results[2].per_query;
        let b2 = &results[3].per_query;
        let c = &results[4].per_query;
        for i in 0..dataset.queries.len() {
            let (ref qid, ref grp, target, ref ra1) = a1[i];
            let fmt = |v: &[(u64, f32)]| -> String {
                if v.is_empty() {
                    "-".to_string()
                } else {
                    v.iter()
                        .take(3)
                        .map(|(id, s)| format!("{id}({s:.2})"))
                        .collect::<Vec<_>>()
                        .join(",")
                }
            };
            println!(
                "{qid} [{grp:10}] target={target:2} | a1=[{:24}] | b1=[{:24}] | b2=[{:24}] | c=[{}]",
                fmt(ra1),
                fmt(&b1[i].3),
                fmt(&b2[i].3),
                fmt(&c[i].3)
            );
        }
    }
}

// Minimal dependency-free JSON parser for `notlar_sorgular_v1.json` (avoids adding `serde_json` to Cargo.lock).
fn parse_dataset(src: &str) -> Result<RagDataset, String> {
    let mut p = JsonParser::new(src);
    p.expect_char('{')?;
    let mut notes = Vec::new();
    let mut queries = Vec::new();
    loop {
        p.skip_ws();
        if p.peek() == Some('}') {
            break;
        }
        let key = p.parse_string()?;
        p.expect_char(':')?;
        match key.as_str() {
            "notes" => {
                p.expect_char('[')?;
                loop {
                    p.skip_ws();
                    if p.peek() == Some(']') {
                        p.pos += 1;
                        break;
                    }
                    notes.push(parse_note(&mut p)?);
                    p.skip_ws();
                    if p.peek() == Some(',') {
                        p.pos += 1;
                    }
                }
            }
            "queries" => {
                p.expect_char('[')?;
                loop {
                    p.skip_ws();
                    if p.peek() == Some(']') {
                        p.pos += 1;
                        break;
                    }
                    queries.push(parse_query(&mut p)?);
                    p.skip_ws();
                    if p.peek() == Some(',') {
                        p.pos += 1;
                    }
                }
            }
            _ => p.skip_value()?,
        }
        p.skip_ws();
        if p.peek() == Some(',') {
            p.pos += 1;
        }
    }
    Ok(RagDataset { notes, queries })
}

fn parse_note(p: &mut JsonParser<'_>) -> Result<NoteItem, String> {
    p.expect_char('{')?;
    let mut id = 0u64;
    let mut title = String::new();
    let mut body = String::new();
    loop {
        p.skip_ws();
        if p.peek() == Some('}') {
            p.pos += 1;
            break;
        }
        let k = p.parse_string()?;
        p.expect_char(':')?;
        match k.as_str() {
            "id" => id = p.parse_u64()?,
            "title" => title = p.parse_string()?,
            "body" => body = p.parse_string()?,
            _ => p.skip_value()?,
        }
        p.skip_ws();
        if p.peek() == Some(',') {
            p.pos += 1;
        }
    }
    Ok(NoteItem { id, title, body })
}

fn parse_query(p: &mut JsonParser<'_>) -> Result<QueryItem, String> {
    p.expect_char('{')?;
    let mut id = String::new();
    let mut group = String::new();
    let mut target_note_id = 0u64;
    let mut query = String::new();
    loop {
        p.skip_ws();
        if p.peek() == Some('}') {
            p.pos += 1;
            break;
        }
        let k = p.parse_string()?;
        p.expect_char(':')?;
        match k.as_str() {
            "id" => id = p.parse_string()?,
            "group" => group = p.parse_string()?,
            "target_note_id" => target_note_id = p.parse_u64()?,
            "query" => query = p.parse_string()?,
            _ => p.skip_value()?,
        }
        p.skip_ws();
        if p.peek() == Some(',') {
            p.pos += 1;
        }
    }
    Ok(QueryItem {
        id,
        group,
        target_note_id,
        query,
    })
}

struct JsonParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == expected => {
                self.pos += c.len_utf8();
                Ok(())
            }
            other => Err(format!("expected '{expected}', found {other:?} at {}", self.pos)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_char('"')?;
        let mut out = String::new();
        while let Some(c) = self.peek() {
            self.pos += c.len_utf8();
            if c == '"' {
                return Ok(out);
            }
            if c == '\\' {
                let esc = self.peek().ok_or("unterminated escape")?;
                self.pos += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex = self
                            .src
                            .get(self.pos..self.pos + 4)
                            .ok_or("short \\u escape")?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc),
                }
            } else {
                out.push(c);
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.src[start..self.pos]
            .parse::<u64>()
            .map_err(|e| format!("bad u64 at {start}: {e}"))
    }

    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some('"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some('{') => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.peek() == Some('}') {
                        self.pos += 1;
                        return Ok(());
                    }
                    let _ = self.parse_string()?;
                    self.expect_char(':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    if self.peek() == Some(',') {
                        self.pos += 1;
                    }
                }
            }
            Some('[') => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.peek() == Some(']') {
                        self.pos += 1;
                        return Ok(());
                    }
                    self.skip_value()?;
                    self.skip_ws();
                    if self.peek() == Some(',') {
                        self.pos += 1;
                    }
                }
            }
            Some(_) => {
                while let Some(c) = self.peek() {
                    if c == ',' || c == '}' || c == ']' || c.is_whitespace() {
                        break;
                    }
                    self.pos += c.len_utf8();
                }
                Ok(())
            }
            None => Err("unexpected EOF".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_rag_dataset_meets_overlap_and_sha256_invariants() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root.join("../../benches/replay_eval/data/rag/notlar_sorgular_v1.json");
        let raw = fs::read(&path).expect("frozen RAG dataset must exist");
        let text = String::from_utf8(raw).unwrap();
        let lf_normalized = text.replace("\r\n", "\n");
        assert_eq!(
            sha256_hex(lf_normalized.as_bytes()),
            "3f79b6e946c6d8f13f379107e5eb1da3feefac63dedfa3bcc36a0c5aef39f6c1"
        );
        let ds = parse_dataset(&text).expect("valid JSON");
        assert_eq!(ds.notes.len(), 18);
        assert_eq!(ds.queries.len(), 36);
        let notes: HashMap<u64, &NoteItem> = ds.notes.iter().map(|n| (n.id, n)).collect();
        let mut para = 0usize;
        let mut shared = 0usize;
        for q in &ds.queries {
            let n = notes[&q.target_note_id];
            let ov = rag_lexical_overlap(&q.query, &n.title, &n.body);
            if q.group == "paraphrase" {
                para += 1;
                assert_eq!(ov, 0.0, "paraphrase {} leaked lexical overlap", q.id);
            } else {
                shared += 1;
                assert!(ov > 0.0, "shared {} had 0 lexical overlap", q.id);
            }
        }
        assert_eq!(para, 18);
        assert_eq!(shared, 18);
    }
}
