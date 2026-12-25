//! Offline keystroke-by-keystroke replay benchmark and accuracy evaluator.
//!
//! Runs 4 realistic Turkish typing scenarios (Sohbet/Chat, Resmi E-posta/Email,
//! TR+EN Teknik/Tech, ASCII Türkçe/Deasciify) through the real `DaemonController`,
//! `TurkishNlpEngine`, `LocalStyleProfile`, `MockPlatformAdapter`, and
//! `HeadlessOverlayRenderer`, enforcing strict `< 3.0 ms` P95 per-keystroke latency.

#[allow(dead_code)]
#[path = "../../../crates/daemon/src/config.rs"]
mod config;

#[allow(dead_code)]
#[path = "../../../crates/daemon/src/controller.rs"]
mod controller;

mod harness;
mod metrics;
mod scenarios;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use nlp_engine::{NlpConfig, TurkishNlpEngine};
use style_profile::LocalStyleProfile;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use semantic_llm::{
    space_style, BuiltinProvider, KumruConfig, KumruSemanticProvider, LlamaServerConfig,
    MemoryConfig, MemoryMode, SemanticBackend, SemanticMode, SemanticRules, BUILTIN_RULES,
    DEFAULT_LLAMA_SERVER_PATH, GPU_N_PREDICT,
};

use crate::harness::{run_scenario_with_hooks, EngineHooks, EngineRef, ReplayOptions};
use crate::metrics::{build_report, format_report_table};
use crate::scenarios::{build_scenarios, load_heldout_scenarios, ReplayCase, ReplayScenario};

/// Offline Turkish autocomplete keystroke replay benchmark & accuracy evaluator.
#[derive(Debug, Parser)]
#[command(name = "replay_eval", version, about)]
struct CliArgs {
    /// Directory containing compiled model bundle files (`tr_lexicon.fst`, `tr_ascii.fst`,
    /// `tr_ascii_targets.bin`, `tr_ngram.bin`).
    #[arg(long, default_value = "./artifacts/model")]
    model_dir: PathBuf,

    /// Optional directory containing held-out domain evaluation sets (`chat.txt`,
    /// `email_formal.txt`, `tech.txt`, `general.txt`).
    #[arg(long)]
    heldout: Option<PathBuf>,

    /// Optional cap on sentences evaluated per held-out domain (defaults to all sentences in each file).
    #[arg(long)]
    heldout_limit: Option<usize>,

    /// Maximum allowed per-keystroke P95 latency in milliseconds for EVERY scenario.
    #[arg(long, default_value_t = 3.0)]
    max_p95_ms: f64,

    /// Also emit the full evaluation report as JSON to stdout.
    #[arg(long, default_value_t = false)]
    json: bool,

    /// GGUF model to include in the replay (measures keystroke savings of Tier-1 + LLM).
    #[arg(long)]
    llm_model: Option<PathBuf>,

    /// Path to `llama-server.exe`.
    #[arg(long, default_value = DEFAULT_LLAMA_SERVER_PATH)]
    llm_server: PathBuf,

    /// Hard time limit (ms) for one LLM answer.
    #[arg(long, default_value_t = 250)]
    llm_timeout_ms: u64,

    /// Limits of the Tier-1 engine, e.g. `tau_prefix=0.4` (tau_prefix, tau_next, max_next_entropy,
    /// min_top1_margin, tau_deasciify).
    #[arg(long, num_args = 1..)]
    nlp: Vec<String>,

    /// Rate word completions by the LLM's answer too.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    blend_mid: bool,

    /// Limits for LLM suggestions, e.g. `prob=0.3 margin=0.1` (space, prob, margin, entropy,
    /// phrase, prefix, weight).
    #[arg(long, num_args = 1..)]
    rules: Vec<String>,

    /// The small model that runs inside the app, instead of a llama-server model.
    #[arg(long)]
    builtin_model: Option<PathBuf>,

    /// Port of an already running llama-server on this computer. `--llm-model` then only tells
    /// which model it runs.
    #[arg(long)]
    llm_port: Option<u16>,

    /// Tokens generated per LLM request.
    #[arg(long, default_value_t = GPU_N_PREDICT)]
    n_predict: usize,

    /// Do not suggest the next word right after accepting one.
    #[arg(long, default_value_t = false)]
    no_chain: bool,

    /// Tier-1.5 word memory mode: `off`, `lexical`, `knn`, or `hybrid` (default `lexical`).
    #[arg(long, default_value = "lexical")]
    memory_mode: String,

    /// Max context prototypes per word in Tier-1.5 word memory.
    #[arg(long)]
    memory_protos: Option<usize>,

    /// Prototype merge cosine threshold in Tier-1.5 word memory.
    #[arg(long)]
    memory_merge: Option<f32>,

    /// Minimum kNN similarity threshold in Tier-1.5 word memory.
    #[arg(long)]
    memory_min_sim: Option<f32>,

    /// Optional TSV personal evaluation file (`<learn|eval>\t<session>\t<domain>\t<sentence>`).
    #[arg(long)]
    personal: Option<PathBuf>,

    /// Optional TSV file (`<domain>\t<sentence>`) used to prefill Tier-1.5 word memory before `--heldout`.
    #[arg(long)]
    prefill_memory: Option<PathBuf>,

    /// Number of full passes over `--prefill-memory` (each pass advances the session counter; default 3).
    #[arg(long, default_value_t = 3)]
    prefill_rounds: usize,

    /// Split `--prefill-memory` chronologically into this many distinct sessions per pass (default 1).
    #[arg(long, default_value_t = 1)]
    prefill_sessions: usize,

    /// Optional path to save the prefilled Tier-1.5 word memory binary (for reuse via `--load-memory`).
    #[arg(long)]
    save_memory: Option<PathBuf>,

    /// Optional path to load a prefilled Tier-1.5 word memory binary and freeze learning during `--heldout`.
    #[arg(long)]
    load_memory: Option<PathBuf>,

    /// Skip the default 4 built-in scenarios (useful when running only `--personal` or `--heldout`).
    #[arg(long, default_value_t = false)]
    skip_default_scenarios: bool,
}

/// Reads `name=value` pairs into [`SemanticRules`], for trying out other limits.
fn parse_rules(pairs: &[String], mut r: SemanticRules) -> Result<SemanticRules, String> {
    for pair in pairs {
        let (name, value) = pair.split_once('=').ok_or(format!("Expected name=value: {pair}"))?;
        let v: f32 = value.parse().map_err(|e| format!("{pair}: {e}"))?;
        match name {
            "space" => r.force_new_word = v > 0.0,
            "prob" => r.min_prob = v,
            "margin" => r.min_margin = v,
            "entropy" => r.max_entropy = v,
            "phrase" => r.min_continuation_prob = v,
            "prefix" => r.min_prefix_prob = v,
            "weight" => r.llm_weight = v,
            _ => return Err(format!("Unknown rule: {name}")),
        }
    }
    Ok(r)
}

fn engine_hooks<'a>(blend_mid: bool) -> EngineHooks<EngineRef<'a, TurkishNlpEngine>> {
    EngineHooks {
        suggest: Some(|eng, state, app, deasciify, st, limit| {
            eng.0.suggest_candidates_with_style(state, app, deasciify, Some(st), limit)
        }),
        next_words: Some(|eng, state, app, st, limit| {
            eng.0.predict_next_word_top_k(state, app, Some(st), limit)
        }),
        word_ends: if blend_mid {
            Some(|eng, state, app, deasciify, st, limit| {
                eng.0.word_ends_top_k(state, app, deasciify, Some(st), limit)
            })
        } else {
            None
        },
    }
}

fn parse_nlp(pairs: &[String]) -> Result<NlpConfig, String> {
    let mut c = NlpConfig::default();
    for pair in pairs {
        let (name, value) = pair.split_once('=').ok_or(format!("Expected name=value: {pair}"))?;
        let v: f32 = value.parse().map_err(|e| format!("{pair}: {e}"))?;
        match name {
            "tau_prefix" => c.tau_prefix = v,
            "tau_next" => c.tau_next = v,
            "max_next_entropy" => c.max_next_entropy = v,
            "min_top1_margin" => c.min_top1_margin = v,
            "tau_deasciify" => c.tau_deasciify = v,
            _ => return Err(format!("Unknown limit: {name}")),
        }
    }
    Ok(c)
}

fn build_memory_config(args: &CliArgs) -> Result<(MemoryConfig, bool), String> {
    let mut cfg = MemoryConfig::default();
    let enabled = match args.memory_mode.as_str() {
        "off" => false,
        "lexical" => {
            cfg.mode = MemoryMode::LexicalOnly;
            true
        }
        "knn" => {
            cfg.mode = MemoryMode::KnnOnly;
            true
        }
        "hybrid" => {
            cfg.mode = MemoryMode::Hybrid;
            true
        }
        other => return Err(format!("Unknown --memory-mode '{other}' (expected off|lexical|knn|hybrid)")),
    };
    if let Some(p) = args.memory_protos {
        cfg.max_prototypes = p;
    }
    if let Some(m) = args.memory_merge {
        cfg.merge_cosine = m;
    }
    if let Some(s) = args.memory_min_sim {
        cfg.min_knn_sim = s;
    }
    Ok((cfg, enabled))
}

fn start_llm(args: &CliArgs) -> Result<Option<Arc<SemanticBackend>>, String> {
    if let Some(path) = &args.builtin_model {
        let (mem_cfg, mem_enabled) = build_memory_config(args)?;
        let provider = BuiltinProvider::open_with_memory(
            path,
            parse_rules(&args.rules, BUILTIN_RULES)?,
            mem_cfg,
            mem_enabled,
        )
        .map_err(|e| e.to_string())?;
        return Ok(Some(Arc::new(SemanticBackend::Builtin(Arc::new(provider)))));
    }
    let timeout = Duration::from_millis(args.llm_timeout_ms);
    let config = KumruConfig {
        mode: SemanticMode::On,
        hard_timeout: timeout,
        battery_hard_timeout: timeout,
        n_predict: args.n_predict,
        rules: parse_rules(&args.rules, SemanticRules::default())?,
        space_style: args.llm_model.as_deref().map(space_style).unwrap_or_default(),
        ..KumruConfig::default()
    };
    let provider = if let Some(port) = args.llm_port {
        KumruSemanticProvider::with_endpoint("127.0.0.1", port, config)
    } else if let Some(model) = &args.llm_model {
        KumruSemanticProvider::with_managed_server(
            LlamaServerConfig {
                server_path: args.llm_server.clone(),
                model_path: model.clone(),
                ..LlamaServerConfig::default()
            },
            config,
        )
    } else {
        return Ok(None);
    };
    for _ in 0..600 {
        provider.ping_health();
        if provider.is_healthy() {
            return Ok(Some(Arc::new(SemanticBackend::Kumru(Arc::new(provider)))));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err("llama-server did not become ready within 60 s".to_string())
}

fn execute_eval(args: &CliArgs) -> Result<bool, String> {
    info!(
        model_dir = %args.model_dir.display(),
        max_p95_ms = args.max_p95_ms,
        "Loading TurkishNlpEngine for replay evaluation"
    );

    let engine = TurkishNlpEngine::open_with_config(&args.model_dir, parse_nlp(&args.nlp)?).map_err(|e| {
        format!(
            "Failed to open model bundle at '{}': {e}",
            args.model_dir.display()
        )
    })?;

    let mut style = LocalStyleProfile::in_memory()
        .map_err(|e| format!("Failed to initialize in-memory LocalStyleProfile: {e}"))?;

    let options = ReplayOptions {
        llm: start_llm(args)?,
        llm_wait: Duration::from_millis(args.llm_timeout_ms + 30),
        chain: !args.no_chain,
    };

    let mut all_passed = true;
    let mut report_opt = None;

    if !args.skip_default_scenarios {
        let scenario_list = build_scenarios();
        let mut results = Vec::with_capacity(scenario_list.len());

        for scenario in &scenario_list {
            let result = run_scenario_with_hooks(
                scenario,
                &engine,
                &mut style,
                args.max_p95_ms,
                engine_hooks(args.blend_mid),
                &options,
            )
            .map_err(|e| format!("Scenario '{}' failed: {e}", scenario.id))?;
            results.push(result);
        }

        let report = build_report(args.max_p95_ms, results);
        print!("{}", format_report_table(&report));
        all_passed = report.all_scenarios_passed;
        report_opt = Some(report);
    }

    if let Some(personal_path) = &args.personal {
        let personal_passed = run_personal_eval(personal_path, &engine, args, &options)?;
        all_passed = all_passed && personal_passed;
    }

    if let Some(prefill_path) = &args.prefill_memory {
        if let Some(SemanticBackend::Builtin(b)) = options.llm.as_deref() {
            prefill_builtin_memory(
                b,
                prefill_path,
                args.prefill_rounds.max(1),
                args.prefill_sessions.max(1),
                args.save_memory.as_deref(),
            )?;
            if args.heldout.is_none() && args.personal.is_none() {
                return Ok(all_passed);
            }
        }
    }

    if let Some(heldout_dir) = &args.heldout {
        // Reset memory unless a prefilled memory was explicitly loaded or just built.
        if let Some(SemanticBackend::Builtin(b)) = options.llm.as_deref() {
            if let Some(load_path) = &args.load_memory {
                let bytes = std::fs::read(load_path).map_err(|e| {
                    format!("Failed to read memory file '{}': {e}", load_path.display())
                })?;
                b.load_memory_bytes(&bytes)?;
                b.set_learning_enabled(false);
                let snap = b.memory_snapshot();
                println!(
                    "Loaded Tier-1.5 memory ({}): promoted={} contexts={} oov={} (learning frozen)",
                    load_path.display(),
                    snap.promoted_count,
                    snap.total_contexts,
                    snap.oov_count
                );
            } else if args.prefill_memory.is_some() {
                b.set_learning_enabled(false);
            } else {
                b.reset_memory();
            }
        }
        let heldout_scenarios = load_heldout_scenarios(heldout_dir, args.heldout_limit)?;
        let mut heldout_results = Vec::with_capacity(heldout_scenarios.len());
        let mut heldout_style = LocalStyleProfile::in_memory()
            .map_err(|e| format!("Failed to initialize heldout LocalStyleProfile: {e}"))?;

        for scenario in &heldout_scenarios {
            let result = run_scenario_with_hooks(
                scenario,
                &engine,
                &mut heldout_style,
                args.max_p95_ms,
                engine_hooks(args.blend_mid),
                &options,
            )
            .map_err(|e| format!("Held-out scenario '{}' failed: {e}", scenario.id))?;
            heldout_results.push(result);
        }

        let heldout_report = build_report(args.max_p95_ms, heldout_results);
        println!();
        print!("{}", format_report_table(&heldout_report));
        all_passed = all_passed && heldout_report.all_scenarios_passed;

        if args.json {
            let json = serde_json::to_string_pretty(&serde_json::json!({
                "scenarios_report": report_opt,
                "heldout_report": heldout_report,
            }))
            .map_err(|e| format!("Failed to serialize JSON report: {e}"))?;
            println!("\n{json}");
            return Ok(all_passed);
        }
    }

    if args.json {
        if let Some(report) = &report_opt {
            let json = serde_json::to_string_pretty(report)
                .map_err(|e| format!("Failed to serialize JSON report: {e}"))?;
            println!("\n{json}");
        }
    }

    Ok(all_passed)
}

/// Runs a fixed personal benchmark TSV (`<learn|eval>\t<session>\t<domain>\t<sentence>`).
/// Learning happens strictly AFTER evaluating each sentence (zero leakage).
fn run_personal_eval(
    path: &std::path::Path,
    engine: &TurkishNlpEngine,
    args: &CliArgs,
    options: &ReplayOptions,
) -> Result<bool, String> {
    use core_types::{AppCategory, InputState, StyleProfileStore};
    use semantic_llm::{build_prompt_context, DEFAULT_PROMPT_WINDOW_WORDS};

    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read personal eval file '{}': {e}", path.display()))?;

    type PersonaRow = (String, u64, AppCategory, &'static str, String);
    let mut personas: Vec<(String, Vec<PersonaRow>)> = Vec::new();
    let mut cur_name = "default".to_string();
    let mut cur_rows: Vec<PersonaRow> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts[0] == "persona" && parts.len() >= 2 {
            if !cur_rows.is_empty() {
                personas.push((cur_name, std::mem::take(&mut cur_rows)));
            }
            cur_name = parts[1].trim().to_string();
            continue;
        }
        if parts.len() < 4 {
            return Err(format!("Malformed personal eval row: {trimmed}"));
        }
        let phase = parts[0].to_string();
        let sess: u64 = parts[1].parse().map_err(|e| format!("Invalid session: {e}"))?;
        let (app, proc_name) = match parts[2] {
            "chat" => (AppCategory::Chat, "whatsapp.exe"),
            "email" => (AppCategory::Email, "outlook.exe"),
            "docs" => (AppCategory::Docs, "winword.exe"),
            "tech" => (AppCategory::Tech, "code.exe"),
            _ => (AppCategory::General, "notepad.exe"),
        };
        cur_rows.push((phase, sess, app, proc_name, parts[3].to_string()));
    }
    if !cur_rows.is_empty() {
        personas.push((cur_name, cur_rows));
    }

    let builtin = match options.llm.as_deref() {
        Some(SemanticBackend::Builtin(b)) => Some(Arc::clone(b)),
        _ => None,
    };

    let learn_sentence = |style: &mut LocalStyleProfile,
                          builtin: &Option<Arc<BuiltinProvider>>,
                          app: AppCategory,
                          sentence: &str| {
        let words: Vec<&str> = sentence.split_whitespace().collect();
        let mut st = InputState::new();
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                st.push_char(' ');
                if let Some(b) = builtin {
                    let _ = b.predict_sync_for_app(&st, app);
                }
            }
            let prev: Vec<String> = words[i.saturating_sub(3)..i]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let ctx_key = build_prompt_context(&st, DEFAULT_PROMPT_WINDOW_WORDS)
                .map(|c| c.context_key)
                .unwrap_or_default();
            style.record_word(app, &prev, w);
            if let Some(b) = builtin {
                b.record_word(&ctx_key, prev.last().map(String::as_str), w, app);
            }
            st.push_text(w);
        }
    };

    let pct = |n: usize, d: usize| if d == 0 { 0.0 } else { (n as f64 / d as f64) * 100.0 };
    let multi_persona = personas.len() > 1;
    let mut all_eval_results = Vec::new();

    for (persona_name, rows) in &personas {
        if let Some(b) = &builtin {
            b.reset_memory();
        }
        let mut style = LocalStyleProfile::in_memory()
            .map_err(|e| format!("Failed to init personal LocalStyleProfile: {e}"))?;
        let mut cur_session = 1u64;

        // Phase 1: warmup learning sentences (strictly unmeasured)
        for (_, sess, app, _, sentence) in rows.iter().filter(|r| r.0 == "learn") {
            while cur_session < *sess {
                style.start_new_session();
                if let Some(b) = &builtin {
                    b.start_new_memory_session();
                }
                cur_session += 1;
            }
            learn_sentence(&mut style, &builtin, *app, sentence);
        }

        // Phase 2: evaluate each eval sentence with learning paused, then learn strictly AFTER!
        let mut persona_results = Vec::new();
        for (_, sess, app, proc_name, sentence) in rows.iter().filter(|r| r.0 == "eval") {
            while cur_session < *sess {
                style.start_new_session();
                if let Some(b) = &builtin {
                    b.start_new_memory_session();
                }
                cur_session += 1;
            }
            if let Some(b) = &builtin {
                b.set_learning_enabled(false);
            }
            let sc = ReplayScenario {
                id: "personal_eval",
                name: "Personal Eval",
                app_category: *app,
                process_name: proc_name,
                deasciify_enabled: false,
                cases: vec![ReplayCase {
                    typed_input: sentence.clone().into(),
                    expected_target: sentence.clone().into(),
                }],
            };
            let res = run_scenario_with_hooks(
                &sc,
                engine,
                &mut style,
                args.max_p95_ms,
                engine_hooks(args.blend_mid),
                options,
            )
            .map_err(|e| format!("Personal eval sentence failed: {e}"))?;
            persona_results.push(res);

            if let Some(b) = &builtin {
                b.set_learning_enabled(true);
            }
            learn_sentence(&mut style, &builtin, *app, sentence);
        }

        if multi_persona {
            let sub = build_report(args.max_p95_ms, persona_results.clone());
            let o = &sub.overall;
            println!(
                "  [{persona_name}] Sents={} | KSR={:.1}% | MidW={:.1}% | Acc={:.1}% | LLM Top1={:.1}% ({}/{}) Top3={:.1}% | Blend Top1={:.1}% ({}/{})",
                o.sentences_evaluated,
                o.ksr_percent,
                o.mid_word_acc_percent,
                o.acceptance_rate_percent,
                pct(o.llm_next_word.top1, o.llm_next_word.answers),
                o.llm_next_word.top1,
                o.llm_next_word.answers,
                pct(o.llm_next_word.top3, o.llm_next_word.answers),
                pct(o.blended_next_word.top1, o.blended_next_word.answers),
                o.blended_next_word.top1,
                o.blended_next_word.answers,
            );
        }
        all_eval_results.extend(persona_results);
    }

    // Aggregate all eval sentences into a single clean summary row.
    let report = build_report(args.max_p95_ms, all_eval_results);
    let o = &report.overall;
    println!();
    println!(
        "=== Personal Eval ({} | mode={}) ===",
        path.display(),
        args.memory_mode
    );
    println!(
        "Sents={} | P50={:.3}ms P95={:.3}ms P99={:.3}ms | KSR={:.1}% | Top1NW={:.1}% Top3NW={:.1}% | MidW={:.1}% | Acc={:.1}% FAR={:.1}% | LLM Top1={:.1}% ({}/{}) Top3={:.1}% ({}/{}) | Blend Top1={:.1}% ({}/{}) Top3={:.1}% ({}/{})",
        o.sentences_evaluated,
        o.p50_ms,
        o.p95_ms,
        o.p99_ms,
        o.ksr_percent,
        o.top1_next_word_acc_percent,
        o.top3_next_word_acc_percent,
        o.mid_word_acc_percent,
        o.acceptance_rate_percent,
        o.false_accept_risk_percent,
        pct(o.llm_next_word.top1, o.llm_next_word.answers),
        o.llm_next_word.top1,
        o.llm_next_word.answers,
        pct(o.llm_next_word.top3, o.llm_next_word.answers),
        o.llm_next_word.top3,
        o.llm_next_word.answers,
        pct(o.blended_next_word.top1, o.blended_next_word.answers),
        o.blended_next_word.top1,
        o.blended_next_word.answers,
        pct(o.blended_next_word.top3, o.blended_next_word.answers),
        o.blended_next_word.top3,
        o.blended_next_word.answers,
    );
    Ok(report.all_scenarios_passed)
}

/// Prefills `BuiltinProvider`'s Tier-1.5 word memory from a `<domain>\t<sentence>` TSV file,
/// optionally saving the binary snapshot for reproducible filled-memory evaluations.
fn prefill_builtin_memory(
    builtin: &BuiltinProvider,
    path: &std::path::Path,
    rounds: usize,
    sessions_per_round: usize,
    save_path: Option<&std::path::Path>,
) -> Result<(), String> {
    use core_types::{AppCategory, InputState};
    use semantic_llm::{build_prompt_context, DEFAULT_PROMPT_WINDOW_WORDS};

    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read prefill file '{}': {e}", path.display()))?;
    let rows: Vec<(AppCategory, &str)> = raw
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let (dom, sent) = trimmed.split_once('\t')?;
            let app = match dom {
                "chat" => AppCategory::Chat,
                "email" => AppCategory::Email,
                "docs" => AppCategory::Docs,
                "tech" => AppCategory::Tech,
                _ => AppCategory::General,
            };
            Some((app, sent))
        })
        .collect();

    builtin.reset_memory();
    builtin.set_learning_enabled(true);
    let chunk_size = (rows.len() / sessions_per_round.max(1)).max(1);

    for round in 0..rounds {
        for (idx, &(app, sentence)) in rows.iter().enumerate() {
            if sessions_per_round > 1 && idx > 0 && idx % chunk_size == 0 {
                builtin.start_new_memory_session();
            }
            let mut st = InputState::new();
            let mut prev: Option<String> = None;
            for (i, w) in sentence.split_whitespace().enumerate() {
                if i > 0 {
                    st.push_char(' ');
                    // Compute the hidden state once on the first pass; subsequent passes reuse
                    // the already-stored prototypes without redundant forward passes.
                    if round == 0 {
                        let _ = builtin.predict_sync_for_app(&st, app);
                    }
                }
                let key = build_prompt_context(&st, DEFAULT_PROMPT_WINDOW_WORDS)
                    .map(|c| c.context_key)
                    .unwrap_or_default();
                builtin.record_word(&key, prev.as_deref(), w, app);
                st.push_text(w);
                prev = Some(w.to_string());
            }
        }
        builtin.start_new_memory_session();
    }

    let snap = builtin.memory_snapshot();
    println!(
        "Prefilled Tier-1.5 memory ({} rows, rounds={}, sessions/round={}): promoted={} session={} contexts={} oov={}",
        rows.len(),
        rounds,
        sessions_per_round,
        snap.promoted_count,
        snap.session_count,
        snap.total_contexts,
        snap.oov_count
    );
    if let Some(out) = save_path {
        let bytes = builtin.export_memory_bytes()?;
        std::fs::write(out, &bytes)
            .map_err(|e| format!("Failed to write memory snapshot '{}': {e}", out.display()))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let args = CliArgs::parse();
    match execute_eval(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!(
                "FAIL: One or more scenarios exceeded the {:.2} ms P95 latency budget.",
                args.max_p95_ms
            );
            ExitCode::FAILURE
        }
        Err(err) => {
            error!("{}", err);
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use core_types::ascii_fold_tr;
    use model_format::{
        AsciiTargetEntry, BigramInput, ModelBundleWriter, VocabEntry, DOMAIN_ALL, DOMAIN_CHAT,
        DOMAIN_FORMAL, DOMAIN_TECH, HAS_APOSTROPHE, IS_TECH_SYNTHETIC,
    };

    #[test]
    fn full_four_scenario_replay_with_real_nlp_engine_and_style_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut writer = ModelBundleWriter::new();

        let words: &[(&str, u16, u16, u16, u16, u8)] = &[
            ("çok", 900, 950, 700, 600, 0),
            ("güzel", 850, 920, 650, 500, 0),
            ("oldu", 880, 930, 680, 600, 0),
            ("öldü", 400, 200, 700, 100, 0),
            ("merhaba", 800, 950, 500, 500, 0),
            ("nasılsın", 700, 940, 300, 400, 0),
            ("tamamdır", 650, 900, 200, 500, 0),
            ("görüşürüz", 750, 940, 400, 400, 0),
            ("teşekkürler", 820, 900, 800, 650, 0),
            ("kolay", 780, 880, 650, 600, 0),
            ("gelsin", 760, 880, 620, 580, 0),
            ("bilgilerinize", 400, 100, 980, 200, 0),
            ("sunarım", 350, 80, 990, 150, 0),
            ("saygılarımla", 400, 100, 990, 200, 0),
            ("çalışmalar", 600, 300, 950, 400, 0),
            ("dilerim", 500, 250, 950, 300, 0),
            ("dönüşünüzü", 350, 100, 960, 200, 0),
            ("bekliyorum", 650, 600, 940, 400, 0),
            ("docker'ı", 200, 100, 100, 980, IS_TECH_SYNTHETIC | HAS_APOSTROPHE),
            ("pr'ı", 200, 100, 100, 980, IS_TECH_SYNTHETIC | HAS_APOSTROPHE),
            ("merge", 250, 150, 150, 970, IS_TECH_SYNTHETIC),
            ("edelim", 600, 500, 500, 920, 0),
            ("deploy", 250, 150, 150, 980, IS_TECH_SYNTHETIC),
            ("ettim", 700, 700, 600, 950, 0),
            ("türkçe", 800, 750, 800, 750, 0),
            ("klavye", 650, 650, 500, 850, 0),
            ("trafik", 600, 400, 800, 200, 0),
            ("kazasında", 500, 300, 850, 100, 0),
        ];

        for &(w, gen, chat, formal, tech, flags) in words {
            let wid = writer
                .add_word(VocabEntry {
                    word: w.to_string(),
                    general_ppm: gen,
                    chat_ppm: chat,
                    formal_ppm: formal,
                    tech_ppm: tech,
                    flags,
                })
                .expect("add_word");

            let folded = ascii_fold_tr(w);
            if folded != w && w != "öldü" {
                writer.add_ascii_mapping(
                    folded,
                    vec![AsciiTargetEntry {
                        word_id: wid,
                        prior_q16: 60_000,
                        domain_flags: DOMAIN_ALL,
                    }],
                );
            }
        }

        // Disambiguated oldu / öldü ASCII mapping
        let id_oldu = writer.word_id("oldu").unwrap();
        let id_oldu_dead = writer.word_id("öldü").unwrap();
        writer.add_ascii_mapping(
            "oldu".to_string(),
            vec![
                AsciiTargetEntry {
                    word_id: id_oldu,
                    prior_q16: 45_000,
                    domain_flags: DOMAIN_ALL,
                },
                AsciiTargetEntry {
                    word_id: id_oldu_dead,
                    prior_q16: 20_000,
                    domain_flags: DOMAIN_FORMAL,
                },
            ],
        );

        let add_bi = |w: &mut ModelBundleWriter, a: &str, b: &str, score: u16, dom: u16| {
            let w1 = w.word_id(a).unwrap();
            let next_word = w.word_id(b).unwrap();
            w.add_bigram(BigramInput {
                w1,
                next_word,
                score_q16: score,
                domain_flags: dom,
            });
        };

        add_bi(&mut writer, "çok", "güzel", 62_000, DOMAIN_CHAT);
        add_bi(&mut writer, "güzel", "oldu", 62_000, DOMAIN_CHAT);
        add_bi(&mut writer, "merhaba", "nasılsın", 62_000, DOMAIN_CHAT);
        add_bi(&mut writer, "bilgilerinize", "sunarım", 65_000, DOMAIN_FORMAL);
        add_bi(&mut writer, "merge", "edelim", 62_000, DOMAIN_TECH);
        add_bi(&mut writer, "deploy", "ettim", 62_000, DOMAIN_TECH);
        add_bi(&mut writer, "kazasında", "öldü", 64_000, DOMAIN_FORMAL);

        writer.write_to_dir(dir.path()).expect("write_to_dir");

        let engine = TurkishNlpEngine::open(dir.path()).expect("open engine");
        let mut style = LocalStyleProfile::in_memory().expect("in-memory style");

        let scenarios = build_scenarios();
        let mut results = Vec::new();
        for sc in &scenarios {
            results.push(
                run_scenario_with_hooks(
                    sc,
                    &engine,
                    &mut style,
                    3.0,
                    engine_hooks(true),
                    &ReplayOptions::default(),
                )
                .expect("run_scenario"),
            );
        }

        let report = build_report(3.0, results);
        assert!(
            report.all_scenarios_passed,
            "Expected all scenarios P95 < 3.0ms:\n{}",
            format_report_table(&report)
        );
        assert!(
            report.overall.suggestions_accepted > 0,
            "Expected at least some accepted suggestions across scenarios"
        );
    }
}
