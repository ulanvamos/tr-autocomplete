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
    space_style, BuiltinProvider, KumruConfig, KumruSemanticProvider, LlamaServerConfig, SemanticBackend,
    SemanticMode, SemanticRules, BUILTIN_RULES,
    DEFAULT_LLAMA_SERVER_PATH, GPU_N_PREDICT,
};

use crate::harness::{run_scenario_with_hooks, EngineHooks, EngineRef, ReplayOptions};
use crate::metrics::{build_report, format_report_table};
use crate::scenarios::{build_scenarios, load_heldout_scenarios};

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

fn start_llm(args: &CliArgs) -> Result<Option<Arc<SemanticBackend>>, String> {
    if let Some(path) = &args.builtin_model {
        let provider = BuiltinProvider::open(path, parse_rules(&args.rules, BUILTIN_RULES)?)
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

    let mut all_passed = report.all_scenarios_passed;

    if let Some(heldout_dir) = &args.heldout {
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
                "scenarios_report": report,
                "heldout_report": heldout_report,
            }))
            .map_err(|e| format!("Failed to serialize JSON report: {e}"))?;
            println!("\n{json}");
            return Ok(all_passed);
        }
    }

    if args.json {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize JSON report: {e}"))?;
        println!("\n{json}");
    }

    Ok(all_passed)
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
