//! Diagnostic probe for the 66 hand-picked Turkish inputs across three engine modes
//! (Tier-1 only, Tier-1 + 30M, 30M only), both standalone and inside sentences, plus
//! live-typing vs `/api/preview` comparison and single-rejection penalty check.

use std::sync::Arc;

use core_types::{
    tr_to_lowercase, AppCategory, EditAction, InputState, StyleProfileStore, Suggestion,
    SuggestionEngine,
};
use nlp_engine::{SilenceReason, TurkishNlpEngine};
use semantic_llm::{AnswerSilenceReason, BuiltinProvider, SemanticBackend, BUILTIN_RULES};
use style_profile::LocalStyleProfile;

use crate::config::DaemonConfig;
use crate::controller::DaemonController;
use crate::harness::{EngineRef, HeadlessOverlayRenderer, MockPlatformAdapter, StyleRef};

/// All 66 inputs from `oniz.py` paired with a natural sentence context so the 30M model
/// has a non-empty `context_key`.
const PROBE_CASES: &[(&str, &str)] = &[
    ("teşekk", "Çok teşekk"),
    ("günayd", "Herkese günayd"),
    ("istanb", "Bugün istanb"),
    ("ankar", "Yarın ankar"),
    ("türkiy", "Bu yıl türkiy"),
    ("üniversit", "Yeni üniversit"),
    ("öğrenc", "Bütün öğrenc"),
    ("öğretm", "Bizim öğretm"),
    ("bilgisay", "Yeni bilgisay"),
    ("telefo", "Beni telefo"),
    ("televizy", "Akşam televizy"),
    ("arkadaş", "Yakın arkadaş"),
    ("hastan", "Bugün hastan"),
    ("kütüphan", "Yarın kütüphan"),
    ("restora", "Güzel restora"),
    ("cumhurbaş", "Sayın cumhurbaş"),
    ("başbak", "Yeni başbak"),
    ("belediy", "İstanbul belediy"),
    ("çalışm", "Bugün çalışm"),
    ("gazetec", "Ünlü gazetec"),
    ("mühend", "Genç mühend"),
    ("avukatl", "Ünlü avukatl"),
    ("hükümet", "Yeni hükümet"),
    ("ekonom", "Ülke ekonom"),
    ("politik", "Dış politik"),
    ("demokr", "Ülkede demokr"),
    ("futbolc", "Ünlü futbolc"),
    ("basketb", "Genç basketb"),
    ("tiyatr", "Akşam tiyatr"),
    ("edebiy", "Türk edebiy"),
    ("matemat", "Yarın matemat"),
    ("kimyas", "Bugün kimyas"),
    ("biyoloj", "Yarın biyoloj"),
    ("coğrafy", "Bugün coğrafy"),
    ("nası", "Bugün nası"),
    ("dersan", "Yarın dersan"),
    ("problemler", "Bu problemler"),
    ("teknoloj", "Yeni teknoloj"),
    ("programc", "İyi programc"),
    ("profesy", "Çok profesy"),
    ("müşter", "Yeni müşter"),
    ("şirketl", "Büyük şirketl"),
    ("fabrik", "Yeni fabrik"),
    ("havaal", "Sabah havaal"),
    ("otobü", "Şehir otobü"),
    ("istasy", "Tren istasy"),
    ("guzel", "Çok guzel"),
    ("cok", "Bu cok"),
    ("degil", "Öyle degil"),
    ("icin", "Senin icin"),
    ("dusun", "Biraz dusun"),
    ("soyle", "Bana soyle"),
    ("gunaydi", "Herkese gunaydi"),
    ("universite", "Bu universite"),
    ("ogrenci", "Her ogrenci"),
    ("calis", "Biraz calis"),
    ("buyuk", "Çok buyuk"),
    ("kucuk", "Çok kucuk"),
    ("dogru", "Bu dogru"),
    ("yanlis", "Çok yanlis"),
    ("simdi", "Ben simdi"),
    ("bugun", "Hava bugun"),
    ("yarin", "Belki yarin"),
    ("merhaba nas", "merhaba nas"),
    ("iyi ak", "iyi ak"),
    ("iyi gec", "iyi gec"),
];

fn full_word_from_suggestion(typed: &str, sug: &Suggestion) -> String {
    match sug {
        Suggestion::AppendSuffix { suffix, .. } => format!("{typed}{suffix}"),
        Suggestion::ReplaceCurrentWord { display, .. } => display.clone(),
    }
}

fn fmt_answer_reason(r: AnswerSilenceReason) -> String {
    match r {
        AnswerSilenceReason::NoCandidates => "aday_yok".to_string(),
        AnswerSilenceReason::BelowThreshold { best, required } => {
            format!("esik_alti({best:.2}<{required:.2})")
        }
        AnswerSilenceReason::LowMargin {
            best,
            second,
            required,
        } => format!("fark_az({best:.2}/{second:.2}<{required:.2})"),
        AnswerSilenceReason::HighEntropy { entropy, max } => {
            format!("yuksek_entropi({entropy:.2}>{max:.2})")
        }
    }
}

fn fmt_t1_reason(d: &nlp_engine::SuggestDiagnostic) -> String {
    match d.reason {
        SilenceReason::BelowThreshold | SilenceReason::DeasciifyRule => {
            let top = d.candidates.first().map_or(0.0, |c| c.1);
            format!("{}({top:.2}<{:.2})", d.reason.label(), d.required_threshold)
        }
        SilenceReason::LowMargin => {
            format!(
                "{}({:.2}<{:.2})",
                d.reason.label(),
                d.top1_vs_top2,
                d.required_margin
            )
        }
        other => other.label().to_string(),
    }
}

fn eval_one(
    text: &str,
    engine: &TurkishNlpEngine,
    builtin: Option<&Arc<BuiltinProvider>>,
    style: &LocalStyleProfile,
) -> (String, String, String, String) {
    let state = InputState::from_text(text);
    let typed = state.current_word();
    let app = AppCategory::General;

    // 1. Tier-1 only
    let (t1_sugs, t1_diag) = engine.diagnose_with_style(&state, app, true, Some(style), 4);
    let t1_res = if let Some(s) = t1_sugs.first() {
        format!("-> {} ({:.2})", full_word_from_suggestion(typed, s), s.confidence())
    } else {
        format!("SUS [{}]", fmt_t1_reason(&t1_diag))
    };
    let t1_top: String = t1_diag
        .candidates
        .iter()
        .take(3)
        .map(|(w, p, _, _)| format!("{w}:{p:.2}"))
        .collect::<Vec<_>>()
        .join(", ");

    // 2. Tier-1 + 30M (real DaemonController::preview_text path) & 3. 30M alone
    let (blend_res, m30_res) = if let Some(b) = builtin {
        let _ = b.predict_sync_for_app(&state, app);
        let ans_opt = b.answer_for_app(&state, app);

        let m30 = if let Some((ref ans, rules)) = ans_opt {
            let ranked = ans.rank(&[], typed, &rules);
            match ans.diagnose_choose_from_ranked(&ranked, typed, &rules) {
                Ok(c) => format!("-> {} ({:.2})", c.word, c.confidence),
                Err(r) => {
                    let top: String = ranked
                        .iter()
                        .take(3)
                        .map(|c| format!("{}:{:.2}", c.word, c.confidence))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("SUS [{}] ({top})", fmt_answer_reason(r))
                }
            }
        } else {
            "SUS [30m_baglam_yok]".to_string()
        };

        let blend = if let Some((ref ans, rules)) = ans_opt {
            let t1_opts = engine.word_ends_top_k(&state, app, true, Some(style), 40);
            if matches!(t1_opts.first(), Some(Suggestion::ReplaceCurrentWord { .. })) {
                format!("(T1-duzelt) {t1_res}")
            } else {
                let whole: Vec<(String, f32)> = t1_opts
                    .iter()
                    .filter(|s| matches!(s, Suggestion::AppendSuffix { .. }))
                    .map(|s| (full_word_from_suggestion(typed, s).trim().to_string(), s.confidence()))
                    .filter(|(w, _)| !w.contains(' '))
                    .collect();
                let ranked = ans.rank(&whole, typed, &rules);
                match ans.diagnose_choose_from_ranked(&ranked, typed, &rules) {
                    Ok(c) => format!("-> {} ({:.2})", c.word, c.confidence),
                    Err(r) => {
                        if let Some(root_c) = semantic_llm::LocalAnswer::common_root_fallback(
                            &ranked,
                            typed,
                            &rules,
                            |w| engine.reader().lookup_lexicon(w).is_some(),
                        ) {
                            format!("-> {} ({:.2}, kok)", root_c.word, root_c.confidence)
                        } else {
                            let top: String = ranked
                                .iter()
                                .take(3)
                                .map(|c| format!("{}:{:.2}", c.word, c.confidence))
                                .collect::<Vec<_>>()
                                .join(",");
                            format!("SUS [{}] ({top})", fmt_answer_reason(r))
                        }
                    }
                }
            }
        } else {
            format!("(T1-fallback) {t1_res}")
        };
        (blend, m30)
    } else {
        ("N/A".to_string(), "N/A".to_string())
    };

    (t1_res, blend_res, m30_res, t1_top)
}

/// Runs the full Step 1 diagnostic probe across all 66 inputs (standalone + in-sentence),
/// live-vs-preview analysis for "teşekk", and single-reject penalty test.
pub fn run_probe(engine: &TurkishNlpEngine, backend: Option<&Arc<SemanticBackend>>) {
    let builtin = match backend.map(Arc::as_ref) {
        Some(SemanticBackend::Builtin(b)) => Some(b),
        _ => None,
    };
    let style = LocalStyleProfile::in_memory().expect("in-memory style");

    for (label, use_sentence) in [
        ("TEK BASINA (oniz.py gibi: ' ' + kelime)", false),
        ("CUMLE ICINDE (30M baglami acik)", true),
    ] {
        println!("\n======================================================================");
        println!("PROBE: {label}");
        println!("======================================================================");
        let mut t1_hit = 0usize;
        let mut blend_hit = 0usize;
        let mut m30_hit = 0usize;
        for &(raw, sent) in PROBE_CASES {
            let input = if use_sentence {
                sent.to_string()
            } else {
                format!(" {raw}")
            };
            let (t1, blend, m30, t1_top) = eval_one(&input, engine, builtin, &style);
            if t1.starts_with("->") {
                t1_hit += 1;
            }
            if blend.starts_with("->") || blend.contains("->") {
                blend_hit += 1;
            }
            if m30.starts_with("->") {
                m30_hit += 1;
            }
            println!(
                "{:<18} | T1: {:<28} | T1+30M: {:<40} | 30M: {:<35} | T1 adaylar: [{}]",
                input.trim(),
                t1,
                blend,
                m30,
                t1_top
            );
        }
        println!(
            "TOPLAM ({label}): T1={t1_hit}/{} | T1+30M={blend_hit}/{} | 30M={m30_hit}/{}",
            PROBE_CASES.len(),
            PROBE_CASES.len(),
            PROBE_CASES.len()
        );
    }

    // Check Issue #5: live typing "teşekk" step-by-step vs preview_text(" teşekk")
    println!("\n======================================================================");
    println!("MADDE 5 TANI: Canli yazim ('teşekk') vs preview_text(' teşekk')");
    println!("======================================================================");
    let mut style2 = LocalStyleProfile::in_memory().expect("style");
    let platform = MockPlatformAdapter::new(AppCategory::General, "notepad.exe");
    let mut ctrl = DaemonController::new(
        platform,
        EngineRef(engine),
        StyleRef(&mut style2),
        HeadlessOverlayRenderer::default(),
        DaemonConfig::default(),
    )
    .with_style_aware_suggester(|eng, st, app, d, style, lim| {
        eng.0.suggest_candidates_with_style(st, app, d, Some(style), lim)
    })
    .with_next_words(|eng, st, app, style, lim| {
        eng.0.predict_next_word_top_k(st, app, Some(style), lim)
    })
    .with_word_ends(|eng, st, app, d, style, lim| {
        eng.0.word_ends_top_k(st, app, d, Some(style), lim)
    });
    if let Some(b) = builtin {
        ctrl = ctrl.with_builtin_model(Arc::clone(b));
    }
    let _ = ctrl.handle_action(EditAction::FocusChanged {
        hwnd: 0x1000,
        timestamp_ms: 100,
    });
    let mut ts = 200u64;
    let mut built = String::new();
    for ch in "teşekk".chars() {
        built.push(ch);
        ts += 60;
        let out = ctrl
            .handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: ts,
            })
            .expect("insert");
        let prev = ctrl.preview_text(&format!(" {built}"));
        let prev_str = prev
            .map(|(s, _)| full_word_from_suggestion(&built, &s))
            .unwrap_or_else(|| "NONE".to_string());
        println!("  Harf '{built}' -> Canli: {out:?} | preview_text(' {built}'): {prev_str}");
    }
    // Also test Chat vs General for "teşekk"
    for app in [
        AppCategory::General,
        AppCategory::Chat,
        AppCategory::Email,
        AppCategory::Docs,
        AppCategory::Tech,
    ] {
        let st = InputState::from_text(" teşekk");
        let (sugs, diag) = engine.diagnose_with_style(&st, app, true, None, 3);
        let top: String = diag
            .candidates
            .iter()
            .take(3)
            .map(|(w, p, _, _)| format!("{w}:{p:.2}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  App={app:?} 'teşekk' -> {} | sebep={} | adaylar=[{top}]",
            sugs.first()
                .map(|s| full_word_from_suggestion("teşekk", s))
                .unwrap_or_else(|| "NONE".to_string()),
            fmt_t1_reason(&diag)
        );
    }

    // Check Issue #4: single rejection penalty on common words
    println!("\n======================================================================");
    println!("MADDE 4 TANI: Tek geri alma (record_rejected x1 ve x2) etkisi");
    println!("======================================================================");
    for (prefix, word) in [
        ("merh", "merhaba"),
        ("teşekkürl", "teşekkürler"),
        ("istanb", "istanbul"),
        ("bilgisay", "bilgisayar"),
    ] {
        let mut st_prof = LocalStyleProfile::in_memory().expect("style");
        let state = InputState::from_text(&format!(" {prefix}"));
        let before = engine
            .suggest_with_style(&state, AppCategory::General, true, Some(&st_prof))
            .map(|s| format!("{} ({:.2})", full_word_from_suggestion(prefix, &s), s.confidence()))
            .unwrap_or_else(|| "NONE".to_string());
        st_prof.record_rejected(AppCategory::General, &[], word);
        let boost1 = st_prof.score_boost(AppCategory::General, &[], word);
        let after1 = engine
            .suggest_with_style(&state, AppCategory::General, true, Some(&st_prof))
            .map(|s| format!("{} ({:.2})", full_word_from_suggestion(prefix, &s), s.confidence()))
            .unwrap_or_else(|| "NONE".to_string());
        st_prof.record_rejected(AppCategory::General, &[], word);
        let boost2 = st_prof.score_boost(AppCategory::General, &[], word);
        let after2 = engine
            .suggest_with_style(&state, AppCategory::General, true, Some(&st_prof))
            .map(|s| format!("{} ({:.2})", full_word_from_suggestion(prefix, &s), s.confidence()))
            .unwrap_or_else(|| "NONE".to_string());
        println!(
            "  '{prefix}' -> '{word}': once={before} | 1.ret(boost={boost1:.3})={after1} | 2.ret(boost={boost2:.3})={after2}"
        );
    }

    // Also test valid ASCII-spelled Turkish words (corruption risk check for 3c!)
    println!("\n======================================================================");
    println!("3c RISK KONTROLU: Dogru yazilmis ASCII Turkce kelimeler (bozulmamali)");
    println!("======================================================================");
    let valid_ascii_words = [
        "oldu", "al", "kar", "kurt", "sac", "ac", "yaz", "kaz", "son", "sol",
        "kol", "yol", "bol", "don", "on", "ok", "uz", "su", "bu", "ne",
        "de", "da", "ve", "ki", "ama", "ile", "icin", "degil", "simdi",
        "kadar", "sonra", "olarak", "zaman", "insan", "sadece", "ancak",
        "fazla", "bilgi", "yer", "gun", "yil", "ev", "el", "goz", "soz",
        "yuz", "ozel", "guzel", "buyuk", "kucuk", "dogru", "yanlis",
        "kod", "test", "git", "build", "api", "data", "server", "client",
        "alan", "anlam", "ara", "art", "asla", "ay", "az", "bak", "bana",
        "bas", "ben", "bir", "biz", "can", "daha", "ders", "dil", "dur",
    ];
    let mut corrupted = Vec::new();
    let mut restored = Vec::new();
    for w in valid_ascii_words {
        let st = InputState::from_text(&format!(" {w}"));
        let res = engine.suggest_with_style(&st, AppCategory::General, true, None);
        if let Some(Suggestion::ReplaceCurrentWord { display, confidence, .. }) = res {
            let low = tr_to_lowercase(&display);
            if low != w {
                if engine.reader().lookup_lexicon(w).is_some()
                    && !matches!(
                        w,
                        "icin" | "degil" | "simdi" | "gun" | "yil" | "goz" | "soz"
                            | "yuz" | "ozel" | "guzel" | "buyuk" | "kucuk" | "dogru" | "yanlis"
                    )
                {
                    corrupted.push(format!("{w}->{low}({confidence:.2})"));
                } else {
                    restored.push(format!("{w}->{low}({confidence:.2})"));
                }
            }
        }
    }
    let _ = BUILTIN_RULES;
    println!("  Duzeltilen bozuk ASCII ({}): {}", restored.len(), restored.join(", "));
    println!("  Bozulan gecerli kelime ({}): {}", corrupted.len(), corrupted.join(", "));
}

/// Measures the exact 1st-pass vs 2nd-pass effect of typing the same sentence twice in one session:
/// first diagnoses `"günaydın demokr"` directly, then replays every sentence in `scenarios` twice
/// back-to-back on the same engine and counts lost vs gained suggestions & acceptances.
pub fn run_repeat_pass(
    engine: &TurkishNlpEngine,
    scenarios: &[crate::scenarios::ReplayScenario],
    options: &crate::harness::ReplayOptions,
) {
    use std::collections::HashMap;
    use crate::harness::{run_scenario_with_hooks, EngineHooks};
    use crate::scenarios::ReplayScenario;

    println!("\n======================================================================");
    println!("TEKRAR YAZIM TANI: 'günaydın demokr' 1. kez vs 2. kez (bos profil)");
    println!("======================================================================");
    engine.clear_session_cache();
    let st_q = InputState::from_text("günaydın demokr");
    let (s1, d1) = engine.diagnose_with_style(&st_q, AppCategory::General, true, None, 3);
    println!(
        "  1. kez: {} | sebep={} | oov_mass={:.3} | adaylar={:?}",
        s1.first()
            .map(|s| format!("{} ({:.2})", full_word_from_suggestion("demokr", s), s.confidence()))
            .unwrap_or_else(|| "NONE".into()),
        fmt_t1_reason(&d1),
        d1.oov_mass,
        d1.candidates.iter().take(3).collect::<Vec<_>>()
    );
    // Simulate typing "günaydın demokratik " once into session cache
    let _ = engine.suggest_with_style(
        &InputState::from_text("günaydın demokratik "),
        AppCategory::General,
        true,
        None,
    );
    let (s2, d2) = engine.diagnose_with_style(&st_q, AppCategory::General, true, None, 3);
    println!(
        "  2. kez: {} | sebep={} | oov_mass={:.3} | adaylar={:?}",
        s2.first()
            .map(|s| format!("{} ({:.2})", full_word_from_suggestion("demokr", s), s.confidence()))
            .unwrap_or_else(|| "NONE".into()),
        fmt_t1_reason(&d2),
        d2.oov_mass,
        d2.candidates.iter().take(3).collect::<Vec<_>>()
    );

    // Measure 2-pass across all sentences in `scenarios`
    engine.clear_session_cache();
    let mut p1_shown = 0usize;
    let mut p1_acc = 0usize;
    let mut p1_opp = 0usize;
    let mut p1_base_ks = 0usize;
    let mut p1_act_ks = 0usize;
    let mut p2_shown = 0usize;
    let mut p2_acc = 0usize;
    let mut p2_opp = 0usize;
    let mut p2_base_ks = 0usize;
    let mut p2_act_ks = 0usize;

    let mut lost_shown = 0usize;
    let mut gained_shown = 0usize;
    let mut lost_accepted_word = 0usize;
    let mut gained_accepted_word = 0usize;
    let mut same_key_compared = 0usize;
    let mut lost_examples: Vec<String> = Vec::new();

    let hooks = EngineHooks {
        suggest: Some(|eng: &EngineRef<'_, TurkishNlpEngine>, st, app, d, style, lim| {
            eng.0.suggest_candidates_with_style(st, app, d, Some(style), lim)
        }),
        next_words: Some(|eng: &EngineRef<'_, TurkishNlpEngine>, st, app, style, lim| {
            eng.0.predict_next_word_top_k(st, app, Some(style), lim)
        }),
        word_ends: Some(|eng: &EngineRef<'_, TurkishNlpEngine>, st, app, d, style, lim| {
            eng.0.word_ends_top_k(st, app, d, Some(style), lim)
        }),
        diagnose: None,
    };

    // Per-sentence keystroke comparison (Tier-1 decision path directly, isolating SessionRecencyCache!)
    for sc in scenarios {
        for case in &sc.cases {
            engine.clear_session_cache();
            let words: Vec<&str> = case.typed_input.split_whitespace().collect();
            let mut pass_key_shown: [HashMap<(usize, usize), Option<String>>; 2] =
                [HashMap::new(), HashMap::new()];
            let mut pass_word_acc: [HashMap<usize, bool>; 2] = [HashMap::new(), HashMap::new()];

            for pass in 0..2 {
                let mut buf = String::new();
                for (wi, &w) in words.iter().enumerate() {
                    let target_low = tr_to_lowercase(w);
                    let chars: Vec<char> = w.chars().collect();
                    let mut accepted_this_word = false;
                    for (ci, &ch) in chars.iter().enumerate() {
                        buf.push(ch);
                        let st = InputState::from_text(&buf);
                        let sug = engine.suggest_with_style(&st, sc.app_category, sc.deasciify_enabled, None);
                        let disp = sug.as_ref().map(|s| full_word_from_suggestion(&w[..w.char_indices().nth(ci + 1).map(|(b, _)| b).unwrap_or(w.len())], s));
                        let is_hit = disp.as_deref().is_some_and(|d| tr_to_lowercase(d) == target_low)
                            && (ci + 1 < chars.len());
                        if is_hit {
                            accepted_this_word = true;
                        }
                        pass_key_shown[pass].insert((wi, ci), disp);
                    }
                    pass_word_acc[pass].insert(wi, accepted_this_word);
                    buf.push(' ');
                    // Trigger session cache observation at word boundary (just like real typing!)
                    let _ = engine.suggest_with_style(
                        &InputState::from_text(&buf),
                        sc.app_category,
                        sc.deasciify_enabled,
                        None,
                    );
                }
            }

            for (wi, &w) in words.iter().enumerate() {
                let a1 = *pass_word_acc[0].get(&wi).unwrap_or(&false);
                let a2 = *pass_word_acc[1].get(&wi).unwrap_or(&false);
                if a1 && !a2 {
                    lost_accepted_word += 1;
                } else if !a1 && a2 {
                    gained_accepted_word += 1;
                }
                let chars: Vec<char> = w.chars().collect();
                for ci in 0..chars.len() {
                    same_key_compared += 1;
                    let s1 = pass_key_shown[0].get(&(wi, ci)).and_then(|o| o.as_ref());
                    let s2 = pass_key_shown[1].get(&(wi, ci)).and_then(|o| o.as_ref());
                    match (s1, s2) {
                        (Some(w1), None) => {
                            lost_shown += 1;
                            if lost_examples.len() < 8 && wi > 0 {
                                let pref: String = chars[..=ci].iter().collect();
                                lost_examples.push(format!(
                                    "'{} {}' (hedef={}) -> 1.kez={}, 2.kez=NONE",
                                    words[wi - 1],
                                    pref,
                                    w,
                                    w1
                                ));
                            }
                        }
                        (None, Some(_)) => {
                            gained_shown += 1;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Also measure full end-to-end replay Pass 1 vs Pass 2 (with real DaemonController + style + optional 30M)
        engine.clear_session_cache();
        let mut style = LocalStyleProfile::in_memory().expect("style");
        let single_pass = ReplayScenario {
            id: sc.id,
            name: sc.name,
            app_category: sc.app_category,
            process_name: sc.process_name,
            deasciify_enabled: sc.deasciify_enabled,
            cases: sc.cases.clone(),
        };
        let (m1, _) = run_scenario_with_hooks(
            &single_pass,
            engine,
            &mut style,
            3.0,
            EngineHooks {
                suggest: hooks.suggest,
                next_words: hooks.next_words,
                word_ends: hooks.word_ends,
                diagnose: None,
            },
            options,
        )
        .expect("pass 1");
        let (m2, _) = run_scenario_with_hooks(
            &single_pass,
            engine,
            &mut style,
            3.0,
            EngineHooks {
                suggest: hooks.suggest,
                next_words: hooks.next_words,
                word_ends: hooks.word_ends,
                diagnose: None,
            },
            options,
        )
        .expect("pass 2");
        p1_shown += m1.suggestions_shown;
        p1_acc += m1.suggestions_accepted;
        p1_opp += m1.keystroke_opportunities;
        p1_base_ks += m1.baseline_keystrokes;
        p1_act_ks += m1.actual_keystrokes;
        p2_shown += m2.suggestions_shown;
        p2_acc += m2.suggestions_accepted;
        p2_opp += m2.keystroke_opportunities;
        p2_base_ks += m2.baseline_keystrokes;
        p2_act_ks += m2.actual_keystrokes;
    }

    let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 * 100.0 };
    println!("\n=== IKI GECISLI OLCUM (SessionRecencyCache, her cumle 2 kez arka arkaya) ===");
    println!(
        "  Karsilastirilan tus={same_key_compared} | 2. geciste KAYBOLAN oneri={lost_shown} ({:.2}%) | KAZANILAN oneri={gained_shown} ({:.2}%)",
        pct(lost_shown, same_key_compared),
        pct(gained_shown, same_key_compared),
    );
    println!(
        "  Kelime bazinda: 1. geciste dogru tamamlanip 2. geciste KAYBOLAN={lost_accepted_word} | KAZANILAN={gained_accepted_word}"
    );
    for ex in &lost_examples {
        println!("    Ornek kayip: {ex}");
    }
    println!("\n=== TAM REPLAY 1. GECIS vs 2. GECIS (DaemonController) ===");
    let ksr1 = pct(p1_base_ks.saturating_sub(p1_act_ks), p1_base_ks);
    let ksr2 = pct(p2_base_ks.saturating_sub(p2_act_ks), p2_base_ks);
    println!(
        "  1. gecis: KSR={ksr1:.2}%, Acc={:.2}% ({p1_acc}/{p1_shown}), Show={:.2}% ({p1_shown}/{p1_opp})",
        pct(p1_acc, p1_shown),
        pct(p1_shown, p1_opp),
    );
    println!(
        "  2. gecis: KSR={ksr2:.2}%, Acc={:.2}% ({p2_acc}/{p2_shown}), Show={:.2}% ({p2_shown}/{p2_opp})",
        pct(p2_acc, p2_shown),
        pct(p2_shown, p2_opp),
    );
}
