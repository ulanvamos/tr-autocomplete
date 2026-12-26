//! Keystroke-by-keystroke replay driver running `DaemonController` with an in-process
//! mock platform adapter and headless overlay renderer.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use core_types::{
    tr_to_lowercase, AppCategory, CaretContext, CoreError, EditAction, FocusState, InputState,
    OverlayRenderer, PlatformAdapter, Rect, RenderCommand, RenderMode, StyleProfileStore,
    Suggestion, SuggestionEngine,
};

use nlp_engine::{SilenceReason, SuggestDiagnostic};
use semantic_llm::{AnswerSilenceReason, SemanticBackend, SemanticCandidate};

use crate::bootstrap::SentenceCounts;
use crate::config::DaemonConfig;
use crate::controller::DaemonController;
use crate::metrics::{DiagnosticStats, MetricsAccumulator, ScenarioMetrics};
use crate::scenarios::ReplayScenario;

/// Lightweight reference adapter allowing a single loaded `SuggestionEngine` to be shared
/// across all replay scenarios without reloading the model bundle.
pub struct EngineRef<'a, E: SuggestionEngine>(pub &'a E);

impl<E: SuggestionEngine> SuggestionEngine for EngineRef<'_, E> {
    fn suggest(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
    ) -> Option<Suggestion> {
        self.0.suggest(state, app, deasciify_enabled)
    }

    fn suggest_candidates(
        &self,
        state: &InputState,
        app: AppCategory,
        deasciify_enabled: bool,
        limit: usize,
    ) -> Vec<Suggestion> {
        self.0
            .suggest_candidates(state, app, deasciify_enabled, limit)
    }

    fn contains_word(&self, word_lower: &str) -> bool {
        self.0.contains_word(word_lower)
    }
}

/// Lightweight mutable reference adapter allowing a `StyleProfileStore` to be passed into
/// `DaemonController` across multiple replay scenarios.
pub struct StyleRef<'a, S: StyleProfileStore>(pub &'a mut S);

impl<S: StyleProfileStore> StyleProfileStore for StyleRef<'_, S> {
    fn record_word(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        self.0.record_word(app, prev_words, word);
    }

    fn record_accepted(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        self.0.record_accepted(app, prev_words, word);
    }

    fn record_rejected(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
        self.0.record_rejected(app, prev_words, word);
    }

    fn score_boost(&self, app: AppCategory, prev_words: &[String], candidate: &str) -> f32 {
        self.0.score_boost(app, prev_words, candidate)
    }

    fn start_new_session(&mut self) {
        self.0.start_new_session();
    }

    fn reset(&mut self) -> Result<(), CoreError> {
        self.0.reset()
    }

    fn export_json(&self) -> Result<String, CoreError> {
        self.0.export_json()
    }
}

/// Controllable in-memory `PlatformAdapter` simulating an active editable document buffer.
pub struct MockPlatformAdapter {
    events: VecDeque<EditAction>,
    focus: FocusState,
    caret: CaretContext,
    document: String,
    hwkb_enabled: bool,
}

impl MockPlatformAdapter {
    pub fn new(app_category: AppCategory, process_name: &str) -> Self {
        let is_chromium = matches!(
            tr_to_lowercase(process_name).as_str(),
            "chrome.exe" | "msedge.exe" | "discord.exe" | "slack.exe" | "whatsapp.exe"
        );
        Self {
            events: VecDeque::new(),
            focus: FocusState {
                hwnd: 0x1000,
                process_name: process_name.to_string(),
                window_title: format!("Replay Eval - {process_name}"),
                app_category,
                focus_verified: true,
                is_password: false,
                is_editable: true,
                is_menu_open: false,
                is_denylisted: false,
                is_fullscreen_game: false,
            },
            caret: CaretContext {
                rect: Some(Rect::new(160, 240, 2, 18)),
                control_bounds: Some(Rect::new(40, 80, 960, 600)),
                font_height_px: Some(16.0),
                font_family: Some("Segoe UI".to_string()),
                is_end_of_line: true,
                is_dark_theme: Some(false),
                app_category,
                process_name: process_name.to_string(),
                window_title: format!("Replay Eval - {process_name}"),
                is_chromium_or_electron: is_chromium,
            },
            document: String::new(),
            hwkb_enabled: false,
        }
    }

    pub fn reset_document(&mut self) {
        self.document.clear();
    }

    pub fn push_user_char(&mut self, ch: char) {
        self.document.push(ch);
    }

    #[cfg(test)]
    pub fn document(&self) -> &str {
        &self.document
    }
}

impl PlatformAdapter for MockPlatformAdapter {
    fn poll_event(&mut self) -> Option<EditAction> {
        self.events.pop_front()
    }

    fn query_focus(&self) -> Result<FocusState, CoreError> {
        Ok(self.focus.clone())
    }

    fn query_caret(&self) -> Result<CaretContext, CoreError> {
        Ok(self.caret.clone())
    }

    fn inject_append(&mut self, text: &str) -> Result<(), CoreError> {
        self.document.push_str(text);
        Ok(())
    }

    fn inject_replace(
        &mut self,
        backspaces: usize,
        replacement: &str,
        _is_electron: bool,
    ) -> Result<(), CoreError> {
        for _ in 0..backspaces {
            self.document.pop();
        }
        self.document.push_str(replacement);
        Ok(())
    }

    fn is_hwkb_text_prediction_enabled(&self) -> bool {
        self.hwkb_enabled
    }
}

/// Zero-overhead headless `OverlayRenderer` recording render/hide transitions for offline eval.
#[derive(Debug, Default)]
pub struct HeadlessOverlayRenderer {
    last_command: Option<RenderCommand>,
    visible: bool,
    render_count: usize,
    hide_count: usize,
}

#[cfg(test)]
impl HeadlessOverlayRenderer {
    pub fn last_command(&self) -> Option<&RenderCommand> {
        self.last_command.as_ref()
    }

    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn render_count(&self) -> usize {
        self.render_count
    }

    pub fn hide_count(&self) -> usize {
        self.hide_count
    }
}

impl OverlayRenderer for HeadlessOverlayRenderer {
    fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError> {
        self.render_count += 1;
        self.visible = cmd.mode != RenderMode::Suppressed && cmd.suggestion.is_some();
        self.last_command = Some(cmd.clone());
        Ok(())
    }

    fn hide(&mut self) -> Result<(), CoreError> {
        self.hide_count += 1;
        self.visible = false;
        Ok(())
    }
}

/// Executes a single Turkish replay scenario keystroke-by-keystroke on `DaemonController`,
/// measuring per-keystroke latency, KSR, Acceptance Rate, and False-Accept Risk.
#[cfg(test)]
pub fn run_scenario<E: SuggestionEngine, S: StyleProfileStore>(
    scenario: &ReplayScenario,
    engine: &E,
    style: &mut S,
    max_p95_ms: f64,
) -> Result<(ScenarioMetrics, Vec<f64>), CoreError> {
    run_scenario_with_suggester(scenario, engine, style, max_p95_ms, None)
}

/// Optional ungated Top-K next-word predictor callback for measuring language-model Top-1/Top-3
/// next-word accuracy independently of UI confidence gating.
pub type NextWordTopKFn<E> =
    fn(&E, &InputState, AppCategory, &dyn StyleProfileStore, usize) -> Vec<Suggestion>;

/// Optional diagnostic hook matching the Tier-1 decision path for `--diagnose`.
pub type DiagnoseFn<E> =
    fn(&E, &InputState, AppCategory, bool, &dyn StyleProfileStore, usize) -> (Vec<Suggestion>, SuggestDiagnostic);

/// Executes a single Turkish replay scenario with an optional direct style-aware suggester hook
/// (e.g., wiring `TurkishNlpEngine::suggest_candidates_with_style`).
#[allow(dead_code)]
pub fn run_scenario_with_suggester<'a, E: SuggestionEngine, S: StyleProfileStore>(
    scenario: &ReplayScenario,
    engine: &'a E,
    style: &mut S,
    max_p95_ms: f64,
    style_suggester: Option<crate::controller::StyleAwareSuggestFn<EngineRef<'a, E>>>,
) -> Result<(ScenarioMetrics, Vec<f64>), CoreError> {
    run_scenario_with_hooks(
        scenario,
        engine,
        style,
        max_p95_ms,
        EngineHooks {
            suggest: style_suggester,
            next_words: None,
            word_ends: None,
            diagnose: None,
        },
        &ReplayOptions::default(),
    )
}

/// Default longest real time the replay waits for the LLM after each space or accepted word.
const DEFAULT_LLM_WAIT: Duration = Duration::from_millis(280);

/// Optional parts of the pipeline exercised by the replay.
#[derive(Clone)]
pub struct ReplayOptions {
    /// Local LLM. The simulated user pauses at every space until its answer is in, so the result
    /// is the best case for someone who reads the suggestions.
    pub llm: Option<Arc<SemanticBackend>>,
    /// Longest real time to wait for the LLM; keep it a little above the LLM's hard timeout.
    pub llm_wait: Duration,
    /// Suggest the next word right after an accepted one.
    pub chain: bool,
    /// Collect silence-reason & candidate-coverage diagnostics (`--diagnose`).
    pub diagnose: bool,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            llm: None,
            llm_wait: DEFAULT_LLM_WAIT,
            chain: true,
            diagnose: false,
        }
    }
}

type ReplayController<'e, 's, E, S> = DaemonController<
    MockPlatformAdapter,
    EngineRef<'e, E>,
    StyleRef<'s, S>,
    HeadlessOverlayRenderer,
>;

/// Lets the controller pick up the LLM answer for the next word slot.
fn wait_for_llm<E: SuggestionEngine, S: StyleProfileStore>(
    controller: &mut ReplayController<'_, '_, E, S>,
    options: &ReplayOptions,
    ts_ms: u64,
) {
    let Some(llm) = &options.llm else { return };
    let is_done = || match llm.as_ref() {
        SemanticBackend::Kumru(k) => k.answered_generation_id() >= k.current_generation_id(),
        SemanticBackend::Builtin(b) => b.answered_generation_id() >= b.current_generation_id(),
        SemanticBackend::Cloud(_) => true,
    };
    let deadline = Instant::now() + options.llm_wait;
    while Instant::now() < deadline && !is_done() {
        std::thread::sleep(Duration::from_millis(1));
    }
    controller.tick(ts_ms);
}

/// Number of upcoming target words a next-word suggestion gets right (0 if any word is wrong).
fn matching_words(suggestion: &Suggestion, targets: &[&str]) -> usize {
    let Suggestion::AppendSuffix { suffix, .. } = suggestion else {
        return 0;
    };
    let words: Vec<String> = suffix.split_whitespace().map(tr_to_lowercase).collect();
    let all_match = words.len() <= targets.len()
        && words
            .iter()
            .zip(targets)
            .all(|(w, t)| *w == tr_to_lowercase(t));
    if all_match && suffix.trim().chars().count() >= 2 {
        words.len()
    } else {
        0
    }
}

/// Functions of the Tier-1 engine beyond [`SuggestionEngine`]; each may be left out.
pub struct EngineHooks<E> {
    pub suggest: Option<crate::controller::StyleAwareSuggestFn<E>>,
    /// Next words and word completions with their probability, without deciding what to show.
    pub next_words: Option<NextWordTopKFn<E>>,
    pub word_ends: Option<crate::controller::StyleAwareSuggestFn<E>>,
    pub diagnose: Option<DiagnoseFn<E>>,
}

/// Result of one replay scenario run, including the additive raw counters of every sentence.
#[derive(Debug, Clone)]
pub struct ScenarioRun {
    pub metrics: ScenarioMetrics,
    pub latencies_ms: Vec<f64>,
    pub sentence_counts: Vec<SentenceCounts>,
}

/// Same as [`run_scenario_with_suggester`] with an optional ungated Top-K next-word evaluator hook.
pub fn run_scenario_with_hooks<'a, E: SuggestionEngine, S: StyleProfileStore>(
    scenario: &ReplayScenario,
    engine: &'a E,
    style: &mut S,
    max_p95_ms: f64,
    hooks: EngineHooks<EngineRef<'a, E>>,
    options: &ReplayOptions,
) -> Result<(ScenarioMetrics, Vec<f64>), CoreError> {
    let run = run_scenario_with_hooks_detailed(scenario, engine, style, max_p95_ms, hooks, options)?;
    Ok((run.metrics, run.latencies_ms))
}

/// Like [`run_scenario_with_hooks`], but also returns per-sentence raw numerator/denominator
/// counters for bootstrap confidence intervals and `--per-sentence-out`.
pub fn run_scenario_with_hooks_detailed<'a, E: SuggestionEngine, S: StyleProfileStore>(
    scenario: &ReplayScenario,
    engine: &'a E,
    style: &mut S,
    max_p95_ms: f64,
    hooks: EngineHooks<EngineRef<'a, E>>,
    options: &ReplayOptions,
) -> Result<ScenarioRun, CoreError> {
    let EngineHooks {
        suggest: style_suggester,
        next_words: next_word_top_k,
        word_ends,
        diagnose: diagnose_fn,
    } = hooks;
    let platform = MockPlatformAdapter::new(scenario.app_category, scenario.process_name);
    let renderer = HeadlessOverlayRenderer::default();
    let config = DaemonConfig {
        deasciify_enabled: scenario.deasciify_enabled,
        chain_suggestions: options.chain,
        ..DaemonConfig::default()
    };

    let mut controller = DaemonController::new(
        platform,
        EngineRef(engine),
        StyleRef(style),
        renderer,
        config,
    );
    if let Some(suggester) = style_suggester {
        controller = controller.with_style_aware_suggester(suggester);
    }
    if let Some(f) = next_word_top_k {
        controller = controller.with_next_words(f);
    }
    if let Some(f) = word_ends {
        controller = controller.with_word_ends(f);
    }
    if let Some(llm) = &options.llm {
        controller = match llm.as_ref() {
            SemanticBackend::Builtin(b) => controller.with_builtin_model(Arc::clone(b)),
            _ => controller.with_semantic_backend(Arc::clone(llm)),
        };
    }

    let mut acc = MetricsAccumulator::default();
    acc.diagnostics.enabled = options.diagnose;
    let mut sentence_counts = Vec::with_capacity(scenario.cases.len());
    let mut ts_ms: u64 = 1_000;

    for case in &scenario.cases {
        acc.sentences_evaluated += 1;
        let sentence_before = acc.raw_counts();
        // Fresh focus cycle per sentence case.
        controller.platform_mut().reset_document();
        controller.handle_action(EditAction::FocusChanged {
            hwnd: 0x1000,
            timestamp_ms: ts_ms,
        })?;
        ts_ms += 50;

        acc.baseline_keystrokes += case.typed_input.chars().count();

        let typed_words: Vec<&str> = case.typed_input.split_whitespace().collect();
        let target_words: Vec<&str> = case.expected_target.split_whitespace().collect();

        let mut word_idx = 0usize;
        while word_idx < typed_words.len() && word_idx < target_words.len() {
            let typed_word = typed_words[word_idx];
            let target_word = target_words[word_idx];
            let target_lower = tr_to_lowercase(target_word);
            let two_word_target_lower = if word_idx + 1 < target_words.len() {
                Some(format!(
                    "{target_lower} {}",
                    tr_to_lowercase(target_words[word_idx + 1])
                ))
            } else {
                None
            };

            // Right after an accepted word: accept chained suggestions while they are right.
            if controller.input_state().has_pending_undo() {
                wait_for_llm(&mut controller, options, ts_ms);
                if let Some(suggestion) = controller.active_suggestion().cloned() {
                    acc.keystroke_opportunities += 1;
                    acc.suggestions_shown += 1;
                    let matched = matching_words(&suggestion, &target_words[word_idx..]);
                    if matched > 0 {
                        ts_ms += 160;
                        controller.handle_action(EditAction::AcceptTab {
                            timestamp_ms: ts_ms,
                        })?;
                        acc.suggestions_accepted += 1;
                        acc.actual_keystrokes += 1;
                        word_idx += matched;
                        continue;
                    }
                    acc.suggestions_mismatched += 1;
                }
                type_space(&mut controller, &mut acc, &mut ts_ms)?;
            }

            // Check post-space next-word prediction accuracy and whether active suggestion matches!
            if word_idx > 0 {
                wait_for_llm(&mut controller, options, ts_ms);
                acc.next_word_opportunities += 1;
                acc.keystroke_opportunities += 1;
                if options.diagnose {
                    acc.diagnostics.buckets[0].opportunities += 1;
                }
                let top3 = match next_word_top_k {
                    Some(f) => f(
                        &EngineRef(engine),
                        controller.input_state(),
                        scenario.app_category,
                        controller.style().0,
                        3,
                    ),
                    None => match style_suggester {
                        Some(f) => f(
                            &EngineRef(engine),
                            controller.input_state(),
                            scenario.app_category,
                            scenario.deasciify_enabled,
                            controller.style().0,
                            3,
                        ),
                        None => engine.suggest_candidates(
                            controller.input_state(),
                            scenario.app_category,
                            scenario.deasciify_enabled,
                            3,
                        ),
                    },
                };
                let matches_next = |s: &Suggestion| -> bool {
                    if let Suggestion::AppendSuffix { suffix, .. } = s {
                        let c = tr_to_lowercase(suffix.trim());
                        c == target_lower
                            || two_word_target_lower.as_deref() == Some(c.as_str())
                            || c.split_whitespace().next() == Some(target_lower.as_str())
                    } else {
                        false
                    }
                };
                if top3.first().is_some_and(matches_next) {
                    acc.next_word_top1_hits += 1;
                }
                if top3.iter().take(3).any(matches_next) {
                    acc.next_word_top3_hits += 1;
                }
                let answer = options
                    .llm
                    .as_ref()
                    .and_then(|l| l.local_answer_for_app(controller.input_state(), scenario.app_category));
                if let Some((answer, rules)) = answer {
                    let tier1 = next_word_top_k.map_or_else(Vec::new, |f| {
                        f(
                            &EngineRef(engine),
                            controller.input_state(),
                            scenario.app_category,
                            controller.style().0,
                            40,
                        )
                            .iter()
                            .map(|s| (s.display_text().trim().to_string(), s.confidence()))
                            .filter(|(w, _)| !w.contains(' '))
                            .collect()
                    });
                    let single_words = |list: &[SemanticCandidate]| -> Vec<String> {
                        let words = list.iter().map(|c| tr_to_lowercase(&c.word));
                        words.filter(|w| !w.contains(' ')).take(3).collect()
                    };
                    let is_right = |w: &str| w == target_lower;
                    acc.llm_next_word.count(&single_words(&answer.rank(&[], "", &rules)), is_right);
                    let both = answer.rank(&tier1, "", &rules);
                    acc.blended_next_word.count(&single_words(&both), is_right);
                }

                if let Some(suggestion) = controller.active_suggestion().cloned() {
                    acc.suggestions_shown += 1;
                    if options.diagnose {
                        acc.diagnostics.buckets[0].shown += 1;
                    }
                    let matched = matching_words(&suggestion, &target_words[word_idx..]);
                    if matched > 0 {
                        ts_ms += 160;
                        let t0 = Instant::now();
                        controller.handle_action(EditAction::AcceptTab {
                            timestamp_ms: ts_ms,
                        })?;
                        acc.record_latency(t0.elapsed().as_secs_f64() * 1000.0);
                        acc.suggestions_accepted += 1;
                        if options.diagnose {
                            acc.diagnostics.buckets[0].accepted += 1;
                        }
                        acc.actual_keystrokes += 1;
                        word_idx += matched;
                        // The space (or a chained suggestion) is handled at the top of the loop.
                        continue;
                    }
                    acc.suggestions_mismatched += 1;
                } else if options.diagnose {
                    record_silence_diagnostic(
                        &mut acc.diagnostics,
                        0,
                        controller.input_state(),
                        scenario.app_category,
                        scenario.deasciify_enabled,
                        &EngineRef(engine),
                        controller.style().0,
                        diagnose_fn,
                        next_word_top_k,
                        word_ends,
                        options.llm.as_deref(),
                        &target_lower,
                    );
                }
            }

            // Type the word character-by-character until completed or accepted via Tab.
            acc.mid_word_opportunities += 1;
            let typed_chars: Vec<char> = typed_word.chars().collect();
            let is_first_word = word_idx == 0;
            if options.diagnose && is_first_word {
                acc.diagnostics.first_word_baseline_ks += typed_chars.len();
            }
            let mut char_idx = 0;
            let mut words_advanced = 1usize;

            while char_idx < typed_chars.len() {
                let ch = typed_chars[char_idx];
                ts_ms += 60;
                controller.platform_mut().push_user_char(ch);
                let t0 = Instant::now();
                controller.handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: ts_ms,
                })?;
                acc.record_latency(t0.elapsed().as_secs_f64() * 1000.0);
                acc.actual_keystrokes += 1;
                acc.keystroke_opportunities += 1;
                char_idx += 1;
                let cur_prefix_len = char_idx;
                let bucket_idx = DiagnosticStats::bucket_index(cur_prefix_len);
                if options.diagnose {
                    acc.diagnostics.buckets[bucket_idx].opportunities += 1;
                    if is_first_word {
                        acc.diagnostics.first_word.opportunities += 1;
                        acc.diagnostics.first_word_actual_ks += 1;
                    }
                }

                let at_end = char_idx == typed_chars.len();
                let is_valid_ascii_target = at_end
                    && typed_word.is_ascii()
                    && tr_to_lowercase(typed_word) == target_lower;
                if options.diagnose && is_valid_ascii_target {
                    acc.diagnostics.valid_ascii_words += 1;
                }

                if let Some(suggestion) = controller.active_suggestion().cloned() {
                    acc.suggestions_shown += 1;
                    if options.diagnose {
                        acc.diagnostics.buckets[bucket_idx].shown += 1;
                        if is_first_word {
                            acc.diagnostics.first_word.shown += 1;
                        }
                    }
                    let cur_word = controller.input_state().current_word();
                    let matches_two = two_word_target_lower.as_deref().is_some_and(|two_target| {
                        suggestion_matches_word(cur_word, &suggestion, two_target, false)
                    });
                    let matches_one =
                        suggestion_matches_word(cur_word, &suggestion, &target_lower, at_end);

                    if matches_two || matches_one {
                        ts_ms += 160;
                        let t_tab = Instant::now();
                        controller.handle_action(EditAction::AcceptTab {
                            timestamp_ms: ts_ms,
                        })?;
                        acc.record_latency(t_tab.elapsed().as_secs_f64() * 1000.0);
                        acc.suggestions_accepted += 1;
                        if options.diagnose {
                            acc.diagnostics.buckets[bucket_idx].accepted += 1;
                            if is_first_word {
                                acc.diagnostics.first_word.accepted += 1;
                                acc.diagnostics.first_word_actual_ks += 1;
                            }
                        }
                        acc.mid_word_completed_words += 1;
                        acc.actual_keystrokes += 1;
                        words_advanced = if matches_two { 2 } else { 1 };
                        break;
                    } else {
                        acc.suggestions_mismatched += 1;
                        if options.diagnose
                            && is_valid_ascii_target
                            && matches!(suggestion, Suggestion::ReplaceCurrentWord { .. })
                        {
                            acc.diagnostics.valid_ascii_corrupted += 1;
                        }
                        if suggestion_is_valid_prefix(cur_word, &suggestion, &target_lower) {
                            acc.suggestions_prefix_hit += 1;
                            if options.diagnose {
                                acc.diagnostics.buckets[bucket_idx].prefix_hits += 1;
                                if is_first_word {
                                    acc.diagnostics.first_word.prefix_hits += 1;
                                }
                            }
                        }
                    }
                } else if options.diagnose {
                    if is_first_word {
                        acc.diagnostics.first_word.silent += 1;
                    }
                    record_silence_diagnostic(
                        &mut acc.diagnostics,
                        cur_prefix_len,
                        controller.input_state(),
                        scenario.app_category,
                        scenario.deasciify_enabled,
                        &EngineRef(engine),
                        controller.style().0,
                        diagnose_fn,
                        next_word_top_k,
                        word_ends,
                        options.llm.as_deref(),
                        &target_lower,
                    );
                }
            }

            word_idx += words_advanced;

            // Emit space between words (triggers Mode B post-space next-word prediction).
            // After an accepted word the top of the loop looks for a chained suggestion first.
            if word_idx < typed_words.len() && !controller.input_state().has_pending_undo() {
                type_space(&mut controller, &mut acc, &mut ts_ms)?;
            }
        }
        sentence_counts.push(acc.raw_counts().since(&sentence_before));
    }

    let metrics = acc.finalize(scenario.id, scenario.name, max_p95_ms);
    Ok(ScenarioRun {
        metrics,
        latencies_ms: acc.latencies_ms,
        sentence_counts,
    })
}

fn type_space<E: SuggestionEngine, S: StyleProfileStore>(
    controller: &mut ReplayController<'_, '_, E, S>,
    acc: &mut MetricsAccumulator,
    ts_ms: &mut u64,
) -> Result<(), CoreError> {
    *ts_ms += 60;
    controller.platform_mut().push_user_char(' ');
    let started = Instant::now();
    controller.handle_action(EditAction::WordBoundary {
        ch: ' ',
        timestamp_ms: *ts_ms,
    })?;
    acc.record_latency(started.elapsed().as_secs_f64() * 1000.0);
    acc.actual_keystrokes += 1;
    Ok(())
}

/// Returns `true` if a non-exact mid-word suggestion is a valid proper prefix of `target_lower`
/// that genuinely extends `current_word` (e.g. `öğrenc` -> `öğrenci` when target is `öğrencinin`).
fn suggestion_is_valid_prefix(
    current_word: &str,
    suggestion: &Suggestion,
    target_lower: &str,
) -> bool {
    let cur_len = current_word.chars().count();
    let cand_lower = match suggestion {
        Suggestion::AppendSuffix { suffix, .. } => {
            if suffix.chars().count() < 2 && !(current_word.ends_with('\'') && !suffix.is_empty()) {
                return false;
            }
            tr_to_lowercase(format!("{current_word}{suffix}").trim())
        }
        Suggestion::ReplaceCurrentWord {
            backspaces,
            replacement,
            ..
        } => {
            let mut chars: Vec<char> = current_word.chars().collect();
            let keep = chars.len().saturating_sub(*backspaces);
            chars.truncate(keep);
            let mut candidate: String = chars.into_iter().collect();
            candidate.push_str(replacement);
            tr_to_lowercase(candidate.trim())
        }
    };
    cand_lower != target_lower
        && cand_lower.chars().count() > cur_len
        && target_lower.starts_with(cand_lower.as_str())
}

/// Classifies why a decision point stayed silent and whether `target_lower` (or a valid proper
/// prefix of `target_lower`) was already present in the ungated candidate list.
#[allow(clippy::too_many_arguments)]
fn record_silence_diagnostic<'a, E: SuggestionEngine>(
    stats: &mut DiagnosticStats,
    prefix_len: usize,
    state: &InputState,
    app: AppCategory,
    deasciify: bool,
    engine: &EngineRef<'a, E>,
    style: &dyn StyleProfileStore,
    diagnose_fn: Option<DiagnoseFn<EngineRef<'a, E>>>,
    next_word_top_k: Option<NextWordTopKFn<EngineRef<'a, E>>>,
    word_ends: Option<crate::controller::StyleAwareSuggestFn<EngineRef<'a, E>>>,
    llm: Option<&SemanticBackend>,
    target_lower: &str,
) {
    let bucket_idx = DiagnosticStats::bucket_index(prefix_len);
    stats.buckets[bucket_idx].silent += 1;

    let typed = state.current_word();
    let typed_chars = typed.chars().count();

    // Check if the blended 30M + Tier-1 path actually made the decision here.
    if let Some(backend) = llm {
        if let Some((answer, rules)) = backend.local_answer_for_app(state, app) {
            let tier1_opts = if typed.is_empty() {
                next_word_top_k.map_or_else(Vec::new, |f| f(engine, state, app, style, 40))
            } else {
                word_ends.map_or_else(Vec::new, |f| f(engine, state, app, deasciify, style, 40))
            };
            if !matches!(tier1_opts.first(), Some(Suggestion::ReplaceCurrentWord { .. })) {
                let whole: Vec<(String, f32)> = tier1_opts
                    .iter()
                    .filter(|s| matches!(s, Suggestion::AppendSuffix { .. }))
                    .map(|s| {
                        let w = match s {
                            Suggestion::AppendSuffix { suffix, .. } => {
                                if typed.is_empty() {
                                    suffix.trim().to_string()
                                } else {
                                    format!("{typed}{suffix}").trim().to_string()
                                }
                            }
                            Suggestion::ReplaceCurrentWord { display, .. } => {
                                display.trim().to_string()
                            }
                        };
                        (w, s.confidence())
                    })
                    .filter(|(w, _)| !w.contains(' '))
                    .collect();
                let ranked = answer.rank(&whole, typed, &rules);
                let reason = match answer.diagnose_choose_from_ranked(&ranked, typed, &rules) {
                    Ok(_) => SilenceReason::Shown,
                    Err(AnswerSilenceReason::NoCandidates) => SilenceReason::NoCandidates,
                    Err(AnswerSilenceReason::BelowThreshold { .. }) => {
                        SilenceReason::BelowThreshold
                    }
                    Err(AnswerSilenceReason::LowMargin { .. }) => SilenceReason::LowMargin,
                    Err(AnswerSilenceReason::HighEntropy { .. }) => SilenceReason::HighEntropy,
                };
                stats.record_reason(prefix_len, reason);
                let target_in = ranked.iter().any(|c| tr_to_lowercase(&c.word) == target_lower);
                let prefix_in = !typed.is_empty()
                    && ranked.iter().any(|c| {
                        let w = tr_to_lowercase(&c.word);
                        w != target_lower
                            && w.chars().count() > typed_chars
                            && target_lower.starts_with(w.as_str())
                    });
                if target_in {
                    stats.buckets[bucket_idx].target_in_pool_when_silent += 1;
                }
                if prefix_in {
                    stats.buckets[bucket_idx].prefix_in_pool_when_silent += 1;
                }
                return;
            }
        }
    }

    // Otherwise Tier-1 made the decision.
    if let Some(f) = diagnose_fn {
        let (_, diag) = f(engine, state, app, deasciify, style, 4);
        stats.record_reason(prefix_len, diag.reason);
        let target_in = diag
            .candidates
            .iter()
            .any(|(w, ..)| tr_to_lowercase(w) == target_lower);
        let prefix_in = !typed.is_empty()
            && diag.candidates.iter().any(|(w, ..)| {
                let lw = tr_to_lowercase(w);
                lw != target_lower
                    && lw.chars().count() > typed_chars
                    && target_lower.starts_with(lw.as_str())
            });
        if target_in {
            stats.buckets[bucket_idx].target_in_pool_when_silent += 1;
        }
        if prefix_in {
            stats.buckets[bucket_idx].prefix_in_pool_when_silent += 1;
        }
    } else {
        stats.record_reason(prefix_len, SilenceReason::NoCandidates);
    }
}

fn suggestion_matches_word(
    current_word: &str,
    suggestion: &Suggestion,
    target_lower: &str,
    at_end_of_typed_word: bool,
) -> bool {
    match suggestion {
        Suggestion::AppendSuffix { suffix, .. } => {
            let candidate = format!("{current_word}{suffix}");
            let cand_lower = tr_to_lowercase(candidate.trim());
            cand_lower == target_lower
                && (suffix.chars().count() >= 2
                    || (current_word.ends_with('\'') && !suffix.is_empty()))
        }
        Suggestion::ReplaceCurrentWord {
            backspaces,
            replacement,
            ..
        } => {
            let mut chars: Vec<char> = current_word.chars().collect();
            let keep = chars.len().saturating_sub(*backspaces);
            chars.truncate(keep);
            let mut candidate: String = chars.into_iter().collect();
            candidate.push_str(replacement);
            let cand_lower = tr_to_lowercase(candidate.trim());
            // Accept exact deasciify/morphological word match (either mid-word saving chars or at end fixing diacritics).
            cand_lower == target_lower
                && (at_end_of_typed_word || current_word.chars().count() < target_lower.chars().count())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenarios::build_scenarios;
    use core_types::SuggestionSource;

    struct DemoEngine;

    impl SuggestionEngine for DemoEngine {
        fn suggest(
            &self,
            state: &InputState,
            _app: AppCategory,
            deasciify_enabled: bool,
        ) -> Option<Suggestion> {
            self.suggest_candidates(state, _app, deasciify_enabled, 1)
                .into_iter()
                .next()
        }

        fn suggest_candidates(
            &self,
            state: &InputState,
            _app: AppCategory,
            deasciify_enabled: bool,
            _limit: usize,
        ) -> Vec<Suggestion> {
            let cur = state.current_word();
            if cur == "merh" {
                return vec![Suggestion::AppendSuffix {
                    suffix: "aba".into(),
                    confidence: 0.9,
                    source: SuggestionSource::Lexicon,
                }];
            }
            if cur == "cok" && deasciify_enabled {
                return vec![Suggestion::ReplaceCurrentWord {
                    backspaces: 3,
                    replacement: "çok".into(),
                    display: "çok".into(),
                    confidence: 0.9,
                    source: SuggestionSource::Deasciifier,
                }];
            }
            Vec::new()
        }
    }

    #[derive(Default)]
    struct NoOpStyle;

    impl StyleProfileStore for NoOpStyle {
        fn record_word(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn record_accepted(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn record_rejected(&mut self, _app: AppCategory, _prev_words: &[String], _word: &str) {}
        fn score_boost(&self, _app: AppCategory, _prev_words: &[String], _candidate: &str) -> f32 {
            0.0
        }
        fn start_new_session(&mut self) {}
        fn reset(&mut self) -> Result<(), CoreError> {
            Ok(())
        }
        fn export_json(&self) -> Result<String, CoreError> {
            Ok("{}".into())
        }
    }

    #[test]
    fn replay_harness_runs_all_scenarios_under_budget() {
        let scenarios = build_scenarios();
        let engine = DemoEngine;
        let mut style = NoOpStyle;
        for sc in &scenarios {
            let (metrics, _) = run_scenario(sc, &engine, &mut style, 3.0).unwrap();
            assert!(metrics.events_timed > 0);
            assert!(metrics.passed_p95);
        }

        // Also verify per-sentence raw counts sum exactly to the scenario totals.
        let detailed = run_scenario_with_hooks_detailed(
            &scenarios[0],
            &engine,
            &mut style,
            3.0,
            EngineHooks {
                suggest: None,
                next_words: None,
                word_ends: None,
                diagnose: None,
            },
            &ReplayOptions::default(),
        )
        .unwrap();
        assert_eq!(detailed.sentence_counts.len(), scenarios[0].cases.len());
        let summed = crate::bootstrap::totals_of(&detailed.sentence_counts);
        assert_eq!(summed.baseline_keystrokes as usize, detailed.metrics.baseline_keystrokes);
        assert_eq!(summed.actual_keystrokes as usize, detailed.metrics.actual_keystrokes);
        assert_eq!(summed.keystroke_opportunities as usize, detailed.metrics.keystroke_opportunities);
        assert_eq!(summed.suggestions_shown as usize, detailed.metrics.suggestions_shown);
        assert_eq!(summed.suggestions_accepted as usize, detailed.metrics.suggestions_accepted);
        assert_eq!(summed.suggestions_mismatched as usize, detailed.metrics.suggestions_mismatched);
        assert_eq!(summed.suggestions_prefix_hit as usize, detailed.metrics.suggestions_prefix_hit);
        assert_eq!(summed.next_word_opportunities as usize, detailed.metrics.next_word_opportunities);
        assert_eq!(summed.next_word_top1_hits as usize, detailed.metrics.next_word_top1_hits);
        assert_eq!(summed.next_word_top3_hits as usize, detailed.metrics.next_word_top3_hits);
        assert_eq!(summed.mid_word_opportunities as usize, detailed.metrics.mid_word_opportunities);
        assert_eq!(summed.mid_word_completed_words as usize, detailed.metrics.mid_word_completed_words);
        assert_eq!(summed.llm_next_word_answers, detailed.metrics.llm_next_word.answers as u64);
        assert_eq!(summed.blended_next_word_answers, detailed.metrics.blended_next_word.answers as u64);

        // Also verify mock platform document + headless renderer counters directly.
        let mut plat = MockPlatformAdapter::new(AppCategory::Chat, "whatsapp.exe");
        plat.push_user_char('c');
        plat.inject_replace(1, "çok", true).unwrap();
        assert_eq!(plat.document(), "çok");

        let mut renderer = HeadlessOverlayRenderer::default();
        renderer
            .render(&RenderCommand {
                mode: RenderMode::FloatingPill,
                suggestion: Some(Suggestion::AppendSuffix {
                    suffix: " güzel".into(),
                    confidence: 0.9,
                    source: SuggestionSource::Ngram,
                }),
                caret: CaretContext::default(),
                ..RenderCommand::default()
            })
            .unwrap();
        assert!(renderer.visible());
        assert_eq!(renderer.render_count(), 1);
        assert!(renderer.last_command().is_some());
        renderer.hide().unwrap();
        assert!(!renderer.visible());
        assert_eq!(renderer.hide_count(), 1);
    }
}
