//! The small model that ships with the app. It runs inside the app on two CPU cores: no server, no
//! graphics card, nothing to download.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{AppCategory, CoreError, InputState, SemanticFuture, SemanticProvider, Suggestion};
use crossbeam_channel::{unbounded, Receiver, Sender};
use style_profile::{is_sensitive_chunk, is_sensitive_or_pii};
use tier15_lm::{
    EmbeddedRagStore, MemoryConfig, NextWords, Tier15Model, WordMemory, WordMemorySnapshot,
};
use tracing::info;

use crate::answer::{LocalAnswer, SemanticRules, WordGuess};
use crate::client::{build_prompt_context, PromptContext, DEFAULT_PROMPT_WINDOW_WORDS};
use crate::power::SemanticMode;
use crate::provider::{NoteSearch, SemanticPredictionResult, SentenceNote};

/// More cores hardly make it faster, but take them from the program the user is typing in.
const THREADS: usize = 2;
/// Beginnings of words listed per answer.
const LISTED: usize = 40;
/// How many of the likeliest words are read on to see where they end.
const FOLLOWED: usize = 3;
/// Share of the shorter beginnings ("gö") that go on with exactly the letters typed ("görü").
const SHORTER_FITS: f32 = 0.1;

/// Limits tuned for this model with `replay_eval`.
pub const BUILTIN_RULES: SemanticRules = SemanticRules {
    force_new_word: false,
    min_prob: 0.30,
    // A close second does not make the best word less likely to be right.
    min_margin: 0.02,
    max_entropy: 2.65,
    min_continuation_prob: 0.65,
    min_prefix_prob: 0.28,
    llm_weight: 0.6,
};

#[inline]
pub(crate) const fn app_tag(app: AppCategory) -> u8 {
    match app {
        AppCategory::General => 0,
        AppCategory::Chat => 1,
        AppCategory::Email => 2,
        AppCategory::Docs => 3,
        AppCategory::Tech => 4,
    }
}

enum Command {
    Predict(u64, PromptContext, AppCategory),
    Notes(Vec<(u64, String, String)>),
    Shutdown,
}

/// What the model expects after `context_key`.
#[derive(Default)]
struct Slot {
    context_key: String,
    app: AppCategory,
    next: NextWords,
}

struct Shared {
    model: Arc<Tier15Model>,
    notes: EmbeddedRagStore,
    memory: Arc<WordMemory>,
    memory_enabled: AtomicBool,
    learning_enabled: AtomicBool,
    rules: SemanticRules,
    slot: Mutex<Slot>,
    /// Precomputed next-word distribution for the first word of a sentence (empty `context_key`),
    /// computed once at load time with `"\n"` so keystroke 1 has zero extra forward-pass latency.
    first_word_next: NextWords,
    /// Id of the newest request; older ones are dropped.
    requested: AtomicU64,
    answered: AtomicU64,
}

/// Runs the built-in model on its own thread.
pub struct BuiltinProvider {
    shared: Arc<Shared>,
    enabled: AtomicBool,
    commands: Sender<Command>,
    results: Receiver<SemanticPredictionResult>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl BuiltinProvider {
    /// Loads the model file and starts the worker with personalized contextual word memory enabled.
    pub fn open(path: &Path, rules: SemanticRules) -> Result<Self, CoreError> {
        Self::open_with_memory(path, rules, MemoryConfig::default(), true)
    }

    /// Loads the model file with an explicit [`MemoryConfig`] and initial memory toggle (used for
    /// ablation benchmarks and tests).
    pub fn open_with_memory(
        path: &Path,
        rules: SemanticRules,
        memory_config: MemoryConfig,
        memory_enabled: bool,
    ) -> Result<Self, CoreError> {
        let started = Instant::now();
        let model = Tier15Model::open(path, THREADS)
            .map_err(|e| CoreError::InvalidFormat(format!("{}: {e}", path.display())))?;
        let first_word_next = {
            let mut st = model.new_state();
            model.next_words(&mut st, "\n", FOLLOWED)
        };
        info!(ms = started.elapsed().as_millis(), "Built-in model loaded");
        let shared = Arc::new(Shared {
            notes: EmbeddedRagStore::new(Arc::clone(&model)),
            memory: Arc::new(WordMemory::with_config(memory_config)),
            memory_enabled: AtomicBool::new(memory_enabled),
            learning_enabled: AtomicBool::new(true),
            model,
            rules,
            slot: Mutex::default(),
            first_word_next,
            requested: AtomicU64::new(0),
            answered: AtomicU64::new(0),
        });
        let (commands, inbox) = unbounded();
        let (outbox, results) = unbounded();
        let for_worker = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("trflow-builtin-model".into())
            .spawn(move || run(&for_worker, &inbox, &outbox))?;
        Ok(Self {
            shared,
            enabled: AtomicBool::new(true),
            commands,
            results,
            worker: Mutex::new(Some(worker)),
        })
    }

    /// The search in those notes, for a larger model that has none of its own.
    #[must_use]
    pub fn note_search(&self) -> NoteSearch {
        let shared = Arc::clone(&self.shared);
        Arc::new(move |sentence| shared.notes.retrieve_context(sentence, 1, 240))
    }

    /// Replaces the personal notes the model may use, as `(id, title, text)`.
    pub fn set_notes(&self, notes: Vec<(u64, String, String)>) {
        let _ = self.commands.send(Command::Notes(notes));
    }

    /// Enables or disables personalized contextual word memory fusion at runtime.
    pub fn set_memory_enabled(&self, enabled: bool) {
        self.shared.memory_enabled.store(enabled, Ordering::Release);
    }

    #[must_use]
    pub fn is_memory_enabled(&self) -> bool {
        self.shared.memory_enabled.load(Ordering::Acquire)
    }

    /// Enables or disables observing new words into memory (used by strict post-sentence benchmarks).
    pub fn set_learning_enabled(&self, enabled: bool) {
        self.shared.learning_enabled.store(enabled, Ordering::Release);
    }

    /// Loads encrypted-at-rest (caller decrypts via DPAPI) word memory bytes into the model.
    pub fn load_memory_bytes(&self, bytes: &[u8]) -> Result<(), String> {
        self.shared.memory.load_bytes(bytes)
    }

    /// Serializes durable promoted entries + salted staging hashes (caller encrypts via DPAPI).
    pub fn export_memory_bytes(&self) -> Result<Vec<u8>, String> {
        self.shared.memory.to_bytes()
    }

    #[must_use]
    pub fn is_memory_dirty(&self) -> bool {
        self.shared.memory.is_dirty()
    }

    pub fn mark_memory_clean(&self) {
        self.shared.memory.mark_clean();
    }

    pub fn mark_memory_dirty(&self) {
        self.shared.memory.mark_dirty();
    }

    pub fn start_new_memory_session(&self) {
        self.shared.memory.start_new_session();
    }

    pub fn reset_memory(&self) {
        self.shared.memory.reset();
    }

    /// Builds a snapshot of personal Tier-1.5 word memory for Dashboard UI & JSON export.
    #[must_use]
    pub fn memory_snapshot(&self) -> WordMemorySnapshot {
        self.shared
            .memory
            .snapshot(|lower| self.shared.model.has_word_start(lower))
    }

    /// Records a completed word typed by the user using the ALREADY-COMPUTED 384-dim hidden state
    /// cached for `context_key` (zero extra forward passes!). Strictly filtered by PII rules.
    pub fn record_word(
        &self,
        context_key: &str,
        prev_word: Option<&str>,
        word: &str,
        app: AppCategory,
    ) {
        self.observe_word_internal(context_key, prev_word, word, app, false);
    }

    /// Records a suggestion accepted by the user (zero extra forward passes, PII-filtered).
    pub fn record_accepted(
        &self,
        context_key: &str,
        prev_word: Option<&str>,
        word: &str,
        app: AppCategory,
    ) {
        self.observe_word_internal(context_key, prev_word, word, app, true);
    }

    /// Records a dismissed (`Esc`) or undone (`Backspace`) suggestion to damp future repeats.
    pub fn record_rejected(&self, word: &str, app: AppCategory) {
        if !self.is_memory_enabled() || word.trim().is_empty() || is_secret(word) {
            return;
        }
        self.shared.memory.record_rejected(word, app_tag(app));
    }

    /// Explicitly adds and pins a word from the Dashboard UI.
    pub fn pin_word(&self, word: &str, app: AppCategory) -> Result<String, String> {
        let trimmed = word.trim();
        if trimmed.is_empty() || is_secret(trimmed) {
            return Err("Bu kelime hassas bilgi içerdiği için kaydedilemez.".to_string());
        }
        self.shared.memory.pin_word(trimmed, app_tag(app))
    }

    /// Removes a word completely from Tier-1.5 personal word memory (promoted, staged, hashes).
    pub fn forget_word(&self, word: &str) -> bool {
        self.shared.memory.forget_word(word)
    }

    fn observe_word_internal(
        &self,
        _context_key: &str,
        prev_word: Option<&str>,
        word: &str,
        app: AppCategory,
        accepted: bool,
    ) {
        if !self.is_memory_enabled() || !self.shared.learning_enabled.load(Ordering::Acquire) {
            return;
        }
        let trimmed = word.trim();
        if trimmed.is_empty() || is_secret(trimmed) {
            return;
        }
        let clean_prev = prev_word.filter(|p| !p.trim().is_empty() && !is_secret(p));
        let _ = self
            .shared
            .memory
            .observe_word(trimmed, clean_prev, app_tag(app), accepted);
    }

    pub fn mode(&self) -> SemanticMode {
        if self.enabled.load(Ordering::Acquire) { SemanticMode::On } else { SemanticMode::Off }
    }

    pub fn set_mode(&self, mode: SemanticMode) {
        self.enabled.store(mode != SemanticMode::Off, Ordering::Release);
        self.cancel_pending();
    }

    pub fn toggle_enabled(&self) -> bool {
        let on = self.mode() == SemanticMode::Off;
        self.set_mode(if on { SemanticMode::On } else { SemanticMode::Off });
        on
    }

    /// Light enough to run on battery too.
    pub fn is_power_permitted(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn current_generation_id(&self) -> u64 {
        self.shared.requested.load(Ordering::Acquire)
    }

    /// Id of the newest request that is finished, whether or not it led to a suggestion.
    pub fn answered_generation_id(&self) -> u64 {
        self.shared.answered.load(Ordering::Acquire)
    }

    pub fn cancel_pending(&self) -> u64 {
        self.shared.requested.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn clear_shortlist_cache(&self) {
        if let Ok(mut slot) = self.shared.slot.lock() {
            *slot = Slot::default();
        }
    }

    /// Asks for the next word; an unfinished word is judged by what was expected before it.
    pub fn request_prediction(&self, state: &InputState) -> Option<u64> {
        self.request_prediction_for_app(state, AppCategory::General)
    }

    /// App-aware prediction request so Tier-1.5 personal word memory weights app affinity accurately.
    pub fn request_prediction_for_app(&self, state: &InputState, app: AppCategory) -> Option<u64> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, DEFAULT_PROMPT_WINDOW_WORDS)?;
        if context.context_key.is_empty() {
            return None;
        }
        let id = self.cancel_pending();
        self.commands.send(Command::Predict(id, context, app)).ok()?;
        Some(id)
    }

    /// The newest result, if it is still about the current text.
    pub fn poll_latest_result(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        let newest = self.current_generation_id();
        self.results
            .try_iter()
            .filter(|r| r.generation_id == newest && r.buffer_snapshot == state.buffer())
            .last()
    }

    /// Waits for the answer; for benchmarks.
    pub fn predict_sync(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        self.predict_sync_for_app(state, AppCategory::General)
    }

    pub fn predict_sync_for_app(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<SemanticPredictionResult> {
        let id = self.request_prediction_for_app(state, app)?;
        let deadline = Instant::now() + Duration::from_secs(1);
        while self.answered_generation_id() < id && Instant::now() < deadline {
            thread::sleep(Duration::from_micros(200));
        }
        self.poll_latest_result(state)
    }

    /// What the model expects at the word `state` is in; `None` if nothing fits.
    pub fn answer_for(&self, state: &InputState) -> Option<(LocalAnswer, SemanticRules)> {
        self.answer_for_app(state, AppCategory::General)
    }

    pub fn answer_for_app(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<(LocalAnswer, SemanticRules)> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, DEFAULT_PROMPT_WINDOW_WORDS)?;
        let answer = self.shared.answer(&context, app)?;
        Some((answer, self.shared.rules))
    }

    pub fn suggest_from_cached_shortlist(&self, state: &InputState) -> Option<Suggestion> {
        self.suggest_from_cached_shortlist_for_app(state, AppCategory::General)
    }

    pub fn suggest_from_cached_shortlist_for_app(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<Suggestion> {
        let (answer, rules) = self.answer_for_app(state, app)?;
        let typed = state.current_word();
        answer.choose(&[], typed, &rules)?.to_suggestion_for_prefix(typed)
    }

    pub fn shutdown(&self) {
        self.cancel_pending();
        let _ = self.commands.send(Command::Shutdown);
        if let Some(worker) = self.worker.lock().ok().and_then(|mut w| w.take()) {
            let _ = worker.join();
        }
    }
}

impl Drop for BuiltinProvider {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl SemanticProvider for BuiltinProvider {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        app: AppCategory,
        _deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        Box::pin(async move { self.predict_sync_for_app(state, app)?.suggestion })
    }
}

/// What the word memory never keeps, however a word gets there.
fn is_secret(word: &str) -> bool {
    is_sensitive_or_pii(word) || is_sensitive_chunk(word)
}

impl Shared {
    fn is_newest(&self, id: u64) -> bool {
        id == self.requested.load(Ordering::Acquire)
    }

    fn answer(&self, context: &PromptContext, app: AppCategory) -> Option<LocalAnswer> {
        let slot_guard;
        let next_ref: &NextWords = if context.context_key.is_empty() {
            if context.current_word.chars().count() < 2 {
                return None;
            }
            &self.first_word_next
        } else {
            slot_guard = self.slot.lock().ok()?;
            if slot_guard.context_key != context.context_key {
                return None;
            }
            &slot_guard.next
        };
        let typed = &context.current_word;
        let prev_word = context.context_key.split_whitespace().last();
        let mem = self
            .memory_enabled
            .load(Ordering::Acquire)
            .then_some(self.memory.as_ref());
        let found = self
            .model
            .pieces_with_memory(next_ref, typed, LISTED, mem, app_tag(app), prev_word);
        // Every word of the vocabulary has a probability, so the typed letters simply rule words out.
        let all = found.all + SHORTER_FITS * found.shorter;
        if all <= 0.0 {
            return None;
        }
        let guesses: Vec<WordGuess> = found
            .pieces
            .into_iter()
            .filter(|p| p.word.chars().count() > 1)
            .map(|p| WordGuess {
                word: p.word,
                prob: p.prob / all,
                whole: p.whole.unwrap_or(0.6),
            })
            .collect();
        let answer = LocalAnswer::from_guesses(guesses, typed);
        answer.fits(typed).then_some(answer)
    }
}

fn run(
    shared: &Shared,
    inbox: &Receiver<Command>,
    outbox: &Sender<SemanticPredictionResult>,
) {
    let mut note = SentenceNote::default();
    let mut state = shared.model.new_state();
    while let Ok(command) = inbox.recv() {
        let (id, context, app) = match command {
            Command::Predict(id, context, app) => (id, context, app),
            Command::Notes(list) => {
                shared.notes.sync_notes(&list);
                note = SentenceNote::default();
                continue;
            }
            Command::Shutdown => break,
        };
        if shared.is_newest(id) {
            let started = Instant::now();
            let known = shared
                .slot
                .lock()
                .is_ok_and(|slot| slot.context_key == context.context_key && slot.app == app);
            if !known {
                let key = &context.context_key;
                let prefix = note.for_prompt(key, |sentence| shared.notes.retrieve_context(sentence, 1, 240));
                let next = shared.model.next_words(&mut state, &format!("{prefix}{key}"), FOLLOWED);
                if shared.is_newest(id) {
                    if let Ok(mut slot) = shared.slot.lock() {
                        *slot = Slot { context_key: key.clone(), app, next };
                    }
                }
            }
            if shared.is_newest(id) {
                let typed = &context.current_word;
                let answer = shared.answer(&context, app).unwrap_or_default();
                let shortlist = answer.rank(&[], typed, &shared.rules);
                let suggestion = answer
                    .choose_from_ranked(&shortlist, typed, &shared.rules)
                    .and_then(|c| c.to_suggestion_for_prefix(typed));
                let _ = outbox.send(SemanticPredictionResult {
                    generation_id: id,
                    suggestion,
                    shortlist,
                    context_key: context.context_key,
                    buffer_snapshot: context.buffer_snapshot,
                    latency_us: started.elapsed().as_micros() as u64,
                });
            }
        }
        shared.answered.store(id, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tier15_lm::test_support;

    /// `None` without the model file, which is not part of the repository.
    fn provider(test: &str) -> Option<BuiltinProvider> {
        let path = test_support::real_model(env!("CARGO_MANIFEST_DIR"), test)?;
        Some(BuiltinProvider::open(&path, BUILTIN_RULES).expect("the model loads"))
    }

    #[test]
    fn a_word_the_filter_stops_in_a_text_is_not_added_by_hand_either() {
        let p = BuiltinProvider::open(&test_support::tiny_model(), BUILTIN_RULES).unwrap();
        for secret in ["şifre2026", "parolaKiraz", "kod:4821'i", "12345678901"] {
            assert!(p.pin_word(secret, AppCategory::General).is_err(), "{secret}");
            p.record_word("", None, secret, AppCategory::General);
            p.record_word("", Some(secret), "geldi", AppCategory::General);
            let kept = format!("{:?}", p.memory_snapshot());
            assert!(!kept.contains(secret), "{kept}");
        }
        assert_eq!(p.pin_word("VadiDB", AppCategory::General).unwrap(), "VadiDB");
    }

    #[test]
    fn one_answer_serves_the_whole_word() {
        let Some(p) = provider("one_answer_serves_the_whole_word") else { return };
        let result = p.predict_sync(&InputState::from_text("Çok teşekkür ")).expect("an answer");
        assert!(!result.shortlist.is_empty());
        let asked = p.current_generation_id();
        let typed = InputState::from_text("Çok teşekkür ederi");
        let (answer, _) = p.answer_for(&typed).expect("still fits");
        assert!(answer.guesses.iter().all(|g| g.word.to_lowercase().starts_with("ederi")));
        assert_eq!(p.current_generation_id(), asked);
        // Another place in the text needs another answer.
        assert!(p.answer_for(&InputState::from_text("Yarın ede")).is_none());
        p.set_mode(SemanticMode::Off);
        assert!(p.request_prediction(&typed).is_none());
    }

    #[test]
    fn a_note_answers_its_own_topic_only() {
        let Some(p) = provider("a_note_answers_its_own_topic_only") else { return };
        let likeliest = |text: &str| {
            let r = p.predict_sync(&InputState::from_text(text)).expect("an answer");
            r.shortlist[0].word.clone()
        };
        p.set_notes(vec![(1, "Adım".into(), "Benim adım Abdullah".into())]);
        assert_eq!(likeliest("Merhaba benim adım "), "Abdullah");
        assert_ne!(likeliest("Yarın sabah erkenden "), "Abdullah");
        // A larger model finds the same note.
        let search = p.note_search();
        assert!(search("Merhaba benim adım").is_some_and(|n| n.contains("Abdullah")));
        assert_eq!(search("Yarın sabah erkenden"), None);
    }

    #[test]
    fn contextual_memory_learns_oov_word_with_zero_extra_forward_pass_and_filters_pii() {
        let p = BuiltinProvider::open(&test_support::tiny_model(), BUILTIN_RULES).unwrap();

        // PII must be rejected cleanly
        p.record_word("Şifrem", Some("Şifrem"), "test@example.com", AppCategory::General);
        assert_eq!(p.memory_snapshot().session_count, 0);
        assert!(p.pin_word("test@example.com", AppCategory::General).is_err());

        // Populate the slot for "Sabah ekipten"
        let _ = p.predict_sync_for_app(&InputState::from_text("Sabah ekipten "), AppCategory::Tech);
        // 1st occurrence blocked by typo guard
        p.record_word("Sabah ekipten", Some("ekipten"), "PoyrazAPI", AppCategory::Tech);
        let typed = InputState::from_text("Sabah ekipten Poyra");
        let after_one = p.answer_for_app(&typed, AppCategory::Tech);
        assert!(
            after_one.as_ref().is_none_or(|(a, _)| !a.guesses.iter().any(|g| g.word == "PoyrazAPI")),
            "single occurrence must not be suggested (typo guard)"
        );

        // Repeated occurrences in-session activate session-instant OOV memory
        p.record_word("Sabah ekipten", Some("ekipten"), "PoyrazAPI", AppCategory::Tech);
        p.record_word("Sabah ekipten", Some("ekipten"), "PoyrazAPI", AppCategory::Tech);
        p.record_word("Sabah ekipten", Some("ekipten"), "PoyrazAPI", AppCategory::Tech);
        let (ans, _) = p.answer_for_app(&typed, AppCategory::Tech).expect("OOV prefix hit");
        assert_eq!(ans.guesses[0].word, "PoyrazAPI");

        // Forget removes it completely
        assert!(p.forget_word("PoyrazAPI"));
        assert_eq!(p.memory_snapshot().session_count, 0);
    }
}
