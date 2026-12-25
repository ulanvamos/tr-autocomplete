//! Phase-2 `KumruSemanticProvider` with a dedicated background worker thread,
//! latest-request-wins `generation_id` cancellation, `crossbeam_channel` result delivery,
//! ~80 ms hard timeout, slot shortlist caching, and AC/battery power gating.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{
    tr_to_lowercase, AppCategory, CoreError, InputState, SemanticFuture, SemanticProvider,
    Suggestion,
};
use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use tracing::{debug, warn};

use crate::answer::{LocalAnswer, SemanticRules, SpaceStyle, NEXT_WORD_GRAMMAR};
use crate::client::{
    build_prompt_context, CompletionRequest, LlamaHttpClient, PromptContext, SemanticCandidate,
    DEFAULT_PROMPT_WINDOW_WORDS,
};
use crate::embedding::TurkishRagEngine;
use crate::power::{PowerProbe, SemanticMode, SystemPowerProbe};
use crate::server::{LlamaServerConfig, LlamaServerProcess};

/// Default hard timeout (ms) for a single Kumru `/completion` call on AC power before the result is dropped.
pub const DEFAULT_HARD_TIMEOUT_MS: u64 = 80;

/// Default hard timeout (ms) for a single Kumru `/completion` call when running on battery power
/// (e.g. throttled laptop GPU clocks under `--semantic on`).
pub const DEFAULT_BATTERY_HARD_TIMEOUT_MS: u64 = 350;

/// Default number of tokens predicted per `/completion` request (1 word, optionally 2 words).
pub const DEFAULT_N_PREDICT: usize = 3;

/// Tokens predicted per request on a GPU: room for long words and an occasional short phrase.
/// In the keystroke replay 6 tokens nearly doubled latency without saving more keystrokes.
pub const GPU_N_PREDICT: usize = 4;

/// Default number of alternative token probabilities requested via `n_probs`.
/// The long tail matters once the first letters are typed; asking for it costs no measurable time.
pub const DEFAULT_N_PROBS: usize = 40;

/// Configuration for [`KumruSemanticProvider`].
#[derive(Debug, Clone)]
pub struct KumruConfig {
    /// Operating mode (`Auto`, `On`, `Off`).
    pub mode: SemanticMode,
    /// Hard per-request latency budget on AC power (default `80 ms`); slower responses are dropped.
    pub hard_timeout: Duration,
    /// Hard per-request latency budget on battery power (default `350 ms`), used as
    /// `hard_timeout.max(battery_hard_timeout)` when `!power_probe.is_on_ac_power()`.
    pub battery_hard_timeout: Duration,
    /// Maximum recent words sent in the prompt (~40–60 words, default `50`).
    pub prompt_window_words: usize,
    /// Tokens to predict per call (default `3`).
    pub n_predict: usize,
    /// Alternative token probabilities requested (`n_probs`, default `10`).
    pub n_probs: usize,
    /// When an answer is good enough to be shown.
    pub rules: SemanticRules,
    /// Where the model's word pieces carry the space; a managed server's model file tells.
    pub space_style: SpaceStyle,
}

impl KumruConfig {
    /// Returns the effective `/completion` timeout for the current AC/battery power state.
    #[inline]
    pub fn effective_timeout(&self, on_ac: bool) -> Duration {
        if on_ac {
            self.hard_timeout
        } else {
            self.hard_timeout.max(self.battery_hard_timeout)
        }
    }
}

impl Default for KumruConfig {
    fn default() -> Self {
        Self {
            mode: SemanticMode::Auto,
            hard_timeout: Duration::from_millis(DEFAULT_HARD_TIMEOUT_MS),
            battery_hard_timeout: Duration::from_millis(DEFAULT_BATTERY_HARD_TIMEOUT_MS),
            prompt_window_words: DEFAULT_PROMPT_WINDOW_WORDS,
            n_predict: DEFAULT_N_PREDICT,
            n_probs: DEFAULT_N_PROBS,
            rules: SemanticRules::default(),
            space_style: SpaceStyle::First,
        }
    }
}

/// Async result delivered from the Kumru background worker thread via `crossbeam_channel`.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticPredictionResult {
    /// Monotonic generation ID matching the request that produced this result.
    pub generation_id: u64,
    /// Canonical slot key (NFC context preceding `current_word`).
    pub context_key: String,
    /// Exact `InputState::buffer()` snapshot when the request was issued.
    pub buffer_snapshot: String,
    /// Top suggestion ready to display for `buffer_snapshot`, if above `min_confidence`.
    pub suggestion: Option<Suggestion>,
    /// Ranked next-word candidate shortlist cached for this word slot.
    pub shortlist: Vec<SemanticCandidate>,
    /// End-to-end `/completion` round-trip latency in microseconds.
    pub latency_us: u64,
}

/// The model's answers for the active word slot.
#[derive(Debug, Clone, Default)]
struct CachedShortlist {
    context_key: String,
    before_word: LocalAnswer,
    /// Asked again after some letters of the word were typed.
    within_word: LocalAnswer,
}

/// The unfinished sentence at the end of `prompt`.
fn current_sentence(prompt: &str) -> &str {
    let start = prompt
        .char_indices()
        .filter(|(_, c)| matches!(c, '.' | '!' | '?' | '…'))
        .map(|(i, c)| i + c.len_utf8())
        .rfind(|end| prompt[*end..].starts_with(char::is_whitespace))
        .unwrap_or(0);
    prompt[start..].trim_start()
}

/// Whether `now` is `before` typed further. The prompt holds only the last words, so the beginning
/// of a long sentence may have dropped out meanwhile.
fn continues_sentence(before: &str, now: &str) -> bool {
    let words: Vec<&str> = before.split_whitespace().collect();
    // The last word may have been unfinished.
    let Some((_, known)) = words.split_last() else {
        return false;
    };
    let now: Vec<&str> = now.split_whitespace().collect();
    if known.len() < 2 {
        return now.starts_with(known) && now.len() >= words.len();
    }
    (0..=known.len() - 2).any(|skip| now.starts_with(&known[skip..]))
}

/// A note found for a sentence stays until the sentence ends: the model then reads the same
/// beginning each time and only has to process the new words.
#[derive(Default)]
pub(crate) struct SentenceNote {
    /// The sentence so far and the note.
    found: Option<(String, String)>,
}

impl SentenceNote {
    /// The note to put before `prompt`, or nothing. `find` looks one up for the current sentence.
    pub(crate) fn for_prompt(
        &mut self,
        prompt: &str,
        find: impl FnOnce(&str) -> Option<String>,
    ) -> &str {
        let sentence = current_sentence(prompt);
        let kept = self
            .found
            .take()
            .filter(|(before, _)| continues_sentence(before, sentence))
            .map(|(_, text)| text);
        self.found = kept.or_else(|| find(sentence)).map(|text| (sentence.to_string(), text));
        self.found.as_ref().map_or("", |(_, text)| text)
    }
}

/// Finds the note that fits a sentence, ready to be put before it.
pub type NoteSearch = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Where notes come from: the memory model, or the search of the built-in model without it.
#[derive(Default)]
struct NoteSources {
    engine: Option<Arc<TurkishRagEngine>>,
    built_in: Option<NoteSearch>,
}

impl NoteSources {
    fn find(&self, prompt: &str, sentence: &str) -> Option<String> {
        match (&self.engine, &self.built_in) {
            (Some(engine), None) => engine.retrieve_context(prompt, 1, 260),
            (Some(engine), _) if engine.status().healthy => engine.retrieve_context(prompt, 1, 260),
            (_, Some(search)) => search(sentence),
            (None, None) => None,
        }
    }

    fn is_empty(&self) -> bool {
        self.engine.is_none() && self.built_in.is_none()
    }
}

enum WorkerBackend {
    Managed(Box<LlamaServerProcess>),
    External {
        client: LlamaHttpClient,
        health_timeout: Duration,
    },
}

struct WorkerRequest {
    generation_id: u64,
    context: PromptContext,
    reply_tx: Option<Sender<Option<SemanticPredictionResult>>>,
}

enum WorkerCommand {
    Predict(WorkerRequest),
    PingHealth,
    Shutdown,
}

/// Non-blocking Phase-2 Kumru-2B semantic autocomplete provider.
pub struct KumruSemanticProvider {
    config: KumruConfig,
    mode: Arc<AtomicU8>,
    power_probe: Arc<dyn PowerProbe>,
    generation_id: Arc<AtomicU64>,
    answered_generation: Arc<AtomicU64>,
    healthy: Arc<AtomicBool>,
    restart_count: Arc<AtomicU32>,
    shortlist_cache: Arc<Mutex<CachedShortlist>>,
    notes: Arc<Mutex<NoteSources>>,
    cmd_tx: Sender<WorkerCommand>,
    res_rx: Receiver<SemanticPredictionResult>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl KumruSemanticProvider {
    /// Creates a provider that spawns and supervises an out-of-process `llama-server.exe`
    /// on a dedicated background worker thread (0 ms startup delay on the caller thread).
    pub fn with_managed_server(server_config: LlamaServerConfig, config: KumruConfig) -> Self {
        Self::with_managed_server_and_power(
            server_config,
            config,
            Arc::new(SystemPowerProbe::new()),
        )
    }

    /// Creates a managed-server provider with an injected [`PowerProbe`] (useful for testing
    /// battery fallback deterministically).
    pub fn with_managed_server_and_power(
        server_config: LlamaServerConfig,
        mut config: KumruConfig,
        power_probe: Arc<dyn PowerProbe>,
    ) -> Self {
        config.space_style = crate::gguf::space_style(&server_config.model_path);
        let proc = Box::new(LlamaServerProcess::new(server_config));
        Self::spawn_with_backend(WorkerBackend::Managed(proc), config, power_probe)
    }

    /// Creates a provider connecting to an already-running or fake test HTTP server at `host:port`.
    pub fn with_endpoint(host: impl Into<String>, port: u16, config: KumruConfig) -> Self {
        Self::with_endpoint_and_power(host, port, config, Arc::new(SystemPowerProbe::new()))
    }

    /// Creates an external-endpoint provider with an injected [`PowerProbe`].
    pub fn with_endpoint_and_power(
        host: impl Into<String>,
        port: u16,
        config: KumruConfig,
        power_probe: Arc<dyn PowerProbe>,
    ) -> Self {
        let client = LlamaHttpClient::new(host, port);
        let health_timeout = config.hard_timeout.min(Duration::from_millis(100));
        Self::spawn_with_backend(
            WorkerBackend::External {
                client,
                health_timeout,
            },
            config,
            power_probe,
        )
    }

    fn spawn_with_backend(
        backend: WorkerBackend,
        config: KumruConfig,
        power_probe: Arc<dyn PowerProbe>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = unbounded::<WorkerCommand>();
        let (res_tx, res_rx) = unbounded::<SemanticPredictionResult>();

        let mode = Arc::new(AtomicU8::new(config.mode as u8));
        let generation_id = Arc::new(AtomicU64::new(0));
        let answered_generation = Arc::new(AtomicU64::new(0));
        let healthy = Arc::new(AtomicBool::new(false));
        let restart_count = Arc::new(AtomicU32::new(0));
        let shortlist_cache = Arc::new(Mutex::new(CachedShortlist::default()));
        let notes: Arc<Mutex<NoteSources>> = Arc::default();

        let worker_cfg = config.clone();
        let worker_mode = Arc::clone(&mode);
        let worker_power = Arc::clone(&power_probe);
        let worker_gen = Arc::clone(&generation_id);
        let worker_answered = Arc::clone(&answered_generation);
        let worker_healthy = Arc::clone(&healthy);
        let worker_restarts = Arc::clone(&restart_count);
        let worker_cache = Arc::clone(&shortlist_cache);
        let worker_notes = Arc::clone(&notes);

        let handle = thread::Builder::new()
            .name("tr-autocomplete-kumru-worker".to_string())
            .spawn(move || {
                run_worker_loop(
                    backend,
                    worker_cfg,
                    worker_mode,
                    worker_power,
                    worker_gen,
                    worker_answered,
                    worker_healthy,
                    worker_restarts,
                    worker_cache,
                    worker_notes,
                    cmd_rx,
                    res_tx,
                );
            })
            .expect("failed to spawn Kumru semantic worker thread");

        // Trigger an initial non-blocking health/startup check on the background thread.
        let _ = cmd_tx.send(WorkerCommand::PingHealth);

        Self {
            config,
            mode,
            power_probe,
            generation_id,
            answered_generation,
            healthy,
            restart_count,
            shortlist_cache,
            notes,
            cmd_tx,
            res_rx,
            worker_handle: Mutex::new(Some(handle)),
        }
    }

    /// Attaches a [`TurkishRagEngine`] (`Bilge-embedding-1B`) so matching personal note snippets
    /// are prepended to Kumru's prompt context automatically on the worker thread.
    pub fn set_rag_engine(&self, rag: Arc<TurkishRagEngine>) {
        if let Ok(mut notes) = self.notes.lock() {
            notes.engine = Some(rag);
        }
    }

    /// Search to use while there is no memory model or it is not ready.
    pub fn set_note_search(&self, search: NoteSearch) {
        if let Ok(mut notes) = self.notes.lock() {
            notes.built_in = Some(search);
        }
    }

    /// Returns the currently configured [`SemanticMode`] (`Auto`, `On`, or `Off`).
    #[inline]
    pub fn mode(&self) -> SemanticMode {
        SemanticMode::from_u8(self.mode.load(Ordering::Acquire))
    }

    /// Updates the [`SemanticMode`] at runtime (`Auto`, `On`, or `Off`).
    pub fn set_mode(&self, new_mode: SemanticMode) {
        self.mode.store(new_mode as u8, Ordering::Release);
        if new_mode == SemanticMode::Off {
            self.cancel_pending();
            self.clear_shortlist_cache();
        }
        let _ = self.cmd_tx.send(WorkerCommand::PingHealth);
    }

    /// Toggles between enabled (`On` / `Auto`) and disabled (`Off`), returning `true` if now
    /// enabled (`On`) and `false` if now disabled (`Off`).
    pub fn toggle_enabled(&self) -> bool {
        let cur = self.mode();
        let next = if cur == SemanticMode::Off {
            SemanticMode::On
        } else {
            SemanticMode::Off
        };
        self.set_mode(next);
        next != SemanticMode::Off
    }

    /// Returns `true` if the mode and current AC/battery power state allow semantic predictions.
    #[inline]
    pub fn is_power_permitted(&self) -> bool {
        let m = self.mode();
        m.is_permitted_on_power(self.power_probe.is_on_ac_power())
    }

    /// Returns `true` if the `llama-server` passed its most recent `/health` check.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    /// Returns `true` if semantic predictions are both permitted by mode/power AND the server is healthy.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.is_power_permitted() && self.is_healthy()
    }

    /// Returns the number of times the managed `llama-server` process was restarted after crashing.
    #[inline]
    pub fn restart_count(&self) -> u32 {
        self.restart_count.load(Ordering::Acquire)
    }

    /// Returns the current monotonic `generation_id`.
    #[inline]
    pub fn current_generation_id(&self) -> u64 {
        self.generation_id.load(Ordering::Acquire)
    }

    /// Returns the newest `generation_id` the worker is done with, whether it produced suggestions,
    /// none at all, or timed out.
    #[inline]
    pub fn answered_generation_id(&self) -> u64 {
        self.answered_generation.load(Ordering::Acquire)
    }

    /// Returns a clone of the non-blocking result receiver channel.
    #[inline]
    pub fn result_receiver(&self) -> Receiver<SemanticPredictionResult> {
        self.res_rx.clone()
    }

    /// Invalidates any in-flight request by advancing `generation_id`.
    pub fn cancel_pending(&self) -> u64 {
        self.generation_id.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Clears the cached next-word candidate shortlist.
    pub fn clear_shortlist_cache(&self) {
        if let Ok(mut guard) = self.shortlist_cache.lock() {
            *guard = CachedShortlist::default();
        }
    }

    /// Requests a background `/health` check and lazy process startup (if permitted by mode/power).
    pub fn ping_health(&self) {
        let _ = self.cmd_tx.send(WorkerCommand::PingHealth);
    }

    /// Looks up the cached next-word shortlist for `state`'s current word slot and filters it
    /// by `state.current_word()` prefix with zero new LLM calls.
    pub fn suggest_from_cached_shortlist(&self, state: &InputState) -> Option<Suggestion> {
        if !self.is_power_permitted() {
            return None;
        }
        let (answer, rules) = self.answer_for(state)?;
        let typed = state.current_word();
        answer.choose(&[], typed, &rules)?.to_suggestion_for_prefix(typed)
    }

    /// What the model expects at the word `state` is in; `None` if it has no answer that fits.
    pub fn answer_for(&self, state: &InputState) -> Option<(LocalAnswer, SemanticRules)> {
        if !self.is_power_permitted() {
            return None;
        }
        let ctx = build_prompt_context(state, self.config.prompt_window_words)?;
        let guard = self.shortlist_cache.lock().ok()?;
        if guard.context_key != ctx.context_key {
            return None;
        }
        // An answer given after some letters were typed knows more than the one before the word.
        let typed = state.current_word();
        let within = &guard.within_word;
        let knows_more = !within.typed.is_empty()
            && tr_to_lowercase(typed).starts_with(&tr_to_lowercase(&within.typed));
        let answer = if knows_more { within } else { &guard.before_word };
        answer.fits(typed).then(|| (answer.clone(), self.config.rules))
    }

    /// Returns a snapshot of the cached shortlist for `context_key`, if available.
    pub fn cached_shortlist_for(&self, context_key: &str) -> Vec<SemanticCandidate> {
        let Ok(guard) = self.shortlist_cache.lock() else {
            return Vec::new();
        };
        if guard.context_key == context_key {
            guard.before_word.rank(&[], "", &self.config.rules)
        } else {
            Vec::new()
        }
    }

    /// Enqueues a non-blocking prediction request on the dedicated worker thread with
    /// latest-request-wins cancellation.
    ///
    /// Returns `Some(generation_id)` if queued, or `None` if suppressed by mode, battery fallback,
    /// or empty/desynced input.
    pub fn request_prediction(&self, state: &InputState) -> Option<u64> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, self.config.prompt_window_words)?;
        let gen_id = self.generation_id.fetch_add(1, Ordering::AcqRel) + 1;

        let req = WorkerRequest {
            generation_id: gen_id,
            context,
            reply_tx: None,
        };
        self.cmd_tx.send(WorkerCommand::Predict(req)).ok()?;
        Some(gen_id)
    }

    /// Polls `res_rx` without blocking, dropping any stale results whose `generation_id`
    /// is older than `self.current_generation_id()` or whose `buffer_snapshot` no longer
    /// matches `current_state.buffer()`.
    pub fn poll_latest_result(
        &self,
        current_state: &InputState,
    ) -> Option<SemanticPredictionResult> {
        let active_gen = self.current_generation_id();
        let current_buf = current_state.buffer();
        let mut latest_valid: Option<SemanticPredictionResult> = None;

        while let Ok(res) = self.res_rx.try_recv() {
            if res.generation_id < active_gen {
                debug!(
                    res_gen = res.generation_id,
                    active_gen, "Dropped stale Kumru result (superseded generation_id)"
                );
                continue;
            }
            if res.buffer_snapshot != current_buf {
                debug!("Dropped stale Kumru result (InputState buffer changed since request)");
                continue;
            }
            latest_valid = Some(res);
        }

        if !self.is_power_permitted() {
            return None;
        }
        latest_valid
    }

    /// Executes a prediction request and waits up to `hard_timeout` for the worker result.
    /// Used by [`SemanticProvider::suggest_async`] and the `kumru-bench` evaluation binary.
    pub fn predict_sync(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        if !self.is_power_permitted() {
            return None;
        }

        // Fast path: if mid-word and cached shortlist already has a matching candidate, return immediately.
        let context = build_prompt_context(state, self.config.prompt_window_words)?;
        if !context.current_word.is_empty() {
            if let Some(sug) = self.suggest_from_cached_shortlist(state) {
                let shortlist = self.cached_shortlist_for(&context.context_key);
                return Some(SemanticPredictionResult {
                    generation_id: self.current_generation_id(),
                    context_key: context.context_key,
                    buffer_snapshot: context.buffer_snapshot,
                    suggestion: Some(sug),
                    shortlist,
                    latency_us: 0,
                });
            }
        }

        let gen_id = self.generation_id.fetch_add(1, Ordering::AcqRel) + 1;
        let (reply_tx, reply_rx) = bounded(1);
        let req = WorkerRequest {
            generation_id: gen_id,
            context,
            reply_tx: Some(reply_tx),
        };
        self.cmd_tx.send(WorkerCommand::Predict(req)).ok()?;

        // Allow a small margin for thread wakeup while the worker enforces the effective timeout strictly.
        let effective_timeout = self
            .config
            .effective_timeout(self.power_probe.is_on_ac_power());
        let rag_budget = if self.notes.lock().is_ok_and(|n| !n.is_empty()) {
            Duration::from_millis(crate::embedding::DEFAULT_RAG_QUERY_TIMEOUT_MS)
        } else {
            Duration::ZERO
        };
        let wait_budget = effective_timeout + rag_budget + Duration::from_millis(25);
        match reply_rx.recv_timeout(wait_budget) {
            Ok(Some(res)) if res.generation_id == self.current_generation_id() => Some(res),
            _ => None,
        }
    }

    /// Gracefully stops the worker thread and kills any managed `llama-server.exe` child.
    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown);
        if let Ok(mut guard) = self.worker_handle.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for KumruSemanticProvider {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl SemanticProvider for KumruSemanticProvider {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        _app: AppCategory,
        _deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        Box::pin(async move {
            self.predict_sync(state)
                .and_then(|res| res.suggestion)
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    mut backend: WorkerBackend,
    config: KumruConfig,
    mode: Arc<AtomicU8>,
    power_probe: Arc<dyn PowerProbe>,
    generation_id: Arc<AtomicU64>,
    answered_generation: Arc<AtomicU64>,
    healthy: Arc<AtomicBool>,
    restart_count: Arc<AtomicU32>,
    shortlist_cache: Arc<Mutex<CachedShortlist>>,
    notes: Arc<Mutex<NoteSources>>,
    cmd_rx: Receiver<WorkerCommand>,
    res_tx: Sender<SemanticPredictionResult>,
) {
    let idle_tick = Duration::from_millis(250);
    let mut taken_generation = 0u64;
    let mut last_health_check: Option<Instant> = None;
    let mut note = SentenceNote::default();

    loop {
        // Every way of finishing a request leads back here.
        answered_generation.store(taken_generation, Ordering::Release);
        let first_cmd = match cmd_rx.recv_timeout(idle_tick) {
            Ok(cmd) => Some(cmd),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };

        let mut latest_predict: Option<WorkerRequest> = None;
        let mut should_shutdown = false;

        if let Some(cmd) = first_cmd {
            match cmd {
                WorkerCommand::Predict(req) => latest_predict = Some(req),
                WorkerCommand::PingHealth => {}
                WorkerCommand::Shutdown => should_shutdown = true,
            }
        }

        // Drain queued commands so latest-request-wins without executing superseded requests!
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                WorkerCommand::Predict(req) => {
                    if let Some(prev) = latest_predict.replace(req) {
                        if let Some(tx) = prev.reply_tx {
                            let _ = tx.send(None);
                        }
                    }
                }
                WorkerCommand::PingHealth => {}
                WorkerCommand::Shutdown => {
                    should_shutdown = true;
                    break;
                }
            }
        }

        if let Some(req) = &latest_predict {
            taken_generation = req.generation_id;
        }

        if should_shutdown {
            if let WorkerBackend::Managed(ref mut proc) = backend {
                proc.kill();
            }
            healthy.store(false, Ordering::Release);
            break;
        }

        let current_mode = SemanticMode::from_u8(mode.load(Ordering::Acquire));
        let on_ac = power_probe.is_on_ac_power();
        if !current_mode.is_permitted_on_power(on_ac) {
            // If explicitly Off, terminate managed server to free VRAM/RAM.
            if current_mode == SemanticMode::Off {
                if let WorkerBackend::Managed(ref mut proc) = backend {
                    proc.kill();
                }
                healthy.store(false, Ordering::Release);
            }
            if let Some(req) = latest_predict {
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
            }
            continue;
        }

        // Ensure backend is healthy (or auto-restart with backoff on crash).
        // Throttle Managed `/health` HTTP probes when the child process is already alive and
        // healthy (re-probing immediately if a `/completion` fails or the child exits!).
        let (is_ok, client) = match &mut backend {
            WorkerBackend::Managed(proc) => {
                let recently_checked = healthy.load(Ordering::Acquire)
                    && last_health_check.is_some_and(|t| t.elapsed() < Duration::from_millis(1500))
                    && proc.is_child_alive_and_healthy();
                let ok = if recently_checked {
                    true
                } else {
                    last_health_check = Some(Instant::now());
                    proc.ensure_healthy_or_restart().unwrap_or(false)
                };
                restart_count.store(proc.restart_count(), Ordering::Release);
                (ok, proc.http_client())
            }
            WorkerBackend::External {
                client,
                health_timeout,
            } => {
                // Asking once a second is enough; a failed request asks again right away.
                let known = healthy.load(Ordering::Acquire)
                    && last_health_check.is_some_and(|t| t.elapsed() < Duration::from_secs(1));
                let ok = known || client.check_health(*health_timeout);
                if !known {
                    last_health_check = Some(Instant::now());
                }
                if !ok && latest_predict.is_some() {
                    warn!("The model server does not respond");
                }
                (ok, client.clone())
            }
        };
        healthy.store(is_ok, Ordering::Release);

        let Some(req) = latest_predict else {
            continue;
        };

        if !is_ok {
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        // Check if request was already canceled before issuing HTTP call.
        if req.generation_id != generation_id.load(Ordering::Acquire) {
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let prefix = note.for_prompt(&req.context.prompt, |sentence| {
            // Copied out, so that attaching another source never waits for a search.
            let sources = {
                let now = notes.lock().ok()?;
                NoteSources { engine: now.engine.clone(), built_in: now.built_in.clone() }
            };
            sources.find(&req.context.prompt, sentence)
        });
        let next_word = req.context.current_word.is_empty();
        let spaces_last = config.space_style == SpaceStyle::Last;
        let mut prompt = if prefix.is_empty() {
            req.context.prompt
        } else {
            let mut p = String::with_capacity(prefix.len() + req.context.prompt.len() + 1);
            p.push_str(prefix);
            p.push_str(&req.context.prompt);
            p
        };
        if next_word && spaces_last {
            prompt.push(' ');
        }
        let mut http_req =
            CompletionRequest::for_prompt(prompt, config.n_predict, config.n_probs);
        if next_word && !spaces_last && config.rules.force_new_word {
            http_req.grammar = Some(NEXT_WORD_GRAMMAR.to_string());
        }

        // Note lookup may take a while; skip the LLM call if the user typed on meanwhile.
        if req.generation_id != generation_id.load(Ordering::Acquire) {
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        // The LLM gets its full time budget: note lookup has its own limit
        // (`DEFAULT_RAG_QUERY_TIMEOUT_MS`) and must not cause good answers to be dropped.
        let start = Instant::now();
        let effective_timeout = config.effective_timeout(on_ac);
        let resp_res = client.complete(&http_req, effective_timeout);
        let elapsed = start.elapsed();

        // Enforce effective hard timeout strictly.
        if elapsed > effective_timeout {
            debug!(
                elapsed_ms = elapsed.as_millis(),
                budget_ms = effective_timeout.as_millis(),
                on_ac,
                "Dropped Kumru response exceeding hard timeout"
            );
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let resp = match resp_res {
            Ok(r) => r,
            Err(err) => {
                if is_timeout_error(&err) {
                    debug!(
                        error = %err,
                        budget_ms = effective_timeout.as_millis(),
                        on_ac,
                        "Kumru /completion request timed out"
                    );
                } else {
                    warn!(error = %err, "Kumru /completion request failed");
                    // Mark unhealthy so the next iteration probes /health and restarts if crashed.
                    healthy.store(false, Ordering::Release);
                }
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
                continue;
            }
        };

        // Drop stale result if a newer keystroke incremented generation_id during inference.
        if req.generation_id != generation_id.load(Ordering::Acquire) {
            debug!(
                req_gen = req.generation_id,
                cur_gen = generation_id.load(Ordering::Acquire),
                "Dropped stale Kumru response after inference"
            );
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let typed = &req.context.current_word;
        let answer = LocalAnswer::read(&resp, typed, config.space_style, &config.rules);
        let shortlist = answer.rank(&[], typed, &config.rules);
        let suggestion = answer
            .choose_from_ranked(&shortlist, typed, &config.rules)
            .and_then(|c| c.to_suggestion_for_prefix(typed));

        // Remember the answer for the rest of the word.
        if !answer.guesses.is_empty() {
            if let Ok(mut guard) = shortlist_cache.lock() {
                if next_word || guard.context_key != req.context.context_key {
                    *guard = CachedShortlist {
                        context_key: req.context.context_key.clone(),
                        ..CachedShortlist::default()
                    };
                }
                if next_word {
                    guard.before_word = answer;
                } else {
                    guard.within_word = answer;
                }
            }
        }

        let result = SemanticPredictionResult {
            generation_id: req.generation_id,
            context_key: req.context.context_key,
            buffer_snapshot: req.context.buffer_snapshot,
            suggestion,
            shortlist,
            latency_us: elapsed.as_micros() as u64,
        };

        if let Some(tx) = req.reply_tx {
            let _ = tx.send(Some(result));
        } else {
            let _ = res_tx.send(result);
        }
    }
}

/// Returns `true` when `err` represents a socket/deadline timeout (including Windows `WSAETIMEDOUT` / `10060`).
fn is_timeout_error(err: &CoreError) -> bool {
    if let CoreError::Io(io_err) = err {
        matches!(
            io_err.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) || io_err.raw_os_error() == Some(10060)
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_belongs_to_one_sentence() {
        assert_eq!(current_sentence("Bitti. Anka projesi için"), "Anka projesi için");
        assert_eq!(current_sentence("Sürüm 1.3 çıktı mı"), "Sürüm 1.3 çıktı mı");
        assert_eq!(current_sentence("Tamam mı?"), "Tamam mı?");

        assert!(continues_sentence("Anka projesi iç", "Anka projesi için yarın"));
        assert!(continues_sentence("Anka projesi için yarın", "projesi için yarın toplantı"));
        assert!(!continues_sentence("Anka projesi için", "Dün akşam geldim"));
        assert!(!continues_sentence("", "Dün"));
    }
}
