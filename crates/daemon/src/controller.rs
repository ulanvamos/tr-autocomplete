//! Core generic daemon orchestration state machine (`DaemonController`).
//!
//! Purely generic over `core-types` traits (`PlatformAdapter`, `SuggestionEngine`,
//! `StyleProfileStore`, `OverlayRenderer`, and Phase-2 `SemanticProvider`) so it can be
//! unit-tested deterministically and driven identically by both the live Windows daemon
//! and the offline `replay_eval` benchmark harness.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::snippet::{match_snippet, SnippetMap, SnippetMatch};
use core_types::{
    tr_to_lowercase, AcceptedEdit, AppCategory, CaretContext, CoreError, EditAction, FocusState,
    InputState, NoOpSemanticProvider, OverlayRenderer, PlatformAdapter, RenderCommand, RenderMode,
    SemanticProvider, StyleProfileStore, Suggestion, SuggestionEngine, SuggestionSource,
    LIST_KEYS_OFF, LIST_KEYS_OPEN, LIST_KEYS_READY,
};
use crossbeam_channel::{unbounded, Receiver, Sender};
use semantic_llm::{
    build_prompt_context, BuiltinProvider, CloudSemanticProvider, KumruSemanticProvider, PowerProbe, SemanticBackend,
    SemanticCandidate, SemanticMode, SemanticPredictionResult, SystemPowerProbe,
    DEFAULT_PROMPT_WINDOW_WORDS,
};
use style_profile::{
    context_of_chunk, holds_the_named_password, learnable_words, password_may_follow, LearnableWord,
};
use tracing::{debug, info, warn};

use crate::config::DaemonConfig;

/// Turkish startup warning displayed when Windows native Hardware Keyboard Text Prediction
/// is enabled in the registry and may collide with the autocomplete overlay.
pub const HWKB_TEXT_PREDICTION_WARNING_TR: &str =
    "Uyarı: Windows 'Donanım klavyesinde yazarken metin önerilerini göster' ayarı açık. \
     Çift öneri penceresi çakışmasını önlemek için Ayarlar > Saat ve Dil > Yazma \
     bölümünden bu ayarı kapatmanız önerilir.";

/// Most rows in the list of alternatives.
const MAX_ALTERNATIVES: usize = 3;

/// Least probability of a word in the list of alternatives. The user asked to see more, so this is
/// far below what is offered unasked; it only keeps out words that do not belong there.
const MIN_ALTERNATIVE_PROB: f32 = 0.02;

/// Outcome returned by [`DaemonController::handle_action`] for observability and testing.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionOutcome {
    /// Action was suppressed by fail-closed focus, password, menu, denylist, fullscreen, or desync gate.
    Suppressed,
    /// Action was ignored because the daemon is globally paused or disabled for this app.
    Paused,
    /// A new or updated suggestion was rendered.
    SuggestionShown(Suggestion),
    /// User typed the exact next character(s) of an active `AppendSuffix`; suffix shrank smoothly.
    PrefixConsumed(Suggestion),
    /// User accepted the active suggestion via Tab.
    Accepted(Suggestion),
    /// Tab arrived before the configured `settle_delay_ms` elapsed; suggestion was dismissed without accepting.
    TabDeferredBeforeSettle,
    /// Atomic 1-Backspace Undo reverted the immediately preceding accepted suggestion.
    Undone(AcceptedEdit),
    /// Active suggestion (if any) was dismissed and the overlay hidden.
    Dismissed,
    /// The list of alternatives was opened or closed, or another row was selected.
    SelectionMoved,
    /// Action updated state without displaying a suggestion.
    NoSuggestion,
}

/// A word finished by a space, not learned yet.
#[derive(Debug)]
struct FinishedWord {
    app: AppCategory,
    accepted: bool,
    /// Finished by a space the user typed, not by one that came with the next suggestion.
    typed: bool,
    learnable: LearnableWord,
}

/// Metadata retained for the immediately preceding accepted suggestion so Atomic 1-Backspace Undo
/// can record a rejection in `StyleProfileStore` and pace Electron/Chromium injection properly.
#[derive(Debug, Clone)]
struct AcceptedMeta {
    app: AppCategory,
    prev_words: Vec<String>,
    accepted_word: String,
    is_chromium_or_electron: bool,
}

/// Optional style-aware candidate suggester hook allowing engines such as `TurkishNlpEngine`
/// to receive `&dyn StyleProfileStore` directly inside Mode A / Mode B / deasciifier scoring.
pub type StyleAwareSuggestFn<E> =
    fn(&E, &InputState, AppCategory, bool, &dyn StyleProfileStore, usize) -> Vec<Suggestion>;

/// Ungated next words of the Tier-1 engine with their probability as confidence.
pub type NextWordsFn<E> =
    fn(&E, &InputState, AppCategory, &dyn StyleProfileStore, usize) -> Vec<Suggestion>;

/// Optional render-mode decision hook (e.g. `overlay_ui::decide_render_mode`).
pub type RenderModeDeciderFn = fn(&Suggestion, &CaretContext, &FocusState) -> RenderMode;

struct GenericSemanticRequest {
    generation_id: u64,
    context_key: String,
    state: InputState,
    app: AppCategory,
    deasciify: bool,
    timeout: Duration,
}

enum GenericSemanticCmd {
    Predict(GenericSemanticRequest),
    Shutdown,
}

/// Dedicated background worker driving any object-safe `Arc<dyn SemanticProvider>` with
/// latest-request-wins cancellation (`generation_id`), `crossbeam_channel` result delivery,
/// and hard timeout enforcement.
struct GenericSemanticWorker {
    generation_id: Arc<AtomicU64>,
    cmd_tx: Sender<GenericSemanticCmd>,
    res_rx: Receiver<SemanticPredictionResult>,
    join_handle: Option<JoinHandle<()>>,
}

impl GenericSemanticWorker {
    fn spawn(provider: Arc<dyn SemanticProvider>) -> Self {
        let (cmd_tx, cmd_rx) = unbounded::<GenericSemanticCmd>();
        let (res_tx, res_rx) = unbounded::<SemanticPredictionResult>();
        let generation_id = Arc::new(AtomicU64::new(0));
        let worker_gen = Arc::clone(&generation_id);

        let handle = thread::Builder::new()
            .name("tr-autocomplete-semantic-bridge".to_string())
            .spawn(move || {
                run_generic_semantic_loop(provider, worker_gen, cmd_rx, res_tx);
            })
            .expect("failed to spawn generic semantic worker thread");

        Self {
            generation_id,
            cmd_tx,
            res_rx,
            join_handle: Some(handle),
        }
    }

    fn cancel_pending(&self) -> u64 {
        self.generation_id.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn request(
        &self,
        context_key: String,
        state: InputState,
        app: AppCategory,
        deasciify: bool,
        timeout: Duration,
    ) -> u64 {
        let gen_id = self.generation_id.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.cmd_tx.send(GenericSemanticCmd::Predict(GenericSemanticRequest {
            generation_id: gen_id,
            context_key,
            state,
            app,
            deasciify,
            timeout,
        }));
        gen_id
    }

    fn poll_latest(&self, current_state: &InputState) -> Option<SemanticPredictionResult> {
        let active_gen = self.generation_id.load(Ordering::Acquire);
        let current_buf = current_state.buffer();
        let mut latest: Option<SemanticPredictionResult> = None;

        while let Ok(res) = self.res_rx.try_recv() {
            if res.generation_id < active_gen || res.buffer_snapshot != current_buf {
                continue;
            }
            latest = Some(res);
        }
        latest
    }
}

impl Drop for GenericSemanticWorker {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(GenericSemanticCmd::Shutdown);
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
    }
}

struct ThreadSignal {
    notified: Mutex<bool>,
    cv: Condvar,
}

impl Wake for ThreadSignal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        if let Ok(mut g) = self.notified.lock() {
            *g = true;
            self.cv.notify_all();
        }
    }
}

fn poll_future_with_timeout<F: Future + ?Sized>(
    mut fut: Pin<&mut F>,
    timeout: Duration,
) -> Option<F::Output> {
    let deadline = Instant::now() + timeout;
    let signal = Arc::new(ThreadSignal {
        notified: Mutex::new(false),
        cv: Condvar::new(),
    });
    let waker = Waker::from(Arc::clone(&signal));
    let mut cx = Context::from_waker(&waker);

    loop {
        if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return Some(val);
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        let rem = deadline.saturating_duration_since(now);
        let Ok(mut guard) = signal.notified.lock() else {
            return None;
        };
        if !*guard {
            let (mut g, _) = signal.cv.wait_timeout(guard, rem).ok()?;
            *g = false;
        } else {
            *guard = false;
        }
    }
}

fn run_generic_semantic_loop(
    provider: Arc<dyn SemanticProvider>,
    generation_id: Arc<AtomicU64>,
    cmd_rx: Receiver<GenericSemanticCmd>,
    res_tx: Sender<SemanticPredictionResult>,
) {
    while let Ok(first) = cmd_rx.recv() {

        let mut latest_req: Option<GenericSemanticRequest> = None;
        let mut shutdown = false;

        match first {
            GenericSemanticCmd::Predict(r) => latest_req = Some(r),
            GenericSemanticCmd::Shutdown => shutdown = true,
        }

        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                GenericSemanticCmd::Predict(r) => latest_req = Some(r),
                GenericSemanticCmd::Shutdown => {
                    shutdown = true;
                    break;
                }
            }
        }

        if shutdown {
            break;
        }

        let Some(req) = latest_req else {
            continue;
        };

        if req.generation_id != generation_id.load(Ordering::Acquire) {
            continue;
        }

        let start = Instant::now();
        let mut fut = provider.suggest_async(&req.state, req.app, req.deasciify);
        let Some(sug_opt) = poll_future_with_timeout(fut.as_mut(), req.timeout) else {
            continue;
        };
        let elapsed = start.elapsed();
        if elapsed > req.timeout {
            continue;
        }

        if req.generation_id != generation_id.load(Ordering::Acquire) {
            continue;
        }

        let mut shortlist = Vec::new();
        if let Some(ref sug) = sug_opt {
            let full_word = match sug {
                Suggestion::AppendSuffix { suffix, .. } => {
                    let cur = req.state.current_word();
                    if cur.is_empty() {
                        suffix.trim().to_string()
                    } else {
                        format!("{cur}{suffix}").trim().to_string()
                    }
                }
                Suggestion::ReplaceCurrentWord { display, .. } => display.trim().to_string(),
            };
            if !full_word.is_empty() {
                shortlist.push(SemanticCandidate {
                    word: full_word,
                    confidence: sug.confidence(),
                });
            }
        }

        let _ = res_tx.send(SemanticPredictionResult {
            generation_id: req.generation_id,
            context_key: req.context_key,
            buffer_snapshot: req.state.buffer().to_string(),
            suggestion: sug_opt,
            shortlist,
            latency_us: elapsed.as_micros() as u64,
        });
    }
}

/// Core autocomplete daemon controller orchestrating platform events, fail-closed safety gates,
/// 150 ms Tab settle delay, smooth prefix consumption, atomic 1-Backspace Undo, personalization,
/// Phase-2 Kumru semantic merging, and overlay render routing.
pub struct DaemonController<P, E, S, R>
where
    P: PlatformAdapter,
    E: SuggestionEngine,
    S: StyleProfileStore,
    R: OverlayRenderer,
{
    platform: P,
    engine: E,
    style: S,
    renderer: R,
    semantic: Arc<dyn SemanticProvider>,
    semantic_backend: Option<Arc<SemanticBackend>>,
    /// The small model inside the app, for whenever the one above is off or not ready.
    builtin_model: Option<Arc<SemanticBackend>>,
    generic_semantic_worker: Option<GenericSemanticWorker>,
    power_probe: Arc<dyn PowerProbe>,
    cached_semantic_slot: Option<(String, Vec<SemanticCandidate>)>,
    last_typing_ms: Option<u64>,
    pending_semantic_pause: bool,
    style_suggest_fn: Option<StyleAwareSuggestFn<E>>,
    next_words_fn: Option<NextWordsFn<E>>,
    word_ends_fn: Option<StyleAwareSuggestFn<E>>,
    render_mode_decider: Option<RenderModeDeciderFn>,
    config: DaemonConfig,
    input_state: InputState,
    focus: FocusState,
    last_caret: CaretContext,
    active_suggestion: Option<Suggestion>,
    active_target_word: Option<String>,
    suggestion_shown_at_ms: Option<u64>,
    last_accepted_meta: Option<AcceptedMeta>,
    /// The words the last key finished. They are learned with the next key, unless that deletes.
    finished_words: Vec<FinishedWord>,
    /// Words accepted since the last space. They are learned with the rest of what is between the
    /// two spaces, once that is known to be harmless.
    accepted_words: Vec<String>,
    /// Buffer plus a space, while the suggestion for the word after an accepted one is pending
    /// or shown. The space is inserted together with that suggestion.
    chain_state: Option<InputState>,
    async_suggestion_shown: bool,
    tab_swallow_ready: Arc<AtomicBool>,
    /// What could be inserted here with the word it makes, best first and starting with the
    /// suggestion shown. `None` until collected.
    alternatives: Option<Vec<(Suggestion, String)>>,
    /// Selected row while the list of alternatives is open.
    selected: Option<usize>,
    list_keys: Arc<AtomicU8>,
    snippets: SnippetMap,
    remembering: bool,
    /// The window in which the text broke off right after the word for password, or 0.
    password_named_in: isize,
}

impl<P, E, S, R> DaemonController<P, E, S, R>
where
    P: PlatformAdapter,
    E: SuggestionEngine,
    S: StyleProfileStore,
    R: OverlayRenderer,
{
    /// Creates a new `DaemonController` with default Phase-1 `NoOpSemanticProvider` and a fresh
    /// disarmed `tab_swallow_ready` atomic flag.
    pub fn new(platform: P, engine: E, style: S, renderer: R, config: DaemonConfig) -> Self {
        Self {
            platform,
            engine,
            style,
            renderer,
            semantic: Arc::new(NoOpSemanticProvider),
            semantic_backend: None,
            builtin_model: None,
            generic_semantic_worker: None,
            power_probe: Arc::new(SystemPowerProbe::new()),
            cached_semantic_slot: None,
            last_typing_ms: None,
            pending_semantic_pause: false,
            style_suggest_fn: None,
            next_words_fn: None,
            word_ends_fn: None,
            render_mode_decider: None,
            config,
            input_state: InputState::new(),
            focus: FocusState::default(),
            last_caret: CaretContext::default(),
            active_suggestion: None,
            active_target_word: None,
            suggestion_shown_at_ms: None,
            last_accepted_meta: None,
            finished_words: Vec::new(),
            accepted_words: Vec::new(),
            chain_state: None,
            async_suggestion_shown: false,
            snippets: SnippetMap::default(),
            tab_swallow_ready: Arc::new(AtomicBool::new(false)),
            alternatives: None,
            selected: None,
            list_keys: Arc::new(AtomicU8::new(LIST_KEYS_OFF)),
            remembering: true,
            password_named_in: 0,
        }
    }

    /// Attaches a direct style-aware suggester (e.g. `TurkishNlpEngine::suggest_candidates_with_style`).
    pub fn with_style_aware_suggester(mut self, f: StyleAwareSuggestFn<E>) -> Self {
        self.style_suggest_fn = Some(f);
        self
    }

    /// Attaches an external render-mode decision function (e.g. `overlay_ui::decide_render_mode`).
    pub fn with_render_mode_decider(mut self, f: RenderModeDeciderFn) -> Self {
        self.render_mode_decider = Some(f);
        self
    }

    /// Attaches the shared `LIST_KEYS_*` state the OS hook reads before it takes `↑`, `↓` or `Esc`.
    pub fn with_list_keys_flag(mut self, flag: Arc<AtomicU8>) -> Self {
        flag.store(LIST_KEYS_OFF, Ordering::Release);
        self.list_keys = flag;
        self
    }

    /// Attaches a shared `tab_swallow_ready` atomic flag (e.g., from `WinPlatformAdapter`)
    /// and immediately disarms it (fail-closed).
    pub fn with_tab_swallow_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        flag.store(false, Ordering::Release);
        self.tab_swallow_ready = flag;
        self
    }

    /// Sets the Tier-1 engine's ungated next-word probabilities, to weigh against the model's.
    pub fn with_next_words(mut self, f: NextWordsFn<E>) -> Self {
        self.next_words_fn = Some(f);
        self
    }

    /// Sets the Tier-1 engine's ungated word completions, to weigh against the model's.
    pub fn with_word_ends(mut self, f: StyleAwareSuggestFn<E>) -> Self {
        self.word_ends_fn = Some(f);
        self
    }

    /// Offers the user's text shortcuts (`;adres`).
    pub fn with_snippets(mut self, snippets: SnippetMap) -> Self {
        self.snippets = snippets;
        self
    }

    fn snippet_match(&self, state: &InputState) -> SnippetMatch {
        self.snippets
            .read()
            .map_or(SnippetMatch::None, |map| match_snippet(state, &map))
    }

    /// Attaches a unified Phase-2 [`SemanticBackend`] (Kumru or Gemini) with full shortlist
    /// caching and power/mode gating.
    pub fn with_semantic_backend(mut self, backend: Arc<SemanticBackend>) -> Self {
        self.config.semantic_mode = backend.mode();
        if matches!(backend.as_ref(), SemanticBackend::Cloud(_))
            && self.config.semantic_pause_delay_ms == crate::config::DEFAULT_SEMANTIC_PAUSE_DELAY_MS
        {
            self.config.semantic_pause_delay_ms = crate::config::DEFAULT_GEMINI_PAUSE_DELAY_MS;
        }
        self.semantic = Arc::clone(&backend) as Arc<dyn SemanticProvider>;
        self.semantic_backend = Some(backend);
        self.generic_semantic_worker = None;
        self
    }

    /// Attaches the small model that ships with the app. It is part of the light engine: it answers
    /// while the user's larger model is off, resting on battery or still starting.
    pub fn with_builtin_model(mut self, model: Arc<BuiltinProvider>) -> Self {
        self.builtin_model = Some(Arc::new(SemanticBackend::Builtin(model)));
        self
    }

    /// Returns the attached built-in Tier-1.5 provider, if present.
    pub fn builtin_provider(&self) -> Option<&Arc<BuiltinProvider>> {
        match self.builtin_model.as_deref() {
            Some(SemanticBackend::Builtin(b)) => Some(b),
            _ => None,
        }
    }

    /// The model to ask right now.
    fn active_backend(&self) -> Option<&Arc<SemanticBackend>> {
        let chosen = self.semantic_backend.as_ref();
        let ready = chosen.filter(|b| {
            b.is_power_permitted() && (b.is_healthy() || matches!(***b, SemanticBackend::Cloud(_)))
        });
        ready.or(self.builtin_model.as_ref()).or(chosen)
    }

    /// Whether any model may be asked in the current mode and power state.
    fn may_ask_model(&self) -> bool {
        match self.active_backend() {
            Some(backend) => backend.is_power_permitted(),
            None => self.is_semantic_power_permitted(),
        }
    }

    /// Attaches a Phase-2 [`KumruSemanticProvider`] with full shortlist caching, server supervision,
    /// and AC/battery power gating.
    pub fn with_kumru_provider(self, kumru: Arc<KumruSemanticProvider>) -> Self {
        self.with_semantic_backend(Arc::new(SemanticBackend::Kumru(kumru)))
    }

    /// Attaches a Phase-2 [`CloudSemanticProvider`] (Gemini Interactions v1 REST API) with
    /// shortlist caching and zero local GPU load.
    pub fn with_cloud_provider(self, gemini: Arc<CloudSemanticProvider>) -> Self {
        self.with_semantic_backend(Arc::new(SemanticBackend::Cloud(gemini)))
    }

    /// Attaches an optional Phase-2 `SemanticProvider` (defaults to [`NoOpSemanticProvider`]).
    pub fn with_semantic_provider(mut self, semantic: Arc<dyn SemanticProvider>) -> Self {
        let worker = GenericSemanticWorker::spawn(Arc::clone(&semantic));
        self.semantic = semantic;
        self.semantic_backend = None;
        self.generic_semantic_worker = Some(worker);
        self
    }

    /// Attaches a custom [`PowerProbe`] for deterministic AC/battery power testing.
    pub fn with_power_probe(mut self, probe: Arc<dyn PowerProbe>) -> Self {
        self.power_probe = probe;
        self
    }

    /// Returns a reference to the configured Phase-2 semantic provider socket.
    pub fn semantic_provider(&self) -> &Arc<dyn SemanticProvider> {
        &self.semantic
    }

    /// Returns a reference to the attached [`KumruSemanticProvider`], if any.
    pub fn kumru_provider(&self) -> Option<&Arc<KumruSemanticProvider>> {
        match self.semantic_backend.as_deref() {
            Some(SemanticBackend::Kumru(k)) => Some(k),
            _ => None,
        }
    }

    /// Returns a reference to the attached [`CloudSemanticProvider`], if any.
    pub fn cloud_provider(&self) -> Option<&Arc<CloudSemanticProvider>> {
        match self.semantic_backend.as_deref() {
            Some(SemanticBackend::Cloud(g)) => Some(g),
            _ => None,
        }
    }

    /// Returns the Turkish label for the active semantic backend (`"Kumru"` or `"Gemini"`).
    pub fn semantic_backend_label_tr(&self) -> &'static str {
        self.semantic_backend
            .as_deref()
            .map_or("Kumru", SemanticBackend::backend_label_tr)
    }

    /// Returns a clone of the shared `tab_swallow_ready` atomic flag.
    pub fn tab_swallow_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.tab_swallow_ready)
    }

    /// Returns whether the OS hook is currently armed to swallow `VK_TAB`.
    pub fn is_tab_swallow_armed(&self) -> bool {
        self.tab_swallow_ready.load(Ordering::Acquire)
    }

    /// Returns a read-only reference to the runtime configuration.
    pub fn config(&self) -> &DaemonConfig {
        &self.config
    }

    /// Returns a read-only reference to the canonical shadow input buffer.
    pub fn input_state(&self) -> &InputState {
        &self.input_state
    }

    /// Returns the most recently observed focus state.
    pub fn focus_state(&self) -> &FocusState {
        &self.focus
    }

    /// Returns the currently displayed suggestion, if any.
    pub fn active_suggestion(&self) -> Option<&Suggestion> {
        self.active_suggestion.as_ref()
    }

    /// Returns the monotonic millisecond timestamp when the current suggestion target first appeared.
    pub fn suggestion_shown_at_ms(&self) -> Option<u64> {
        self.suggestion_shown_at_ms
    }

    /// Returns read-only references to the underlying adapters (useful in tests and harnesses).
    pub fn platform(&self) -> &P {
        &self.platform
    }

    /// Returns a mutable reference to the platform adapter.
    pub fn platform_mut(&mut self) -> &mut P {
        &mut self.platform
    }

    /// Returns a read-only reference to the style profile store.
    pub fn style(&self) -> &S {
        &self.style
    }

    /// Returns a mutable reference to the style profile store.
    pub fn style_mut(&mut self) -> &mut S {
        &mut self.style
    }

    /// Returns a read-only reference to the overlay renderer.
    pub fn renderer(&self) -> &R {
        &self.renderer
    }

    /// Returns a mutable reference to the overlay renderer.
    pub fn renderer_mut(&mut self) -> &mut R {
        &mut self.renderer
    }

    /// Checks platform startup warnings (e.g. Windows Hardware Keyboard Text Prediction registry key).
    /// Logs a Turkish warning and returns the user-facing message if action is recommended.
    pub fn check_startup_warnings(&self) -> Option<String> {
        if self.platform.is_hwkb_text_prediction_enabled() {
            warn!("{}", HWKB_TEXT_PREDICTION_WARNING_TR);
            Some(HWKB_TEXT_PREDICTION_WARNING_TR.to_string())
        } else {
            None
        }
    }

    /// Returns `true` if autocomplete is globally paused.
    pub fn is_paused(&self) -> bool {
        self.config.paused
    }

    /// Sets global pause state. Pausing immediately hides the overlay and disarms Tab swallow.
    ///
    /// The app also pauses before it ends, so the last word is learned here.
    pub fn set_paused(&mut self, paused: bool) -> Result<(), CoreError> {
        self.learn_finished_words();
        self.config.paused = paused;
        self.share_reading_allowed();
        if paused {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
        }
        info!(paused, "Daemon pause state updated");
        Ok(())
    }

    /// Toggles global pause state and returns the new `paused` value.
    pub fn toggle_paused(&mut self) -> Result<bool, CoreError> {
        let next = !self.config.paused;
        self.set_paused(next)?;
        Ok(next)
    }

    /// Returns `true` if Turkish deasciification is enabled.
    pub fn is_deasciify_enabled(&self) -> bool {
        self.config.deasciify_enabled
    }

    /// Enables or disables Turkish deasciification at runtime.
    pub fn set_deasciify_enabled(&mut self, enabled: bool) {
        self.config.deasciify_enabled = enabled;
        info!(deasciify_enabled = enabled, "Deasciifier toggle updated");
    }

    /// Toggles Turkish deasciification and returns the new enabled state.
    pub fn toggle_deasciify(&mut self) -> bool {
        let next = !self.config.deasciify_enabled;
        self.set_deasciify_enabled(next);
        next
    }

    /// Enables or disables inline ghost text rendering at runtime.
    pub fn set_inline_ghost_enabled(&mut self, enabled: bool) {
        self.config.inline_ghost_enabled = enabled;
        info!(inline_ghost_enabled = enabled, "Inline ghost toggle updated");
    }

    /// Enables or disables suggesting the next word right after accepting one.
    pub fn set_chain_suggestions(&mut self, enabled: bool) {
        self.config.chain_suggestions = enabled;
    }

    /// Enables or disables the list of alternatives on `↑`.
    pub fn set_show_alternatives(&mut self, enabled: bool) {
        self.config.show_alternatives = enabled;
        if !enabled && self.close_list() {
            let _ = self.render_active_suggestion(self.suggestion_shown_at_ms.unwrap_or(0));
        }
    }

    /// Returns `true` once if [`Self::tick`] displayed a new suggestion since the last call.
    pub fn take_async_suggestion_shown(&mut self) -> bool {
        std::mem::take(&mut self.async_suggestion_shown)
    }

    /// Updates the minimum settle delay (ms) before accepting a newly shown suggestion.
    pub fn set_settle_delay_ms(&mut self, ms: u64) {
        self.config.settle_delay_ms = ms.clamp(50, 500);
        info!(settle_delay_ms = self.config.settle_delay_ms, "Settle delay updated");
    }

    /// Returns the configured [`SemanticMode`] (`Auto`, `On`, `Off`, or `Gemini`).
    pub fn semantic_mode(&self) -> SemanticMode {
        if let Some(ref backend) = self.semantic_backend {
            backend.mode()
        } else {
            self.config.semantic_mode
        }
    }

    /// Returns `true` if the semantic AI toggle is currently enabled (`On`, `Auto`, or `Gemini`),
    /// and `false` when explicitly turned `Off`.
    pub fn is_semantic_enabled(&self) -> bool {
        self.semantic_mode() != SemanticMode::Off
    }

    /// Returns `true` if semantic AI queries are currently permitted given [`SemanticMode`]
    /// and the current AC/battery power state.
    pub fn is_semantic_power_permitted(&self) -> bool {
        if let Some(ref backend) = self.semantic_backend {
            backend.is_power_permitted()
        } else {
            self.config
                .semantic_mode
                .is_permitted_on_power(self.power_probe.is_on_ac_power())
        }
    }

    /// Sets the [`SemanticMode`] (`Auto`, `On`, `Off`, or `Gemini`) at runtime.
    pub fn set_semantic_mode(&mut self, mode: SemanticMode) {
        self.config.semantic_mode = mode;
        if let Some(ref backend) = self.semantic_backend {
            backend.set_mode(mode);
            self.config.semantic_mode = backend.mode();
        }
        if mode == SemanticMode::Off {
            self.cancel_and_clear_semantic();
        }
        info!(mode = ?self.config.semantic_mode, backend = self.semantic_backend_label_tr(), "Semantic mode updated");
    }

    /// Toggles the Phase-2 semantic layer on/off from the system tray
    /// (`Yapay Zeka (<Kumru|Gemini>): Açık/Kapalı`), returning `true` if now enabled.
    pub fn toggle_semantic(&mut self) -> bool {
        if let Some(ref backend) = self.semantic_backend {
            let enabled = backend.toggle_enabled();
            let new_mode = backend.mode();
            let label = backend.backend_label_tr();
            self.config.semantic_mode = new_mode;
            if !enabled {
                self.cancel_and_clear_semantic();
            }
            info!(
                mode = ?self.config.semantic_mode,
                backend = label,
                "Semantic mode toggled"
            );
            return enabled;
        }
        let next = if self.semantic_mode() == SemanticMode::Off {
            SemanticMode::On
        } else {
            SemanticMode::Off
        };
        self.set_semantic_mode(next);
        next != SemanticMode::Off
    }

    /// Sets per-application override enablement (`false` disables autocomplete for that process).
    pub fn set_app_enabled(&mut self, process_name: &str, enabled: bool) -> Result<(), CoreError> {
        self.config.set_process_enabled(process_name, enabled);
        self.share_reading_allowed();
        if !enabled && self.config.is_process_disabled(&self.focus.process_name) {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
        }
        Ok(())
    }

    /// Toggles per-application enablement for `process_name` and returns the new enabled state.
    pub fn toggle_app_enabled(&mut self, process_name: &str) -> Result<bool, CoreError> {
        let now_enabled = self.config.toggle_process_enabled(process_name);
        self.share_reading_allowed();
        if !now_enabled && self.config.is_process_disabled(&self.focus.process_name) {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
        }
        Ok(now_enabled)
    }

    /// Resets the persisted user style profile and Tier-1.5 personal word memory, and what the
    /// light engine remembers of this session.
    pub fn reset_style_profile(&mut self) -> Result<(), CoreError> {
        self.accepted_words.clear();
        self.finished_words.clear();
        self.engine.clear_session_cache();
        if let Some(b) = self.builtin_provider() {
            b.reset_memory();
        }
        // Last, so that its failure does not leave the rest in memory.
        self.style.reset()?;
        info!("User style profile and Tier-1.5 word memory reset");
        Ok(())
    }

    /// Whether anything that is typed may be remembered; suggestions go on either way. Off until the
    /// user has agreed. What was typed before is not remembered later either.
    pub fn set_remembering(&mut self, on: bool) -> Result<(), CoreError> {
        if self.remembering == on {
            return Ok(());
        }
        self.remembering = on;
        self.engine.set_remembering(on);
        self.accepted_words.clear();
        self.finished_words.clear();
        self.forget_typing_context()?;
        // As after a click: the rest of the word is not read, and the sentence lacks its beginning.
        self.input_state.mark_desync();
        Ok(())
    }

    /// Removes a single learned word from both the style profile (including n-grams & hashes)
    /// and Tier-1.5 contextual word memory. The light engine forgets the whole session, because it
    /// also knows which words stood next to this one.
    pub fn forget_word(&mut self, word: &str) -> bool {
        self.learn_finished_words();
        self.engine.clear_session_cache();
        let from_style = self.style.forget_word(word);
        let from_tier15 = self.builtin_provider().is_some_and(|b| b.forget_word(word));
        from_style || from_tier15
    }

    /// Forgets everything about recent typing held in memory and hides any suggestion.
    pub fn forget_typing_context(&mut self) -> Result<(), CoreError> {
        self.input_state.clear();
        self.last_accepted_meta = None;
        self.cancel_and_clear_semantic();
        self.clear_and_hide()
    }

    /// Returns a read-only reference to the suggestion engine.
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Computes a live, zero-side-effect suggestion preview for the Dashboard interactive sandbox.
    #[must_use]
    pub fn preview_text(&self, text: &str) -> Option<(Suggestion, f32)> {
        if text.trim().is_empty() {
            return None;
        }
        let started = Instant::now();
        let state = InputState::from_text(text);
        match self.snippet_match(&state) {
            SnippetMatch::Found(s) => return Some((s, started.elapsed().as_secs_f32() * 1000.0)),
            SnippetMatch::Pending => return None,
            SnippetMatch::None => {}
        }
        let app = AppCategory::General;
        if let Some(SemanticBackend::Builtin(model)) = self.active_backend().map(Arc::as_ref) {
            // Quick enough to wait for.
            if model.answer_for(&state).is_none() {
                let _ = model.predict_sync(&state);
            }
            if let Some(best) = self.blended_suggestion_for(&state, app) {
                let took = started.elapsed().as_secs_f32() * 1000.0;
                return best.map(|(s, _)| (s, took));
            }
        }
        let sug = if let Some(suggester) = self.style_suggest_fn {
            suggester(
                &self.engine,
                &state,
                app,
                self.config.deasciify_enabled,
                &self.style,
                4,
            )
            .into_iter()
            .next()
        } else {
            self.engine
                .suggest(&state, app, self.config.deasciify_enabled)
        }?;
        let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
        Some((sug, elapsed_ms))
    }

    /// Advances the style profile and Tier-1.5 memory session counters (for the 3-session promotion gate).
    pub fn start_new_session(&mut self) {
        self.learn_finished_words();
        self.style.start_new_session();
        if let Some(b) = self.builtin_provider() {
            b.start_new_memory_session();
        }
    }

    /// Formats a concise Turkish status string suitable for tray status inspection.
    pub fn status_summary(&self) -> String {
        let state_label = if self.config.paused {
            "Duraklatıldı"
        } else {
            "Aktif"
        };
        let deasciify_label = if self.config.deasciify_enabled {
            "Açık"
        } else {
            "Kapalı"
        };
        let semantic_backend_name = self.semantic_backend_label_tr();
        let semantic_label = match self.semantic_mode() {
            SemanticMode::Off => "Kapalı".to_string(),
            mode => {
                let power_ok = self.is_semantic_power_permitted();
                let health_ok = self
                    .semantic_backend
                    .as_ref()
                    .map_or(self.generic_semantic_worker.is_some(), |b| b.is_healthy());
                if !power_ok {
                    format!("{} (Pilde: hafif motor)", mode.display_name_tr())
                } else if health_ok {
                    format!("{} (Hazır)", mode.display_name_tr())
                } else {
                    format!("{} (Yükleniyor, o sırada hafif motor)", mode.display_name_tr())
                }
            }
        };
        let app_name = if self.focus.process_name.is_empty() {
            "(Bilinmiyor)"
        } else {
            self.focus.process_name.as_str()
        };
        let focus_label = if self.focus.can_suggest() {
            "Doğrulandı"
        } else if self.focus.is_password {
            "Engellendi (Parola Alanı)"
        } else if self.focus.is_denylisted {
            "Engellendi (Hariç Tutulan Uygulama)"
        } else if self.focus.is_fullscreen_game {
            "Engellendi (Tam Ekran)"
        } else if self.focus.is_menu_open {
            "Bastırıldı (Menü Açık)"
        } else {
            "Doğrulanmadı / Düzenlenemez"
        };

        format!(
            "Durum: {state_label}\nDeasciifier: {deasciify_label}\nYapay Zeka ({semantic_backend_name}): {semantic_label}\nAktif Uygulama: {app_name}\nKategori: {:?}\nOdak Güvenliği: {focus_label}",
            self.focus.app_category
        )
    }

    /// Periodic tick called by the daemon event loop to:
    /// 1. Trigger a semantic LLM query after a typing pause (~100 ms),
    /// 2. Poll and merge any completed async semantic prediction without blocking or flickering,
    /// 3. Arm `tab_swallow_ready` once the active suggestion has settled for `config.settle_delay_ms`.
    pub fn tick(&mut self, now_ms: u64) {
        if !self.config.paused
            && !self.config.is_process_disabled(&self.focus.process_name)
            && self.focus.can_suggest()
            && !self.input_state.is_desynced()
        {
            if self.pending_semantic_pause {
                if let Some(last_edit) = self.last_typing_ms {
                    if now_ms.saturating_sub(last_edit) >= self.config.semantic_pause_delay_ms {
                        self.pending_semantic_pause = false;
                        self.dispatch_semantic_request();
                    }
                }
            }
            // Nothing changes in an open list; the answer waits until it is closed.
            if self.selected.is_none() {
                let _ = self.poll_and_apply_async_semantic(now_ms);
            }
            if self.config.show_alternatives && self.alternatives.is_none() && self.is_settled(now_ms) {
                self.alternatives = Some(self.collect_alternatives());
            }
        } else {
            self.pending_semantic_pause = false;
        }

        self.sync_tab_swallow_flag(now_ms);
    }

    /// The sentence `action` is about to complete, for automatic remembering. Call it before
    /// [`Self::handle_action`]: the buffer and the focus still belong to the field it was typed in.
    #[must_use]
    pub fn finished_sentence(&self, action: &EditAction) -> Option<(AppCategory, String)> {
        let EditAction::WordBoundary { ch, .. } = action else {
            return None;
        };
        if !self.remembering
            || self.config.paused
            || self.config.is_process_disabled(&self.focus.process_name)
            || !self.focus.can_suggest()
        {
            return None;
        }
        let whole = self.input_state.whole_text();
        let sentence = core_types::finished_sentence(whole, *ch)?;
        // The notes judge the sentence alone. What stands before it is only known here, and that
        // counts even if something behind it was not read.
        let start = core_types::last_sentence_start(whole.trim_end_matches([' ', '\t']));
        let buffer = self.input_state.buffer();
        let before = &buffer[..buffer.len() - whole.len() + start];
        if password_may_follow(before) && holds_the_named_password(sentence) {
            return None;
        }
        Some((self.focus.app_category, sentence.to_string()))
    }

    /// Polls one pending event from `PlatformAdapter` and processes it, if available.
    pub fn poll_and_handle(&mut self) -> Result<Option<ActionOutcome>, CoreError> {
        let Some(action) = self.platform.poll_event() else {
            return Ok(None);
        };
        let outcome = self.handle_action(action)?;
        Ok(Some(outcome))
    }

    /// Processes a single normalized [`EditAction`] through all fail-closed safety gates,
    /// settle-delay checks, prefix consumption, atomic undo, NLP ranking, and overlay rendering.
    pub fn handle_action(&mut self, action: EditAction) -> Result<ActionOutcome, CoreError> {
        // Any key ends a pending chain; accepting starts a new one below.
        let chain = self.chain_state.take();
        if let EditAction::MoveSelection { up, timestamp_ms } = action {
            self.chain_state = chain;
            return self.move_selection(up, timestamp_ms);
        }
        // Accepting takes the selected row; anything else goes on from the best suggestion.
        if !matches!(action, EditAction::AcceptTab { .. }) {
            self.close_list();
        }
        // Only a deletion right after a word was finished can mean that it was wrong.
        if !matches!(action, EditAction::Backspace { .. } | EditAction::CtrlBackspace { .. }) {
            self.learn_finished_words();
        }
        match action {
            EditAction::MoveSelection { .. } => unreachable!("handled above"),

            EditAction::FocusChanged { hwnd, .. } => {
                // Fail-closed: immediately wipe shadow state, cancel semantic requests, clear cache,
                // hide overlay, disarm Tab swallow, and mark focus unverified.
                self.clear_for_window(hwnd);
                self.last_accepted_meta = None;
                self.last_caret = CaretContext::default();
                self.cancel_and_clear_semantic();
                self.focus = FocusState {
                    hwnd,
                    focus_verified: false,
                    ..FocusState::default()
                };
                self.clear_and_hide()?;
                debug!(hwnd, "FocusChanged: fail-closed state cleared");
                Ok(ActionOutcome::Suppressed)
            }

            EditAction::CaretAtWordStart { behind_text, .. } => {
                self.last_accepted_meta = None;
                self.input_state.clear();
                // As after any space that follows unread text: the sentence is known to lack its
                // beginning and is not remembered.
                if behind_text {
                    self.input_state.push_char(' ');
                }
                self.cancel_and_clear_semantic();
                self.clear_and_hide()?;
                Ok(ActionOutcome::Dismissed)
            }

            EditAction::NavigationOrMouseDesync { .. } => {
                self.last_accepted_meta = None;
                self.input_state.mark_desync();
                self.cancel_and_clear_semantic();
                self.clear_and_hide()?;
                Ok(ActionOutcome::Dismissed)
            }

            EditAction::DismissEscape { .. } => {
                self.cancel_pending_semantic_requests();
                self.pending_semantic_pause = false;
                let is_snippet = self
                    .active_suggestion
                    .as_ref()
                    .is_some_and(|s| s.source() == SuggestionSource::Snippet);
                if let Some(target) = self.active_target_word.take().filter(|_| !is_snippet && self.remembering) {
                    if self.refresh_focus_and_check_hard_gate()? && self.focus.can_suggest() {
                        let state = chain.as_ref().unwrap_or(&self.input_state);
                        if let Some(prev) = learnable_context(state) {
                            self.style
                                .record_rejected(self.focus.app_category, &prev, &target);
                            if let Some(b) = self.builtin_provider() {
                                b.record_rejected(&target, self.focus.app_category);
                            }
                        }
                    }
                }
                self.clear_and_hide()?;
                Ok(ActionOutcome::Dismissed)
            }

            EditAction::InsertText { text, timestamp_ms } => {
                if let Some(blocked) = self.enforce_gates()? {
                    return Ok(blocked);
                }

                // If a single word-boundary character arrived via InsertText, route identically.
                let mut chars = text.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    if !ch.is_alphanumeric() && !core_types::is_apostrophe(ch) {
                        return self.handle_word_boundary_unlocked(ch, timestamp_ms);
                    }
                }

                self.last_accepted_meta = None;
                // Invalidate any stale in-flight LLM call from previous keystroke.
                self.cancel_pending_semantic_requests();

                // Smooth Prefix Consumption: if user typed the exact next char(s) of an active
                // AppendSuffix, slice it off in-place without resetting suggestion_shown_at_ms
                // or causing hide/show flicker.
                if let Some(Suggestion::AppendSuffix {
                    suffix,
                    confidence,
                    source,
                }) = self.active_suggestion.clone()
                {
                    if let Some(remainder) = suffix.strip_prefix(&text) {
                        self.input_state.push_text(&text);
                        self.last_typing_ms = Some(timestamp_ms);
                        self.pending_semantic_pause = false;
                        if !remainder.is_empty() {
                            let updated = Suggestion::AppendSuffix {
                                suffix: remainder.to_string(),
                                confidence,
                                source,
                            };
                            self.active_suggestion = Some(updated.clone());
                            // Preserve self.suggestion_shown_at_ms and self.active_target_word!
                            self.render_active_suggestion(timestamp_ms)?;
                            return Ok(ActionOutcome::PrefixConsumed(updated));
                        }
                        // Entire suffix has now been manually typed; clear and check for new suggestion.
                        self.clear_active_suggestion_state();
                        let out = self.update_suggestion(timestamp_ms)?;
                        self.arm_typing_pause_if_needed(timestamp_ms);
                        return Ok(out);
                    }
                }

                self.input_state.push_text(&text);
                let out = self.update_suggestion(timestamp_ms)?;
                self.arm_typing_pause_if_needed(timestamp_ms);
                Ok(out)
            }

            EditAction::WordBoundary { ch, timestamp_ms } => {
                if let Some(blocked) = self.enforce_gates()? {
                    return Ok(blocked);
                }
                self.handle_word_boundary_unlocked(ch, timestamp_ms)
            }

            EditAction::AcceptTab { timestamp_ms } => {
                if let Some(blocked) = self.enforce_gates()? {
                    return Ok(blocked);
                }

                let (Some(suggestion), Some(shown_at)) =
                    (self.active_suggestion.clone(), self.suggestion_shown_at_ms)
                else {
                    self.clear_and_hide()?;
                    return Ok(ActionOutcome::NoSuggestion);
                };

                // Enforce 150 ms Tab Settle Delay strictly.
                let elapsed = timestamp_ms.saturating_sub(shown_at);
                if elapsed < self.config.settle_delay_ms {
                    debug!(
                        elapsed,
                        required = self.config.settle_delay_ms,
                        "Tab ignored before settle delay"
                    );
                    self.clear_and_hide()?;
                    return Ok(ActionOutcome::TabDeferredBeforeSettle);
                }

                self.accept_suggestion(suggestion, timestamp_ms)
            }

            EditAction::Backspace { timestamp_ms } => {
                if let Some(blocked) = self.enforce_gates_for_deletion()? {
                    return Ok(blocked);
                }

                self.cancel_pending_semantic_requests();
                self.pending_semantic_pause = false;

                // Atomic 1-Backspace Undo: if the very previous action accepted a suggestion,
                // revert the entire edit atomically and record a rejection in StyleProfileStore.
                if let Some(edit) = self.input_state.pop_atomic_undo() {
                    self.clear_and_hide()?;
                    let meta = self.last_accepted_meta.take();
                    let is_electron = meta
                        .as_ref()
                        .map(|m| m.is_chromium_or_electron)
                        .unwrap_or(self.last_caret.is_chromium_or_electron);

                    let done = usize::from(self.platform.undo_key_deletes());
                    let typed = self.platform.inject_replace(
                        edit.undo_backspaces().saturating_sub(done),
                        edit.restore_text(),
                        is_electron,
                    );
                    self.forget_if_cut_short(typed)?;

                    if let Some(meta) = meta {
                        // Typed by hand afterwards, it must not count as accepted: that would
                        // undo the rejection recorded here.
                        if let Some(at) =
                            self.accepted_words.iter().rposition(|w| *w == meta.accepted_word)
                        {
                            self.accepted_words.remove(at);
                        }
                        self.engine.take_back_word(&meta.accepted_word);
                        self.style.record_rejected(
                            meta.app,
                            &meta.prev_words,
                            &meta.accepted_word,
                        );
                        if let Some(b) = self.builtin_provider() {
                            b.record_rejected(&meta.accepted_word, meta.app);
                        }
                    }
                    return Ok(ActionOutcome::Undone(edit));
                }

                self.last_accepted_meta = None;
                self.input_state.backspace();
                self.last_typing_ms = Some(timestamp_ms);
                self.clear_and_hide()?;
                Ok(ActionOutcome::Dismissed)
            }

            EditAction::CtrlBackspace { .. } => {
                if let Some(blocked) = self.enforce_gates_for_deletion()? {
                    return Ok(blocked);
                }

                self.last_accepted_meta = None;
                self.input_state.ctrl_backspace();
                self.cancel_and_clear_semantic();
                self.clear_and_hide()?;
                Ok(ActionOutcome::Dismissed)
            }
        }
    }

    fn handle_word_boundary_unlocked(
        &mut self,
        ch: char,
        timestamp_ms: u64,
    ) -> Result<ActionOutcome, CoreError> {
        // Nothing is learned before a space: only then is it known what the letters belong to.
        if ch.is_whitespace() {
            let typed = self.input_state.whole_text().to_string();
            self.finish_words(&typed, false);
        }

        self.last_accepted_meta = None;
        self.input_state.push_char(ch);
        self.last_typing_ms = Some(timestamp_ms);
        self.pending_semantic_pause = false;

        if ch == ' ' {
            // Instant Tier-1 path first (<3 ms).
            let out = self.update_suggestion(timestamp_ms)?;
            if self.is_cloud_backend() {
                // Cloud Gemini: do not fire immediately on every space while the user is typing
                // fast; arm the typing-pause trigger (350 ms default) instead.
                self.cancel_pending_semantic_requests();
                self.arm_typing_pause_if_needed(timestamp_ms);
            } else {
                // Local Kumru: dispatch async next-word query immediately on space.
                self.dispatch_semantic_request();
            }
            Ok(out)
        } else {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
            Ok(ActionOutcome::Dismissed)
        }
    }

    /// Puts the words of the stretch `text` ends with aside to be learned, if all of it is
    /// harmless. With `only_accepted`, words the user did not accept as a suggestion are left out.
    fn finish_words(&mut self, text: &str, only_accepted: bool) {
        let accepted = std::mem::take(&mut self.accepted_words);
        if !self.remembering
            || !self.focus.can_suggest()
            || self.config.paused
            || self.config.is_process_disabled(&self.focus.process_name)
        {
            return;
        }
        let app = self.focus.app_category;
        self.finished_words.extend(learnable_words(text).into_iter().map(|learnable| {
            let accepted = accepted.contains(&learnable.word);
            FinishedWord { app, accepted, typed: !only_accepted, learnable }
        }));
    }

    /// Learns the words put aside; nothing can take them back any more.
    fn learn_finished_words(&mut self) {
        for FinishedWord { app, accepted, typed, learnable } in
            std::mem::take(&mut self.finished_words)
        {
            let LearnableWord { prev, word } = learnable;
            let before = prev.last().map(String::as_str);
            if accepted {
                self.style.record_accepted(app, &prev, &word);
                if let Some(b) = self.builtin_provider() {
                    b.record_accepted("", before, &word, app);
                }
            }
            if typed {
                self.style.record_word(app, &prev, &word);
                if let Some(b) = self.builtin_provider() {
                    b.record_word("", before, &word, app);
                }
            }
        }
    }

    /// [`Self::enforce_gates`] for a key that deletes. If it does so in the field where words were
    /// finished a moment ago, those are not learned: they were wrong or go on.
    fn enforce_gates_for_deletion(&mut self) -> Result<Option<ActionOutcome>, CoreError> {
        let window = self.focus.hwnd;
        let blocked = self.enforce_gates()?;
        if blocked.is_some() || self.focus.hwnd != window {
            self.learn_finished_words();
            return Ok(blocked);
        }
        let taken_back = std::mem::take(&mut self.finished_words);
        if let Some(last) = taken_back.last() {
            self.engine.take_back_word(&last.learnable.word);
        }
        // An accepted word is accepted still, if only the space behind it goes.
        self.accepted_words
            .extend(taken_back.into_iter().filter(|w| w.accepted).map(|w| w.learnable.word));
        Ok(None)
    }

    #[inline]
    fn is_cloud_backend(&self) -> bool {
        matches!(
            self.active_backend().map(Arc::as_ref),
            Some(SemanticBackend::Cloud(_))
        ) || (self.builtin_model.is_none() && self.semantic_mode() == SemanticMode::Gemini)
    }

    fn arm_typing_pause_if_needed(&mut self, timestamp_ms: u64) {
        self.last_typing_ms = Some(timestamp_ms);
        // Only schedule a pause-triggered LLM query if we have semantic enabled and no cached
        // shortlist already matched the current mid-word prefix.
        let has_cached_hit = self.select_cached_semantic_suggestion().is_some();
        let in_snippet = self.snippet_match(&self.input_state) != SnippetMatch::None;
        self.pending_semantic_pause = !in_snippet && !has_cached_hit && self.has_semantic_backend();
    }

    #[inline]
    fn has_semantic_backend(&self) -> bool {
        self.active_backend().is_some() || self.generic_semantic_worker.is_some()
    }

    fn dispatch_semantic_request(&mut self) {
        if !self.has_semantic_backend() || !self.may_ask_model() {
            return;
        }
        if self.input_state.is_desynced() || !self.focus.can_suggest() {
            return;
        }
        if let Some(backend) = self.active_backend() {
            let _ = backend.request_prediction_for_app(
                &self.input_state,
                Some(self.focus.app_category),
            );
        } else if let Some(ref worker) = self.generic_semantic_worker {
            if let Some(ctx) =
                build_prompt_context(&self.input_state, DEFAULT_PROMPT_WINDOW_WORDS)
            {
                let timeout = Duration::from_millis(self.config.semantic_timeout_ms.max(1));
                let _ = worker.request(
                    ctx.context_key,
                    self.input_state.clone(),
                    self.focus.app_category,
                    self.config.deasciify_enabled,
                    timeout,
                );
            }
        }
    }

    fn cancel_pending_semantic_requests(&self) {
        for backend in self.semantic_backend.iter().chain(&self.builtin_model) {
            backend.cancel_pending();
        }
        if let Some(ref worker) = self.generic_semantic_worker {
            worker.cancel_pending();
        }
    }

    fn cancel_and_clear_semantic(&mut self) {
        self.pending_semantic_pause = false;
        self.last_typing_ms = None;
        self.cached_semantic_slot = None;
        self.chain_state = None;
        self.cancel_pending_semantic_requests();
        for backend in self.semantic_backend.iter().chain(&self.builtin_model) {
            backend.clear_shortlist_cache();
        }
    }

    fn poll_and_apply_async_semantic(&mut self, now_ms: u64) -> Result<bool, CoreError> {
        if !self.may_ask_model() {
            return Ok(false);
        }

        let res_opt = if let Some(backend) = self.active_backend() {
            backend.poll_latest_result(self.chain_state.as_ref().unwrap_or(&self.input_state))
        } else if let Some(ref worker) = self.generic_semantic_worker {
            worker.poll_latest(self.chain_state.as_ref().unwrap_or(&self.input_state))
        } else {
            None
        };

        let Some(res) = res_opt else {
            return Ok(false);
        };

        self.alternatives = None;

        // Cache the shortlist for this word slot so subsequent mid-word typing filters by prefix
        // with zero new LLM calls.
        if !res.shortlist.is_empty() {
            self.cached_semantic_slot = Some((res.context_key.clone(), res.shortlist.clone()));
        }

        // The local model's answer is weighed against the Tier-1 engine.
        if self.active_backend().is_some() {
            let chain = self.chain_state.clone();
            let next_word = chain.is_some() || self.input_state.current_word().is_empty();
            let real = chain.map(|c| std::mem::replace(&mut self.input_state, c));
            let blended = self.blended_suggestion();
            if let Some(real) = real {
                self.input_state = real;
            }
            if let Some(best) = blended {
                // At a word boundary it can replace what Tier-1 showed on its own, or take it back.
                // Within a word nothing changes under the user's fingers, and a clear correction
                // of what was typed always stays.
                let keep = self.active_suggestion.as_ref().is_some_and(|active| {
                    !next_word
                        || (matches!(active, Suggestion::ReplaceCurrentWord { .. })
                            && active.confidence() >= 0.70)
                });
                return if keep { Ok(false) } else { self.show_blended(best, now_ms) };
            }
        }

        let Some(sem_sug) = res.suggestion else {
            return Ok(false);
        };

        if sem_sug.confidence() < self.config.min_confidence {
            return Ok(false);
        }

        let chained = self.chain_state.is_some();
        let cur_word = if chained {
            ""
        } else {
            self.input_state.current_word()
        };
        let sem_target = self.resolve_candidate_target_word(cur_word, &sem_sug);
        if sem_target.is_empty() {
            return Ok(false);
        }

        // Decide whether the arriving semantic suggestion should be displayed:
        if let Some(ref active) = self.active_suggestion {
            // No-flicker guarantee: if the user is mid-word and already viewing a suggestion,
            // never swap it out under their fingers when an async response arrives.
            if !cur_word.is_empty() {
                return Ok(false);
            }
            // Never overwrite a high-confidence ReplaceCurrentWord (deasciifier/morphology).
            if matches!(active, Suggestion::ReplaceCurrentWord { .. })
                && active.confidence() >= 0.70
            {
                return Ok(false);
            }
            // Only upgrade if Kumru is strictly more confident than the currently shown Tier-1 suggestion.
            if sem_sug.confidence() <= active.confidence() {
                return Ok(false);
            }
        }

        // Checked before touching the settle timer: a result that cannot be shown must leave the
        // visible suggestion exactly as it is.
        let sem_sug = if chained {
            match with_leading_space(sem_sug) {
                Some(s) => s,
                None => return Ok(false),
            }
        } else {
            sem_sug
        };

        let same_target = self
            .active_target_word
            .as_deref()
            .is_some_and(|prev| tr_to_lowercase(prev) == tr_to_lowercase(&sem_target));

        // Reset the 150 ms settle delay whenever the displayed target word changes!
        if !same_target || self.suggestion_shown_at_ms.is_none() {
            self.suggestion_shown_at_ms = Some(now_ms);
        }

        self.active_suggestion = Some(sem_sug);
        self.active_target_word = Some(sem_target);
        let rendered = self.render_active_suggestion(now_ms)?;
        self.async_suggestion_shown |= rendered && !same_target;
        Ok(rendered)
    }

    /// Shows the result of [`Self::blended_suggestion`] in place of the current suggestion.
    fn show_blended(
        &mut self,
        best: Option<(Suggestion, String)>,
        now_ms: u64,
    ) -> Result<bool, CoreError> {
        let chained = self.chain_state.is_some();
        let best = best.and_then(|(s, target)| {
            let s = if chained { with_leading_space(s) } else { Some(s) };
            s.map(|s| (s, target))
        });
        let Some((suggestion, target)) = best else {
            if self.active_suggestion.is_some() {
                self.clear_and_hide()?;
            }
            return Ok(false);
        };
        let same = self
            .active_target_word
            .as_deref()
            .is_some_and(|prev| tr_to_lowercase(prev) == tr_to_lowercase(&target));
        if same {
            return Ok(false);
        }
        self.suggestion_shown_at_ms = Some(now_ms);
        self.active_suggestion = Some(suggestion);
        self.active_target_word = Some(target);
        let rendered = self.render_active_suggestion(now_ms)?;
        self.async_suggestion_shown |= rendered;
        Ok(rendered)
    }

    /// Queries focus from the platform and enforces fail-closed security gates, menu suppression,
    /// global pause, and per-app overrides.
    ///
    /// Returns `Ok(Some(outcome))` when the action must be blocked immediately, or `Ok(None)`
    /// when safe to proceed.
    fn enforce_gates(&mut self) -> Result<Option<ActionOutcome>, CoreError> {
        let hard_ok = self.refresh_focus_and_check_hard_gate()?;
        if !hard_ok {
            return Ok(Some(ActionOutcome::Suppressed));
        }

        // The key goes somewhere the buffer does not follow, so the current word is not whole.
        if self.focus.is_menu_open
            || self.config.paused
            || self.config.is_process_disabled(&self.focus.process_name)
        {
            self.input_state.note_gap();
        }

        if self.focus.is_menu_open {
            self.cancel_pending_semantic_requests();
            self.pending_semantic_pause = false;
            self.clear_and_hide()?;
            return Ok(Some(ActionOutcome::Suppressed));
        }

        if self.config.paused || self.config.is_process_disabled(&self.focus.process_name) {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
            return Ok(Some(ActionOutcome::Paused));
        }

        if !self.focus.can_suggest() {
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
            return Ok(Some(ActionOutcome::Suppressed));
        }

        Ok(None)
    }

    /// Forgets the text of the window that was in front. If a password was about to be typed there, it
    /// may follow in the next window, or here once the user is back: that text then counts as one
    /// with something unread in front of it.
    fn clear_for_window(&mut self, hwnd: isize) {
        let typed = self.input_state.buffer();
        let mut may_follow = false;
        if typed.trim().is_empty() {
            // Nothing was typed since the last change.
            may_follow = typed == " ";
        } else if password_may_follow(typed) {
            may_follow = true;
            self.password_named_in = self.focus.hwnd;
        } else if self.password_named_in == self.focus.hwnd {
            self.password_named_in = 0;
        }
        may_follow |= hwnd != 0 && hwnd == self.password_named_in;
        self.input_state.clear();
        if may_follow {
            self.input_state.push_char(' ');
        }
    }

    /// Tells the platform whether it may read in the window in front. What happens there while it may
    /// not goes unseen, so what is remembered of the text no longer counts.
    fn share_reading_allowed(&mut self) {
        let allowed =
            !self.config.paused && !self.config.is_process_disabled(&self.focus.process_name);
        if !allowed {
            self.input_state.mark_desync();
            self.last_accepted_meta = None;
        }
        self.platform.set_reading_allowed(allowed);
    }

    /// Queries `platform.query_focus()` and enforces hard fail-closed security gates
    /// (`hwnd != 0`, `focus_verified`, `is_editable`, `!is_password`, `!is_denylisted`,
    /// `!is_fullscreen_game`). If any hard gate fails, wipes `InputState` immediately so
    /// password or unverified keystrokes are never buffered or learned.
    fn refresh_focus_and_check_hard_gate(&mut self) -> Result<bool, CoreError> {
        let queried = match self.platform.query_focus() {
            Ok(state) => state,
            Err(err) => {
                debug!(error = %err, "query_focus failed; enforcing fail-closed suppression");
                self.focus.focus_verified = false;
                self.input_state.clear();
                self.last_accepted_meta = None;
                self.cancel_and_clear_semantic();
                self.clear_and_hide()?;
                return Ok(false);
            }
        };

        // Detect silent window handle switch even if a FocusChanged event was dropped.
        if queried.hwnd != self.focus.hwnd && self.focus.hwnd != 0 {
            self.clear_for_window(queried.hwnd);
            self.last_accepted_meta = None;
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
        }

        self.focus = queried;
        self.share_reading_allowed();

        let hard_safe = self.focus.hwnd != 0
            && self.focus.focus_verified
            && self.focus.is_editable
            && !self.focus.is_password
            && !self.focus.is_denylisted
            && !self.focus.is_fullscreen_game;

        if !hard_safe {
            // Never retain password or unverified keystrokes in the shadow buffer or semantic cache.
            // What follows this key is not a word of its own, so nothing is read until the next one.
            self.input_state.mark_desync();
            self.last_accepted_meta = None;
            self.cancel_and_clear_semantic();
            self.clear_and_hide()?;
            return Ok(false);
        }

        Ok(true)
    }

    fn update_suggestion(&mut self, timestamp_ms: u64) -> Result<ActionOutcome, CoreError> {
        if self.input_state.is_desynced() || !self.focus.can_suggest() {
            self.clear_and_hide()?;
            return Ok(ActionOutcome::Suppressed);
        }

        let best = match self.snippet_match(&self.input_state) {
            SnippetMatch::Found(s) => {
                let target = s.display_text().to_string();
                Some((s, target))
            }
            SnippetMatch::Pending => None,
            SnippetMatch::None => self.select_best_suggestion(),
        };
        let Some((suggestion, target_word)) = best else {
            self.clear_and_hide()?;
            return Ok(ActionOutcome::NoSuggestion);
        };

        // Preserve suggestion_shown_at_ms only if the target word didn't change.
        let same_target = self
            .active_target_word
            .as_deref()
            .is_some_and(|prev| tr_to_lowercase(prev) == tr_to_lowercase(&target_word));

        if !same_target || self.suggestion_shown_at_ms.is_none() {
            self.suggestion_shown_at_ms = Some(timestamp_ms);
        }

        self.active_suggestion = Some(suggestion.clone());
        self.active_target_word = Some(target_word);

        let rendered = self.render_active_suggestion(timestamp_ms)?;
        if rendered {
            Ok(ActionOutcome::SuggestionShown(suggestion))
        } else {
            Ok(ActionOutcome::Suppressed)
        }
    }

    /// Next word, or the end of the word being typed, from the local model and the Tier-1 engine
    /// together. `None` if the model has nothing to say here, `Some(None)` if both together are not
    /// sure enough.
    fn blended_suggestion(&self) -> Option<Option<(Suggestion, String)>> {
        self.blended_suggestion_for(&self.input_state, self.focus.app_category)
    }

    fn blended_suggestion_for(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<Option<(Suggestion, String)>> {
        let (answer, rules) = self.active_backend()?.local_answer_for_app(state, app)?;
        let typed = state.current_word();
        let tier1 = self.tier1_options(state, app);
        // Corrections of what was typed are not completions; the Tier-1 engine decides those.
        if matches!(tier1.first(), Some(Suggestion::ReplaceCurrentWord { .. })) {
            return None;
        }
        let best = answer.choose_with_roots(
            &self.whole_words(&tier1, typed),
            typed,
            &rules,
            |w| self.may_offer_root(state, app, w),
        );
        Some(best.and_then(|c| c.to_suggestion_for_prefix(typed).map(|s| (s, c.word))))
    }

    /// Whether a common root may be offered here: a word of the dictionary that the user has not
    /// turned down firmly, the same floor the Tier-1 engine has.
    fn may_offer_root(&self, state: &InputState, app: AppCategory, word: &str) -> bool {
        let prev = state.previous_words_in_sentence_lower(3);
        self.engine.contains_word(word) && self.style.score_boost(app, &prev, word) >= -0.30
    }

    /// What the Tier-1 engine considers here, whether or not it is good enough to offer.
    fn tier1_options(&self, state: &InputState, app: AppCategory) -> Vec<Suggestion> {
        let options = if state.current_word().is_empty() {
            self.next_words_fn
                .map(|f| f(&self.engine, state, app, &self.style, 40))
        } else {
            let deasciify = self.config.deasciify_enabled;
            self.word_ends_fn
                .map(|f| f(&self.engine, state, app, deasciify, &self.style, 40))
        };
        options.unwrap_or_default()
    }

    /// The single words among `options` that begin with `typed`, with their probability.
    fn whole_words(&self, options: &[Suggestion], typed: &str) -> Vec<(String, f32)> {
        options
            .iter()
            .filter(|s| matches!(s, Suggestion::AppendSuffix { .. }))
            .map(|s| (self.resolve_candidate_target_word(typed, s), s.confidence()))
            .filter(|(w, _)| !w.contains(' '))
            .collect()
    }

    /// The suggestion shown and the next best ones, each making a different word.
    fn collect_alternatives(&self) -> Vec<(Suggestion, String)> {
        let (Some(active), Some(target)) = (&self.active_suggestion, &self.active_target_word) else {
            return Vec::new();
        };
        let mut rows = vec![(active.clone(), target.clone())];
        if active.source() == SuggestionSource::Snippet {
            return rows;
        }

        let chained = self.chain_state.is_some();
        let state = self.chain_state.as_ref().unwrap_or(&self.input_state);
        let app = self.focus.app_category;
        let typed = state.current_word();
        let mut options = self.tier1_options(state, app);
        if options.is_empty() {
            let deasciify = self.config.deasciify_enabled;
            options = self.engine.suggest_candidates(state, app, deasciify, 40);
        }
        if self.may_ask_model() {
            let corrects = matches!(options.first(), Some(Suggestion::ReplaceCurrentWord { .. }));
            let answer = self.active_backend().and_then(|b| b.local_answer_for_app(state, app));
            if let Some((answer, rules)) = answer.filter(|_| !corrects) {
                options = answer
                    .rank(&self.whole_words(&options, typed), typed, &rules)
                    .iter()
                    .filter_map(|c| c.to_suggestion_for_prefix(typed))
                    .collect();
            } else if let Some((key, shortlist)) = &self.cached_semantic_slot {
                let here = build_prompt_context(state, DEFAULT_PROMPT_WINDOW_WORDS);
                if here.is_some_and(|c| c.context_key == *key) {
                    options.extend(shortlist.iter().filter_map(|c| c.to_suggestion_for_prefix(typed)));
                }
            }
        }
        options.retain(|s| s.confidence() >= MIN_ALTERNATIVE_PROB);
        options.sort_by(|a, b| b.confidence().total_cmp(&a.confidence()));

        let typed_lower = tr_to_lowercase(typed);
        for option in options {
            let word = self.resolve_candidate_target_word(typed, &option);
            let lower = tr_to_lowercase(&word);
            if word.is_empty()
                || lower == typed_lower
                || rows.iter().any(|(_, w)| tr_to_lowercase(w) == lower)
            {
                continue;
            }
            let option = if chained { with_leading_space(option) } else { Some(option) };
            rows.extend(option.map(|o| (o, word)));
            if rows.len() == MAX_ALTERNATIVES {
                break;
            }
        }
        rows
    }

    /// `↑` opens the list with the best suggestion selected and then goes to less likely ones, which
    /// are drawn above it. `↓` goes back and closes the list from the best one.
    fn move_selection(&mut self, up: bool, timestamp_ms: u64) -> Result<ActionOutcome, CoreError> {
        if let Some(blocked) = self.enforce_gates()? {
            return Ok(blocked);
        }
        if !self.config.show_alternatives || self.active_suggestion.is_none() {
            return Ok(ActionOutcome::NoSuggestion);
        }
        if self.alternatives.is_none() {
            self.alternatives = Some(self.collect_alternatives());
        }
        let rows = self.alternatives.as_deref().unwrap_or_default();
        if rows.len() < 2 {
            return Ok(ActionOutcome::NoSuggestion);
        }
        let selected = match (self.selected, up) {
            (None, true) => Some(0),
            (Some(i), true) => Some((i + 1).min(rows.len() - 1)),
            (Some(i), false) => i.checked_sub(1),
            (None, false) => return Ok(ActionOutcome::NoSuggestion),
        };
        let (suggestion, word) = rows[selected.unwrap_or(0)].clone();
        self.active_suggestion = Some(suggestion);
        self.active_target_word = Some(word);
        self.selected = selected;
        self.render_active_suggestion(timestamp_ms)?;
        Ok(ActionOutcome::SelectionMoved)
    }

    /// Forgets the alternatives and goes back to the best suggestion. Returns whether the list was
    /// open; it stays on screen until the next render.
    fn close_list(&mut self) -> bool {
        let rows = self.alternatives.take();
        let was_open = self.selected.take().is_some();
        if was_open {
            if let Some((suggestion, word)) = rows.and_then(|r| r.into_iter().next()) {
                self.active_suggestion = Some(suggestion);
                self.active_target_word = Some(word);
            }
        }
        was_open
    }

    fn select_best_suggestion(&self) -> Option<(Suggestion, String)> {
        if self.may_ask_model() {
            if let Some(best) = self.blended_suggestion() {
                return best;
            }
        }
        let tier1_best = self.select_best_tier1_suggestion();
        let cached_sem_best = self.select_cached_semantic_suggestion();

        match (tier1_best, cached_sem_best) {
            (None, None) => None,
            (Some(t1), None) => Some(t1),
            (None, Some(sem)) => Some(sem),
            (Some((t1_sug, t1_target)), Some((sem_sug, sem_target))) => {
                // Keep Tier-1 ReplaceCurrentWord (deasciifier / consonant softening morphology)
                // when confidence is solid.
                if matches!(t1_sug, Suggestion::ReplaceCurrentWord { .. })
                    && t1_sug.confidence() >= 0.70
                {
                    return Some((t1_sug, t1_target));
                }
                if sem_sug.confidence() > t1_sug.confidence() {
                    Some((sem_sug, sem_target))
                } else {
                    Some((t1_sug, t1_target))
                }
            }
        }
    }

    fn select_cached_semantic_suggestion(&self) -> Option<(Suggestion, String)> {
        if !self.may_ask_model() {
            return None;
        }
        let current_word = self.input_state.current_word();

        // 1. Check semantic backend's internal slot shortlist cache if attached.
        if let Some(backend) = self.active_backend() {
            if let Some(sug) = backend
                .suggest_from_cached_shortlist_for_app(&self.input_state, self.focus.app_category)
            {
                if sug.confidence() >= self.config.min_confidence {
                    let target = self.resolve_candidate_target_word(current_word, &sug);
                    if !target.is_empty() {
                        return Some((sug, target));
                    }
                }
            }
            // The backend has decided that nothing is clear enough.
            return None;
        }

        // 2. Check controller's cached semantic slot shortlist (providers without a backend).
        let (ref cached_key, ref shortlist) = self.cached_semantic_slot.as_ref()?;
        let ctx = build_prompt_context(&self.input_state, DEFAULT_PROMPT_WINDOW_WORDS)?;
        if &ctx.context_key != cached_key {
            return None;
        }

        for cand in shortlist {
            if cand.confidence < self.config.min_confidence {
                continue;
            }
            if let Some(sug) = cand.to_suggestion_for_prefix(current_word) {
                let target = self.resolve_candidate_target_word(current_word, &sug);
                if !target.is_empty() {
                    return Some((sug, target));
                }
            }
        }
        None
    }

    fn select_best_tier1_suggestion(&self) -> Option<(Suggestion, String)> {
        let app = self.focus.app_category;
        let deasciify = self.config.deasciify_enabled;
        let max_candidates = self.config.max_candidates.max(1);

        let mut candidates = if let Some(style_fn) = self.style_suggest_fn {
            style_fn(
                &self.engine,
                &self.input_state,
                app,
                deasciify,
                &self.style,
                max_candidates,
            )
        } else {
            self.engine
                .suggest_candidates(&self.input_state, app, deasciify, max_candidates)
        };

        if candidates.is_empty() && self.style_suggest_fn.is_none() {
            if let Some(single) = self.engine.suggest(&self.input_state, app, deasciify) {
                candidates.push(single);
            }
        }

        if candidates.is_empty() {
            return None;
        }

        // If the engine already applied style scoring internally, pick the top qualifying candidate
        // without double-counting style_boost.
        if self.style_suggest_fn.is_some() {
            for cand in candidates {
                if cand.confidence() < self.config.min_confidence {
                    continue;
                }
                let target_word = self
                    .resolve_candidate_target_word(self.input_state.current_word(), &cand);
                if !target_word.is_empty() {
                    return Some((cand, target_word));
                }
            }
            return None;
        }

        let prev_words = self.input_state.previous_words(3);
        let current_word = self.input_state.current_word();
        let boost_weight = self.config.style_boost_weight;

        let mut best: Option<(f32, Suggestion, String)> = None;

        for cand in candidates {
            if cand.confidence() < self.config.min_confidence {
                continue;
            }
            let target_word = self.resolve_candidate_target_word(current_word, &cand);
            if target_word.is_empty() {
                continue;
            }
            let norm_target = tr_to_lowercase(&target_word);
            let style_boost = self.style.score_boost(app, &prev_words, &norm_target);
            let combined_score = cand.confidence() + boost_weight * style_boost;

            // Suppress strongly rejected candidates if style profile pushed score below floor.
            if combined_score <= 0.0 && cand.confidence() > 0.0 {
                continue;
            }

            let replace = match &best {
                None => true,
                Some((best_score, _, _)) => combined_score > *best_score,
            };
            if replace {
                best = Some((combined_score, cand, target_word));
            }
        }

        best.map(|(_, cand, target)| (cand, target))
    }

    fn resolve_candidate_target_word(&self, current_word: &str, suggestion: &Suggestion) -> String {
        match suggestion {
            Suggestion::AppendSuffix { suffix, .. } => {
                if current_word.is_empty() {
                    suffix.trim().to_string()
                } else {
                    format!("{current_word}{suffix}").trim().to_string()
                }
            }
            Suggestion::ReplaceCurrentWord {
                backspaces,
                replacement,
                display,
                ..
            } => {
                if !display.trim().is_empty() {
                    display.trim().to_string()
                } else {
                    let mut tmp = self.input_state.clone();
                    for _ in 0..*backspaces {
                        tmp.backspace();
                    }
                    tmp.push_text(replacement);
                    tmp.current_word().to_string()
                }
            }
        }
    }

    /// After typing that stopped partway nobody knows what the text looks like, so nothing is
    /// suggested or undone until the next word.
    fn forget_if_cut_short(&mut self, typed: Result<(), CoreError>) -> Result<(), CoreError> {
        if typed.is_err() {
            self.last_accepted_meta = None;
            self.input_state.mark_desync();
            self.clear_and_hide()?;
        }
        typed
    }

    fn accept_suggestion(
        &mut self,
        suggestion: Suggestion,
        timestamp_ms: u64,
    ) -> Result<ActionOutcome, CoreError> {
        self.cancel_pending_semantic_requests();
        self.pending_semantic_pause = false;

        // Reuse `last_caret` when valid (already queried on render) to avoid an extra blocking
        // UIA COM round-trip right on Tab/Accept!
        let caret = if self.last_caret.rect.is_some()
            || !self.last_caret.process_name.is_empty()
        {
            self.last_caret.clone()
        } else {
            let c = self
                .platform
                .query_caret()
                .unwrap_or_else(|_| self.last_caret.clone());
            self.last_caret = c.clone();
            c
        };

        // Typing takes a moment, and the word would appear on top of its own suggestion.
        let _ = self.clear_and_hide();

        match &suggestion {
            Suggestion::AppendSuffix { suffix, .. } => {
                let typed = self.platform.inject_append(suffix);
                self.forget_if_cut_short(typed)?;
                let edit = AcceptedEdit {
                    previous_text: String::new(),
                    inserted_text: suffix.clone(),
                    replaced_chars: 0,
                    timestamp_ms,
                };
                self.input_state.record_accepted(edit);
            }
            Suggestion::ReplaceCurrentWord {
                backspaces,
                replacement,
                ..
            } => {
                let previous_text = self.extract_trailing_graphemes(*backspaces);
                let typed = self.platform.inject_replace(
                    *backspaces,
                    replacement,
                    caret.is_chromium_or_electron,
                );
                self.forget_if_cut_short(typed)?;
                let edit = AcceptedEdit {
                    previous_text,
                    inserted_text: replacement.clone(),
                    replaced_chars: *backspaces,
                    timestamp_ms,
                };
                self.input_state.record_accepted(edit);
            }
        }

        // A shortcut's text says nothing about how the user writes, so nothing is learned from it.
        if suggestion.source() == SuggestionSource::Snippet {
            self.last_accepted_meta = None;
            self.accepted_words.clear();
            self.input_state.note_gap();
            self.clear_and_hide()?;
            return Ok(ActionOutcome::Accepted(suggestion));
        }

        // Read back from the buffer so phrases and chained words get the right context.
        let accepted_word = self.input_state.current_word().trim().to_string();
        let typed = self.input_state.whole_text().to_string();
        // A chained word or a phrase brings the space that finishes what stands before it.
        let spaces = suggestion
            .display_text()
            .chars()
            .filter(|c| c.is_whitespace())
            .count();
        let finished: Vec<usize> = typed
            .char_indices()
            .rev()
            .filter(|(_, c)| c.is_whitespace())
            .take(spaces)
            .map(|(at, _)| at)
            .collect();
        for at in finished.into_iter().rev() {
            self.finish_words(&typed[..at], true);
        }
        let context = learnable_context(&self.input_state);
        if let Some(prev_words) = context.filter(|_| !accepted_word.is_empty() && self.remembering) {
            self.accepted_words.push(accepted_word.clone());
            self.last_accepted_meta = Some(AcceptedMeta {
                app: self.focus.app_category,
                prev_words,
                accepted_word,
                is_chromium_or_electron: caret.is_chromium_or_electron,
            });
        } else {
            self.last_accepted_meta = None;
        }

        self.clear_and_hide()?;
        if caret.is_end_of_line {
            self.start_chain(timestamp_ms)?;
        }
        Ok(ActionOutcome::Accepted(suggestion))
    }

    /// Suggests the word after the one just accepted, as if a space had been typed. The buffer
    /// itself is untouched, so 1-Backspace Undo of the accepted word keeps working.
    fn start_chain(&mut self, timestamp_ms: u64) -> Result<(), CoreError> {
        if !self.config.chain_suggestions || self.input_state.current_word().is_empty() {
            return Ok(());
        }
        let mut spaced = self.input_state.clone();
        spaced.push_assumed_space();

        let real = std::mem::replace(&mut self.input_state, spaced);
        let best = self.select_best_suggestion();
        if !self.is_cloud_backend() {
            self.dispatch_semantic_request();
        }
        let spaced = std::mem::replace(&mut self.input_state, real);
        self.chain_state = Some(spaced);

        if let Some((suggestion, target)) = best {
            if let Some(suggestion) = with_leading_space(suggestion) {
                self.active_suggestion = Some(suggestion);
                self.active_target_word = Some(target);
                self.suggestion_shown_at_ms = Some(timestamp_ms);
                self.render_active_suggestion(timestamp_ms)?;
            }
        }
        Ok(())
    }

    /// Extracts the exact last `count` extended grapheme clusters from `self.input_state.buffer()`
    /// without cloning `InputState`.
    fn extract_trailing_graphemes(&self, count: usize) -> String {
        self.input_state.trailing_graphemes(count).to_string()
    }

    fn render_active_suggestion(&mut self, now_ms: u64) -> Result<bool, CoreError> {
        let Some(suggestion) = self.active_suggestion.clone() else {
            self.clear_and_hide()?;
            return Ok(false);
        };

        let caret = match self.platform.query_caret() {
            Ok(c) => c,
            Err(err) => {
                debug!(error = %err, "query_caret failed; suppressing overlay");
                self.clear_and_hide()?;
                return Ok(false);
            }
        };
        self.last_caret = caret.clone();

        let mode = if let Some(decider) = self.render_mode_decider {
            let decided = decider(&suggestion, &caret, &self.focus);
            if decided == RenderMode::InlineGhost && !self.config.inline_ghost_enabled {
                RenderMode::FloatingPill
            } else {
                decided
            }
        } else {
            compute_render_mode(
                &suggestion,
                &caret,
                &self.focus,
                self.config.inline_ghost_enabled,
            )
        };

        if mode == RenderMode::Suppressed {
            self.clear_and_hide()?;
            return Ok(false);
        }

        let mut cmd = RenderCommand {
            mode,
            suggestion: Some(suggestion),
            caret,
            ..RenderCommand::default()
        };
        if let (Some(selected), Some(rows)) = (self.selected, &self.alternatives) {
            cmd.mode = RenderMode::FloatingPill;
            cmd.list = rows.iter().map(|(_, word)| word.clone()).collect();
            cmd.selected = selected;
        }
        self.renderer.render(&cmd)?;
        self.sync_tab_swallow_flag(now_ms);
        Ok(true)
    }

    /// Whether the suggestion on screen can be acted on.
    fn is_settled(&self, now_ms: u64) -> bool {
        !self.config.paused
            && !self.config.is_process_disabled(&self.focus.process_name)
            && self.focus.can_suggest()
            && self.active_suggestion.is_some()
            && self.suggestion_shown_at_ms.is_some_and(|shown_at| {
                now_ms.saturating_sub(shown_at) >= self.config.settle_delay_ms
            })
    }

    fn sync_tab_swallow_flag(&self, now_ms: u64) {
        let ready = self.is_settled(now_ms);
        self.tab_swallow_ready.store(ready, Ordering::Release);

        let list_keys = if !ready || !self.config.show_alternatives {
            LIST_KEYS_OFF
        } else if self.selected.is_some() {
            LIST_KEYS_OPEN
        } else if self.alternatives.as_ref().is_some_and(|rows| rows.len() > 1) {
            LIST_KEYS_READY
        } else {
            LIST_KEYS_OFF
        };
        self.list_keys.store(list_keys, Ordering::Release);
    }

    fn clear_active_suggestion_state(&mut self) {
        self.active_suggestion = None;
        self.active_target_word = None;
        self.suggestion_shown_at_ms = None;
        self.alternatives = None;
        self.selected = None;
        self.tab_swallow_ready.store(false, Ordering::Release);
        self.list_keys.store(LIST_KEYS_OFF, Ordering::Release);
    }

    fn clear_and_hide(&mut self) -> Result<(), CoreError> {
        self.clear_active_suggestion_state();
        self.renderer.hide()
    }
}

/// Prefixes an appended word with the space that separates it from the accepted one.
fn with_leading_space(suggestion: Suggestion) -> Option<Suggestion> {
    match suggestion {
        Suggestion::AppendSuffix {
            suffix,
            confidence,
            source,
        } => Some(Suggestion::AppendSuffix {
            suffix: format!(" {}", suffix.trim_start()),
            confidence,
            source,
        }),
        Suggestion::ReplaceCurrentWord { .. } => None,
    }
}

/// Computes the presentation mode (`InlineGhost`, `FloatingPill`, or `Suppressed`) for a
/// suggestion given focus safety, caret bounds, and inline-ghost preference.
pub fn compute_render_mode(
    suggestion: &Suggestion,
    caret: &CaretContext,
    focus: &FocusState,
    inline_ghost_enabled: bool,
) -> RenderMode {
    if !focus.can_suggest() || caret.rect.is_none() {
        return RenderMode::Suppressed;
    }

    match suggestion {
        Suggestion::ReplaceCurrentWord { .. } => RenderMode::FloatingPill,
        Suggestion::AppendSuffix { suffix, .. } => {
            if !inline_ghost_enabled || !caret.is_end_of_line {
                return RenderMode::FloatingPill;
            }
            let Some(font_h) = caret.font_height_px else {
                return RenderMode::FloatingPill;
            };
            if !(8.0..=96.0).contains(&font_h) {
                return RenderMode::FloatingPill;
            }
            if let (Some(cr), Some(bounds)) = (caret.rect, caret.control_bounds) {
                let est_width = (suffix.chars().count() as f32 * font_h * 0.58).ceil() as i32;
                if cr.right().saturating_add(est_width) > bounds.right().saturating_sub(4) {
                    return RenderMode::FloatingPill;
                }
            }
            RenderMode::InlineGhost
        }
    }
}

/// The words in front of the one being typed, or `None` if that one is part of something sensitive
/// or its beginning was not read.
fn learnable_context(state: &InputState) -> Option<Vec<String>> {
    let text = state.whole_text();
    if text.is_empty() && !state.buffer().is_empty() {
        return None;
    }
    context_of_chunk(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{Rect, SemanticFuture, SuggestionSource};
    use semantic_llm::PowerOverride;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    thread_local! {
        /// What happened on the screen, in order.
        static EVENTS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum InjectionCall {
        Append(String),
        Replace {
            backspaces: usize,
            replacement: String,
            is_electron: bool,
        },
    }

    struct MockPlatform {
        events: VecDeque<EditAction>,
        focus: FocusState,
        caret: CaretContext,
        reading_allowed: Option<bool>,
        injections: Vec<InjectionCall>,
        cut_short: bool,
        undo_key_deletes: bool,
        hwkb_enabled: bool,
    }

    impl MockPlatform {
        fn new_verified() -> Self {
            Self {
                events: VecDeque::new(),
                focus: FocusState {
                    hwnd: 1001,
                    process_name: "notepad.exe".into(),
                    window_title: "Notlar - Notepad".into(),
                    app_category: AppCategory::General,
                    focus_verified: true,
                    is_password: false,
                    is_editable: true,
                    is_menu_open: false,
                    is_denylisted: false,
                    is_fullscreen_game: false,
                },
                caret: CaretContext {
                    rect: Some(Rect::new(120, 200, 2, 18)),
                    control_bounds: Some(Rect::new(0, 0, 800, 600)),
                    font_height_px: Some(16.0),
                    font_family: Some("Segoe UI".into()),
                    is_end_of_line: true,
                    is_dark_theme: Some(false),
                    app_category: AppCategory::General,
                    process_name: "notepad.exe".into(),
                    window_title: "Notlar - Notepad".into(),
                    is_chromium_or_electron: false,
                },
                reading_allowed: None,
                injections: Vec::new(),
                cut_short: false,
                undo_key_deletes: false,
                hwkb_enabled: false,
            }
        }
    }

    impl PlatformAdapter for MockPlatform {
        fn poll_event(&mut self) -> Option<EditAction> {
            self.events.pop_front()
        }

        fn query_focus(&self) -> Result<FocusState, CoreError> {
            Ok(self.focus.clone())
        }

        fn query_caret(&self) -> Result<CaretContext, CoreError> {
            Ok(self.caret.clone())
        }

        fn set_reading_allowed(&mut self, allowed: bool) {
            self.reading_allowed = Some(allowed);
        }

        fn inject_append(&mut self, text: &str) -> Result<(), CoreError> {
            if self.cut_short {
                return Err(CoreError::Platform("cut short".into()));
            }
            EVENTS.with_borrow_mut(|e| e.push("typed"));
            self.injections.push(InjectionCall::Append(text.to_string()));
            Ok(())
        }

        fn inject_replace(
            &mut self,
            backspaces: usize,
            replacement: &str,
            is_electron: bool,
        ) -> Result<(), CoreError> {
            self.injections.push(InjectionCall::Replace {
                backspaces,
                replacement: replacement.to_string(),
                is_electron,
            });
            Ok(())
        }

        fn undo_key_deletes(&self) -> bool {
            self.undo_key_deletes
        }

        fn is_hwkb_text_prediction_enabled(&self) -> bool {
            self.hwkb_enabled
        }
    }

    struct StubEngine;

    impl SuggestionEngine for StubEngine {
        fn contains_word(&self, word_lower: &str) -> bool {
            word_lower == "öğretmen"
        }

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
            if cur == "merha" {
                return vec![Suggestion::AppendSuffix {
                    suffix: "ba".into(),
                    confidence: 0.9,
                    source: SuggestionSource::Lexicon,
                }];
            }
            if cur == "teş" {
                return vec![Suggestion::AppendSuffix {
                    suffix: "ekkür".into(),
                    confidence: 0.9,
                    source: SuggestionSource::Lexicon,
                }];
            }
            if cur == "gid" {
                return [("iyorum", 0.6), ("elim", 0.1), ("İYORUM", 0.09), ("ecek", 0.08), ("er", 0.05), ("on", 0.001)]
                    .map(|(suffix, confidence)| Suggestion::AppendSuffix {
                        suffix: suffix.into(),
                        confidence,
                        source: SuggestionSource::Lexicon,
                    })
                    .to_vec();
            }
            if cur == "cok" && deasciify_enabled {
                return vec![Suggestion::ReplaceCurrentWord {
                    backspaces: 3,
                    replacement: "çok".into(),
                    display: "çok".into(),
                    confidence: 0.92,
                    source: SuggestionSource::Deasciifier,
                }];
            }
            if cur == "kitap" {
                return vec![Suggestion::ReplaceCurrentWord {
                    backspaces: 1,
                    replacement: "bı".into(),
                    display: "kitabı".into(),
                    confidence: 0.85,
                    source: SuggestionSource::Morphology,
                }];
            }
            if state.buffer() == "teşekkür " {
                // Low-confidence Tier-1 guess ("ler" at 0.35) so Kumru ("ederim" at 0.80) can outrank it.
                return vec![Suggestion::AppendSuffix {
                    suffix: "ler".into(),
                    confidence: 0.35,
                    source: SuggestionSource::Ngram,
                }];
            }
            Vec::new()
        }
    }

    #[derive(Default)]
    struct MockStyleStore {
        recorded_words: Vec<(AppCategory, Vec<String>, String)>,
        accepted: Vec<(AppCategory, Vec<String>, String)>,
        rejected: Vec<(AppCategory, Vec<String>, String)>,
        sessions: usize,
        reset_count: usize,
        fail_reset: bool,
    }

    impl StyleProfileStore for MockStyleStore {
        fn record_word(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
            self.recorded_words
                .push((app, prev_words.to_vec(), word.to_string()));
        }

        fn record_accepted(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
            self.accepted
                .push((app, prev_words.to_vec(), word.to_string()));
        }

        fn record_rejected(&mut self, app: AppCategory, prev_words: &[String], word: &str) {
            self.rejected
                .push((app, prev_words.to_vec(), word.to_string()));
        }

        fn score_boost(&self, _app: AppCategory, _prev_words: &[String], _candidate: &str) -> f32 {
            0.0
        }

        fn start_new_session(&mut self) {
            self.sessions += 1;
        }

        fn reset(&mut self) -> Result<(), CoreError> {
            self.recorded_words.clear();
            self.accepted.clear();
            self.rejected.clear();
            self.reset_count += 1;
            if self.fail_reset {
                return Err(CoreError::Storage("dosya kilitli".into()));
            }
            Ok(())
        }

        fn export_json(&self) -> Result<String, CoreError> {
            Ok("{}".into())
        }
    }

    #[derive(Default)]
    struct MockRenderer {
        commands: Vec<RenderCommand>,
        hide_count: usize,
        visible: bool,
    }

    impl OverlayRenderer for MockRenderer {
        fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError> {
            self.commands.push(cmd.clone());
            self.visible = cmd.mode != RenderMode::Suppressed && cmd.suggestion.is_some();
            Ok(())
        }

        fn hide(&mut self) -> Result<(), CoreError> {
            if self.visible {
                EVENTS.with_borrow_mut(|e| e.push("hidden"));
            }
            self.hide_count += 1;
            self.visible = false;
            Ok(())
        }
    }

    struct MockSemanticProvider {
        calls: Arc<AtomicUsize>,
        delay: Duration,
    }

    impl MockSemanticProvider {
        fn new(delay: Duration) -> (Arc<Self>, Arc<AtomicUsize>) {
            let calls = Arc::new(AtomicUsize::new(0));
            (
                Arc::new(Self {
                    calls: Arc::clone(&calls),
                    delay,
                }),
                calls,
            )
        }
    }

    impl SemanticProvider for MockSemanticProvider {
        fn suggest_async<'a>(
            &'a self,
            state: &'a InputState,
            _app: AppCategory,
            _deasciify_enabled: bool,
        ) -> SemanticFuture<'a> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            let buf = state.buffer().to_string();
            let delay = self.delay;
            Box::pin(async move {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                if buf == "teşekkür " || buf == "çok teşekkür " {
                    return Some(Suggestion::AppendSuffix {
                        suffix: "ederim".into(),
                        confidence: 0.82,
                        source: SuggestionSource::Semantic,
                    });
                }
                if buf == "toplantı yarın " {
                    return Some(Suggestion::AppendSuffix {
                        suffix: "sabah".into(),
                        confidence: 0.78,
                        source: SuggestionSource::Semantic,
                    });
                }
                if buf == "onayınıza su" {
                    return Some(Suggestion::AppendSuffix {
                        suffix: "nulur".into(),
                        confidence: 0.84,
                        source: SuggestionSource::Semantic,
                    });
                }
                None
            })
        }
    }

    type TestController =
        DaemonController<MockPlatform, StubEngine, MockStyleStore, MockRenderer>;

    fn make_controller() -> TestController {
        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        DaemonController::new(
            MockPlatform::new_verified(),
            StubEngine,
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig::default(),
        )
        .with_power_probe(power)
    }

    #[test]
    fn fail_closed_password_race_blocks_suggestions_and_learning() {
        let mut ctrl = make_controller();

        // 1. FocusChanged arrives -> immediately fail-closed & unverified.
        ctrl.platform_mut().focus.focus_verified = false;
        let out = ctrl
            .handle_action(EditAction::FocusChanged {
                hwnd: 2002,
                timestamp_ms: 10,
            })
            .unwrap();
        assert_eq!(out, ActionOutcome::Suppressed);
        assert!(!ctrl.is_tab_swallow_armed());
        assert!(!ctrl.renderer().visible);

        // 2. User types "merh " before UIA finishes verifying focus -> ZERO suggestions, ZERO learning.
        for (idx, ch) in ['m', 'e', 'r', 'h'].into_iter().enumerate() {
            let res = ctrl
                .handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 20 + idx as u64 * 10,
                })
                .unwrap();
            assert_eq!(res, ActionOutcome::Suppressed);
        }
        let wb = ctrl
            .handle_action(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: 70,
            })
            .unwrap();
        assert_eq!(wb, ActionOutcome::Suppressed);
        assert!(ctrl.active_suggestion().is_none());
        assert!(ctrl.input_state().buffer().is_empty());
        assert!(ctrl.style().recorded_words.is_empty());
        assert!(ctrl.renderer().commands.is_empty());

        // 3. UIA verifies focus as a password field -> still ZERO suggestions & ZERO learning.
        ctrl.platform_mut().focus.hwnd = 2002;
        ctrl.platform_mut().focus.focus_verified = true;
        ctrl.platform_mut().focus.is_password = true;

        for ch in ['m', 'e', 'r', 'h'] {
            let res = ctrl
                .handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 100,
                })
                .unwrap();
            assert_eq!(res, ActionOutcome::Suppressed);
        }
        let wb2 = ctrl
            .handle_action(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: 110,
            })
            .unwrap();
        assert_eq!(wb2, ActionOutcome::Suppressed);
        assert!(ctrl.active_suggestion().is_none());
        assert!(ctrl.input_state().buffer().is_empty());
        assert!(ctrl.style().recorded_words.is_empty());
        assert!(ctrl.renderer().commands.is_empty());
    }

    #[test]
    fn tab_settle_delay_enforces_exact_150ms_threshold() {
        // Test 1: Tab at 50ms and 149ms must NOT accept.
        for early_delta in [50_u64, 149_u64] {
            let mut ctrl = make_controller();
            for (i, ch) in ['m', 'e', 'r', 'h'].into_iter().enumerate() {
                ctrl.handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 1000 + i as u64,
                })
                .unwrap();
            }
            let shown_at = ctrl.suggestion_shown_at_ms().expect("suggestion shown");
            assert_eq!(shown_at, 1003);
            assert!(!ctrl.is_tab_swallow_armed());

            ctrl.tick(shown_at + early_delta);
            assert!(!ctrl.is_tab_swallow_armed());

            let tab_out = ctrl
                .handle_action(EditAction::AcceptTab {
                    timestamp_ms: shown_at + early_delta,
                })
                .unwrap();
            assert_eq!(tab_out, ActionOutcome::TabDeferredBeforeSettle);
            assert!(ctrl.platform().injections.is_empty());
            assert_eq!(ctrl.input_state().buffer(), "merh");
        }

        // Test 2: Tab at 150ms and 200ms MUST accept.
        for valid_delta in [150_u64, 200_u64] {
            let mut ctrl = make_controller();
            for (i, ch) in ['m', 'e', 'r', 'h'].into_iter().enumerate() {
                ctrl.handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 2000 + i as u64,
                })
                .unwrap();
            }
            let shown_at = ctrl.suggestion_shown_at_ms().expect("suggestion shown");

            ctrl.tick(shown_at + valid_delta);
            assert!(ctrl.is_tab_swallow_armed());

            let tab_out = ctrl
                .handle_action(EditAction::AcceptTab {
                    timestamp_ms: shown_at + valid_delta,
                })
                .unwrap();
            assert!(matches!(tab_out, ActionOutcome::Accepted(_)));
            assert_eq!(
                ctrl.platform().injections,
                vec![InjectionCall::Append("aba".into())]
            );
            assert_eq!(ctrl.input_state().buffer(), "merhaba");
            assert!(!ctrl.is_tab_swallow_armed());
        }
    }

    fn type_text(ctrl: &mut TestController, text: &str, ts: u64) {
        for ch in text.chars() {
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: ts,
            })
            .unwrap();
        }
    }

    #[test]
    fn accepting_a_word_chains_the_next_one_and_undo_still_works() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        // Buffer has no trailing space yet; the chained suggestion brings its own.
        assert_eq!(ctrl.input_state().buffer(), "teşekkür");
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), " ler");

        // The settle delay applies again, so a double press cannot accept by accident.
        let early = ctrl
            .handle_action(EditAction::AcceptTab { timestamp_ms: 350 })
            .unwrap();
        assert_eq!(early, ActionOutcome::TabDeferredBeforeSettle);

        let mut ctrl = make_controller();
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 500 })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "teşekkür ler");
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 600 })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "teşekkür");
        // The space went as well; the first word is finished by the next one, still as accepted.
        assert!(ctrl.style().accepted.is_empty());
        type_text(&mut ctrl, " a", 700);
        assert_eq!(ctrl.style().accepted, [(AppCategory::General, vec![], "teşekkür".to_string())]);
    }

    #[test]
    fn the_rest_of_a_word_whose_beginning_was_not_read_is_ignored() {
        let mut ctrl = make_controller();
        ctrl.platform_mut().focus.focus_verified = false;
        type_text(&mut ctrl, "m", 10);
        ctrl.platform_mut().focus.focus_verified = true;
        type_text(&mut ctrl, "erhaba", 20);
        assert_eq!(ctrl.input_state().buffer(), "");
        ctrl.handle_action(EditAction::WordBoundary { ch: ' ', timestamp_ms: 30 }).unwrap();
        assert!(ctrl.style().recorded_words.is_empty(), "\"erhaba\" must not be learned");
        type_text(&mut ctrl, "merh", 40);
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), "aba");
    }

    /// Types `text` key by key and returns the sentences the main loop would remember.
    fn finished_while_typing(ctrl: &mut TestController, text: &str) -> Vec<String> {
        let mut found = Vec::new();
        for ch in text.chars() {
            let action = if ch.is_alphanumeric() || core_types::is_apostrophe(ch) {
                EditAction::InsertText { text: ch.into(), timestamp_ms: 10 }
            } else {
                EditAction::WordBoundary { ch, timestamp_ms: 10 }
            };
            found.extend(ctrl.finished_sentence(&action).map(|(_, s)| s));
            ctrl.handle_action(action).unwrap();
        }
        // The next key would do this.
        ctrl.learn_finished_words();
        found
    }

    #[test]
    fn sentences_are_remembered_whole_and_only_from_the_field_they_were_typed_in() {
        let mut ctrl = make_controller();
        assert_eq!(
            finished_while_typing(&mut ctrl, "Şifrem Zumrut2026! Adres gizliportal.com oldu.\nTamam\n"),
            ["Şifrem Zumrut2026!", "Adres gizliportal.com oldu.", "Tamam"]
        );

        // Enter sends the form and a password field has the focus before the key is handled.
        assert!(finished_while_typing(&mut ctrl, "Yarın gelirim").is_empty());
        ctrl.platform_mut().focus.hwnd = 2002;
        ctrl.platform_mut().focus.is_password = true;
        assert_eq!(finished_while_typing(&mut ctrl, "\n"), ["Yarın gelirim"]);
        assert!(finished_while_typing(&mut ctrl, "gizli parola. \n").is_empty());

        ctrl.platform_mut().focus.is_password = false;
        assert_eq!(finished_while_typing(&mut ctrl, "x Geldim.\n"), ["Geldim."; 0]);
        ctrl.set_paused(true).unwrap();
        assert!(finished_while_typing(&mut ctrl, "Gizli kalsın. ").is_empty());
    }

    #[test]
    fn a_sentence_behind_the_word_for_password_is_not_remembered() {
        for (typed, remembered) in [
            ("Yeni şifrem değişti! kirazli77 oldu artık onu kullan. ", &["Yeni şifrem değişti!"][..]),
            ("Şifre:\nkirazli77 bunu kimseye söyleme lütfen\n", &["Şifre:"]),
            ("Parolam şu. Tamam. kirazli77 bunu unutma. ", &["Parolam şu.", "Tamam."]),
            // Everyday sentences behind it stay, and so does everything further on.
            ("Şifremi unuttum. Yarın seni ararım. Saat 15.30 olur. ",
             &["Şifremi unuttum.", "Yarın seni ararım.", "Saat 15.30 olur."]),
            ("Dün geldim. Windows11 kurdum. ", &["Dün geldim.", "Windows11 kurdum."]),
        ] {
            assert_eq!(finished_while_typing(&mut make_controller(), typed), remembered, "{typed}");
        }
    }

    #[test]
    fn the_word_for_password_is_not_forgotten_when_the_window_changes() {
        let to = |ctrl: &mut TestController, hwnd| {
            ctrl.platform_mut().focus.hwnd = hwnd;
            ctrl.handle_action(EditAction::FocusChanged { hwnd, timestamp_ms: 20 }).unwrap();
        };
        let learned = |ctrl: &TestController| -> Vec<String> {
            ctrl.style().recorded_words.iter().map(|w| w.2.clone()).collect()
        };
        // Away to look it up and back, also with something typed there.
        for elsewhere in ["", "bankam "] {
            let mut ctrl = make_controller();
            finished_while_typing(&mut ctrl, "Şifre: ");
            to(&mut ctrl, 2002);
            finished_while_typing(&mut ctrl, elsewhere);
            to(&mut ctrl, 1001);
            assert_eq!(finished_while_typing(&mut ctrl, "kirazli77 bunu kimseye söyleme.\n"), [""; 0]);
            assert!(!learned(&ctrl).contains(&"kirazli77".to_string()), "{elsewhere:?}");
            // Once more away and back it is an ordinary window again.
            to(&mut ctrl, 2002);
            to(&mut ctrl, 1001);
            assert_eq!(finished_while_typing(&mut ctrl, "Yarın gelirim.\n"), ["Yarın gelirim."]);
        }
        // Without that word a change of window costs nothing.
        let mut ctrl = make_controller();
        finished_while_typing(&mut ctrl, "Selam ");
        to(&mut ctrl, 2002);
        assert_eq!(finished_while_typing(&mut ctrl, "Yarın gelirim.\n"), ["Yarın gelirim."]);
    }

    #[test]
    fn typing_cut_short_is_neither_learned_nor_built_upon() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "teş", 100);
        ctrl.platform_mut().cut_short = true;
        assert!(ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).is_err());
        assert!(ctrl.active_suggestion().is_none());
        assert!(ctrl.input_state().is_desynced());
        assert!(!ctrl.is_tab_swallow_armed());
        assert!(ctrl.style().accepted.is_empty());
    }

    fn arrow(ctrl: &mut TestController, up: bool, ts: u64) -> ActionOutcome {
        ctrl.handle_action(EditAction::MoveSelection { up, timestamp_ms: ts })
            .unwrap()
    }

    fn list_keys(ctrl: &TestController) -> u8 {
        ctrl.list_keys.load(Ordering::Acquire)
    }

    /// The rows of the list on screen and the selected one; empty while a single one is shown.
    fn shown_list(ctrl: &TestController) -> (Vec<String>, usize) {
        let cmd = ctrl.renderer().commands.last().unwrap().clone();
        (cmd.list, cmd.selected)
    }

    #[test]
    fn arrows_open_the_list_move_in_it_and_close_it() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "gid", 100);
        ctrl.tick(120);
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF, "not settled yet");
        ctrl.tick(300);
        assert_eq!(list_keys(&ctrl), LIST_KEYS_READY);

        let rows = ["gidiyorum", "gidelim", "gidecek"].map(String::from).to_vec();
        assert_eq!(arrow(&mut ctrl, true, 310), ActionOutcome::SelectionMoved);
        assert_eq!(shown_list(&ctrl), (rows.clone(), 0));
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OPEN);
        for expected in [1, 2, 2] {
            arrow(&mut ctrl, true, 320);
            assert_eq!(shown_list(&ctrl), (rows.clone(), expected));
        }
        for expected in [1, 0] {
            arrow(&mut ctrl, false, 330);
            assert_eq!(shown_list(&ctrl), (rows.clone(), expected));
        }
        arrow(&mut ctrl, false, 340);
        assert!(shown_list(&ctrl).0.is_empty());
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), "iyorum");
        assert_eq!(list_keys(&ctrl), LIST_KEYS_READY);
        assert_eq!(ctrl.input_state().buffer(), "gid");
    }

    #[test]
    fn after_a_click_backspace_neither_undoes_nor_counts_against_the_word() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "merh", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).unwrap();
        ctrl.handle_action(EditAction::NavigationOrMouseDesync { timestamp_ms: 340 }).unwrap();
        let outcome = ctrl.handle_action(EditAction::Backspace { timestamp_ms: 350 }).unwrap();
        assert!(!matches!(outcome, ActionOutcome::Undone(_)));
        assert_eq!(ctrl.platform().injections, [InjectionCall::Append("aba".into())]);
        assert!(ctrl.style().rejected.is_empty());
    }

    #[test]
    fn after_a_click_a_word_is_only_offered_where_one_can_start() {
        let click = EditAction::NavigationOrMouseDesync { timestamp_ms: 200 };
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "nas", 100);
        ctrl.handle_action(click.clone()).unwrap();
        type_text(&mut ctrl, "merh", 300);
        assert!(ctrl.active_suggestion().is_none());

        ctrl.handle_action(click).unwrap();
        ctrl.handle_action(EditAction::CaretAtWordStart { behind_text: false, timestamp_ms: 400 }).unwrap();
        type_text(&mut ctrl, "merh", 400);
        assert_eq!(ctrl.input_state().buffer(), "merh");
        assert!(ctrl.active_suggestion().is_some());
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 700 }).unwrap();
        assert_eq!(ctrl.platform().injections, [InjectionCall::Append("aba".into())]);
    }

    #[test]
    fn a_sentence_joined_in_the_middle_is_marked_as_one_without_its_beginning() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "nas", 100);
        for (behind_text, buffer) in [(true, " gitmedim çünkü"), (false, "gitmedim çünkü")] {
            ctrl.handle_action(EditAction::NavigationOrMouseDesync { timestamp_ms: 200 }).unwrap();
            ctrl.handle_action(EditAction::CaretAtWordStart { behind_text, timestamp_ms: 300 }).unwrap();
            type_text(&mut ctrl, "gitmedim", 300);
            ctrl.handle_action(EditAction::WordBoundary { ch: ' ', timestamp_ms: 400 }).unwrap();
            type_text(&mut ctrl, "çünkü", 500);
            // Sentences are only remembered whole, and a space at the front says that this one is not.
            assert_eq!(ctrl.input_state().buffer(), buffer);
        }
    }

    #[test]
    fn the_platform_knows_when_it_may_not_read() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "m", 100);
        assert_eq!(ctrl.platform().reading_allowed, Some(true));
        ctrl.set_paused(true).unwrap();
        assert_eq!(ctrl.platform().reading_allowed, Some(false), "at once, not with the next key");
        type_text(&mut ctrl, "e", 200);
        assert_eq!(ctrl.platform().reading_allowed, Some(false));
        ctrl.set_paused(false).unwrap();
        assert_eq!(ctrl.platform().reading_allowed, Some(true));
        assert!(ctrl.input_state().is_desynced(), "nobody saw what happened meanwhile");

        let program = ctrl.focus_state().process_name.clone();
        ctrl.set_app_enabled(&program, false).unwrap();
        assert_eq!(ctrl.platform().reading_allowed, Some(false));
        // Another program comes to the front, and later the first one again.
        ctrl.platform_mut().focus.process_name = "baska.exe".into();
        type_text(&mut ctrl, "m", 300);
        assert_eq!(ctrl.platform().reading_allowed, Some(true));
        ctrl.platform_mut().focus.process_name = program.clone();
        type_text(&mut ctrl, "m", 400);
        assert_eq!(ctrl.platform().reading_allowed, Some(false));
        assert!(ctrl.toggle_app_enabled(&program).unwrap());
        assert_eq!(ctrl.platform().reading_allowed, Some(true));
    }

    #[test]
    fn the_suggestion_is_gone_before_the_accepted_word_is_typed_over_it() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "merh", 100);
        EVENTS.take();
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).unwrap();
        assert_eq!(EVENTS.take()[..2], ["hidden", "typed"]);
    }

    #[test]
    fn the_selected_row_is_inserted_learned_and_undone() {
        let mut ctrl = make_controller();
        let take_the_second_row = |ctrl: &mut TestController| {
            type_text(ctrl, "gid", 100);
            ctrl.tick(300);
            arrow(ctrl, true, 310);
            arrow(ctrl, true, 320);
            ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 330 }).unwrap();
            assert_eq!(ctrl.input_state().buffer().trim_start(), "gidelim");
        };
        take_the_second_row(&mut ctrl);
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 400 }).unwrap();
        assert_eq!(ctrl.input_state().buffer(), "gid");

        ctrl.handle_action(EditAction::CtrlBackspace { timestamp_ms: 410 }).unwrap();
        take_the_second_row(&mut ctrl);
        type_text(&mut ctrl, " a", 500);
        assert_eq!(ctrl.style().accepted[0].2, "gidelim");
    }

    #[test]
    fn typing_on_or_leaving_closes_the_list() {
        let open = || {
            let mut ctrl = make_controller();
            type_text(&mut ctrl, "gid", 100);
            ctrl.tick(300);
            arrow(&mut ctrl, true, 310);
            arrow(&mut ctrl, true, 320);
            ctrl
        };
        // Goes on from the best suggestion, not from the row that was selected.
        let mut ctrl = open();
        type_text(&mut ctrl, "i", 330);
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), "yorum");
        assert!(shown_list(&ctrl).0.is_empty());

        for action in [
            EditAction::DismissEscape { timestamp_ms: 330 },
            EditAction::FocusChanged { hwnd: 7, timestamp_ms: 330 },
            EditAction::NavigationOrMouseDesync { timestamp_ms: 330 },
        ] {
            let mut ctrl = open();
            ctrl.handle_action(action).unwrap();
            assert!(ctrl.active_suggestion().is_none());
            assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);
        }
    }

    #[test]
    fn a_list_open_on_a_password_field_is_dropped() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "gid", 100);
        ctrl.tick(300);
        arrow(&mut ctrl, true, 310);
        ctrl.platform_mut().focus.is_password = true;
        assert_eq!(arrow(&mut ctrl, true, 320), ActionOutcome::Suppressed);
        assert!(ctrl.active_suggestion().is_none());
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);
    }

    #[test]
    fn without_a_choice_the_arrow_stays_with_the_application() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "teş", 100);
        ctrl.tick(300);
        assert!(ctrl.is_tab_swallow_armed());
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);

        let mut ctrl = make_controller();
        ctrl.set_show_alternatives(false);
        type_text(&mut ctrl, "gid", 100);
        ctrl.tick(300);
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);

        // Switched off while open.
        ctrl.set_show_alternatives(true);
        ctrl.tick(310);
        arrow(&mut ctrl, true, 320);
        ctrl.set_show_alternatives(false);
        assert!(shown_list(&ctrl).0.is_empty());
        assert_eq!(list_keys(&ctrl), LIST_KEYS_OFF);
    }

    #[test]
    fn alternatives_of_a_chained_word_bring_their_own_space() {
        let mut ctrl = make_controller().with_next_words(|_, state, _, _, _| {
            assert_eq!(state.buffer(), "teşekkür ");
            [("ler", 0.35), ("ederim", 0.3)]
                .map(|(word, confidence)| Suggestion::AppendSuffix {
                    suffix: word.into(),
                    confidence,
                    source: SuggestionSource::Ngram,
                })
                .to_vec()
        });
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).unwrap();
        ctrl.tick(500);
        arrow(&mut ctrl, true, 510);
        arrow(&mut ctrl, true, 520);
        assert_eq!(shown_list(&ctrl), (vec!["ler".to_string(), "ederim".to_string()], 1));
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 530 }).unwrap();
        assert_eq!(ctrl.input_state().buffer(), "teşekkür ederim");
    }

    #[test]
    fn forgetting_the_typing_context_drops_the_pending_chain() {
        let mut ctrl = make_controller();
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        assert!(ctrl.chain_state.is_some());
        ctrl.forget_typing_context().unwrap();
        assert!(ctrl.chain_state.is_none());
        assert!(ctrl.active_suggestion().is_none());
    }

    /// Ticks at `now_ms` until the background provider's suggestion is shown. How long that takes
    /// depends on how busy the computer is.
    fn tick_until_semantic(ctrl: &mut TestController, now_ms: u64) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let shown = |c: &TestController| {
            c.active_suggestion().is_some_and(|s| s.source() == SuggestionSource::Semantic)
        };
        while !shown(ctrl) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
            ctrl.tick(now_ms);
        }
    }

    /// Ticks at `now_ms` long enough for a background provider to deliver its result.
    fn tick_until_delivered(ctrl: &mut TestController, now_ms: u64) {
        for _ in 0..40 {
            thread::sleep(Duration::from_millis(5));
            ctrl.tick(now_ms);
        }
    }

    #[test]
    fn llm_result_for_the_chained_word_brings_its_own_space() {
        let (provider, _) = MockSemanticProvider::new(Duration::ZERO);
        let mut ctrl = make_controller().with_semantic_provider(provider);
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        tick_until_semantic(&mut ctrl, 900);
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), " ederim");
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(900));
    }

    #[test]
    fn chained_result_that_cannot_be_shown_keeps_the_settle_timer() {
        struct ReplaceProvider(AtomicUsize);
        impl SemanticProvider for ReplaceProvider {
            fn suggest_async<'a>(
                &'a self,
                _state: &'a InputState,
                _app: AppCategory,
                _deasciify_enabled: bool,
            ) -> SemanticFuture<'a> {
                self.0.fetch_add(1, Ordering::AcqRel);
                Box::pin(async {
                    Some(Suggestion::ReplaceCurrentWord {
                        backspaces: 1,
                        replacement: "x".into(),
                        display: "başka".into(),
                        confidence: 0.9,
                        source: SuggestionSource::Semantic,
                    })
                })
            }
        }
        let provider = Arc::new(ReplaceProvider(AtomicUsize::new(0)));
        let mut ctrl = make_controller().with_semantic_provider(Arc::clone(&provider) as _);
        type_text(&mut ctrl, "teş", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while provider.0.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        tick_until_delivered(&mut ctrl, 900);
        assert!(provider.0.load(Ordering::Acquire) > 0);
        assert_eq!(ctrl.active_suggestion().unwrap().display_text(), " ler");
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(300));
    }

    #[test]
    fn a_shortcut_is_offered_inserted_undone_and_never_learned() {
        let map = SnippetMap::default();
        map.write()
            .unwrap()
            .insert("adres".into(), "Atatürk Cad. 12".into());
        let mut ctrl = make_controller().with_snippets(map);
        type_text(&mut ctrl, "Buyur ;ad", 1_000);
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some("Atatürk Cad. 12")
        );
        let learned = ctrl.style().accepted.len();
        let out = ctrl
            .handle_action(EditAction::AcceptTab { timestamp_ms: 2_000 })
            .unwrap();
        assert!(matches!(out, ActionOutcome::Accepted(_)));
        assert_eq!(ctrl.input_state().buffer(), "Buyur Atatürk Cad. 12");
        assert_eq!(ctrl.style().accepted.len(), learned);
        assert!(ctrl.active_suggestion().is_none());

        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 2_100 })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "Buyur ;ad");
    }

    #[test]
    fn chaining_is_skipped_mid_line_and_when_disabled() {
        for (end_of_line, enabled) in [(false, true), (true, false)] {
            let mut ctrl = make_controller();
            ctrl.platform_mut().caret.is_end_of_line = end_of_line;
            ctrl.set_chain_suggestions(enabled);
            type_text(&mut ctrl, "teş", 100);
            ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
                .unwrap();
            assert_eq!(ctrl.input_state().buffer(), "teşekkür");
            assert!(ctrl.active_suggestion().is_none());
        }
    }

    #[test]
    fn undo_leaves_out_what_the_key_itself_has_deleted() {
        let mut ctrl = make_controller();
        ctrl.platform_mut().undo_key_deletes = true;
        type_text(&mut ctrl, "merh", 100);
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).unwrap();
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 350 }).unwrap();
        assert_eq!(ctrl.input_state().buffer(), "merh");
        let last = ctrl.platform().injections.last();
        assert!(matches!(last, Some(InjectionCall::Replace { backspaces: 2, .. })), "{last:?}");
    }

    #[test]
    fn a_word_taken_back_and_then_typed_by_hand_does_not_count_as_accepted() {
        let mut ctrl = make_controller();
        finished_while_typing(&mut ctrl, "merh");
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 }).unwrap();
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 350 }).unwrap();
        finished_while_typing(&mut ctrl, "aba ");
        ctrl.learn_finished_words();

        assert_eq!(ctrl.style().rejected.len(), 1);
        assert!(ctrl.style().accepted.is_empty(), "{:?}", ctrl.style().accepted);
        assert!(ctrl.style().recorded_words.iter().any(|w| w.2 == "merhaba"));
    }

    #[test]
    fn atomic_one_backspace_undo_for_append_and_replace() {
        // 1. AppendSuffix atomic undo ("merh" + "aba" -> Backspace -> "merh")
        let mut ctrl = make_controller();
        for ch in ['m', 'e', 'r', 'h'] {
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: 100,
            })
            .unwrap();
        }
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 300 })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "merhaba");
        assert!(ctrl.style().accepted.is_empty(), "nothing is learned before the space");

        let undo_out = ctrl
            .handle_action(EditAction::Backspace { timestamp_ms: 350 })
            .unwrap();
        assert!(matches!(undo_out, ActionOutcome::Undone(_)));
        assert_eq!(ctrl.input_state().buffer(), "merh");
        assert_eq!(
            ctrl.platform().injections.last(),
            Some(&InjectionCall::Replace {
                backspaces: 3,
                replacement: String::new(),
                is_electron: false,
            })
        );
        assert_eq!(ctrl.style().rejected.len(), 1);
        assert_eq!(ctrl.style().rejected[0].2, "merhaba");

        // 2. ReplaceCurrentWord (full replace: "cok" -> "çok", Electron pacing enabled)
        let mut ctrl2 = make_controller();
        ctrl2.platform_mut().caret.is_chromium_or_electron = true;
        for ch in ['c', 'o', 'k'] {
            ctrl2
                .handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 500,
                })
                .unwrap();
        }
        // ReplaceCurrentWord must always route to FloatingPill!
        assert_eq!(
            ctrl2.renderer().commands.last().unwrap().mode,
            RenderMode::FloatingPill
        );

        ctrl2
            .handle_action(EditAction::AcceptTab { timestamp_ms: 700 })
            .unwrap();
        assert_eq!(ctrl2.input_state().buffer(), "çok");
        assert_eq!(
            ctrl2.platform().injections[0],
            InjectionCall::Replace {
                backspaces: 3,
                replacement: "çok".into(),
                is_electron: true,
            }
        );

        let undo2 = ctrl2
            .handle_action(EditAction::Backspace { timestamp_ms: 750 })
            .unwrap();
        assert!(matches!(undo2, ActionOutcome::Undone(_)));
        assert_eq!(ctrl2.input_state().buffer(), "cok");
        assert_eq!(
            ctrl2.platform().injections[1],
            InjectionCall::Replace {
                backspaces: 3,
                replacement: "cok".into(),
                is_electron: true,
            }
        );
        assert_eq!(ctrl2.style().rejected.len(), 1);
        assert_eq!(ctrl2.style().rejected[0].2, "çok");

        // 3. ReplaceCurrentWord (minimal-diff consonant softening: "kitap" -> "kitabı")
        let mut ctrl3 = make_controller();
        for ch in ['k', 'i', 't', 'a', 'p'] {
            ctrl3
                .handle_action(EditAction::InsertText {
                    text: ch.to_string(),
                    timestamp_ms: 800,
                })
                .unwrap();
        }
        ctrl3
            .handle_action(EditAction::AcceptTab { timestamp_ms: 1000 })
            .unwrap();
        assert_eq!(ctrl3.input_state().buffer(), "kitabı");
        assert_eq!(
            ctrl3.platform().injections[0],
            InjectionCall::Replace {
                backspaces: 1,
                replacement: "bı".into(),
                is_electron: false,
            }
        );

        ctrl3
            .handle_action(EditAction::Backspace { timestamp_ms: 1050 })
            .unwrap();
        assert_eq!(ctrl3.input_state().buffer(), "kitap");
        assert_eq!(
            ctrl3.platform().injections[1],
            InjectionCall::Replace {
                backspaces: 2,
                replacement: "p".into(),
                is_electron: false,
            }
        );
    }

    #[test]
    fn menu_open_suppression_and_prefix_consumption_stability() {
        let mut ctrl = make_controller();

        // Type "merh" -> suggestion "aba" shown at t=1000 in InlineGhost mode.
        for ch in ['m', 'e', 'r', 'h'] {
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: 1000,
            })
            .unwrap();
        }
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(1000));
        assert_eq!(
            ctrl.renderer().commands.last().unwrap().mode,
            RenderMode::InlineGhost
        );
        let hides_before_prefix = ctrl.renderer().hide_count;

        // Type 'a' at t=1100 -> smooth prefix consumption slices "aba" -> "ba",
        // preserving shown_at=1000 and calling ZERO hide()!
        let consumed = ctrl
            .handle_action(EditAction::InsertText {
                text: "a".into(),
                timestamp_ms: 1100,
            })
            .unwrap();
        assert_eq!(
            consumed,
            ActionOutcome::PrefixConsumed(Suggestion::AppendSuffix {
                suffix: "ba".into(),
                confidence: 0.9,
                source: SuggestionSource::Lexicon,
            })
        );
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(1000));
        assert_eq!(ctrl.renderer().hide_count, hides_before_prefix);

        // At t=1160 (160ms since 1000ms), Tab would normally be ready,
        // EXCEPT now a popup menu opens!
        ctrl.platform_mut().focus.is_menu_open = true;
        let blocked_tab = ctrl
            .handle_action(EditAction::AcceptTab { timestamp_ms: 1160 })
            .unwrap();
        assert_eq!(blocked_tab, ActionOutcome::Suppressed);
        assert!(!ctrl.renderer().visible);
        assert!(!ctrl.is_tab_swallow_armed());
        assert!(ctrl.platform().injections.is_empty());

        // Closing menu restores normal behavior cleanly.
        ctrl.platform_mut().focus.is_menu_open = false;
        let resumed = ctrl
            .handle_action(EditAction::InsertText {
                text: "b".into(),
                timestamp_ms: 1200,
            })
            .unwrap();
        // "merhab" has no stub suggestion -> NoSuggestion, but no longer suppressed.
        assert_eq!(resumed, ActionOutcome::NoSuggestion);
    }

    #[test]
    fn runtime_toggles_and_startup_hwkb_warning() {
        let mut ctrl = make_controller();
        assert!(ctrl.check_startup_warnings().is_none());

        ctrl.platform_mut().hwkb_enabled = true;
        let warning = ctrl
            .check_startup_warnings()
            .expect("should warn when HWKB text prediction is enabled");
        assert!(warning.contains("Donanım klavyesinde"));

        // Deasciifier toggle suppresses "cok" -> "çok" when disabled.
        assert!(ctrl.is_deasciify_enabled());
        assert!(!ctrl.toggle_deasciify());
        for ch in ['c', 'o', 'k'] {
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: 100,
            })
            .unwrap();
        }
        assert!(ctrl.active_suggestion().is_none());

        // Global pause toggle hides overlay and blocks suggestions.
        assert!(ctrl.toggle_paused().unwrap());
        let paused_out = ctrl
            .handle_action(EditAction::InsertText {
                text: "a".into(),
                timestamp_ms: 200,
            })
            .unwrap();
        assert_eq!(paused_out, ActionOutcome::Paused);
        assert!(!ctrl.toggle_paused().unwrap());

        // Per-app override disables notepad.exe.
        ctrl.set_app_enabled("NOTEPAD.EXE", false).unwrap();
        let app_disabled = ctrl
            .handle_action(EditAction::InsertText {
                text: "b".into(),
                timestamp_ms: 300,
            })
            .unwrap();
        assert_eq!(app_disabled, ActionOutcome::Paused);
    }

    #[test]
    fn semantic_merge_outranks_low_confidence_tier1_and_resets_settle_delay_and_caches_shortlist() {
        let (mock_sem, sem_calls) = MockSemanticProvider::new(Duration::from_millis(10));
        let mut ctrl = make_controller().with_semantic_provider(mock_sem);

        // 1. User types "teşekkür" + Space at t=1000.
        // Tier-1 immediately returns low-confidence "ler" (0.35) at t=1000.
        ctrl.handle_action(EditAction::InsertText {
            text: "teşekkür".into(),
            timestamp_ms: 990,
        })
        .unwrap();
        let wb_out = ctrl
            .handle_action(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: 1000,
            })
            .unwrap();
        assert_eq!(
            wb_out,
            ActionOutcome::SuggestionShown(Suggestion::AppendSuffix {
                suffix: "ler".into(),
                confidence: 0.35,
                source: SuggestionSource::Ngram,
            })
        );
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(1000));

        // 2. Wait for the async semantic result ("ederim" at confidence 0.82) to arrive,
        // then tick at t=1060 (bounded poll avoids Windows 15.6ms timer jitter under load).
        for _ in 0..50 {
            ctrl.tick(1060);
            if matches!(
                ctrl.active_suggestion(),
                Some(Suggestion::AppendSuffix {
                    source: SuggestionSource::Semantic,
                    ..
                })
            ) {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        // Kumru outranks Tier-1 ("ederim" 0.82 > "ler" 0.35) AND resets suggestion_shown_at_ms to 1060!
        assert_eq!(
            ctrl.active_suggestion(),
            Some(&Suggestion::AppendSuffix {
                suffix: "ederim".into(),
                confidence: 0.82,
                source: SuggestionSource::Semantic,
            })
        );
        assert_eq!(ctrl.suggestion_shown_at_ms(), Some(1060));
        assert!(!ctrl.is_tab_swallow_armed());
        assert_eq!(sem_calls.load(Ordering::Acquire), 1);

        // 3. Pressing Tab at t=1180 (120ms since 1060, even though 180ms since 1000!) MUST be rejected
        // because the settle delay was reset when the target changed from "ler" to "ederim"!
        let early_tab = ctrl
            .handle_action(EditAction::AcceptTab { timestamp_ms: 1180 })
            .unwrap();
        assert_eq!(early_tab, ActionOutcome::TabDeferredBeforeSettle);

        // 4. Now user types "E" mid-word in the same slot ("teşekkür E"):
        // Cached shortlist filters "ederim" -> "Ederim" -> suffix "derim" with ZERO new LLM calls!
        let mid_out = ctrl
            .handle_action(EditAction::InsertText {
                text: "E".into(),
                timestamp_ms: 1200,
            })
            .unwrap();
        assert_eq!(
            mid_out,
            ActionOutcome::SuggestionShown(Suggestion::AppendSuffix {
                suffix: "derim".into(),
                confidence: 0.82,
                source: SuggestionSource::Semantic,
            })
        );
        assert_eq!(sem_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn typing_pause_100ms_triggers_semantic_query_without_flickering_midword() {
        let (mock_sem, sem_calls) = MockSemanticProvider::new(Duration::from_millis(5));
        let mut ctrl = make_controller().with_semantic_provider(mock_sem);

        // User types "onayınıza su" at t=2000 (no space at the end, Tier-1 has no suggestion).
        ctrl.handle_action(EditAction::InsertText {
            text: "onayınıza".into(),
            timestamp_ms: 1900,
        })
        .unwrap();
        ctrl.handle_action(EditAction::InsertText {
            text: "su".into(),
            timestamp_ms: 2000,
        })
        .unwrap();
        // Wait: "onayımızasu" without space wouldn't match, let's reset and type with space + mid-word "su"
        ctrl.handle_action(EditAction::FocusChanged {
            hwnd: 1001,
            timestamp_ms: 2010,
        })
        .unwrap();
        ctrl.handle_action(EditAction::InsertText {
            text: "onayınıza su".into(),
            timestamp_ms: 3000,
        })
        .unwrap();
        assert!(ctrl.active_suggestion().is_none());
        assert_eq!(sem_calls.load(Ordering::Acquire), 0);

        // Tick at t=3050 (50ms < 100ms pause delay) -> no semantic call yet!
        ctrl.tick(3050);
        assert_eq!(sem_calls.load(Ordering::Acquire), 0);

        // Tick at t=3100 (100ms elapsed) -> triggers semantic query!
        ctrl.tick(3100);
        for _ in 0..50 {
            ctrl.tick(3130);
            if sem_calls.load(Ordering::Acquire) >= 1 && ctrl.active_suggestion().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        assert_eq!(sem_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            ctrl.active_suggestion(),
            Some(&Suggestion::AppendSuffix {
                suffix: "nulur".into(),
                confidence: 0.84,
                source: SuggestionSource::Semantic,
            })
        );
    }

    #[test]
    fn controller_battery_fallback_and_semantic_tray_toggle() {
        let (mock_sem, sem_calls) = MockSemanticProvider::new(Duration::from_millis(5));
        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceBatteryOffline,
        ));
        let mut ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            StubEngine,
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig::default(),
        )
        .with_power_probe(Arc::clone(&power) as Arc<dyn PowerProbe>)
        .with_semantic_provider(mock_sem);

        // 1. In default Auto mode on Battery power -> falls back to Tier-1 only ("ler" at 0.35),
        // making ZERO semantic LLM calls!
        ctrl.handle_action(EditAction::InsertText {
            text: "teşekkür".into(),
            timestamp_ms: 1000,
        })
        .unwrap();
        let wb_battery = ctrl
            .handle_action(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: 1010,
            })
            .unwrap();
        assert_eq!(
            wb_battery,
            ActionOutcome::SuggestionShown(Suggestion::AppendSuffix {
                suffix: "ler".into(),
                confidence: 0.35,
                source: SuggestionSource::Ngram,
            })
        );
        thread::sleep(Duration::from_millis(25));
        ctrl.tick(1040);
        assert_eq!(sem_calls.load(Ordering::Acquire), 0);

        // 2. Plug into AC power -> semantic layer activates automatically in Auto mode!
        power.set_override(PowerOverride::ForceAcOnline);
        ctrl.handle_action(EditAction::FocusChanged {
            hwnd: 1001,
            timestamp_ms: 2000,
        })
        .unwrap();
        ctrl.handle_action(EditAction::InsertText {
            text: "teşekkür".into(),
            timestamp_ms: 2010,
        })
        .unwrap();
        ctrl.handle_action(EditAction::WordBoundary {
            ch: ' ',
            timestamp_ms: 2020,
        })
        .unwrap();
        tick_until_semantic(&mut ctrl, 2060);
        assert_eq!(sem_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            ctrl.active_suggestion(),
            Some(&Suggestion::AppendSuffix {
                suffix: "ederim".into(),
                confidence: 0.82,
                source: SuggestionSource::Semantic,
            })
        );

        // 3. Toggle semantic OFF via tray command -> disables semantic queries even on AC power.
        assert!(!ctrl.toggle_semantic());
        assert_eq!(ctrl.semantic_mode(), SemanticMode::Off);
        assert!(!ctrl.is_semantic_enabled());
    }

    #[test]
    fn the_small_model_steps_in_while_the_large_one_is_off() {
        let test = "the_small_model_steps_in_while_the_large_one_is_off";
        let Some(path) = semantic_llm::test_support::real_model(env!("CARGO_MANIFEST_DIR"), test)
        else {
            return;
        };
        let small = BuiltinProvider::open(&path, semantic_llm::BUILTIN_RULES).unwrap();
        let large = KumruSemanticProvider::with_endpoint(
            "127.0.0.1",
            1,
            semantic_llm::KumruConfig { mode: SemanticMode::Off, ..Default::default() },
        );
        let mut ctrl = make_controller()
            .with_kumru_provider(Arc::new(large))
            .with_builtin_model(Arc::new(small));
        let is_small = |c: &TestController| {
            matches!(c.active_backend().map(Arc::as_ref), Some(SemanticBackend::Builtin(_)))
        };
        assert!(is_small(&ctrl) && ctrl.may_ask_model());
        // What the user switched off still shows as off.
        assert_eq!(ctrl.semantic_mode(), SemanticMode::Off);

        for (text, at) in [("çok", 900), ("teşekkür", 1000)] {
            let action = EditAction::InsertText { text: text.into(), timestamp_ms: at };
            ctrl.handle_action(action).unwrap();
            let action = EditAction::WordBoundary { ch: ' ', timestamp_ms: at + 50 };
            ctrl.handle_action(action).unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.active_backend().unwrap().local_answer(&ctrl.input_state).is_none() {
            assert!(Instant::now() < deadline, "no answer");
            thread::sleep(Duration::from_millis(2));
        }

        // Switched on but not running yet: the small model goes on.
        ctrl.set_semantic_mode(SemanticMode::On);
        assert!(is_small(&ctrl));
    }

    #[test]
    fn gemini_mode_defers_space_to_350ms_pause_instead_of_firing_on_every_space() {
        let (mock_sem, sem_calls) = MockSemanticProvider::new(Duration::from_millis(5));
        let mut ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            StubEngine,
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig {
                semantic_mode: SemanticMode::Gemini,
                semantic_pause_delay_ms: crate::config::DEFAULT_GEMINI_PAUSE_DELAY_MS,
                ..DaemonConfig::default()
            },
        )
        .with_semantic_provider(mock_sem);

        // User types fast across spaces: "teşekkür " at t=1000.
        ctrl.handle_action(EditAction::InsertText {
            text: "teşekkür".into(),
            timestamp_ms: 950,
        })
        .unwrap();
        ctrl.handle_action(EditAction::WordBoundary {
            ch: ' ',
            timestamp_ms: 1000,
        })
        .unwrap();

        // Gemini mode must NOT fire immediately on space!
        thread::sleep(Duration::from_millis(20));
        ctrl.tick(1200); // 200 ms < 350 ms
        assert_eq!(sem_calls.load(Ordering::Acquire), 0);

        // Once the user pauses for 350 ms (t=1350), ONE clean Gemini request fires!
        ctrl.tick(1350);
        tick_until_semantic(&mut ctrl, 1380);
        assert_eq!(sem_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            ctrl.active_suggestion(),
            Some(&Suggestion::AppendSuffix {
                suffix: "ederim".into(),
                confidence: 0.82,
                source: SuggestionSource::Semantic,
            })
        );
    }

    #[test]
    fn tier15_memory_respects_privacy_gates_forget_and_reset() {
        let builtin = tiny_model();
        let mut ctrl = make_controller().with_builtin_model(Arc::clone(&builtin));

        let type_word = |c: &mut TestController, word: &str, t: u64| {
            c.handle_action(EditAction::InsertText {
                text: word.into(),
                timestamp_ms: t,
            })
            .unwrap();
            c.handle_action(EditAction::WordBoundary {
                ch: ' ',
                timestamp_ms: t + 20,
            })
            .unwrap();
            c.learn_finished_words();
        };

        // 1. Password field: nothing learned
        ctrl.platform_mut().focus.is_password = true;
        type_word(&mut ctrl, "GizliParola", 100);
        assert_eq!(builtin.memory_snapshot().session_count, 0);
        ctrl.platform_mut().focus.is_password = false;

        // 2. Denylisted app: nothing learned
        ctrl.platform_mut().focus.is_denylisted = true;
        type_word(&mut ctrl, "KasaSifresi", 200);
        assert_eq!(builtin.memory_snapshot().session_count, 0);
        ctrl.platform_mut().focus.is_denylisted = false;

        // 3. Disabled app: nothing learned
        let proc_name = ctrl.platform_mut().focus.process_name.clone();
        ctrl.set_app_enabled(&proc_name, false).unwrap();
        type_word(&mut ctrl, "KapaliUygulama", 300);
        assert_eq!(builtin.memory_snapshot().session_count, 0);
        ctrl.set_app_enabled(&proc_name, true).unwrap();

        // 4. Paused daemon: nothing learned
        ctrl.set_paused(true).unwrap();
        type_word(&mut ctrl, "Duraklatilmis", 400);
        assert_eq!(builtin.memory_snapshot().session_count, 0);
        ctrl.set_paused(false).unwrap();

        // Simulate switching back into a normal verified editable field (clears fail-closed desync).
        ctrl.handle_action(EditAction::FocusChanged { hwnd: 0x2000, timestamp_ms: 450 })
            .unwrap();
        ctrl.platform_mut().focus.hwnd = 0x2000;

        // 5. Normal word enters memory; forget_word clears it
        type_word(&mut ctrl, "PoyrazAPI", 600);
        assert_eq!(builtin.memory_snapshot().session_count, 1);
        assert!(ctrl.forget_word("PoyrazAPI"));
        assert_eq!(builtin.memory_snapshot().session_count, 0);

        // 6. reset_style_profile clears Tier-1.5 memory as well
        builtin.pin_word("VadiDB", AppCategory::Tech).unwrap();
        assert_eq!(builtin.memory_snapshot().promoted_count, 1);
        ctrl.reset_style_profile().unwrap();
        assert_eq!(builtin.memory_snapshot().promoted_count, 0);
    }

    type LearningController =
        DaemonController<MockPlatform, StubEngine, style_profile::LocalStyleProfile, MockRenderer>;

    /// A model that is always at hand, for what does not depend on its predictions.
    fn tiny_model() -> Arc<BuiltinProvider> {
        let path = semantic_llm::test_support::tiny_model();
        Arc::new(BuiltinProvider::open(&path, semantic_llm::BUILTIN_RULES).unwrap())
    }

    /// A controller with the real stores and the tiny model.
    fn learning_controller() -> (LearningController, Arc<BuiltinProvider>) {
        let model = tiny_model();
        let ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            StubEngine,
            style_profile::LocalStyleProfile::in_memory().unwrap(),
            MockRenderer::default(),
            DaemonConfig::default(),
        )
        .with_builtin_model(Arc::clone(&model));
        (ctrl, model)
    }

    /// Types `text` and goes on with something else, so that its last word is learned as well.
    fn press(ctrl: &mut LearningController, text: &str) {
        press_keys(ctrl, text);
        ctrl.learn_finished_words();
    }

    /// Sends the keys of `text`, the way the keyboard hook splits them.
    fn press_keys(ctrl: &mut LearningController, text: &str) {
        for ch in text.chars() {
            let action = if ch.is_alphanumeric() || core_types::is_apostrophe(ch) {
                EditAction::InsertText { text: ch.into(), timestamp_ms: 10 }
            } else {
                EditAction::WordBoundary { ch, timestamp_ms: 10 }
            };
            ctrl.handle_action(action).unwrap();
        }
    }

    /// Everything both stores hold: words, the words before them, pairs, triples, hash counts.
    fn stored(ctrl: &LearningController, model: &BuiltinProvider) -> String {
        let snapshot = model.memory_snapshot();
        let bytes = model.export_memory_bytes().unwrap();
        format!(
            "{} {:?} {} {:?}",
            ctrl.style().export_json().unwrap(),
            (snapshot.promoted, snapshot.session),
            String::from_utf8_lossy(&bytes),
            ctrl.style().staging_counts(),
        )
        .to_lowercase()
    }

    #[test]
    fn no_part_of_an_address_or_a_password_reaches_any_store() {
        let (mut ctrl, model) = learning_controller();
        let untouched = stored(&ctrl, &model);
        for secret in [
            "ayseyilmazoglu84@gmail.com",
            "ayseyilmazoglu84@gmail.com,",
            "Zumrut#Kale2026!",
            "(Zumrut#Kale2026!)",
            "gizliportal.com",
            "şifrem:zumrut2026",
            "Kerem.Zumrut@kale.com.tr.",
        ] {
            for _ in 0..4 {
                for end in [" ", "\n", "\t"] {
                    press(&mut ctrl, &format!("{secret}{end}"));
                }
                assert_eq!(ctrl.style().staging_counts(), (0, 0, 0), "{secret}");
                assert_eq!(ctrl.style().promoted_counts(), (0, 0, 0), "{secret}");
                assert_eq!(model.memory_snapshot().session_count, 0, "{secret}");
            }
            assert_eq!(stored(&ctrl, &model), untouched, "{secret}");
        }
    }

    #[test]
    fn words_after_a_secret_do_not_remember_it() {
        let (mut ctrl, model) = learning_controller();
        for _ in 0..4 {
            press(&mut ctrl, "bana ayseyilmazoglu84@gmail.com yazarsın poyrazla ");
            ctrl.start_new_session();
        }
        let stored = stored(&ctrl, &model);
        assert!(stored.contains("poyrazla") && stored.contains("yazarsın"));
        for part in ["ayseyilmazoglu", "gmail", "com"] {
            assert!(!stored.contains(part), "{part} in {stored}");
        }
    }

    #[test]
    fn what_was_not_finished_or_not_read_is_not_learned() {
        let (mut ctrl, model) = learning_controller();
        press(&mut ctrl, "poyraz");
        assert_eq!(ctrl.style().staging_counts().0, 0, "nothing before the space");

        // The focus changes, the mouse or an arrow moves the caret.
        ctrl.handle_action(EditAction::FocusChanged { hwnd: 1001, timestamp_ms: 20 }).unwrap();
        press(&mut ctrl, " ");
        press(&mut ctrl, "ayseyilmaz");
        ctrl.handle_action(EditAction::NavigationOrMouseDesync { timestamp_ms: 30 }).unwrap();
        press(&mut ctrl, ".kale ");
        assert_eq!(ctrl.style().staging_counts(), (0, 0, 0));

        // A part of the word goes unread while the app is paused or a menu is open.
        press(&mut ctrl, "ayseyilmaz");
        ctrl.set_paused(true).unwrap();
        press(&mut ctrl, "@gmail");
        ctrl.set_paused(false).unwrap();
        press(&mut ctrl, "com ");
        press(&mut ctrl, "ayseyilmaz");
        ctrl.platform_mut().focus.is_menu_open = true;
        press(&mut ctrl, "@gmail");
        ctrl.platform_mut().focus.is_menu_open = false;
        press(&mut ctrl, "com ");
        assert_eq!(ctrl.style().staging_counts(), (0, 0, 0));
        assert_eq!(model.memory_snapshot().session_count, 0);

        // The first word behind the unread part is left out as well.
        press(&mut ctrl, "dün geldim, (yarın) poyraz\n");
        assert!(!ctrl.style().is_staged_word(AppCategory::General, "dün"));
        for word in ["geldim", "yarın", "poyraz"] {
            assert!(ctrl.style().is_staged_word(AppCategory::General, word), "{word}");
        }
        assert_eq!(ctrl.style().staging_counts(), (3, 2, 1));
    }

    #[test]
    fn an_accepted_word_goes_through_the_same_gate() {
        let (mut ctrl, model) = learning_controller();
        let accept = |ctrl: &mut LearningController| {
            let out = ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 900 }).unwrap();
            assert!(matches!(out, ActionOutcome::Accepted(_)), "{out:?}");
        };
        press(&mut ctrl, "merh");
        accept(&mut ctrl);
        assert_eq!(ctrl.style().staging_counts(), (0, 0, 0), "not before the space");
        press(&mut ctrl, "@ornek.com ");
        assert_eq!(ctrl.style().staging_counts(), (0, 0, 0));
        assert_eq!(model.memory_snapshot().session_count, 0);

        press(&mut ctrl, "merh");
        accept(&mut ctrl);
        press(&mut ctrl, ", ");
        assert!(ctrl.style().is_staged_word(AppCategory::General, "merhaba"));
    }

    /// Only counts how often its session memory is cleared.
    #[derive(Default)]
    struct ForgetfulEngine(AtomicUsize);

    impl SuggestionEngine for ForgetfulEngine {
        fn suggest(&self, _: &InputState, _: AppCategory, _: bool) -> Option<Suggestion> {
            None
        }
        fn suggest_candidates(
            &self,
            _: &InputState,
            _: AppCategory,
            _: bool,
            _: usize,
        ) -> Vec<Suggestion> {
            Vec::new()
        }
        fn clear_session_cache(&self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn forgetting_and_resetting_clear_the_session_memory_of_the_light_engine() {
        let mut ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            ForgetfulEngine::default(),
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig::default(),
        );
        ctrl.forget_word("zorbukale");
        assert_eq!(ctrl.engine().0.load(Ordering::Acquire), 1);
        ctrl.reset_style_profile().unwrap();
        assert_eq!(ctrl.engine().0.load(Ordering::Acquire), 2);
    }

    #[test]
    fn every_spelling_of_the_apostrophe_is_the_same_word() {
        let (mut ctrl, model) = learning_controller();
        for typed in ["Kerem'in", "Kerem\u{2019}in", "'Kerem'in", "\u{2018}Kerem\u{2019}in\u{2019}"] {
            for forgotten in ["Kerem'in", "kerem\u{2019}in", "'kerem'in", "Kerem'in'"] {
                ctrl.style.record_word(AppCategory::General, &[], typed);
                model.record_word("", None, typed, AppCategory::General);
                let before = model.memory_snapshot();
                assert_eq!(before.session[0].word, "Kerem'in", "{typed}");
                assert!(ctrl.forget_word(forgotten));
                assert_eq!(ctrl.style().staging_counts().0, 0, "{typed} / {forgotten}");
                assert_eq!(model.memory_snapshot().session_count, 0, "{typed} / {forgotten}");
            }
        }
    }

    #[test]
    fn no_part_of_a_password_or_an_address_reaches_the_style_profile() {
        let mut ctrl = make_controller();
        finished_while_typing(&mut ctrl, "Zumrut2026! ayse.yilmaz@ornek.com zumrut#2026\n");
        finished_while_typing(&mut ctrl, "şifrem:ZumrutKale ");
        assert_eq!(ctrl.style().recorded_words, []);

        // Nor as the word before another one, typed or accepted.
        finished_while_typing(&mut ctrl, "bana ayse@ornek.com yaz merh");
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 900 }).unwrap();
        let words = |list: &[(AppCategory, Vec<String>, String)]| -> Vec<(String, String)> {
            list.iter().map(|(_, prev, word)| (prev.join(" "), word.clone())).collect()
        };
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(words(&ctrl.style().recorded_words), [pair("", "bana"), pair("", "yaz")]);
        finished_while_typing(&mut ctrl, " ");
        assert_eq!(words(&ctrl.style().accepted), [pair("yaz", "merhaba")]);

        // Everyday marks do not stop learning.
        let mut ctrl = make_controller();
        finished_while_typing(&mut ctrl, "dün geldim, (yarın) evet/hayır ");
        let learned: Vec<_> = ctrl.style().recorded_words.iter().map(|w| w.2.as_str()).collect();
        assert_eq!(learned, ["dün", "geldim", "yarın", "evet", "hayır"]);
    }

    #[test]
    fn a_failed_style_reset_still_clears_the_word_memory() {
        let model = tiny_model();
        let mut ctrl = make_controller().with_builtin_model(Arc::clone(&model));
        model.pin_word("VadiDB", AppCategory::General).unwrap();
        ctrl.style.fail_reset = true;
        assert!(ctrl.reset_style_profile().is_err());
        assert_eq!(model.memory_snapshot().promoted_count, 0);
    }

    #[test]
    fn a_password_typed_behind_unread_text_is_not_learned() {
        let click = EditAction::NavigationOrMouseDesync { timestamp_ms: 10 };
        let learned = |ctrl: &TestController| -> Vec<String> {
            ctrl.style().recorded_words.iter().map(|w| w.2.clone()).collect()
        };
        // "şifrem" stands in the box and is not seen; the click is right behind it.
        let mut ctrl = make_controller();
        ctrl.handle_action(click.clone()).unwrap();
        finished_while_typing(&mut ctrl, " zumrut2026 oldu bugün ");
        assert_eq!(learned(&ctrl), ["oldu", "bugün"]);

        // A long text that no longer fits the buffer, and an empty box, lose nothing.
        let mut ctrl = make_controller();
        let long = "dün akşam eve geldim ".repeat(60);
        finished_while_typing(&mut ctrl, &long);
        assert_eq!(learned(&ctrl).len(), 240);
        assert!(ctrl.style().recorded_words[3..].iter().all(|(_, prev, _)| prev.len() == 3));
        ctrl.handle_action(EditAction::FocusChanged { hwnd: 1001, timestamp_ms: 20 }).unwrap();
        finished_while_typing(&mut ctrl, "win32 ");
        assert_eq!(learned(&ctrl).len(), 241);
    }

    /// A click behind "şifrem: " and a word the application says starts there, as the platform hands
    /// it over, with the real engine and the real style profile.
    #[test]
    fn a_password_typed_after_a_click_behind_its_name_is_kept_nowhere() {
        let dir = tempfile::tempdir().unwrap();
        model_format::ModelBundleWriter::new().write_to_dir(dir.path()).unwrap();
        // Returns the sentences the main loop would remember, whether the style profile holds the
        // first word, and what is offered for its first letters later in the session.
        let write = |behind_text: bool, word: &str, rest: &str| {
            let mut ctrl = DaemonController::new(
                MockPlatform::new_verified(),
                nlp_engine::TurkishNlpEngine::open(dir.path()).unwrap(),
                style_profile::LocalStyleProfile::in_memory().unwrap(),
                MockRenderer::default(),
                DaemonConfig::default(),
            );
            let mut sentences = Vec::new();
            for _ in 0..3 {
                let (first, others) = word.split_at(1);
                let (second, others) = others.split_at(1);
                let start = [
                    EditAction::NavigationOrMouseDesync { timestamp_ms: 10 },
                    EditAction::InsertText { text: first.into(), timestamp_ms: 10 },
                    EditAction::CaretAtWordStart { behind_text, timestamp_ms: 10 },
                    EditAction::InsertText { text: format!("{first}{second}"), timestamp_ms: 10 },
                ];
                // The session counts a word again only after others.
                let keys = others.chars().chain(rest.chars()).chain("bugün geldim ".chars()).map(|ch| match ch {
                    ch if ch.is_alphanumeric() => {
                        EditAction::InsertText { text: ch.into(), timestamp_ms: 10 }
                    }
                    ch => EditAction::WordBoundary { ch, timestamp_ms: 10 },
                });
                for action in start.into_iter().chain(keys) {
                    sentences.extend(ctrl.finished_sentence(&action).map(|(_, s)| s));
                    ctrl.handle_action(action).unwrap();
                }
            }
            let app = ctrl.focus_state().app_category;
            let learned = ctrl.style().is_staged_word(app, word);
            let asked = InputState::from_text(&format!("sonra {}", &word[..4]));
            let offered = ctrl.engine.word_ends_top_k(&asked, app, true, None, 5);
            (sentences, learned, !offered.is_empty())
        };

        for word in ["zumrut2026", "zumrutkale"] {
            for rest in [" ", "\n", " oldu bunu kimseye söyleme lütfen. ", " oldu bunu kimseye söyleme\n"] {
                let (sentences, learned, offered) = write(true, word, rest);
                assert_eq!(sentences, [""; 0], "{word}{rest:?}");
                assert!(!learned, "style profile: {word}{rest:?}");
                assert!(!offered, "session: {word}{rest:?}");
            }
        }

        // In an empty box nothing stands in front, and the same way of asking finds the word.
        let (sentences, learned, offered) = write(false, "zumrutkale", " oldu.\n");
        assert_eq!(sentences[0], "zumrutkale oldu.");
        assert_eq!((learned, offered), (true, true));
    }

    #[test]
    fn a_turned_down_root_is_not_offered_again_from_its_inflections() {
        let (mut ctrl, _) = learning_controller();
        let state = InputState::from_text("yeni öğretm");
        let app = AppCategory::General;
        assert!(ctrl.may_offer_root(&state, app, "öğretmen"));

        let prev = state.previous_words_in_sentence_lower(3);
        ctrl.style.record_rejected(app, &prev, "öğretmen");
        ctrl.style.record_rejected(app, &prev, "öğretmen");
        assert!(!ctrl.may_offer_root(&state, app, "öğretmen"));
    }

    #[test]
    fn nothing_typed_before_the_user_agrees_is_remembered_then_or_later() {
        let mut ctrl = make_controller();
        ctrl.set_remembering(false).unwrap();
        // Learned, accepted, taken back and turned down; suggestions are there all along.
        assert_eq!(finished_while_typing(&mut ctrl, "Dün akşam eve geldim. Bugün gid"), [""; 0]);
        assert!(ctrl.active_suggestion().is_some());
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 900 }).unwrap();
        assert_eq!(ctrl.platform().injections.len(), 1);
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 950 }).unwrap();
        finished_while_typing(&mut ctrl, " merh");
        ctrl.handle_action(EditAction::DismissEscape { timestamp_ms: 960 }).unwrap();
        finished_while_typing(&mut ctrl, " yarın merh");
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 1900 }).unwrap();
        let kept = |ctrl: &TestController| {
            let style = ctrl.style();
            style.recorded_words.len() + style.accepted.len() + style.rejected.len()
        };
        assert_eq!(kept(&ctrl), 0);

        // The word and the sentence begun before stay out, also when they end afterwards.
        ctrl.set_remembering(true).unwrap();
        ctrl.handle_action(EditAction::Backspace { timestamp_ms: 1950 }).unwrap();
        assert_eq!(finished_while_typing(&mut ctrl, "lar geldi bunu gördüm."), [""; 0]);
        assert_eq!(finished_while_typing(&mut ctrl, " Yarın görüşürüz.\n"), ["Yarın görüşürüz."]);
        assert!(ctrl.style().rejected.is_empty());
        ctrl.learn_finished_words();
        let learned: Vec<_> = ctrl.style().recorded_words.iter().map(|w| w.2.as_str()).collect();
        assert_eq!(learned, ["bunu", "gördüm", "Yarın", "görüşürüz"]);
        // Agreeing again changes nothing, and it can be switched off again.
        ctrl.set_remembering(true).unwrap();
        assert_eq!(finished_while_typing(&mut ctrl, "Tamam olur.\n"), ["Tamam olur."]);
        ctrl.set_remembering(false).unwrap();
        let before = kept(&ctrl);
        assert_eq!(finished_while_typing(&mut ctrl, "Bunu unut.\n"), [""; 0]);
        assert_eq!(kept(&ctrl), before);
    }

    #[test]
    fn the_word_memory_waits_for_the_users_consent_as_well() {
        let (mut ctrl, model) = learning_controller();
        ctrl.set_remembering(false).unwrap();
        // Typed, accepted, turned down and taken back.
        for keys in ["zorbukale zorbukale zorbukale ", "merh⇥ ", "teş⇥⌫", "zorbu", "⇄"] {
            play(&mut ctrl, keys);
        }
        ctrl.handle_action(EditAction::DismissEscape { timestamp_ms: 900 }).unwrap();
        ctrl.start_new_session();
        let memory = model.memory_snapshot();
        assert_eq!((memory.promoted_count, memory.session_count), (0, 0), "before the user agreed");
        assert_eq!(ctrl.style().staging_counts(), (0, 0, 0));

        // The word begun before is not learned when it ends afterwards, the ones after it are.
        play(&mut ctrl, "zorbu");
        ctrl.set_remembering(true).unwrap();
        play(&mut ctrl, "kale ilkkelime ikincikelime x");
        let words = stored(&ctrl, &model);
        assert!(!words.contains("kale") && !words.contains("ilkkelime"), "{words}");
        assert!(words.contains("ikincikelime"), "{words}");

        // Switched off again, a word that was only waiting for the next key is dropped.
        play(&mut ctrl, "⇄sonkelime ");
        ctrl.set_remembering(false).unwrap();
        play(&mut ctrl, "ardından gelen ");
        ctrl.learn_finished_words();
        assert!(!stored(&ctrl, &model).contains("sonkelime"));
    }

    #[test]
    fn a_password_named_before_a_click_or_in_another_window_is_not_learned() {
        let secret = ["zorbukale"];
        // Behind its name, behind a click after it, in the next window, and back in the first one.
        for keys in ["şifrem zorbukale77 ", "şifrem: ☝ zorbukale ", "şifrem: ⇄zorbukale "] {
            assert_eq!(left_after(keys, &secret), [""; 0], "{keys}");
        }
        // The application says that a word starts behind text nobody has read.
        let (mut ctrl, model) = learning_controller();
        for behind_text in [true, false] {
            ctrl.handle_action(EditAction::CaretAtWordStart { behind_text, timestamp_ms: 10 }).unwrap();
            play(&mut ctrl, "zorbukale oldu ☝");
            assert_eq!(stored(&ctrl, &model).contains("zorbukale"), !behind_text);
        }
    }

    #[test]
    fn a_part_with_a_mark_is_not_finished_by_accepting_a_word_in_it() {
        for (typed, finished) in [("dün teş", "dün teşekkür "), ("dün kiraz.teş", "dün ")] {
            let mut ctrl = make_controller();
            finished_while_typing(&mut ctrl, typed);
            ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: 900 }).unwrap();
            assert_eq!(ctrl.chain_state.as_ref().unwrap().finished_text(), finished);
        }
    }

    /// Like [`press_keys`], with signs for the other keys: `⌫`, `⌦` for Ctrl+Backspace, `⇥` to accept,
    /// `☝` for a click and `⇄` for another window.
    fn play(ctrl: &mut LearningController, keys: &str) {
        for key in keys.chars() {
            let action = match key {
                '⌫' => EditAction::Backspace { timestamp_ms: 900 },
                '⌦' => EditAction::CtrlBackspace { timestamp_ms: 900 },
                '⇥' => EditAction::AcceptTab { timestamp_ms: 900 },
                '☝' => EditAction::NavigationOrMouseDesync { timestamp_ms: 900 },
                '⇄' => {
                    ctrl.platform_mut().focus.hwnd += 1;
                    let hwnd = ctrl.platform().focus.hwnd;
                    EditAction::FocusChanged { hwnd, timestamp_ms: 900 }
                }
                _ => {
                    press_keys(ctrl, key.encode_utf8(&mut [0; 4]));
                    continue;
                }
            };
            ctrl.handle_action(action).unwrap();
        }
    }

    /// Which words both stores hold in any form after `keys` was played in three sessions.
    fn left_after(keys: &str, words: &[&str]) -> Vec<String> {
        let (mut ctrl, model) = learning_controller();
        for _ in 0..3 {
            play(&mut ctrl, keys);
            play(&mut ctrl, "⇄");
            ctrl.start_new_session();
        }
        let memory = model.memory_snapshot();
        let mut left = Vec::new();
        for word in words {
            let app = AppCategory::General;
            if ctrl.style().is_persisted_word(app, word) || ctrl.style().is_staged_word(app, word) {
                left.push(format!("stil:{word}"));
            }
            if memory.promoted.iter().chain(&memory.session).any(|w| w.lower == *word) {
                left.push(format!("hafıza:{word}"));
            }
        }
        left
    }

    #[test]
    fn what_is_taken_back_at_once_is_not_learned() {
        let cases = [
            ("merh⇥⌫⌦", "merhaba"),
            ("teş⇥⇥⌫⌫", "ler"),
            ("hatlı ⌫⌦", "hatlı"),
            ("hatlı. ⌫⌫⌦", "hatlı"),
            ("(hatlı) ⌫⌦⌦⌦", "hatlı"),
            ("hatlı ⌦", "hatlı"),
            ("yine/hatlı ⌫⌦", "hatlı"),
            ("ayseyilmaz ⌫@gmail.com ", "ayseyilmaz"),
            ("dün ayseyilmaz ⌫@gmail.com ", "ayseyilmaz"),
        ];
        let kept: Vec<_> = cases
            .iter()
            .map(|(keys, word)| (keys, left_after(keys, &[word])))
            .filter(|(_, left)| !left.is_empty())
            .collect();
        assert!(kept.is_empty(), "{kept:#?}");
    }

    #[test]
    fn only_a_deletion_right_after_the_word_takes_it_back() {
        // After a click, in another window, or once writing has gone on, it deletes something else.
        for keys in ["zorbukale ☝⌫", "zorbukale ⇄⌫", "zorbukale v⌫", "zorbukale \n", "zorbukale ⌫ "] {
            let left = left_after(keys, &["zorbukale"]);
            assert_eq!(left, ["stil:zorbukale", "hafıza:zorbukale"], "{keys}");
        }
        // Written once, then twice deleted at once: one session, not three.
        let (mut ctrl, model) = learning_controller();
        for keys in ["zorbukale ⇄", "zorbukale ⌫⌦⇄", "zorbukale ⌫⌦⇄"] {
            play(&mut ctrl, keys);
            ctrl.start_new_session();
        }
        assert!(!ctrl.style().is_persisted_word(AppCategory::General, "zorbukale"));
        let seen = model.memory_snapshot();
        assert_eq!((seen.promoted_count, seen.session[0].sessions_seen), (0, 1));

        // Pausing, as at the end of the app, loses nothing.
        let (mut ctrl, model) = learning_controller();
        play(&mut ctrl, "zorbukale ");
        ctrl.set_paused(true).unwrap();
        assert!(ctrl.style().is_staged_word(AppCategory::General, "zorbukale"));
        assert_eq!(model.memory_snapshot().session_count, 1);
    }

    struct RootChainEngine;

    impl SuggestionEngine for RootChainEngine {
        fn suggest(
            &self,
            state: &InputState,
            app: AppCategory,
            deasciify_enabled: bool,
        ) -> Option<Suggestion> {
            self.suggest_candidates(state, app, deasciify_enabled, 1)
                .into_iter()
                .next()
        }

        fn suggest_candidates(
            &self,
            state: &InputState,
            _app: AppCategory,
            _deasciify_enabled: bool,
            _limit: usize,
        ) -> Vec<Suggestion> {
            if state.is_at_word_boundary() {
                if state.buffer() == "öğrenci " {
                    return vec![Suggestion::AppendSuffix {
                        suffix: "geldi".into(),
                        confidence: 0.72,
                        source: SuggestionSource::Ngram,
                    }];
                }
                if state.buffer() == "Ankara " {
                    return vec![Suggestion::AppendSuffix {
                        suffix: "çok".into(),
                        confidence: 0.72,
                        source: SuggestionSource::Ngram,
                    }];
                }
                return Vec::new();
            }
            match state.current_word() {
                "öğren" => vec![Suggestion::AppendSuffix {
                    suffix: "ci".into(),
                    confidence: 0.76,
                    source: SuggestionSource::Lexicon,
                }],
                "öğrencin" => vec![Suggestion::AppendSuffix {
                    suffix: "in".into(),
                    confidence: 0.68,
                    source: SuggestionSource::Lexicon,
                }],
                "Anka" => vec![Suggestion::AppendSuffix {
                    suffix: "ra".into(),
                    confidence: 0.80,
                    source: SuggestionSource::Lexicon,
                }],
                "Ankara'" => vec![Suggestion::AppendSuffix {
                    suffix: "da".into(),
                    confidence: 0.78,
                    source: SuggestionSource::Morphology,
                }],
                _ => Vec::new(),
            }
        }
    }

    #[test]
    fn accepting_root_suggestion_lets_user_append_turkish_suffix_cleanly() {
        let mut ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            RootChainEngine,
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig {
                chain_suggestions: true,
                ..DaemonConfig::default()
            },
        );

        let mut ts = 100u64;
        for ch in "öğren".chars() {
            ts += 40;
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: ts,
            })
            .unwrap();
        }
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some("ci")
        );

        // User accepts root "öğrenci"; chain offers next word " geldi" with a virtual space,
        // while the real buffer stays "öğrenci" without any trailing space.
        ts += 200;
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: ts })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "öğrenci");
        assert!(ctrl.chain_state.is_some());
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some(" geldi")
        );

        // User types Turkish suffix "nin" directly onto the accepted root instead of pressing Space.
        ts += 50;
        ctrl.handle_action(EditAction::InsertText {
            text: "n".into(),
            timestamp_ms: ts,
        })
        .unwrap();
        assert!(ctrl.chain_state.is_none());
        assert_eq!(ctrl.input_state().buffer(), "öğrencin");
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some("in")
        );

        for ch in ['i', 'n'] {
            ts += 50;
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: ts,
            })
            .unwrap();
        }
        assert_eq!(ctrl.input_state().buffer(), "öğrencinin");
        assert!(
            ctrl.platform()
                .injections
                .iter()
                .all(|inj| !matches!(inj, InjectionCall::Append(s) if s.contains(' '))),
            "no stray space may be injected when continuing a root with a suffix: {:?}",
            ctrl.platform().injections
        );
    }

    #[test]
    fn accepting_root_suggestion_lets_user_type_apostrophe_suffix_cleanly() {
        let mut ctrl = DaemonController::new(
            MockPlatform::new_verified(),
            RootChainEngine,
            MockStyleStore::default(),
            MockRenderer::default(),
            DaemonConfig {
                chain_suggestions: true,
                ..DaemonConfig::default()
            },
        );

        let mut ts = 100u64;
        for ch in "Anka".chars() {
            ts += 40;
            ctrl.handle_action(EditAction::InsertText {
                text: ch.to_string(),
                timestamp_ms: ts,
            })
            .unwrap();
        }
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some("ra")
        );

        // Accept bare proper noun root "Ankara" -> chain suggests " çok".
        ts += 200;
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: ts })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "Ankara");
        assert!(ctrl.chain_state.is_some());
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some(" çok")
        );

        // Typing apostrophe cancels the chain, does NOT split the word, and triggers morphology.
        ts += 50;
        ctrl.handle_action(EditAction::InsertText {
            text: "'".into(),
            timestamp_ms: ts,
        })
        .unwrap();
        assert!(ctrl.chain_state.is_none());
        assert_eq!(ctrl.input_state().buffer(), "Ankara'");
        assert_eq!(ctrl.input_state().current_word(), "Ankara'");
        assert_eq!(
            ctrl.active_suggestion().map(Suggestion::display_text),
            Some("da")
        );

        // Accepting the apostrophe suffix completes "Ankara'da" with zero stray spaces.
        ts += 200;
        ctrl.handle_action(EditAction::AcceptTab { timestamp_ms: ts })
            .unwrap();
        assert_eq!(ctrl.input_state().buffer(), "Ankara'da");
        assert_eq!(
            ctrl.platform().injections,
            vec![
                InjectionCall::Append("ra".into()),
                InjectionCall::Append("da".into()),
            ]
        );
    }
}
