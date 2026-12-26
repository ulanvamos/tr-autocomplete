//! Phase-2 semantic autocomplete layer supporting both:
//! - Local out-of-process Kumru-2B (`llama-server.exe`) via [`KumruSemanticProvider`]
//! - Cloud Gemini Interactions v1 REST API via [`CloudSemanticProvider`]
//!
//! Both providers expose the same non-blocking worker-thread async API and are unified behind
//! [`SemanticBackend`] so `DaemonController` works seamlessly with either backend.

mod child_guard;
pub mod client;
pub mod answer;
pub mod builtin;
pub mod embedding;
pub mod cloud;
pub mod gemini;
pub mod gguf;
pub mod power;
pub mod provider;
pub mod server;

use std::sync::Arc;

use core_types::{AppCategory, InputState, SemanticFuture, SemanticProvider, Suggestion};

pub use answer::{
    AnswerSilenceReason, LocalAnswer, SemanticRules, SpaceStyle, WordGuess, NEXT_WORD_GRAMMAR,
};
pub use client::{
    build_prompt_context, CompletionRequest, CompletionResponse, LlamaHttpClient, PromptContext,
    SemanticCandidate, TokenLogprobItem, TokenProbItem, TokenProbabilityEntry,
    DEFAULT_PROMPT_WINDOW_WORDS,
};
pub use builtin::{BuiltinProvider, BUILTIN_RULES};
pub use tier15_lm::{MemoryConfig, WordMemorySnapshot, WordMemorySummaryItem};
#[doc(hidden)]
pub use tier15_lm::test_support;
pub use gguf::space_style;
pub use embedding::{
    cosine_similarity, delete_vector_cache, l2_normalize, parse_embedding_response,
    prune_vector_cache, resolve_default_embedding_model_path,
    EmbeddingServerConfig, LlamaEmbeddingClient, RagDocument, RagMatch, RagStatusSnapshot,
    TurkishRagEngine, DEFAULT_BILGE_MINI_IQ4_MODEL_PATH, DEFAULT_BILGE_MINI_Q4_MODEL_PATH,
    DEFAULT_EMBEDDING_MODEL_PATH, DEFAULT_RAG_MIN_SIMILARITY, DEFAULT_RAG_QUERY_TIMEOUT_MS,
};
pub use cloud::{cloud_service, CloudApi, CloudService, CLOUD_SERVICES, CUSTOM_SERVICE_ID};
pub use gemini::{
    build_gemini_input, extract_gemini_candidates, extract_gemini_response_text,
    sanitize_gemini_completion, CloudConfig, GeminiGenerationConfig, GeminiInteractionRequest,
    CloudSemanticProvider, DEFAULT_GEMINI_BASE_URL, DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS, DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT_MS,
    GEMINI_SYSTEM_INSTRUCTION,
};
pub use power::{
    query_os_ac_power, PowerOverride, PowerProbe, SemanticMode, SystemPowerProbe,
};
pub use provider::{
    KumruConfig, KumruSemanticProvider, NoteSearch, SemanticPredictionResult, DEFAULT_BATTERY_HARD_TIMEOUT_MS,
    DEFAULT_HARD_TIMEOUT_MS, DEFAULT_N_PREDICT, DEFAULT_N_PROBS, GPU_N_PREDICT,
};
pub use server::{
    allocate_free_local_port, resolve_default_kumru_model_path, LlamaServerConfig,
    LlamaServerProcess, CREATE_NO_WINDOW_FLAG, DEFAULT_BILGE_MINI_5B_IQ3_MODEL_PATH,
    DEFAULT_BILGE_MINI_5B_IQ4_MODEL_PATH, DEFAULT_BILGE_MINI_5B_Q4_MODEL_PATH,
    DEFAULT_KUMRU_MINI_MODEL_PATH, DEFAULT_KUMRU_MODEL_PATH, DEFAULT_KUMRU_WSP_V3_MODEL_PATH,
    DEFAULT_LLAMA_SERVER_PATH,
};

/// Unified Phase-2 semantic autocomplete backend wrapping either local [`KumruSemanticProvider`]
/// or cloud [`CloudSemanticProvider`].
#[derive(Clone)]
pub enum SemanticBackend {
    Kumru(Arc<KumruSemanticProvider>),
    Cloud(Arc<CloudSemanticProvider>),
    /// The small model inside the app.
    Builtin(Arc<BuiltinProvider>),
}

impl SemanticBackend {
    /// Turkish display label identifying the active semantic backend (`"Kumru"` or `"Gemini"`).
    #[inline]
    pub const fn backend_label_tr(&self) -> &'static str {
        match self {
            Self::Kumru(_) => "Kumru",
            Self::Cloud(_) => "Bulut",
            Self::Builtin(_) => "TR Flow 30M",
        }
    }

    /// Returns the currently active [`SemanticMode`].
    #[inline]
    pub fn mode(&self) -> SemanticMode {
        match self {
            Self::Kumru(k) => k.mode(),
            Self::Cloud(g) => g.mode(),
            Self::Builtin(b) => b.mode(),
        }
    }

    /// Updates the [`SemanticMode`] at runtime.
    pub fn set_mode(&self, mode: SemanticMode) {
        match self {
            Self::Kumru(k) => k.set_mode(mode),
            Self::Cloud(g) => g.set_mode(mode),
            Self::Builtin(b) => b.set_mode(mode),
        }
    }

    /// Toggles the backend between enabled and `Off`, returning `true` if now enabled.
    pub fn toggle_enabled(&self) -> bool {
        match self {
            Self::Kumru(k) => k.toggle_enabled(),
            Self::Cloud(g) => g.toggle_enabled(),
            Self::Builtin(b) => b.toggle_enabled(),
        }
    }

    /// Returns `true` if semantic predictions are permitted by mode and power state.
    #[inline]
    pub fn is_power_permitted(&self) -> bool {
        match self {
            Self::Kumru(k) => k.is_power_permitted(),
            Self::Cloud(g) => g.is_power_permitted(),
            Self::Builtin(b) => b.is_power_permitted(),
        }
    }

    /// Returns `true` if the underlying backend is healthy.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        match self {
            Self::Kumru(k) => k.is_healthy(),
            Self::Cloud(g) => g.is_healthy(),
            Self::Builtin(_) => true,
        }
    }

    /// Returns `true` if the backend is both permitted and healthy.
    #[inline]
    pub fn is_active(&self) -> bool {
        match self {
            Self::Kumru(k) => k.is_active(),
            Self::Cloud(g) => g.is_active(),
            Self::Builtin(b) => b.is_power_permitted(),
        }
    }

    /// Invalidates any in-flight request by advancing `generation_id`.
    pub fn cancel_pending(&self) -> u64 {
        match self {
            Self::Kumru(k) => k.cancel_pending(),
            Self::Cloud(g) => g.cancel_pending(),
            Self::Builtin(b) => b.cancel_pending(),
        }
    }

    /// Clears the cached candidate shortlist.
    pub fn clear_shortlist_cache(&self) {
        match self {
            Self::Kumru(k) => k.clear_shortlist_cache(),
            Self::Cloud(g) => g.clear_shortlist_cache(),
            Self::Builtin(b) => b.clear_shortlist_cache(),
        }
    }

    /// Filters the cached slot shortlist by `state.current_word()` with zero extra LLM/API calls.
    pub fn suggest_from_cached_shortlist(&self, state: &InputState) -> Option<Suggestion> {
        self.suggest_from_cached_shortlist_for_app(state, AppCategory::General)
    }

    pub fn suggest_from_cached_shortlist_for_app(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<Suggestion> {
        match self {
            Self::Kumru(k) => k.suggest_from_cached_shortlist(state),
            Self::Cloud(g) => g.suggest_from_cached_shortlist(state),
            Self::Builtin(b) => b.suggest_from_cached_shortlist_for_app(state, app),
        }
    }

    /// What the local model expects at the word `state` is in, and the rules to judge it by.
    #[must_use]
    pub fn local_answer(&self, state: &InputState) -> Option<(LocalAnswer, SemanticRules)> {
        self.local_answer_for_app(state, AppCategory::General)
    }

    #[must_use]
    pub fn local_answer_for_app(
        &self,
        state: &InputState,
        app: AppCategory,
    ) -> Option<(LocalAnswer, SemanticRules)> {
        match self {
            Self::Kumru(k) => k.answer_for(state),
            Self::Cloud(_) => None,
            Self::Builtin(b) => b.answer_for_app(state, app),
        }
    }

    /// Enqueues a non-blocking prediction request with latest-request-wins cancellation.
    pub fn request_prediction(&self, state: &InputState) -> Option<u64> {
        match self {
            Self::Kumru(k) => k.request_prediction(state),
            Self::Cloud(g) => g.request_prediction(state),
            Self::Builtin(b) => b.request_prediction(state),
        }
    }

    /// Enqueues a non-blocking prediction request with an optional application domain hint.
    pub fn request_prediction_for_app(
        &self,
        state: &InputState,
        app: Option<AppCategory>,
    ) -> Option<u64> {
        match self {
            Self::Kumru(k) => k.request_prediction(state),
            Self::Cloud(g) => g.request_prediction_for_app(state, app),
            Self::Builtin(b) => {
                b.request_prediction_for_app(state, app.unwrap_or(AppCategory::General))
            }
        }
    }

    /// Polls for the latest non-stale async result matching `current_state`.
    pub fn poll_latest_result(
        &self,
        current_state: &InputState,
    ) -> Option<SemanticPredictionResult> {
        match self {
            Self::Kumru(k) => k.poll_latest_result(current_state),
            Self::Cloud(g) => g.poll_latest_result(current_state),
            Self::Builtin(b) => b.poll_latest_result(current_state),
        }
    }

    /// Synchronously executes a prediction request within the backend's timeout budget.
    pub fn predict_sync(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        match self {
            Self::Kumru(k) => k.predict_sync(state),
            Self::Cloud(g) => g.predict_sync(state),
            Self::Builtin(b) => b.predict_sync(state),
        }
    }

    /// Gracefully stops the background worker thread.
    pub fn shutdown(&self) {
        match self {
            Self::Kumru(k) => k.shutdown(),
            Self::Cloud(g) => g.shutdown(),
            Self::Builtin(b) => b.shutdown(),
        }
    }
}

impl SemanticProvider for SemanticBackend {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        app: AppCategory,
        deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        match self {
            Self::Kumru(k) => k.suggest_async(state, app, deasciify_enabled),
            Self::Cloud(g) => g.suggest_async(state, app, deasciify_enabled),
            Self::Builtin(b) => b.suggest_async(state, app, deasciify_enabled),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{AppCategory, InputState, SemanticProvider, Suggestion, SuggestionSource};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    /// Spawns a fake HTTP/1.1 `llama-server` on an ephemeral localhost port for deterministic testing.
    struct FakeLlamaServer {
        port: u16,
        stop: Arc<AtomicBool>,
        completion_calls: Arc<AtomicUsize>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl FakeLlamaServer {
        fn spawn<F>(handler: F) -> Self
        where
            F: Fn(&str, &str) -> (u16, String, Duration) + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            listener
                .set_nonblocking(true)
                .expect("set_nonblocking on fake server");
            let port = listener.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let completion_calls = Arc::new(AtomicUsize::new(0));

            let stop_flag = Arc::clone(&stop);
            let calls_counter = Arc::clone(&completion_calls);
            let handler: crate::client::MockHttpHandler = Arc::new(handler);

            let reg_calls = Arc::clone(&completion_calls);
            let reg_handler = Arc::clone(&handler);
            crate::client::register_test_port_handler(
                port,
                Arc::new(move |path, body| {
                    if path == "/completion" {
                        reg_calls.fetch_add(1, Ordering::AcqRel);
                    }
                    reg_handler(path, body)
                }),
            );

            let handle = thread::spawn(move || {
                while !stop_flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ =
                                stream.set_read_timeout(Some(Duration::from_millis(250)));
                            let mut buf = [0u8; 4096];
                            let n = stream.read(&mut buf).unwrap_or(0);
                            if n == 0 {
                                continue;
                            }
                            let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                            let first_line = req_str.lines().next().unwrap_or("");
                            let path = first_line
                                .split_whitespace()
                                .nth(1)
                                .unwrap_or("/")
                                .to_string();
                            let body = req_str
                                .split("\r\n\r\n")
                                .nth(1)
                                .unwrap_or("")
                                .to_string();

                            if path == "/completion" {
                                calls_counter.fetch_add(1, Ordering::AcqRel);
                            }

                            let (status, resp_body, delay) = handler(&path, &body);
                            if !delay.is_zero() {
                                thread::sleep(delay);
                            }
                            let status_text = if status == 200 { "OK" } else { "Error" };
                            let resp = format!(
                                "HTTP/1.1 {status} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                                resp_body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                port,
                stop,
                completion_calls,
                handle: Some(handle),
            }
        }

        fn calls(&self) -> usize {
            self.completion_calls.load(Ordering::Acquire)
        }
    }

    impl Drop for FakeLlamaServer {
        fn drop(&mut self) {
            crate::client::unregister_test_port_handler(self.port);
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn canned_completion_json() -> String {
        serde_json::json!({
            "content": " ederim",
            "stop_type": "eos",
            "completion_probabilities": [
                {
                    "content": " ederim",
                    "probs": [
                        { "tok_str": " ederim", "prob": 0.72 },
                        { "tok_str": "ler", "prob": 0.16 },
                        { "tok_str": " borçluyuz", "prob": 0.12 }
                    ]
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn fake_server_shortlist_caching_filters_midword_with_zero_new_llm_calls() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                (200, canned_completion_json(), Duration::ZERO)
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            KumruConfig::default(),
            power,
        );

        // 1. Word-boundary prediction ("Çok teşekkür ") -> 1 LLM call, caches shortlist ["ederim", "borçluyuz"]
        let state_boundary = InputState::from_text("Çok teşekkür ");
        let res = provider
            .predict_sync(&state_boundary)
            .expect("should return word-boundary suggestion");
        assert_eq!(server.calls(), 1);
        assert_eq!(
            res.suggestion,
            Some(Suggestion::AppendSuffix {
                suffix: "ederim".into(),
                confidence: res.shortlist[0].confidence,
                source: SuggestionSource::Semantic,
            })
        );

        // 2. Mid-word typing ("Çok teşekkür ed") -> filters cached shortlist with ZERO new LLM calls!
        let state_mid1 = InputState::from_text("Çok teşekkür ed");
        let mid_sug1 = provider
            .suggest_from_cached_shortlist(&state_mid1)
            .expect("should match cached shortlist");
        assert_eq!(server.calls(), 1);
        // The typed letters rule out the other word, so this one is surer than before.
        assert!(mid_sug1.confidence() > res.shortlist[0].confidence);
        assert!(matches!(
            mid_sug1,
            Suggestion::AppendSuffix {
                ref suffix,
                source: SuggestionSource::Semantic,
                ..
            } if suffix == "erim"
        ));

        // 3. Mid-word typing switching to second shortlist candidate ("Çok teşekkür bor") -> ZERO new LLM calls!
        let state_mid2 = InputState::from_text("Çok teşekkür bor");
        let mid_sug2 = provider
            .suggest_from_cached_shortlist(&state_mid2)
            .expect("should match second shortlist candidate");
        assert_eq!(server.calls(), 1);
        assert!(matches!(
            mid_sug2,
            Suggestion::AppendSuffix {
                ref suffix,
                source: SuggestionSource::Semantic,
                ..
            } if suffix == "çluyuz"
        ));
    }

    #[test]
    fn answered_generation_advances_even_without_suggestions() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            let body = if path == "/health" {
                r#"{"status":"ok"}"#
            } else {
                r#"{"content":"","completion_probabilities":[]}"#
            };
            (200, body.to_string(), Duration::ZERO)
        });
        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            KumruConfig::default(),
            Arc::new(SystemPowerProbe::with_override(
                PowerOverride::ForceAcOnline,
            )),
        );
        let state = InputState::from_text("Çok teşekkür ");
        let generation = provider.request_prediction(&state).expect("request sent");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while provider.answered_generation_id() < generation {
            assert!(std::time::Instant::now() < deadline, "never answered");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(provider.poll_latest_result(&state).unwrap().shortlist.is_empty());
    }

    #[test]
    fn hard_timeout_drops_slow_server_responses() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                // Sleep 160ms, exceeding the 60ms hard timeout.
                (
                    200,
                    canned_completion_json(),
                    Duration::from_millis(160),
                )
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        let cfg = KumruConfig {
            hard_timeout: Duration::from_millis(60),
            ..KumruConfig::default()
        };
        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            cfg,
            power,
        );

        let state = InputState::from_text("Çok teşekkür ");
        let res = provider.predict_sync(&state);
        assert!(
            res.is_none(),
            "response exceeding hard_timeout must be dropped"
        );
    }

    #[test]
    fn battery_power_uses_battery_hard_timeout() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                // Sleep 110ms: exceeds 60ms AC hard_timeout, but fits inside 250ms battery_hard_timeout.
                (
                    200,
                    canned_completion_json(),
                    Duration::from_millis(110),
                )
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        let cfg = KumruConfig {
            mode: SemanticMode::On,
            hard_timeout: Duration::from_millis(60),
            battery_hard_timeout: Duration::from_millis(250),
            ..KumruConfig::default()
        };
        assert_eq!(cfg.effective_timeout(true), Duration::from_millis(60));
        assert_eq!(cfg.effective_timeout(false), Duration::from_millis(250));

        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            cfg,
            Arc::clone(&power) as Arc<dyn PowerProbe>,
        );

        let state = InputState::from_text("Çok teşekkür ");

        // On AC power -> 110ms exceeds 60ms hard_timeout -> dropped.
        assert!(
            provider.predict_sync(&state).is_none(),
            "AC timeout should drop 110ms response"
        );

        // On battery power -> uses 250ms battery_hard_timeout -> succeeds!
        power.set_override(PowerOverride::ForceBatteryOffline);
        let res = provider
            .predict_sync(&state)
            .expect("battery_hard_timeout should allow 110ms response on battery");
        assert!(res.suggestion.is_some());
    }

    #[test]
    fn stale_results_are_dropped_when_input_or_generation_changes() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                (
                    200,
                    canned_completion_json(),
                    Duration::from_millis(25),
                )
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            KumruConfig::default(),
            power,
        );

        // Wait until worker marks server healthy.
        for _ in 0..20 {
            if provider.is_healthy() {
                break;
            }
            provider.ping_health();
            thread::sleep(Duration::from_millis(10));
        }

        let state1 = InputState::from_text("Çok teşekkür ");
        let gen1 = provider.request_prediction(&state1).unwrap();

        // User types more characters immediately, advancing InputState and cancelling gen1.
        let state2 = InputState::from_text("Çok teşekkür ederim ");
        thread::sleep(Duration::from_millis(60));

        // Even if gen1 completed, polling with state2 must drop it because buffer_snapshot mismatches!
        assert!(provider.poll_latest_result(&state2).is_none());

        // And if cancel_pending() is called while in-flight, the result is dropped.
        let gen2 = provider.request_prediction(&state1).unwrap();
        assert!(gen2 > gen1);
        provider.cancel_pending();
        thread::sleep(Duration::from_millis(60));
        assert!(provider.poll_latest_result(&state1).is_none());
    }

    #[test]
    fn auto_mode_falls_back_on_battery_and_resumes_on_ac_power() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                (200, canned_completion_json(), Duration::ZERO)
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceBatteryOffline,
        ));
        let provider = KumruSemanticProvider::with_endpoint_and_power(
            "127.0.0.1",
            server.port,
            KumruConfig {
                mode: SemanticMode::Auto,
                ..KumruConfig::default()
            },
            Arc::clone(&power) as Arc<dyn PowerProbe>,
        );

        let state = InputState::from_text("Çok teşekkür ");

        // On battery in Auto mode -> zero LLM requests made!
        assert!(!provider.is_power_permitted());
        assert!(provider.request_prediction(&state).is_none());
        assert!(provider.predict_sync(&state).is_none());
        assert_eq!(server.calls(), 0);

        // Switch to AC power -> Auto mode automatically activates!
        power.set_override(PowerOverride::ForceAcOnline);
        assert!(provider.is_power_permitted());
        let res = provider
            .predict_sync(&state)
            .expect("should predict once on AC power");
        assert!(res.suggestion.is_some());
        assert_eq!(server.calls(), 1);

        // Switch to battery but override mode to SemanticMode::On -> works on battery too!
        power.set_override(PowerOverride::ForceBatteryOffline);
        provider.set_mode(SemanticMode::On);
        assert!(provider.is_power_permitted());
        let res_on = provider
            .predict_sync(&state)
            .expect("SemanticMode::On should work on battery");
        assert!(res_on.suggestion.is_some());

        // Switch to SemanticMode::Off -> disabled even on AC power.
        power.set_override(PowerOverride::ForceAcOnline);
        provider.set_mode(SemanticMode::Off);
        assert!(!provider.is_power_permitted());
        assert!(provider.predict_sync(&state).is_none());
    }

    #[test]
    fn crash_restart_with_backoff_recovers_managed_process() {
        // Test LlamaServerProcess crash detection & automatic restart using cmd.exe (built-in on Windows)
        // combined with a fake HTTP health responder on the configured port.
        let health_server = FakeLlamaServer::spawn(|_path, _body| {
            (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
        });

        let cfg = LlamaServerConfig {
            server_path: std::path::PathBuf::from(r"C:\Windows\System32\cmd.exe"),
            model_path: std::path::PathBuf::new(),
            host: "127.0.0.1".into(),
            port: health_server.port,
            n_gpu_layers: 99,
            ctx_size: 1024,
            health_timeout: Duration::from_millis(100),
            startup_grace_period: Duration::from_secs(2),
            initial_backoff: Duration::from_millis(15),
            max_backoff: Duration::from_millis(50),
            max_restarts: 3,
            use_standard_llama_args: false,
            // Wait until killed without requiring network/ICMP sockets
            extra_args: vec!["/K".into(), " rem keepalive".into()],
        };

        let mut proc = LlamaServerProcess::new(cfg);
        assert_eq!(proc.restart_count(), 0);

        // 1. Initial spawn + health check
        let healthy = proc.ensure_healthy_or_restart().unwrap();
        assert!(healthy);
        let first_pid = proc.pid().expect("child pid");
        assert_eq!(proc.restart_count(), 0);

        // 2. Simulate crash by killing the child process directly
        if let Some(ref mut child) = proc.child {
            let _ = child.kill();
            let _ = child.wait();
        }

        // First check after crash observes exit and schedules backoff (15ms)
        let _ = proc.ensure_healthy_or_restart().unwrap();
        thread::sleep(Duration::from_millis(25));

        // Next check after backoff respawns the process and restores health
        let recovered = proc.ensure_healthy_or_restart().unwrap();
        assert!(recovered);
        assert_eq!(proc.restart_count(), 1);
        let second_pid = proc.pid().expect("respawned child pid");
        assert_ne!(first_pid, second_pid);

        // Clean kill on drop
        proc.kill();
        assert!(proc.pid().is_none());
    }

    #[test]
    fn semantic_provider_trait_suggest_async_resolves() {
        let server = FakeLlamaServer::spawn(|path, _body| {
            if path == "/health" {
                (200, r#"{"status":"ok"}"#.to_string(), Duration::ZERO)
            } else {
                (200, canned_completion_json(), Duration::ZERO)
            }
        });

        let power = Arc::new(SystemPowerProbe::with_override(
            PowerOverride::ForceAcOnline,
        ));
        let provider: Box<dyn SemanticProvider> = Box::new(
            KumruSemanticProvider::with_endpoint_and_power(
                "127.0.0.1",
                server.port,
                KumruConfig::default(),
                power,
            ),
        );

        let state = InputState::from_text("Çok teşekkür ");
        let mut fut = provider.suggest_async(&state, AppCategory::Chat, true);

        // Poll future to completion with a standard noop waker
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        if let std::task::Poll::Ready(sug) = fut.as_mut().poll(&mut cx) {
            let sug = sug.expect("a suggestion");
            // " ederim" among the new words only: "ler" continues the typed word.
            assert!((sug.confidence() - 0.72 / (0.72 + 0.12)).abs() < 1e-3);
            assert!(matches!(
                sug,
                Suggestion::AppendSuffix { ref suffix, .. } if suffix == "ederim"
            ));
        } else {
            panic!("KumruSemanticProvider::suggest_async should resolve ready");
        }
    }
}
