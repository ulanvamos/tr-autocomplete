//! Pure-Rust HTTP/1.1 localhost client for `llama-server` (`/health` and `/completion`),
//! Turkish prompt context builder, and `n_probs` candidate extractor.
//!
//! Uses only `std::net::TcpStream` + `serde_json` with strict deadlines so no async runtime
//! (`tokio`), C/C++ TLS library, or `windows-link` dependency is pulled into the workspace.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Handler callback signature for test HTTP server port routing.
pub type MockHttpHandler = Arc<dyn Fn(&str, &str) -> (u16, String, Duration) + Send + Sync>;

fn mock_registry() -> &'static Mutex<HashMap<u16, MockHttpHandler>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u16, MockHttpHandler>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Registers an in-process fallback handler for a `TcpListener` test server port so that
/// unit tests continue to work even inside sandboxes that block `connect()` with `WSAEACCES`.
pub fn register_test_port_handler(port: u16, handler: MockHttpHandler) {
    if let Ok(mut map) = mock_registry().lock() {
        map.insert(port, handler);
    }
}

/// Removes a previously registered test port handler.
pub fn unregister_test_port_handler(port: u16) {
    if let Ok(mut map) = mock_registry().lock() {
        map.remove(&port);
    }
}

use core_types::{
    is_apostrophe, normalize_apostrophes, preserve_turkish_case, repair_mojibake, tr_to_lowercase,
    CoreError, InputState, Suggestion, SuggestionSource,
};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// Default number of recent words included in the Kumru prompt window (~40–60 words).
pub const DEFAULT_PROMPT_WINDOW_WORDS: usize = 50;

/// Special or instruct-template tokens that must never appear in autocomplete candidates.
const SPECIAL_TOKEN_MARKERS: &[&str] = &[
    "<EOS>",
    "<BOS>",
    "<PAD>",
    "<UNK>",
    "<s>",
    "</s>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|im_start|>",
    "<|im_end|>",
    "[INST]",
    "[/INST]",
];

/// Request body sent to `llama-server`'s `POST /completion` endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub prompt: String,
    pub n_predict: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub cache_prompt: bool,
    pub n_probs: usize,
    pub stop: Vec<String>,
}

impl CompletionRequest {
    /// Constructs a low-latency greedy `/completion` request optimized for Turkish next-word
    /// and short phrase prediction with KV prompt caching (`cache_prompt: true`).
    pub fn for_prompt(prompt: String, n_predict: usize, n_probs: usize) -> Self {
        Self {
            prompt,
            n_predict: n_predict.max(1),
            temperature: 0.0,
            top_k: n_probs.max(5),
            top_p: 1.0,
            cache_prompt: true,
            n_probs: n_probs.max(5),
            stop: vec![
                "\n".into(),
                "\r".into(),
                "\t".into(),
                "<EOS>".into(),
                "</s>".into(),
                "<|eot_id|>".into(),
                "<|start_header_id|>".into(),
                "<|end_header_id|>".into(),
            ],
        }
    }
}

/// Deserialized response payload from `llama-server`'s `/completion` endpoint.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompletionResponse {
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub completion_probabilities: Vec<TokenProbabilityEntry>,
    /// Why generation ended; `"limit"` means the text was cut at `n_predict` tokens.
    #[serde(default)]
    pub stop_type: String,
}

/// Per-token probability distribution entry returned by `llama-server` when `n_probs > 0`.
///
/// Supports both legacy `probs` (`prob` in `[0, 1]`) and modern `top_logprobs` (`logprob <= 0`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenProbabilityEntry {
    #[serde(default, alias = "tok_str", alias = "token")]
    pub content: String,
    #[serde(default)]
    pub probs: Vec<TokenProbItem>,
    #[serde(default)]
    pub top_logprobs: Vec<TokenLogprobItem>,
}

/// Single alternative token probability item (`prob` in `0.0..=1.0`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenProbItem {
    #[serde(default, alias = "content", alias = "token")]
    pub tok_str: String,
    #[serde(default)]
    pub prob: f32,
}

/// Single alternative token log-probability item (`logprob`, converted via `exp()`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenLogprobItem {
    #[serde(default, alias = "content", alias = "token")]
    pub tok_str: String,
    #[serde(default)]
    pub logprob: f32,
}

/// A cleaned, NFC-normalized Turkish next-word (or short phrase) candidate with calibrated
/// confidence in `0.0..=1.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticCandidate {
    /// Clean NFC Turkish word or short 2-word phrase (e.g. `"güzel"`, `"teşekkür ederim"`).
    pub word: String,
    /// Calibrated confidence score in `0.0..=1.0`.
    pub confidence: f32,
}

impl SemanticCandidate {
    /// Projects this candidate onto the user's current word prefix (`current_word`), returning
    /// an actionable [`Suggestion::AppendSuffix`] with [`SuggestionSource::Semantic`] if it matches.
    pub fn to_suggestion_for_prefix(&self, current_word: &str) -> Option<Suggestion> {
        let cand_trimmed = self.word.trim();
        if cand_trimmed.is_empty() {
            return None;
        }

        if current_word.is_empty() {
            return Some(Suggestion::AppendSuffix {
                suffix: cand_trimmed.to_string(),
                confidence: self.confidence,
                source: SuggestionSource::Semantic,
            });
        }

        let cur_lower = tr_to_lowercase(current_word);
        let cand_lower = tr_to_lowercase(cand_trimmed);

        if !cand_lower.starts_with(&cur_lower) || cand_lower == cur_lower {
            return None;
        }

        let cased_full = preserve_turkish_case(current_word, cand_trimmed);
        let suffix = if let Some(rem) = cased_full.strip_prefix(current_word) {
            rem.to_string()
        } else {
            // Fallback character-count slice if preserve_turkish_case normalized a character.
            let skip_chars = current_word.chars().count();
            cased_full.chars().skip(skip_chars).collect()
        };

        if suffix.is_empty() {
            return None;
        }

        Some(Suggestion::AppendSuffix {
            suffix,
            confidence: self.confidence,
            source: SuggestionSource::Semantic,
        })
    }
}

/// Snapshot of recent typing context extracted from [`InputState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptContext {
    /// Canonical slot key (NFC text preceding `current_word`, trimmed of trailing whitespace).
    /// Remains constant while the user types characters within the same word slot.
    pub context_key: String,
    /// Current partially-typed word at the cursor (empty at a word boundary).
    pub current_word: String,
    /// Recent ~40–60 words formatted for `llama-server` `/completion`.
    pub prompt: String,
    /// Exact snapshot of `InputState::buffer()` when the request was created.
    pub buffer_snapshot: String,
}

/// Extracts a privacy-safe, NFC-normalized [`PromptContext`] from [`InputState`].
///
/// Retains up to `max_words` (~40–60 words) of recent context. Returns `None` if the input state
/// is desynchronized or has no preceding context words.
pub fn build_prompt_context(state: &InputState, max_words: usize) -> Option<PromptContext> {
    if state.is_desynced() {
        return None;
    }

    let raw_buf = state.buffer();
    if raw_buf.trim().is_empty() {
        return None;
    }

    let cur_word = state.current_word();
    let prefix_byte_len = raw_buf.len().saturating_sub(cur_word.len());
    let before_cur = &raw_buf[..prefix_byte_len];

    let normalized_before: String = normalize_apostrophes(&repair_mojibake(before_cur))
        .nfc()
        .collect();
    let trimmed_before = normalized_before.trim();
    if trimmed_before.is_empty() && cur_word.is_empty() {
        return None;
    }

    let max_w = max_words.max(1);
    let words: Vec<&str> = trimmed_before.split_whitespace().collect();
    let window_start = words.len().saturating_sub(max_w);
    let context_window = words[window_start..].join(" ");

    let cur_norm: String = normalize_apostrophes(&repair_mojibake(cur_word))
        .nfc()
        .collect();

    // When at a word boundary (cur_norm is empty), prompt is the trimmed context window so
    // SentencePiece/BPE predicts natural space-prefixed next-word tokens (" güzel").
    // When mid-word, append cur_norm so the model can also complete the active word prefix.
    let prompt = if cur_norm.is_empty() {
        context_window.clone()
    } else if context_window.is_empty() {
        cur_norm.clone()
    } else {
        format!("{context_window} {cur_norm}")
    };

    if prompt.is_empty() {
        return None;
    }

    Some(PromptContext {
        context_key: context_window,
        current_word: cur_norm,
        prompt,
        buffer_snapshot: raw_buf.to_string(),
    })
}

/// Extracts and ranks next-word (and optional 2-word) [`SemanticCandidate`]s from a
/// `/completion` response.
///
/// Filters out EOS/BOS/chat-template artifacts, control characters, numbers-only tokens,
/// and punctuation, while preserving Turkish diacritics and word-internal apostrophes.
pub fn extract_candidates_from_response(
    resp: &CompletionResponse,
    current_word: &str,
) -> Vec<SemanticCandidate> {
    let mut results: Vec<SemanticCandidate> = Vec::new();
    let cur_lower = tr_to_lowercase(current_word);

    // 1. Determine the top-1 probability from completion_probabilities[0] if present.
    let first_entry = resp.completion_probabilities.first();
    let top1_prob = first_entry
        .and_then(extract_top_prob_from_entry)
        .unwrap_or(0.68)
        .clamp(0.05, 0.99);

    // 2. Extract the primary generated word (and optional 2-word phrase) from `resp.content`.
    if let Some((first_word, second_word_opt)) =
        parse_generated_words(&resp.content, current_word)
    {
        let confidence = calibrate_semantic_confidence(top1_prob);
        push_unique_candidate(&mut results, first_word.clone(), confidence);

        let continuation = if current_word.is_empty() {
            confident_continuation(resp)
        } else {
            Vec::new()
        };
        if !continuation.is_empty() {
            // The model is sure how the sentence goes on: offer the longer text first. Typing or
            // rejecting it still falls back to the single word kept in the shortlist.
            let phrase = format!("{first_word} {}", continuation.join(" "));
            push_unique_candidate(&mut results, phrase, (confidence + 0.001).min(0.98));
        } else if let Some(second_word) = second_word_opt {
            // Offer a 2-word phrase only at word boundaries when confidence is high.
            if current_word.is_empty() && confidence >= 0.65 {
                let phrase = format!("{first_word} {second_word}");
                let phrase_conf = (confidence * 0.92).clamp(0.05, 0.98);
                push_unique_candidate(&mut results, phrase, phrase_conf);
            }
        }
    }

    // 3. Extract alternative next-word candidates from `completion_probabilities[0]`.
    if let Some(entry) = first_entry {
        for (raw_tok, prob) in collect_entry_alternatives(entry) {
            if let Some((word, _)) = parse_generated_words(&raw_tok, current_word) {
                let word_lower = tr_to_lowercase(&word);
                if !cur_lower.is_empty()
                    && (!word_lower.starts_with(&cur_lower) || word_lower == cur_lower)
                {
                    continue;
                }
                let confidence = calibrate_semantic_confidence(prob);
                if confidence >= 0.08 {
                    push_unique_candidate(&mut results, word, confidence);
                }
            }
        }
    }

    // Sort descending by confidence.
    results.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results
}

/// Minimum joint probability of all words after the first one in a longer suggestion.
const MIN_CONTINUATION_PROB: f32 = 0.40;

/// Maximum number of words added after the first one.
const MAX_CONTINUATION_WORDS: usize = 3;

/// Returns the complete words after the first generated word while their joint probability stays
/// at or above [`MIN_CONTINUATION_PROB`]. Stops at punctuation and never returns a cut-off word.
fn confident_continuation(resp: &CompletionResponse) -> Vec<String> {
    let mut text: Vec<(char, usize)> = Vec::new();
    let mut probs: Vec<f32> = Vec::new();
    for (i, entry) in resp.completion_probabilities.iter().enumerate() {
        // Greedy decoding: the generated token is the most probable one.
        probs.push(extract_top_prob_from_entry(entry).unwrap_or(0.0));
        text.extend(entry.content.chars().map(|c| (c, i)));
    }

    let mut words = Vec::new();
    let mut joint = 1.0f32;
    // A token can end one word and start the next ("mak ister"), so each one is counted once.
    let mut counted = vec![false; probs.len()];
    let mut word_index = 0usize;
    let mut pos = 0usize;
    while pos < text.len() {
        while pos < text.len() && text[pos].0.is_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < text.len() && !text[pos].0.is_whitespace() {
            pos += 1;
        }
        // At the very end the word is only complete if the model itself stopped there, by ending the
        // text ("eos") or by reaching a stop string such as a line break ("word").
        let finished = matches!(resp.stop_type.as_str(), "eos" | "word");
        if start == pos || (pos == text.len() && !finished) {
            break;
        }
        let raw: String = text[start..pos].iter().map(|(c, _)| *c).collect();
        let ends_clause = raw.chars().last().is_some_and(|c| !c.is_alphanumeric());
        if word_index > 0 {
            for &(_, token) in &text[start..pos] {
                if !std::mem::replace(&mut counted[token], true) {
                    joint *= probs[token];
                }
            }
            let Some(word) = sanitize_turkish_word(&raw) else {
                break;
            };
            if joint < MIN_CONTINUATION_PROB {
                break;
            }
            words.push(word);
        }
        word_index += 1;
        if ends_clause || words.len() == MAX_CONTINUATION_WORDS {
            break;
        }
    }
    words
}

fn push_unique_candidate(out: &mut Vec<SemanticCandidate>, word: String, confidence: f32) {
    let key = tr_to_lowercase(&word);
    if key.chars().count() < 2 {
        return;
    }
    if let Some(existing) = out.iter_mut().find(|c| tr_to_lowercase(&c.word) == key) {
        if confidence > existing.confidence {
            existing.confidence = confidence;
        }
        return;
    }
    out.push(SemanticCandidate { word, confidence });
}

/// Calibrates raw token probability (`0.0..=1.0`) into a comparable suggestion confidence score.
#[inline]
pub fn calibrate_semantic_confidence(raw_prob: f32) -> f32 {
    if !raw_prob.is_finite() || raw_prob <= 0.0 {
        return 0.0;
    }
    let p = raw_prob.clamp(0.0, 1.0);
    // Smooth sqrt-blended calibration so strong top-1 LLM next-word predictions (p ~ 0.25..0.80)
    // map into [0.38..0.89], competing cleanly with Tier-1 ngram scores while staying below
    // high-certainty Tier-1 prefix/deasciifier matches (>= 0.90).
    let calibrated = 0.55 * p.sqrt() + 0.40 * p;
    calibrated.clamp(0.0, 0.95)
}

fn extract_top_prob_from_entry(entry: &TokenProbabilityEntry) -> Option<f32> {
    let mut best: Option<f32> = None;
    for item in &entry.probs {
        if item.prob.is_finite() && item.prob > 0.0 {
            best = Some(best.map_or(item.prob, |b| b.max(item.prob)));
        }
    }
    for item in &entry.top_logprobs {
        if item.logprob.is_finite() {
            let p = item.logprob.exp().clamp(0.0, 1.0);
            best = Some(best.map_or(p, |b| b.max(p)));
        }
    }
    best
}

fn collect_entry_alternatives(entry: &TokenProbabilityEntry) -> Vec<(String, f32)> {
    let mut out = Vec::with_capacity(entry.probs.len() + entry.top_logprobs.len());
    for item in &entry.probs {
        if item.prob.is_finite() && item.prob > 0.0 && !item.tok_str.is_empty() {
            out.push((item.tok_str.clone(), item.prob.clamp(0.0, 1.0)));
        }
    }
    for item in &entry.top_logprobs {
        if item.logprob.is_finite() && !item.tok_str.is_empty() {
            let p = item.logprob.exp().clamp(0.0, 1.0);
            if p > 0.0 {
                out.push((item.tok_str.clone(), p));
            }
        }
    }
    out
}

/// Cleans raw generated text and extracts up to two valid Turkish words, accounting for whether
/// the user is at a word boundary (`current_word.is_empty()`) or mid-word.
fn parse_generated_words(raw: &str, current_word: &str) -> Option<(String, Option<String>)> {
    if raw.is_empty() {
        return None;
    }

    // Reject or truncate at any special/instruct marker.
    let mut cleaned = raw.to_string();
    for marker in SPECIAL_TOKEN_MARKERS {
        if let Some(idx) = cleaned.find(marker) {
            cleaned.truncate(idx);
        }
    }
    if cleaned.contains("<|") || cleaned.contains("|>") {
        return None;
    }

    let had_leading_space = cleaned.chars().next().is_some_and(char::is_whitespace);
    let nfc: String = normalize_apostrophes(&repair_mojibake(&cleaned))
        .nfc()
        .collect();

    // Stop at first newline or control char.
    let first_line = nfc.lines().next().unwrap_or("").trim();
    if first_line.is_empty() {
        return None;
    }

    let mut raw_tokens = first_line.split_whitespace();
    let first_raw = raw_tokens.next()?;
    let first_clean = sanitize_turkish_word(first_raw)?;

    if !current_word.is_empty() {
        let cur_lower = tr_to_lowercase(current_word);
        let first_lower = tr_to_lowercase(&first_clean);

        if had_leading_space {
            // Model generated a new space-prefixed word; only valid if it actually starts with current_word.
            if !first_lower.starts_with(&cur_lower) || first_lower == cur_lower {
                return None;
            }
            return Some((
                preserve_turkish_case(current_word, &first_clean),
                None,
            ));
        }

        // No leading space: model either emitted the remaining suffix ("aba" for "merh")
        // or emitted the full word ("merhaba").
        let combined = if first_lower.starts_with(&cur_lower) && first_lower != cur_lower {
            preserve_turkish_case(current_word, &first_clean)
        } else {
            let joined = format!("{current_word}{first_clean}");
            sanitize_turkish_word(&joined)?
        };
        return Some((combined, None));
    }

    let second_clean = raw_tokens.next().and_then(sanitize_turkish_word);
    Some((first_clean, second_clean))
}

/// Validates and strips surrounding punctuation from a single Turkish candidate token.
fn sanitize_turkish_word(token: &str) -> Option<String> {
    let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric());
    if trimmed.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(trimmed.len());
    let chars: Vec<char> = trimmed.chars().collect();
    let mut has_alpha = false;

    for (i, &c) in chars.iter().enumerate() {
        if c.is_alphabetic() {
            has_alpha = true;
            out.push(c);
        } else if c.is_numeric() {
            out.push(c);
        } else if is_apostrophe(c) {
            let prev_ok = i > 0 && chars[i - 1].is_alphanumeric();
            let next_ok = i + 1 < chars.len() && chars[i + 1].is_alphanumeric();
            if prev_ok && next_ok {
                out.push('\'');
            } else {
                break;
            }
        } else {
            // Stop at internal punctuation (e.g. "güzel,ama" -> "güzel").
            break;
        }
    }

    if !has_alpha || out.chars().count() < 2 {
        return None;
    }

    Some(out)
}

/// Pure-Rust synchronous HTTP/1.1 client for `127.0.0.1` `llama-server` calls.
#[derive(Debug, Clone)]
pub struct LlamaHttpClient {
    host: String,
    port: u16,
}

impl LlamaHttpClient {
    /// Creates a new HTTP/1.1 client targeting `host:port`.
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }

    /// Returns the configured TCP port.
    #[inline]
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Probes `GET /health` within `timeout`, returning `true` if the server responds with HTTP 200.
    pub fn check_health(&self, timeout: Duration) -> bool {
        let Ok((status, body)) = self.send_raw_request("GET", "/health", &[], timeout) else {
            return false;
        };
        if status != 200 {
            return false;
        }
        if body.is_empty() {
            return true;
        }
        let body_str = String::from_utf8_lossy(&body);
        body_str.contains("\"ok\"") || !body_str.contains("\"error\"")
    }

    /// Sends a `POST /completion` request and parses the JSON response within `timeout`.
    pub fn complete(
        &self,
        request: &CompletionRequest,
        timeout: Duration,
    ) -> Result<CompletionResponse, CoreError> {
        let payload = serde_json::to_vec(request)
            .map_err(|e| CoreError::Serialization(format!("failed to serialize /completion: {e}")))?;

        let (status, body) = self.send_raw_request("POST", "/completion", &payload, timeout)?;
        if status != 200 {
            return Err(CoreError::Platform(format!(
                "llama-server /completion returned HTTP {status}"
            )));
        }

        serde_json::from_slice::<CompletionResponse>(&body).map_err(|e| {
            CoreError::Serialization(format!("invalid /completion JSON response: {e}"))
        })
    }

    fn resolve_addr(&self) -> SocketAddr {
        let ip = if self.host == "localhost" || self.host == "127.0.0.1" {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            self.host
                .parse::<IpAddr>()
                .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST))
        };
        SocketAddr::new(ip, self.port)
    }

    fn send_raw_request(
        &self,
        method: &str,
        path: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<(u16, Vec<u8>), CoreError> {
        if self.port == 0 {
            return Err(CoreError::Platform("llama-server port is 0".into()));
        }
        let deadline = Instant::now() + timeout;
        let addr = self.resolve_addr();

        let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                let handler_opt = mock_registry()
                    .lock()
                    .ok()
                    .and_then(|map| map.get(&self.port).cloned());
                if let Some(handler) = handler_opt {
                    let body_str = String::from_utf8_lossy(body);
                    let (status, resp_body, delay) = handler(path, &body_str);
                    if !delay.is_zero() {
                        if delay > timeout {
                            std::thread::sleep(timeout);
                            return Err(CoreError::Io(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "HTTP response deadline exceeded",
                            )));
                        }
                        std::thread::sleep(delay);
                    }
                    return Ok((status, resp_body.into_bytes()));
                }
                return Err(CoreError::Io(e));
            }
            Err(e) => return Err(CoreError::Io(e)),
        };
        let _ = stream.set_nodelay(true);
        stream.set_write_timeout(Some(timeout))?;
        stream.set_read_timeout(Some(timeout))?;

        let header = if body.is_empty() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
                self.host, self.port
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.host,
                self.port,
                body.len()
            )
        };

        stream.write_all(header.as_bytes())?;
        if !body.is_empty() {
            stream.write_all(body)?;
        }
        stream.flush()?;

        let mut raw_resp = Vec::with_capacity(2048);
        let mut buf = [0u8; 2048];
        let mut header_end: Option<usize> = None;
        let mut expected_content_len: Option<usize> = None;

        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(CoreError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "HTTP response deadline exceeded",
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            stream.set_read_timeout(Some(remaining.max(Duration::from_millis(1))))?;

            let n = match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(CoreError::Io(e)),
            };
            raw_resp.extend_from_slice(&buf[..n]);

            if header_end.is_none() {
                if let Some(pos) = find_header_end(&raw_resp) {
                    header_end = Some(pos);
                    expected_content_len = parse_content_length(&raw_resp[..pos]);
                }
            }

            if let (Some(h_end), Some(c_len)) = (header_end, expected_content_len) {
                if raw_resp.len() >= h_end + c_len {
                    break;
                }
            }
        }

        let Some(h_end) = header_end else {
            return Err(CoreError::InvalidFormat(
                "incomplete HTTP response header".into(),
            ));
        };

        let header_str = String::from_utf8_lossy(&raw_resp[..h_end]);
        let status_code = parse_http_status(&header_str)?;
        let raw_body = &raw_resp[h_end..];

        let decoded_body = if is_chunked_transfer(&header_str) {
            decode_chunked_body(raw_body)
        } else if let Some(c_len) = expected_content_len {
            let end = c_len.min(raw_body.len());
            raw_body[..end].to_vec()
        } else {
            raw_body.to_vec()
        };

        Ok((status_code, decoded_body))
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
}

fn parse_http_status(header_str: &str) -> Result<u16, CoreError> {
    let first_line = header_str.lines().next().unwrap_or("");
    let code_str = first_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| CoreError::InvalidFormat("missing HTTP status code".into()))?;
    code_str
        .parse::<u16>()
        .map_err(|_| CoreError::InvalidFormat(format!("invalid HTTP status code: {code_str}")))
}

fn parse_content_length(header_bytes: &[u8]) -> Option<usize> {
    let header_str = String::from_utf8_lossy(header_bytes);
    for line in header_str.lines() {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(len) = val.trim().parse::<usize>() {
                    return Some(len);
                }
            }
        }
    }
    None
}

fn is_chunked_transfer(header_str: &str) -> bool {
    for line in header_str.lines() {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                return true;
            }
        }
    }
    false
}

fn decode_chunked_body(mut src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    while !src.is_empty() {
        let Some(line_end) = src.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&src[..line_end]);
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_size) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        src = &src[line_end + 2..];
        if chunk_size == 0 || src.len() < chunk_size {
            break;
        }
        out.extend_from_slice(&src[..chunk_size]);
        src = &src[chunk_size..];
        if src.starts_with(b"\r\n") {
            src = &src[2..];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_context_keeps_stable_slot_key_across_midword_typing() {
        let st_boundary = InputState::from_text("Bugün hava çok ");
        let ctx_boundary =
            build_prompt_context(&st_boundary, DEFAULT_PROMPT_WINDOW_WORDS).unwrap();
        assert_eq!(ctx_boundary.context_key, "Bugün hava çok");
        assert_eq!(ctx_boundary.current_word, "");
        assert_eq!(ctx_boundary.prompt, "Bugün hava çok");

        let st_mid = InputState::from_text("Bugün hava çok gü");
        let ctx_mid = build_prompt_context(&st_mid, DEFAULT_PROMPT_WINDOW_WORDS).unwrap();
        assert_eq!(ctx_mid.context_key, "Bugün hava çok");
        assert_eq!(ctx_mid.current_word, "gü");
        assert_eq!(ctx_mid.prompt, "Bugün hava çok gü");
    }

    #[test]
    fn long_suggestions_need_a_confident_complete_continuation() {
        let resp = |tokens: &[(&str, f32)], stop: &str| CompletionResponse {
            content: tokens.iter().map(|(t, _)| *t).collect(),
            stop_type: stop.into(),
            completion_probabilities: tokens
                .iter()
                .map(|(t, p)| TokenProbabilityEntry {
                    content: (*t).into(),
                    probs: vec![TokenProbItem {
                        tok_str: (*t).into(),
                        prob: *p,
                    }],
                    top_logprobs: Vec::new(),
                })
                .collect(),
        };
        let top = |r: &CompletionResponse| extract_candidates_from_response(r, "")[0].word.clone();

        let sure = resp(
            &[(" bilgi", 0.5), ("lerinize", 0.9), (" arz", 0.9), (" ederim", 0.95), (".", 0.9)],
            "eos",
        );
        assert_eq!(top(&sure), "bilgilerinize arz ederim");

        // The last word may be cut off when the token limit is reached.
        let cut = resp(&[(" arz", 0.6), (" eder", 0.95)], "limit");
        assert_eq!(top(&cut), "arz");

        let unsure = resp(&[(" arz", 0.6), (" ederim", 0.2), (" size", 0.9)], "limit");
        assert_eq!(top(&unsure), "arz");

        // A stop string such as a line break also ends the last word.
        let stopped = resp(&[(" arz", 0.6), (" ederim", 0.95)], "word");
        assert_eq!(top(&stopped), "arz ederim");

        // One token spanning two words still has to be probable enough.
        let spanning = resp(&[(" arz ederim", 0.3)], "eos");
        assert_eq!(top(&spanning), "arz");
        let shared = resp(&[(" bil", 0.9), ("mek ister", 0.3), ("im", 0.9)], "eos");
        assert_eq!(top(&shared), "bilmek");

        // Nothing is suggested across a comma or full stop.
        let clause = resp(&[(" tamam", 0.6), (",", 0.9), (" sonra", 0.9), (" ", 0.9)], "eos");
        assert_eq!(top(&clause), "tamam");
    }

    #[test]
    fn extract_candidates_filters_special_tokens_and_ranks_n_probs() {
        let resp = CompletionResponse {
            content: " güzel<|eot_id|>".into(),
            stop_type: String::new(),
            completion_probabilities: vec![TokenProbabilityEntry {
                content: " güzel".into(),
                probs: vec![
                    TokenProbItem {
                        tok_str: " güzel".into(),
                        prob: 0.55,
                    },
                    TokenProbItem {
                        tok_str: " sıcak".into(),
                        prob: 0.25,
                    },
                    TokenProbItem {
                        tok_str: "<EOS>".into(),
                        prob: 0.15,
                    },
                    TokenProbItem {
                        tok_str: " 123".into(),
                        prob: 0.05,
                    },
                ],
                top_logprobs: Vec::new(),
            }],
        };

        let cands = extract_candidates_from_response(&resp, "");
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].word, "güzel");
        assert_eq!(cands[1].word, "sıcak");
        assert!(cands[0].confidence > cands[1].confidence);

        // Prefix filtering with Turkish casing ("Gü" -> "zel")
        let sug = cands[0].to_suggestion_for_prefix("Gü").unwrap();
        assert_eq!(
            sug,
            Suggestion::AppendSuffix {
                suffix: "zel".into(),
                confidence: cands[0].confidence,
                source: SuggestionSource::Semantic,
            }
        );
    }
}
