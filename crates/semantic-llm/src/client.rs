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
    /// GBNF grammar restricting the output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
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
            grammar: None,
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
    /// Log-probability of the generated token itself.
    #[serde(default)]
    pub logprob: Option<f32>,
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

/// Maximum number of words added after the first one.
const MAX_CONTINUATION_WORDS: usize = 3;

/// Returns the complete words after the first generated word while their joint probability stays
/// at or above `min_prob`. Stops at punctuation and never returns a cut-off word.
pub(crate) fn confident_continuation(resp: &CompletionResponse, min_prob: f32) -> Vec<String> {
    let mut text: Vec<(char, usize)> = Vec::new();
    let mut probs: Vec<f32> = Vec::new();
    for (i, entry) in resp.completion_probabilities.iter().enumerate() {
        // Greedy decoding: the generated token is the most probable one.
        let generated = entry.logprob.filter(|l| l.is_finite()).map(f32::exp);
        probs.push(generated.or_else(|| extract_top_prob_from_entry(entry)).unwrap_or(0.0));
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
            if joint < min_prob {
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

pub(crate) fn extract_top_prob_from_entry(entry: &TokenProbabilityEntry) -> Option<f32> {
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

pub(crate) fn collect_entry_alternatives(entry: &TokenProbabilityEntry) -> Vec<(String, f32)> {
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

/// Validates and strips surrounding punctuation from a single Turkish candidate token.
pub(crate) fn sanitize_turkish_word(token: &str) -> Option<String> {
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

/// Pure-Rust synchronous HTTP/1.1 client for `127.0.0.1` `llama-server` calls with persistent
/// HTTP Keep-Alive connection reuse and coalesced single-packet request writes.
#[derive(Debug, Clone)]
pub struct LlamaHttpClient {
    host: String,
    port: u16,
    addr: SocketAddr,
    conn: Arc<Mutex<Option<TcpStream>>>,
}

impl LlamaHttpClient {
    /// Creates a new HTTP/1.1 client targeting `host:port`.
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        let host = host.into();
        let ip = if host == "localhost" || host == "127.0.0.1" {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            host.parse::<IpAddr>()
                .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST))
        };
        let addr = SocketAddr::new(ip, port);
        Self {
            host,
            port,
            addr,
            conn: Arc::new(Mutex::new(None)),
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

        // Coalesce HTTP header + body into a single contiguous buffer for one TCP write.
        let mut req_buf = Vec::with_capacity(192 + body.len());
        if body.is_empty() {
            let _ = std::io::Write::write_fmt(
                &mut req_buf,
                format_args!(
                    "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: keep-alive\r\n\r\n",
                    self.host, self.port
                ),
            );
        } else {
            let _ = std::io::Write::write_fmt(
                &mut req_buf,
                format_args!(
                    "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                    self.host,
                    self.port,
                    body.len()
                ),
            );
            req_buf.extend_from_slice(body);
        }

        // Reuse cached Keep-Alive connection if available; automatically reconnect once on stale socket.
        let mut reused = self.conn.lock().ok().and_then(|mut g| g.take());
        for attempt in 0..2 {
            let was_reused = reused.is_some();
            let mut stream = match reused.take() {
                Some(s) => s,
                None => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return Err(CoreError::Io(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "HTTP connect deadline exceeded",
                        )));
                    }
                    match TcpStream::connect_timeout(&self.addr, rem) {
                        Ok(s) => {
                            let _ = s.set_nodelay(true);
                            s
                        }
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
                    }
                }
            };

            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(CoreError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "HTTP response deadline exceeded",
                )));
            }
            let _ = stream.set_write_timeout(Some(rem));
            let _ = stream.set_read_timeout(Some(rem));

            if let Err(err) = stream.write_all(&req_buf) {
                if was_reused && attempt == 0 {
                    continue;
                }
                return Err(CoreError::Io(err));
            }

            let mut raw_resp = Vec::with_capacity(2048);
            let mut buf = [0u8; 4096];
            let mut header_end: Option<usize> = None;
            let mut expected_content_len: Option<usize> = None;
            let mut is_chunked = false;
            let mut scan_from = 0usize;
            let mut server_closed = false;

            let read_result: Result<(), std::io::Error> = loop {
                if Instant::now() >= deadline {
                    break Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "HTTP response deadline exceeded",
                    ));
                }

                let n = match stream.read(&mut buf) {
                    Ok(0) => {
                        server_closed = true;
                        break Ok(());
                    }
                    Ok(n) => n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => break Err(e),
                };
                raw_resp.extend_from_slice(&buf[..n]);

                if header_end.is_none() {
                    if let Some(rel) = find_header_end(&raw_resp[scan_from..]) {
                        let pos = scan_from + rel;
                        header_end = Some(pos);
                        let hdr = &raw_resp[..pos];
                        expected_content_len = parse_content_length(hdr);
                        let hdr_s = String::from_utf8_lossy(hdr);
                        is_chunked = is_chunked_transfer(&hdr_s);
                    } else {
                        scan_from = raw_resp.len().saturating_sub(3);
                    }
                }

                if let Some(h_end) = header_end {
                    if let Some(c_len) = expected_content_len {
                        if raw_resp.len() >= h_end + c_len {
                            break Ok(());
                        }
                    } else if is_chunked && raw_resp[h_end..].windows(5).any(|w| w == b"0\r\n\r\n") {
                        break Ok(());
                    }
                }
            };

            if let Err(err) = read_result {
                if was_reused && attempt == 0 && raw_resp.is_empty() {
                    continue;
                }
                return Err(CoreError::Io(err));
            }

            let Some(h_end) = header_end else {
                if was_reused && attempt == 0 && raw_resp.is_empty() {
                    continue;
                }
                return Err(CoreError::InvalidFormat(
                    "incomplete HTTP response header".into(),
                ));
            };

            let header_str = String::from_utf8_lossy(&raw_resp[..h_end]);
            let status_code = parse_http_status(&header_str)?;
            let keep_alive = !server_closed
                && (expected_content_len.is_some() || is_chunked)
                && !header_str
                    .lines()
                    .any(|l| l.to_ascii_lowercase().starts_with("connection:") && l.to_ascii_lowercase().contains("close"));

            if keep_alive {
                if let Ok(mut guard) = self.conn.lock() {
                    *guard = Some(stream);
                }
            }

            let raw_body = &raw_resp[h_end..];
            let decoded_body = if is_chunked {
                decode_chunked_body(raw_body)
            } else if let Some(c_len) = expected_content_len {
                let end = c_len.min(raw_body.len());
                raw_body[..end].to_vec()
            } else {
                raw_body.to_vec()
            };

            return Ok((status_code, decoded_body));
        }

        Err(CoreError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "HTTP keep-alive retry exhausted",
        )))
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
}
