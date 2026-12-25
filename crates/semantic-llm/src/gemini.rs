//! Phase-2 cloud `CloudSemanticProvider` backed by the Gemini Interactions v1 REST API.
//!
//! Uses Win32 WinHTTP (`WinHttpOpen` -> `WinHttpConnect` -> `WinHttpOpenRequest` ->
//! `WinHttpSendRequest`) for persistent HTTPS/TLS keep-alive connections with zero OpenSSL or
//! C/C++ build dependencies, and `std::net::TcpStream` for plain `http://` local test endpoints.
//!
//! Runs on a dedicated background worker thread with latest-request-wins `generation_id`
//! cancellation, `crossbeam_channel` result delivery, slot shortlist caching for 0-call
//! mid-word prefix filtering, and clean shutdown on `Drop`. Works on both battery and AC power
//! with zero local GPU load.

#[cfg(test)]
use std::collections::HashMap;
use std::fmt;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
#[cfg(test)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{
    normalize_apostrophes, preserve_turkish_case, repair_mojibake, tr_to_lowercase, AppCategory,
    CoreError, InputState, SemanticFuture, SemanticProvider, Suggestion,
};
use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};
use unicode_normalization::UnicodeNormalization;

use crate::cloud::{CloudApi, RequestForm};
use crate::client::{
    build_prompt_context, PromptContext, SemanticCandidate, DEFAULT_PROMPT_WINDOW_WORDS,
};
use crate::power::SemanticMode;
use crate::provider::SemanticPredictionResult;

/// Default Gemini model for fast, battery-friendly multi-word Turkish autocomplete.
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";

/// Default Gemini Interactions v1 REST API endpoint.
pub const DEFAULT_GEMINI_BASE_URL: &str =
    "https://generativelanguage.googleapis.com/v1/interactions";

/// Default per-request timeout (ms) for Gemini Interactions v1 calls (works smoothly on battery & AC).
pub const DEFAULT_GEMINI_TIMEOUT_MS: u64 = 1500;

/// Default minimum interval (ms) between consecutive outbound Gemini HTTP requests to avoid
/// hammering the API RPM limit (especially on the Gemini free tier).
pub const DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS: u64 = 1200;

/// Default `max_output_tokens` requested from Gemini Interactions v1.
pub const DEFAULT_GEMINI_MAX_OUTPUT_TOKENS: u32 = 16;

/// System instruction guiding Gemini to return clean, 1-to-5-word Turkish continuations.
pub const GEMINI_SYSTEM_INSTRUCTION: &str = "Sen sistem genelinde çalışan bir Türkçe otomatik tamamlama motorusun. Kullanıcının yazdığı metnin hemen devamına gelecek en doğal 1 ila 5 kelimelik devamı üret. Sadece eklenecek metni yaz; tırnak, açıklama, önek tekrarı veya yeni satır ekleme. Emin değilsen boş döndür.";

/// Maximum number of words retained in a single Gemini autocomplete suggestion.
const MAX_COMPLETION_WORDS: usize = 5;

/// Maximum character count retained in a single Gemini autocomplete suggestion so inline ghost /
/// pill overlays stay crisp and readable.
const MAX_COMPLETION_CHARS: usize = 48;

/// Default confidence assigned to a validated Gemini multi-word completion so it upgrades Tier-1
/// word-boundary n-grams while remaining below high-certainty Tier-1 deasciifier/exact matches.
const GEMINI_COMPLETION_CONFIDENCE: f32 = 0.86;

/// Maximum response body size (safety cap; some model lists are larger than 1 MiB).
const MAX_RESPONSE_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Special/instruct markers that must never appear in autocomplete output.
const SPECIAL_MARKERS: &[&str] = &[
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

/// Configuration for [`CloudSemanticProvider`].
///
/// Implements a custom [`fmt::Debug`] that redacts `api_key` so credentials never leak into logs.
#[derive(Clone)]
pub struct CloudConfig {
    /// API the endpoint speaks.
    pub api: CloudApi,
    /// API key (never logged). Only a server on this computer may work without one.
    pub api_key: String,
    /// Gemini model identifier (default: `gemini-3.5-flash-lite`).
    pub model: String,
    /// Interactions v1 endpoint URL (default: `https://generativelanguage.googleapis.com/v1/interactions`).
    pub base_url: String,
    /// Per-request network timeout (default: `1500 ms`).
    pub timeout: Duration,
    /// Minimum interval between consecutive outbound Gemini HTTP calls (default: `1200 ms`).
    pub min_request_interval: Duration,
    /// Maximum recent words sent in the prompt (~40–60 words, default: `50`).
    pub prompt_window_words: usize,
    /// Maximum output tokens generated per interaction (default: `16`).
    pub max_output_tokens: u32,
    /// Minimum confidence required to surface a semantic suggestion.
    pub min_confidence: f32,
}

impl CloudConfig {
    /// Creates a [`CloudConfig`] with the given API key and recommended defaults.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            ..Self::default()
        }
    }
}

impl CloudConfig {
    /// Returns `true` if requests can be sent with this configuration.
    fn is_usable(&self) -> bool {
        !self.model.trim().is_empty()
            && (!self.api_key.trim().is_empty() || self.base_url.starts_with("http://"))
    }
}

impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            api: CloudApi::GeminiInteractions,
            api_key: String::new(),
            model: DEFAULT_GEMINI_MODEL.to_string(),
            base_url: DEFAULT_GEMINI_BASE_URL.to_string(),
            timeout: Duration::from_millis(DEFAULT_GEMINI_TIMEOUT_MS),
            min_request_interval: Duration::from_millis(DEFAULT_GEMINI_MIN_REQUEST_INTERVAL_MS),
            prompt_window_words: DEFAULT_PROMPT_WINDOW_WORDS,
            max_output_tokens: DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
            min_confidence: 0.20,
        }
    }
}

impl fmt::Debug for CloudConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key_display = if self.api_key.is_empty() {
            ""
        } else {
            "[REDACTED]"
        };
        f.debug_struct("CloudConfig")
            .field("api", &self.api)
            .field("api_key", &key_display)
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("min_request_interval", &self.min_request_interval)
            .field("prompt_window_words", &self.prompt_window_words)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("min_confidence", &self.min_confidence)
            .finish()
    }
}

/// Request body for `POST /v1/interactions` (Gemini Interactions v1 REST API).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiInteractionRequest {
    pub model: String,
    pub input: String,
    pub system_instruction: String,
    pub store: bool,
    pub generation_config: GeminiGenerationConfig,
}

/// Generation parameters for [`GeminiInteractionRequest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiGenerationConfig {
    pub max_output_tokens: u32,
    pub thinking_level: String,
    pub stop_sequences: Vec<String>,
}

impl GeminiInteractionRequest {
    /// Builds a low-latency, non-stored Interactions v1 request with `thinking_level: "minimal"`.
    pub fn for_autocomplete(model: &str, input: String, max_output_tokens: u32) -> Self {
        Self {
            model: model.to_string(),
            input,
            system_instruction: GEMINI_SYSTEM_INSTRUCTION.to_string(),
            store: false,
            generation_config: GeminiGenerationConfig {
                max_output_tokens: max_output_tokens.max(1),
                thinking_level: "minimal".to_string(),
                stop_sequences: vec!["\n".to_string()],
            },
        }
    }
}

/// Formats recent NFC typing context (~40–60 words) with an optional application domain hint
/// for the Gemini Interactions v1 `input` field.
pub fn build_gemini_input(ctx: &PromptContext, app: Option<AppCategory>) -> String {
    let cursor_text = if ctx.current_word.is_empty() {
        format!("{} ", ctx.prompt)
    } else {
        ctx.prompt.clone()
    };

    let domain_hint = match app {
        Some(AppCategory::Email) => Some("E-posta"),
        Some(AppCategory::Chat) => Some("Sohbet"),
        Some(AppCategory::Tech) => Some("Teknik/Kod"),
        Some(AppCategory::Docs) => Some("Belge"),
        Some(AppCategory::General) | None => None,
    };

    match domain_hint {
        Some(hint) => format!("[Bağlam: {hint}]\n{cursor_text}"),
        None => cursor_text,
    }
}

/// Extracts concatenated model text from a Gemini Interactions v1 JSON response.
///
/// Primary path: `.steps[]` where `type == "model_output"` -> `.content[]` where `type == "text"`
/// -> `.text`.
/// Fallback path (forward/beta compatibility): `.outputs[]` where `type == "text"` -> `.text`.
pub fn extract_gemini_response_text(body: &[u8]) -> Result<String, CoreError> {
    let value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| CoreError::Serialization(format!("invalid Gemini Interactions JSON: {e}")))?;

    let mut out = String::new();

    if let Some(steps) = value.get("steps").and_then(|v| v.as_array()) {
        for step in steps {
            if step.get("type").and_then(|v| v.as_str()) != Some("model_output") {
                continue;
            }
            if let Some(contents) = step.get("content").and_then(|v| v.as_array()) {
                for item in contents {
                    if item.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            out.push_str(t);
                        }
                    }
                }
            }
        }
    }

    if out.is_empty() {
        if let Some(outputs) = value.get("outputs").and_then(|v| v.as_array()) {
            for item in outputs {
                if item.get("type").and_then(|v| v.as_str()) == Some("text") {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Sanitizes raw Gemini completion text into a clean NFC Turkish continuation (1–5 words,
/// <= 48 chars), stripping quotes, newlines, special markers, and accidental prefix echoes,
/// and enforcing Turkish-aware casing via [`preserve_turkish_case`].
pub fn sanitize_gemini_completion(
    raw: &str,
    context_key: &str,
    current_word: &str,
) -> Option<String> {
    if raw.is_empty() {
        return None;
    }

    let mut cleaned = raw.to_string();
    for marker in SPECIAL_MARKERS {
        if let Some(idx) = cleaned.find(marker) {
            cleaned.truncate(idx);
        }
    }
    if cleaned.contains("<|") || cleaned.contains("|>") {
        return None;
    }

    let had_leading_space = cleaned.chars().next().is_some_and(char::is_whitespace);

    // Repair mojibake, normalize apostrophes, and convert to Unicode NFC.
    let nfc: String = normalize_apostrophes(&repair_mojibake(&cleaned))
        .nfc()
        .collect();

    // Take the first non-empty line only.
    let first_line = nfc
        .split(['\n', '\r'])
        .map(str::trim)
        .find(|line| !line.is_empty())?;

    // Strip surrounding quotes / backticks / guillemets that models occasionally wrap output in.
    let unquoted = strip_surrounding_quotes(first_line).trim();
    if unquoted.is_empty() {
        return None;
    }

    // Collapse internal whitespace runs to single spaces and strip control chars.
    let collapsed = collapse_spaces_no_ctrl(unquoted);
    if collapsed.is_empty() {
        return None;
    }

    let final_text = if current_word.is_empty() {
        // Word boundary: strip accidental echo of the last 1–2 words of `context_key`.
        let stripped = strip_context_prefix_echo(&collapsed, context_key);
        if stripped.is_empty() {
            return None;
        }
        stripped
    } else {
        // Mid-word: align completion with `current_word` using Turkish-aware case preservation.
        align_midword_completion(&collapsed, current_word, had_leading_space)?
    };

    let capped = cap_words_and_chars(&final_text, MAX_COMPLETION_WORDS, MAX_COMPLETION_CHARS)?;
    if !capped.chars().any(char::is_alphabetic) {
        return None;
    }

    // Never return a completion identical to `current_word` (would produce an empty suffix).
    if !current_word.is_empty() && tr_to_lowercase(&capped) == tr_to_lowercase(current_word) {
        return None;
    }

    Some(capped)
}

/// Extracts [`SemanticCandidate`]s from a raw Gemini response string.
pub fn extract_gemini_candidates(
    raw_text: &str,
    context_key: &str,
    current_word: &str,
) -> Vec<SemanticCandidate> {
    let Some(phrase) = sanitize_gemini_completion(raw_text, context_key, current_word) else {
        return Vec::new();
    };
    vec![SemanticCandidate {
        word: phrase,
        confidence: GEMINI_COMPLETION_CONFIDENCE,
    }]
}

fn strip_surrounding_quotes(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        let next = if let Some(inner) = trimmed
            .strip_prefix('"')
            .and_then(|x| x.strip_suffix('"'))
        {
            inner
        } else if let Some(inner) = trimmed
            .strip_prefix('\'')
            .and_then(|x| x.strip_suffix('\''))
        {
            inner
        } else if let Some(inner) = trimmed
            .strip_prefix('`')
            .and_then(|x| x.strip_suffix('`'))
        {
            inner
        } else if let Some(inner) = trimmed
            .strip_prefix('«')
            .and_then(|x| x.strip_suffix('»'))
        {
            inner
        } else if let Some(inner) = trimmed
            .strip_prefix('“')
            .and_then(|x| x.strip_suffix('”'))
        {
            inner
        } else {
            // Also trim unmatched leading/trailing double-quotes or backticks.
            trimmed.trim_matches(|c| matches!(c, '"' | '`' | '«' | '»' | '“' | '”'))
        };

        if next == s {
            return next;
        }
        s = next;
    }
}

fn collapse_spaces_no_ctrl(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Strips accidental repetition of the final 1–2 words of `context_key` from the start of
/// `completion` (e.g., context `"Çok teşekkür"` + model `"teşekkür ederim"` -> `"ederim"`).
fn strip_context_prefix_echo(completion: &str, context_key: &str) -> String {
    let ctx_words: Vec<&str> = context_key.split_whitespace().collect();
    if ctx_words.is_empty() {
        return completion.to_string();
    }

    let comp_words: Vec<&str> = completion.split_whitespace().collect();
    if comp_words.is_empty() {
        return String::new();
    }

    // Check 2-word echo first, then 1-word echo, using Turkish-aware lowercasing.
    for echo_len in [2usize, 1usize] {
        if ctx_words.len() >= echo_len && comp_words.len() > echo_len {
            let ctx_tail = &ctx_words[ctx_words.len() - echo_len..];
            let comp_head = &comp_words[..echo_len];
            let matches = ctx_tail
                .iter()
                .zip(comp_head.iter())
                .all(|(a, b)| tr_to_lowercase(a) == tr_to_lowercase(b));
            if matches {
                return comp_words[echo_len..].join(" ");
            }
        }
    }

    completion.to_string()
}

/// Aligns a mid-word completion with `current_word` using Turkish-aware case preservation.
fn align_midword_completion(
    completion: &str,
    current_word: &str,
    had_leading_space: bool,
) -> Option<String> {
    let cur_lower = tr_to_lowercase(current_word);
    let comp_lower = tr_to_lowercase(completion);

    // Case 1: Model returned the full word (plus optional following words), starting with current_word.
    if comp_lower.starts_with(&cur_lower) && comp_lower != cur_lower {
        let mut parts = completion.splitn(2, ' ');
        let first_word = parts.next()?;
        let rest = parts.next();
        let cased_first = preserve_turkish_case(current_word, first_word);
        return Some(match rest {
            Some(r) if !r.trim().is_empty() => format!("{cased_first} {}", r.trim()),
            _ => cased_first,
        });
    }

    // If model emitted a leading space and did NOT start with current_word, it skipped the partial word.
    if had_leading_space {
        return None;
    }

    // Case 2: Model returned only the remaining suffix (e.g. "aba nasılsınız" for "merh").
    let mut parts = completion.splitn(2, ' ');
    let first_part = parts.next()?;
    let rest = parts.next();
    let joined_first = format!("{current_word}{first_part}");
    let cased_first = preserve_turkish_case(current_word, &joined_first);
    Some(match rest {
        Some(r) if !r.trim().is_empty() => format!("{cased_first} {}", r.trim()),
        _ => cased_first,
    })
}

/// Caps `text` to at most `max_words` words and `max_chars` Unicode scalar values on a clean word
/// boundary.
fn cap_words_and_chars(text: &str, max_words: usize, max_chars: usize) -> Option<String> {
    let mut out = String::new();
    let mut char_count = 0usize;

    for word in text.split_whitespace().take(max_words) {
        let w_chars = word.chars().count();
        let needed = if out.is_empty() { w_chars } else { w_chars + 1 };
        if char_count + needed > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
            char_count += 1;
        }
        out.push_str(word);
        char_count += w_chars;
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Parsed URL target for the Gemini HTTP/HTTPS client.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    is_https: bool,
    host: String,
    port: u16,
    path: String,
}

impl ParsedEndpoint {
    fn parse(url: &str) -> Result<Self, CoreError> {
        let trimmed = url.trim();
        let (is_https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = trimmed.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(CoreError::InvalidFormat(format!(
                "Gemini base_url must start with https:// or http:// (got '{trimmed}')"
            )));
        };

        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx..].to_string()),
            None => (rest, "/".to_string()),
        };

        if authority.is_empty() {
            return Err(CoreError::InvalidFormat(
                "Gemini base_url missing host".into(),
            ));
        }

        let default_port = if is_https { 443 } else { 80 };
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p_str)) if !h.is_empty() => {
                let p = p_str.parse::<u16>().map_err(|_| {
                    CoreError::InvalidFormat(format!("invalid port in Gemini base_url: '{p_str}'"))
                })?;
                (h.to_string(), p)
            }
            _ => (authority.to_string(), default_port),
        };
        if !is_https && host != "localhost" && host != "127.0.0.1" {
            return Err(CoreError::InvalidFormat(
                "http:// is only allowed for a server on this computer; use https://".into(),
            ));
        }

        Ok(Self {
            is_https,
            host,
            port,
            path,
        })
    }
}

/// In-process test fallback handler signature `(path, headers_map, body) -> (status, resp_body, delay)`.
#[cfg(test)]
type GeminiMockHandler =
    Arc<dyn Fn(&str, &HashMap<String, String>, &str) -> (u16, String, Duration) + Send + Sync>;

#[cfg(test)]
fn gemini_mock_registry() -> &'static Mutex<HashMap<u16, GeminiMockHandler>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u16, GeminiMockHandler>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(test)]
fn register_gemini_test_handler(port: u16, handler: GeminiMockHandler) {
    if let Ok(mut map) = gemini_mock_registry().lock() {
        map.insert(port, handler);
    }
}

#[cfg(test)]
fn unregister_gemini_test_handler(port: u16) {
    if let Ok(mut map) = gemini_mock_registry().lock() {
        map.remove(&port);
    }
}

#[cfg(windows)]
mod winhttp_transport {
    use std::ffi::c_void;
    use std::time::Duration;

    use core_types::CoreError;
    use windows::core::{w, PCWSTR};
    use windows::Win32::Networking::WinHttp::{
        WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryDataAvailable,
        WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest,
        WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_SECURE,
        WINHTTP_OPEN_REQUEST_FLAGS, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
    };

    use super::{Method, ParsedEndpoint, MAX_RESPONSE_BODY_BYTES};

    struct WinHttpHandle(*mut c_void);

    impl WinHttpHandle {
        fn new(raw: *mut c_void) -> Option<Self> {
            if raw.is_null() {
                None
            } else {
                Some(Self(raw))
            }
        }

        fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Handle was returned by a WinHttpOpen* / WinHttpConnect call and is owned exclusively.
                let _ = unsafe { WinHttpCloseHandle(self.0) };
                self.0 = std::ptr::null_mut();
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Persistent WinHTTP session + connection handle pair that reuses TLS keep-alive sockets
    /// across autocomplete requests on the worker thread.
    pub(super) struct PersistentWinHttpClient {
        _session: WinHttpHandle,
        connection: WinHttpHandle,
        path_wide: Vec<u16>,
        is_https: bool,
    }

    impl PersistentWinHttpClient {
        pub(super) fn connect(endpoint: &ParsedEndpoint) -> Result<Self, CoreError> {
            // SAFETY: WinHttpOpen initializes a synchronous WinHTTP session with static wide user-agent.
            let session_raw = unsafe {
                WinHttpOpen(
                    w!("tr-autocomplete/0.1"),
                    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                )
            };
            let session = WinHttpHandle::new(session_raw).ok_or_else(|| {
                CoreError::Platform(format!(
                    "WinHttpOpen failed: {}",
                    std::io::Error::last_os_error()
                ))
            })?;

            let host_wide = to_wide_null(&endpoint.host);
            // SAFETY: session is valid and host_wide is NUL-terminated UTF-16.
            let conn_raw = unsafe {
                WinHttpConnect(session.raw(), PCWSTR(host_wide.as_ptr()), endpoint.port, 0)
            };
            let connection = WinHttpHandle::new(conn_raw).ok_or_else(|| {
                CoreError::Platform(format!(
                    "WinHttpConnect failed: {}",
                    std::io::Error::last_os_error()
                ))
            })?;

            Ok(Self {
                _session: session,
                connection,
                path_wide: to_wide_null(&endpoint.path),
                is_https: endpoint.is_https,
            })
        }

        pub(super) fn send(
            &self,
            method: Method,
            headers: &str,
            body: &[u8],
            timeout: Duration,
        ) -> Result<(u16, Vec<u8>), CoreError> {
            let flags = if self.is_https {
                WINHTTP_FLAG_SECURE
            } else {
                WINHTTP_OPEN_REQUEST_FLAGS(0)
            };

            // SAFETY: connection handle and NUL-terminated wide strings are valid.
            let req_raw = unsafe {
                WinHttpOpenRequest(
                    self.connection.raw(),
                    match method {
                        Method::Get => w!("GET"),
                        Method::Post => w!("POST"),
                    },
                    PCWSTR(self.path_wide.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    std::ptr::null(),
                    flags,
                )
            };
            let request = WinHttpHandle::new(req_raw).ok_or_else(|| {
                CoreError::Platform(format!(
                    "WinHttpOpenRequest failed: {}",
                    std::io::Error::last_os_error()
                ))
            })?;

            let timeout_ms = timeout.as_millis().clamp(1, i32::MAX as u128) as i32;
            // SAFETY: request handle is valid; sets resolve/connect/send/receive timeouts.
            let _ = unsafe {
                WinHttpSetTimeouts(request.raw(), timeout_ms, timeout_ms, timeout_ms, timeout_ms)
            };

            let headers_wide: Vec<u16> = headers.encode_utf16().collect();
            let body_len = u32::try_from(body.len())
                .map_err(|_| CoreError::InvalidFormat("request body too large".into()))?;

            // SAFETY: request is valid; headers_wide and body buffers remain alive for the call.
            unsafe {
                WinHttpSendRequest(
                    request.raw(),
                    Some(&headers_wide),
                    (!body.is_empty()).then_some(body.as_ptr() as *const c_void),
                    body_len,
                    body_len,
                    0,
                )
            }
            .map_err(map_winhttp_err)?;

            // SAFETY: request was sent successfully above.
            unsafe { WinHttpReceiveResponse(request.raw(), std::ptr::null_mut()) }
                .map_err(map_winhttp_err)?;

            let mut status_code: u32 = 0;
            let mut status_len: u32 = std::mem::size_of::<u32>() as u32;
            // SAFETY: status_code is a valid u32 buffer matching status_len.
            unsafe {
                WinHttpQueryHeaders(
                    request.raw(),
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    PCWSTR::null(),
                    Some(&mut status_code as *mut u32 as *mut c_void),
                    &mut status_len,
                    std::ptr::null_mut(),
                )
            }
            .map_err(map_winhttp_err)?;

            let mut resp_body = Vec::with_capacity(1024);
            loop {
                let mut available: u32 = 0;
                // SAFETY: request has received response headers.
                unsafe { WinHttpQueryDataAvailable(request.raw(), &mut available) }
                    .map_err(map_winhttp_err)?;
                if available == 0 {
                    break;
                }
                let remaining_cap = MAX_RESPONSE_BODY_BYTES.saturating_sub(resp_body.len());
                if remaining_cap == 0 {
                    break;
                }
                let to_read = (available as usize).min(remaining_cap);
                let mut chunk = vec![0u8; to_read];
                let mut bytes_read: u32 = 0;
                // SAFETY: chunk has at least `to_read` writable bytes.
                unsafe {
                    WinHttpReadData(
                        request.raw(),
                        chunk.as_mut_ptr() as *mut c_void,
                        to_read as u32,
                        &mut bytes_read,
                    )
                }
                .map_err(map_winhttp_err)?;
                if bytes_read == 0 {
                    break;
                }
                resp_body.extend_from_slice(&chunk[..bytes_read as usize]);
            }

            Ok((status_code as u16, resp_body))
        }
    }

    fn map_winhttp_err(err: windows::core::Error) -> CoreError {
        let code = err.code().0 as u32;
        // ERROR_WINHTTP_TIMEOUT = 12002 (0x2EE2), HRESULT_FROM_WIN32(12002) = 0x80072EE2.
        if (code & 0xFFFF) == 12002 {
            return CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "WinHTTP request timed out",
            ));
        }
        CoreError::Platform(format!("WinHTTP request failed: {err}"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    Get,
    Post,
}

/// HTTP(S) connection to one endpoint, owned by the thread that uses it.
pub(crate) struct HttpTransport {
    endpoint: ParsedEndpoint,
    #[cfg(windows)]
    winhttp: Option<winhttp_transport::PersistentWinHttpClient>,
    #[cfg(target_os = "macos")]
    session: Option<crate::mac_http::HttpsSession>,
}

impl HttpTransport {
    pub(crate) fn new(base_url: &str) -> Result<Self, CoreError> {
        let endpoint = ParsedEndpoint::parse(base_url)?;
        Ok(Self {
            endpoint,
            #[cfg(windows)]
            winhttp: None,
            #[cfg(target_os = "macos")]
            session: None,
        })
    }

    /// Sends one request. `headers` is a list of `Name: value\r\n` lines.
    pub(crate) fn send(
        &mut self,
        method: Method,
        headers: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<(u16, Vec<u8>), CoreError> {
        if self.endpoint.is_https {
            #[cfg(windows)]
            {
                if self.winhttp.is_none() {
                    self.winhttp =
                        Some(winhttp_transport::PersistentWinHttpClient::connect(&self.endpoint)?);
                }
                let res = self
                    .winhttp
                    .as_ref()
                    .unwrap()
                    .send(method, headers, body, timeout);
                if res.is_err() {
                    // Drop persistent handle on error so next request reconnects cleanly.
                    self.winhttp = None;
                }
                return res;
            }
            #[cfg(target_os = "macos")]
            {
                let ParsedEndpoint { host, port, path, .. } = &self.endpoint;
                let url = format!("https://{host}:{port}{path}");
                return self
                    .session
                    .get_or_insert_with(crate::mac_http::HttpsSession::new)
                    .send(&url, matches!(method, Method::Post), headers, body, timeout);
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                let _ = (method, headers, body, timeout);
                return Err(CoreError::Platform("HTTPS is not supported on this system".into()));
            }
        }

        // Plain HTTP is only ever used for a server on this computer (see `ParsedEndpoint::parse`).
        send_plain_http(&self.endpoint, method, headers, body, timeout)
    }
}

fn send_plain_http(
    endpoint: &ParsedEndpoint,
    method: Method,
    request_headers: &str,
    body: &[u8],
    timeout: Duration,
) -> Result<(u16, Vec<u8>), CoreError> {
    let deadline = Instant::now() + timeout;
    let ip = if endpoint.host == "localhost" || endpoint.host == "127.0.0.1" {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        endpoint
            .host
            .parse::<IpAddr>()
            .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST))
    };
    let addr = SocketAddr::new(ip, endpoint.port);

    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        #[cfg(test)]
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            let handler_opt = gemini_mock_registry()
                .lock()
                .ok()
                .and_then(|map| map.get(&endpoint.port).cloned());
            if let Some(handler) = handler_opt {
                let mut headers = HashMap::new();
                for (name, value) in request_headers.lines().filter_map(|l| l.split_once(':')) {
                    headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
                }
                let body_str = String::from_utf8_lossy(body);
                let (status, resp_body, delay) = handler(&endpoint.path, &headers, &body_str);
                if !delay.is_zero() {
                    if delay > timeout {
                        thread::sleep(timeout);
                        return Err(CoreError::Io(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "HTTP response deadline exceeded",
                        )));
                    }
                    thread::sleep(delay);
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

    let header = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
        match method {
            Method::Get => "GET",
            Method::Post => "POST",
        },
        endpoint.path,
        endpoint.host,
        endpoint.port,
        request_headers,
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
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
            if let Some(pos) = raw_resp.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4) {
                header_end = Some(pos);
                expected_content_len = parse_content_length(&raw_resp[..pos]);
            }
        }

        if let (Some(h_end), Some(c_len)) = (header_end, expected_content_len) {
            if raw_resp.len() >= h_end + c_len {
                break;
            }
        }
        if raw_resp.len() >= MAX_RESPONSE_BODY_BYTES {
            break;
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
    let body_bytes = match expected_content_len {
        Some(c_len) => raw_body[..c_len.min(raw_body.len())].to_vec(),
        None if is_chunked(&header_str) => decode_chunked(raw_body),
        None => raw_body.to_vec(),
    };

    Ok((status_code, body_bytes))
}

fn is_chunked(header_str: &str) -> bool {
    header_str.lines().any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.trim().eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
        })
    })
}

/// Joins the chunks of a `Transfer-Encoding: chunked` body, stopping at the first damaged one.
fn decode_chunked(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    while let Some(eol) = raw.windows(2).position(|w| w == b"\r\n") {
        let size = std::str::from_utf8(&raw[..eol])
            .ok()
            .and_then(|s| usize::from_str_radix(s.split(';').next()?.trim(), 16).ok());
        let rest = &raw[eol + 2..];
        match size {
            Some(n) if n > 0 && n <= rest.len() => {
                out.extend_from_slice(&rest[..n]);
                raw = rest.get(n + 2..).unwrap_or_default();
            }
            _ => break,
        }
    }
    out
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

/// Cached next-word / multi-word candidate shortlist for the active word slot.
#[derive(Debug, Clone, Default)]
struct CachedShortlist {
    context_key: String,
    candidates: Vec<SemanticCandidate>,
}

struct GeminiWorkerRequest {
    generation_id: u64,
    context: PromptContext,
    app: Option<AppCategory>,
    reply_tx: Option<Sender<Option<SemanticPredictionResult>>>,
}

enum GeminiWorkerCommand {
    Predict(GeminiWorkerRequest),
    Shutdown,
}

/// Non-blocking Phase-2 Gemini Interactions v1 semantic autocomplete provider.
///
/// Works on both battery and AC power with zero local GPU load.
pub struct CloudSemanticProvider {
    config: CloudConfig,
    mode: Arc<AtomicU8>,
    generation_id: Arc<AtomicU64>,
    healthy: Arc<AtomicBool>,
    shortlist_cache: Arc<Mutex<CachedShortlist>>,
    cmd_tx: Sender<GeminiWorkerCommand>,
    res_rx: Receiver<SemanticPredictionResult>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for CloudSemanticProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudSemanticProvider")
            .field("config", &self.config)
            .field("mode", &self.mode())
            .field("healthy", &self.is_healthy())
            .field("generation_id", &self.current_generation_id())
            .finish()
    }
}

impl CloudSemanticProvider {
    /// Spawns a new [`CloudSemanticProvider`] with a dedicated background worker thread.
    pub fn new(config: CloudConfig) -> Self {
        let (cmd_tx, cmd_rx) = unbounded::<GeminiWorkerCommand>();
        let (res_tx, res_rx) = unbounded::<SemanticPredictionResult>();

        let has_key = config.is_usable();
        let initial_mode = if has_key {
            SemanticMode::Gemini
        } else {
            SemanticMode::Off
        };
        let mode = Arc::new(AtomicU8::new(initial_mode as u8));
        let generation_id = Arc::new(AtomicU64::new(0));
        let healthy = Arc::new(AtomicBool::new(has_key));
        let shortlist_cache = Arc::new(Mutex::new(CachedShortlist::default()));

        let worker_cfg = config.clone();
        let worker_mode = Arc::clone(&mode);
        let worker_gen = Arc::clone(&generation_id);
        let worker_healthy = Arc::clone(&healthy);
        let worker_cache = Arc::clone(&shortlist_cache);

        let handle = thread::Builder::new()
            .name("tr-autocomplete-gemini-worker".to_string())
            .spawn(move || {
                run_gemini_worker_loop(
                    worker_cfg,
                    worker_mode,
                    worker_gen,
                    worker_healthy,
                    worker_cache,
                    cmd_rx,
                    res_tx,
                );
            })
            .expect("failed to spawn Gemini semantic worker thread");

        Self {
            config,
            mode,
            generation_id,
            healthy,
            shortlist_cache,
            cmd_tx,
            res_rx,
            worker_handle: Mutex::new(Some(handle)),
        }
    }

    /// Returns the configured Gemini model name.
    #[inline]
    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Returns the currently active [`SemanticMode`] (`Gemini` or `Off`).
    #[inline]
    pub fn mode(&self) -> SemanticMode {
        SemanticMode::from_u8(self.mode.load(Ordering::Acquire))
    }

    /// Updates the [`SemanticMode`] at runtime (`Off` disables calls; any enabled mode activates Gemini).
    pub fn set_mode(&self, new_mode: SemanticMode) {
        let normalized = if new_mode == SemanticMode::Off {
            SemanticMode::Off
        } else {
            SemanticMode::Gemini
        };
        self.mode.store(normalized as u8, Ordering::Release);
        if normalized == SemanticMode::Off {
            self.cancel_pending();
            self.clear_shortlist_cache();
        }
    }

    /// Toggles Gemini semantic predictions between enabled (`Gemini`) and disabled (`Off`).
    pub fn toggle_enabled(&self) -> bool {
        let next = if self.mode() == SemanticMode::Off {
            SemanticMode::Gemini
        } else {
            SemanticMode::Off
        };
        self.set_mode(next);
        next != SemanticMode::Off
    }

    /// Returns `true` if Gemini is enabled (works on both battery and AC power!).
    #[inline]
    pub fn is_power_permitted(&self) -> bool {
        self.mode() != SemanticMode::Off && !self.config.api_key.trim().is_empty()
    }

    /// Returns `true` if the Gemini endpoint has not failed its most recent request.
    #[inline]
    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    /// Returns `true` if Gemini is both enabled and healthy.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.is_power_permitted() && self.is_healthy()
    }

    /// Returns the current monotonic `generation_id`.
    #[inline]
    pub fn current_generation_id(&self) -> u64 {
        self.generation_id.load(Ordering::Acquire)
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

    /// Clears the cached candidate shortlist.
    pub fn clear_shortlist_cache(&self) {
        if let Ok(mut guard) = self.shortlist_cache.lock() {
            guard.context_key.clear();
            guard.candidates.clear();
        }
    }

    /// Looks up the cached candidate shortlist for `state`'s current word slot and filters it
    /// by `state.current_word()` prefix with zero extra API calls.
    pub fn suggest_from_cached_shortlist(&self, state: &InputState) -> Option<Suggestion> {
        if !self.is_power_permitted() {
            return None;
        }
        let ctx = build_prompt_context(state, self.config.prompt_window_words)?;
        let guard = self.shortlist_cache.lock().ok()?;
        if guard.context_key != ctx.context_key || guard.candidates.is_empty() {
            return None;
        }

        for cand in &guard.candidates {
            if cand.confidence < self.config.min_confidence {
                continue;
            }
            if let Some(sug) = cand.to_suggestion_for_prefix(&ctx.current_word) {
                return Some(sug);
            }
        }
        None
    }

    /// Returns a snapshot of the cached shortlist for `context_key`, if available.
    pub fn cached_shortlist_for(&self, context_key: &str) -> Vec<SemanticCandidate> {
        let Ok(guard) = self.shortlist_cache.lock() else {
            return Vec::new();
        };
        if guard.context_key == context_key {
            guard.candidates.clone()
        } else {
            Vec::new()
        }
    }

    /// Enqueues a non-blocking prediction request on the Gemini worker thread with
    /// latest-request-wins cancellation.
    pub fn request_prediction(&self, state: &InputState) -> Option<u64> {
        self.request_prediction_for_app(state, None)
    }

    /// Enqueues a non-blocking prediction request with an optional [`AppCategory`] domain hint.
    pub fn request_prediction_for_app(
        &self,
        state: &InputState,
        app: Option<AppCategory>,
    ) -> Option<u64> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, self.config.prompt_window_words)?;
        let gen_id = self.generation_id.fetch_add(1, Ordering::AcqRel) + 1;

        let req = GeminiWorkerRequest {
            generation_id: gen_id,
            context,
            app,
            reply_tx: None,
        };
        self.cmd_tx.send(GeminiWorkerCommand::Predict(req)).ok()?;
        Some(gen_id)
    }

    /// Polls `res_rx` without blocking, dropping stale results whose `generation_id` is older
    /// than `self.current_generation_id()` or whose `buffer_snapshot` no longer matches.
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
                    active_gen, "Dropped stale Gemini result (superseded generation_id)"
                );
                continue;
            }
            if res.buffer_snapshot != current_buf {
                debug!("Dropped stale Gemini result (InputState buffer changed since request)");
                continue;
            }
            latest_valid = Some(res);
        }

        if !self.is_power_permitted() {
            return None;
        }
        latest_valid
    }

    /// Executes a prediction request and waits up to `config.timeout` for the worker result.
    pub fn predict_sync(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        self.predict_sync_for_app(state, None)
    }

    /// Executes a prediction request with an optional [`AppCategory`] hint and waits up to
    /// `config.timeout`.
    pub fn predict_sync_for_app(
        &self,
        state: &InputState,
        app: Option<AppCategory>,
    ) -> Option<SemanticPredictionResult> {
        if !self.is_power_permitted() {
            return None;
        }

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
        let req = GeminiWorkerRequest {
            generation_id: gen_id,
            context,
            app,
            reply_tx: Some(reply_tx),
        };
        self.cmd_tx.send(GeminiWorkerCommand::Predict(req)).ok()?;

        let wait_budget = self.config.timeout + Duration::from_millis(25);
        match reply_rx.recv_timeout(wait_budget) {
            Ok(Some(res)) if res.generation_id == self.current_generation_id() => Some(res),
            _ => None,
        }
    }

    /// Gracefully stops the background Gemini worker thread.
    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(GeminiWorkerCommand::Shutdown);
        if let Ok(mut guard) = self.worker_handle.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for CloudSemanticProvider {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl SemanticProvider for CloudSemanticProvider {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        app: AppCategory,
        _deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        Box::pin(async move {
            self.predict_sync_for_app(state, Some(app))
                .and_then(|res| res.suggestion)
        })
    }
}

/// Returns the exponential HTTP 429 cooldown duration for `step` (5s -> 15s -> 30s cap).
const fn rate_limit_backoff_for_step(step: u32) -> Duration {
    match step {
        0 => Duration::from_secs(5),
        1 => Duration::from_secs(15),
        _ => Duration::from_secs(30),
    }
}

fn run_gemini_worker_loop(
    config: CloudConfig,
    mode: Arc<AtomicU8>,
    generation_id: Arc<AtomicU64>,
    healthy: Arc<AtomicBool>,
    shortlist_cache: Arc<Mutex<CachedShortlist>>,
    cmd_rx: Receiver<GeminiWorkerCommand>,
    res_tx: Sender<SemanticPredictionResult>,
) {
    let mut transport = match HttpTransport::new(&config.base_url) {
        Ok(t) => t,
        Err(err) => {
            warn!(error = %err, base_url = %config.base_url, "Invalid Gemini base_url; worker exiting");
            healthy.store(false, Ordering::Release);
            return;
        }
    };

    let idle_tick = Duration::from_millis(250);
    let mut last_request_at: Option<Instant> = None;
    let mut rate_limit_until: Option<Instant> = None;
    let mut rate_limit_step: u32 = 0;
    let headers = config.api.headers(&config.api_key);
    let mut request_form = RequestForm::default();

    loop {
        let first_cmd = match cmd_rx.recv_timeout(idle_tick) {
            Ok(cmd) => Some(cmd),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };

        let mut latest_predict: Option<GeminiWorkerRequest> = None;
        let mut should_shutdown = false;

        if let Some(cmd) = first_cmd {
            match cmd {
                GeminiWorkerCommand::Predict(req) => latest_predict = Some(req),
                GeminiWorkerCommand::Shutdown => should_shutdown = true,
            }
        }

        // Latest-request-wins drain: drop superseded requests immediately without network calls.
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                GeminiWorkerCommand::Predict(req) => {
                    if let Some(prev) = latest_predict.replace(req) {
                        if let Some(tx) = prev.reply_tx {
                            let _ = tx.send(None);
                        }
                    }
                }
                GeminiWorkerCommand::Shutdown => {
                    should_shutdown = true;
                    break;
                }
            }
        }

        if should_shutdown {
            healthy.store(false, Ordering::Release);
            break;
        }

        let Some(req) = latest_predict else {
            continue;
        };

        if SemanticMode::from_u8(mode.load(Ordering::Acquire)) == SemanticMode::Off
            || !config.is_usable()
        {
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        if req.generation_id != generation_id.load(Ordering::Acquire) {
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let now = Instant::now();
        if let Some(until) = rate_limit_until {
            if now < until {
                debug!(
                    remaining_ms = until.saturating_duration_since(now).as_millis(),
                    "Skipping Gemini request during HTTP 429 rate-limit cooldown"
                );
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
                continue;
            }
            rate_limit_until = None;
        }

        if !config.min_request_interval.is_zero() {
            if let Some(last_at) = last_request_at {
                let since_last = now.saturating_duration_since(last_at);
                if since_last < config.min_request_interval {
                    debug!(
                        since_last_ms = since_last.as_millis(),
                        min_interval_ms = config.min_request_interval.as_millis(),
                        "Throttling Gemini request (min_request_interval not yet elapsed)"
                    );
                    if let Some(tx) = req.reply_tx {
                        let _ = tx.send(None);
                    }
                    continue;
                }
            }
        }

        let input_text = build_gemini_input(&req.context, req.app);
        let payload = match config.api.request_body(
            &config.model,
            &input_text,
            config.max_output_tokens,
            request_form,
        ) {
            Ok(p) => p,
            Err(err) => {
                warn!(error = %err, "Failed to serialize the completion request");
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
                continue;
            }
        };

        let start = Instant::now();
        last_request_at = Some(start);
        let resp_res = transport.send(Method::Post, &headers, &payload, config.timeout);
        let elapsed = start.elapsed();

        if elapsed > config.timeout {
            debug!(
                elapsed_ms = elapsed.as_millis(),
                budget_ms = config.timeout.as_millis(),
                "Dropped Gemini response exceeding timeout"
            );
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let (status, body) = match resp_res {
            Ok(pair) => pair,
            Err(err) => {
                if is_timeout_error(&err) {
                    debug!(
                        error = %err,
                        budget_ms = config.timeout.as_millis(),
                        "Gemini Interactions v1 request timed out"
                    );
                } else {
                    warn!(error = %err, model = %config.model, "Gemini Interactions v1 request failed");
                    healthy.store(false, Ordering::Release);
                }
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
                continue;
            }
        };

        if status == 429 {
            let backoff = rate_limit_backoff_for_step(rate_limit_step);
            rate_limit_step = rate_limit_step.saturating_add(1);
            rate_limit_until = Some(Instant::now() + backoff);
            warn!(
                status,
                backoff_secs = backoff.as_secs(),
                model = %config.model,
                "Gemini API rate-limited (HTTP 429); backing off outbound requests for {}s (Tier-1 remains active)",
                backoff.as_secs()
            );
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        if status != 200 {
            warn!(
                status,
                model = %config.model,
                "Completion API returned a non-200 HTTP status"
            );
            // Models differ in which optional fields they accept; the next request uses the
            // following form until one works.
            if matches!(status, 400 | 422) {
                if let Some(next) = request_form.next() {
                    request_form = next;
                    last_request_at = None;
                }
            }
            if status == 401 || status == 403 {
                healthy.store(false, Ordering::Release);
            }
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        rate_limit_step = 0;
        rate_limit_until = None;
        healthy.store(true, Ordering::Release);

        // Drop stale result if a newer keystroke incremented generation_id while in-flight.
        if req.generation_id != generation_id.load(Ordering::Acquire) {
            debug!(
                req_gen = req.generation_id,
                cur_gen = generation_id.load(Ordering::Acquire),
                "Dropped stale Gemini response after inference"
            );
            if let Some(tx) = req.reply_tx {
                let _ = tx.send(None);
            }
            continue;
        }

        let raw_text = match config.api.response_text(&body) {
            Ok(t) => t,
            Err(err) => {
                warn!(error = %err, "Failed to parse the completion response");
                if let Some(tx) = req.reply_tx {
                    let _ = tx.send(None);
                }
                continue;
            }
        };

        let candidates = extract_gemini_candidates(
            &raw_text,
            &req.context.context_key,
            &req.context.current_word,
        );

        if !candidates.is_empty() {
            if let Ok(mut guard) = shortlist_cache.lock() {
                if guard.context_key != req.context.context_key || req.context.current_word.is_empty()
                {
                    guard.context_key = req.context.context_key.clone();
                    guard.candidates = candidates.clone();
                } else {
                    for c in &candidates {
                        let c_low = tr_to_lowercase(&c.word);
                        if !guard
                            .candidates
                            .iter()
                            .any(|existing| tr_to_lowercase(&existing.word) == c_low)
                        {
                            guard.candidates.push(c.clone());
                        }
                    }
                }
            }
        }

        let suggestion = candidates
            .iter()
            .filter(|c| c.confidence >= config.min_confidence)
            .find_map(|c| c.to_suggestion_for_prefix(&req.context.current_word));

        let result = SemanticPredictionResult {
            generation_id: req.generation_id,
            context_key: req.context.context_key,
            buffer_snapshot: req.context.buffer_snapshot,
            suggestion,
            shortlist: candidates,
            latency_us: elapsed.as_micros() as u64,
        };

        if let Some(tx) = req.reply_tx {
            let _ = tx.send(Some(result));
        } else {
            let _ = res_tx.send(result);
        }
    }
}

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
    use core_types::SuggestionSource;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    struct FakeGeminiServer {
        port: u16,
        stop: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
        handle: Option<JoinHandle<()>>,
    }

    impl FakeGeminiServer {
        fn spawn<F>(handler: F) -> Self
        where
            F: Fn(&str, &HashMap<String, String>, &str) -> (u16, String, Duration)
                + Send
                + Sync
                + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            listener
                .set_nonblocking(true)
                .expect("set_nonblocking on fake gemini server");
            let port = listener.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let calls = Arc::new(AtomicUsize::new(0));
            let handler: GeminiMockHandler = Arc::new(handler);

            let reg_calls = Arc::clone(&calls);
            let reg_handler = Arc::clone(&handler);
            register_gemini_test_handler(
                port,
                Arc::new(move |path, headers, body| {
                    reg_calls.fetch_add(1, Ordering::AcqRel);
                    reg_handler(path, headers, body)
                }),
            );

            let stop_flag = Arc::clone(&stop);
            let calls_counter = Arc::clone(&calls);
            let handle = thread::spawn(move || {
                while !stop_flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                            let mut raw = Vec::with_capacity(4096);
                            let mut buf = [0u8; 4096];
                            let mut header_end: Option<usize> = None;
                            let mut content_len: usize = 0;

                            loop {
                                match stream.read(&mut buf) {
                                    Ok(0) => break,
                                    Ok(n) => {
                                        raw.extend_from_slice(&buf[..n]);
                                        if header_end.is_none() {
                                            if let Some(pos) = raw
                                                .windows(4)
                                                .position(|w| w == b"\r\n\r\n")
                                                .map(|p| p + 4)
                                            {
                                                header_end = Some(pos);
                                                content_len =
                                                    parse_content_length(&raw[..pos]).unwrap_or(0);
                                            }
                                        }
                                        if let Some(h_end) = header_end {
                                            if raw.len() >= h_end + content_len {
                                                break;
                                            }
                                        }
                                    }
                                    Err(_) => break,
                                }
                            }

                            let Some(h_end) = header_end else {
                                continue;
                            };
                            let header_str = String::from_utf8_lossy(&raw[..h_end]);
                            let first_line = header_str.lines().next().unwrap_or("");
                            let path = first_line
                                .split_whitespace()
                                .nth(1)
                                .unwrap_or("/")
                                .to_string();
                            let mut headers = HashMap::new();
                            for line in header_str.lines().skip(1) {
                                if let Some((k, v)) = line.split_once(':') {
                                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                                }
                            }
                            let body = String::from_utf8_lossy(&raw[h_end..]).to_string();

                            calls_counter.fetch_add(1, Ordering::AcqRel);
                            let (status, resp_body, delay) = handler(&path, &headers, &body);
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
                calls,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://127.0.0.1:{}/v1/interactions", self.port)
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::Acquire)
        }
    }

    impl Drop for FakeGeminiServer {
        fn drop(&mut self) {
            unregister_gemini_test_handler(self.port);
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn steps_response_json(text: &str) -> String {
        serde_json::json!({
            "id": "int_123",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        { "type": "text", "text": text }
                    ]
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn interactions_v1_request_format_headers_and_steps_parsing() {
        let captured_path = Arc::new(Mutex::new(String::new()));
        let captured_key = Arc::new(Mutex::new(String::new()));
        let captured_body = Arc::new(Mutex::new(String::new()));

        let c_path = Arc::clone(&captured_path);
        let c_key = Arc::clone(&captured_key);
        let c_body = Arc::clone(&captured_body);

        let server = FakeGeminiServer::spawn(move |path, headers, body| {
            *c_path.lock().unwrap() = path.to_string();
            *c_key.lock().unwrap() = headers
                .get("x-goog-api-key")
                .cloned()
                .unwrap_or_default();
            *c_body.lock().unwrap() = body.to_string();
            (
                200,
                steps_response_json("ederim, görüşmek üzere"),
                Duration::ZERO,
            )
        });

        let cfg = CloudConfig {
            api_key: "secret-test-key-xyz".to_string(),
            base_url: server.base_url(),
            ..CloudConfig::default()
        };
        let provider = CloudSemanticProvider::new(cfg);

        let state = InputState::from_text("Çok teşekkür ");
        let res = provider
            .predict_sync_for_app(&state, Some(AppCategory::Email))
            .expect("should return multi-word Turkish completion");

        assert_eq!(server.calls(), 1);
        assert_eq!(*captured_path.lock().unwrap(), "/v1/interactions");
        assert_eq!(*captured_key.lock().unwrap(), "secret-test-key-xyz");

        let req_json: serde_json::Value =
            serde_json::from_str(&captured_body.lock().unwrap()).unwrap();
        assert_eq!(req_json["model"], DEFAULT_GEMINI_MODEL);
        assert_eq!(req_json["store"], false);
        assert_eq!(req_json["generation_config"]["thinking_level"], "minimal");
        assert_eq!(req_json["generation_config"]["max_output_tokens"], 16);
        assert_eq!(req_json["generation_config"]["stop_sequences"][0], "\n");
        assert_eq!(req_json["system_instruction"], GEMINI_SYSTEM_INSTRUCTION);
        assert!(req_json["input"]
            .as_str()
            .unwrap()
            .contains("Çok teşekkür "));

        assert_eq!(
            res.suggestion,
            Some(Suggestion::AppendSuffix {
                suffix: "ederim, görüşmek üzere".into(),
                confidence: GEMINI_COMPLETION_CONFIDENCE,
                source: SuggestionSource::Semantic,
            })
        );

        // Typing first letters of the multi-word suggestion filters the cached shortlist with ZERO new API calls!
        let mid_state = InputState::from_text("Çok teşekkür ed");
        let mid_sug = provider
            .suggest_from_cached_shortlist(&mid_state)
            .expect("should match cached multi-word shortlist");
        assert_eq!(server.calls(), 1);
        assert_eq!(
            mid_sug,
            Suggestion::AppendSuffix {
                suffix: "erim, görüşmek üzere".into(),
                confidence: GEMINI_COMPLETION_CONFIDENCE,
                source: SuggestionSource::Semantic,
            }
        );
    }

    #[test]
    fn outputs_fallback_and_prefix_echo_stripping_and_turkish_case() {
        // Test `.outputs[]` fallback format
        let outputs_json = serde_json::json!({
            "outputs": [
                { "type": "text", "text": "\"teşekkür ederim, çok naziksiniz\"\nEkstra satır" }
            ]
        })
        .to_string();
        let extracted = extract_gemini_response_text(outputs_json.as_bytes()).unwrap();
        let cleaned = sanitize_gemini_completion(&extracted, "Çok teşekkür", "").unwrap();
        assert_eq!(cleaned, "ederim, çok naziksiniz");

        // Test Turkish case preservation with dotted İ
        let cased = sanitize_gemini_completion("istanbul çok güzel", "Yarın", "İs").unwrap();
        assert_eq!(cased, "İstanbul çok güzel");

        // Test 5-word / 48-char cap
        let long = sanitize_gemini_completion(
            "bir iki üç dört beş altı yedi sekiz",
            "Sayılar",
            "",
        )
        .unwrap();
        assert_eq!(long, "bir iki üç dört beş");
        assert!(long.chars().count() <= MAX_COMPLETION_CHARS);
    }

    #[test]
    fn stale_generation_and_timeout_are_dropped() {
        let server = FakeGeminiServer::spawn(|_path, _headers, _body| {
            (
                200,
                steps_response_json("güzel geçiyor"),
                Duration::from_millis(120),
            )
        });

        // 1. Timeout drops slow response
        let timeout_provider = CloudSemanticProvider::new(CloudConfig {
            api_key: "test-key".into(),
            base_url: server.base_url(),
            timeout: Duration::from_millis(40),
            ..CloudConfig::default()
        });
        let state1 = InputState::from_text("Bugün hava çok ");
        assert!(
            timeout_provider.predict_sync(&state1).is_none(),
            "response exceeding timeout must be dropped"
        );

        // 2. Stale generation_id dropped after cancel_pending()
        let async_provider = CloudSemanticProvider::new(CloudConfig {
            api_key: "test-key".into(),
            base_url: server.base_url(),
            timeout: Duration::from_millis(400),
            ..CloudConfig::default()
        });
        let gen1 = async_provider.request_prediction(&state1).unwrap();
        let gen2 = async_provider.cancel_pending();
        assert!(gen2 > gen1);
        thread::sleep(Duration::from_millis(160));
        assert!(async_provider.poll_latest_result(&state1).is_none());
    }

    #[test]
    fn chat_service_falls_back_when_a_model_rejects_optional_fields() {
        let server = FakeGeminiServer::spawn(|path, headers, body| {
            assert_eq!(path, "/v1/chat/completions");
            assert_eq!(headers["authorization"], "Bearer k");
            if body.contains("reasoning_effort") {
                (400, "{}".to_string(), Duration::ZERO)
            } else {
                let answer = serde_json::json!({
                    "choices": [{ "message": { "content": "ederim" } }]
                });
                (200, answer.to_string(), Duration::ZERO)
            }
        });
        let provider = CloudSemanticProvider::new(CloudConfig {
            api: CloudApi::ChatCompletions,
            api_key: "k".into(),
            model: "m".into(),
            base_url: server.base_url().replace("/v1/interactions", "/v1/chat/completions"),
            min_request_interval: Duration::ZERO,
            ..CloudConfig::default()
        });
        let state = InputState::from_text("Çok teşekkür ");
        assert!(provider.predict_sync(&state).is_none());
        assert!(provider.predict_sync(&state).is_none());
        let res = provider.predict_sync(&state).expect("third form is accepted");
        assert!(matches!(
            res.suggestion,
            Some(Suggestion::AppendSuffix { ref suffix, .. }) if suffix == "ederim"
        ));
        // The accepted form is remembered.
        assert!(provider.predict_sync(&InputState::from_text("Yine teşekkür ")).is_some());
        assert_eq!(server.calls(), 4);
    }

    #[test]
    fn chunked_bodies_are_joined() {
        assert!(is_chunked("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"));
        assert_eq!(decode_chunked(b"3\r\nabc\r\n2;x=1\r\nde\r\n0\r\n\r\n"), b"abcde");
        assert_eq!(decode_chunked(b"3\r\nabc\r\nff\r\nkes"), b"abc");
    }

    #[test]
    fn api_key_never_leaks_in_debug_output() {
        let secret = "AIzaSySUPER_SECRET_TEST_KEY_987654321";
        let cfg = CloudConfig::new(secret);
        let cfg_dbg = format!("{cfg:?}");
        assert!(!cfg_dbg.contains(secret));
        assert!(cfg_dbg.contains("[REDACTED]"));

        let provider = CloudSemanticProvider::new(cfg);
        let prov_dbg = format!("{provider:?}");
        assert!(!prov_dbg.contains(secret));
        assert!(prov_dbg.contains("[REDACTED]"));
    }

    #[test]
    fn semantic_provider_trait_suggest_async_resolves() {
        let server = FakeGeminiServer::spawn(|_path, _headers, _body| {
            (200, steps_response_json("harika bir gün"), Duration::ZERO)
        });
        let provider: Box<dyn SemanticProvider> = Box::new(CloudSemanticProvider::new(
            CloudConfig {
                api_key: "test-key".into(),
                base_url: server.base_url(),
                ..CloudConfig::default()
            },
        ));
        let state = InputState::from_text("Bugün gerçekten ");
        let mut fut = provider.suggest_async(&state, AppCategory::Chat, true);
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(sug) => {
                assert_eq!(
                    sug,
                    Some(Suggestion::AppendSuffix {
                        suffix: "harika bir gün".into(),
                        confidence: GEMINI_COMPLETION_CONFIDENCE,
                        source: SuggestionSource::Semantic,
                    })
                );
            }
            std::task::Poll::Pending => panic!("CloudSemanticProvider::suggest_async must resolve ready"),
        }
    }

    #[test]
    fn rate_limit_429_backoff_skips_subsequent_calls_during_cooldown() {
        assert_eq!(rate_limit_backoff_for_step(0), Duration::from_secs(5));
        assert_eq!(rate_limit_backoff_for_step(1), Duration::from_secs(15));
        assert_eq!(rate_limit_backoff_for_step(2), Duration::from_secs(30));
        assert_eq!(rate_limit_backoff_for_step(9), Duration::from_secs(30));

        let server = FakeGeminiServer::spawn(|_path, _headers, _body| {
            (
                429,
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}"#.to_string(),
                Duration::ZERO,
            )
        });

        let provider = CloudSemanticProvider::new(CloudConfig {
            api_key: "test-key".into(),
            base_url: server.base_url(),
            min_request_interval: Duration::ZERO,
            ..CloudConfig::default()
        });

        let state1 = InputState::from_text("Merhaba bugün ");
        let state2 = InputState::from_text("Yarın toplantı ");
        let state3 = InputState::from_text("Çok teşekkür ");

        // First call hits the endpoint, receives HTTP 429, and arms the 5s cooldown.
        assert!(provider.predict_sync(&state1).is_none());
        assert_eq!(server.calls(), 1);
        assert!(provider.is_healthy());

        // Subsequent calls during the 5s cooldown must be skipped without any outbound HTTP call.
        assert!(provider.predict_sync(&state2).is_none());
        assert!(provider.predict_sync(&state3).is_none());
        assert_eq!(server.calls(), 1);
    }

    #[test]
    fn min_request_interval_throttles_rapid_consecutive_calls() {
        let server = FakeGeminiServer::spawn(|_path, _headers, _body| {
            (200, steps_response_json("devam ediyor"), Duration::ZERO)
        });

        let provider = CloudSemanticProvider::new(CloudConfig {
            api_key: "test-key".into(),
            base_url: server.base_url(),
            min_request_interval: Duration::from_millis(120),
            ..CloudConfig::default()
        });

        let state1 = InputState::from_text("İlk cümle ");
        let state2 = InputState::from_text("İkinci cümle ");
        let state3 = InputState::from_text("Üçüncü cümle ");

        // 1st call goes through immediately.
        let res1 = provider
            .predict_sync(&state1)
            .expect("first request should succeed");
        assert!(res1.suggestion.is_some());
        assert_eq!(server.calls(), 1);

        // 2nd call immediately after (< 120 ms) is throttled without hitting the endpoint.
        assert!(provider.predict_sync(&state2).is_none());
        assert_eq!(server.calls(), 1);

        // After min_request_interval elapses, the next call succeeds cleanly.
        thread::sleep(Duration::from_millis(140));
        let res3 = provider
            .predict_sync(&state3)
            .expect("request after min_request_interval should succeed");
        assert!(res3.suggestion.is_some());
        assert_eq!(server.calls(), 2);
    }
}
