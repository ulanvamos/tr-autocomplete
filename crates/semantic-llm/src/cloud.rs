//! Cloud completion providers: which services TR Flow knows, how to talk to each one, and how to
//! list the models a key can use.
//!
//! Three request formats cover them all: Gemini Interactions, Anthropic Messages and the
//! OpenAI-compatible Chat Completions format that every other service (and local servers such as
//! Ollama or LM Studio) speaks.

use std::time::Duration;

use core_types::CoreError;
use serde_json::{json, Value};

use crate::gemini::{
    extract_gemini_response_text, GeminiInteractionRequest, HttpTransport, Method,
    DEFAULT_GEMINI_BASE_URL, DEFAULT_GEMINI_MODEL, GEMINI_SYSTEM_INSTRUCTION,
};

const ANTHROPIC_VERSION: &str = "2026-10-21";
const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(8);
/// Output limit for a model that answers directly. Five Turkish words fit comfortably.
const DIRECT_MAX_TOKENS: u32 = 32;
/// Output limit for a model that cannot skip reasoning, which counts towards the limit.
const REASONING_MAX_TOKENS: u32 = 512;

/// Request and response format of a service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudApi {
    GeminiInteractions,
    AnthropicMessages,
    ChatCompletions,
}

/// Optional request fields, from fastest to most widely accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RequestForm {
    /// Reasoning switched off.
    #[default]
    NoReasoning,
    /// For models that always reason.
    LowReasoning,
    /// No reasoning field at all.
    Plain,
    /// Like `Plain`, with the older name of the output limit.
    PlainOldLimit,
}

impl RequestForm {
    pub(crate) const fn next(self) -> Option<Self> {
        match self {
            Self::NoReasoning => Some(Self::LowReasoning),
            Self::LowReasoning => Some(Self::Plain),
            Self::Plain => Some(Self::PlainOldLimit),
            Self::PlainOldLimit => None,
        }
    }

    const fn max_tokens(self) -> u32 {
        match self {
            Self::NoReasoning => DIRECT_MAX_TOKENS,
            _ => REASONING_MAX_TOKENS,
        }
    }
}

impl CloudApi {
    /// Request headers as `Name: value\r\n` lines.
    pub(crate) fn headers(self, api_key: &str) -> String {
        let mut headers = String::from("Content-Type: application/json\r\n");
        let key = api_key.trim();
        match self {
            Self::GeminiInteractions => headers.push_str(&format!("x-goog-api-key: {key}\r\n")),
            Self::AnthropicMessages => headers.push_str(&format!(
                "x-api-key: {key}\r\nanthropic-version: {ANTHROPIC_VERSION}\r\n"
            )),
            // A local server may need no key.
            Self::ChatCompletions if key.is_empty() => {}
            Self::ChatCompletions => headers.push_str(&format!("Authorization: Bearer {key}\r\n")),
        }
        headers
    }

    pub(crate) fn request_body(
        self,
        model: &str,
        input: &str,
        gemini_max_tokens: u32,
        form: RequestForm,
    ) -> Result<Vec<u8>, serde_json::Error> {
        let body = match self {
            Self::GeminiInteractions => {
                return serde_json::to_vec(&GeminiInteractionRequest::for_autocomplete(
                    model,
                    input.to_string(),
                    gemini_max_tokens,
                ))
            }
            Self::AnthropicMessages => {
                let mut body = json!({
                    "model": model,
                    "max_tokens": form.max_tokens(),
                    "system": GEMINI_SYSTEM_INSTRUCTION,
                    "messages": [{ "role": "user", "content": input }],
                });
                match form {
                    RequestForm::NoReasoning => body["thinking"] = json!({ "type": "disabled" }),
                    RequestForm::LowReasoning => body["output_config"] = json!({ "effort": "low" }),
                    RequestForm::Plain | RequestForm::PlainOldLimit => {}
                }
                body
            }
            Self::ChatCompletions => {
                let mut body = json!({
                    "model": model,
                    "messages": [
                        { "role": "system", "content": GEMINI_SYSTEM_INSTRUCTION },
                        { "role": "user", "content": input },
                    ],
                });
                let limit = if form == RequestForm::PlainOldLimit {
                    "max_tokens"
                } else {
                    "max_completion_tokens"
                };
                body[limit] = json!(form.max_tokens());
                match form {
                    RequestForm::NoReasoning => body["reasoning_effort"] = json!("none"),
                    RequestForm::LowReasoning => body["reasoning_effort"] = json!("low"),
                    RequestForm::Plain | RequestForm::PlainOldLimit => {}
                }
                body
            }
        };
        serde_json::to_vec(&body)
    }

    pub(crate) fn response_text(self, body: &[u8]) -> Result<String, CoreError> {
        if self == Self::GeminiInteractions {
            return extract_gemini_response_text(body);
        }
        let value: Value = serde_json::from_slice(body)
            .map_err(|e| CoreError::Serialization(format!("invalid completion JSON: {e}")))?;
        let content = match self {
            Self::AnthropicMessages => &value["content"],
            _ => &value["choices"][0]["message"]["content"],
        };
        Ok(match content {
            Value::String(text) => text.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter(|part| part["type"] == "text")
                .filter_map(|part| part["text"].as_str())
                .collect(),
            _ => String::new(),
        })
    }
}

/// A service the user can pick in the dashboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CloudService {
    pub id: &'static str,
    pub name: &'static str,
    pub api: CloudApi,
    /// API root without a trailing slash; empty for [`CUSTOM_SERVICE_ID`].
    root: &'static str,
    /// Small, fast model used until the user picks one; empty if the user has to pick.
    pub default_model: &'static str,
    /// Page where a key is created.
    pub key_page: &'static str,
}

/// Any other server that speaks the OpenAI format, at an address given by the user.
pub const CUSTOM_SERVICE_ID: &str = "custom";

/// Every selectable service, in display order.
pub const CLOUD_SERVICES: &[CloudService] = &[
    CloudService {
        id: "gemini",
        name: "Gemini",
        api: CloudApi::GeminiInteractions,
        root: "https://generativelanguage.googleapis.com",
        default_model: DEFAULT_GEMINI_MODEL,
        key_page: "https://aistudio.google.com/apikey",
    },
    CloudService {
        id: "openai",
        name: "OpenAI",
        api: CloudApi::ChatCompletions,
        root: "https://api.openai.com/v1",
        default_model: "gpt-6-luna",
        key_page: "https://platform.openai.com/api-keys",
    },
    CloudService {
        id: "anthropic",
        name: "Claude",
        api: CloudApi::AnthropicMessages,
        root: "https://api.anthropic.com/v1",
        default_model: "claude-haiku-5-5",
        key_page: "https://platform.claude.com/settings/keys",
    },
    CloudService {
        id: "openrouter",
        name: "OpenRouter",
        api: CloudApi::ChatCompletions,
        root: "https://openrouter.ai/api/v1",
        default_model: "",
        key_page: "https://openrouter.ai/keys",
    },
    CloudService {
        id: "groq",
        name: "Groq",
        api: CloudApi::ChatCompletions,
        root: "https://api.groq.com/openai/v1",
        default_model: "openai/gpt-oss-20b",
        key_page: "https://console.groq.com/keys",
    },
    CloudService {
        id: "mistral",
        name: "Mistral",
        api: CloudApi::ChatCompletions,
        root: "https://api.mistral.ai/v1",
        default_model: "ministral-8b-latest",
        key_page: "https://console.mistral.ai/api-keys",
    },
    CloudService {
        id: "deepseek",
        name: "DeepSeek",
        api: CloudApi::ChatCompletions,
        root: "https://api.deepseek.com",
        default_model: "deepseek-flash",
        key_page: "https://platform.deepseek.com/api_keys",
    },
    CloudService {
        id: "xai",
        name: "Grok",
        api: CloudApi::ChatCompletions,
        root: "https://api.grok.com/v1",
        default_model: "",
        key_page: "https://console.x.ai",
    },
    CloudService {
        id: CUSTOM_SERVICE_ID,
        name: "Başka bir adres",
        api: CloudApi::ChatCompletions,
        root: "",
        default_model: "",
        key_page: "",
    },
];

/// Returns the service with `id`.
#[must_use]
pub fn cloud_service(id: &str) -> Option<&'static CloudService> {
    CLOUD_SERVICES.iter().find(|s| s.id == id)
}

impl CloudService {
    fn root<'a>(&'a self, custom_url: &'a str) -> &'a str {
        if self.id == CUSTOM_SERVICE_ID {
            let url = custom_url.trim().trim_end_matches('/');
            url.strip_suffix("/chat/completions").unwrap_or(url)
        } else {
            self.root
        }
    }

    /// Address completions are requested from.
    #[must_use]
    pub fn completion_url(&self, custom_url: &str) -> String {
        match self.api {
            CloudApi::GeminiInteractions => DEFAULT_GEMINI_BASE_URL.to_string(),
            CloudApi::AnthropicMessages => format!("{}/messages", self.root(custom_url)),
            CloudApi::ChatCompletions => format!("{}/chat/completions", self.root(custom_url)),
        }
    }

    fn models_url(&self, custom_url: &str) -> String {
        let root = self.root(custom_url);
        match self.api {
            CloudApi::GeminiInteractions => format!("{root}/v1beta/models?pageSize=1000"),
            CloudApi::AnthropicMessages => format!("{root}/models?limit=1000"),
            CloudApi::ChatCompletions => format!("{root}/models"),
        }
    }

    /// Checks a custom address: `https://`, or `http://` for a server on this computer.
    pub fn check_url(&self, custom_url: &str) -> Result<(), String> {
        HttpTransport::new(&self.completion_url(custom_url))
            .map(|_| ())
            .map_err(|_| {
                "Adres https:// ile başlamalı (bu bilgisayardaki sunucu için http://localhost olur)"
                    .to_string()
            })
    }

    /// Asks the service which text models `api_key` can use. Blocks for a few seconds at most;
    /// errors are user-facing.
    pub fn list_models(&self, custom_url: &str, api_key: &str) -> Result<Vec<String>, String> {
        self.check_url(custom_url)?;
        let (status, body) = HttpTransport::new(&self.models_url(custom_url))
            .and_then(|mut t| {
                t.send(
                    Method::Get,
                    &self.api.headers(api_key),
                    &[],
                    MODEL_LIST_TIMEOUT,
                )
            })
            .map_err(|_| format!("{} sunucusuna ulaşılamadı", self.name))?;
        match status {
            200 => {}
            400 | 401 | 403 => return Err(format!("{} bu anahtarı kabul etmedi", self.name)),
            429 => return Err(format!("{} kullanım sınırına takıldı", self.name)),
            _ => {
                return Err(format!(
                    "{} model listesini vermedi (HTTP {status})",
                    self.name
                ))
            }
        }
        parse_model_ids(&body).ok_or_else(|| format!("{} model listesi okunamadı", self.name))
    }
}

/// Reads model ids from `{"data": [..]}`, `{"models": [..]}` or a bare list, leaving out models
/// that cannot continue a text.
fn parse_model_ids(body: &[u8]) -> Option<Vec<String>> {
    const NOT_TEXT: &[&str] = &[
        "embed",
        "whisper",
        "tts",
        "audio",
        "speech",
        "voice",
        "image",
        "video",
        "moderation",
        "realtime",
        "transcribe",
        "dall-e",
        "sora",
        "veo",
        "imagen",
        "lyria",
        "ocr",
        "guard",
        "rerank",
    ];
    let value: Value = serde_json::from_slice(body).ok()?;
    let items = value["data"]
        .as_array()
        .or_else(|| value["models"].as_array())
        .or_else(|| value.as_array())?;
    let mut ids: Vec<String> = items
        .iter()
        .filter(|item| {
            item["supportedGenerationMethods"]
                .as_array()
                .is_none_or(|methods| methods.iter().any(|m| m == "generateContent"))
        })
        .filter_map(|item| item["id"].as_str().or_else(|| item["name"].as_str()))
        .map(|id| id.strip_prefix("models/").unwrap_or(id).to_string())
        .filter(|id| {
            let lower = id.to_ascii_lowercase();
            !NOT_TEXT.iter().any(|word| lower.contains(word))
        })
        .collect();
    ids.sort();
    ids.dedup();
    Some(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(api: CloudApi, form: RequestForm) -> Value {
        serde_json::from_slice(&api.request_body("m", "Çok ", 16, form).unwrap()).unwrap()
    }

    #[test]
    fn chat_and_anthropic_requests_try_less_specific_forms_in_order() {
        let chat = body(CloudApi::ChatCompletions, RequestForm::NoReasoning);
        assert_eq!(chat["reasoning_effort"], "none");
        assert_eq!(chat["max_completion_tokens"], DIRECT_MAX_TOKENS);
        assert_eq!(chat["messages"][1]["content"], "Çok ");

        let mut form = RequestForm::NoReasoning;
        while let Some(next) = form.next() {
            form = next;
        }
        let last = body(CloudApi::ChatCompletions, form);
        assert!(last.get("reasoning_effort").is_none());
        assert!(last.get("max_completion_tokens").is_none());
        assert_eq!(last["max_tokens"], REASONING_MAX_TOKENS);

        let claude = body(CloudApi::AnthropicMessages, RequestForm::NoReasoning);
        assert_eq!(claude["thinking"]["type"], "disabled");
        assert_eq!(claude["system"], GEMINI_SYSTEM_INSTRUCTION);
        // Rejected by the current Messages API version.
        assert!(claude.get("temperature").is_none());
    }

    #[test]
    fn answers_are_read_from_each_format() {
        let chat = br#"{"choices":[{"message":{"content":"ederim"}}]}"#;
        assert_eq!(
            CloudApi::ChatCompletions.response_text(chat).unwrap(),
            "ederim"
        );
        let claude =
            br#"{"content":[{"type":"thinking","thinking":"x"},{"type":"text","text":"ederim"}]}"#;
        assert_eq!(
            CloudApi::AnthropicMessages.response_text(claude).unwrap(),
            "ederim"
        );
        let empty = br#"{"choices":[{"message":{"content":null}}]}"#;
        assert_eq!(CloudApi::ChatCompletions.response_text(empty).unwrap(), "");
        assert!(CloudApi::ChatCompletions.response_text(b"<html>").is_err());
    }

    #[test]
    fn model_lists_of_every_shape_keep_only_text_models() {
        let openai = br#"{"data":[{"id":"b"},{"id":"text-embedding-3"},{"id":"a"},{"id":"a"}]}"#;
        assert_eq!(parse_model_ids(openai).unwrap(), ["a", "b"]);
        let gemini = br#"{"models":[
            {"name":"models/gemini-x","supportedGenerationMethods":["generateContent"]},
            {"name":"models/aqa","supportedGenerationMethods":["generateAnswer"]}]}"#;
        assert_eq!(parse_model_ids(gemini).unwrap(), ["gemini-x"]);
        assert_eq!(parse_model_ids(br#"[{"id":"m"}]"#).unwrap(), ["m"]);
        assert!(parse_model_ids(b"{}").is_none());
    }

    #[test]
    fn every_service_has_a_valid_address_and_a_unique_id() {
        for (i, s) in CLOUD_SERVICES.iter().enumerate() {
            assert!(CLOUD_SERVICES[i + 1..].iter().all(|o| o.id != s.id));
            if s.id != CUSTOM_SERVICE_ID {
                assert!(s.completion_url("").starts_with("https://"), "{}", s.id);
                assert!(s.check_url("").is_ok(), "{}", s.id);
            }
        }
    }

    #[test]
    fn custom_address_must_be_encrypted_unless_it_is_this_computer() {
        let custom = cloud_service(CUSTOM_SERVICE_ID).unwrap();
        assert!(custom.check_url("http://localhost:11434/v1").is_ok());
        assert!(custom.check_url("https://ornek.com/v1/").is_ok());
        assert!(custom.check_url("http://ornek.com/v1").is_err());
        assert!(custom.check_url("").is_err());
        assert_eq!(
            custom.completion_url("https://ornek.com/v1/chat/completions/"),
            "https://ornek.com/v1/chat/completions"
        );
    }
}
