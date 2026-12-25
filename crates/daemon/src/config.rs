//! Runtime configuration for the Turkish autocomplete daemon controller.

use std::collections::HashSet;

use core_types::tr_to_lowercase;
use semantic_llm::{SemanticMode, DEFAULT_HARD_TIMEOUT_MS};
use serde::{Deserialize, Serialize};

/// Default Tab settle delay (ms) preventing accidental acceptance of newly-appeared suggestions.
pub const DEFAULT_SETTLE_DELAY_MS: u64 = 150;

/// Default weight applied to `StyleProfileStore::score_boost` during candidate reranking.
pub const DEFAULT_STYLE_BOOST_WEIGHT: f32 = 0.35;

/// Default typing pause threshold (ms) after which the local Kumru semantic LLM is queried mid-typing.
pub const DEFAULT_SEMANTIC_PAUSE_DELAY_MS: u64 = 100;

/// Default typing pause threshold (ms) for cloud Gemini semantic requests (both post-space and mid-word)
/// so fast typing does not hammer the Gemini API rate limit.
pub const DEFAULT_GEMINI_PAUSE_DELAY_MS: u64 = 350;

/// Runtime configuration controlling safety gates, settle timing, rendering, semantic LLM policy,
/// and per-app overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonConfig {
    /// Minimum milliseconds a suggestion must remain visible before Tab accepts it.
    pub settle_delay_ms: u64,
    /// Global pause switch (toggled via tray menu or `Ctrl+Alt+P`).
    pub paused: bool,
    /// Whether Turkish ASCII -> diacritic deasciification suggestions are enabled.
    pub deasciify_enabled: bool,
    /// Phase-2 Kumru semantic LLM operating mode (`Auto`, `On`, `Off`).
    pub semantic_mode: SemanticMode,
    /// Typing pause threshold (ms) before triggering an async semantic LLM query (~100 ms).
    pub semantic_pause_delay_ms: u64,
    /// Hard timeout (ms) for async semantic LLM predictions (~80 ms).
    pub semantic_timeout_ms: u64,
    /// Optional minimum confidence floor for suggestions returned by the engine.
    pub min_confidence: f32,
    /// Whether `RenderMode::InlineGhost` is permitted when geometry allows it.
    pub inline_ghost_enabled: bool,
    /// Whether the next word is suggested right after accepting one.
    #[serde(default = "default_true")]
    pub chain_suggestions: bool,
    /// Whether `↑` opens a list of alternatives to the suggestion shown.
    #[serde(default = "default_true")]
    pub show_alternatives: bool,
    /// Weight for personal style profile reranking boosts.
    pub style_boost_weight: f32,
    /// Maximum number of candidates queried from the engine for style reranking.
    pub max_candidates: usize,
    /// Lowercased (Turkish-aware) process names explicitly disabled by the user.
    pub disabled_processes: HashSet<String>,
    /// Lowercased (Turkish-aware) process names explicitly enabled by the user.
    pub enabled_processes: HashSet<String>,
}

fn default_true() -> bool {
    true
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            settle_delay_ms: DEFAULT_SETTLE_DELAY_MS,
            paused: false,
            deasciify_enabled: true,
            semantic_mode: SemanticMode::Auto,
            semantic_pause_delay_ms: DEFAULT_SEMANTIC_PAUSE_DELAY_MS,
            semantic_timeout_ms: DEFAULT_HARD_TIMEOUT_MS,
            min_confidence: 0.0,
            inline_ghost_enabled: true,
            chain_suggestions: true,
            show_alternatives: true,
            style_boost_weight: DEFAULT_STYLE_BOOST_WEIGHT,
            max_candidates: 5,
            disabled_processes: HashSet::new(),
            enabled_processes: HashSet::new(),
        }
    }
}

impl DaemonConfig {
    /// Normalizes a process name using Turkish-aware lowercasing and extracts the executable name.
    /// Both kinds of i are one letter here: Windows reports `WINWORD.EXE` and `winword.exe`.
    pub fn normalize_process_name(process_name: &str) -> String {
        let base = process_name
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(process_name)
            .trim();
        tr_to_lowercase(base).replace('ı', "i")
    }

    /// Returns `true` if the user has explicitly disabled suggestions for `process_name`.
    #[inline]
    pub fn is_process_disabled(&self, process_name: &str) -> bool {
        if self.disabled_processes.is_empty() {
            return false;
        }
        let norm = Self::normalize_process_name(process_name);
        if norm.is_empty() {
            return false;
        }
        self.disabled_processes.contains(&norm)
    }

    /// Returns `true` if the user has explicitly enabled `process_name` as an override.
    #[inline]
    pub fn is_process_explicitly_enabled(&self, process_name: &str) -> bool {
        if self.enabled_processes.is_empty() {
            return false;
        }
        let norm = Self::normalize_process_name(process_name);
        if norm.is_empty() {
            return false;
        }
        self.enabled_processes.contains(&norm)
    }

    /// Enables or disables suggestions for a specific process at runtime.
    pub fn set_process_enabled(&mut self, process_name: &str, enabled: bool) {
        let norm = Self::normalize_process_name(process_name);
        if norm.is_empty() {
            return;
        }
        if enabled {
            self.disabled_processes.remove(&norm);
            self.enabled_processes.insert(norm);
        } else {
            self.enabled_processes.remove(&norm);
            self.disabled_processes.insert(norm);
        }
    }

    /// Toggles per-process enablement and returns the new enabled state (`true` = enabled).
    pub fn toggle_process_enabled(&mut self, process_name: &str) -> bool {
        let currently_disabled = self.is_process_disabled(process_name);
        self.set_process_enabled(process_name, currently_disabled);
        currently_disabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_override_uses_turkish_lowercasing() {
        let mut cfg = DaemonConfig::default();
        assert!(!cfg.is_process_disabled("İletişim.exe"));
        cfg.set_process_enabled("winword.exe", false);
        assert!(cfg.is_process_disabled("WINWORD.EXE"));

        cfg.set_process_enabled("C:\\Apps\\İletişim.exe", false);
        assert!(cfg.is_process_disabled("iletişim.exe"));
        assert!(!cfg.is_process_explicitly_enabled("iletişim.exe"));

        let now_enabled = cfg.toggle_process_enabled("İLETİŞİM.EXE");
        assert!(now_enabled);
        assert!(!cfg.is_process_disabled("iletişim.exe"));
        assert!(cfg.is_process_explicitly_enabled("iletişim.exe"));
    }
}
