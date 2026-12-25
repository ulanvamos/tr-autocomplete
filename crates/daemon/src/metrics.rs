//! Real-time session telemetry for the Wispr Flow management dashboard.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

const MAX_LATENCY_SAMPLES: usize = 128;
const MAX_RECENT_ITEMS: usize = 12;

/// A single recent accepted completion entry shown in the dashboard activity feed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentCompletion {
    pub text: String,
    pub source: String,
    pub app_category: String,
    pub saved_chars: usize,
}

/// Snapshot of live session statistics serialized to the dashboard UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub suggestions_shown: u64,
    pub accepted_count: u64,
    pub undone_count: u64,
    pub dismissed_count: u64,
    pub keystrokes_saved: u64,
    pub acceptance_rate_pct: f32,
    pub p50_latency_ms: f32,
    pub p95_latency_ms: f32,
    pub recent_completions: Vec<RecentCompletion>,
}

/// Rolling in-memory session telemetry tracker (zero disk I/O, zero allocations on idle).
#[derive(Debug, Default, Clone)]
pub struct SessionMetrics {
    pub suggestions_shown: u64,
    pub accepted_count: u64,
    pub undone_count: u64,
    pub dismissed_count: u64,
    pub keystrokes_saved: u64,
    latency_samples_ms: VecDeque<f32>,
    recent_completions: VecDeque<RecentCompletion>,
}

impl SessionMetrics {
    /// Records a suggestion display event along with its computation latency in milliseconds.
    pub fn record_shown(&mut self, latency_ms: f32) {
        self.suggestions_shown = self.suggestions_shown.saturating_add(1);
        if latency_ms.is_finite() && latency_ms >= 0.0 {
            if self.latency_samples_ms.len() >= MAX_LATENCY_SAMPLES {
                self.latency_samples_ms.pop_front();
            }
            self.latency_samples_ms.push_back(latency_ms);
        }
    }

    /// Records a suggestion that appeared without a key press (LLM result or chained word).
    pub fn record_shown_async(&mut self) {
        self.suggestions_shown = self.suggestions_shown.saturating_add(1);
    }

    /// Records a user acceptance event.
    pub fn record_accepted(
        &mut self,
        display_text: &str,
        source: &str,
        app_category: &str,
        saved_chars: usize,
    ) {
        self.accepted_count = self.accepted_count.saturating_add(1);
        self.keystrokes_saved = self.keystrokes_saved.saturating_add(saved_chars as u64);

        let clean = display_text.trim();
        if !clean.is_empty() {
            if self.recent_completions.len() >= MAX_RECENT_ITEMS {
                self.recent_completions.pop_back();
            }
            self.recent_completions.push_front(RecentCompletion {
                text: clean.to_string(),
                source: source.to_string(),
                app_category: app_category.to_string(),
                saved_chars,
            });
        }
    }

    /// Records an atomic 1-Backspace undo event.
    pub fn record_undone(&mut self, reverted_chars: usize) {
        self.undone_count = self.undone_count.saturating_add(1);
        self.keystrokes_saved = self.keystrokes_saved.saturating_sub(reverted_chars as u64);
    }

    /// Records a dismissed suggestion event.
    pub fn record_dismissed(&mut self) {
        self.dismissed_count = self.dismissed_count.saturating_add(1);
    }

    /// Computes a percentile (`p` in `0.0..=1.0`) over recent latency samples.
    #[must_use]
    pub fn percentile_latency_ms(&self, p: f32) -> f32 {
        if self.latency_samples_ms.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.latency_samples_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let idx = ((sorted.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    /// Produces a JSON-serializable snapshot for the dashboard API (single stack sort, zero Vec alloc).
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        let net_accepted = self.accepted_count.saturating_sub(self.undone_count);
        let acceptance_rate_pct = if self.suggestions_shown == 0 {
            0.0
        } else {
            (net_accepted as f32 / self.suggestions_shown as f32) * 100.0
        };
        let (p50, p95) = if self.latency_samples_ms.is_empty() {
            (0.0, 0.0)
        } else {
            let mut buf = [0.0f32; MAX_LATENCY_SAMPLES];
            let len = self.latency_samples_ms.len().min(MAX_LATENCY_SAMPLES);
            for (dst, &src) in buf[..len].iter_mut().zip(self.latency_samples_ms.iter()) {
                *dst = src;
            }
            let slice = &mut buf[..len];
            slice.sort_by(|a, b| a.total_cmp(b));
            let i50 = ((len - 1) as f32 * 0.50).round() as usize;
            let i95 = ((len - 1) as f32 * 0.95).round() as usize;
            (slice[i50.min(len - 1)], slice[i95.min(len - 1)])
        };
        MetricsSnapshot {
            suggestions_shown: self.suggestions_shown,
            accepted_count: self.accepted_count,
            undone_count: self.undone_count,
            dismissed_count: self.dismissed_count,
            keystrokes_saved: self.keystrokes_saved,
            acceptance_rate_pct: (acceptance_rate_pct * 10.0).round() / 10.0,
            p50_latency_ms: (p50 * 100.0).round() / 100.0,
            p95_latency_ms: (p95 * 100.0).round() / 100.0,
            recent_completions: self.recent_completions.iter().cloned().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_tracks_acceptance_undo_and_percentiles() {
        let mut m = SessionMetrics::default();
        for ms in [0.4, 0.6, 0.8, 1.2, 2.5] {
            m.record_shown(ms);
        }
        m.record_accepted("teşekkür ederim", "Kumru", "E-posta", 14);
        m.record_accepted("görüşürüz", "Tier-1", "Sohbet", 8);
        m.record_undone(8);

        let snap = m.snapshot();
        assert_eq!(snap.suggestions_shown, 5);
        assert_eq!(snap.accepted_count, 2);
        assert_eq!(snap.undone_count, 1);
        assert_eq!(snap.keystrokes_saved, 14);
        assert!((snap.acceptance_rate_pct - 20.0).abs() < 0.01);
        assert!((snap.p50_latency_ms - 0.8).abs() < 0.01);
        assert!((snap.p95_latency_ms - 2.5).abs() < 0.01);
        assert_eq!(snap.recent_completions.len(), 2);
        assert_eq!(snap.recent_completions[0].text, "görüşürüz");
    }
}
