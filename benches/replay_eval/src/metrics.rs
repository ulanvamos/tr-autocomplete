//! Latency percentile (P50/P95/P99), Keystroke Savings Rate (KSR), Acceptance Rate,
//! and False-Accept Risk metrics for offline replay evaluation.

use serde::Serialize;

/// Computed evaluation metrics for a single replay scenario.
#[derive(Debug, Clone, Serialize)]
pub struct ScenarioMetrics {
    pub id: String,
    pub name: String,
    pub sentences_evaluated: usize,
    pub events_timed: usize,
    pub baseline_keystrokes: usize,
    pub actual_keystrokes: usize,
    pub suggestions_shown: usize,
    pub suggestions_accepted: usize,
    pub suggestions_mismatched: usize,
    pub next_word_opportunities: usize,
    pub next_word_top1_hits: usize,
    pub next_word_top3_hits: usize,
    /// The LLM alone, and weighed together with the Tier-1 engine.
    pub llm_next_word: NextWordHits,
    pub blended_next_word: NextWordHits,
    pub top1_next_word_acc_percent: f64,
    pub top3_next_word_acc_percent: f64,
    pub mid_word_opportunities: usize,
    pub mid_word_completed_words: usize,
    pub mid_word_acc_percent: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub ksr_percent: f64,
    pub acceptance_rate_percent: f64,
    pub false_accept_risk_percent: f64,
    pub passed_p95: bool,
}

/// How often the right next word was among the first ones, where the LLM had answered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct NextWordHits {
    pub answers: usize,
    pub top1: usize,
    pub top3: usize,
}

impl NextWordHits {
    /// Counts one list of words, best first.
    pub fn count(&mut self, words: &[String], is_right: impl Fn(&str) -> bool) {
        self.answers += 1;
        self.top1 += usize::from(words.first().is_some_and(|w| is_right(w)));
        self.top3 += usize::from(words.iter().take(3).any(|w| is_right(w)));
    }

    fn add(&mut self, other: Self) {
        self.answers += other.answers;
        self.top1 += other.top1;
        self.top3 += other.top3;
    }
}

/// Aggregated evaluation report across all scenarios.
#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub max_p95_ms: f64,
    pub scenarios: Vec<ScenarioMetrics>,
    pub overall: ScenarioMetrics,
    pub all_scenarios_passed: bool,
}

/// Accumulates raw per-keystroke latency samples and acceptance counters for a scenario.
#[derive(Debug, Default)]
pub struct MetricsAccumulator {
    pub latencies_ms: Vec<f64>,
    pub sentences_evaluated: usize,
    pub baseline_keystrokes: usize,
    pub actual_keystrokes: usize,
    pub suggestions_shown: usize,
    pub suggestions_accepted: usize,
    pub suggestions_mismatched: usize,
    pub next_word_opportunities: usize,
    pub next_word_top1_hits: usize,
    pub next_word_top3_hits: usize,
    /// The LLM alone, and weighed together with the Tier-1 engine.
    pub llm_next_word: NextWordHits,
    pub blended_next_word: NextWordHits,
    pub mid_word_opportunities: usize,
    pub mid_word_completed_words: usize,
}

impl MetricsAccumulator {
    pub fn record_latency(&mut self, ms: f64) {
        self.latencies_ms.push(ms);
    }

    pub fn finalize(&self, id: &str, name: &str, max_p95_ms: f64) -> ScenarioMetrics {
        let mut sorted = self.latencies_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let p50_ms = percentile(&sorted, 50.0);
        let p95_ms = percentile(&sorted, 95.0);
        let p99_ms = percentile(&sorted, 99.0);
        let max_ms = sorted.last().copied().unwrap_or(0.0);

        let ksr_percent = if self.baseline_keystrokes == 0 {
            0.0
        } else {
            let saved = self.baseline_keystrokes as f64 - self.actual_keystrokes as f64;
            (saved / self.baseline_keystrokes as f64 * 100.0).max(0.0)
        };

        let acceptance_rate_percent = if self.suggestions_shown == 0 {
            0.0
        } else {
            (self.suggestions_accepted as f64 / self.suggestions_shown as f64) * 100.0
        };

        let false_accept_risk_percent = if self.suggestions_shown == 0 {
            0.0
        } else {
            (self.suggestions_mismatched as f64 / self.suggestions_shown as f64) * 100.0
        };

        let top1_next_word_acc_percent = if self.next_word_opportunities == 0 {
            0.0
        } else {
            (self.next_word_top1_hits as f64 / self.next_word_opportunities as f64) * 100.0
        };

        let top3_next_word_acc_percent = if self.next_word_opportunities == 0 {
            0.0
        } else {
            (self.next_word_top3_hits as f64 / self.next_word_opportunities as f64) * 100.0
        };

        let mid_word_acc_percent = if self.mid_word_opportunities == 0 {
            0.0
        } else {
            (self.mid_word_completed_words as f64 / self.mid_word_opportunities as f64) * 100.0
        };

        ScenarioMetrics {
            id: id.to_string(),
            name: name.to_string(),
            sentences_evaluated: self.sentences_evaluated,
            events_timed: sorted.len(),
            baseline_keystrokes: self.baseline_keystrokes,
            actual_keystrokes: self.actual_keystrokes,
            suggestions_shown: self.suggestions_shown,
            suggestions_accepted: self.suggestions_accepted,
            suggestions_mismatched: self.suggestions_mismatched,
            next_word_opportunities: self.next_word_opportunities,
            next_word_top1_hits: self.next_word_top1_hits,
            next_word_top3_hits: self.next_word_top3_hits,
            llm_next_word: self.llm_next_word,
            blended_next_word: self.blended_next_word,
            top1_next_word_acc_percent,
            top3_next_word_acc_percent,
            mid_word_opportunities: self.mid_word_opportunities,
            mid_word_completed_words: self.mid_word_completed_words,
            mid_word_acc_percent,
            p50_ms,
            p95_ms,
            p99_ms,
            max_ms,
            ksr_percent,
            acceptance_rate_percent,
            false_accept_risk_percent,
            passed_p95: p95_ms < max_p95_ms,
        }
    }
}

/// Computes the nearest-rank percentile (`p` in `0.0..=100.0`) from a sorted slice.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = ((clamped / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

/// Builds the overall report from individual scenario accumulators and metrics.
pub fn build_report(
    max_p95_ms: f64,
    per_scenario: Vec<(ScenarioMetrics, Vec<f64>)>,
) -> EvalReport {
    let mut overall_acc = MetricsAccumulator::default();
    let mut scenarios = Vec::with_capacity(per_scenario.len());

    for (metrics, latencies) in per_scenario {
        overall_acc.latencies_ms.extend(latencies);
        overall_acc.sentences_evaluated += metrics.sentences_evaluated;
        overall_acc.baseline_keystrokes += metrics.baseline_keystrokes;
        overall_acc.actual_keystrokes += metrics.actual_keystrokes;
        overall_acc.suggestions_shown += metrics.suggestions_shown;
        overall_acc.suggestions_accepted += metrics.suggestions_accepted;
        overall_acc.suggestions_mismatched += metrics.suggestions_mismatched;
        overall_acc.next_word_opportunities += metrics.next_word_opportunities;
        overall_acc.next_word_top1_hits += metrics.next_word_top1_hits;
        overall_acc.next_word_top3_hits += metrics.next_word_top3_hits;
        overall_acc.llm_next_word.add(metrics.llm_next_word);
        overall_acc.blended_next_word.add(metrics.blended_next_word);
        overall_acc.mid_word_opportunities += metrics.mid_word_opportunities;
        overall_acc.mid_word_completed_words += metrics.mid_word_completed_words;
        scenarios.push(metrics);
    }

    let overall = overall_acc.finalize("overall", "Genel Toplam (Overall)", max_p95_ms);
    let all_scenarios_passed =
        !scenarios.is_empty() && scenarios.iter().all(|s| s.passed_p95) && overall.passed_p95;

    EvalReport {
        max_p95_ms,
        scenarios,
        overall,
        all_scenarios_passed,
    }
}

/// Formats a human-readable ASCII/UTF-8 metrics table for CLI output.
pub fn format_report_table(report: &EvalReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Turkish Autocomplete Replay Evaluation (P95 budget < {:.2} ms) ===\n",
        report.max_p95_ms
    ));
    out.push_str(&format!(
        "{:<26} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>5}\n",
        "Scenario", "Sents", "P50ms", "P95ms", "P99ms", "KSR%", "Top1NW", "Top3NW", "MidW%", "Acc%", "FAR%", "Pass"
    ));
    out.push_str(&"-".repeat(112));
    out.push('\n');

    for s in &report.scenarios {
        out.push_str(&format!(
            "{:<26} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>5}\n",
            s.name,
            s.sentences_evaluated,
            s.p50_ms,
            s.p95_ms,
            s.p99_ms,
            s.ksr_percent,
            s.top1_next_word_acc_percent,
            s.top3_next_word_acc_percent,
            s.mid_word_acc_percent,
            s.acceptance_rate_percent,
            s.false_accept_risk_percent,
            if s.passed_p95 { "PASS" } else { "FAIL" }
        ));
    }

    out.push_str(&"-".repeat(112));
    out.push('\n');
    let o = &report.overall;
    out.push_str(&format!(
        "{:<26} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>5}\n",
        o.name,
        o.sentences_evaluated,
        o.p50_ms,
        o.p95_ms,
        o.p99_ms,
        o.ksr_percent,
        o.top1_next_word_acc_percent,
        o.top3_next_word_acc_percent,
        o.mid_word_acc_percent,
        o.acceptance_rate_percent,
        o.false_accept_risk_percent,
        if report.all_scenarios_passed {
            "PASS"
        } else {
            "FAIL"
        }
    ));
    let o = &report.overall;
    for (name, hits) in [("LLM", o.llm_next_word), ("Tier-1 + LLM", o.blended_next_word)] {
        if hits.answers > 0 {
            let share = |n: usize| n as f64 / hits.answers as f64 * 100.0;
            out.push_str(&format!(
                "Next word, {name}: Top1 {:.1}%  Top3 {:.1}%  ({} answers of {})\n",
                share(hits.top1),
                share(hits.top3),
                hits.answers,
                o.next_word_opportunities
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_and_ksr_calculations_are_accurate() {
        let mut acc = MetricsAccumulator {
            latencies_ms: (1..=100).map(|v| v as f64 * 0.02).collect(),
            sentences_evaluated: 10,
            baseline_keystrokes: 100,
            actual_keystrokes: 72,
            suggestions_shown: 20,
            suggestions_accepted: 14,
            suggestions_mismatched: 2,
            next_word_opportunities: 10,
            next_word_top1_hits: 4,
            next_word_top3_hits: 7,
            llm_next_word: NextWordHits { answers: 8, top1: 3, top3: 5 },
            blended_next_word: NextWordHits::default(),
            mid_word_opportunities: 10,
            mid_word_completed_words: 6,
        };
        acc.record_latency(0.5);

        let metrics = acc.finalize("chat", "Sohbet (Chat)", 3.0);
        assert!(metrics.p50_ms > 0.9 && metrics.p50_ms < 1.1);
        assert!(metrics.p95_ms > 1.8 && metrics.p95_ms < 2.0);
        assert!((metrics.ksr_percent - 28.0).abs() < 1e-6);
        assert!((metrics.acceptance_rate_percent - 70.0).abs() < 1e-6);
        assert!((metrics.false_accept_risk_percent - 10.0).abs() < 1e-6);
        assert!((metrics.top1_next_word_acc_percent - 40.0).abs() < 1e-6);
        assert!((metrics.top3_next_word_acc_percent - 70.0).abs() < 1e-6);
        assert!((metrics.mid_word_acc_percent - 60.0).abs() < 1e-6);
        assert!(metrics.passed_p95);
    }
}
