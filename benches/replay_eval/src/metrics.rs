//! Latency percentile (P50/P95/P99), Keystroke Savings Rate (KSR), Acceptance Rate,
//! and False-Accept Risk metrics for offline replay evaluation.

use std::collections::BTreeMap;

use nlp_engine::SilenceReason;
use serde::Serialize;

use crate::bootstrap::SentenceCounts;

/// Per-prefix-length bucket counters for `--diagnose`.
/// Index mapping: `0` = post-space (next word), `1` = 1 char, `2` = 2 chars,
/// `3` = 3 chars, `4` = 4 chars, `5` = 5+ chars.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct PrefixBucketStats {
    pub opportunities: usize,
    pub shown: usize,
    pub accepted: usize,
    pub prefix_hits: usize,
    pub silent: usize,
    /// Silent even though the exact target word was in the ungated candidate pool.
    pub target_in_pool_when_silent: usize,
    /// Silent even though a valid proper prefix of the target word was in the pool.
    pub prefix_in_pool_when_silent: usize,
}

impl PrefixBucketStats {
    pub fn add(&mut self, other: Self) {
        self.opportunities += other.opportunities;
        self.shown += other.shown;
        self.accepted += other.accepted;
        self.prefix_hits += other.prefix_hits;
        self.silent += other.silent;
        self.target_in_pool_when_silent += other.target_in_pool_when_silent;
        self.prefix_in_pool_when_silent += other.prefix_in_pool_when_silent;
    }
}

/// Silence & coverage diagnostics collected when `--diagnose` is enabled.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DiagnosticStats {
    pub enabled: bool,
    /// Buckets: `[post_space, len1, len2, len3, len4, len5+]`.
    pub buckets: [PrefixBucketStats; 6],
    /// Count of each silence reason label across all silent decision points.
    pub silence_reasons: BTreeMap<String, usize>,
    /// Count of each silence reason label for mid-word prefixes with `len >= 2`.
    pub mid_word_2plus_reasons: BTreeMap<String, usize>,
    /// Keystroke stats restricted strictly to the first word of each sentence (`word_idx == 0`).
    pub first_word: PrefixBucketStats,
    pub first_word_baseline_ks: usize,
    pub first_word_actual_ks: usize,
    /// Valid pure-ASCII target words at exact full length vs how many got overwritten by a wrong
    /// `ReplaceCurrentWord` (deasciifier corruption risk on real text).
    pub valid_ascii_words: usize,
    pub valid_ascii_corrupted: usize,
}

impl DiagnosticStats {
    pub fn bucket_index(prefix_len: usize) -> usize {
        prefix_len.min(5)
    }

    pub fn record_reason(&mut self, prefix_len: usize, reason: SilenceReason) {
        let key = reason.label().to_string();
        *self.silence_reasons.entry(key.clone()).or_insert(0) += 1;
        if prefix_len >= 2 {
            *self.mid_word_2plus_reasons.entry(key).or_insert(0) += 1;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        if !other.enabled {
            return;
        }
        self.enabled = true;
        for (dst, src) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            dst.add(*src);
        }
        for (k, &v) in &other.silence_reasons {
            *self.silence_reasons.entry(k.clone()).or_insert(0) += v;
        }
        for (k, &v) in &other.mid_word_2plus_reasons {
            *self.mid_word_2plus_reasons.entry(k.clone()).or_insert(0) += v;
        }
        self.first_word.add(other.first_word);
        self.first_word_baseline_ks += other.first_word_baseline_ks;
        self.first_word_actual_ks += other.first_word_actual_ks;
        self.valid_ascii_words += other.valid_ascii_words;
        self.valid_ascii_corrupted += other.valid_ascii_corrupted;
    }
}

/// Computed evaluation metrics for a single replay scenario.
#[derive(Debug, Clone, Serialize)]
pub struct ScenarioMetrics {
    pub id: String,
    pub name: String,
    pub sentences_evaluated: usize,
    pub events_timed: usize,
    pub baseline_keystrokes: usize,
    pub actual_keystrokes: usize,
    pub keystroke_opportunities: usize,
    pub suggestions_shown: usize,
    pub suggestions_accepted: usize,
    pub suggestions_mismatched: usize,
    /// Subset of `suggestions_mismatched` that were a valid proper prefix of the target word
    /// (e.g. suggesting "öğrenci" when target is "öğrencinin"), saving real keystrokes.
    pub suggestions_prefix_hit: usize,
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
    /// Share of shown suggestions that were valid proper prefixes of the target word.
    pub prefix_hit_rate_percent: f64,
    /// Share of keystroke opportunities where a suggestion was displayed.
    pub show_rate_percent: f64,
    /// Wrong (strictly mismatched) suggestions per saved keystroke.
    pub wrong_per_saved_keystroke: f64,
    pub false_accept_risk_percent: f64,
    pub passed_p95: bool,
    pub diagnostics: DiagnosticStats,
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
    pub keystroke_opportunities: usize,
    pub suggestions_shown: usize,
    pub suggestions_accepted: usize,
    pub suggestions_mismatched: usize,
    pub suggestions_prefix_hit: usize,
    pub next_word_opportunities: usize,
    pub next_word_top1_hits: usize,
    pub next_word_top3_hits: usize,
    /// The LLM alone, and weighed together with the Tier-1 engine.
    pub llm_next_word: NextWordHits,
    pub blended_next_word: NextWordHits,
    pub mid_word_opportunities: usize,
    pub mid_word_completed_words: usize,
    pub diagnostics: DiagnosticStats,
}

impl MetricsAccumulator {
    pub fn record_latency(&mut self, ms: f64) {
        self.latencies_ms.push(ms);
    }

    /// Snapshots the additive raw counters used by the ratio metrics.
    pub fn raw_counts(&self) -> SentenceCounts {
        SentenceCounts {
            baseline_keystrokes: self.baseline_keystrokes as u64,
            actual_keystrokes: self.actual_keystrokes as u64,
            keystroke_opportunities: self.keystroke_opportunities as u64,
            suggestions_shown: self.suggestions_shown as u64,
            suggestions_accepted: self.suggestions_accepted as u64,
            suggestions_mismatched: self.suggestions_mismatched as u64,
            suggestions_prefix_hit: self.suggestions_prefix_hit as u64,
            next_word_opportunities: self.next_word_opportunities as u64,
            next_word_top1_hits: self.next_word_top1_hits as u64,
            next_word_top3_hits: self.next_word_top3_hits as u64,
            mid_word_opportunities: self.mid_word_opportunities as u64,
            mid_word_completed_words: self.mid_word_completed_words as u64,
            llm_next_word_answers: self.llm_next_word.answers as u64,
            llm_next_word_top1: self.llm_next_word.top1 as u64,
            llm_next_word_top3: self.llm_next_word.top3 as u64,
            blended_next_word_answers: self.blended_next_word.answers as u64,
            blended_next_word_top1: self.blended_next_word.top1 as u64,
            blended_next_word_top3: self.blended_next_word.top3 as u64,
        }
    }

    pub fn finalize(&self, id: &str, name: &str, max_p95_ms: f64) -> ScenarioMetrics {
        let mut sorted = self.latencies_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let p50_ms = percentile(&sorted, 50.0);
        let p95_ms = percentile(&sorted, 95.0);
        let p99_ms = percentile(&sorted, 99.0);
        let max_ms = sorted.last().copied().unwrap_or(0.0);

        let saved_keystrokes = self.baseline_keystrokes as f64 - self.actual_keystrokes as f64;
        let ksr_percent = if self.baseline_keystrokes == 0 {
            0.0
        } else {
            (saved_keystrokes / self.baseline_keystrokes as f64 * 100.0).max(0.0)
        };

        let acceptance_rate_percent = if self.suggestions_shown == 0 {
            0.0
        } else {
            (self.suggestions_accepted as f64 / self.suggestions_shown as f64) * 100.0
        };

        let prefix_hit_rate_percent = if self.suggestions_shown == 0 {
            0.0
        } else {
            (self.suggestions_prefix_hit as f64 / self.suggestions_shown as f64) * 100.0
        };

        let show_rate_percent = if self.keystroke_opportunities == 0 {
            0.0
        } else {
            (self.suggestions_shown as f64 / self.keystroke_opportunities as f64) * 100.0
        };

        let wrong_per_saved_keystroke = if saved_keystrokes <= 0.0 {
            0.0
        } else {
            self.suggestions_mismatched as f64 / saved_keystrokes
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
            keystroke_opportunities: self.keystroke_opportunities,
            suggestions_shown: self.suggestions_shown,
            suggestions_accepted: self.suggestions_accepted,
            suggestions_mismatched: self.suggestions_mismatched,
            suggestions_prefix_hit: self.suggestions_prefix_hit,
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
            prefix_hit_rate_percent,
            show_rate_percent,
            wrong_per_saved_keystroke,
            false_accept_risk_percent,
            passed_p95: p95_ms < max_p95_ms,
            diagnostics: self.diagnostics.clone(),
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
        overall_acc.keystroke_opportunities += metrics.keystroke_opportunities;
        overall_acc.suggestions_shown += metrics.suggestions_shown;
        overall_acc.suggestions_accepted += metrics.suggestions_accepted;
        overall_acc.suggestions_mismatched += metrics.suggestions_mismatched;
        overall_acc.suggestions_prefix_hit += metrics.suggestions_prefix_hit;
        overall_acc.next_word_opportunities += metrics.next_word_opportunities;
        overall_acc.next_word_top1_hits += metrics.next_word_top1_hits;
        overall_acc.next_word_top3_hits += metrics.next_word_top3_hits;
        overall_acc.llm_next_word.add(metrics.llm_next_word);
        overall_acc.blended_next_word.add(metrics.blended_next_word);
        overall_acc.mid_word_opportunities += metrics.mid_word_opportunities;
        overall_acc.mid_word_completed_words += metrics.mid_word_completed_words;
        overall_acc.diagnostics.merge(&metrics.diagnostics);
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
        "{:<26} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>7} {:>5}\n",
        "Scenario", "Sents", "P50ms", "P95ms", "P99ms", "KSR%", "Top1NW", "Top3NW", "MidW%", "Acc%", "Pref%", "Show%", "W/KS", "FAR%", "Pass"
    ));
    out.push_str(&"-".repeat(134));
    out.push('\n');

    for s in &report.scenarios {
        out.push_str(&format!(
            "{:<26} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.2} {:>6.1}% {:>5}\n",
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
            s.prefix_hit_rate_percent,
            s.show_rate_percent,
            s.wrong_per_saved_keystroke,
            s.false_accept_risk_percent,
            if s.passed_p95 { "PASS" } else { "FAIL" }
        ));
    }

    out.push_str(&"-".repeat(134));
    out.push('\n');
    let o = &report.overall;
    out.push_str(&format!(
        "{:<26} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>6.2} {:>6.1}% {:>5}\n",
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
        o.prefix_hit_rate_percent,
        o.show_rate_percent,
        o.wrong_per_saved_keystroke,
        o.false_accept_risk_percent,
        if report.all_scenarios_passed {
            "PASS"
        } else {
            "FAIL"
        }
    ));
    let saved = o.baseline_keystrokes.saturating_sub(o.actual_keystrokes);
    let eff_acc = if o.suggestions_shown == 0 {
        0.0
    } else {
        (o.suggestions_accepted + o.suggestions_prefix_hit) as f64 / o.suggestions_shown as f64
            * 100.0
    };
    let wrong_excl_pref_per_ks = if saved == 0 {
        0.0
    } else {
        o.suggestions_mismatched.saturating_sub(o.suggestions_prefix_hit) as f64 / saved as f64
    };
    out.push_str(&format!(
        "Summary: shown={}/{} ({:.1}%), acc={} ({:.1}%), prefix_hit={} ({:.1}%, acc+pref={:.1}%), saved_ks={}, wrong/saved={:.2} (excl_pref={:.2})\n",
        o.suggestions_shown,
        o.keystroke_opportunities,
        o.show_rate_percent,
        o.suggestions_accepted,
        o.acceptance_rate_percent,
        o.suggestions_prefix_hit,
        o.prefix_hit_rate_percent,
        eff_acc,
        saved,
        o.wrong_per_saved_keystroke,
        wrong_excl_pref_per_ks,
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
    if o.diagnostics.enabled {
        out.push_str(&format_diagnostics(&o.diagnostics));
    }
    out
}

/// Formats silence & coverage diagnostics collected under `--diagnose`.
pub fn format_diagnostics(diag: &DiagnosticStats) -> String {
    let mut out = String::new();
    out.push_str("\n=== Susma ve Kapsama Tani Raporu (--diagnose) ===\n");
    out.push_str(&format!(
        "{:<16} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>10} {:>10}\n",
        "Konum / Harf", "Firsat", "Goster", "Oran%", "Dogru", "OnEk", "Suskun", "Listede%", "OnEkList%"
    ));
    out.push_str(&"-".repeat(88));
    out.push('\n');
    let labels = [
        "Bosluk (0)",
        "1 harf",
        "2 harf",
        "3 harf",
        "4 harf",
        "5+ harf",
    ];
    let pct = |n: usize, d: usize| if d == 0 { 0.0 } else { n as f64 / d as f64 * 100.0 };
    let mut mid2_total = PrefixBucketStats::default();
    for (idx, label) in labels.iter().enumerate() {
        let b = diag.buckets[idx];
        if idx >= 2 {
            mid2_total.add(b);
        }
        out.push_str(&format!(
            "{:<16} {:>7} {:>7} {:>6.1}% {:>7} {:>7} {:>7} {:>9.1}% {:>9.1}%\n",
            label,
            b.opportunities,
            b.shown,
            pct(b.shown, b.opportunities),
            b.accepted,
            b.prefix_hits,
            b.silent,
            pct(b.target_in_pool_when_silent, b.silent),
            pct(b.prefix_in_pool_when_silent, b.silent),
        ));
    }
    out.push_str(&"-".repeat(88));
    out.push('\n');
    out.push_str(&format!(
        "{:<16} {:>7} {:>7} {:>6.1}% {:>7} {:>7} {:>7} {:>9.1}% {:>9.1}%\n",
        "Kelime ici 2+",
        mid2_total.opportunities,
        mid2_total.shown,
        pct(mid2_total.shown, mid2_total.opportunities),
        mid2_total.accepted,
        mid2_total.prefix_hits,
        mid2_total.silent,
        pct(mid2_total.target_in_pool_when_silent, mid2_total.silent),
        pct(mid2_total.prefix_in_pool_when_silent, mid2_total.silent),
    ));

    let total_silent: usize = diag.silence_reasons.values().sum();
    if total_silent > 0 {
        out.push_str("\nSusma nedenleri (tum tuslar):\n");
        let mut rows: Vec<(&String, &usize)> = diag.silence_reasons.iter().collect();
        rows.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for (reason, &cnt) in rows {
            out.push_str(&format!(
                "  {:<24} {:>6} ({:>5.1}%)\n",
                reason,
                cnt,
                pct(cnt, total_silent)
            ));
        }
    }
    let mid2_silent: usize = diag.mid_word_2plus_reasons.values().sum();
    if mid2_silent > 0 {
        out.push_str("\nSusma nedenleri (kelime ici 2+ harf):\n");
        let mut rows: Vec<(&String, &usize)> = diag.mid_word_2plus_reasons.iter().collect();
        rows.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for (reason, &cnt) in rows {
            out.push_str(&format!(
                "  {:<24} {:>6} ({:>5.1}%)\n",
                reason,
                cnt,
                pct(cnt, mid2_silent)
            ));
        }
    }
    if diag.first_word.opportunities > 0 {
        let fw = diag.first_word;
        let saved = diag.first_word_baseline_ks.saturating_sub(diag.first_word_actual_ks);
        let ksr = pct(saved, diag.first_word_baseline_ks);
        let acc = pct(fw.accepted, fw.shown);
        let pref = pct(fw.prefix_hits, fw.shown);
        let show = pct(fw.shown, fw.opportunities);
        let wrong = fw.shown.saturating_sub(fw.accepted);
        let wks = if saved == 0 { 0.0 } else { wrong as f64 / saved as f64 };
        out.push_str(&format!(
            "\nIlk kelime (word_idx=0): KSR={ksr:.1}% ({saved}/{}), Acc={acc:.1}% ({}/{}), Pref={pref:.1}% ({}), Show={show:.1}% ({}/{}), W/KS={wks:.2}\n",
            diag.first_word_baseline_ks,
            fw.accepted,
            fw.shown,
            fw.prefix_hits,
            fw.shown,
            fw.opportunities,
        ));
    }
    if diag.valid_ascii_words > 0 {
        out.push_str(&format!(
            "Gecerli ASCII kelime bozma riski: {}/{} ({:.2}%)\n",
            diag.valid_ascii_corrupted,
            diag.valid_ascii_words,
            pct(diag.valid_ascii_corrupted, diag.valid_ascii_words),
        ));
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
            keystroke_opportunities: 80,
            suggestions_shown: 20,
            suggestions_accepted: 14,
            suggestions_mismatched: 2,
            suggestions_prefix_hit: 1,
            next_word_opportunities: 10,
            next_word_top1_hits: 4,
            next_word_top3_hits: 7,
            llm_next_word: NextWordHits { answers: 8, top1: 3, top3: 5 },
            blended_next_word: NextWordHits::default(),
            mid_word_opportunities: 10,
            mid_word_completed_words: 6,
            diagnostics: DiagnosticStats::default(),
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

    #[test]
    fn finalized_ratio_metrics_match_raw_count_formulas() {
        use crate::bootstrap::RatioMetric;

        let mut acc = MetricsAccumulator {
            latencies_ms: vec![0.5, 1.0],
            sentences_evaluated: 2,
            baseline_keystrokes: 120,
            actual_keystrokes: 90,
            keystroke_opportunities: 80,
            suggestions_shown: 25,
            suggestions_accepted: 15,
            suggestions_mismatched: 4,
            suggestions_prefix_hit: 3,
            next_word_opportunities: 12,
            next_word_top1_hits: 5,
            next_word_top3_hits: 8,
            llm_next_word: NextWordHits {
                answers: 9,
                top1: 4,
                top3: 6,
            },
            blended_next_word: NextWordHits {
                answers: 9,
                top1: 5,
                top3: 7,
            },
            mid_word_opportunities: 14,
            mid_word_completed_words: 7,
            diagnostics: DiagnosticStats::default(),
        };
        acc.record_latency(0.7);
        let m = acc.finalize("sample", "Sample", 3.0);
        let raw = acc.raw_counts();

        let expected = [
            (m.ksr_percent, RatioMetric::KsrPercent),
            (m.top1_next_word_acc_percent, RatioMetric::Top1NextWordAccPercent),
            (m.top3_next_word_acc_percent, RatioMetric::Top3NextWordAccPercent),
            (m.mid_word_acc_percent, RatioMetric::MidWordAccPercent),
            (m.acceptance_rate_percent, RatioMetric::AcceptanceRatePercent),
            (m.prefix_hit_rate_percent, RatioMetric::PrefixHitRatePercent),
            (m.show_rate_percent, RatioMetric::ShowRatePercent),
            (m.wrong_per_saved_keystroke, RatioMetric::WrongPerSavedKeystroke),
            (m.false_accept_risk_percent, RatioMetric::FalseAcceptRiskPercent),
        ];
        for (actual, metric) in expected {
            let from_raw = metric.value(&raw);
            assert!(
                (actual - from_raw).abs() < 1e-9,
                "{}: finalize={actual}, raw={from_raw}",
                metric.name()
            );
        }
        let llm_top1 = RatioMetric::LlmNextWordTop1.value(&raw);
        assert!((m.llm_next_word.top1 as f64 / m.llm_next_word.answers as f64 * 100.0 - llm_top1).abs() < 1e-9);
        let blend_top3 = RatioMetric::BlendedNextWordTop3.value(&raw);
        assert!((m.blended_next_word.top3 as f64 / m.blended_next_word.answers as f64 * 100.0 - blend_top3).abs() < 1e-9);
    }
}
