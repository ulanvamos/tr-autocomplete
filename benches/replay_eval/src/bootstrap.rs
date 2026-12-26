//! Sentence-level bootstrap confidence intervals for the replay evaluation ratio metrics.
//!
//! A sentence is the resampling unit. For every replicate the additive raw counters of the
//! resampled sentences are summed and each ratio is recomputed from those summed
//! numerators/denominators (never as the mean of per-sentence ratios).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Fixed seed so bootstrap intervals are reproducible across runs.
pub const BOOTSTRAP_SEED: u64 = 0x5452_464C_3230_3236; // "TRFL2026"

/// Additive raw counters for one sentence (or summed over a resample/total).
///
/// Every ratio metric is a function of these sums:
/// - `ksr_percent`: `(baseline_keystrokes - actual_keystrokes) / baseline_keystrokes * 100`
/// - `acceptance_rate_percent`: `suggestions_accepted / suggestions_shown * 100`
/// - `prefix_hit_rate_percent`: `suggestions_prefix_hit / suggestions_shown * 100`
/// - `show_rate_percent`: `suggestions_shown / keystroke_opportunities * 100`
/// - `false_accept_risk_percent`: `suggestions_mismatched / suggestions_shown * 100`
/// - `mid_word_acc_percent`: `mid_word_completed_words / mid_word_opportunities * 100`
/// - `top1_next_word_acc_percent`: `next_word_top1_hits / next_word_opportunities * 100`
/// - `top3_next_word_acc_percent`: `next_word_top3_hits / next_word_opportunities * 100`
/// - `wrong_per_saved_keystroke`: `suggestions_mismatched / (baseline_keystrokes - actual_keystrokes)`
/// - `llm_next_word.top1` / `.top3`: `llm_next_word_top{1,3} / llm_next_word_answers * 100`
/// - `blended_next_word.top1` / `.top3`: `blended_next_word_top{1,3} / blended_next_word_answers * 100`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SentenceCounts {
    pub baseline_keystrokes: u64,
    pub actual_keystrokes: u64,
    pub keystroke_opportunities: u64,
    pub suggestions_shown: u64,
    pub suggestions_accepted: u64,
    pub suggestions_mismatched: u64,
    pub suggestions_prefix_hit: u64,
    pub next_word_opportunities: u64,
    pub next_word_top1_hits: u64,
    pub next_word_top3_hits: u64,
    pub mid_word_opportunities: u64,
    pub mid_word_completed_words: u64,
    pub llm_next_word_answers: u64,
    pub llm_next_word_top1: u64,
    pub llm_next_word_top3: u64,
    pub blended_next_word_answers: u64,
    pub blended_next_word_top1: u64,
    pub blended_next_word_top3: u64,
}

impl SentenceCounts {
    pub fn add_assign(&mut self, other: &Self) {
        self.baseline_keystrokes += other.baseline_keystrokes;
        self.actual_keystrokes += other.actual_keystrokes;
        self.keystroke_opportunities += other.keystroke_opportunities;
        self.suggestions_shown += other.suggestions_shown;
        self.suggestions_accepted += other.suggestions_accepted;
        self.suggestions_mismatched += other.suggestions_mismatched;
        self.suggestions_prefix_hit += other.suggestions_prefix_hit;
        self.next_word_opportunities += other.next_word_opportunities;
        self.next_word_top1_hits += other.next_word_top1_hits;
        self.next_word_top3_hits += other.next_word_top3_hits;
        self.mid_word_opportunities += other.mid_word_opportunities;
        self.mid_word_completed_words += other.mid_word_completed_words;
        self.llm_next_word_answers += other.llm_next_word_answers;
        self.llm_next_word_top1 += other.llm_next_word_top1;
        self.llm_next_word_top3 += other.llm_next_word_top3;
        self.blended_next_word_answers += other.blended_next_word_answers;
        self.blended_next_word_top1 += other.blended_next_word_top1;
        self.blended_next_word_top3 += other.blended_next_word_top3;
    }

    /// Returns `self - earlier` counter by counter (all counters are monotonically increasing).
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            baseline_keystrokes: self.baseline_keystrokes - earlier.baseline_keystrokes,
            actual_keystrokes: self.actual_keystrokes - earlier.actual_keystrokes,
            keystroke_opportunities: self.keystroke_opportunities - earlier.keystroke_opportunities,
            suggestions_shown: self.suggestions_shown - earlier.suggestions_shown,
            suggestions_accepted: self.suggestions_accepted - earlier.suggestions_accepted,
            suggestions_mismatched: self.suggestions_mismatched - earlier.suggestions_mismatched,
            suggestions_prefix_hit: self.suggestions_prefix_hit - earlier.suggestions_prefix_hit,
            next_word_opportunities: self.next_word_opportunities - earlier.next_word_opportunities,
            next_word_top1_hits: self.next_word_top1_hits - earlier.next_word_top1_hits,
            next_word_top3_hits: self.next_word_top3_hits - earlier.next_word_top3_hits,
            mid_word_opportunities: self.mid_word_opportunities - earlier.mid_word_opportunities,
            mid_word_completed_words: self.mid_word_completed_words - earlier.mid_word_completed_words,
            llm_next_word_answers: self.llm_next_word_answers - earlier.llm_next_word_answers,
            llm_next_word_top1: self.llm_next_word_top1 - earlier.llm_next_word_top1,
            llm_next_word_top3: self.llm_next_word_top3 - earlier.llm_next_word_top3,
            blended_next_word_answers: self.blended_next_word_answers
                - earlier.blended_next_word_answers,
            blended_next_word_top1: self.blended_next_word_top1 - earlier.blended_next_word_top1,
            blended_next_word_top3: self.blended_next_word_top3 - earlier.blended_next_word_top3,
        }
    }
}

/// Sums the counters of all given rows.
pub fn totals_of(rows: &[SentenceCounts]) -> SentenceCounts {
    let mut totals = SentenceCounts::default();
    for row in rows {
        totals.add_assign(row);
    }
    totals
}

/// Ratio metrics whose point value and bootstrap CI can be reported from sentence counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RatioMetric {
    KsrPercent,
    Top1NextWordAccPercent,
    Top3NextWordAccPercent,
    MidWordAccPercent,
    AcceptanceRatePercent,
    PrefixHitRatePercent,
    ShowRatePercent,
    WrongPerSavedKeystroke,
    FalseAcceptRiskPercent,
    LlmNextWordTop1,
    LlmNextWordTop3,
    BlendedNextWordTop1,
    BlendedNextWordTop3,
}

impl RatioMetric {
    /// Every ratio metric, in the order of the replay evaluation table.
    pub const ALL: [RatioMetric; 13] = [
        RatioMetric::KsrPercent,
        RatioMetric::Top1NextWordAccPercent,
        RatioMetric::Top3NextWordAccPercent,
        RatioMetric::MidWordAccPercent,
        RatioMetric::AcceptanceRatePercent,
        RatioMetric::PrefixHitRatePercent,
        RatioMetric::ShowRatePercent,
        RatioMetric::WrongPerSavedKeystroke,
        RatioMetric::FalseAcceptRiskPercent,
        RatioMetric::LlmNextWordTop1,
        RatioMetric::LlmNextWordTop3,
        RatioMetric::BlendedNextWordTop1,
        RatioMetric::BlendedNextWordTop3,
    ];

    /// Metric name; matches the existing `ScenarioMetrics` field names (dotted for the
    /// nested next-word hit blocks).
    pub fn name(self) -> &'static str {
        match self {
            RatioMetric::KsrPercent => "ksr_percent",
            RatioMetric::Top1NextWordAccPercent => "top1_next_word_acc_percent",
            RatioMetric::Top3NextWordAccPercent => "top3_next_word_acc_percent",
            RatioMetric::MidWordAccPercent => "mid_word_acc_percent",
            RatioMetric::AcceptanceRatePercent => "acceptance_rate_percent",
            RatioMetric::PrefixHitRatePercent => "prefix_hit_rate_percent",
            RatioMetric::ShowRatePercent => "show_rate_percent",
            RatioMetric::WrongPerSavedKeystroke => "wrong_per_saved_keystroke",
            RatioMetric::FalseAcceptRiskPercent => "false_accept_risk_percent",
            RatioMetric::LlmNextWordTop1 => "llm_next_word.top1",
            RatioMetric::LlmNextWordTop3 => "llm_next_word.top3",
            RatioMetric::BlendedNextWordTop1 => "blended_next_word.top1",
            RatioMetric::BlendedNextWordTop3 => "blended_next_word.top3",
        }
    }

    /// Computes the metric from summed counters, exactly like `MetricsAccumulator::finalize`.
    pub fn value(self, totals: &SentenceCounts) -> f64 {
        match self {
            RatioMetric::KsrPercent => {
                if totals.baseline_keystrokes == 0 {
                    0.0
                } else {
                    (saved_keystrokes(totals) as f64 / totals.baseline_keystrokes as f64 * 100.0)
                        .max(0.0)
                }
            }
            RatioMetric::Top1NextWordAccPercent => ratio_percent(
                totals.next_word_top1_hits,
                totals.next_word_opportunities,
            ),
            RatioMetric::Top3NextWordAccPercent => ratio_percent(
                totals.next_word_top3_hits,
                totals.next_word_opportunities,
            ),
            RatioMetric::MidWordAccPercent => ratio_percent(
                totals.mid_word_completed_words,
                totals.mid_word_opportunities,
            ),
            RatioMetric::AcceptanceRatePercent => {
                ratio_percent(totals.suggestions_accepted, totals.suggestions_shown)
            }
            RatioMetric::PrefixHitRatePercent => {
                ratio_percent(totals.suggestions_prefix_hit, totals.suggestions_shown)
            }
            RatioMetric::ShowRatePercent => {
                ratio_percent(totals.suggestions_shown, totals.keystroke_opportunities)
            }
            RatioMetric::WrongPerSavedKeystroke => {
                let saved = saved_keystrokes(totals);
                if saved <= 0 {
                    0.0
                } else {
                    totals.suggestions_mismatched as f64 / saved as f64
                }
            }
            RatioMetric::FalseAcceptRiskPercent => {
                ratio_percent(totals.suggestions_mismatched, totals.suggestions_shown)
            }
            RatioMetric::LlmNextWordTop1 => {
                ratio_percent(totals.llm_next_word_top1, totals.llm_next_word_answers)
            }
            RatioMetric::LlmNextWordTop3 => {
                ratio_percent(totals.llm_next_word_top3, totals.llm_next_word_answers)
            }
            RatioMetric::BlendedNextWordTop1 => ratio_percent(
                totals.blended_next_word_top1,
                totals.blended_next_word_answers,
            ),
            RatioMetric::BlendedNextWordTop3 => ratio_percent(
                totals.blended_next_word_top3,
                totals.blended_next_word_answers,
            ),
        }
    }
}

fn ratio_percent(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64 * 100.0
    }
}

fn saved_keystrokes(totals: &SentenceCounts) -> i64 {
    totals.baseline_keystrokes as i64 - totals.actual_keystrokes as i64
}

/// Bootstrap 95% percentile confidence interval and full-sample point value of one metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetricInterval {
    pub value: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Sentence-level bootstrap result for one sample (a scenario or the overall set).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BootstrapSummary {
    pub replicates: usize,
    pub seed: u64,
    pub sentences: usize,
    pub metrics: BTreeMap<String, MetricInterval>,
}

/// Paired bootstrap result for one metric: values of both runs and the `B - A` difference CI.
#[allow(dead_code)] // Used by the `replay_compare` binary and tests.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PairMetricDiff {
    pub a: f64,
    pub b: f64,
    pub diff: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Paired sentence-level bootstrap result comparing run B against run A on the same sentences.
#[allow(dead_code)] // Used by the `replay_compare` binary and tests.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PairedBootstrapSummary {
    pub replicates: usize,
    pub seed: u64,
    pub sentences: usize,
    pub metrics: BTreeMap<String, PairMetricDiff>,
}

/// Deterministic SplitMix64 PRNG (no external dependency needed).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform index in `0..n` via multiply-high (deterministic, unbiased enough for bootstrap).
    fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Linear-interpolation quantile (`q` in `0.0..=1.0`) over an ascending sorted slice.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

fn summarize_samples(
    samples: &mut [Vec<f64>],
    point: &[f64],
) -> BTreeMap<String, MetricInterval> {
    let mut metrics = BTreeMap::new();
    for (idx, metric) in RatioMetric::ALL.iter().enumerate() {
        let values = &mut samples[idx];
        let (ci_low, ci_high) = if values.is_empty() {
            (point[idx], point[idx])
        } else {
            values.sort_by(|a, b| a.total_cmp(b));
            (quantile(values, 0.025), quantile(values, 0.975))
        };
        metrics.insert(
            metric.name().to_string(),
            MetricInterval {
                value: point[idx],
                ci_low,
                ci_high,
            },
        );
    }
    metrics
}

/// Sentence-level bootstrap for every ratio metric on one list of sentences.
pub fn bootstrap_summary(
    rows: &[SentenceCounts],
    replicates: usize,
    seed: u64,
) -> BootstrapSummary {
    let n = rows.len();
    let full_totals = totals_of(rows);
    let point: Vec<f64> = RatioMetric::ALL
        .iter()
        .map(|m| m.value(&full_totals))
        .collect();
    let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(replicates); RatioMetric::ALL.len()];

    if replicates > 0 && n > 0 {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..replicates {
            let mut totals = SentenceCounts::default();
            for _ in 0..n {
                let idx = rng.below(n);
                totals.add_assign(&rows[idx]);
            }
            for (metric_idx, metric) in RatioMetric::ALL.iter().enumerate() {
                samples[metric_idx].push(metric.value(&totals));
            }
        }
    }

    BootstrapSummary {
        replicates,
        seed,
        sentences: n,
        metrics: summarize_samples(&mut samples, &point),
    }
}

/// Paired sentence-level bootstrap: both runs are resampled with the same sentence indices
/// (same draw), and each replicate computes `metric(B_sample) - metric(A_sample)`.
#[allow(dead_code)] // Used by the `replay_compare` binary and tests.
pub fn paired_bootstrap_summary(
    a: &[SentenceCounts],
    b: &[SentenceCounts],
    replicates: usize,
    seed: u64,
) -> PairedBootstrapSummary {
    assert_eq!(
        a.len(),
        b.len(),
        "paired bootstrap requires the same number of sentences in both runs"
    );
    let n = a.len();
    let totals_a = totals_of(a);
    let totals_b = totals_of(b);
    let point_a: Vec<f64> = RatioMetric::ALL.iter().map(|m| m.value(&totals_a)).collect();
    let point_b: Vec<f64> = RatioMetric::ALL.iter().map(|m| m.value(&totals_b)).collect();
    let point_diff: Vec<f64> = point_b
        .iter()
        .zip(point_a.iter())
        .map(|(b_val, a_val)| b_val - a_val)
        .collect();

    let mut diffs: Vec<Vec<f64>> = vec![Vec::with_capacity(replicates); RatioMetric::ALL.len()];
    if replicates > 0 && n > 0 {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..replicates {
            let mut sample_a = SentenceCounts::default();
            let mut sample_b = SentenceCounts::default();
            for _ in 0..n {
                let idx = rng.below(n);
                sample_a.add_assign(&a[idx]);
                sample_b.add_assign(&b[idx]);
            }
            for (metric_idx, metric) in RatioMetric::ALL.iter().enumerate() {
                diffs[metric_idx].push(metric.value(&sample_b) - metric.value(&sample_a));
            }
        }
    }

    let mut metrics = BTreeMap::new();
    for (idx, metric) in RatioMetric::ALL.iter().enumerate() {
        let values = &mut diffs[idx];
        let (ci_low, ci_high) = if values.is_empty() {
            (point_diff[idx], point_diff[idx])
        } else {
            values.sort_by(|x, y| x.total_cmp(y));
            (quantile(values, 0.025), quantile(values, 0.975))
        };
        metrics.insert(
            metric.name().to_string(),
            PairMetricDiff {
                a: point_a[idx],
                b: point_b[idx],
                diff: point_diff[idx],
                ci_low,
                ci_high,
            },
        );
    }

    PairedBootstrapSummary {
        replicates,
        seed,
        sentences: n,
        metrics,
    }
}

/// Formats one block of a [`BootstrapSummary`] for CLI output.
pub fn format_bootstrap_block(title: &str, summary: &BootstrapSummary) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "\n[{}] n={}, B={}, tohum={}\n",
        title, summary.sentences, summary.replicates, summary.seed
    ));
    out.push_str(&format!(
        "{:<32} {:>10} {:>10} {:>10}\n",
        "Metrik", "Deger", "Alt95", "Ust95"
    ));
    for metric in RatioMetric::ALL {
        if let Some(interval) = summary.metrics.get(metric.name()) {
            out.push_str(&format!(
                "{:<32} {:>10.4} {:>10.4} {:>10.4}\n",
                metric.name(),
                interval.value,
                interval.ci_low,
                interval.ci_high
            ));
        }
    }
    out
}

/// One sentence's raw numerator/denominator counters in `--per-sentence-out` JSONL files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentenceRecord {
    pub id: String,
    pub scenario_id: String,
    pub index: usize,
    pub text: String,
    pub counts: SentenceCounts,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(update: impl FnOnce(&mut SentenceCounts)) -> SentenceCounts {
        let mut c = SentenceCounts::default();
        update(&mut c);
        c
    }

    fn sample_rows() -> Vec<SentenceCounts> {
        vec![
            counts(|c| {
                c.baseline_keystrokes = 50;
                c.actual_keystrokes = 40;
                c.keystroke_opportunities = 30;
                c.suggestions_shown = 6;
                c.suggestions_accepted = 4;
                c.suggestions_mismatched = 1;
                c.suggestions_prefix_hit = 1;
                c.next_word_opportunities = 5;
                c.next_word_top1_hits = 2;
                c.next_word_top3_hits = 3;
                c.mid_word_opportunities = 12;
                c.mid_word_completed_words = 5;
                c.llm_next_word_answers = 4;
                c.llm_next_word_top1 = 1;
                c.llm_next_word_top3 = 2;
                c.blended_next_word_answers = 4;
                c.blended_next_word_top1 = 2;
                c.blended_next_word_top3 = 3;
            }),
            counts(|c| {
                c.baseline_keystrokes = 30;
                c.actual_keystrokes = 28;
                c.keystroke_opportunities = 20;
                c.suggestions_shown = 2;
                c.suggestions_accepted = 1;
                c.suggestions_mismatched = 0;
                c.suggestions_prefix_hit = 0;
                c.next_word_opportunities = 3;
                c.next_word_top1_hits = 1;
                c.next_word_top3_hits = 2;
                c.mid_word_opportunities = 8;
                c.mid_word_completed_words = 2;
                c.llm_next_word_answers = 2;
                c.llm_next_word_top1 = 0;
                c.llm_next_word_top3 = 1;
                c.blended_next_word_answers = 2;
                c.blended_next_word_top1 = 1;
                c.blended_next_word_top3 = 2;
            }),
            counts(|c| {
                c.baseline_keystrokes = 20;
                c.actual_keystrokes = 19;
                c.keystroke_opportunities = 15;
                c.suggestions_shown = 5;
                c.suggestions_accepted = 1;
                c.suggestions_mismatched = 2;
                c.suggestions_prefix_hit = 1;
                c.next_word_opportunities = 2;
                c.next_word_top1_hits = 0;
                c.next_word_top3_hits = 0;
                c.mid_word_opportunities = 4;
                c.mid_word_completed_words = 1;
                c.llm_next_word_answers = 1;
                c.llm_next_word_top1 = 0;
                c.llm_next_word_top3 = 0;
                c.blended_next_word_answers = 1;
                c.blended_next_word_top1 = 0;
                c.blended_next_word_top3 = 0;
            }),
        ]
    }

    #[test]
    fn bootstrap_same_seed_gives_identical_results() {
        let rows = sample_rows();
        let first = bootstrap_summary(&rows, 300, BOOTSTRAP_SEED);
        let second = bootstrap_summary(&rows, 300, BOOTSTRAP_SEED);
        assert_eq!(first, second);
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        assert_eq!(first.sentences, 3);
        assert_eq!(first.replicates, 300);
        for metric in RatioMetric::ALL {
            let interval = first
                .metrics
                .get(metric.name())
                .unwrap_or_else(|| panic!("missing metric {}", metric.name()));
            assert!(interval.ci_low <= interval.ci_high);
            assert!(interval.ci_low.is_finite() && interval.ci_high.is_finite());
        }
    }

    #[test]
    fn ratio_metrics_use_summed_numerator_and_denominator() {
        // Sentence ratios: 1/1 = 100% and 0/3 = 0%. Mean of ratios = 50%,
        // but summed numerator/denominator = 1/4 = 25%.
        let rows = vec![
            counts(|c| {
                c.suggestions_shown = 1;
                c.suggestions_accepted = 1;
            }),
            counts(|c| {
                c.suggestions_shown = 3;
                c.suggestions_accepted = 0;
            }),
        ];
        let totals = totals_of(&rows);
        assert!((RatioMetric::AcceptanceRatePercent.value(&totals) - 25.0).abs() < 1e-9);
        let summary = bootstrap_summary(&rows, 200, BOOTSTRAP_SEED);
        let acceptance = &summary.metrics["acceptance_rate_percent"];
        assert!((acceptance.value - 25.0).abs() < 1e-9);
        // Every bootstrap resample of these two sentences is a ratio of summed counts
        // (0%, 25% or 100%), never the average of sentence ratios (50%).
        assert!(acceptance.ci_low >= 0.0 && acceptance.ci_high <= 100.0);

        // KSR: saved 5/10 = 50% and 0/20 = 0%. Mean = 25%, pooled = 5/30 = 16.67%.
        let ksr_rows = vec![
            counts(|c| {
                c.baseline_keystrokes = 10;
                c.actual_keystrokes = 5;
            }),
            counts(|c| {
                c.baseline_keystrokes = 20;
                c.actual_keystrokes = 20;
            }),
        ];
        let ksr_totals = totals_of(&ksr_rows);
        let expected = 5.0 / 30.0 * 100.0;
        assert!((RatioMetric::KsrPercent.value(&ksr_totals) - expected).abs() < 1e-9);
    }

    #[test]
    fn paired_bootstrap_uses_same_resampling_for_both_runs() {
        let a = vec![
            counts(|c| {
                c.suggestions_shown = 4;
                c.suggestions_accepted = 1;
            }),
            counts(|c| {
                c.suggestions_shown = 2;
                c.suggestions_accepted = 2;
            }),
        ];
        // Identical runs: any paired draw yields difference exactly 0 for every metric.
        let identical = paired_bootstrap_summary(&a, &a, 250, BOOTSTRAP_SEED);
        assert_eq!(
            identical,
            paired_bootstrap_summary(&a, &a, 250, BOOTSTRAP_SEED)
        );
        for (name, metric) in &identical.metrics {
            assert!(metric.diff.abs() < 1e-12, "{name} diff = {}", metric.diff);
            assert!(
                metric.ci_low.abs() < 1e-12 && metric.ci_high.abs() < 1e-12,
                "{name} CI = [{}, {}]",
                metric.ci_low,
                metric.ci_high
            );
        }

        // Difference is B - A.
        let single_a = vec![counts(|c| {
            c.suggestions_shown = 4;
            c.suggestions_accepted = 1;
        })];
        let single_b = vec![counts(|c| {
            c.suggestions_shown = 4;
            c.suggestions_accepted = 3;
        })];
        let paired = paired_bootstrap_summary(&single_a, &single_b, 50, BOOTSTRAP_SEED);
        let acc = &paired.metrics["acceptance_rate_percent"];
        assert!((acc.a - 25.0).abs() < 1e-9);
        assert!((acc.b - 75.0).abs() < 1e-9);
        assert!((acc.diff - 50.0).abs() < 1e-9);
        assert!((acc.ci_low - 50.0).abs() < 1e-9);
        assert!((acc.ci_high - 50.0).abs() < 1e-9);
    }

    #[test]
    fn since_subtracts_each_counter() {
        let before = counts(|c| {
            c.baseline_keystrokes = 10;
            c.suggestions_shown = 2;
            c.llm_next_word_answers = 1;
        });
        let after = counts(|c| {
            c.baseline_keystrokes = 25;
            c.suggestions_shown = 6;
            c.llm_next_word_answers = 4;
        });
        let delta = after.since(&before);
        assert_eq!(delta.baseline_keystrokes, 15);
        assert_eq!(delta.suggestions_shown, 4);
        assert_eq!(delta.llm_next_word_answers, 3);
        assert_eq!(delta.actual_keystrokes, 0);
    }
}
