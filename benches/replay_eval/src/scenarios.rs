//! Four realistic Turkish keystroke-by-keystroke replay evaluation scenarios:
//! 1. Sohbet (Chat)
//! 2. Resmi E-posta (Email)
//! 3. TR+EN Teknik (Tech)
//! 4. ASCII Türkçe (Deasciify)

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use core_types::{tokenize_turkish_lower, AppCategory};

/// Single sentence pair for keystroke replay evaluation.
#[derive(Debug, Clone)]
pub struct ReplayCase {
    /// Sequence of characters the simulated user types (may be ASCII in deasciify scenario).
    pub typed_input: Cow<'static, str>,
    /// Ground-truth target Turkish sentence the user intends to produce.
    pub expected_target: Cow<'static, str>,
}

impl ReplayCase {
    pub const fn borrowed(typed_input: &'static str, expected_target: &'static str) -> Self {
        Self {
            typed_input: Cow::Borrowed(typed_input),
            expected_target: Cow::Borrowed(expected_target),
        }
    }

    pub fn owned(typed_input: String, expected_target: String) -> Self {
        Self {
            typed_input: Cow::Owned(typed_input),
            expected_target: Cow::Owned(expected_target),
        }
    }
}

/// Complete domain-specific keystroke replay scenario.
#[derive(Debug, Clone)]
pub struct ReplayScenario {
    pub id: &'static str,
    pub name: &'static str,
    pub app_category: AppCategory,
    pub process_name: &'static str,
    pub deasciify_enabled: bool,
    pub cases: Vec<ReplayCase>,
}

/// Returns the 4 canonical Turkish replay evaluation scenarios.
pub fn build_scenarios() -> Vec<ReplayScenario> {
    vec![
        ReplayScenario {
            id: "chat",
            name: "Sohbet (Chat)",
            app_category: AppCategory::Chat,
            process_name: "whatsapp.exe",
            deasciify_enabled: true,
            cases: vec![
                ReplayCase::borrowed("çok güzel oldu", "çok güzel oldu"),
                ReplayCase::borrowed("merhaba nasılsın", "merhaba nasılsın"),
                ReplayCase::borrowed("tamamdır görüşürüz", "tamamdır görüşürüz"),
                ReplayCase::borrowed("teşekkürler kolay gelsin", "teşekkürler kolay gelsin"),
                ReplayCase::borrowed(
                    "iyi akşamlar birazdan geliyorum",
                    "iyi akşamlar birazdan geliyorum",
                ),
                ReplayCase::borrowed("harika oldu eyvallah", "harika oldu eyvallah"),
            ],
        },
        ReplayScenario {
            id: "email",
            name: "Resmi E-posta (Email)",
            app_category: AppCategory::Email,
            process_name: "outlook.exe",
            deasciify_enabled: true,
            cases: vec![
                ReplayCase::borrowed("bilgilerinize sunarım", "bilgilerinize sunarım"),
                ReplayCase::borrowed("saygılarımla", "saygılarımla"),
                ReplayCase::borrowed("iyi çalışmalar dilerim", "iyi çalışmalar dilerim"),
                ReplayCase::borrowed("geri dönüşünüzü bekliyorum", "geri dönüşünüzü bekliyorum"),
                ReplayCase::borrowed("gereğini arz ederim", "gereğini arz ederim"),
                ReplayCase::borrowed(
                    "toplantı notlarını iletiyorum",
                    "toplantı notlarını iletiyorum",
                ),
                ReplayCase::borrowed("ek olarak paylaşıyorum", "ek olarak paylaşıyorum"),
            ],
        },
        ReplayScenario {
            id: "tech",
            name: "TR+EN Teknik (Tech)",
            app_category: AppCategory::Tech,
            process_name: "chrome.exe",
            deasciify_enabled: true,
            cases: vec![
                ReplayCase::borrowed("docker'ı ayağa kaldırdım", "docker'ı ayağa kaldırdım"),
                ReplayCase::borrowed("pr'ı merge edelim", "pr'ı merge edelim"),
                ReplayCase::borrowed(
                    "api'nin latency değerini debug ediyorum",
                    "api'nin latency değerini debug ediyorum",
                ),
                ReplayCase::borrowed("deploy ettim", "deploy ettim"),
                ReplayCase::borrowed("commit attım test edelim", "commit attım test edelim"),
                ReplayCase::borrowed("refactor edelim review ettim", "refactor edelim review ettim"),
            ],
        },
        ReplayScenario {
            id: "deasciify",
            name: "ASCII Türkçe (Deasciify)",
            app_category: AppCategory::Chat,
            process_name: "discord.exe",
            deasciify_enabled: true,
            cases: vec![
                ReplayCase::borrowed("cok guzel oldu", "çok güzel oldu"),
                ReplayCase::borrowed("tesekkurler gorusuruz", "teşekkürler görüşürüz"),
                ReplayCase::borrowed("trafik kazasinda oldu", "trafik kazasında öldü"),
                ReplayCase::borrowed("turkce klavye", "türkçe klavye"),
                ReplayCase::borrowed(
                    "cok tesekkurler kolay gelsin",
                    "çok teşekkürler kolay gelsin",
                ),
            ],
        },
    ]
}

/// Which half of each loaded domain file to evaluate (`All`, `First` = tune, `Second` = val).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DevSplit {
    #[default]
    All,
    First,
    Second,
}

/// Loads the 4 held-out domain evaluation sets (`chat.txt`, `email_formal.txt`, `tech.txt`,
/// `general.txt`) from `heldout_dir` with an optional deterministic first/second half split.
pub fn load_heldout_scenarios_split(
    heldout_dir: &Path,
    limit_per_domain: Option<usize>,
    split: DevSplit,
) -> Result<Vec<ReplayScenario>, String> {
    let specs: &[(&'static str, &'static str, &'static str, AppCategory, &'static str)] = &[
        (
            "heldout_chat",
            "Held-Out Chat",
            "chat.txt",
            AppCategory::Chat,
            "whatsapp.exe",
        ),
        (
            "heldout_email_formal",
            "Held-Out Email/Formal",
            "email_formal.txt",
            AppCategory::Email,
            "outlook.exe",
        ),
        (
            "heldout_tech",
            "Held-Out Tech",
            "tech.txt",
            AppCategory::Tech,
            "chrome.exe",
        ),
        (
            "heldout_general",
            "Held-Out General",
            "general.txt",
            AppCategory::General,
            "notepad.exe",
        ),
    ];

    let mut scenarios = Vec::with_capacity(specs.len());
    for &(id, name, filename, app_category, process_name) in specs {
        let path = heldout_dir.join(filename);
        let file = File::open(&path).map_err(|e| {
            format!(
                "Failed to open held-out domain file '{}': {e}",
                path.display()
            )
        })?;
        let reader = BufReader::new(file);
        let mut cases = Vec::new();
        let max_cases = limit_per_domain.unwrap_or(usize::MAX);

        for line_res in reader.lines() {
            if cases.len() >= max_cases {
                break;
            }
            let line = line_res
                .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            // Support either `<typed>\t<expected>` or plain Turkish sentence
            if let Some((typed_raw, target_raw)) = trimmed.split_once('\t') {
                let typed = tokenize_turkish_lower(typed_raw).join(" ");
                let target = tokenize_turkish_lower(target_raw).join(" ");
                if !typed.is_empty()
                    && typed.split_whitespace().count() == target.split_whitespace().count()
                {
                    cases.push(ReplayCase::owned(typed, target));
                }
            } else {
                let norm = tokenize_turkish_lower(trimmed).join(" ");
                if !norm.is_empty() {
                    cases.push(ReplayCase::owned(norm.clone(), norm));
                }
            }
        }

        if cases.is_empty() {
            return Err(format!(
                "Held-out file '{}' contained zero valid test sentences",
                path.display()
            ));
        }

        if cases.len() >= 2 {
            let mid = cases.len() / 2;
            match split {
                DevSplit::All => {}
                DevSplit::First => cases.truncate(mid),
                DevSplit::Second => {
                    cases = cases.split_off(mid);
                }
            }
        }

        scenarios.push(ReplayScenario {
            id,
            name,
            app_category,
            process_name,
            deasciify_enabled: true,
            cases,
        });
    }

    Ok(scenarios)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_scenarios_are_populated_with_matching_word_counts() {
        let scenarios = build_scenarios();
        assert_eq!(scenarios.len(), 4);
        for sc in &scenarios {
            assert!(!sc.cases.is_empty(), "scenario {} must have cases", sc.id);
            for case in &sc.cases {
                let typed_words: Vec<&str> = case.typed_input.split_whitespace().collect();
                let target_words: Vec<&str> = case.expected_target.split_whitespace().collect();
                assert_eq!(
                    typed_words.len(),
                    target_words.len(),
                    "word count mismatch in scenario {}: '{}' vs '{}'",
                    sc.id,
                    case.typed_input,
                    case.expected_target
                );
            }
        }
    }
}
