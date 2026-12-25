//! Lifetime usage statistics. Stores daily counters only, never any typed text.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::metrics::SessionMetrics;

const MAX_DAYS: usize = 400;
const SAVE_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Counters {
    shown: u64,
    accepted: u64,
    undone: u64,
    saved: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct DayEntry {
    /// Days since 1970-01-01 in local time.
    day: i64,
    #[serde(flatten)]
    counters: Counters,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct UsageFile {
    total: Counters,
    days: Vec<DayEntry>,
}

/// Totals shown in the dashboard.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageSummary {
    pub today_saved: u64,
    pub week_saved: u64,
    pub total_saved: u64,
    pub week_accepted: u64,
    pub total_accepted: u64,
}

/// Persistent usage counters (`usage_stats.json`).
#[derive(Debug)]
pub struct UsageStore {
    path: PathBuf,
    data: UsageFile,
    /// Session counters already added to `data`.
    absorbed: Counters,
    dirty: bool,
    last_save: Instant,
}

impl UsageStore {
    /// Returns `%LOCALAPPDATA%\TrAutocomplete\usage_stats.json`.
    #[must_use]
    pub fn default_path() -> PathBuf {
        crate::settings::app_data_dir().join("usage_stats.json")
    }

    /// Opens the store, starting empty if the file is missing or unreadable.
    #[must_use]
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let data = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        Self {
            path,
            data,
            absorbed: Counters::default(),
            dirty: false,
            last_save: Instant::now(),
        }
    }

    /// Adds everything that happened in this session since the previous call.
    pub fn absorb(&mut self, m: &SessionMetrics, today: i64) {
        let now = Counters {
            shown: m.suggestions_shown,
            accepted: m.accepted_count,
            undone: m.undone_count,
            saved: m.keystrokes_saved,
        };
        if now == self.absorbed {
            return;
        }
        let prev = self.absorbed;
        if self.data.days.last().map(|d| d.day) != Some(today) {
            self.data.days.push(DayEntry {
                day: today,
                counters: Counters::default(),
            });
            if self.data.days.len() > MAX_DAYS {
                self.data.days.remove(0);
            }
        }
        let day = self.data.days.last_mut().map(|d| &mut d.counters);
        for c in day.into_iter().chain([&mut self.data.total]) {
            c.shown += now.shown.saturating_sub(prev.shown);
            c.accepted += now.accepted.saturating_sub(prev.accepted);
            c.undone += now.undone.saturating_sub(prev.undone);
            // Undo lowers the session's saved count, so this delta can be negative.
            c.saved = (c.saved + now.saved).saturating_sub(prev.saved);
        }
        self.absorbed = now;
        self.dirty = true;
    }

    /// Returns the totals for the dashboard.
    #[must_use]
    pub fn summary(&self, today: i64) -> UsageSummary {
        let mut s = UsageSummary {
            total_saved: self.data.total.saved,
            total_accepted: self.data.total.accepted,
            ..UsageSummary::default()
        };
        for d in &self.data.days {
            if d.day == today {
                s.today_saved += d.counters.saved;
            }
            if d.day <= today && d.day > today - 7 {
                s.week_saved += d.counters.saved;
                s.week_accepted += d.counters.accepted;
            }
        }
        s
    }

    /// Saves at most once a minute.
    pub fn save_if_due(&mut self) {
        if self.dirty && self.last_save.elapsed() >= SAVE_INTERVAL {
            self.flush();
        }
    }

    /// Writes pending changes to disk.
    pub fn flush(&mut self) {
        self.last_save = Instant::now();
        if !self.dirty {
            return;
        }
        let Ok(json) = serde_json::to_string(&self.data) else {
            return;
        };
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = self.path.with_extension("tmp");
        if fs::write(&tmp, json).is_ok() && fs::rename(&tmp, &self.path).is_ok() {
            self.dirty = false;
        }
    }

    /// Deletes all saved statistics. Call together with resetting the [`SessionMetrics`].
    pub fn clear(&mut self) -> Result<(), String> {
        self.data = UsageFile::default();
        self.absorbed = Counters::default();
        self.dirty = false;
        crate::secure_file::remove(&self.path)
    }

    /// Returns the stored counters for a data export.
    #[must_use]
    pub fn export(&self) -> serde_json::Value {
        serde_json::to_value(&self.data).unwrap_or_default()
    }
}

/// Local calendar day as days since 1970-01-01.
#[must_use]
pub fn local_day() -> i64 {
    #[cfg(windows)]
    {
        // SAFETY: `GetLocalTime` has no preconditions and returns the struct by value.
        let t = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
        days_from_civil(i64::from(t.wYear), i64::from(t.wMonth), i64::from(t.wDay))
    }
    #[cfg(not(windows))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| (d.as_secs() / 86_400) as i64)
    }
}

/// Howard Hinnant's `days_from_civil`.
#[cfg_attr(not(windows), allow(dead_code))]
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_days_match_known_dates() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
    }

    #[test]
    fn counters_survive_restart_and_undo_lowers_savings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("usage.json");
        let mut store = UsageStore::open(&path);
        let mut m = SessionMetrics::default();
        m.record_shown(1.0);
        m.record_accepted("gizli kelime", "Tier-1", "Genel", 10);
        store.absorb(&m, 100);
        m.record_undone(4);
        store.absorb(&m, 100);
        store.absorb(&m, 100);
        store.flush();
        assert!(!fs::read_to_string(&path).unwrap().contains("gizli"));

        let mut store = UsageStore::open(&path);
        let mut m = SessionMetrics::default();
        m.record_accepted("x", "Tier-1", "Genel", 5);
        store.absorb(&m, 107);
        let s = store.summary(107);
        assert_eq!((s.today_saved, s.week_saved, s.total_saved), (5, 5, 11));
        assert_eq!(s.total_accepted, 2);
        store.clear().unwrap();
        assert!(!path.exists());
        assert_eq!(store.summary(107), UsageSummary::default());
    }
}
