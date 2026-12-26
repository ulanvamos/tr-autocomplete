//! Lifetime usage statistics. Stores daily counters only, never any typed text.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use tracing::warn;

use crate::metrics::SessionMetrics;
use crate::secure_file;

const MAX_DAYS: usize = 400;
/// Days shown in the dashboard's history.
const HISTORY_DAYS: usize = 14;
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
    /// Saved keystrokes per day, oldest first; the last entry is today.
    pub history: Vec<u64>,
}

/// Persistent usage counters (`usage_stats.json`).
#[derive(Debug)]
pub struct UsageStore {
    path: PathBuf,
    data: UsageFile,
    /// Session counters already added to `data`.
    absorbed: Counters,
    dirty: bool,
    /// The existing file could neither be loaded nor moved aside, so it must not be replaced.
    read_only: bool,
    on_hold: bool,
    last_save: Instant,
}

impl UsageStore {
    /// Returns `%LOCALAPPDATA%\TrAutocomplete\usage_stats.json`.
    #[must_use]
    pub fn default_path() -> PathBuf {
        crate::settings::app_data_dir().join("usage_stats.json")
    }

    /// Opens the store, starting empty if the file is missing. A damaged file is kept aside.
    #[must_use]
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let loaded = match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str(&raw).map_err(|e| e.to_string()),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(UsageFile::default()),
            Err(e) => Err(e.to_string()),
        };
        let mut read_only = false;
        let data = loaded.unwrap_or_else(|err| {
            warn!(error = %err, "Usage statistics could not be loaded");
            read_only = secure_file::set_aside(&path).is_err();
            UsageFile::default()
        });
        Self {
            path,
            data,
            absorbed: Counters::default(),
            dirty: false,
            read_only,
            on_hold: false,
            last_save: Instant::now(),
        }
    }

    /// Counts nothing until [`Self::resume`].
    pub fn hold(&mut self) {
        self.on_hold = true;
    }

    /// Counts from now on, leaving out what happened in `session` before.
    pub fn resume(&mut self, session: &mut SessionMetrics) {
        if std::mem::take(&mut self.on_hold) {
            *session = SessionMetrics::default();
            self.absorbed = Counters::default();
        }
    }

    /// Adds everything that happened in this session since the previous call to `today`. Call it
    /// right after activity, not only when saving, so nothing lands on the wrong day.
    pub fn absorb(&mut self, m: &SessionMetrics, today: i64) {
        let now = Counters {
            shown: m.suggestions_shown,
            accepted: m.accepted_count,
            undone: m.undone_count,
            saved: m.keystrokes_saved,
        };
        if self.on_hold || now == self.absorbed {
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
            c.saved += now.saved.saturating_sub(prev.saved);
        }
        // Undo lowers the session's saved count. After midnight the undone word may belong to an
        // earlier day, so take the rest from there.
        let mut undone = prev.saved.saturating_sub(now.saved);
        self.data.total.saved = self.data.total.saved.saturating_sub(undone);
        for d in self.data.days.iter_mut().rev() {
            let taken = undone.min(d.counters.saved);
            d.counters.saved -= taken;
            undone -= taken;
            if undone == 0 {
                break;
            }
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
            history: vec![0; HISTORY_DAYS],
            ..UsageSummary::default()
        };
        for d in &self.data.days {
            let age = usize::try_from(today - d.day).unwrap_or(usize::MAX);
            if age < HISTORY_DAYS {
                s.history[HISTORY_DAYS - 1 - age] += d.counters.saved;
            }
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
        if !self.dirty || self.read_only {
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

    /// Deletes all saved statistics and restarts the session counters.
    pub fn clear(&mut self, session: &mut SessionMetrics) -> Result<(), String> {
        // Reset together, so the next `absorb` neither counts old activity again nor takes the
        // missing part for an undo.
        *session = SessionMetrics::default();
        self.absorbed = Counters::default();
        // The totals only go once the files are gone, so a failed deletion stays visible instead
        // of coming back after a restart.
        secure_file::remove(&self.path).and(secure_file::remove_set_aside(&self.path))?;
        self.data = UsageFile::default();
        self.dirty = false;
        self.read_only = false;
        Ok(())
    }

    /// Returns the stored counters for a data export.
    #[must_use]
    pub fn export(&self) -> serde_json::Value {
        serde_json::to_value(&self.data).unwrap_or_default()
    }
}

/// Local calendar day as days since 1970-01-01. The app only runs on Windows; other targets, which
/// exist so the crate compiles there, use the UTC day.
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
    fn damaged_file_is_kept_aside_and_removed_by_clear() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("usage_stats.json");
        fs::write(&path, "{\"total\": 12").unwrap();
        let mut store = UsageStore::open(&path);
        let mut m = SessionMetrics::default();
        m.record_accepted("x", "Tier-1", "Genel", 5);
        store.absorb(&m, 1);
        store.flush();
        let kept = fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .find(|e| e.file_name().to_string_lossy().contains("bozuk-"))
            .expect("damaged file kept");
        assert_eq!(fs::read_to_string(kept.path()).unwrap(), "{\"total\": 12");
        store.clear(&mut m).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn nothing_from_before_the_user_agreed_is_counted_or_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("u.json");
        let mut store = UsageStore::open(&path);
        let mut m = SessionMetrics::default();
        store.hold();
        m.record_accepted("merhaba", "Tier-1", "Genel", 5);
        store.absorb(&m, 1);
        store.flush();
        assert!(!path.exists());
        store.resume(&mut m);
        store.absorb(&m, 1);
        store.flush();
        assert!(!path.exists());
        m.record_accepted("selam", "Tier-1", "Genel", 3);
        store.absorb(&m, 1);
        assert_eq!((store.summary(1).total_saved, store.summary(1).total_accepted), (3, 1));
    }

    #[test]
    fn undo_after_midnight_lowers_the_day_that_earned_it() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = UsageStore::open(dir.path().join("u.json"));
        let mut m = SessionMetrics::default();
        m.record_accepted("x", "Tier-1", "Genel", 10);
        store.absorb(&m, 1);
        m.record_undone(4);
        store.absorb(&m, 2);
        let s = store.summary(2);
        assert_eq!((s.today_saved, s.week_saved, s.total_saved), (0, 6, 6));
    }

    #[test]
    fn failed_deletion_keeps_the_totals_visible() {
        let dir = tempfile::tempdir().unwrap();
        // A directory in place of the file makes the deletion fail.
        let path = dir.path().join("u.json");
        let mut store = UsageStore::open(&path);
        let mut m = SessionMetrics::default();
        m.record_accepted("x", "Tier-1", "Genel", 10);
        store.absorb(&m, 1);
        fs::create_dir(&path).unwrap();
        assert!(store.clear(&mut m).is_err());
        assert_eq!(store.summary(1).total_saved, 10);
        // Neither counted twice nor taken for an undo.
        store.absorb(&m, 1);
        assert_eq!(store.summary(1).total_saved, 10);
        m.record_accepted("x", "Tier-1", "Genel", 3);
        store.absorb(&m, 1);
        assert_eq!(store.summary(1).total_saved, 13);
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
        assert_eq!(s.history.last(), Some(&5));
        assert_eq!(s.history.iter().sum::<u64>(), 11);
        store.clear(&mut m).unwrap();
        assert!(!path.exists());
        let empty = store.summary(107);
        assert_eq!((empty.total_saved, empty.total_accepted), (0, 0));
        assert_eq!(empty.history, [0; HISTORY_DAYS]);
    }
}
