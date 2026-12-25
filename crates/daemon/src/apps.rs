//! Programs TR Flow was recently used in, so the user can switch it off for one of them.

use core_types::policy::{is_process_denylisted, normalize_process_basename};
use serde::{Deserialize, Serialize};

const MAX_RECENT: usize = 8;

/// A program as shown to the user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppInfo {
    /// Lowercase executable name, e.g. `chrome.exe`.
    pub id: String,
    pub name: String,
}

impl AppInfo {
    #[must_use]
    pub fn new(process: &str) -> Self {
        let id = normalize_process_basename(process);
        Self {
            name: display_name(&id),
            id,
        }
    }
}

/// Most recently typed-in programs, newest first. Kept in memory only.
#[derive(Debug, Default)]
pub struct RecentApps(Vec<String>);

impl RecentApps {
    /// Notes typing in `process`; returns whether the newest program changed.
    pub fn note(&mut self, process: &str) -> bool {
        let trimmed = process.trim();
        if trimmed.is_empty() {
            return false;
        }
        // Fast O(1) zero-allocation steady-state check when typing in the same active app.
        let base = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed);
        if self
            .0
            .first()
            .is_some_and(|first| first.eq_ignore_ascii_case(base))
        {
            return false;
        }
        if is_process_denylisted(trimmed) {
            return false;
        }
        let id = normalize_process_basename(trimmed);
        if self.0.first() == Some(&id) {
            return false;
        }
        self.0.retain(|a| *a != id);
        self.0.insert(0, id);
        self.0.truncate(MAX_RECENT);
        true
    }

    #[must_use]
    pub fn latest(&self) -> Option<&str> {
        self.0.first().map(String::as_str)
    }

    #[must_use]
    pub fn list(&self) -> Vec<AppInfo> {
        self.0.iter().map(|a| AppInfo::new(a)).collect()
    }
}

fn display_name(id: &str) -> String {
    let known = match id {
        "chrome.exe" => "Chrome",
        "msedge.exe" => "Edge",
        "firefox.exe" => "Firefox",
        "opera.exe" => "Opera",
        "brave.exe" => "Brave",
        "winword.exe" => "Word",
        "powerpnt.exe" => "PowerPoint",
        "outlook.exe" | "olk.exe" => "Outlook",
        "onenote.exe" => "OneNote",
        "whatsapp.exe" | "whatsapp.root.exe" => "WhatsApp",
        "ms-teams.exe" | "teams.exe" => "Teams",
        "notepad.exe" => "Not Defteri",
        "explorer.exe" => "Dosya Gezgini",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_string();
    }
    #[cfg(target_os = "macos")]
    if let Some(title) = mac_platform::program_title(id) {
        return title;
    }
    // Of a bundle identifier the last part says most.
    let stem = id.strip_suffix(".exe").unwrap_or_else(|| id.rsplit('.').next().unwrap_or(id));
    let mut chars = stem.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_uppercase().collect::<String>() + chars.as_str()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_programs_are_unique_newest_first_and_skip_blocked_ones() {
        let mut r = RecentApps::default();
        assert!(r.note(r"C:\Office\WINWORD.EXE"));
        assert!(r.note("chrome.exe"));
        assert!(!r.note("CHROME.exe"));
        assert!(!r.note("cmd.exe") && !r.note("trflow.exe") && !r.note(""));
        assert!(r.note("winword.exe"));
        let names: Vec<_> = r.list().into_iter().map(|a| a.name).collect();
        assert_eq!(names, ["Word", "Chrome"]);
        assert_eq!(AppInfo::new("discord.exe").name, "Discord");
        assert_eq!(AppInfo::new("com.example.Notlar").name, "Notlar");
    }
}
