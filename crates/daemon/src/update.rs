//! Checks GitHub once per launch for a newer TR Flow release. Never downloads anything.

use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::thread;

use serde::{Deserialize, Serialize};
use tracing::debug;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/ulanvamos/tr-autocomplete/releases/latest";

/// Page opened from the dashboard when a newer version exists.
pub const RELEASES_PAGE: &str = "https://github.com/ulanvamos/tr-autocomplete/releases/latest";

/// Version of the running application.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Deserialize)]
struct ReleaseResponse {
    tag_name: String,
}

/// Update information shown in the dashboard.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateStatus {
    pub current_version: String,
    /// Newer version, if one was found.
    pub latest_version: Option<String>,
    pub url: String,
}

/// Background release check.
#[derive(Debug, Clone, Default)]
pub struct UpdateChecker {
    latest: Arc<OnceLock<String>>,
}

impl UpdateChecker {
    /// Starts the check on a background thread; failures are ignored.
    #[must_use]
    pub fn start() -> Self {
        let checker = Self::default();
        let latest = Arc::clone(&checker.latest);
        let _ = thread::Builder::new()
            .name("trflow-update-check".to_string())
            .spawn(move || match fetch_latest_tag() {
                Some(tag) => {
                    if let Some(version) = newer_version(&tag, APP_VERSION) {
                        let _ = latest.set(version);
                    }
                }
                None => debug!("Release check skipped (offline or rate limited)"),
            });
        checker
    }

    /// Returns the current result.
    #[must_use]
    pub fn status(&self) -> UpdateStatus {
        UpdateStatus {
            current_version: APP_VERSION.to_string(),
            latest_version: self.latest.get().cloned(),
            url: RELEASES_PAGE.to_string(),
        }
    }
}

fn fetch_latest_tag() -> Option<String> {
    let mut cmd = Command::new("curl.exe");
    cmd.args(["-fsSL", "--max-time", "8", "--proto", "=https", "--proto-redir", "=https"])
        .args(["-A", "TRFlow", "--", LATEST_RELEASE_API])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let out = cmd.output().ok().filter(|o| o.status.success())?;
    serde_json::from_slice::<ReleaseResponse>(&out.stdout)
        .ok()
        .map(|r| r.tag_name)
}

fn parse_version(v: &str) -> Option<[u32; 3]> {
    let mut parts = v.trim().trim_start_matches(['v', 'V']).split('.');
    let out = [
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    ];
    parts.next().is_none().then_some(out)
}

/// Returns the candidate as a clean `x.y.z` if it is newer than `current`.
fn newer_version(candidate: &str, current: &str) -> Option<String> {
    let (new, old) = (parse_version(candidate)?, parse_version(current)?);
    (new > old).then(|| format!("{}.{}.{}", new[0], new[1], new[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_versions_numerically_and_ignores_unknown_tags() {
        assert_eq!(newer_version("v1.10.0", "1.9.9").as_deref(), Some("1.10.0"));
        assert_eq!(newer_version(" v1.2.0 \n", "1.1.0").as_deref(), Some("1.2.0"));
        assert_eq!(newer_version("v1.0.0", "1.1.0"), None);
        assert_eq!(newer_version("1.1.0", "1.1.0"), None);
        assert_eq!(newer_version("v2.0.0-beta", "1.1.0"), None);
        assert_eq!(newer_version("<script>", "1.1.0"), None);
    }
}
