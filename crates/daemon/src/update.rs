//! Looks for a newer TR Flow release on GitHub and, when the user asks for it, installs it.
//!
//! The package is only opened after its SHA-256 matches the one GitHub reports for the release.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::install;
use crate::runtime::{extract_zip, sha256_file, spawn_hidden};

const LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/ulanvamos/tr-autocomplete/releases/latest";
const DOWNLOAD_PREFIX: &str = "https://github.com/ulanvamos/tr-autocomplete/releases/download/";
const CHECK_INTERVAL: Duration = Duration::from_secs(12 * 60 * 60);
/// Work folder inside the program's folder, so the finished files only have to be renamed.
const WORK_DIR: &str = "guncelleme";
const ZIP_NAME: &str = "paket.zip";

/// Page opened from the dashboard if this copy cannot update itself.
pub const RELEASES_PAGE: &str = "https://github.com/ulanvamos/tr-autocomplete/releases/latest";

/// Version of the running application.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Deserialize)]
struct ReleaseResponse {
    tag_name: String,
    #[serde(default)]
    assets: Vec<Asset>,
}

#[derive(Debug, Deserialize)]
struct Asset {
    name: String,
    size: u64,
    digest: Option<String>,
    browser_download_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Package {
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Release {
    version: String,
    /// `None` if the release has no package that can be verified.
    package: Option<Package>,
}

/// Update information shown in the dashboard.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateStatus {
    pub current_version: String,
    /// Newer version, if one was found.
    pub latest_version: Option<String>,
    pub url: String,
    /// The program can replace itself; otherwise `url` is opened.
    pub can_install: bool,
    pub installing: bool,
    pub progress_pct: u8,
    pub error: Option<String>,
}

#[derive(Debug, Default)]
struct State {
    release: Option<Release>,
    installing: bool,
    progress_pct: u8,
    error: Option<String>,
    /// Folder with the checked new files.
    ready: Option<PathBuf>,
}

/// Background release check and installer.
#[derive(Debug, Clone, Default)]
pub struct Updater {
    state: Arc<Mutex<State>>,
    /// Folder that can be updated in place.
    app_dir: Option<PathBuf>,
}

impl Updater {
    /// Checks now and twice a day; failures are ignored.
    #[must_use]
    pub fn start() -> Self {
        let app_dir = install::app_dir().filter(|d| install::is_package(d));
        if let Some(dir) = &app_dir {
            let _ = fs::remove_dir_all(dir.join(WORK_DIR));
            install::remove_old_files(dir);
        }
        let updater = Self {
            state: Arc::default(),
            app_dir: app_dir.filter(|d| install::is_writable(d)),
        };
        let checker = updater.clone();
        let _ = thread::Builder::new()
            .name("trflow-update-check".to_string())
            .spawn(move || loop {
                match fetch_latest_release() {
                    Some(found) => checker.lock().release = newer_release(&found, APP_VERSION),
                    None => debug!("Release check skipped (offline or rate limited)"),
                }
                thread::sleep(CHECK_INTERVAL);
            });
        updater
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Returns the current status.
    #[must_use]
    pub fn status(&self) -> UpdateStatus {
        let s = self.lock();
        UpdateStatus {
            current_version: APP_VERSION.to_string(),
            latest_version: s.release.as_ref().map(|r| r.version.clone()),
            url: RELEASES_PAGE.to_string(),
            can_install: self.app_dir.is_some()
                && s.release.as_ref().is_some_and(|r| r.package.is_some()),
            installing: s.installing,
            progress_pct: s.progress_pct,
            error: s.error.clone(),
        }
    }

    /// Downloads and checks the new version in the background; see [`Self::take_ready`].
    pub fn install(&self) -> Result<(), String> {
        let dir = self.app_dir.clone().ok_or("Bu kopya kendini yenileyemiyor")?;
        let package = {
            let mut s = self.lock();
            if s.installing {
                return Ok(());
            }
            let package = s
                .release
                .as_ref()
                .and_then(|r| r.package.clone())
                .ok_or("Yeni sürüm bulunamadı")?;
            s.installing = true;
            s.progress_pct = 0;
            s.error = None;
            package
        };
        let updater = self.clone();
        thread::Builder::new()
            .name("trflow-update".to_string())
            .spawn(move || {
                let work = dir.join(WORK_DIR);
                match prepare(&package, &work, |pct| updater.lock().progress_pct = pct) {
                    Ok(files) => updater.lock().ready = Some(files),
                    Err(err) => {
                        let _ = fs::remove_dir_all(&work);
                        updater.fail(err);
                    }
                }
            })
            .map(|_| ())
            .map_err(|e| {
                self.lock().installing = false;
                format!("Güncelleme başlatılamadı: {e}")
            })
    }

    fn fail(&self, err: String) {
        warn!(error = %err, "Update failed");
        let mut s = self.lock();
        s.installing = false;
        s.error = Some(err);
    }

    /// Once the new files are ready, puts them in place. Returns the program to start after this
    /// one has ended.
    #[must_use]
    pub fn take_ready(&self) -> Option<PathBuf> {
        let files = self.lock().ready.take()?;
        let dir = self.app_dir.as_ref()?;
        match install::replace_files(&files, dir) {
            Ok(()) => {
                info!("Update installed; restarting");
                Some(dir.join("TRFlow.exe"))
            }
            Err(err) => {
                self.fail(err);
                None
            }
        }
    }
}

/// Address of the release information. Only a debug build can be pointed at a test server.
fn release_api() -> String {
    if cfg!(debug_assertions) {
        if let Ok(url) = std::env::var("TRFLOW_UPDATE_API") {
            return url;
        }
    }
    LATEST_RELEASE_API.to_string()
}

fn curl() -> Command {
    let mut cmd = Command::new(crate::platform::CURL);
    let protocols = if cfg!(debug_assertions) { "=https,http" } else { "=https" };
    cmd.args(["-fsSL", "--proto", protocols, "--proto-redir", protocols])
        .args(["-A", "TRFlow"]);
    cmd
}

fn fetch_latest_release() -> Option<ReleaseResponse> {
    let mut cmd = curl();
    cmd.args(["--max-time", "10", "--", &release_api()])
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok().filter(|o| o.status.success())?;
    serde_json::from_slice(&out.stdout).ok()
}

fn newer_release(found: &ReleaseResponse, current: &str) -> Option<Release> {
    let version = newer_version(&found.tag_name, current)?;
    // A release without a Mac version is none for a Mac. There the button opens the page.
    let for_mac = format!("TRFlow-v{version}-mac.dmg");
    if cfg!(target_os = "macos") {
        found.assets.iter().find(|a| a.name == for_mac)?;
        return Some(Release { version, package: None });
    }
    let wanted = format!("TRFlow-v{version}-win64.zip");
    let package = found.assets.iter().find(|a| a.name == wanted).and_then(|a| {
        let sha256 = a.digest.as_deref()?.strip_prefix("sha256:")?;
        let trusted = a.browser_download_url.starts_with(DOWNLOAD_PREFIX) || cfg!(debug_assertions);
        let valid = sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit());
        (trusted && valid).then(|| Package {
            url: a.browser_download_url.clone(),
            bytes: a.size,
            sha256: sha256.to_string(),
        })
    });
    Some(Release { version, package })
}

/// Downloads, checks and unpacks `package` into `work`; returns the folder with the new files.
fn prepare(package: &Package, work: &Path, progress: impl Fn(u8)) -> Result<PathBuf, String> {
    let _ = fs::remove_dir_all(work);
    fs::create_dir_all(work).map_err(|e| format!("Güncelleme klasörü oluşturulamadı: {e}"))?;
    let zip = work.join(ZIP_NAME);

    // Relative output path + working directory keeps non-ASCII user folders out of the arguments.
    let mut cmd = curl();
    cmd.current_dir(work)
        .args(["--retry", "3", "--connect-timeout", "15", "-o", ZIP_NAME, "--"])
        .arg(&package.url);
    let mut child = spawn_hidden(&mut cmd).map_err(|e| format!("İndirme başlatılamadı: {e}"))?;
    let exit = loop {
        let have = fs::metadata(&zip).map_or(0, |m| m.len());
        progress((have.saturating_mul(95) / package.bytes.max(1)).min(95) as u8);
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(Duration::from_millis(200)),
            Err(e) => return Err(format!("İndirme izlenemedi: {e}")),
        }
    };
    if !exit.success() {
        return Err("Yeni sürüm indirilemedi. İnternet bağlantını kontrol edip tekrar dene.".into());
    }
    if !sha256_file(&zip)?.eq_ignore_ascii_case(&package.sha256) {
        return Err("İndirilen dosya doğrulanamadı, kurulmadı. Tekrar dene.".into());
    }
    progress(97);
    fs::create_dir_all(work.join("yeni")).map_err(|e| format!("Klasör oluşturulamadı: {e}"))?;
    extract_zip(work, ZIP_NAME, "yeni")?;
    let files = work.join("yeni").join("TRFlow");
    if !install::is_package(&files) {
        return Err("Yeni sürümün paketi eksik, kurulmadı.".into());
    }
    progress(100);
    Ok(files)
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

    #[test]
    fn only_a_verifiable_package_of_the_newer_version_is_offered() {
        let asset = |name: &str, digest: Option<&str>| Asset {
            name: name.into(),
            size: 5,
            digest: digest.map(Into::into),
            browser_download_url: format!("{DOWNLOAD_PREFIX}v9.0.0/{name}"),
        };
        let good = format!("sha256:{}", "a1".repeat(32));
        let release = |assets| ReleaseResponse { tag_name: "v9.0.0".into(), assets };
        let zip = "TRFlow-v9.0.0-win64.zip";

        if cfg!(target_os = "macos") {
            // The page is opened, and only for a release a Mac can use.
            assert!(newer_release(&release(vec![asset(zip, Some(&good))]), "1.2.1").is_none());
            let dmg = release(vec![asset("TRFlow-v9.0.0-mac.dmg", Some(&good))]);
            assert_eq!(newer_release(&dmg, "1.2.1").unwrap().package, None);
            assert!(newer_release(&dmg, "9.0.0").is_none());
            return;
        }
        let found = newer_release(&release(vec![asset(zip, Some(&good))]), "1.2.1").unwrap();
        assert_eq!(found.version, "9.0.0");
        assert_eq!(found.package.unwrap().sha256, "a1".repeat(32));
        for assets in [
            vec![],
            vec![asset(zip, None)],
            vec![asset(zip, Some("sha256:kisa"))],
            vec![asset("baska.zip", Some(&good))],
        ] {
            assert_eq!(newer_release(&release(assets), "1.2.1").unwrap().package, None);
        }
        assert!(newer_release(&release(vec![]), "9.0.0").is_none());
    }
}
