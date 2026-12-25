//! One-click installer for the local AI runtime (`llama-server.exe`).
//!
//! Downloads a pinned, SHA-256 verified official llama.cpp build from GitHub, extracts it with
//! the `tar.exe` that ships with Windows 10 1803+, and publishes it beside the models so nobody
//! has to copy files by hand.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Folder inside the staging folder that holds the previous runtime during an installation.
const BACKUP_DIR: &str = "previous";

/// Dedicated VRAM (MB) from which the Vulkan build is preferred over the CPU build.
/// Integrated GPUs report little dedicated memory and are served better by the CPU build.
const MIN_VULKAN_VRAM_MB: u64 = 2_048;

/// First llama.cpp build that reads the `bilge` pre-tokenizer of the Bilge models
/// (ggml-org/llama.cpp#34408). An older runtime the app installed is replaced.
pub const MIN_SUPPORTED_BUILD: u32 = 13_209;

/// How long `llama-server.exe --version` may take before the version counts as unknown.
const VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// A pinned official llama.cpp Windows build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimePackage {
    pub variant: &'static str,
    pub label: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

/// Vulkan build: works on NVIDIA, AMD and Intel GPUs without a vendor toolkit.
pub const VULKAN_PACKAGE: RuntimePackage = RuntimePackage {
    variant: "vulkan",
    label: "GPU (Vulkan)",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/b13263/llama-b13263-bin-win-vulkan-x64.zip",
    bytes: 40_553_462,
    sha256: "ebd543294e247ce71fec48639a8243be2e6aa8f2c1ede1b4a2fe7c4254657eae",
};

/// CPU build for machines without a dedicated GPU.
pub const CPU_PACKAGE: RuntimePackage = RuntimePackage {
    variant: "cpu",
    label: "İşlemci (CPU)",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/b13263/llama-b13263-bin-win-cpu-x64.zip",
    bytes: 27_232_571,
    sha256: "e4d2fa1446471d3abc1de468a91744075b8ad0be3e180469526b57afde387777",
};

/// Metal build for Apple Silicon, the only one there is for Macs.
pub const MAC_PACKAGE: RuntimePackage = RuntimePackage {
    variant: "metal",
    label: "GPU (Metal)",
    url: "https://github.com/ggml-org/llama.cpp/releases/download/b13263/llama-b13263-bin-macos-arm64.tar.gz",
    bytes: 17_537_202,
    sha256: "e75a86a80bed55dc6b0e3cc21b9a49a6afebe5d44c05b80e6484750d85f121db",
};

/// Name of the program in the package.
const SERVER_NAME: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

/// Picks the right build for the detected dedicated VRAM.
#[must_use]
pub fn package_for_vram(vram_mb: u64) -> RuntimePackage {
    if cfg!(target_os = "macos") {
        return MAC_PACKAGE;
    }
    if vram_mb >= MIN_VULKAN_VRAM_MB {
        VULKAN_PACKAGE
    } else {
        CPU_PACKAGE
    }
}

/// Returns `true` when the runtime next to `server_path` can offload to a GPU.
#[must_use]
pub fn runtime_uses_gpu(server_path: &Path) -> bool {
    let Some(dir) = server_path.parent() else {
        return false;
    };
    ["ggml-vulkan.dll", "ggml-cuda.dll", "ggml-hip.dll", "ggml-sycl.dll", "libggml-metal.dylib"]
        .iter()
        .any(|dll| dir.join(dll).is_file())
}

/// Returns `true` for a runtime built for a vendor toolkit (CUDA, ROCm, SYCL). The app never
/// installs one, so it was put there by hand and is left alone.
fn is_vendor_runtime(dir: &Path) -> bool {
    ["ggml-cuda.dll", "ggml-hip.dll", "ggml-sycl.dll"]
        .iter()
        .any(|dll| dir.join(dll).is_file())
}

/// Reads the build number from `llama-server --version` output (`version: … (build 13263, …)`).
fn parse_build_number(output: &str) -> Option<u32> {
    let rest = &output[output.find("build ")? + "build ".len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Runs `llama-server.exe --version` and returns its build number, `None` if it cannot be read.
fn installed_build(server_path: &Path) -> Option<u32> {
    let mut cmd = Command::new(server_path);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + VERSION_PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut text);
    }
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut text);
    }
    parse_build_number(&text)
}

/// Returns `true` when `server_path` holds a runtime the app installed that is too old for the
/// current models. A hand-placed vendor build and an unreadable version are left alone.
fn runtime_needs_update(server_path: &Path) -> bool {
    let Some(dir) = server_path.parent() else {
        return false;
    };
    server_path.is_file()
        && !is_vendor_runtime(dir)
        && installed_build(server_path).is_some_and(|b| b < MIN_SUPPORTED_BUILD)
}

/// Live installer status exposed in `GET /api/models`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub present: bool,
    pub installing: bool,
    /// Turkish description of the current step.
    pub stage: String,
    pub progress_pct: f32,
    pub package_label: String,
    pub package_mb: u64,
    pub error: Option<String>,
    /// An older runtime is installed and gets replaced by the pinned build.
    #[serde(default)]
    pub update_needed: bool,
}

/// Installs `llama-server.exe` in the background.
pub struct RuntimeManager {
    server_path: PathBuf,
    package: RuntimePackage,
    status: Arc<Mutex<RuntimeStatus>>,
    cancel: Arc<AtomicBool>,
    /// Cached result of [`runtime_needs_update`]; `None` until first asked, cleared by an install.
    outdated: Arc<Mutex<Option<bool>>>,
}

impl RuntimeManager {
    /// Creates a manager for `server_path`, choosing the package from the detected hardware.
    #[must_use]
    pub fn new(server_path: PathBuf, vram_mb: u64) -> Self {
        Self {
            server_path,
            package: package_for_vram(vram_mb),
            status: Arc::new(Mutex::new(RuntimeStatus::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            outdated: Arc::new(Mutex::new(None)),
        }
    }

    /// Returns whether a usable `llama-server.exe` is installed. An outdated one does not count,
    /// so [`Self::ensure_installed`] replaces it.
    #[must_use]
    pub fn is_present(&self) -> bool {
        self.server_path.is_file() && !self.needs_update()
    }

    /// Returns `true` when the installed runtime is older than [`MIN_SUPPORTED_BUILD`].
    #[must_use]
    pub fn needs_update(&self) -> bool {
        let Ok(mut cached) = self.outdated.lock() else {
            return false;
        };
        *cached.get_or_insert_with(|| runtime_needs_update(&self.server_path))
    }

    /// Returns the current installer status.
    #[must_use]
    pub fn status(&self) -> RuntimeStatus {
        let mut s = self.status.lock().map(|g| g.clone()).unwrap_or_default();
        s.present = self.is_present();
        s.update_needed = self.server_path.is_file() && self.needs_update();
        s.package_label = self.package.label.to_string();
        s.package_mb = self.package.bytes / (1024 * 1024);
        s
    }

    /// Starts the installation unless it is already installed or running.
    pub fn ensure_installed(&self) -> Result<(), String> {
        if self.is_present() {
            return Ok(());
        }
        {
            let mut g = self
                .status
                .lock()
                .map_err(|_| "Motor kurulum kilidi alınamadı".to_string())?;
            if g.installing {
                return Ok(());
            }
            *g = RuntimeStatus {
                installing: true,
                stage: "İndiriliyor".to_string(),
                ..RuntimeStatus::default()
            };
        }
        self.cancel.store(false, Ordering::Release);

        let package = self.package;
        let server_path = self.server_path.clone();
        let status = Arc::clone(&self.status);
        let cancel = Arc::clone(&self.cancel);
        let outdated = Arc::clone(&self.outdated);
        let spawned = thread::Builder::new()
            .name("trflow-runtime-install".to_string())
            .spawn(move || {
                let res = install(&package, &server_path, &status, &cancel);
                if let Ok(mut g) = status.lock() {
                    g.installing = false;
                    match res {
                        Ok(()) => {
                            info!(variant = package.variant, "Local AI runtime installed");
                            if let Ok(mut o) = outdated.lock() {
                                *o = Some(false);
                            }
                            g.stage = "Hazır".to_string();
                            g.progress_pct = 100.0;
                            g.error = None;
                        }
                        Err(e) => {
                            warn!(error = %e, "Local AI runtime installation failed");
                            g.stage.clear();
                            g.error = Some(e);
                        }
                    }
                }
            });
        if let Err(e) = spawned {
            if let Ok(mut g) = self.status.lock() {
                g.installing = false;
            }
            return Err(format!("Motor kurulumu başlatılamadı: {e}"));
        }
        Ok(())
    }
}

impl Drop for RuntimeManager {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

fn set_stage(status: &Mutex<RuntimeStatus>, stage: &str, pct: f32) {
    if let Ok(mut g) = status.lock() {
        if g.stage != stage {
            g.stage = stage.to_string();
        }
        g.progress_pct = pct;
    }
}

fn install(
    package: &RuntimePackage,
    server_path: &Path,
    status: &Mutex<RuntimeStatus>,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let target_dir = server_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| "Motor klasörü belirlenemedi".to_string())?;
    let work_root = target_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(target_dir);
    fs::create_dir_all(work_root).map_err(|e| format!("Motor klasörü oluşturulamadı: {e}"))?;

    let zip_name = format!("llama-runtime-{}.zip.part", package.variant);
    let zip_path = work_root.join(&zip_name);
    download(package, work_root, &zip_name, status, cancel)?;

    set_stage(status, "Doğrulanıyor", 92.0);
    let actual = sha256_file(&zip_path)?;
    if !actual.eq_ignore_ascii_case(package.sha256) {
        let _ = fs::remove_file(&zip_path);
        return Err("İndirilen motor dosyası doğrulanamadı (SHA-256 uyuşmuyor). Tekrar dene.".into());
    }

    set_stage(status, "Kuruluyor", 95.0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let staging_name = format!("llama-runtime-staging-{}-{stamp}", std::process::id());
    let staging = work_root.join(&staging_name);
    fs::create_dir_all(&staging).map_err(|e| format!("Geçici klasör oluşturulamadı: {e}"))?;
    let published = extract_zip(work_root, &zip_name, &staging_name)
        .and_then(|()| publish(&staging, target_dir));
    clean_up_staging(&staging, published.is_ok());
    published?;
    let _ = fs::remove_file(&zip_path);

    if server_path.is_file() {
        Ok(())
    } else {
        Err(format!("Paket açıldı ama {SERVER_NAME} bulunamadı"))
    }
}

/// Deletes the staging folder, except when a failed installation could not put every previous file
/// back: those files then only exist here.
fn clean_up_staging(staging: &Path, installed: bool) {
    let backup = staging.join(BACKUP_DIR);
    let has_unrestored = fs::read_dir(&backup).is_ok_and(|mut d| d.next().is_some());
    if !installed && has_unrestored {
        warn!(folder = %backup.display(), "Previous runtime files could not be restored; kept here");
        return;
    }
    let _ = fs::remove_dir_all(staging);
}

fn download(
    package: &RuntimePackage,
    work_root: &Path,
    zip_name: &str,
    status: &Mutex<RuntimeStatus>,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let zip_path = work_root.join(zip_name);
    let len = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    if len(&zip_path) == package.bytes {
        return Ok(());
    }
    if len(&zip_path) > package.bytes {
        let _ = fs::remove_file(&zip_path);
    }

    // Relative output path + working directory keeps non-ASCII user folders out of the arguments.
    let mut cmd = Command::new(crate::platform::CURL);
    cmd.current_dir(work_root)
        .args(["-L", "--fail", "--silent", "--show-error"])
        .args(["--proto", "=https", "--proto-redir", "=https"])
        .args(["--retry", "3", "--connect-timeout", "15"])
        .args(["--continue-at", "-", "-o", zip_name, "--", package.url]);
    let mut child = spawn_hidden(&mut cmd).map_err(|e| format!("İndirme başlatılamadı: {e}"))?;

    let exit = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Kurulum iptal edildi".into());
        }
        let pct = (len(&zip_path) as f64 / package.bytes as f64 * 90.0).clamp(0.0, 90.0) as f32;
        set_stage(status, "İndiriliyor", pct);
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => thread::sleep(Duration::from_millis(200)),
            Err(e) => return Err(format!("İndirme izlenemedi: {e}")),
        }
    };
    if !exit.success() {
        return Err(format!(
            "Motor indirilemedi (kod {:?}). İnternet bağlantını kontrol edip tekrar dene.",
            exit.code()
        ));
    }
    if len(&zip_path) != package.bytes {
        let _ = fs::remove_file(&zip_path);
        return Err("İndirilen motor dosyasının boyutu beklenenle uyuşmuyor. Tekrar dene.".into());
    }
    Ok(())
}

fn tar_program() -> PathBuf {
    if !cfg!(windows) {
        return "/usr/bin/tar".into();
    }
    // Full path: a `tar` from Git or MSYS earlier on PATH cannot read zip files.
    let system_root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    PathBuf::from(system_root).join("System32").join("tar.exe")
}

pub(crate) fn extract_zip(work_root: &Path, zip_name: &str, staging_name: &str) -> Result<(), String> {
    let mut cmd = Command::new(tar_program());
    cmd.current_dir(work_root).args(["-xf", zip_name, "-C", staging_name]);
    // The Mac package has everything in one folder.
    #[cfg(target_os = "macos")]
    cmd.args(["--strip-components", "1"]);
    let mut child = spawn_hidden(&mut cmd).map_err(|e| format!("Paket açma aracı başlatılamadı: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match child.try_wait() {
            Ok(Some(s)) if s.success() => return Ok(()),
            Ok(Some(s)) => return Err(format!("Motor paketi açılamadı (kod {:?})", s.code())),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Motor paketi zamanında açılamadı".into());
            }
            Err(e) => return Err(format!("Motor paketi açılamadı: {e}")),
        }
    }
}

/// Moves the needed files into `target_dir`, `llama-server.exe` last so the runtime only
/// counts as installed once every library is in place. Libraries of an earlier runtime are moved
/// out first: llama.cpp loads every `ggml-*.dll` it finds, so versions must never mix. If any
/// step fails, the folder is put back as it was.
fn publish(staging: &Path, target_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(target_dir).map_err(|e| format!("Motor klasörü oluşturulamadı: {e}"))?;
    let mut names: Vec<String> = fs::read_dir(staging)
        .map_err(|e| format!("Açılan paket okunamadı: {e}"))?
        .flatten()
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| is_needed_runtime_file(n))
        .collect();
    names.sort_by_key(|n| n.eq_ignore_ascii_case(SERVER_NAME));
    let old: Vec<String> = fs::read_dir(target_dir)
        .map_err(|e| format!("Motor klasörü okunamadı: {e}"))?
        .flatten()
        .filter(|e| e.path().is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| {
            is_runtime_library(n) || names.iter().any(|new| new.eq_ignore_ascii_case(n))
        })
        .collect();

    let backup = staging.join(BACKUP_DIR);
    fs::create_dir_all(&backup).map_err(|e| format!("Geçici klasör oluşturulamadı: {e}"))?;
    let mut backed_up: Vec<&String> = Vec::new();
    let mut placed: Vec<&String> = Vec::new();
    let moved = (|| {
        for name in &old {
            fs::rename(target_dir.join(name), backup.join(name))
                .map_err(|e| format!("Eski {name} kaldırılamadı: {e}"))?;
            backed_up.push(name);
        }
        for name in &names {
            fs::rename(staging.join(name), target_dir.join(name))
                .map_err(|e| format!("{name} yerleştirilemedi: {e}"))?;
            placed.push(name);
        }
        Ok(())
    })();
    if moved.is_err() {
        for name in placed {
            let _ = fs::remove_file(target_dir.join(name));
        }
        for name in backed_up {
            let _ = fs::rename(backup.join(name), target_dir.join(name));
        }
    }
    moved
}

fn is_runtime_library(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if cfg!(target_os = "macos") {
        return lower.ends_with(".dylib")
            && ["libggml", "libllama", "libmtmd"].iter().any(|p| lower.starts_with(p));
    }
    lower.ends_with(".dll") && (lower.starts_with("ggml") || lower.starts_with("llama"))
}

fn is_needed_runtime_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let library = if cfg!(target_os = "macos") { ".dylib" } else { ".dll" };
    lower == SERVER_NAME || lower.ends_with(library) || lower.starts_with("license")
}

pub(crate) fn spawn_hidden(cmd: &mut Command) -> std::io::Result<Child> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.spawn()
}

/// Computes the lowercase hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    sha256_file_cancellable(path, &AtomicBool::new(false)).map(Option::unwrap_or_default)
}

/// Like [`sha256_file`], but returns `Ok(None)` soon after `cancel` is set.
pub fn sha256_file_cancellable(path: &Path, cancel: &AtomicBool) -> Result<Option<String>, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("Dosya açılamadı: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Dosya okunamadı: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(Some(
        hasher.finalize().iter().map(|b| format!("{b:02x}")).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAC: bool = cfg!(target_os = "macos");
    const LIB: &str = if MAC { "libggml.1.dylib" } else { "ggml.dll" };
    const CPU_LIB: &str = if MAC { "libggml-cpu.dylib" } else { "ggml-cpu.dll" };
    const GPU_LIB: &str = if MAC { "libggml-metal.dylib" } else { "ggml-vulkan.dll" };

    #[test]
    fn package_follows_dedicated_vram() {
        let expected = if cfg!(target_os = "macos") { ["metal"; 2] } else { ["vulkan", "cpu"] };
        assert_eq!([6_141, 128].map(|mb| package_for_vram(mb).variant), expected);
        for p in [VULKAN_PACKAGE, CPU_PACKAGE, MAC_PACKAGE] {
            assert!(p.url.starts_with("https://github.com/ggml-org/llama.cpp/releases/download/"));
            assert_eq!(p.sha256.len(), 64);
        }
    }

    #[test]
    fn reads_build_number_from_version_output() {
        let out = "version: 1.1.1-dev (build 13263, commit 0c3b20525)\nbuilt with Clang";
        assert_eq!(parse_build_number(out), Some(13_263));
        assert_eq!(
            parse_build_number("version: 1.0.0-dev (build 12600, commit 29b52d398)"),
            Some(12_600)
        );
        assert_eq!(parse_build_number("garbage"), None);
        for p in [VULKAN_PACKAGE, CPU_PACKAGE, MAC_PACKAGE] {
            let pinned = parse_build_number(p.url.replace("/b", "build ").as_str());
            assert!(
                pinned.is_some_and(|b| b >= MIN_SUPPORTED_BUILD),
                "pinned build must read Bilge"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn hand_placed_vendor_build_is_never_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let server = dir.path().join("llama-server.exe");
        fs::write(&server, b"not a real exe").unwrap();
        fs::write(dir.path().join("ggml-cuda.dll"), b"").unwrap();
        assert!(!runtime_needs_update(&server));
        let mgr = RuntimeManager::new(server, 6_141);
        assert!(mgr.is_present());
        assert!(!mgr.status().update_needed);
    }

    #[test]
    fn unreadable_version_keeps_the_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let server = dir.path().join(SERVER_NAME);
        fs::write(&server, b"not a real exe").unwrap();
        assert!(!runtime_needs_update(&server));
        assert!(!runtime_needs_update(&dir.path().join("missing.exe")));
    }

    #[test]
    fn sha256_matches_known_vector() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("a.bin");
        fs::write(&f, b"abc").unwrap();
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn publish_keeps_only_runtime_files() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("s");
        let target = dir.path().join("llama");
        fs::create_dir_all(&staging).unwrap();
        for n in [SERVER_NAME, GPU_LIB, "llama-cli", "LICENSE-X"] {
            fs::write(staging.join(n), n).unwrap();
        }
        assert!(!runtime_uses_gpu(&target.join(SERVER_NAME)));
        publish(&staging, &target).unwrap();
        assert!(target.join(SERVER_NAME).is_file());
        assert!(target.join("LICENSE-X").is_file());
        assert!(!target.join("llama-cli").exists());
        assert!(runtime_uses_gpu(&target.join(SERVER_NAME)));
    }

    #[test]
    fn publish_removes_libraries_of_an_earlier_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let (staging, target) = (dir.path().join("s"), dir.path().join("llama"));
        fs::create_dir_all(&staging).unwrap();
        fs::create_dir_all(&target).unwrap();
        for n in [GPU_LIB, LIB, "notlar.txt"] {
            fs::write(target.join(n), "old").unwrap();
        }
        for n in [LIB, SERVER_NAME] {
            fs::write(staging.join(n), "new").unwrap();
        }
        publish(&staging, &target).unwrap();
        assert!(!runtime_uses_gpu(&target.join(SERVER_NAME)));
        assert_eq!(fs::read_to_string(target.join(LIB)).unwrap(), "new");
        assert!(target.join("notlar.txt").is_file());
    }

    #[test]
    fn staging_is_kept_only_while_it_holds_unrestored_files() {
        let dir = tempfile::tempdir().unwrap();
        for (name, file_left, installed, kept) in [
            ("a", true, false, true),
            ("b", false, false, false),
            ("c", true, true, false),
        ] {
            let staging = dir.path().join(name);
            let backup = staging.join(BACKUP_DIR);
            fs::create_dir_all(&backup).unwrap();
            if file_left {
                fs::write(backup.join(LIB), "old").unwrap();
            }
            clean_up_staging(&staging, installed);
            assert_eq!(staging.exists(), kept);
        }
    }

    #[test]
    fn failed_publish_restores_the_previous_files() {
        let dir = tempfile::tempdir().unwrap();
        let (staging, target) = (dir.path().join("s"), dir.path().join("llama"));
        fs::create_dir_all(&staging).unwrap();
        // A directory with the server's name makes the last move fail.
        fs::create_dir_all(target.join(SERVER_NAME).join("x")).unwrap();
        for n in [GPU_LIB, LIB] {
            fs::write(target.join(n), "old").unwrap();
        }
        for n in [LIB, CPU_LIB, SERVER_NAME] {
            fs::write(staging.join(n), "new").unwrap();
        }
        assert!(publish(&staging, &target).is_err());
        assert_eq!(fs::read_to_string(target.join(LIB)).unwrap(), "old");
        assert!(target.join(GPU_LIB).is_file());
        assert!(!target.join(CPU_LIB).exists());
    }

    #[test]
    fn wrong_checksum_is_rejected_and_nothing_is_installed() {
        let dir = tempfile::tempdir().unwrap();
        let server = dir.path().join("llm").join("llama").join(SERVER_NAME);
        let pkg = RuntimePackage {
            bytes: 3,
            ..CPU_PACKAGE
        };
        fs::create_dir_all(dir.path().join("llm")).unwrap();
        let part = dir.path().join("llm").join("llama-runtime-cpu.zip.part");
        fs::write(&part, b"bad").unwrap();
        let status = Mutex::new(RuntimeStatus::default());
        let err = install(&pkg, &server, &status, &AtomicBool::new(false)).unwrap_err();
        assert!(err.contains("SHA-256"));
        assert!(!part.exists());
        assert!(!server.exists());
    }

    /// Downloads the real package. Run with `cargo test -p daemon -- --ignored`.
    #[test]
    #[ignore = "needs network"]
    fn installs_the_real_package() {
        let dir = tempfile::tempdir().unwrap();
        let server = dir.path().join("Kasım ş").join("llama").join(SERVER_NAME);
        let mgr = RuntimeManager::new(server.clone(), 0);
        mgr.ensure_installed().unwrap();
        while mgr.status().installing {
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(mgr.status().error, None);
        assert!(mgr.status().present);
        let out = Command::new(&server).arg("--version").output().unwrap();
        assert!(String::from_utf8_lossy(&out.stderr).contains("13263"));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "needs network"]
    fn replaces_an_outdated_cpu_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let llama = dir.path().join("Kasım ş").join("llama");
        fs::create_dir_all(&llama).unwrap();
        let zip = dir.path().join("old.zip");
        let ok = Command::new("curl.exe")
            .args(["-sSfL", "-o"])
            .arg(&zip)
            .arg("https://github.com/ggml-org/llama.cpp/releases/download/b12600/llama-b12600-bin-win-cpu-x64.zip")
            .status()
            .unwrap()
            .success();
        assert!(ok);
        let system_root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let tar = PathBuf::from(system_root).join("System32").join("tar.exe");
        let extracted = Command::new(tar)
            .arg("-xf")
            .arg(&zip)
            .arg("-C")
            .arg(&llama)
            .status()
            .unwrap();
        assert!(extracted.success());
        let server = llama.join("llama-server.exe");
        assert_eq!(installed_build(&server), Some(12_600));

        let mgr = RuntimeManager::new(server.clone(), 0);
        assert!(mgr.status().update_needed);
        assert!(!mgr.is_present());
        mgr.ensure_installed().unwrap();
        while mgr.status().installing {
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(mgr.status().error, None);
        assert!(mgr.is_present());
        assert!(!mgr.status().update_needed);
        assert_eq!(installed_build(&server), Some(13_263));
        assert!(!runtime_needs_update(&server));
    }
}
