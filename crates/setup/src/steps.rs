//! The installation itself, on its own thread, with its progress for the window.

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A `static`, because every use of a constant this size would put another copy in the program.
pub static PACKAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package.zip"));
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    /// Share done and what is happening.
    Working(f32, &'static str),
    Done,
    Failed(String),
}

/// Where TR Flow is or will be installed.
#[must_use]
pub fn target() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(local).join("Programs").join("TRFlow"))
}

/// Starts installing; the returned value changes until it is `Done` or `Failed`.
#[must_use]
pub fn start(size: u64) -> Arc<Mutex<Progress>> {
    let progress = Arc::new(Mutex::new(Progress::Working(0.0, "Dosyalar açılıyor")));
    let shared = Arc::clone(&progress);
    std::thread::spawn(move || {
        let work = std::env::temp_dir().join(format!("TRFlow-kurulum-{}", std::process::id()));
        let set = |p| {
            if let Ok(mut now) = shared.lock() {
                *now = p;
            }
        };
        let result = install(&work, size, &set);
        let _ = fs::remove_dir_all(&work);
        set(match result {
            Ok(()) => Progress::Done,
            Err(text) => Progress::Failed(text),
        });
    });
    progress
}

fn install(work: &Path, size: u64, set: &impl Fn(Progress)) -> Result<(), String> {
    if PACKAGE.is_empty() {
        return Err("Bu kurulum dosyasının içinde paket yok.".into());
    }
    fs::create_dir_all(work).map_err(|e| format!("Geçici klasör oluşturulamadı: {e}"))?;
    fs::write(work.join("paket.zip"), PACKAGE).map_err(|e| format!("Diske yazılamadı: {e}"))?;
    let unpacked = work.join("TRFlow");
    // Windows' own tar; relative names keep non-ASCII user folders out of the arguments.
    let windows = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let tar = Command::new(PathBuf::from(windows).join(r"System32\tar.exe"))
        .args(["-xf", "paket.zip"])
        .current_dir(work)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("Paket açılamadı: {e}"))?;
    let ok = watch(tar, &unpacked, size, |share| {
        set(Progress::Working(share * 0.5, "Dosyalar açılıyor"));
    });
    let exe = unpacked.join("TRFlow.exe");
    if !ok || !exe.is_file() {
        return Err("Paket açılamadı.".into());
    }

    let report = work.join("hata.txt");
    let app = Command::new(exe)
        .arg("--install")
        .arg("--report")
        .arg(&report)
        .spawn()
        .map_err(|e| format!("Kurulum başlatılamadı: {e}"))?;
    // TR Flow collects the files here before it puts them in place.
    let staged = target().unwrap_or_default().join("kurulum");
    let ok = watch(app, &staged, size, |share| {
        set(Progress::Working(0.5 + share * 0.45, "TR Flow yerine yerleşiyor"));
    });
    if ok {
        return Ok(());
    }
    let text = fs::read_to_string(report).unwrap_or_default();
    Err(if text.trim().is_empty() { "Kurulum tamamlanamadı.".into() } else { text })
}

/// Waits for `child` and reports how much of `size` is in `dir`, never going back.
fn watch(mut child: Child, dir: &Path, size: u64, report: impl Fn(f32)) -> bool {
    let mut most = 0.0f32;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Err(_) => return false,
            Ok(None) => {}
        }
        if size > 0 {
            most = most.max((folder_size(dir) as f64 / size as f64).min(1.0) as f32);
            report(most);
        }
        std::thread::sleep(Duration::from_millis(60));
    }
}

fn folder_size(dir: &Path) -> u64 {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => folder_size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}
