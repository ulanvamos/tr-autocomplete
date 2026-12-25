//! Single-file installer: unpacks the release zip it carries and lets the TR Flow inside install
//! itself (`TRFlow.exe --install`) for the current user.

#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
fn main() {
    windows_setup::run();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("TR Flow only runs on Windows.");
}

#[cfg(windows)]
mod windows_setup {
    use std::fs;
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use windows::core::{w, HSTRING};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        MessageBoxW, IDOK, MB_ICONERROR, MB_ICONINFORMATION, MB_OK, MB_OKCANCEL, MB_SETFOREGROUND,
        MESSAGEBOX_RESULT, MESSAGEBOX_STYLE,
    };

    const PACKAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package.zip"));
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    fn ask(text: &str, style: MESSAGEBOX_STYLE) -> MESSAGEBOX_RESULT {
        // SAFETY: the strings outlive the call.
        unsafe {
            MessageBoxW(
                HWND::default(),
                &HSTRING::from(text),
                w!("TR Flow kurulumu"),
                style | MB_SETFOREGROUND,
            )
        }
    }

    pub fn run() {
        let question = concat!(
            "TR Flow ",
            env!("CARGO_PKG_VERSION"),
            " bu bilgisayara kurulacak.\n\n",
            "Yönetici izni gerekmez. Başlat menüsüne eklenir, Windows'un uygulama listesinden ",
            "kaldırılabilir. Daha önce kullandıysan notların ve ayarların korunur."
        );
        if ask(question, MB_OKCANCEL | MB_ICONINFORMATION) != IDOK {
            return;
        }
        let work = std::env::temp_dir().join(format!("TRFlow-kurulum-{}", std::process::id()));
        // TR Flow reports its own errors, so only unpacking errors are shown here.
        if let Err(err) = unpack(&work).and_then(|exe| start(&exe)) {
            ask(&format!("Kurulum yapılamadı.\n\n{err}"), MB_OK | MB_ICONERROR);
        }
        let _ = fs::remove_dir_all(&work);
    }

    fn unpack(work: &Path) -> Result<PathBuf, String> {
        if PACKAGE.is_empty() {
            return Err("Bu kurulum dosyasının içinde paket yok.".into());
        }
        fs::create_dir_all(work).map_err(|e| format!("Geçici klasör oluşturulamadı: {e}"))?;
        fs::write(work.join("paket.zip"), PACKAGE).map_err(|e| format!("Diske yazılamadı: {e}"))?;
        // Windows' own tar; relative names keep non-ASCII user folders out of the arguments.
        let windows = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let status = Command::new(PathBuf::from(windows).join(r"System32\tar.exe"))
            .args(["-xf", "paket.zip"])
            .current_dir(work)
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .map_err(|e| format!("Paket açılamadı: {e}"))?;
        let exe = work.join("TRFlow").join("TRFlow.exe");
        if status.success() && exe.is_file() {
            Ok(exe)
        } else {
            Err("Paket açılamadı.".into())
        }
    }

    fn start(exe: &Path) -> Result<(), String> {
        Command::new(exe)
            .arg("--install")
            .status()
            .map(|_| ())
            .map_err(|e| format!("Kurulum başlatılamadı: {e}"))
    }
}
