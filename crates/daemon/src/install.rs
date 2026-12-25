//! Puts TR Flow's files in place: per-user installation, removal, and the file swap an update uses.
//!
//! Everything happens in the user's own folders, so no administrator rights are needed.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use tracing::warn;

const EXE_NAME: &str = "TRFlow.exe";
/// A file every complete package contains besides the program.
const MODEL_FILE: &str = "artifacts/model/tr_lexicon.fst";
/// Ending of a replaced file. A running program can be renamed but not deleted, so the old files
/// go at the next start.
const OLD_SUFFIX: &str = ".eski";

/// Folder of the running program.
#[must_use]
pub fn app_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// `%LOCALAPPDATA%\Programs\TRFlow`.
#[must_use]
pub fn install_dir() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(local).join("Programs").join("TRFlow"))
}

/// Whether `dir` holds a complete TR Flow package (not e.g. a developer's build folder).
#[must_use]
pub fn is_package(dir: &Path) -> bool {
    dir.join(EXE_NAME).is_file() && dir.join(MODEL_FILE).is_file()
}

/// Whether files can be created in `dir`.
#[must_use]
pub fn is_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".trflow-{}", std::process::id()));
    let ok = fs::write(&probe, b"").is_ok();
    let _ = fs::remove_file(probe);
    ok
}

/// Moves every file below `from` to the same place below `to`, setting existing files aside.
/// Either everything is replaced or, on an error, everything is as before.
pub fn replace_files(from: &Path, to: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    collect_files(from, Path::new(""), &mut files).map_err(|e| format!("Paket okunamadı: {e}"))?;
    let mut done: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for file in &files {
        if let Err(err) = replace_one(&from.join(file), &to.join(file), &mut done) {
            for (new, old) in done.iter().rev() {
                let _ = fs::remove_file(new);
                if let Some(old) = old {
                    if let Err(e) = fs::rename(old, new) {
                        warn!(file = %old.display(), error = %e, "Previous file could not be restored");
                    }
                }
            }
            return Err(format!("{} yenilenemedi: {err}", file.display()));
        }
    }
    Ok(())
}

fn replace_one(
    from: &Path,
    to: &Path,
    done: &mut Vec<(PathBuf, Option<PathBuf>)>,
) -> std::io::Result<()> {
    if let Some(dir) = to.parent() {
        fs::create_dir_all(dir)?;
    }
    let old = if to.exists() {
        let old = free_old_name(to);
        fs::rename(to, &old)?;
        Some(old)
    } else {
        None
    };
    done.push((to.to_path_buf(), old));
    // Another drive needs a copy.
    fs::rename(from, to).or_else(|_| fs::copy(from, to).map(|_| ()))
}

/// `name.eski`, or a numbered one while an earlier copy is still in use.
fn free_old_name(file: &Path) -> PathBuf {
    let mut n = 0;
    loop {
        let mut name = OsString::from(file.as_os_str());
        name.push(if n == 0 { String::new() } else { format!(".{n}") });
        name.push(OLD_SUFFIX);
        let old = PathBuf::from(name);
        if !old.exists() || fs::remove_file(&old).is_ok() {
            return old;
        }
        n += 1;
    }
}

fn collect_files(root: &Path, sub: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(root.join(sub))? {
        let entry = entry?;
        let path = sub.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            collect_files(root, &path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// Deletes files an earlier update replaced.
pub fn remove_old_files(dir: &Path) {
    for sub in ["", "artifacts/model", "artifacts/tier15"] {
        for entry in fs::read_dir(dir.join(sub)).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().ends_with(OLD_SUFFIX) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Remembers where this copy runs, so an installation can take over models downloaded there.
pub fn remember_app_dir() {
    if let Some(dir) = app_dir().filter(|d| is_package(d)) {
        let _ = fs::write(last_dir_file(), dir.to_string_lossy().as_bytes());
    }
}

fn last_dir_file() -> PathBuf {
    crate::settings::app_data_dir().join("app_dir.txt")
}

/// Hard-links downloaded models from the folder used before. The old folder keeps its files, and
/// nothing is copied, so this takes no time and no space.
#[cfg(windows)]
fn take_over_models(to: &Path) {
    let Some(from) = fs::read_to_string(last_dir_file())
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|d| d != to)
    else {
        return;
    };
    let (from, to) = (from.join("artifacts/llm"), to.join("artifacts/llm"));
    let mut files = Vec::new();
    if collect_files(&from, Path::new(""), &mut files).is_err() {
        return;
    }
    for file in files {
        let target = to.join(&file);
        if target.exists() || file.extension().is_some_and(|e| e == "part") {
            continue;
        }
        if let Some(dir) = target.parent() {
            let _ = fs::create_dir_all(dir);
        }
        let _ = fs::hard_link(from.join(&file), target);
    }
}

#[cfg(windows)]
pub use win::*;

#[cfg(windows)]
mod win {
    use super::*;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use windows::core::{w, Interface, HSTRING, PCWSTR};
    use windows::Win32::Foundation::{CloseHandle, ERROR_SUCCESS, HWND, WAIT_OBJECT_0};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, IPersistFile, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegGetValueW, RegSetKeyValueW, RegSetValueExW,
        HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE, REG_DWORD, REG_OPTION_NON_VOLATILE, REG_SZ,
        REG_VALUE_TYPE, RRF_RT_REG_DWORD,
    };
    use windows::Win32::System::Threading::{
        CreateEventW, OpenEventW, OpenProcess, SetEvent, WaitForSingleObject, EVENT_MODIFY_STATE,
        INFINITE, PROCESS_SYNCHRONIZE,
    };
    use windows::Win32::UI::Shell::{
        FOLDERID_Desktop, IShellLinkW, SHGetKnownFolderPath, ShellLink, KF_FLAG_DEFAULT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        MessageBoxW, IDYES, MB_DEFBUTTON2, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION,
        MB_OK, MB_SETFOREGROUND, MB_YESNO, MESSAGEBOX_RESULT, MESSAGEBOX_STYLE,
    };

    const QUIT_EVENT: PCWSTR = w!("Local\\TRFlow_Quit_v1");
    const UNINSTALL_KEY: PCWSTR =
        w!("Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\TRFlow");
    const QUIT_TIMEOUT: Duration = Duration::from_secs(12);

    /// Sets the returned flag when an installation or removal asks TR Flow to quit.
    #[must_use]
    pub fn listen_for_quit() -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&flag);
        let _ = std::thread::Builder::new()
            .name("trflow-quit-request".to_string())
            .spawn(move || {
                // SAFETY: the event handle stays valid until this thread ends with the process.
                unsafe {
                    let Ok(event) = CreateEventW(None, false, false, QUIT_EVENT) else {
                        return;
                    };
                    if WaitForSingleObject(event, INFINITE) == WAIT_OBJECT_0 {
                        seen.store(true, Ordering::Release);
                    }
                }
            });
        flag
    }

    fn is_running() -> bool {
        // The guard is released again at the end of this call.
        !matches!(crate::settings::SingleInstanceGuard::try_acquire(), Ok(Some(_)))
    }

    /// Asks a running TR Flow to quit and waits for it.
    fn quit_running() -> bool {
        // SAFETY: plain calls with a handle that is closed right away.
        unsafe {
            if let Ok(event) = OpenEventW(EVENT_MODIFY_STATE, false, QUIT_EVENT) {
                let _ = SetEvent(event);
                let _ = CloseHandle(event);
            }
        }
        let deadline = Instant::now() + QUIT_TIMEOUT;
        while is_running() {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        true
    }

    /// Waits until the process that started this one has ended.
    pub fn wait_for_exit(pid: u32) {
        // SAFETY: the handle is closed below; a missing process simply fails to open.
        unsafe {
            if let Ok(process) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) {
                let _ = WaitForSingleObject(process, 20_000);
                let _ = CloseHandle(process);
            }
        }
    }

    fn ask(text: &str, style: MESSAGEBOX_STYLE) -> MESSAGEBOX_RESULT {
        // SAFETY: the strings outlive the call.
        unsafe {
            MessageBoxW(
                HWND::default(),
                &HSTRING::from(text),
                w!("TR Flow"),
                style | MB_SETFOREGROUND,
            )
        }
    }

    /// Installs the package this program was started from, then starts the installed copy.
    pub fn install() -> Result<(), String> {
        let from = app_dir()
            .filter(|d| is_package(d))
            .ok_or("Kurulum paketi eksik")?;
        let to = install_dir().ok_or("Kullanıcı klasörü bulunamadı")?;
        if from == to {
            return Err("TR Flow zaten bu klasörde kurulu".into());
        }
        while !quit_running() {
            let again = "TR Flow şu an açık. Sistem tepsisindeki simgesine sağ tıklayıp Çıkış'ı seç, sonra Evet'e bas.\n\nDevam edilsin mi?";
            if ask(again, MB_YESNO | MB_ICONQUESTION) != IDYES {
                return Err("Kurulum iptal edildi".into());
            }
        }
        let autostart = crate::settings::is_windows_autostart_enabled();
        fs::create_dir_all(&to).map_err(|e| format!("Klasör oluşturulamadı: {e}"))?;
        // Copied to a folder next to the target first: this program is running from `from`.
        let staged = to.join("kurulum");
        let _ = fs::remove_dir_all(&staged);
        let mut files = Vec::new();
        collect_files(&from, Path::new(""), &mut files).map_err(|e| e.to_string())?;
        for file in files {
            let target = staged.join(&file);
            if let Some(dir) = target.parent() {
                fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            fs::copy(from.join(&file), target).map_err(|e| format!("Dosya kopyalanamadı: {e}"))?;
        }
        let replaced = replace_files(&staged, &to);
        let _ = fs::remove_dir_all(&staged);
        replaced?;
        remove_old_files(&to);
        take_over_models(&to);
        register(&to)?;
        let exe = to.join(EXE_NAME);
        add_desktop_shortcut(&exe, &to);
        if autostart {
            let _ = crate::settings::set_autostart_for(&exe);
        }
        Command::new(&exe)
            .current_dir(&to)
            .spawn()
            .map_err(|e| format!("TR Flow kuruldu ama açılamadı: {e}"))?;
        Ok(())
    }

    /// Writes the Start menu shortcut and the entry in Windows' list of installed programs.
    fn register(dir: &Path) -> Result<(), String> {
        let exe = dir.join(EXE_NAME);
        create_shortcut(shortcut_path(), &exe, dir).map_err(|e| format!("Başlat menüsü kısayolu: {e}"))?;
        let quoted = format!("\"{}\"", exe.display());
        let mut key = HKEY::default();
        // SAFETY: the key is closed below and every buffer outlives its call.
        unsafe {
            let res = RegCreateKeyExW(
                HKEY_CURRENT_USER,
                UNINSTALL_KEY,
                0,
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_SET_VALUE,
                None,
                &mut key,
                None,
            );
            if res != ERROR_SUCCESS {
                return Err(format!("Kurulu programlar listesine eklenemedi: {res:?}"));
            }
            let set = |name: PCWSTR, kind: REG_VALUE_TYPE, data: &[u8]| {
                let _ = RegSetValueExW(key, name, 0, kind, Some(data));
            };
            let text = |name: PCWSTR, value: &str| {
                let bytes: Vec<u8> = value
                    .encode_utf16()
                    .chain([0])
                    .flat_map(u16::to_le_bytes)
                    .collect();
                set(name, REG_SZ, &bytes);
            };
            text(w!("DisplayName"), "TR Flow");
            text(w!("DisplayVersion"), crate::update::APP_VERSION);
            text(w!("Publisher"), "ulanvamos");
            text(w!("URLInfoAbout"), "https://github.com/ulanvamos/tr-autocomplete");
            text(w!("InstallLocation"), &dir.display().to_string());
            text(w!("DisplayIcon"), &exe.display().to_string());
            text(w!("UninstallString"), &format!("{quoted} --uninstall"));
            set(w!("NoModify"), REG_DWORD, &1u32.to_le_bytes());
            set(w!("NoRepair"), REG_DWORD, &1u32.to_le_bytes());
            let _ = RegCloseKey(key);
        }
        Ok(())
    }

    /// Keeps the version in Windows' list right after an update replaced the program.
    pub fn refresh_registration() {
        if let (Some(dir), Some(installed)) = (app_dir(), install_dir()) {
            if dir == installed {
                if let Err(err) = register(&dir) {
                    warn!(error = %err, "Installation entry could not be refreshed");
                }
            }
        }
    }

    fn shortcut_path() -> Option<PathBuf> {
        let roaming = std::env::var_os("APPDATA").filter(|v| !v.is_empty())?;
        Some(PathBuf::from(roaming).join(r"Microsoft\Windows\Start Menu\Programs\TR Flow.lnk"))
    }

    /// The user's desktop, which may be in OneDrive.
    fn desktop_shortcut_path() -> Option<PathBuf> {
        // SAFETY: the returned string is copied before it is freed.
        unsafe {
            let folder = SHGetKnownFolderPath(&FOLDERID_Desktop, KF_FLAG_DEFAULT, None).ok()?;
            let path = folder.to_string();
            CoTaskMemFree(Some(folder.0.cast()));
            Some(PathBuf::from(path.ok()?).join("TR Flow.lnk"))
        }
    }

    /// Adds the desktop shortcut the first time only: whoever deleted it does not want it back with
    /// the next version. A missing shortcut is no reason for the installation to fail.
    fn add_desktop_shortcut(exe: &Path, dir: &Path) {
        const DONE: PCWSTR = w!("DesktopShortcut");
        // SAFETY: plain registry calls; the value outlives them.
        let known = unsafe {
            RegGetValueW(HKEY_CURRENT_USER, UNINSTALL_KEY, DONE, RRF_RT_REG_DWORD, None, None, None)
        };
        if known == ERROR_SUCCESS {
            return;
        }
        // Tried again with the next version if the desktop cannot be found now.
        let Some(path) = desktop_shortcut_path() else {
            warn!("The desktop folder could not be found");
            return;
        };
        if let Err(err) = create_shortcut(Some(path), exe, dir) {
            warn!(error = %err, "Desktop shortcut could not be created");
            return;
        }
        let one = 1u32;
        // SAFETY: as above.
        let _ = unsafe {
            RegSetKeyValueW(
                HKEY_CURRENT_USER,
                UNINSTALL_KEY,
                DONE,
                REG_DWORD.0,
                Some((&raw const one).cast()),
                4,
            )
        };
    }

    fn create_shortcut(path: Option<PathBuf>, exe: &Path, dir: &Path) -> windows::core::Result<()> {
        let Some(path) = path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        // SAFETY: COM calls on this thread with strings that outlive them. COM may already be
        // initialised here, which is fine.
        unsafe {
            let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)?;
            link.SetPath(&HSTRING::from(exe))?;
            link.SetWorkingDirectory(&HSTRING::from(dir))?;
            link.SetDescription(w!("Türkçe otomatik tamamlama"))?;
            link.cast::<IPersistFile>()?
                .Save(&HSTRING::from(path.as_path()), true)
        }
    }

    /// Asks what to remove and hands over to a copy outside the installation folder, because a
    /// running program cannot delete itself.
    pub fn uninstall() -> Result<(), String> {
        let dir = install_dir()
            .filter(|d| is_package(d))
            .ok_or("TR Flow kurulu değil")?;
        let question = "TR Flow kaldırılsın mı?\n\nİndirilen modeller de silinir.";
        if ask(question, MB_YESNO | MB_ICONQUESTION) != IDYES {
            return Ok(());
        }
        let question = "Kişisel verilerin de silinsin mi?\n\nNotların, hatırlanan cümleler, öğrenilen kelimeler, kısayolların ve ayarların. Geri alınamaz.\n\nHayır dersen, yeniden kurduğunda kaldığın yerden devam edersin.";
        let with_data = ask(question, MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2) == IDYES;
        let helper = std::env::temp_dir().join("TRFlow-kaldir.exe");
        fs::copy(dir.join(EXE_NAME), &helper).map_err(|e| format!("Kaldırma başlatılamadı: {e}"))?;
        let mut cmd = Command::new(helper);
        cmd.arg("--finish-uninstall").arg(std::process::id().to_string());
        if with_data {
            cmd.arg("--with-data");
        }
        cmd.current_dir(std::env::temp_dir())
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Kaldırma başlatılamadı: {e}"))
    }

    /// Second half of [`uninstall`], run from the temporary folder.
    pub fn finish_uninstall(parent: u32, with_data: bool) -> Result<(), String> {
        wait_for_exit(parent);
        let dir = install_dir().ok_or("Kullanıcı klasörü bulunamadı")?;
        if !quit_running() {
            return Err("TR Flow kapatılamadı. Sistem tepsisinden kapatıp yeniden dene.".into());
        }
        // Only ever the fixed installation folder, and only if TR Flow is really in it.
        if is_package(&dir) {
            remove_dir_patiently(&dir)?;
        }
        for link in [shortcut_path(), desktop_shortcut_path()].into_iter().flatten() {
            let _ = fs::remove_file(link);
        }
        let _ = crate::settings::set_windows_autostart(false);
        // SAFETY: deletes only TR Flow's own key.
        unsafe {
            let _ = RegDeleteTreeW(HKEY_CURRENT_USER, UNINSTALL_KEY);
        }
        if with_data {
            remove_dir_patiently(&crate::settings::app_data_dir())?;
        }
        ask("TR Flow kaldırıldı.", MB_OK | MB_ICONINFORMATION);
        Ok(())
    }

    /// Windows keeps files locked for a moment after a program ends.
    fn remove_dir_patiently(dir: &Path) -> Result<(), String> {
        let mut result = Ok(());
        for _ in 0..20 {
            result = fs::remove_dir_all(dir);
            if result.is_ok() || !dir.exists() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        result.map_err(|e| format!("{} silinemedi: {e}", dir.display()))
    }

    /// Shows an error from an installation or removal.
    pub fn show_error(text: &str) {
        ask(text, MB_OK | MB_ICONERROR);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn shortcuts_can_be_written_and_the_desktop_is_found() {
            let dir = tempfile::tempdir().unwrap();
            let link = dir.path().join("TR Flow.lnk");
            let exe = std::env::current_exe().unwrap();
            create_shortcut(Some(link.clone()), &exe, dir.path()).unwrap();
            assert!(fs::metadata(link).unwrap().len() > 0);
            let desktop = desktop_shortcut_path().unwrap();
            assert!(desktop.is_absolute() && desktop.ends_with("TR Flow.lnk"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, file: &str, text: &str) {
        let path = dir.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    #[test]
    fn files_are_replaced_and_the_old_ones_removed_later() {
        let dir = tempfile::tempdir().unwrap();
        let (new, app) = (dir.path().join("new"), dir.path().join("app"));
        write(&app, EXE_NAME, "old");
        write(&app, "artifacts/llm/model.gguf", "kept");
        write(&new, EXE_NAME, "new");
        write(&new, MODEL_FILE, "model");
        replace_files(&new, &app).unwrap();
        assert_eq!(fs::read_to_string(app.join(EXE_NAME)).unwrap(), "new");
        assert!(is_package(&app) && app.join("artifacts/llm/model.gguf").exists());
        assert!(app.join("TRFlow.exe.eski").exists());
        remove_old_files(&app);
        assert!(!app.join("TRFlow.exe.eski").exists());
    }

    #[test]
    fn a_failure_puts_every_file_back() {
        let dir = tempfile::tempdir().unwrap();
        let (new, app) = (dir.path().join("new"), dir.path().join("app"));
        write(&app, "a.txt", "old a");
        // A folder where a file has to go cannot be created below a file.
        write(&app, "z", "old z");
        write(&new, "a.txt", "new a");
        write(&new, "z/inner.txt", "new");
        assert!(replace_files(&new, &app).is_err());
        assert_eq!(fs::read_to_string(app.join("a.txt")).unwrap(), "old a");
        assert_eq!(fs::read_to_string(app.join("z")).unwrap(), "old z");
        assert!(!app.join("a.txt.eski").exists());
    }

    #[test]
    fn a_locked_old_copy_does_not_block_the_next_update() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.exe");
        fs::create_dir(dir.path().join("a.exe.eski")).unwrap();
        assert_eq!(free_old_name(&file), dir.path().join("a.exe.1.eski"));
    }
}
