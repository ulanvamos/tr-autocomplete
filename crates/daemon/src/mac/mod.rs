//! What TR Flow needs from macOS besides keys and drawing: the event loop on the main thread, the menu
//! bar, its window, messages, the login item and facts about the computer.

mod app_loop;
mod menu_bar;
pub mod panel_window;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;

use dispatch2::DispatchQueue;
use objc2::MainThreadMarker;
use objc2_app_kit::{NSApplication, NSModalResponseOK, NSOpenPanel};
use objc2_foundation::NSString;

pub use app_loop::{quit_requested, run_with_event_loop};
pub(crate) use menu_bar::MenuBar;

/// Also the name of the login item.
pub const BUNDLE_ID: &str = "dev.trflow.TRFlow";

/// Shows a message with one button and waits until it is pressed. Works on any thread, also before
/// the event loop runs.
pub fn show_message(title: &str, text: &str, is_error: bool) {
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFUserNotificationDisplayAlert(
            timeout: f64,
            flags: u64,
            icon: *const c_void,
            sound: *const c_void,
            localization: *const c_void,
            header: *const NSString,
            message: *const NSString,
            default_button: *const NSString,
            alternate_button: *const NSString,
            other_button: *const NSString,
            response: *mut u64,
        ) -> i32;
    }
    const STOP: u64 = 0;
    const NOTE: u64 = 1;
    let (title, text) = (NSString::from_str(title), NSString::from_str(text));
    let button = NSString::from_str("Tamam");
    let mut response = 0;
    // SAFETY: Strings of Foundation are strings of Core Foundation, and they outlive the call. The
    // addresses that are left out may be null.
    unsafe {
        CFUserNotificationDisplayAlert(
            0.0,
            if is_error { STOP } else { NOTE },
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &*title,
            &*text,
            &*button,
            ptr::null(),
            ptr::null(),
            &mut response,
        );
    }
}

/// Lets the user choose a `.gguf` file. Waits for the answer; not for the main thread.
#[must_use]
pub fn pick_gguf(title: &str) -> Option<PathBuf> {
    let title = title.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    DispatchQueue::main().exec_async(move || {
        let picked = MainThreadMarker::new().and_then(|main| {
            #[allow(deprecated)] // The replacement does nothing while another program is active.
            NSApplication::sharedApplication(main).activateIgnoringOtherApps(true);
            let panel = NSOpenPanel::openPanel(main);
            panel.setMessage(Some(&NSString::from_str(&title)));
            panel.setCanChooseDirectories(false);
            panel.setAllowsMultipleSelection(false);
            (panel.runModal() == NSModalResponseOK).then(|| panel.URL()?.path()).flatten()
        });
        let _ = tx.send(picked.map(|p| PathBuf::from(p.to_string())));
    });
    let path = rx.recv().ok().flatten()?;
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")).then_some(path)
}

fn login_item_in(home: &Path) -> PathBuf {
    home.join("Library/LaunchAgents").join(format!("{BUNDLE_ID}.plist"))
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from)
}

/// Whether TR Flow starts when the user logs in.
#[must_use]
pub fn starts_at_login() -> bool {
    home().is_some_and(|h| login_item_in(&h).is_file())
}

/// Makes macOS start the program at `exe` at login, or no longer.
pub fn set_starts_at_login(exe: Option<&Path>) -> Result<(), String> {
    write_login_item(&home().ok_or("Ev klasörü bulunamadı")?, exe)
}

fn write_login_item(home: &Path, exe: Option<&Path>) -> Result<(), String> {
    let item = login_item_in(home);
    let Some(exe) = exe else {
        return crate::secure_file::remove(&item);
    };
    let exe = exe.to_string_lossy();
    // A downloaded program runs from a random read-only folder until the user has moved it.
    if exe.contains("/AppTranslocation/") || exe.starts_with("/Volumes/") {
        return Err("Önce TR Flow'u Uygulamalar klasörüne taşı, sonra yeniden aç.".into());
    }
    let exe = exe.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let text = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{BUNDLE_ID}</string>
  <key>ProgramArguments</key><array><string>{exe}</string><string>--minimized</string></array>
  <key>RunAtLoad</key><true/>
  <key>LimitLoadToSessionType</key><string>Aqua</string>
  <key>AssociatedBundleIdentifiers</key><string>{BUNDLE_ID}</string>
</dict>
</plist>
"#
    );
    if let Some(dir) = item.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Klasör oluşturulamadı: {e}"))?;
    }
    std::fs::write(&item, text).map_err(|e| format!("Başlangıç kaydı yazılamadı: {e}"))
}

fn sysctl(name: &str, out: &mut [u8]) -> Option<usize> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut len = out.len();
    // SAFETY: `out` has the length passed along, and nothing is written to the system.
    let status = unsafe {
        libc::sysctlbyname(name.as_ptr(), out.as_mut_ptr().cast(), &mut len, ptr::null_mut(), 0)
    };
    (status == 0).then_some(len.min(out.len()))
}

/// Name of the processor, e.g. "Apple M2".
#[must_use]
pub fn processor_name() -> Option<String> {
    let mut buf = [0; 128];
    let len = sysctl("machdep.cpu.brand_string", &mut buf)?;
    let text = String::from_utf8_lossy(&buf[..len]).trim_end_matches('\0').trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// Memory of the computer in megabytes: all of it, and what programs could still use.
#[must_use]
pub fn memory_mb() -> Option<(u64, u64)> {
    let number = |name| {
        let mut buf = [0; 8];
        match sysctl(name, &mut buf)? {
            8 => Some(u64::from_ne_bytes(buf)),
            4 => Some(u64::from(u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]))),
            _ => None,
        }
    };
    let total = number("hw.memsize")? >> 20;
    let free_percent = number("kern.memorystatus_level").unwrap_or(50).min(100);
    Some((total, total * free_percent / 100))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_login_item_comes_and_goes() {
        let home = tempfile::tempdir().unwrap();
        let exe = Path::new("/Applications/TR & Flow.app/Contents/MacOS/TRFlow");
        write_login_item(home.path(), Some(exe)).unwrap();
        let text = std::fs::read_to_string(login_item_in(home.path())).unwrap();
        assert!(text.contains("<string>/Applications/TR &amp; Flow.app/Contents/MacOS/TRFlow</string>"));
        let checked = std::process::Command::new("/usr/bin/plutil")
            .arg("-lint")
            .arg(login_item_in(home.path()))
            .status();
        assert!(checked.unwrap().success());
        write_login_item(home.path(), None).unwrap();
        write_login_item(home.path(), None).unwrap();
        assert!(!login_item_in(home.path()).exists());
        for moved in ["/private/var/folders/x/AppTranslocation/y/TRFlow", "/Volumes/TR Flow/TRFlow"] {
            assert!(write_login_item(home.path(), Some(Path::new(moved))).is_err());
        }
    }

    #[test]
    fn the_computer_is_described() {
        assert!(processor_name().is_some_and(|n| n.contains("Apple") || n.contains("Virtual")));
        let (total, free) = memory_mb().unwrap();
        assert!(total >= 2_048 && free <= total);
    }
}
