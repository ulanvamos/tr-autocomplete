//! The keyboard and focus layer of the system TR Flow is built for.

#[cfg(target_os = "macos")]
pub use mac_platform::{monotonic_now_ms, AcceptKey, ListOpenKey, MacPlatformAdapter as NativePlatform};
#[cfg(windows)]
pub use win_platform::{monotonic_now_ms, AcceptKey, ListOpenKey, WinPlatformAdapter as NativePlatform};

/// The tool that downloads files; both systems come with it.
pub const CURL: &str = if cfg!(windows) { "curl.exe" } else { "/usr/bin/curl" };

/// Whether TR Flow still needs to be allowed to read and type text. Windows does not ask for it.
#[must_use]
pub fn needs_permission() -> bool {
    #[cfg(target_os = "macos")]
    return !mac_platform::accessibility_granted();
    #[cfg(not(target_os = "macos"))]
    false
}

/// Shows the user where that is allowed.
pub fn open_permission_settings() {
    #[cfg(target_os = "macos")]
    {
        // Puts TR Flow on the list there, if it is not on it yet.
        mac_platform::request_accessibility();
        mac_platform::open_accessibility_settings();
    }
}
