//! Which programs and windows TR Flow stays out of. The rules are shared by every system; only the
//! question whether a game or a presentation fills the screen is asked in the Windows way.

pub use core_types::policy::*;
use windows::Win32::UI::Shell::{
    SHQueryUserNotificationState, QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN,
};

/// Detects fullscreen DirectX/Vulkan games or busy presentation mode via
/// `SHQueryUserNotificationState`.
pub fn is_fullscreen_game() -> bool {
    // SAFETY: `SHQueryUserNotificationState` takes no borrowed pointers and simply returns
    // the Shell's current `QUERY_USER_NOTIFICATION_STATE` enum value.
    match unsafe { SHQueryUserNotificationState() } {
        Ok(state) => state == QUNS_RUNNING_D3D_FULL_SCREEN || state == QUNS_BUSY,
        Err(_) => false,
    }
}
