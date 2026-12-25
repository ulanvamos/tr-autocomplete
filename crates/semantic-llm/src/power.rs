//! Power status detection (`GetSystemPowerStatus`) and `--semantic <auto|on|off|gemini>` mode control.
//!
//! In `Auto` mode (the default), the local Kumru semantic LLM provider is active only when the
//! system is running on AC power and the local `llama-server` is healthy, automatically falling
//! back to Tier-1 only when running on battery power. In `Gemini` mode, the cloud Gemini
//! Interactions v1 API is used on both AC and battery power with zero local GPU load.

use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};

/// Operating mode for the Phase-2 semantic LLM provider (`--semantic <auto|on|off|gemini>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum SemanticMode {
    /// Active only when on AC power (`GetSystemPowerStatus`) and the server is healthy;
    /// automatically falls back to Tier-1 on battery or failure.
    #[default]
    Auto = 0,
    /// Always enabled (even on battery) whenever the server is healthy.
    On = 1,
    /// Explicitly disabled (Tier-1 statistical/morphological engine only).
    Off = 2,
    /// The user's own cloud API, whichever service it is (enabled on both AC and battery power with zero GPU load).
    Gemini = 3,
}

impl SemanticMode {
    /// Converts a raw `u8` representation back into [`SemanticMode`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::Auto,
            1 => Self::On,
            2 => Self::Off,
            3 => Self::Gemini,
            _ => Self::Off,
        }
    }

    /// Returns `true` if the semantic layer is permitted to run given the current AC power state.
    #[inline]
    pub const fn is_permitted_on_power(self, on_ac_power: bool) -> bool {
        match self {
            Self::Auto => on_ac_power,
            Self::On | Self::Gemini => true,
            Self::Off => false,
        }
    }

    /// Turkish display label for system tray and status dialogs.
    #[inline]
    pub const fn display_name_tr(self) -> &'static str {
        match self {
            Self::Auto => "Otomatik (AC Güç)",
            Self::On => "Açık",
            Self::Off => "Kapalı",
            Self::Gemini => "Bulut API",
        }
    }
}

/// Abstraction over OS power-source detection so battery fallback can be deterministically
/// tested in unit and integration tests.
pub trait PowerProbe: Send + Sync {
    /// Returns `true` when the machine is running on AC power (or is a desktop without battery),
    /// and `false` when running on battery power.
    fn is_on_ac_power(&self) -> bool;
}

/// Override states for [`SystemPowerProbe`] to enable deterministic unit testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerOverride {
    /// Query the OS via Win32 `GetSystemPowerStatus`.
    System = 0,
    /// Simulate AC power connected (`is_on_ac_power() == true`).
    ForceAcOnline = 1,
    /// Simulate battery discharge (`is_on_ac_power() == false`).
    ForceBatteryOffline = 2,
}

/// Win32 `GetSystemPowerStatus` power probe with optional atomic test override.
#[derive(Debug, Default)]
pub struct SystemPowerProbe {
    override_mode: AtomicU8,
}

impl SystemPowerProbe {
    /// Creates a new `SystemPowerProbe` using live OS power status.
    pub const fn new() -> Self {
        Self {
            override_mode: AtomicU8::new(PowerOverride::System as u8),
        }
    }

    /// Creates a `SystemPowerProbe` initialized with a fixed override (useful in tests).
    pub const fn with_override(mode: PowerOverride) -> Self {
        Self {
            override_mode: AtomicU8::new(mode as u8),
        }
    }

    /// Updates the power status override at runtime.
    pub fn set_override(&self, mode: PowerOverride) {
        self.override_mode.store(mode as u8, Ordering::Release);
    }
}

impl PowerProbe for SystemPowerProbe {
    fn is_on_ac_power(&self) -> bool {
        match self.override_mode.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        query_os_ac_power_cached()
    }
}

/// TTL-cached wrapper around `query_os_ac_power()` (1.5 s TTL) so hot-path checks don't call
/// Win32 `GetSystemPowerStatus` (ACPI/EC firmware query) multiple times per keystroke.
#[inline]
fn query_os_ac_power_cached() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64};
    use std::time::{SystemTime, UNIX_EPOCH};

    static LAST_CHECK_MS: AtomicU64 = AtomicU64::new(0);
    static CACHED_AC: AtomicBool = AtomicBool::new(true);

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let last = LAST_CHECK_MS.load(Ordering::Relaxed);
    if last != 0 && now_ms.saturating_sub(last) < 1_500 {
        return CACHED_AC.load(Ordering::Relaxed);
    }
    let val = query_os_ac_power();
    CACHED_AC.store(val, Ordering::Relaxed);
    LAST_CHECK_MS.store(now_ms.max(1), Ordering::Relaxed);
    val
}

/// Queries Win32 `GetSystemPowerStatus` directly.
///
/// Returns `true` if `ACLineStatus == 1` (AC online) or if the machine has no battery
/// (`BatteryFlag == 128` and `ACLineStatus != 0`). Returns `false` when `ACLineStatus == 0`
/// (running on battery).
pub fn query_os_ac_power() -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};

        let mut status = SYSTEM_POWER_STATUS::default();
        // SAFETY: GetSystemPowerStatus writes into a stack-allocated SYSTEM_POWER_STATUS POD struct.
        let ok = unsafe { GetSystemPowerStatus(&mut status) };
        if ok.is_err() {
            // If the OS call fails, assume AC online rather than silently disabling on desktops.
            return true;
        }
        // ACLineStatus: 0 = Offline (Battery), 1 = Online (AC), 255 = Unknown.
        if status.ACLineStatus == 0 {
            return false;
        }
        if status.ACLineStatus == 1 {
            return true;
        }
        // BatteryFlag == 128 means "No system battery" (desktop PC).
        (status.BatteryFlag & 128) != 0
    }
    #[cfg(target_os = "macos")]
    {
        use objc2::rc::Retained;
        use objc2_foundation::{NSObject, NSString};

        #[link(name = "IOKit", kind = "framework")]
        extern "C" {
            fn IOPSCopyPowerSourcesInfo() -> *mut NSObject;
            fn IOPSGetProvidingPowerSourceType(info: *const NSObject) -> *const NSString;
        }
        // SAFETY: The first call returns an object this function owns, or null. The second returns a
        // constant string; strings of Core Foundation are strings of Foundation.
        unsafe {
            Retained::from_raw(IOPSCopyPowerSourcesInfo()).is_none_or(|info| {
                IOPSGetProvidingPowerSourceType(Retained::as_ptr(&info))
                    .as_ref()
                    .is_none_or(|kind| kind.to_string() != "Battery Power")
            })
        }
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_mode_power_policy_and_override() {
        let probe = SystemPowerProbe::new();

        probe.set_override(PowerOverride::ForceAcOnline);
        assert!(probe.is_on_ac_power());
        assert!(SemanticMode::Auto.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(SemanticMode::On.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(SemanticMode::Gemini.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(!SemanticMode::Off.is_permitted_on_power(probe.is_on_ac_power()));

        probe.set_override(PowerOverride::ForceBatteryOffline);
        assert!(!probe.is_on_ac_power());
        assert!(!SemanticMode::Auto.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(SemanticMode::On.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(SemanticMode::Gemini.is_permitted_on_power(probe.is_on_ac_power()));
        assert!(!SemanticMode::Off.is_permitted_on_power(probe.is_on_ac_power()));

        assert_eq!(SemanticMode::from_u8(3), SemanticMode::Gemini);
        assert_eq!(SemanticMode::Gemini.display_name_tr(), "Bulut API");
    }
}
