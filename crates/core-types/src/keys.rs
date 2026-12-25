//! Keys TR Flow listens for, the same on every system.
//!
//! A key is known by its Windows virtual-key number everywhere: the settings file stores it and the
//! page reads the same number from its keyboard events. Other systems translate their key codes.

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::tr_unicode::is_apostrophe;
use crate::types::{EditAction, Modifiers, LIST_KEYS_OPEN, LIST_KEYS_READY};

pub const VK_BACK: u16 = 0x08;
pub const VK_TAB: u16 = 0x09;
pub const VK_RETURN: u16 = 0x0D;
pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20;
pub const VK_PRIOR: u16 = 0x21;
pub const VK_NEXT: u16 = 0x22;
pub const VK_END: u16 = 0x23;
pub const VK_HOME: u16 = 0x24;
pub const VK_LEFT: u16 = 0x25;
pub const VK_UP: u16 = 0x26;
pub const VK_RIGHT: u16 = 0x27;
pub const VK_DOWN: u16 = 0x28;
pub const VK_INSERT: u16 = 0x2D;
pub const VK_DELETE: u16 = 0x2E;

/// Names of the modifiers and of Enter as they are on the keyboard.
#[cfg(target_os = "macos")]
const NAMES: (&str, &str, &str) = ("⌃ ", "⇧ ", "↩");
#[cfg(not(target_os = "macos"))]
const NAMES: (&str, &str, &str) = ("Ctrl + ", "Shift + ", "Enter");

/// Detailed keyboard modifier snapshot tracked lock-free by the keyboard hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModifierState {
    pub lshift: bool,
    pub rshift: bool,
    pub lctrl: bool,
    pub rctrl: bool,
    pub lalt: bool,
    pub ralt: bool,
    pub lwin: bool,
    pub rwin: bool,
    pub caps_lock: bool,
}

impl ModifierState {
    /// Converts this detailed snapshot into the shared [`Modifiers`] contract.
    ///
    /// On Windows Turkish Q/F layouts, `AltGr` is reported as `LCtrl + RAlt` (or `RAlt`
    /// alone on some remappers).
    #[inline]
    pub fn to_modifiers(&self) -> Modifiers {
        let alt_gr = (self.lctrl && self.ralt) || self.ralt;
        let shift = self.lshift || self.rshift;
        // When AltGr is held, Windows synthesizes LCtrl alongside RAlt; treat that as AltGr
        // rather than a command Ctrl shortcut unless RCtrl is also pressed.
        let ctrl = if self.lctrl && self.ralt && !self.rctrl {
            false
        } else {
            self.lctrl || self.rctrl
        };
        let alt = self.lalt || (self.ralt && !alt_gr);
        let win = self.lwin || self.rwin;
        Modifiers {
            shift,
            ctrl,
            alt,
            alt_gr,
            win,
        }
    }
}

/// Single shared monotonic clock epoch used by both Win32 hook callbacks and the daemon tick loop.
static HOOK_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns monotonic milliseconds elapsed since the shared process-wide hook epoch.
///
/// Using this single clock for all `RawHookEvent` timestamps and `DaemonController::tick(now_ms)`
/// eliminates both the `GetTickCount()` epoch mismatch and 49.7-day 32-bit wraparound.
#[inline]
pub fn monotonic_now_ms() -> u64 {
    HOOK_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A key the user chose, alone or with one modifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyCombo {
    vk: u8,
    ctrl: bool,
    shift: bool,
}

/// Configurable keyboard shortcut used to accept an active autocomplete suggestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcceptKey {
    /// Unmodified Right Arrow (`VK_RIGHT`) — non-conflicting default.
    #[default]
    Right,
    /// `Ctrl+Space` (`VK_SPACE` with `Ctrl` and no `Shift`/`Alt`/`AltGr`/`Win`).
    CtrlSpace,
    /// Unmodified `Tab` (`VK_TAB`).
    Tab,
    /// Either unmodified `Tab` (`VK_TAB`) or unmodified Right Arrow (`VK_RIGHT`).
    TabOrRight,
    /// Any other key, checked by [`AcceptKey::custom`].
    Custom(KeyCombo),
}

const CUSTOM_KEY: u32 = 1 << 10;
const CUSTOM_CTRL: u32 = 1 << 9;
const CUSTOM_SHIFT: u32 = 1 << 8;

impl AcceptKey {
    /// The accept key for a key press, or `None` if that key is needed for something else: typing,
    /// moving in the list of alternatives, or editing shortcuts such as `Ctrl+V`. `Alt` is left out
    /// because applications open their menu when it is released, and two modifiers together because
    /// Windows can switch the keyboard layout on them.
    #[must_use]
    pub fn custom(vk: u8, ctrl: bool, shift: bool) -> Option<Self> {
        let vk16 = u16::from(vk);
        match (vk16, ctrl, shift) {
            (v, false, false) if v == VK_RIGHT => return Some(Self::Right),
            (v, false, false) if v == VK_TAB => return Some(Self::Tab),
            (v, true, false) if v == VK_SPACE => return Some(Self::CtrlSpace),
            _ => {}
        }
        let allowed = match vk16 {
            // F1 to F24.
            0x70..=0x87 => true,
            v if [VK_RIGHT, VK_END, VK_INSERT, VK_PRIOR, VK_NEXT].contains(&v) => true,
            v if v == VK_TAB => !ctrl,
            v if v == VK_SPACE || v == VK_RETURN => ctrl || shift,
            0x30..=0x39 => ctrl,
            0x41..=0x5A => ctrl && !b"ACVXYZ".contains(&vk),
            _ => false,
        };
        (allowed && !(ctrl && shift)).then_some(Self::Custom(KeyCombo { vk, ctrl, shift }))
    }

    /// Packs the key into a number for the atomic the hook reads.
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Right => 0,
            Self::CtrlSpace => 1,
            Self::Tab => 2,
            Self::TabOrRight => 3,
            Self::Custom(k) => {
                let flag = |on: bool, bit: u32| if on { bit } else { 0 };
                CUSTOM_KEY | flag(k.ctrl, CUSTOM_CTRL) | flag(k.shift, CUSTOM_SHIFT) | u32::from(k.vk)
            }
        }
    }

    /// Reads a number from [`Self::code`], defaulting to [`AcceptKey::Right`].
    #[inline]
    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        match code {
            1 => Self::CtrlSpace,
            2 => Self::Tab,
            3 => Self::TabOrRight,
            c if c & CUSTOM_KEY != 0 => Self::Custom(KeyCombo {
                vk: (c & 0xFF) as u8,
                ctrl: c & CUSTOM_CTRL != 0,
                shift: c & CUSTOM_SHIFT != 0,
            }),
            _ => Self::Right,
        }
    }

    /// Name in the settings file and the panel: a preset, or e.g. `ctrl+66` with the key's number.
    #[must_use]
    pub fn id(self) -> String {
        match self {
            Self::Right => "right".into(),
            Self::CtrlSpace => "ctrl-space".into(),
            Self::Tab => "tab".into(),
            Self::TabOrRight => "tab-or-right".into(),
            Self::Custom(k) => {
                let modifier = if k.ctrl { "ctrl+" } else if k.shift { "shift+" } else { "" };
                format!("{modifier}{}", k.vk)
            }
        }
    }

    /// Reads a name from [`Self::id`].
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "right" => Some(Self::Right),
            "ctrl-space" => Some(Self::CtrlSpace),
            "tab" => Some(Self::Tab),
            "tab-or-right" => Some(Self::TabOrRight),
            _ => {
                let (key, ctrl) = id.strip_prefix("ctrl+").map_or((id, false), |k| (k, true));
                let (key, shift) = key.strip_prefix("shift+").map_or((key, false), |k| (k, true));
                Self::custom(key.parse().ok()?, ctrl, shift)
            }
        }
    }

    /// Short keycap label displayed wherever the key is shown.
    #[must_use]
    pub fn badge_label(self) -> String {
        match self {
            Self::Right => "→".into(),
            Self::CtrlSpace => format!("{}Boşluk", NAMES.0),
            Self::Tab => "Tab ⇥".into(),
            Self::TabOrRight => "Tab / →".into(),
            Self::Custom(k) => {
                let key = match u16::from(k.vk) {
                    v if v == VK_RIGHT => "→".to_string(),
                    v if v == VK_TAB => "Tab ⇥".to_string(),
                    v if v == VK_SPACE => "Boşluk".to_string(),
                    v if v == VK_RETURN => NAMES.2.to_string(),
                    v if v == VK_END => "End".to_string(),
                    v if v == VK_INSERT => "Insert".to_string(),
                    v if v == VK_PRIOR => "Page Up".to_string(),
                    v if v == VK_NEXT => "Page Down".to_string(),
                    v @ 0x70..=0x87 => format!("F{}", v - 0x6F),
                    _ => char::from(k.vk).to_string(),
                };
                let modifier = if k.ctrl { NAMES.0 } else if k.shift { NAMES.1 } else { "" };
                format!("{modifier}{key}")
            }
        }
    }

    /// Human-readable Turkish label displayed in the System Tray menu and status summary.
    #[must_use]
    pub fn display_name_tr(self) -> String {
        match self {
            Self::Right => "Sağ Ok (→)".into(),
            Self::Tab => "Tab".into(),
            Self::TabOrRight => "Tab veya →".into(),
            Self::CtrlSpace | Self::Custom(_) => self.badge_label(),
        }
    }

    /// Advances to the next accept-key preset (for live System Tray cycling).
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Right => Self::CtrlSpace,
            Self::CtrlSpace => Self::Tab,
            Self::Tab => Self::TabOrRight,
            Self::TabOrRight | Self::Custom(_) => Self::Right,
        }
    }
}

/// The key that opens the list of alternatives and goes up in it. While the list is open the arrows
/// work too, whichever key opened it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ListOpenKey {
    /// Unmodified `↑`.
    #[default]
    Up,
    /// Any key that could also accept a suggestion.
    Other(AcceptKey),
}

impl ListOpenKey {
    const UP: u32 = u32::MAX;

    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Up => Self::UP,
            Self::Other(key) => key.code(),
        }
    }

    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        if code == Self::UP { Self::Up } else { Self::Other(AcceptKey::from_code(code)) }
    }

    #[must_use]
    pub fn id(self) -> String {
        match self {
            Self::Up => "up".into(),
            Self::Other(key) => key.id(),
        }
    }

    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "up" => Some(Self::Up),
            // Two keys at once are only offered for accepting.
            "tab-or-right" => None,
            _ => AcceptKey::from_id(id).map(Self::Other),
        }
    }

    #[must_use]
    pub fn badge_label(self) -> String {
        match self {
            Self::Up => "↑".into(),
            Self::Other(key) => key.badge_label(),
        }
    }

    /// Whether `accept` is or includes the same key, so that one of the two would never work.
    #[must_use]
    pub fn clashes_with(self, accept: AcceptKey) -> bool {
        match self {
            Self::Up => false,
            Self::Other(key) => {
                key == accept
                    || (accept == AcceptKey::TabOrRight
                        && matches!(key, AcceptKey::Tab | AcceptKey::Right))
            }
        }
    }

    fn matches(self, vk_code: u32, modifiers: &ModifierState) -> bool {
        match self {
            Self::Up => vk_code == u32::from(VK_UP) && modifiers.to_modifiers() == Modifiers::default(),
            Self::Other(key) => should_swallow_accept(vk_code, true, modifiers, true, key),
        }
    }
}

/// Pure decision predicate for swallowing the configured accept shortcut inside `WH_KEYBOARD_LL`.
#[inline]
pub fn should_swallow_accept(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    swallow_ready: bool,
    accept_key: AcceptKey,
) -> bool {
    if !swallow_ready || !is_key_down {
        return false;
    }
    let mods = modifiers.to_modifiers();
    let unmodified = !mods.shift && !mods.ctrl && !mods.alt && !mods.alt_gr && !mods.win;

    match accept_key {
        AcceptKey::Right => unmodified && vk_code == u32::from(VK_RIGHT),
        AcceptKey::Tab => unmodified && vk_code == u32::from(VK_TAB),
        AcceptKey::TabOrRight => {
            unmodified && (vk_code == u32::from(VK_TAB) || vk_code == u32::from(VK_RIGHT))
        }
        AcceptKey::CtrlSpace => {
            vk_code == u32::from(VK_SPACE)
                && mods.ctrl
                && !mods.shift
                && !mods.alt
                && !mods.alt_gr
                && !mods.win
        }
        AcceptKey::Custom(k) => {
            vk_code == u32::from(k.vk)
                && mods.ctrl == k.ctrl
                && mods.shift == k.shift
                && !mods.alt
                && !mods.alt_gr
                && !mods.win
        }
    }
}

/// A key that belongs to the list of alternatives instead of the application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListKey {
    Up = 1,
    Down = 2,
    Escape = 4,
}

impl ListKey {
    /// The key for a Windows virtual-key number.
    #[must_use]
    pub const fn from_vk(vk_code: u32) -> Option<Self> {
        match vk_code {
            v if v == VK_UP as u32 => Some(Self::Up),
            v if v == VK_DOWN as u32 => Some(Self::Down),
            v if v == VK_ESCAPE as u32 => Some(Self::Escape),
            _ => None,
        }
    }
}

/// The list key to swallow for this key press, given the shared `LIST_KEYS_*` state.
#[inline]
pub fn list_key(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    state: u8,
    open_key: ListOpenKey,
) -> Option<ListKey> {
    if !is_key_down || !matches!(state, LIST_KEYS_READY | LIST_KEYS_OPEN) {
        return None;
    }
    if open_key.matches(vk_code, modifiers) {
        return Some(ListKey::Up);
    }
    if state != LIST_KEYS_OPEN || modifiers.to_modifiers() != Modifiers::default() {
        return None;
    }
    ListKey::from_vk(vk_code)
}

/// Whether to swallow this key-up because its key-down was swallowed. `swallowed` holds one bit per
/// [`ListKey`], since two of them can be held at once.
#[inline]
pub fn consume_swallowed_list_keyup(swallowed: &AtomicU8, vk_code: u32) -> bool {
    ListKey::from_vk(vk_code)
        .is_some_and(|k| swallowed.fetch_and(!(k as u8), Ordering::AcqRel) & k as u8 != 0)
}

/// Backward-compatible wrapper checking whether unmodified `VK_TAB` should be swallowed.
#[inline]
pub fn should_swallow_tab(
    vk_code: u32,
    is_key_down: bool,
    modifiers: &ModifierState,
    tab_swallow_ready: bool,
) -> bool {
    should_swallow_accept(
        vk_code,
        is_key_down,
        modifiers,
        tab_swallow_ready,
        AcceptKey::Tab,
    )
}

/// Checks if a `WM_KEYUP` / `WM_SYSKEYUP` matches a previously swallowed accept key's `vkCode`.
///
/// When it matches, atomically clears `swallowed_accept_vk` back to `0` and returns `true` so
/// `low_level_keyboard_proc` swallows the matching keyup and prevents orphan `WM_KEYUP` leaks.
#[inline]
pub fn consume_swallowed_accept_keyup(
    swallowed_accept_vk: &AtomicU32,
    vk_code: u32,
    is_key_up: bool,
) -> bool {
    if !is_key_up || vk_code == 0 {
        return false;
    }
    swallowed_accept_vk
        .compare_exchange(vk_code, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

/// Splits decoded UTF-8 text into [`EditAction::InsertText`] and [`EditAction::WordBoundary`]
/// actions so word-internal Turkish characters & apostrophes stay contiguous while punctuation
/// and whitespace emit explicit word boundaries.
pub fn emit_decoded_text_actions(
    text: &str,
    timestamp_ms: u64,
    out: &mut std::collections::VecDeque<EditAction>,
) {
    let mut word_chunk = String::new();
    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_alphanumeric() || is_apostrophe(ch) {
            word_chunk.push(ch);
        } else {
            if !word_chunk.is_empty() {
                out.push_back(EditAction::InsertText {
                    text: std::mem::take(&mut word_chunk),
                    timestamp_ms,
                });
            }
            out.push_back(EditAction::WordBoundary { ch, timestamp_ms });
        }
    }
    if !word_chunk.is_empty() {
        out.push_back(EditAction::InsertText {
            text: word_chunk,
            timestamp_ms,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LIST_KEYS_OFF;

    #[test]
    fn tab_swallow_triggers_only_when_armed_and_unmodified() {
        let no_mods = ModifierState::default();
        let shift_mod = ModifierState {
            lshift: true,
            ..Default::default()
        };
        let alt_mod = ModifierState {
            lalt: true,
            ..Default::default()
        };
        let ctrl_mod = ModifierState {
            lctrl: true,
            ..Default::default()
        };

        let tab_vk = u32::from(VK_TAB);

        // Armed + unmodified Tab keydown -> swallow
        assert!(should_swallow_tab(tab_vk, true, &no_mods, true));
        // Not armed -> do not swallow
        assert!(!should_swallow_tab(tab_vk, true, &no_mods, false));
        // Key up -> do not swallow
        assert!(!should_swallow_tab(tab_vk, false, &no_mods, true));
        // Shift+Tab, Alt+Tab, Ctrl+Tab -> do not swallow
        assert!(!should_swallow_tab(tab_vk, true, &shift_mod, true));
        assert!(!should_swallow_tab(tab_vk, true, &alt_mod, true));
        assert!(!should_swallow_tab(tab_vk, true, &ctrl_mod, true));
        // Non-Tab key -> do not swallow
        assert!(!should_swallow_tab(0x41, true, &no_mods, true));
    }

    #[test]
    fn list_keys_are_taken_only_while_there_is_a_list_to_use_them_on() {
        let none = ModifierState::default();
        let (up, down, esc) = (u32::from(VK_UP), u32::from(VK_DOWN), u32::from(VK_ESCAPE));
        for vk in [up, down, esc] {
            assert_eq!(list_key(vk, true, &none, LIST_KEYS_OFF, ListOpenKey::Up), None);
        }
        assert_eq!(list_key(up, true, &none, LIST_KEYS_READY, ListOpenKey::Up), Some(ListKey::Up));
        assert_eq!(list_key(down, true, &none, LIST_KEYS_READY, ListOpenKey::Up), None);
        assert_eq!(list_key(esc, true, &none, LIST_KEYS_READY, ListOpenKey::Up), None);
        assert_eq!(list_key(down, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), Some(ListKey::Down));
        assert_eq!(list_key(esc, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), Some(ListKey::Escape));
        assert_eq!(list_key(0x41, true, &none, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        assert_eq!(list_key(up, false, &none, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        for modified in [
            ModifierState { lshift: true, ..none },
            ModifierState { lctrl: true, ..none },
            ModifierState { lalt: true, ..none },
            ModifierState { lwin: true, ..none },
        ] {
            assert_eq!(list_key(up, true, &modified, LIST_KEYS_OPEN, ListOpenKey::Up), None);
        }
    }

    #[test]
    fn another_key_can_open_the_list_and_then_the_arrow_stays_with_the_application() {
        let f8 = ListOpenKey::from_id("119").unwrap();
        let ctrl_down = ListOpenKey::from_id("ctrl+75").unwrap();
        let none = ModifierState::default();
        let ctrl = ModifierState { lctrl: true, ..none };
        let (up, down) = (u32::from(VK_UP), u32::from(VK_DOWN));
        assert_eq!(list_key(0x77, true, &none, LIST_KEYS_READY, f8), Some(ListKey::Up));
        assert_eq!(list_key(0x77, true, &none, LIST_KEYS_OFF, f8), None);
        assert_eq!(list_key(up, true, &none, LIST_KEYS_READY, f8), None);
        assert_eq!(list_key(up, true, &none, LIST_KEYS_OPEN, f8), Some(ListKey::Up));
        assert_eq!(list_key(down, true, &none, LIST_KEYS_OPEN, f8), Some(ListKey::Down));
        assert_eq!(list_key(75, true, &ctrl, LIST_KEYS_READY, ctrl_down), Some(ListKey::Up));
        assert_eq!(list_key(75, true, &none, LIST_KEYS_READY, ctrl_down), None);

        for key in [ListOpenKey::Up, f8, ctrl_down] {
            assert_eq!(ListOpenKey::from_code(key.code()), key);
            assert_eq!(ListOpenKey::from_id(&key.id()), Some(key));
        }
        assert_eq!((ListOpenKey::Up.badge_label(), f8.badge_label()), ("↑".into(), "F8".into()));
        assert_eq!(ListOpenKey::from_id("tab-or-right"), None);
        let tab = ListOpenKey::from_id("tab").unwrap();
        assert!(tab.clashes_with(AcceptKey::Tab) && tab.clashes_with(AcceptKey::TabOrRight));
        assert!(!tab.clashes_with(AcceptKey::Right) && !ListOpenKey::Up.clashes_with(AcceptKey::Right));
    }

    #[test]
    fn only_the_key_up_of_a_swallowed_list_key_is_swallowed() {
        let (up, down) = (u32::from(VK_UP), u32::from(VK_DOWN));
        let held = AtomicU8::new(ListKey::Up as u8 | ListKey::Down as u8);
        assert!(consume_swallowed_list_keyup(&held, up));
        assert!(!consume_swallowed_list_keyup(&held, up));
        assert!(!consume_swallowed_list_keyup(&held, 0x41));
        assert!(consume_swallowed_list_keyup(&held, down));
    }

    #[test]
    fn monotonic_now_ms_is_monotonic_and_advances() {
        let t0 = monotonic_now_ms();
        std::thread::sleep(std::time::Duration::from_millis(25));
        let t1 = monotonic_now_ms();
        let t2 = monotonic_now_ms();

        assert!(t1 > t0, "expected monotonic_now_ms to advance: t0={t0}, t1={t1}");
        assert!(t2 >= t1, "expected monotonic_now_ms never to move backwards: t1={t1}, t2={t2}");
    }

    #[test]
    fn accept_key_enum_roundtrip_labels_and_cycling() {
        assert_eq!(AcceptKey::default(), AcceptKey::Right);
        assert_eq!(AcceptKey::from_code(0), AcceptKey::Right);
        assert_eq!(AcceptKey::from_code(1), AcceptKey::CtrlSpace);
        assert_eq!(AcceptKey::from_code(2), AcceptKey::Tab);
        assert_eq!(AcceptKey::from_code(3), AcceptKey::TabOrRight);
        assert_eq!(AcceptKey::from_code(99), AcceptKey::Right);

        assert_eq!(AcceptKey::Right.badge_label(), "→");
        assert_eq!(AcceptKey::CtrlSpace.badge_label(), format!("{}Boşluk", NAMES.0));
        assert_eq!(AcceptKey::Tab.badge_label(), "Tab ⇥");
        assert_eq!(AcceptKey::TabOrRight.badge_label(), "Tab / →");

        assert_eq!(AcceptKey::Right.display_name_tr(), "Sağ Ok (→)");
        assert_eq!(AcceptKey::CtrlSpace.display_name_tr(), format!("{}Boşluk", NAMES.0));
        assert_eq!(AcceptKey::Tab.display_name_tr(), "Tab");
        assert_eq!(AcceptKey::TabOrRight.display_name_tr(), "Tab veya →");

        assert_eq!(AcceptKey::Right.next(), AcceptKey::CtrlSpace);
        assert_eq!(AcceptKey::CtrlSpace.next(), AcceptKey::Tab);
        assert_eq!(AcceptKey::Tab.next(), AcceptKey::TabOrRight);
        assert_eq!(AcceptKey::TabOrRight.next(), AcceptKey::Right);
    }

    #[test]
    fn a_chosen_key_is_checked_named_and_matched_exactly() {
        let ctrl_b = AcceptKey::custom(b'B', true, false).unwrap();
        let shift_enter = AcceptKey::custom(VK_RETURN as u8, false, true).unwrap();
        let f8 = AcceptKey::custom(0x77, false, false).unwrap();
        let labels = [
            (ctrl_b, format!("{}B", NAMES.0)),
            (shift_enter, format!("{}{}", NAMES.1, NAMES.2)),
            (f8, "F8".to_string()),
        ];
        for (key, label) in labels {
            assert_eq!(key.badge_label(), label);
            assert_eq!(AcceptKey::from_code(key.code()), key);
            assert_eq!(AcceptKey::from_id(&key.id()), Some(key));
            assert_eq!(key.next(), AcceptKey::Right);
        }
        // The presets keep their names whichever way they are chosen.
        assert_eq!(AcceptKey::from_id("39"), Some(AcceptKey::Right));
        assert_eq!(AcceptKey::from_id("ctrl+32"), Some(AcceptKey::CtrlSpace));
        // Keys needed for typing, editing, the list of alternatives, or two modifiers.
        for id in ["66", "13", "32", "8", "27", "38", "40", "shift+66", "ctrl+86", "ctrl+shift+66", "x", ""] {
            assert_eq!(AcceptKey::from_id(id), None, "{id}");
        }

        let none = ModifierState::default();
        let ctrl = ModifierState { rctrl: true, ..none };
        let ctrl_shift = ModifierState { lshift: true, ..ctrl };
        let b = u32::from(b'B');
        assert!(should_swallow_accept(b, true, &ctrl, true, ctrl_b));
        assert!(!should_swallow_accept(b, true, &ctrl, false, ctrl_b));
        assert!(!should_swallow_accept(b, true, &none, true, ctrl_b));
        assert!(!should_swallow_accept(b, true, &ctrl_shift, true, ctrl_b));
    }

    #[test]
    fn should_swallow_accept_covers_all_four_modes_and_modifiers() {
        let no_mods = ModifierState::default();
        let shift = ModifierState {
            lshift: true,
            ..Default::default()
        };
        let lctrl = ModifierState {
            lctrl: true,
            ..Default::default()
        };
        let rctrl = ModifierState {
            rctrl: true,
            ..Default::default()
        };
        let ctrl_shift = ModifierState {
            lctrl: true,
            lshift: true,
            ..Default::default()
        };
        let ctrl_alt = ModifierState {
            lctrl: true,
            lalt: true,
            ..Default::default()
        };
        let alt_gr = ModifierState {
            lctrl: true,
            ralt: true,
            ..Default::default()
        };
        let ctrl_win = ModifierState {
            lctrl: true,
            lwin: true,
            ..Default::default()
        };

        let right_vk = u32::from(VK_RIGHT);
        let tab_vk = u32::from(VK_TAB);
        let space_vk = u32::from(VK_SPACE);

        // Mode: Right
        assert!(should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, false, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, false, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &shift, true, AcceptKey::Right));
        assert!(!should_swallow_accept(right_vk, true, &lctrl, true, AcceptKey::Right));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::Right));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::Right));

        // Mode: CtrlSpace
        assert!(should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::CtrlSpace));
        assert!(should_swallow_accept(space_vk, true, &rctrl, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, false, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, false, &lctrl, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &no_mods, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_shift, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_alt, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &alt_gr, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(space_vk, true, &ctrl_win, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::CtrlSpace));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::CtrlSpace));

        // Mode: Tab
        assert!(should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::Tab));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, false, AcceptKey::Tab));
        assert!(!should_swallow_accept(tab_vk, true, &shift, true, AcceptKey::Tab));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::Tab));

        // Mode: TabOrRight
        assert!(should_swallow_accept(tab_vk, true, &no_mods, true, AcceptKey::TabOrRight));
        assert!(should_swallow_accept(right_vk, true, &no_mods, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(tab_vk, true, &no_mods, false, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(right_vk, true, &no_mods, false, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(tab_vk, true, &shift, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(right_vk, true, &lctrl, true, AcceptKey::TabOrRight));
        assert!(!should_swallow_accept(space_vk, true, &lctrl, true, AcceptKey::TabOrRight));
    }

    #[test]
    fn swallowed_accept_vk_swallows_matching_keyup_once_and_clears() {
        let tracker = AtomicU32::new(0);
        let right_vk = u32::from(VK_RIGHT);
        let tab_vk = u32::from(VK_TAB);

        // Nothing swallowed yet -> never swallows keyup.
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, true));

        // Record swallowed VK_RIGHT keydown.
        tracker.store(right_vk, Ordering::Release);

        // Keydown or different keyup must NOT clear or swallow.
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, false));
        assert!(!consume_swallowed_accept_keyup(&tracker, tab_vk, true));
        assert_eq!(tracker.load(Ordering::Acquire), right_vk);

        // Matching VK_RIGHT keyup is swallowed and atomically cleared.
        assert!(consume_swallowed_accept_keyup(&tracker, right_vk, true));
        assert_eq!(tracker.load(Ordering::Acquire), 0);

        // Subsequent VK_RIGHT keyup passes through normally (not swallowed twice).
        assert!(!consume_swallowed_accept_keyup(&tracker, right_vk, true));
    }
}
