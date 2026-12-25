//! Fast (<0.1ms) process denylist, focus gate, Chromium/Electron
//! identification, sensitive window title detection, and [`AppCategory`] classification.

use crate::tr_unicode::{ascii_fold_tr, tr_to_lowercase};
use crate::types::{AppCategory, FocusState};

/// Lowercase ASCII executable basenames that are strictly denylisted BEFORE touching COM/UIA.
///
/// Covers IDEs, terminals, password managers, spreadsheets, remote desktop clients, and
/// common game/anti-cheat executables.
const DENYLISTED_PROCESSES: &[&str] = &[
    // TR Flow's own window completes text by itself.
    "trflow.exe",
    // IDEs & code editors
    "code.exe",
    "code - insiders.exe",
    "devenv.exe",
    "idea64.exe",
    "idea.exe",
    "cursor.exe",
    "rustrover64.exe",
    "clion64.exe",
    "pycharm64.exe",
    "webstorm64.exe",
    "goland64.exe",
    "rider64.exe",
    "phpstorm64.exe",
    "datagrip64.exe",
    "studio64.exe",
    "zed.exe",
    "sublime_text.exe",
    "nvim.exe",
    "nvim-qt.exe",
    "gvim.exe",
    // Terminals & shells
    "windowsterminal.exe",
    "wt.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "wezterm-gui.exe",
    "wezterm.exe",
    "alacritty.exe",
    "mintty.exe",
    "conemu64.exe",
    "conemu.exe",
    "hyper.exe",
    "tabby.exe",
    "putty.exe",
    "kitty.exe",
    // Password managers & authenticators
    "1password.exe",
    "bitwarden.exe",
    "keepass.exe",
    "keepassxc.exe",
    "lastpass.exe",
    "dashlane.exe",
    "enpass.exe",
    "roboform.exe",
    "authy desktop.exe",
    // Spreadsheets
    "excel.exe",
    "scalc.exe",
    // Remote desktop & VM consoles
    "mstsc.exe",
    "msrdc.exe",
    "anydesk.exe",
    "teamviewer.exe",
    "parsec.exe",
    "vmware.exe",
    "virtualboxvm.exe",
    // Common games, game launchers & anti-cheat overlays
    "valorant.exe",
    "valorant-win64-shipping.exe",
    "league of legends.exe",
    "leagueclientux.exe",
    "cs2.exe",
    "csgo.exe",
    "dota2.exe",
    "fortniteclient-win64-shipping.exe",
    "r5apex.exe",
    "overwatch.exe",
    "pubg.exe",
    "tslgame.exe",
    "gta5.exe",
    "javaw.exe",
    "minecraft.windows.exe",
    "easyanticheat.exe",
    "easyanticheat_eos.exe",
    "beservice.exe",
    "vgc.exe",
    "vgtray.exe",
    "faceitclient.exe",
    "faceitservice.exe",
    // macOS programs, by bundle identifier. TR Flow itself first.
    "dev.trflow.trflow",
    "trflow",
    "com.microsoft.vscode",
    "com.microsoft.vscodeinsiders",
    "com.vscodium",
    "com.todesktop.230313mzl4w4u92",
    "dev.zed.zed",
    "com.apple.dt.xcode",
    "com.sublimetext.4",
    "com.jetbrains.intellij",
    "com.jetbrains.intellij.ce",
    "com.jetbrains.pycharm",
    "com.jetbrains.pycharm.ce",
    "com.jetbrains.webstorm",
    "com.jetbrains.goland",
    "com.jetbrains.rider",
    "com.jetbrains.phpstorm",
    "com.jetbrains.clion",
    "com.jetbrains.rustrover",
    "com.jetbrains.datagrip",
    "com.google.android.studio",
    "com.apple.terminal",
    "com.googlecode.iterm2",
    "com.mitchellh.ghostty",
    "com.github.wez.wezterm",
    "org.alacritty",
    "net.kovidgoyal.kitty",
    "co.zeit.hyper",
    "dev.warp.warp-stable",
    "org.tabby",
    "com.apple.passwords",
    "com.apple.keychainaccess",
    "com.apple.securityagent",
    "com.apple.loginwindow",
    "com.1password.1password",
    "com.agilebits.onepassword7",
    "com.bitwarden.desktop",
    "org.keepassxc.keepassxc",
    "com.dashlane.dashlanephonefinal",
    "com.lastpass.lastpass",
    "in.sinew.enpass-desktop",
    "com.microsoft.excel",
    "com.apple.iwork.numbers",
    "com.apple.numbers",
    "com.apple.spotlight",
    "com.raycast.macos",
    "com.runningwithcrayons.alfred",
    "com.apple.screensharing",
    "com.microsoft.rdc.macos",
    "com.philandro.anydesk",
    "com.teamviewer.teamviewer",
    "com.parallels.desktop.console",
    "com.vmware.fusion",
    "com.utmapp.utm",
    "com.valvesoftware.steam",
];

/// Lowercase ASCII executable basenames known to be Chromium or Electron shells.
const CHROMIUM_OR_ELECTRON_PROCESSES: &[&str] = &[
    "chrome.exe",
    "msedge.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "chromium.exe",
    "arc.exe",
    "discord.exe",
    "slack.exe",
    "teams.exe",
    "ms-teams.exe",
    "notion.exe",
    "obsidian.exe",
    "whatsapp.exe",
    "whatsapp.root.exe",
    "figma.exe",
    "linear.exe",
    "spotify.exe",
    "postman.exe",
    "signal.exe",
    "element.exe",
    "electron.exe",
    "com.google.chrome",
    "com.google.chrome.beta",
    "com.google.chrome.canary",
    "com.microsoft.edgemac",
    "com.brave.browser",
    "com.operasoftware.opera",
    "com.vivaldi.vivaldi",
    "org.chromium.chromium",
    "company.thebrowser.browser",
    "company.thebrowser.dia",
    "com.hnc.discord",
    "com.tinyspeck.slackmacgap",
    "com.microsoft.teams2",
    "notion.id",
    "md.obsidian",
    "com.figma.desktop",
    "com.linear",
    "com.spotify.client",
    "com.postmanlabs.mac",
    "org.whispersystems.signal-desktop",
    "im.riot.app",
];

/// Extracts the normalized ASCII lowercase executable basename from a full path or filename.
///
/// Uses ASCII-only folding so English executable names containing `'I'` (e.g. `IDEA64.EXE`)
/// normalize to `"idea64.exe"` cleanly without locale issues.
#[inline]
pub fn normalize_process_basename(process_name: &str) -> String {
    let trimmed = process_name.trim();
    let basename = trimmed
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(trimmed);
    basename.to_ascii_lowercase()
}

/// Returns `true` if `process_name` (full path or executable basename) is on the strict
/// pre-UIA denylist (IDEs, terminals, password managers, spreadsheets, remote desktop, games).
pub fn is_process_denylisted(process_name: &str) -> bool {
    if process_name.trim().is_empty() {
        return false;
    }
    let name = normalize_process_basename(process_name);
    DENYLISTED_PROCESSES.contains(&name.as_str())
}

/// Returns `true` if `process_name` corresponds to a Chromium-based browser or Electron app.
pub fn is_chromium_or_electron(process_name: &str) -> bool {
    if process_name.trim().is_empty() {
        return false;
    }
    let name = normalize_process_basename(process_name);
    CHROMIUM_OR_ELECTRON_PROCESSES.contains(&name.as_str())
}

/// Returns `true` if the window title indicates an incognito/private browser session,
/// password entry screen, login prompt, or OTP/2FA verification dialog.
///
/// Uses [`core_types::tr_to_lowercase`] and [`core_types::ascii_fold_tr`] so Turkish
/// dotted/dotless `I`/`İ` and accented keywords (`Gizli`, `Şifre`) are matched accurately.
pub fn is_sensitive_window_title(window_title: &str) -> bool {
    if window_title.trim().is_empty() {
        return false;
    }
    let tr_lower = tr_to_lowercase(window_title);
    let folded = ascii_fold_tr(&tr_lower);

    // Direct Turkish-sensitive patterns
    if tr_lower.contains("şifre")
        || tr_lower.contains("gizli")
        || tr_lower.contains("parola")
        || tr_lower.contains("doğrulama kodu")
        || tr_lower.contains("tek kullanımlık")
    {
        return true;
    }

    // ASCII-folded patterns covering English & Turkish variants
    if folded.contains("incognito")
        || folded.contains("inprivate")
        || folded.contains("private browsing")
        || folded.contains("gizli")
        || folded.contains("sifre")
        || folded.contains("password")
        || folded.contains("passphrase")
        || folded.contains("sign in")
        || folded.contains("log in")
        || folded.contains("login")
        || folded.contains("two-factor")
        || folded.contains("2fa")
        || folded.contains("authenticator")
    {
        return true;
    }

    // Word-bounded "otp" check so words like "otopark" or "prototype" don't false-positive.
    contains_word_token(&folded, "otp")
}

/// Classifies the active application into an [`AppCategory`] using both process basename
/// and window title (so web apps running inside browsers are classified accurately).
pub fn classify_app_category(process_name: &str, window_title: &str) -> AppCategory {
    let proc = normalize_process_basename(process_name);
    let tr_title = tr_to_lowercase(window_title);
    let folded_title = ascii_fold_tr(&tr_title);

    // 1. Native app process checks first (highest confidence)
    match proc.as_str() {
        "whatsapp.exe"
        | "whatsapp.root.exe"
        | "discord.exe"
        | "telegram.exe"
        | "slack.exe"
        | "signal.exe"
        | "teams.exe"
        | "ms-teams.exe"
        | "net.whatsapp.whatsapp"
        | "com.hnc.discord"
        | "ru.keepcoder.telegram"
        | "org.telegram.desktop"
        | "com.tinyspeck.slackmacgap"
        | "org.whispersystems.signal-desktop"
        | "com.microsoft.teams2"
        | "com.apple.mobilesms" => return AppCategory::Chat,
        "outlook.exe" | "olk.exe" | "thunderbird.exe" | "hxmail.exe" | "com.apple.mail"
        | "com.microsoft.outlook" | "org.mozilla.thunderbird" | "com.readdle.smartemail-mac" => {
            return AppCategory::Email;
        }
        "winword.exe" | "notion.exe" | "obsidian.exe" | "swriter.exe" | "onenote.exe"
        | "com.microsoft.word" | "com.apple.iwork.pages" | "com.apple.pages" | "com.apple.notes"
        | "com.microsoft.onenote.mac" | "notion.id" | "md.obsidian" => {
            return AppCategory::Docs;
        }
        "linear.exe" | "com.linear" => return AppCategory::Tech,
        _ => {}
    }

    // 2. Window-title heuristics (for web apps inside browsers and multi-purpose shells)
    if folded_title.contains("whatsapp")
        || folded_title.contains("discord")
        || folded_title.contains("telegram")
        || folded_title.contains("slack")
    {
        return AppCategory::Chat;
    }

    if folded_title.contains("outlook")
        || folded_title.contains("thunderbird")
        || folded_title.contains("gmail")
        || folded_title.contains("proton mail")
        || folded_title.contains("yandex mail")
    {
        return AppCategory::Email;
    }

    if folded_title.contains("github")
        || folded_title.contains("gitlab")
        || folded_title.contains("jira")
        || folded_title.contains("linear")
        || folded_title.contains("stack overflow")
        || folded_title.contains("stackoverflow")
    {
        return AppCategory::Tech;
    }

    if folded_title.contains("google docs")
        || folded_title.contains("google dokuman")
        || folded_title.contains("notion")
        || folded_title.contains("microsoft word")
        || contains_word_token(&folded_title, "word")
    {
        return AppCategory::Docs;
    }

    AppCategory::General
}

/// Returns `true` if `needle` appears in `haystack` delimited by non-alphanumeric boundaries.
fn contains_word_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(needle) {
        let idx = start + rel_idx;
        let end = idx + needle.len();
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Pure probe snapshot collected by Stage 1 + Stage 2, fed into [`evaluate_focus_gate`].
///
/// Extracted as a plain struct so all fail-closed password, readonly, incognito, denylist,
/// menu, and fullscreen gating rules can be unit-tested deterministically.
#[derive(Debug, Clone, Default)]
pub struct UiaFocusProbe {
    pub hwnd: isize,
    pub process_name: String,
    pub window_title: String,
    pub is_menu_open: bool,
    pub is_fullscreen_game: bool,
    pub has_es_password_style: bool,
    /// `None` when UIA has not yet verified the focused element (fail-closed!).
    pub uia_verified: Option<UiaElementInfo>,
}

/// Verified UIA element attributes returned by Stage 2 inspection.
#[derive(Debug, Clone, Copy, Default)]
pub struct UiaElementInfo {
    pub is_password_property: bool,
    pub is_enabled: bool,
    pub is_editable_control: bool,
    pub is_read_only: bool,
}

/// Evaluates the strict 2-stage fail-closed focus gate from a [`UiaFocusProbe`].
///
/// Guarantees:
/// - `focus_verified` is `false` whenever `uia_verified` is `None`, the process is denylisted,
///   a fullscreen game is active, the window title is incognito/login/OTP, `ES_PASSWORD` is
///   set, `UIA_IsPasswordPropertyId` is `true`, the control is disabled, or `IsReadOnly` is `true`.
pub fn evaluate_focus_gate(probe: &UiaFocusProbe) -> FocusState {
    let app_category = classify_app_category(&probe.process_name, &probe.window_title);
    let is_denylisted = is_process_denylisted(&probe.process_name);
    let sensitive_title = is_sensitive_window_title(&probe.window_title);

    let mut is_password = probe.has_es_password_style || sensitive_title;
    let mut is_editable = false;
    let mut focus_verified = false;

    if probe.hwnd != 0 && !is_denylisted && !probe.is_fullscreen_game && !is_password {
        if let Some(el) = probe.uia_verified {
            if el.is_password_property {
                is_password = true;
            } else if el.is_enabled && el.is_editable_control && !el.is_read_only {
                is_editable = true;
                focus_verified = true;
            }
        }
    }

    FocusState {
        hwnd: probe.hwnd,
        process_name: probe.process_name.clone(),
        window_title: probe.window_title.clone(),
        app_category,
        focus_verified,
        is_password,
        is_editable,
        is_menu_open: probe.is_menu_open,
        is_denylisted,
        is_fullscreen_game: probe.is_fullscreen_game,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denylist_blocks_ides_terminals_passwords_spreadsheets_rdp_games() {
        // IDEs (including uppercase I in IDEA64.EXE)
        assert!(is_process_denylisted("code.exe"));
        assert!(is_process_denylisted(r"C:\Program Files\JetBrains\IDEA64.EXE"));
        assert!(is_process_denylisted("devenv.exe"));
        assert!(is_process_denylisted("Cursor.exe"));
        assert!(is_process_denylisted("rustrover64.exe"));

        // Terminals
        assert!(is_process_denylisted("WindowsTerminal.exe"));
        assert!(is_process_denylisted("cmd.exe"));
        assert!(is_process_denylisted("powershell.exe"));
        assert!(is_process_denylisted("pwsh.exe"));
        assert!(is_process_denylisted("wezterm-gui.exe"));

        // Password managers
        assert!(is_process_denylisted("1Password.exe"));
        assert!(is_process_denylisted("Bitwarden.exe"));
        assert!(is_process_denylisted("KeePass.exe"));
        assert!(is_process_denylisted("KeePassXC.exe"));

        // Spreadsheets & RDP & Games
        assert!(is_process_denylisted("EXCEL.EXE"));
        assert!(is_process_denylisted("mstsc.exe"));
        assert!(is_process_denylisted("VALORANT-Win64-Shipping.exe"));
        assert!(is_process_denylisted("EasyAntiCheat.exe"));

        // Allowed normal apps
        assert!(!is_process_denylisted("notepad.exe"));
        assert!(!is_process_denylisted("chrome.exe"));
        assert!(!is_process_denylisted("WINWORD.EXE"));
        assert!(!is_process_denylisted("WhatsApp.exe"));
        assert!(!is_process_denylisted(""));

        // macOS reports bundle identifiers, in whatever case the program was built with.
        for id in ["com.microsoft.VSCode", "com.apple.Terminal", "com.apple.Passwords", "dev.trflow.TRFlow"] {
            assert!(is_process_denylisted(id), "{id}");
        }
        for id in ["com.apple.TextEdit", "com.google.Chrome", "net.whatsapp.WhatsApp", "com.apple.Notes"] {
            assert!(!is_process_denylisted(id), "{id}");
        }
        assert!(is_chromium_or_electron("com.tinyspeck.slackmacgap"));
        assert_eq!(classify_app_category("net.whatsapp.WhatsApp", ""), AppCategory::Chat);
        assert_eq!(classify_app_category("com.apple.mail", ""), AppCategory::Email);
        assert_eq!(classify_app_category("com.apple.Pages", ""), AppCategory::Docs);
    }

    #[test]
    fn app_category_classification_covers_native_and_web_apps() {
        // Chat
        assert_eq!(
            classify_app_category("WhatsApp.exe", "WhatsApp"),
            AppCategory::Chat
        );
        assert_eq!(
            classify_app_category("Discord.exe", "#genel - Discord"),
            AppCategory::Chat
        );
        assert_eq!(
            classify_app_category("Telegram.exe", "Telegram"),
            AppCategory::Chat
        );
        assert_eq!(
            classify_app_category("chrome.exe", "Slack | Mühendislik - Google Chrome"),
            AppCategory::Chat
        );

        // Email
        assert_eq!(
            classify_app_category("OUTLOOK.EXE", "Gelen Kutusu - Outlook"),
            AppCategory::Email
        );
        assert_eq!(
            classify_app_category("thunderbird.exe", "Mozilla Thunderbird"),
            AppCategory::Email
        );
        assert_eq!(
            classify_app_category("chrome.exe", "Gelen Kutusu (3) - Gmail - Google Chrome"),
            AppCategory::Email
        );

        // Docs
        assert_eq!(
            classify_app_category("WINWORD.EXE", "Rapor.docx - Word"),
            AppCategory::Docs
        );
        assert_eq!(
            classify_app_category("Notion.exe", "Yol Haritası"),
            AppCategory::Docs
        );
        assert_eq!(
            classify_app_category("msedge.exe", "Toplantı Notları - Google Docs"),
            AppCategory::Docs
        );

        // Tech
        assert_eq!(
            classify_app_category("chrome.exe", "Pull Request #42 · GitHub"),
            AppCategory::Tech
        );
        assert_eq!(
            classify_app_category("chrome.exe", "PROJ-123 - Jira"),
            AppCategory::Tech
        );
        assert_eq!(
            classify_app_category("chrome.exe", "Linear - Issues"),
            AppCategory::Tech
        );
        assert_eq!(
            classify_app_category("firefox.exe", "rust - Stack Overflow"),
            AppCategory::Tech
        );

        // General fallback
        assert_eq!(
            classify_app_category("notepad.exe", "notlar.txt - Not Defteri"),
            AppCategory::General
        );
        assert_eq!(
            classify_app_category("chrome.exe", "Vikipedi, özgür ansiklopedi"),
            AppCategory::General
        );
    }

    #[test]
    fn sensitive_window_title_detects_turkish_and_english_private_screens() {
        assert!(is_sensitive_window_title("Yeni Sekme - Google Chrome (Incognito)"));
        assert!(is_sensitive_window_title("InPrivate - Microsoft Edge"));
        assert!(is_sensitive_window_title("Yeni Gizli Sekme - Chrome"));
        assert!(is_sensitive_window_title("GİZLİ PENCERE"));
        assert!(is_sensitive_window_title("Şifre Değiştir - Banka"));
        assert!(is_sensitive_window_title("ŞİFRE GİRİŞİ"));
        assert!(is_sensitive_window_title("Enter Password"));
        assert!(is_sensitive_window_title("OTP Doğrulama"));
        assert!(is_sensitive_window_title("SMS OTP Kodu"));

        // Ensure ordinary Turkish words do not false-positive
        assert!(!is_sensitive_window_title("Otopark ücretleri - Not Defteri"));
        assert!(!is_sensitive_window_title("Prototype tasarımı - Notion"));
        assert!(!is_sensitive_window_title("İstanbul gezi notları - Word"));
    }

    #[test]
    fn chromium_and_electron_detection() {
        assert!(is_chromium_or_electron(r"C:\Program Files\Google\Chrome\Application\chrome.exe"));
        assert!(is_chromium_or_electron("msedge.exe"));
        assert!(is_chromium_or_electron("Discord.exe"));
        assert!(is_chromium_or_electron("Slack.exe"));
        assert!(is_chromium_or_electron("Notion.exe"));
        assert!(!is_chromium_or_electron("notepad.exe"));
        assert!(!is_chromium_or_electron("WINWORD.EXE"));
    }

    fn valid_probe() -> UiaFocusProbe {
        UiaFocusProbe {
            hwnd: 0x2002,
            process_name: "notepad.exe".into(),
            window_title: "notlar.txt - Not Defteri".into(),
            is_menu_open: false,
            is_fullscreen_game: false,
            has_es_password_style: false,
            uia_verified: Some(UiaElementInfo {
                is_password_property: false,
                is_enabled: true,
                is_editable_control: true,
                is_read_only: false,
            }),
        }
    }

    #[test]
    fn fail_closed_until_uia_verification_completes() {
        let mut probe = valid_probe();
        probe.uia_verified = None;

        let state = evaluate_focus_gate(&probe);
        assert!(!state.focus_verified);
        assert!(!state.can_suggest());
    }

    #[test]
    fn fail_closed_on_uia_password_and_es_password_and_readonly() {
        // Valid baseline passes
        let ok = evaluate_focus_gate(&valid_probe());
        assert!(ok.focus_verified);
        assert!(ok.can_suggest());

        // UIA IsPasswordPropertyId == true -> blocked
        let mut p = valid_probe();
        p.uia_verified.as_mut().unwrap().is_password_property = true;
        let state = evaluate_focus_gate(&p);
        assert!(state.is_password);
        assert!(!state.focus_verified);
        assert!(!state.can_suggest());

        // Win32 ES_PASSWORD style -> blocked
        let mut p = valid_probe();
        p.has_es_password_style = true;
        let state = evaluate_focus_gate(&p);
        assert!(state.is_password);
        assert!(!state.focus_verified);
        assert!(!state.can_suggest());

        // Read-only ValuePattern -> blocked
        let mut p = valid_probe();
        p.uia_verified.as_mut().unwrap().is_read_only = true;
        let state = evaluate_focus_gate(&p);
        assert!(!state.is_editable);
        assert!(!state.focus_verified);
        assert!(!state.can_suggest());

        // Non-editable control (e.g. button) -> blocked
        let mut p = valid_probe();
        p.uia_verified.as_mut().unwrap().is_editable_control = false;
        let state = evaluate_focus_gate(&p);
        assert!(!state.is_editable);
        assert!(!state.can_suggest());

        // Disabled control -> blocked
        let mut p = valid_probe();
        p.uia_verified.as_mut().unwrap().is_enabled = false;
        let state = evaluate_focus_gate(&p);
        assert!(!state.can_suggest());
    }

    #[test]
    fn fail_closed_on_sensitive_titles_denylist_menu_and_fullscreen() {
        // Turkish incognito / password / OTP titles
        for title in [
            "Yeni Gizli Sekme - Chrome",
            "InPrivate - Edge",
            "Şifre Girişi - Banka",
            "Enter Password",
            "OTP Doğrulama",
        ] {
            let mut p = valid_probe();
            p.window_title = title.into();
            let s = evaluate_focus_gate(&p);
            assert!(s.is_password, "title `{title}` must be gated as password");
            assert!(!s.can_suggest());
        }

        // Denylisted IDE / password manager
        let mut p = valid_probe();
        p.process_name = "1password.exe".into();
        let s = evaluate_focus_gate(&p);
        assert!(s.is_denylisted);
        assert!(!s.focus_verified);
        assert!(!s.can_suggest());

        // Menu open
        let mut p = valid_probe();
        p.is_menu_open = true;
        let s = evaluate_focus_gate(&p);
        assert!(s.is_menu_open);
        assert!(!s.can_suggest());

        // Fullscreen DirectX/Vulkan game
        let mut p = valid_probe();
        p.is_fullscreen_game = true;
        let s = evaluate_focus_gate(&p);
        assert!(s.is_fullscreen_game);
        assert!(!s.focus_verified);
        assert!(!s.can_suggest());
    }
}
