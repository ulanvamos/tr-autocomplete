//! Fast (<0.1ms) Win32 process denylist, fullscreen game detection, Chromium/Electron
//! identification, sensitive window title detection, and [`AppCategory`] classification.

use core_types::{ascii_fold_tr, tr_to_lowercase, AppCategory};
use windows::Win32::UI::Shell::{
    SHQueryUserNotificationState, QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN,
};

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
        | "ms-teams.exe" => return AppCategory::Chat,
        "outlook.exe" | "olk.exe" | "thunderbird.exe" | "hxmail.exe" => {
            return AppCategory::Email;
        }
        "winword.exe" | "notion.exe" | "obsidian.exe" | "swriter.exe" | "onenote.exe" => {
            return AppCategory::Docs;
        }
        "linear.exe" => return AppCategory::Tech,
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
}
