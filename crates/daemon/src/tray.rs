//! Windows System Tray (`Shell_NotifyIconW`), global `Ctrl+Alt+P` hotkey (`RegisterHotKey`),
//! context menu, and `PerMonitorV2` DPI awareness initialization.

use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use core_types::CoreError;
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use tracing::{debug, info, warn};

/// Commands emitted by the system tray context menu or global `Ctrl+Alt+P` hotkey.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayCommand {
    /// Open the Wispr Flow-style desktop management dashboard window.
    OpenDashboard,
    /// Pause or resume autocomplete (`Ctrl+Alt+P` or menu item).
    TogglePause,
    /// Show or hide the Wispr Flow floating bottom-center glass capsule.
    ToggleDock,
    /// Toggle Turkish ASCII -> diacritic deasciification.
    ToggleDeasciify,
    /// Toggle Phase-2 local AI (Kumru-2B) semantic suggestions (`Yapay Zeka (Kumru): Açık/Kapalı`).
    ToggleSemantic,
    /// Cycle the active suggestion accept shortcut (`→`, `Ctrl+Space`, `Tab`, `Tab / →`).
    CycleAcceptKey,
    /// Allow or silence suggestions in the program used last.
    ToggleLastApp,
    /// Display the active application & style profile status.
    ShowStatus,
    /// Reset the local user style profile.
    ResetProfile,
    /// Gracefully shut down the daemon.
    Exit,
}

/// Shared state synchronized between the daemon loop and the tray UI thread.
#[derive(Debug, Default)]
struct TraySharedState {
    paused: bool,
    dock_visible: bool,
    deasciify_enabled: bool,
    semantic_enabled: bool,
    semantic_backend_label: String,
    accept_key_label: String,
    /// Name of the program used last and whether suggestions are on there.
    last_app: Option<(String, bool)>,
    /// Title, text and whether it is a warning.
    pending_balloon: Option<(String, String, bool)>,
    pending_status_dialog: Option<String>,
}

/// Enables `PerMonitorV2` DPI awareness unconditionally at process startup.
///
/// Works identically on both MSVC (paired with embedded `app.manifest`) and GNU toolchains
/// without requiring external `rc.exe` / `windres`.
pub fn enable_per_monitor_v2_dpi_awareness() {
    #[cfg(windows)]
    {
        use windows::Win32::UI::HiDpi::{
            SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        // SAFETY: SetProcessDpiAwarenessContext is a thread-safe Win32 process setup call.
        let res = unsafe {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        };
        if let Err(err) = res {
            debug!(
                error = %err,
                "SetProcessDpiAwarenessContext returned error (may already be set by manifest)"
            );
        } else {
            info!("PerMonitorV2 DPI awareness enabled");
        }
    }
}

/// Encodes a Rust `&str` as a NUL-terminated UTF-16 `Vec<u16>`.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copies a Rust `&str` into a fixed-size UTF-16 buffer, guaranteeing NUL termination.
pub fn write_wide_fixed<const N: usize>(dst: &mut [u16; N], text: &str) {
    dst.fill(0);
    if N == 0 {
        return;
    }
    for (slot, unit) in dst.iter_mut().take(N - 1).zip(text.encode_utf16()) {
        *slot = unit;
    }
}

/// Active Windows system tray service running on a dedicated Win32 message-loop thread.
pub struct TrayService {
    #[cfg(windows)]
    hwnd_raw: isize,
    shared: Arc<Mutex<TraySharedState>>,
    join_handle: Option<JoinHandle<()>>,
}

#[cfg(windows)]
mod win_impl {
    use super::*;
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicBool, Ordering};

    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT,
    };
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIIF_WARNING, NIM_ADD,
        NIM_DELETE, NIM_MODIFY, NIN_BALLOONUSERCLICK, NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconFromResourceEx, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
        GetWindowLongPtrW, LoadIconW, MessageBoxW, PostMessageW, PostQuitMessage, RegisterClassW,
        SetForegroundWindow, SetWindowLongPtrW, TrackPopupMenu, TranslateMessage, CW_USEDEFAULT,
        GWLP_USERDATA, HICON, IDI_APPLICATION, LR_DEFAULTCOLOR, MB_ICONINFORMATION, MB_OK,
        MF_CHECKED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
        WINDOW_EX_STYLE, WINDOW_STYLE, WM_APP, WM_CLOSE,
        WM_COMMAND, WM_CONTEXTMENU, WM_DESTROY, WM_HOTKEY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_RBUTTONUP,
        WNDCLASSW,
    };

    const TRAY_ICON_UID: u32 = 1;
    const HOTKEY_TOGGLE_PAUSE: i32 = 1;

    const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
    pub(super) const WM_SYNC_STATE: u32 = WM_APP + 2;
    pub(super) const WM_SHOW_BALLOON: u32 = WM_APP + 3;
    pub(super) const WM_SHOW_STATUS_BOX: u32 = WM_APP + 4;

    const MENU_TOGGLE_PAUSE: usize = 1001;
    const MENU_TOGGLE_DEASCIIFY: usize = 1002;
    const MENU_CYCLE_ACCEPT_KEY: usize = 1003;
    const MENU_SHOW_STATUS: usize = 1004;
    const MENU_RESET_PROFILE: usize = 1005;
    const MENU_EXIT: usize = 1006;
    const MENU_TOGGLE_SEMANTIC: usize = 1007;
    const MENU_OPEN_DASHBOARD: usize = 1008;
    const MENU_TOGGLE_DOCK: usize = 1009;
    const MENU_TOGGLE_APP: usize = 1010;

    static CLASS_REGISTERED: AtomicBool = AtomicBool::new(false);

    /// Longer than the slowest double click Windows allows (0.9 s).
    const ONE_REQUEST_MS: u64 = 1_000;

    struct TrayWindowCtx {
        cmd_tx: Sender<TrayCommand>,
        shared: Arc<Mutex<TraySharedState>>,
        /// When the window was asked for last. Only the thread of this window uses it.
        window_asked_ms: Cell<Option<u64>>,
    }

    pub(super) fn spawn_win32_tray(
        initial_paused: bool,
        initial_deasciify: bool,
        initial_accept_key_label: &str,
    ) -> Result<(TrayService, Receiver<TrayCommand>), CoreError> {
        let (cmd_tx, cmd_rx) = unbounded();
        let (init_tx, init_rx) = bounded::<Result<isize, CoreError>>(1);
        let shared = Arc::new(Mutex::new(TraySharedState {
            paused: initial_paused,
            dock_visible: true,
            deasciify_enabled: initial_deasciify,
            semantic_enabled: true,
            semantic_backend_label: "Kumru".to_string(),
            accept_key_label: initial_accept_key_label.to_string(),
            last_app: None,
            pending_balloon: None,
            pending_status_dialog: None,
        }));
        let shared_thread = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("tr-autocomplete-tray".to_string())
            .spawn(move || {
                run_tray_thread(cmd_tx, shared_thread, init_tx);
            })
            .map_err(|e| CoreError::Platform(format!("failed to spawn tray thread: {e}")))?;

        let hwnd_raw = init_rx
            .recv()
            .map_err(|_| CoreError::Platform("tray thread exited before initialization".into()))??;

        Ok((
            TrayService {
                hwnd_raw,
                shared,
                join_handle: Some(handle),
            },
            cmd_rx,
        ))
    }

    pub(super) fn post_tray_message(hwnd_raw: isize, msg: u32) {
        if hwnd_raw == 0 {
            return;
        }
        let hwnd = HWND(hwnd_raw as *mut c_void);
        // SAFETY: PostMessageW is thread-safe for posting messages to our tray window.
        let _ = unsafe { PostMessageW(hwnd, msg, WPARAM(0), LPARAM(0)) };
    }

    pub(super) fn post_close(hwnd_raw: isize) {
        post_tray_message(hwnd_raw, WM_CLOSE);
    }

    fn run_tray_thread(
        cmd_tx: Sender<TrayCommand>,
        shared: Arc<Mutex<TraySharedState>>,
        init_tx: Sender<Result<isize, CoreError>>,
    ) {
        let hinstance = match unsafe { GetModuleHandleW(None) } {
            Ok(h) => h,
            Err(err) => {
                let _ = init_tx.send(Err(CoreError::Platform(format!(
                    "GetModuleHandleW failed: {err}"
                ))));
                return;
            }
        };

        let class_name = w!("TrAutocompleteTrayHiddenWindow");
        if !CLASS_REGISTERED.swap(true, Ordering::AcqRel) {
            let wc = WNDCLASSW {
                lpfnWndProc: Some(tray_wnd_proc),
                hInstance: hinstance.into(),
                lpszClassName: class_name,
                ..Default::default()
            };
            // SAFETY: Class name is static UTF-16 and WNDCLASSW is valid.
            let atom = unsafe { RegisterClassW(&wc) };
            if atom == 0 {
                debug!("RegisterClassW returned 0 (class may already exist)");
            }
        }

        // SAFETY: Standard Win32 hidden window creation.
        let hwnd = match unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                class_name,
                w!("TrAutocomplete Tray"),
                WINDOW_STYLE::default(),
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                0,
                0,
                None,
                None,
                hinstance,
                None,
            )
        } {
            Ok(h) => h,
            Err(err) => {
                let _ = init_tx.send(Err(CoreError::Platform(format!(
                    "CreateWindowExW failed for tray: {err}"
                ))));
                return;
            }
        };

        let ctx = Box::new(TrayWindowCtx {
            cmd_tx,
            shared: Arc::clone(&shared),
            window_asked_ms: Cell::new(None),
        });
        let ctx_ptr = Box::into_raw(ctx);
        // SAFETY: Stores heap pointer owned by this thread until cleaned up after the loop.
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr as isize);
        }

        // Register global Ctrl+Alt+P hotkey for Pause/Resume.
        let hotkey_ok = unsafe {
            RegisterHotKey(
                hwnd,
                HOTKEY_TOGGLE_PAUSE,
                MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
                u32::from(b'P'),
            )
        };
        if let Err(err) = hotkey_ok {
            warn!(
                error = %err,
                "Could not register global Ctrl+Alt+P hotkey (may already be claimed)"
            );
        } else {
            info!("Registered global Ctrl+Alt+P hotkey");
        }

        // Add notification icon (load HICON once and destroy it on exit to avoid handle leaks).
        let (paused, accept_key_label) = shared
            .lock()
            .map(|g| (g.paused, g.accept_key_label.clone()))
            .unwrap_or_else(|_| (false, String::new()));
        let tip = tooltip_for_state(paused, &accept_key_label);
        let (tray_icon, icon_owned) = load_trflow_tray_icon();
        let nid = build_notify_icon_data(hwnd, &tip, Some(tray_icon));
        // SAFETY: NOTIFYICONDATAW has valid cbSize and HWND.
        let added = unsafe { Shell_NotifyIconW(NIM_ADD, &nid) };
        if !added.as_bool() {
            warn!("Shell_NotifyIconW(NIM_ADD) returned false (explorer shell may be unavailable)");
        }

        let _ = init_tx.send(Ok(hwnd.0 as isize));

        let mut msg = MSG::default();
        // SAFETY: Standard Win32 thread message loop for the tray window.
        while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        // Cleanup tray resources cleanly on thread exit.
        unsafe {
            let _ = UnregisterHotKey(hwnd, HOTKEY_TOGGLE_PAUSE);
            let del_nid = NOTIFYICONDATAW {
                cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_ICON_UID,
                ..Default::default()
            };
            let _ = Shell_NotifyIconW(NIM_DELETE, &del_nid);
            if icon_owned && !tray_icon.is_invalid() {
                let _ = DestroyIcon(tray_icon);
            }
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let _ = DestroyWindow(hwnd);
            // SAFETY: Reclaim boxed TrayWindowCtx allocated above.
            drop(Box::from_raw(ctx_ptr));
        }
    }

    fn tooltip_for_state(paused: bool, accept_key_label: &str) -> String {
        let status = if paused { "Duraklatıldı" } else { "Aktif" };
        if accept_key_label.is_empty() {
            format!("TR Flow ({status})")
        } else {
            format!("TR Flow ({status}) — {accept_key_label}")
        }
    }

    const TRFLOW_TRAY_PNG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/trflow_tray.png"));

    fn load_trflow_tray_icon() -> (HICON, bool) {
        let custom = unsafe {
            CreateIconFromResourceEx(
                TRFLOW_TRAY_PNG,
                true,
                0x0003_0000,
                32,
                32,
                LR_DEFAULTCOLOR,
            )
        };
        if let Ok(hicon) = custom {
            if !hicon.is_invalid() {
                return (hicon, true);
            }
        }
        (
            unsafe { LoadIconW(None, IDI_APPLICATION) }.unwrap_or_default(),
            false,
        )
    }

    /// Whether this message of the icon or its notification asks for the window. A double click is
    /// two clicks and a message of its own, but one request.
    pub(super) fn asks_for_window(msg: u32, now_ms: u64, last_ms: &Cell<Option<u64>>) -> bool {
        if !matches!(msg, WM_LBUTTONUP | WM_LBUTTONDBLCLK | NIN_BALLOONUSERCLICK)
            || last_ms.get().is_some_and(|last| now_ms.saturating_sub(last) < ONE_REQUEST_MS)
        {
            return false;
        }
        last_ms.set(Some(now_ms));
        true
    }

    fn build_notify_icon_data(hwnd: HWND, tip: &str, icon: Option<HICON>) -> NOTIFYICONDATAW {
        let mut nid = NOTIFYICONDATAW {
            cbSize: size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_UID,
            uFlags: if icon.is_some() {
                NIF_MESSAGE | NIF_ICON | NIF_TIP
            } else {
                NIF_TIP
            },
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: icon.unwrap_or_default(),
            ..Default::default()
        };
        write_wide_fixed(&mut nid.szTip, tip);
        nid
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ctx_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const TrayWindowCtx;
        if ctx_ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        let ctx = &*ctx_ptr;

        match msg {
            WM_HOTKEY => {
                if wparam.0 as i32 == HOTKEY_TOGGLE_PAUSE {
                    let _ = ctx.cmd_tx.send(TrayCommand::TogglePause);
                }
                LRESULT(0)
            }
            WM_TRAY_CALLBACK => {
                let mouse_msg = (lparam.0 & 0xFFFF) as u32;
                if mouse_msg == WM_RBUTTONUP || mouse_msg == WM_CONTEXTMENU {
                    show_context_menu(hwnd, &ctx.shared);
                } else if asks_for_window(mouse_msg, win_platform::monotonic_now_ms(), &ctx.window_asked_ms) {
                    let _ = ctx.cmd_tx.send(TrayCommand::OpenDashboard);
                }
                LRESULT(0)
            }
            WM_COMMAND => {
                let id = wparam.0 & 0xFFFF;
                let cmd = match id {
                    MENU_OPEN_DASHBOARD => Some(TrayCommand::OpenDashboard),
                    MENU_TOGGLE_PAUSE => Some(TrayCommand::TogglePause),
                    MENU_TOGGLE_DOCK => Some(TrayCommand::ToggleDock),
                    MENU_TOGGLE_DEASCIIFY => Some(TrayCommand::ToggleDeasciify),
                    MENU_TOGGLE_SEMANTIC => Some(TrayCommand::ToggleSemantic),
                    MENU_CYCLE_ACCEPT_KEY => Some(TrayCommand::CycleAcceptKey),
                    MENU_SHOW_STATUS => Some(TrayCommand::ShowStatus),
                    MENU_RESET_PROFILE => Some(TrayCommand::ResetProfile),
                    MENU_TOGGLE_APP => Some(TrayCommand::ToggleLastApp),
                    MENU_EXIT => Some(TrayCommand::Exit),
                    _ => None,
                };
                if let Some(cmd) = cmd {
                    let _ = ctx.cmd_tx.send(cmd);
                }
                LRESULT(0)
            }
            WM_SYNC_STATE => {
                let (paused, accept_key_label) = ctx
                    .shared
                    .lock()
                    .map(|g| (g.paused, g.accept_key_label.clone()))
                    .unwrap_or_else(|_| (false, String::new()));
                let tip = tooltip_for_state(paused, &accept_key_label);
                let nid = build_notify_icon_data(hwnd, &tip, None);
                let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                LRESULT(0)
            }
            WM_SHOW_BALLOON => {
                let payload = ctx
                    .shared
                    .lock()
                    .ok()
                    .and_then(|mut g| g.pending_balloon.take());
                if let Some((title, body, warning)) = payload {
                    let mut nid = NOTIFYICONDATAW {
                        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                        hWnd: hwnd,
                        uID: TRAY_ICON_UID,
                        uFlags: NIF_INFO,
                        dwInfoFlags: if warning { NIIF_WARNING } else { NIIF_INFO },
                        ..Default::default()
                    };
                    write_wide_fixed(&mut nid.szInfoTitle, &title);
                    write_wide_fixed(&mut nid.szInfo, &body);
                    let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                }
                LRESULT(0)
            }
            WM_SHOW_STATUS_BOX => {
                let text = ctx
                    .shared
                    .lock()
                    .ok()
                    .and_then(|mut g| g.pending_status_dialog.take());
                if let Some(status_text) = text {
                    let body = to_wide_null(&status_text);
                    let title = to_wide_null("Türkçe Otomatik Tamamlama - Profil Durumu");
                    MessageBoxW(
                        hwnd,
                        PCWSTR(body.as_ptr()),
                        PCWSTR(title.as_ptr()),
                        MB_OK | MB_ICONINFORMATION,
                    );
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn show_context_menu(hwnd: HWND, shared: &Arc<Mutex<TraySharedState>>) {
        let Ok(hmenu) = CreatePopupMenu() else {
            return;
        };

        let (
            paused,
            dock_visible,
            deasciify,
            semantic_enabled,
            semantic_backend_label,
            accept_key_label,
        ) = shared
            .lock()
            .map(|g| {
                (
                    g.paused,
                    g.dock_visible,
                    g.deasciify_enabled,
                    g.semantic_enabled,
                    if g.semantic_backend_label.is_empty() {
                        "Kumru".to_string()
                    } else {
                        g.semantic_backend_label.clone()
                    },
                    g.accept_key_label.clone(),
                )
            })
            .unwrap_or_else(|_| {
                (
                    false,
                    true,
                    true,
                    true,
                    "Kumru".to_string(),
                    "Sağ Ok (→)".to_string(),
                )
            });

        let dashboard_label = to_wide_null("TR Flow Yönetim Panelini Aç");
        let pause_label = to_wide_null(if paused {
            "Devam Et (Ctrl+Alt+P)"
        } else {
            "Duraklat (Ctrl+Alt+P)"
        });
        let dock_label = to_wide_null(if dock_visible {
            "Durum Kapsülü: Açık"
        } else {
            "Durum Kapsülü: Kapalı"
        });
        let deasciify_label = to_wide_null(if deasciify {
            "Deasciifier: Açık"
        } else {
            "Deasciifier: Kapalı"
        });
        let semantic_menu_text = if semantic_enabled {
            format!("Yapay Zeka ({semantic_backend_label}): Açık")
        } else {
            format!("Yapay Zeka ({semantic_backend_label}): Kapalı")
        };
        let semantic_label = to_wide_null(&semantic_menu_text);
        let accept_key_menu_text = format!("Tamamlama Tuşu: {accept_key_label}");
        let accept_key_menu_label = to_wide_null(&accept_key_menu_text);
        let status_label = to_wide_null("Aktif Uygulama Profili Durumu");
        let reset_label = to_wide_null("Profili Sıfırla");
        let exit_label = to_wide_null("Çıkış");

        let _ = AppendMenuW(
            hmenu,
            MF_STRING,
            MENU_OPEN_DASHBOARD,
            PCWSTR(dashboard_label.as_ptr()),
        );
        let _ = AppendMenuW(hmenu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            hmenu,
            MF_STRING,
            MENU_TOGGLE_PAUSE,
            PCWSTR(pause_label.as_ptr()),
        );
        if let Some((name, enabled)) = shared.lock().ok().and_then(|g| g.last_app.clone()) {
            let state = if enabled { "Açık" } else { "Kapalı" };
            let label = to_wide_null(&format!("Öneriler ({name}): {state}"));
            let _ = AppendMenuW(hmenu, MF_STRING, MENU_TOGGLE_APP, PCWSTR(label.as_ptr()));
        }
        let _ = AppendMenuW(
            hmenu,
            MF_STRING | if dock_visible { MF_CHECKED } else { MF_UNCHECKED },
            MENU_TOGGLE_DOCK,
            PCWSTR(dock_label.as_ptr()),
        );
        let _ = AppendMenuW(
            hmenu,
            MF_STRING | if deasciify { MF_CHECKED } else { MF_UNCHECKED },
            MENU_TOGGLE_DEASCIIFY,
            PCWSTR(deasciify_label.as_ptr()),
        );
        let _ = AppendMenuW(
            hmenu,
            MF_STRING | if semantic_enabled { MF_CHECKED } else { MF_UNCHECKED },
            MENU_TOGGLE_SEMANTIC,
            PCWSTR(semantic_label.as_ptr()),
        );
        let _ = AppendMenuW(
            hmenu,
            MF_STRING,
            MENU_CYCLE_ACCEPT_KEY,
            PCWSTR(accept_key_menu_label.as_ptr()),
        );
        let _ = AppendMenuW(
            hmenu,
            MF_STRING,
            MENU_SHOW_STATUS,
            PCWSTR(status_label.as_ptr()),
        );
        let _ = AppendMenuW(
            hmenu,
            MF_STRING,
            MENU_RESET_PROFILE,
            PCWSTR(reset_label.as_ptr()),
        );
        let _ = AppendMenuW(hmenu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(hmenu, MF_STRING, MENU_EXIT, PCWSTR(exit_label.as_ptr()));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(
            hmenu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            0,
            hwnd,
            None,
        );
        let _ = DestroyMenu(hmenu);
    }
}

impl TrayService {
    /// Spawns the Windows system tray icon, context menu, and `Ctrl+Alt+P` global hotkey thread.
    pub fn spawn(
        initial_paused: bool,
        initial_deasciify: bool,
        initial_accept_key_label: &str,
    ) -> Result<(Self, Receiver<TrayCommand>), CoreError> {
        #[cfg(windows)]
        {
            win_impl::spawn_win32_tray(initial_paused, initial_deasciify, initial_accept_key_label)
        }
        #[cfg(not(windows))]
        {
            let (_tx, rx) = unbounded();
            Ok((
                Self {
                    shared: Arc::new(Mutex::new(TraySharedState {
                        paused: initial_paused,
                        dock_visible: true,
                        deasciify_enabled: initial_deasciify,
                        semantic_enabled: true,
                        semantic_backend_label: "Kumru".to_string(),
                        accept_key_label: initial_accept_key_label.to_string(),
                        last_app: None,
                        pending_balloon: None,
                        pending_status_dialog: None,
                    })),
                    join_handle: None,
                },
                rx,
            ))
        }
    }

    /// Synchronizes pause and deasciifier checkmarks/tooltip with the tray UI.
    pub fn update_state(&self, paused: bool, deasciify_enabled: bool) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.paused = paused;
            guard.deasciify_enabled = deasciify_enabled;
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SYNC_STATE);
    }

    /// Synchronizes the floating capsule visibility toggle in the system tray context menu.
    pub fn set_dock_visible(&self, visible: bool) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.dock_visible = visible;
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SYNC_STATE);
    }

    /// Synchronizes the Phase-2 semantic AI toggle (`Yapay Zeka (<Kumru|Gemini>): Açık/Kapalı`)
    /// in the system tray context menu.
    pub fn set_semantic_enabled(&self, enabled: bool) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.semantic_enabled = enabled;
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SYNC_STATE);
    }

    /// Updates the displayed semantic AI backend label (`"Kumru"` or `"Gemini"`) in the tray menu.
    pub fn set_semantic_backend_label(&self, label: &str) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.semantic_backend_label = label.to_string();
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SYNC_STATE);
    }

    /// Sets the program the "Öneriler (…)" menu entry switches.
    pub fn set_last_app(&self, app: Option<(String, bool)>) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.last_app = app;
        }
    }

    /// Updates the displayed accept-key shortcut label in the tray context menu and tooltip.
    pub fn set_accept_key_label(&self, label: &str) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.accept_key_label = label.to_string();
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SYNC_STATE);
    }

    /// Surfaces a non-blocking Windows tray warning balloon notification.
    pub fn show_warning_balloon(&self, title: &str, body: &str) {
        self.show_balloon(title, body, true);
    }

    /// Shows a plain notification next to the tray icon.
    pub fn show_note(&self, title: &str, body: &str) {
        self.show_balloon(title, body, false);
    }

    fn show_balloon(&self, title: &str, body: &str, warning: bool) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.pending_balloon = Some((title.to_string(), body.to_string(), warning));
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SHOW_BALLOON);
    }

    /// Displays the active application & style profile status dialog on the tray UI thread.
    pub fn show_status_dialog(&self, status_text: &str) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.pending_status_dialog = Some(status_text.to_string());
        }
        #[cfg(windows)]
        win_impl::post_tray_message(self.hwnd_raw, win_impl::WM_SHOW_STATUS_BOX);
    }

    /// Gracefully stops the tray message-loop thread and removes the tray icon.
    pub fn shutdown(&mut self) {
        #[cfg(windows)]
        {
            if self.hwnd_raw != 0 {
                win_impl::post_close(self.hwnd_raw);
                self.hwnd_raw = 0;
            }
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TrayService {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn a_click_on_the_icon_or_the_notification_opens_the_window_once() {
        use win_impl::asks_for_window;
        use windows::Win32::UI::Shell::{NIN_BALLOONSHOW, NIN_BALLOONTIMEOUT, NIN_BALLOONUSERCLICK};
        use windows::Win32::UI::WindowsAndMessaging::{
            WM_CONTEXTMENU, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_RBUTTONDOWN,
            WM_RBUTTONUP,
        };
        let opened = |messages: &[(u32, u64)]| {
            let last = std::cell::Cell::new(None);
            messages.iter().filter(|&&(msg, at)| asks_for_window(msg, at, &last)).count()
        };
        assert_eq!(opened(&[(WM_LBUTTONDOWN, 0), (WM_LBUTTONUP, 80)]), 1);
        assert_eq!(opened(&[(NIN_BALLOONSHOW, 0), (NIN_BALLOONUSERCLICK, 900)]), 1);
        let double = [(WM_LBUTTONDOWN, 0), (WM_LBUTTONUP, 80), (WM_LBUTTONDBLCLK, 500), (WM_LBUTTONUP, 600)];
        assert_eq!(opened(&double), 1);
        assert_eq!(opened(&[(WM_LBUTTONDBLCLK, 0)]), 1);
        assert_eq!(opened(&[(WM_LBUTTONUP, 0), (WM_LBUTTONUP, 3_000)]), 2);
        // The menu has the right button for itself, and a notification nobody clicked is no request.
        let others = [WM_MOUSEMOVE, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_CONTEXTMENU, NIN_BALLOONTIMEOUT];
        assert_eq!(opened(&others.map(|msg| (msg, 0))), 0);
    }

    #[test]
    fn wide_encoding_preserves_turkish_characters_and_null_terminates() {
        let wide = to_wide_null("Türkçe Otomatik Tamamlama - Çıkış");
        assert_eq!(wide.last(), Some(&0));
        let decoded = String::from_utf16(&wide[..wide.len() - 1]).unwrap();
        assert_eq!(decoded, "Türkçe Otomatik Tamamlama - Çıkış");

        let mut fixed = [0u16; 8];
        write_wide_fixed(&mut fixed, "İstanbul'da");
        assert_eq!(fixed[7], 0);
        let decoded_fixed = String::from_utf16(&fixed[..7]).unwrap();
        assert_eq!(decoded_fixed, "İstanbu");
    }
}
