//! The dashboard's own window: no system title bar, the page draws its own minimise and close
//! buttons. The page is shown with WebView2, which is part of Windows 11 and of current Windows 10.
//!
//! The page talks to the window with three messages: `drag`, `minimize` and `close`. Closing the
//! window does not end TR Flow, which keeps running in the system tray.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Mutex;
use std::thread;

use tracing::warn;
use webview2_com::Microsoft::Web::WebView2::Win32::{
    ICoreWebView2, ICoreWebView2Controller, ICoreWebView2Controller2, ICoreWebView2Environment,
    ICoreWebView2Settings3, ICoreWebView2Settings4, ICoreWebView2Settings8, COREWEBVIEW2_COLOR,
    COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC,
};
use webview2_com::{
    take_pwstr, AddScriptToExecuteOnDocumentCreatedCompletedHandler,
    CreateCoreWebView2ControllerCompletedHandler, CreateCoreWebView2EnvironmentCompletedHandler,
    NavigationStartingEventHandler, NewWindowRequestedEventHandler, WebMessageReceivedEventHandler,
};
use windows::core::{s, w, Interface, HRESULT, HSTRING, PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WAIT_OBJECT_0, WPARAM,
};
use windows::Win32::Graphics::Gdi::CreateSolidBrush;
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows::Win32::System::Threading::{
    CreateEventW, OpenEventW, SetEvent, WaitForSingleObject, EVENT_MODIFY_STATE, INFINITE,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::ReleaseCapture;
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::{
    AllowSetForegroundWindow, CreateIconFromResourceEx, CreateWindowExW, DefWindowProcW,
    DestroyWindow, DispatchMessageW, GetClientRect, GetCursorPos, GetMessageW, GetWindowLongPtrW,
    IsIconic, LoadCursorW, PostMessageW, PostQuitMessage, RegisterClassExW, SetForegroundWindow,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, TranslateMessage, ASFW_ANY, GWLP_USERDATA, HICON,
    HTCAPTION, IDC_ARROW, LR_DEFAULTCOLOR, MINMAXINFO, MSG, NCCALCSIZE_PARAMS, SIZE_MINIMIZED,
    SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SW_MINIMIZE,
    SW_RESTORE, SW_SHOW, SW_SHOWNORMAL, WINDOW_EX_STYLE, WM_CLOSE, WM_DESTROY, WM_DPICHANGED,
    WM_GETMINMAXINFO, WM_MOVE, WM_NCACTIVATE, WM_NCCALCSIZE, WM_NCLBUTTONDOWN, WM_SETFOCUS,
    WM_SIZE, WNDCLASSEXW, WS_CAPTION, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_THICKFRAME,
};

/// Microsoft's loader finds the installed WebView2 runtime. It is carried inside the program so
/// that TR Flow stays a single file; see `assets/WebView2Loader-LICENSE.txt`.
const LOADER_DLL: &[u8] = include_bytes!("../assets/WebView2Loader.dll");
const OPEN_EVENT: PCWSTR = w!("Local\\TRFlow_OpenPanel_v1");
const CLASS_NAME: PCWSTR = w!("TRFlowPanel");
const MIN_WIDTH: i32 = 720;
const MIN_HEIGHT: i32 = 520;

type CreateEnvironment = unsafe extern "system" fn(
    browser_folder: PCWSTR,
    user_data_folder: PCWSTR,
    options: *mut c_void,
    handler: *mut c_void,
) -> HRESULT;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Panel {
    Closed,
    Starting,
    Open(isize),
}

static PANEL: Mutex<Panel> = Mutex::new(Panel::Closed);

fn set_panel(state: Panel) {
    *PANEL.lock().unwrap_or_else(|e| e.into_inner()) = state;
}

/// Position and size in physical pixels.
#[derive(Clone, Copy)]
pub struct Placement {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Shows the window, creating it if needed. `fallback` runs if WebView2 is not available.
pub fn open(
    url: &str,
    placement: Placement,
    dark: bool,
    icon_png: &'static [u8],
    fallback: impl FnOnce() + Send + 'static,
) {
    {
        let mut panel = PANEL.lock().unwrap_or_else(|e| e.into_inner());
        match *panel {
            Panel::Starting => return,
            Panel::Open(raw) => {
                let hwnd = HWND(raw as *mut c_void);
                // SAFETY: the handle belongs to this process and is cleared in `WM_DESTROY`.
                unsafe {
                    if IsIconic(hwnd).as_bool() {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                    }
                    let _ = SetForegroundWindow(hwnd);
                }
                return;
            }
            Panel::Closed => *panel = Panel::Starting,
        }
    }
    let url = url.to_string();
    let spawned = thread::Builder::new()
        .name("trflow-panel".to_string())
        .spawn(move || {
            // SAFETY: COM is initialised and released on this thread only.
            let com = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
            let result = run(&url, placement, dark, icon_png);
            set_panel(Panel::Closed);
            if com.is_ok() {
                unsafe { CoUninitialize() };
            }
            if let Err(err) = result {
                warn!(error = %err, "Panel window is not available; using the browser instead");
                fallback();
            }
        });
    if spawned.is_err() {
        set_panel(Panel::Closed);
    }
}

/// Calls `on_open` whenever another start of TR Flow asks for the window (see [`request_open`]).
pub fn listen_for_open_requests(on_open: impl Fn() + Send + 'static) {
    let _ = thread::Builder::new()
        .name("trflow-panel-requests".to_string())
        .spawn(move || {
            // SAFETY: the event handle stays valid until this thread ends with the process.
            unsafe {
                let Ok(event) = CreateEventW(None, false, false, OPEN_EVENT) else {
                    return;
                };
                while WaitForSingleObject(event, INFINITE) == WAIT_OBJECT_0 {
                    on_open();
                }
            }
        });
}

/// Asks the running TR Flow to show its window. Returns `false` if it does not support this.
pub fn request_open() -> bool {
    // SAFETY: plain calls with a handle that is closed below.
    unsafe {
        let Ok(event) = OpenEventW(EVENT_MODIFY_STATE, false, OPEN_EVENT) else {
            return false;
        };
        // The user started this process, so only it may hand over the foreground.
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        let sent = SetEvent(event).is_ok();
        let _ = CloseHandle(event);
        sent
    }
}

fn load_create_environment() -> Result<CreateEnvironment, String> {
    let path = crate::settings::app_data_dir().join("WebView2Loader.dll");
    if std::fs::read(&path).ok().as_deref() != Some(LOADER_DLL) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(&path, LOADER_DLL).map_err(|e| format!("loader cannot be written: {e}"))?;
    }
    // SAFETY: the file was just checked to be Microsoft's loader, which exports this function with
    // this signature.
    unsafe {
        let module =
            LoadLibraryW(&HSTRING::from(path.as_path())).map_err(|e| format!("loader: {e}"))?;
        let create = GetProcAddress(module, s!("CreateCoreWebView2EnvironmentWithOptions"))
            .ok_or("loader has no entry point")?;
        Ok(std::mem::transmute::<
            unsafe extern "system" fn() -> isize,
            CreateEnvironment,
        >(create))
    }
}

fn create_controller(hwnd: HWND, data_dir: PathBuf) -> Result<ICoreWebView2Controller, String> {
    let create = load_create_environment()?;
    let (tx, rx) = mpsc::channel();
    let folder = HSTRING::from(data_dir.as_path());
    CreateCoreWebView2EnvironmentCompletedHandler::wait_for_async_operation(
        Box::new(move |handler| {
            // SAFETY: every pointer stays valid for the duration of the call.
            unsafe {
                create(
                    PCWSTR::null(),
                    PCWSTR(folder.as_ptr()),
                    std::ptr::null_mut(),
                    handler.as_raw(),
                )
            }
            .ok()
            .map_err(webview2_com::Error::WindowsError)
        }),
        Box::new(move |status, environment| {
            status?;
            let _ = tx.send(environment);
            Ok(())
        }),
    )
    .map_err(|e| format!("environment: {e:?}"))?;
    let environment: ICoreWebView2Environment =
        rx.try_recv().ok().flatten().ok_or("no environment")?;

    let (tx, rx) = mpsc::channel();
    CreateCoreWebView2ControllerCompletedHandler::wait_for_async_operation(
        Box::new(move |handler| {
            // SAFETY: `hwnd` is a live window of this thread.
            unsafe { environment.CreateCoreWebView2Controller(hwnd, &handler) }
                .map_err(webview2_com::Error::WindowsError)
        }),
        Box::new(move |status, controller| {
            status?;
            let _ = tx.send(controller);
            Ok(())
        }),
    )
    .map_err(|e| format!("controller: {e:?}"))?;
    rx.try_recv()
        .ok()
        .flatten()
        .ok_or_else(|| "no controller".to_string())
}

fn open_in_browser(uri: &str) {
    if uri.starts_with("https://") || uri.starts_with("http://") {
        // SAFETY: the strings outlive the call.
        unsafe {
            ShellExecuteW(
                None,
                w!("open"),
                &HSTRING::from(uri),
                None,
                None,
                SW_SHOWNORMAL,
            );
        }
    }
}

fn handle_message(hwnd: HWND, message: &str) {
    // SAFETY: `hwnd` belongs to this thread.
    unsafe {
        match message {
            "drag" => {
                // Posted, because Windows moves the window in a loop of its own and that must not
                // run inside a WebView2 event.
                let mut at = POINT::default();
                let _ = GetCursorPos(&mut at);
                let _ = ReleaseCapture();
                let position = LPARAM(((at.y as i16 as isize) << 16) | (at.x as u16 as isize));
                let _ = PostMessageW(hwnd, WM_NCLBUTTONDOWN, WPARAM(HTCAPTION as usize), position);
            }
            "minimize" => {
                let _ = ShowWindow(hwnd, SW_MINIMIZE);
            }
            "close" => {
                let _ = PostMessageW(hwnd, WM_CLOSE, WPARAM(0), LPARAM(0));
            }
            _ => {}
        }
    }
}

fn set_up_page(
    hwnd: HWND,
    controller: &ICoreWebView2Controller,
    url: &str,
    dark: bool,
    background: (u8, u8, u8),
) -> windows::core::Result<()> {
    // SAFETY: COM calls on the thread that created the objects.
    unsafe {
        let page: ICoreWebView2 = controller.CoreWebView2()?;
        if let Ok(c) = controller.cast::<ICoreWebView2Controller2>() {
            let (r, g, b) = background;
            let _ = c.SetDefaultBackgroundColor(COREWEBVIEW2_COLOR {
                A: 255,
                R: r,
                G: g,
                B: b,
            });
        }
        let settings = page.Settings()?;
        settings.SetAreDevToolsEnabled(false)?;
        settings.SetIsStatusBarEnabled(false)?;
        settings.SetIsZoomControlEnabled(false)?;
        if let Ok(s) = settings.cast::<ICoreWebView2Settings3>() {
            let _ = s.SetAreBrowserAcceleratorKeysEnabled(false);
        }
        // What is typed here, API keys included, is not for the browser to remember or check.
        if let Ok(s) = settings.cast::<ICoreWebView2Settings4>() {
            let _ = s.SetIsGeneralAutofillEnabled(false);
            let _ = s.SetIsPasswordAutosaveEnabled(false);
        }
        if let Ok(s) = settings.cast::<ICoreWebView2Settings8>() {
            let _ = s.SetIsReputationCheckingRequired(false);
        }

        let mut token = Default::default();
        page.add_WebMessageReceived(
            &WebMessageReceivedEventHandler::create(Box::new(move |_, args| {
                let Some(args) = args else { return Ok(()) };
                let mut text = PWSTR::null();
                args.TryGetWebMessageAsString(&mut text)?;
                handle_message(hwnd, &take_pwstr(text));
                Ok(())
            })),
            &mut token,
        )?;
        page.add_NewWindowRequested(
            &NewWindowRequestedEventHandler::create(Box::new(|_, args| {
                let Some(args) = args else { return Ok(()) };
                let mut uri = PWSTR::null();
                args.Uri(&mut uri)?;
                args.SetHandled(true)?;
                open_in_browser(&take_pwstr(uri));
                Ok(())
            })),
            &mut token,
        )?;
        // The page holds the session token, so nothing else is ever loaded in this window.
        let own = url.to_string();
        page.add_NavigationStarting(
            &NavigationStartingEventHandler::create(Box::new(move |_, args| {
                let Some(args) = args else { return Ok(()) };
                let mut uri = PWSTR::null();
                args.Uri(&mut uri)?;
                let uri = take_pwstr(uri);
                if !uri.starts_with(&own) {
                    args.SetCancel(true)?;
                    open_in_browser(&uri);
                }
                Ok(())
            })),
            &mut token,
        )?;

        // The address changes with every start, so the page cannot remember the theme by itself.
        let theme = if dark { "dark" } else { "light" };
        let script = format!("localStorage.setItem('trflow-theme','{theme}')");
        page.AddScriptToExecuteOnDocumentCreated(
            &HSTRING::from(script),
            &AddScriptToExecuteOnDocumentCreatedCompletedHandler::create(Box::new(|_, _| Ok(()))),
        )?;
        page.Navigate(&HSTRING::from(url))?;
        controller.MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC)
    }
}

fn run(url: &str, at: Placement, dark: bool, icon_png: &'static [u8]) -> Result<(), String> {
    // Same colours as the page, so nothing flashes while it loads.
    let background: (u8, u8, u8) = if dark { (31, 41, 23) } else { (222, 249, 176) };
    let (r, g, b) = background;
    // SAFETY: standard window creation; all objects stay on this thread.
    unsafe {
        let instance = GetModuleHandleW(None).map_err(|e| e.to_string())?;
        let icon = |size| {
            CreateIconFromResourceEx(icon_png, true, 0x0003_0000, size, size, LR_DEFAULTCOLOR)
                .unwrap_or(HICON::default())
        };
        let class = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            hIcon: icon(64),
            hIconSm: icon(32),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            hbrBackground: CreateSolidBrush(COLORREF(
                u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16,
            )),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        // Fails harmlessly when the window is opened a second time.
        RegisterClassExW(&class);

        // No WS_MAXIMIZEBOX: the window is never full screen, double-clicking it included.
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS_NAME,
            w!("TR Flow"),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX,
            at.x,
            at.y,
            at.width,
            at.height,
            None,
            None,
            instance,
            None,
        )
        .map_err(|e| e.to_string())?;
        // Applies the frameless layout from WM_NCCALCSIZE to the first frame too.
        let _ = SetWindowPos(
            hwnd,
            None,
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER,
        );

        let data_dir = crate::settings::app_data_dir().join("PanelProfile");
        let controller = match create_controller(hwnd, data_dir) {
            Ok(c) => c,
            Err(err) => {
                let _ = DestroyWindow(hwnd);
                return Err(err);
            }
        };
        let raw = Box::into_raw(Box::new(controller.clone()));
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw as isize);
        fit_page(hwnd, &controller);
        if let Err(err) = set_up_page(hwnd, &controller, url, dark, background) {
            let _ = DestroyWindow(hwnd);
            return Err(err.to_string());
        }
        set_panel(Panel::Open(hwnd.0 as isize));
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}

unsafe fn fit_page(hwnd: HWND, controller: &ICoreWebView2Controller) {
    let mut area = RECT::default();
    if GetClientRect(hwnd, &mut area).is_ok() {
        let _ = controller.SetBounds(area);
    }
}

unsafe extern "system" fn window_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let stored = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut ICoreWebView2Controller;
    // A clone, because a call below can re-enter this function and free the original.
    let controller = stored.as_ref().cloned();
    match msg {
        // Gives the title bar's space to the page. The side and bottom edges stay, so the window
        // keeps its shadow and can still be resized.
        WM_NCCALCSIZE if wparam.0 != 0 => {
            let params = &mut *(lparam.0 as *mut NCCALCSIZE_PARAMS);
            let top = params.rgrc[0].top;
            let result = DefWindowProcW(hwnd, msg, wparam, lparam);
            params.rgrc[0].top = top;
            return result;
        }
        // -1: do not draw the removed title bar when the window becomes active or inactive.
        WM_NCACTIVATE => return DefWindowProcW(hwnd, msg, wparam, LPARAM(-1)),
        WM_GETMINMAXINFO => {
            let scale = GetDpiForWindow(hwnd).max(96) as i32;
            let info = &mut *(lparam.0 as *mut MINMAXINFO);
            info.ptMinTrackSize.x = MIN_WIDTH * scale / 96;
            info.ptMinTrackSize.y = MIN_HEIGHT * scale / 96;
            return LRESULT(0);
        }
        WM_SIZE => {
            if let Some(c) = &controller {
                // A hidden page stops its timers and animations.
                let shown = wparam.0 as u32 != SIZE_MINIMIZED;
                let _ = c.SetIsVisible(shown);
                if shown {
                    fit_page(hwnd, c);
                }
            }
            return LRESULT(0);
        }
        WM_MOVE => {
            if let Some(c) = &controller {
                let _ = c.NotifyParentWindowPositionChanged();
            }
        }
        WM_SETFOCUS => {
            if let Some(c) = &controller {
                let _ = c.MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
            }
            return LRESULT(0);
        }
        WM_DPICHANGED => {
            let r = &*(lparam.0 as *const RECT);
            let _ = SetWindowPos(
                hwnd,
                None,
                r.left,
                r.top,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOZORDER | SWP_NOACTIVATE,
            );
            return LRESULT(0);
        }
        WM_DESTROY => {
            set_panel(Panel::Closed);
            if !stored.is_null() {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let _ = Box::from_raw(stored).Close();
            }
            PostQuitMessage(0);
            return LRESULT(0);
        }
        _ => {}
    }
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_start_reaches_the_running_one() {
        let (tx, rx) = mpsc::channel();
        listen_for_open_requests(move || {
            let _ = tx.send(());
        });
        let sent = (0..50).any(|_| {
            thread::sleep(std::time::Duration::from_millis(20));
            request_open()
        });
        assert!(sent);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok());
    }
}
