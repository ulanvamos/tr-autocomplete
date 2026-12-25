//! Wispr Flow-inspired floating bottom-center glass status & live suggestion capsule.
//!
//! Can be dragged with the mouse; a double click puts it back. Renders on a dedicated non-activating `WS_EX_LAYERED` Win32 window using
//! Direct2D + DirectWrite + 32-bit premultiplied DIBSection + `UpdateLayeredWindow`.
//! Never steals focus, never calls `GetDC`/`GetPixel`, and updates asynchronously so the
//! daemon event loop and keyboard hook are never blocked.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::thread::{self, JoinHandle};

use core_types::{AppCategory, CoreError, Rect};
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use tracing::{debug, warn};
use windows::core::{w, HSTRING, PCWSTR};
use windows::Win32::Foundation::{
    COLORREF, D2DERR_RECREATE_TARGET, ERROR_CLASS_ALREADY_EXISTS, HINSTANCE, HWND, LPARAM,
    LRESULT, POINT, RECT, SIZE, S_FALSE, S_OK, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_POINT_2F, D2D_RECT_F,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1DCRenderTarget, ID2D1Factory, ID2D1SolidColorBrush,
    D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_ELLIPSE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_FEATURE_LEVEL_DEFAULT, D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_DEFAULT,
    D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_TEXT_METRICS, DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetMonitorInfoW,
    MonitorFromPoint, SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER,
    BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITORINFO,
    MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY,
};
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::WM_MOUSELEAVE;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT,
};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    LoadCursorW, PostMessageW, RegisterClassExW, SetWindowPos, ShowWindow, TranslateMessage,
    UpdateLayeredWindow, CS_DBLCLKS, CS_HREDRAW, CS_VREDRAW, HTCLIENT, HWND_TOPMOST, IDC_SIZEALL,
    MA_NOACTIVATE, MSG, SWP_NOACTIVATE, SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WM_APP,
    WM_ERASEBKGND, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_MOUSEMOVE,
    WM_NCHITTEST, WM_SETFOCUS, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};

use crate::layout::DEFAULT_ACCEPT_BADGE_LABEL;
use crate::theme::{ColorRgba, ThemeResolver};

const DOCK_CLASS_NAME: PCWSTR = w!("TrAutocompleteFloatingDockClass");
const WM_APP_DOCK_QUEUE: u32 = WM_APP + 2;
const DEFAULT_FONT_FAMILY: PCWSTR = w!("Segoe UI");
const TURKISH_LOCALE: PCWSTR = w!("tr-TR");
const DOCK_BOTTOM_MARGIN_DIP: f32 = 14.0;
const DOCK_MAX_SUGGESTION_CHARS: usize = 36;
/// `wParam` bit of mouse messages while the left button is down.
const MK_LBUTTON: usize = 1;
/// Mouse travel in pixels before a press counts as dragging.
const DRAG_THRESHOLD: i32 = 4;

static DOCK_CLASS_REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();

/// Snapshot of daemon status & active suggestion displayed by the Wispr Flow floating capsule.
#[derive(Debug, Clone, PartialEq)]
pub struct DockState {
    /// Whether the floating capsule is enabled and should be shown on screen.
    pub visible: bool,
    /// Whether autocomplete is currently paused.
    pub paused: bool,
    /// Short label for the active AI backend (`"Kumru"`, `"Gemini"`); empty for the light engine.
    pub ai_backend_label: String,
    /// Whether semantic AI is currently active/enabled.
    pub ai_active: bool,
    /// Active target application category (`Chat`, `Email`, `Docs`, `General`).
    pub app_category: AppCategory,
    /// Keycap badge for accepting suggestions (e.g. `"→"`, `"Tab ⇥"`).
    pub accept_badge: String,
    /// Active suggestion preview text (when `Some`, the capsule expands cleanly to display it).
    pub active_suggestion_text: Option<String>,
    /// Short source badge for the active suggestion (e.g. `"Kumru"`, `"Stil"`).
    pub suggestion_source_label: Option<String>,
    /// Confidence score `[0.0, 1.0]` of the active suggestion.
    pub confidence: f32,
}

impl DockState {
    /// Shown while there is no suggestion: the program's name, and the model if a larger one runs.
    fn idle_text(&self) -> String {
        if self.ai_active && !self.ai_backend_label.is_empty() {
            // Short, and the program's name is there already.
            let model = self.ai_backend_label.trim_start_matches("TRFlow-");
            format!("TR · {model}")
        } else {
            "TR Flow".to_string()
        }
    }
}

impl Default for DockState {
    fn default() -> Self {
        Self {
            visible: true,
            paused: false,
            ai_backend_label: "Kumru".to_string(),
            ai_active: true,
            app_category: AppCategory::General,
            accept_badge: DEFAULT_ACCEPT_BADGE_LABEL.to_string(),
            active_suggestion_text: None,
            suggestion_source_label: None,
            confidence: 0.0,
        }
    }
}

/// Physical pixel placement rectangle for the bottom-center floating capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DockGeometry {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub dpi: u32,
}

/// What the user did to the capsule with the mouse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockEvent {
    Moved(DockPlace),
    /// Pressed the button that hides it.
    Closed,
}

/// Where the user put the middle of the capsule, in screen pixels; `None` for the usual place.
pub type DockPlace = Option<(i32, i32)>;

/// Computes the screen position of the floating capsule inside `work_area`: around `place`, or at
/// the bottom center.
#[must_use]
pub fn compute_dock_geometry(
    place: DockPlace,
    work_area: Rect,
    dpi: u32,
    width_px: i32,
    height_px: i32,
) -> DockGeometry {
    let eff_dpi = dpi.max(96);
    let scale = eff_dpi as f32 / 96.0;
    let margin_bottom = (DOCK_BOTTOM_MARGIN_DIP * scale).round() as i32;
    let max_w = (work_area.width - 24).max(120);
    let w = width_px.clamp(120, max_w);
    let h = height_px.clamp(24, 64);

    let (x, y) = match place {
        // Kept on the screen, also when it grows for a suggestion or a monitor is gone.
        Some((cx, cy)) => (
            (cx - w / 2).min(work_area.right() - w).max(work_area.x),
            (cy - h / 2).min(work_area.bottom() - h).max(work_area.y),
        ),
        None => (
            work_area.x + (work_area.width - w) / 2,
            (work_area.y + work_area.height - h - margin_bottom).max(work_area.y + 8),
        ),
    };

    DockGeometry {
        x,
        y,
        width: w,
        height: h,
        dpi: eff_dpi,
    }
}

/// Truncates a suggestion preview cleanly at a character boundary with an ellipsis if too long.
#[must_use]
pub fn truncate_dock_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars || max_chars < 4 {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Returns the Turkish short label for an [`AppCategory`].
#[must_use]
pub fn app_category_short_tr(cat: AppCategory) -> &'static str {
    match cat {
        AppCategory::Chat => "Sohbet",
        AppCategory::Email => "E-posta",
        AppCategory::Docs => "Belge",
        AppCategory::Tech => "Teknik",
        AppCategory::General => "Genel",
    }
}

enum DockCmd {
    Update(Box<DockState>),
    Shutdown,
}

/// Non-blocking handle to the Wispr Flow floating bottom-center glass capsule window.
pub struct FloatingDockWindow {
    tx: Sender<DockCmd>,
    events: Receiver<DockEvent>,
    hwnd_raw: isize,
    last_state: Option<DockState>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for FloatingDockWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloatingDockWindow")
            .field("hwnd_raw", &self.hwnd_raw)
            .field("worker_active", &self.worker.is_some())
            .finish()
    }
}

impl FloatingDockWindow {
    /// Spawns the floating glass capsule UI thread and initializes Direct2D/DirectWrite.
    pub fn spawn(initial: DockState, place: DockPlace) -> Result<Self, CoreError> {
        let (tx, rx) = unbounded::<DockCmd>();
        let (init_tx, init_rx) = bounded::<Result<isize, CoreError>>(1);
        let (event_tx, events) = unbounded();
        let init_state = initial.clone();

        let worker = thread::Builder::new()
            .name("overlay-dock".to_string())
            .spawn(move || {
                dock_thread_main(rx, init_tx, init_state, place, event_tx);
            })
            .map_err(|e| CoreError::Render(format!("failed to spawn overlay-dock thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(hwnd_raw)) => Ok(Self {
                tx,
                events,
                hwnd_raw,
                last_state: Some(initial),
                worker: Some(worker),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(CoreError::Render(
                    "overlay-dock thread terminated before initialization".to_string(),
                ))
            }
        }
    }

    /// What the user has done to the capsule since the last call.
    pub fn events(&self) -> impl Iterator<Item = DockEvent> + '_ {
        self.events.try_iter()
    }

    /// Asynchronously updates the floating capsule if `state` changed since the previous call.
    ///
    /// Never blocks the caller.
    pub fn update(&mut self, state: DockState) {
        if self.last_state.as_ref() == Some(&state) {
            return;
        }
        self.last_state = Some(state.clone());
        let _ = self.tx.send(DockCmd::Update(Box::new(state)));
        self.wake_ui_thread();
    }

    fn wake_ui_thread(&self) {
        if self.hwnd_raw != 0 {
            let hwnd = HWND(self.hwnd_raw as *mut c_void);
            // SAFETY: `PostMessageW` is thread-safe for posting custom `WM_APP` messages.
            let _ = unsafe { PostMessageW(hwnd, WM_APP_DOCK_QUEUE, WPARAM(0), LPARAM(0)) };
        }
    }
}

impl Drop for FloatingDockWindow {
    fn drop(&mut self) {
        let _ = self.tx.send(DockCmd::Shutdown);
        self.wake_ui_thread();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

struct ComGuard {
    initialized: bool,
}

impl ComGuard {
    fn init() -> Result<Self, CoreError> {
        // SAFETY: Called once at dock UI thread startup before creating COM interfaces.
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self { initialized: true })
        } else {
            Err(CoreError::Render(format!(
                "CoInitializeEx failed in dock thread: {}",
                windows_core::Error::from(hr)
            )))
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.initialized {
            // SAFETY: Matches successful CoInitializeEx on the same thread.
            unsafe { CoUninitialize() };
        }
    }
}

struct SurfaceBuffer {
    mem_dc: HDC,
    bitmap: HBITMAP,
    old_obj: HGDIOBJ,
    width: i32,
    height: i32,
}

impl SurfaceBuffer {
    fn new() -> Result<Self, CoreError> {
        // SAFETY: `CreateCompatibleDC(None)` creates a memory DC compatible with the screen.
        let mem_dc = unsafe { CreateCompatibleDC(None) };
        if mem_dc.is_invalid() {
            return Err(CoreError::Render(
                "CreateCompatibleDC failed in dock".to_string(),
            ));
        }
        Ok(Self {
            mem_dc,
            bitmap: HBITMAP::default(),
            old_obj: HGDIOBJ::default(),
            width: 0,
            height: 0,
        })
    }

    fn ensure_size(&mut self, width: i32, height: i32) -> Result<(), CoreError> {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h && !self.bitmap.is_invalid() {
            return Ok(());
        }
        self.release_bitmap();

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid BITMAPINFO for top-down 32-bit BGRA premultiplied DIBSection.
        let bitmap =
            unsafe { CreateDIBSection(self.mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0) }
                .map_err(|e| CoreError::Render(format!("CreateDIBSection failed in dock: {e}")))?;
        if bitmap.is_invalid() || bits.is_null() {
            return Err(CoreError::Render(
                "CreateDIBSection returned null in dock".to_string(),
            ));
        }

        // SAFETY: Zero-initialize DIBSection pixels before D2D binds it.
        unsafe {
            std::ptr::write_bytes(bits.cast::<u8>(), 0, (w as usize) * (h as usize) * 4);
        }
        let old_obj = unsafe { SelectObject(self.mem_dc, HGDIOBJ(bitmap.0)) };

        self.bitmap = bitmap;
        self.old_obj = old_obj;
        self.width = w;
        self.height = h;
        Ok(())
    }

    fn release_bitmap(&mut self) {
        if !self.bitmap.is_invalid() {
            unsafe {
                if !self.old_obj.is_invalid() {
                    let _ = SelectObject(self.mem_dc, self.old_obj);
                    self.old_obj = HGDIOBJ::default();
                }
                let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
            }
            self.bitmap = HBITMAP::default();
            self.width = 0;
            self.height = 0;
        }
    }
}

impl Drop for SurfaceBuffer {
    fn drop(&mut self) {
        self.release_bitmap();
        if !self.mem_dc.is_invalid() {
            unsafe {
                let _ = DeleteDC(self.mem_dc);
            }
            self.mem_dc = HDC::default();
        }
    }
}

struct DockPalette {
    bg: ColorRgba,
    border: ColorRgba,
    inner_highlight: ColorRgba,
    text_primary: ColorRgba,
    text_muted: ColorRgba,
    badge_bg: ColorRgba,
    badge_border: ColorRgba,
    badge_text: ColorRgba,
    source_bg: ColorRgba,
    source_text: ColorRgba,
    dot_core: ColorRgba,
    dot_glow: ColorRgba,
}

impl DockPalette {
    fn for_state(is_dark: bool, state: &DockState) -> Self {
        let (dot_core, dot_glow) = if state.paused {
            (
                ColorRgba::new(1.0, 0.72, 0.11, 0.95), // Paused
                ColorRgba::new(1.0, 0.72, 0.11, 0.18),
            )
        } else if state.active_suggestion_text.is_some() {
            (
                ColorRgba::new(0.73, 0.93, 0.12, 1.0), // Marker green: active
                ColorRgba::new(0.73, 0.93, 0.12, 0.24),
            )
        } else if state.ai_active {
            (
                ColorRgba::new(1.0, 1.0, 1.0, 0.92), // Idle
                ColorRgba::new(1.0, 1.0, 1.0, 0.14),
            )
        } else {
            (
                ColorRgba::new(0.65, 0.71, 0.67, 0.90),
                ColorRgba::new(0.65, 0.71, 0.67, 0.12),
            )
        };

        // The capsule is the dashboard's ink in both themes, so it reads on any wallpaper.
        let _ = is_dark;
        Self {
            bg: ColorRgba::new(0.090, 0.129, 0.106, 0.96),
            border: ColorRgba::new(1.0, 1.0, 1.0, 0.20),
            inner_highlight: ColorRgba::new(1.0, 1.0, 1.0, 0.04),
            text_primary: ColorRgba::new(1.0, 1.0, 1.0, 0.98),
            text_muted: ColorRgba::new(0.78, 0.83, 0.79, 0.92),
            badge_bg: ColorRgba::new(1.0, 1.0, 1.0, 0.09),
            badge_border: ColorRgba::new(1.0, 1.0, 1.0, 0.15),
            badge_text: ColorRgba::new(1.0, 1.0, 1.0, 0.94),
            source_bg: ColorRgba::new(1.0, 1.0, 1.0, 0.08),
            source_text: ColorRgba::new(0.82, 0.87, 0.83, 0.92),
            dot_core,
            dot_glow,
        }
    }
}

struct DockUiState {
    hwnd: HWND,
    d2d_factory: ID2D1Factory,
    dc_target: ID2D1DCRenderTarget,
    dwrite_factory: IDWriteFactory,
    surface: SurfaceBuffer,
    theme_resolver: ThemeResolver,
    visible: bool,
    place: DockPlace,
    /// Middle of the capsule as last drawn.
    middle: (i32, i32),
    drag: Option<Drag>,
    /// The mouse is over the capsule, which shows the button that hides it.
    hovered: bool,
    /// Left edge of that button on the screen.
    close_from: i32,
    /// The left button went down on it.
    closing: bool,
}

/// The left button is down on the capsule.
struct Drag {
    from: POINT,
    /// From the mouse to the middle of the capsule.
    grip: (i32, i32),
    moving: bool,
}

impl DockUiState {
    fn new(place: DockPlace) -> Result<Self, CoreError> {
        let hwnd = create_dock_window()?;

        let d2d_factory: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
                .map_err(|e| CoreError::Render(format!("D2D1CreateFactory failed: {e}")))?;

        let dc_target = create_dc_render_target(&d2d_factory)?;
        let dwrite_factory: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
                .map_err(|e| CoreError::Render(format!("DWriteCreateFactory failed: {e}")))?;

        let surface = SurfaceBuffer::new()?;

        Ok(Self {
            hwnd,
            d2d_factory,
            dc_target,
            dwrite_factory,
            surface,
            theme_resolver: ThemeResolver::new(),
            visible: false,
            place,
            middle: (0, 0),
            drag: None,
            hovered: false,
            close_from: i32::MAX,
            closing: false,
        })
    }

    fn hide_window(&mut self) {
        if self.visible {
            unsafe {
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
            self.visible = false;
        }
    }

    /// Shows or hides the closing button.
    fn set_hovered(&mut self, hovered: bool, state: &DockState) {
        if hovered == self.hovered {
            return;
        }
        self.hovered = hovered;
        if hovered {
            let mut track = TRACKMOUSEEVENT {
                cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: TME_LEAVE,
                hwndTrack: self.hwnd,
                dwHoverTime: 0,
            };
            // SAFETY: `track` outlives the call; the window belongs to this thread.
            let _ = unsafe { TrackMouseEvent(&mut track) };
        }
        self.redraw(state);
    }

    /// Follows a mouse message. Returns what it amounts to once the user has let go.
    fn on_mouse(&mut self, msg: &MSG, state: &DockState) -> Option<DockEvent> {
        let mut at = POINT::default();
        // SAFETY: Fills a local value.
        unsafe { GetCursorPos(&mut at) }.ok()?;
        match msg.message {
            WM_LBUTTONDOWN if at.x >= self.close_from => {
                self.closing = true;
                None
            }
            WM_LBUTTONDOWN => {
                let grip = (self.middle.0 - at.x, self.middle.1 - at.y);
                self.drag = Some(Drag { from: at, grip, moving: false });
                // SAFETY: The window belongs to this thread.
                unsafe { SetCapture(self.hwnd) };
                None
            }
            WM_MOUSELEAVE => {
                self.closing = false;
                self.set_hovered(false, state);
                None
            }
            WM_MOUSEMOVE => {
                self.set_hovered(true, state);
                if msg.wParam.0 & MK_LBUTTON == 0 {
                    self.drag = None;
                }
                let drag = self.drag.as_mut()?;
                let travel = (at.x - drag.from.x).abs().max((at.y - drag.from.y).abs());
                drag.moving |= travel >= DRAG_THRESHOLD;
                if drag.moving {
                    self.place = Some((at.x + drag.grip.0, at.y + drag.grip.1));
                    self.redraw(state);
                }
                None
            }
            WM_LBUTTONUP if self.closing => {
                self.closing = false;
                (at.x >= self.close_from).then_some(DockEvent::Closed)
            }
            WM_LBUTTONUP => {
                // SAFETY: Ends the capture started above.
                let _ = unsafe { ReleaseCapture() };
                let drag = self.drag.take()?;
                if drag.moving {
                    self.place = Some((at.x + drag.grip.0, at.y + drag.grip.1));
                    self.redraw(state);
                }
                // As drawn, so it does not have to be dragged back from beyond the edge.
                drag.moving.then(|| {
                    self.place = Some(self.middle);
                    DockEvent::Moved(self.place)
                })
            }
            WM_LBUTTONDBLCLK => {
                self.drag = None;
                self.place = None;
                self.redraw(state);
                Some(DockEvent::Moved(None))
            }
            _ => None,
        }
    }

    fn redraw(&mut self, state: &DockState) {
        if let Err(err) = self.render_state(state) {
            debug!(error = %err, "Dock render failed");
        }
    }

    fn render_state(&mut self, state: &DockState) -> Result<(), CoreError> {
        if !state.visible {
            // Hidden windows get no message that the mouse has left.
            self.hovered = false;
            self.closing = false;
            self.hide_window();
            return Ok(());
        }

        let (work_area, dpi) = query_work_area_and_dpi(self.place);
        let scale = dpi as f32 / 96.0;
        let is_dark = self.theme_resolver.system_is_dark();
        let palette = DockPalette::for_state(is_dark, state);

        let is_suggesting = state
            .active_suggestion_text
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

        let main_font_px = if is_suggesting {
            13.0 * scale
        } else {
            11.5 * scale
        };
        let badge_font_px = 10.5 * scale;

        let main_format = self.create_text_format(
            main_font_px,
            if is_suggesting {
                DWRITE_FONT_WEIGHT_SEMI_BOLD
            } else {
                DWRITE_FONT_WEIGHT_MEDIUM
            },
        )?;
        let badge_format = self.create_text_format(badge_font_px, DWRITE_FONT_WEIGHT_MEDIUM)?;

        let primary_text = if let Some(sugg) = state
            .active_suggestion_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            truncate_dock_preview(sugg, DOCK_MAX_SUGGESTION_CHARS)
        } else if state.paused {
            "Duraklatıldı".to_string()
        } else {
            state.idle_text()
        };

        let source_chip_text = if is_suggesting {
            state
                .suggestion_source_label
                .clone()
                .filter(|s| !s.is_empty())
        } else {
            None
        };

        let keycap_text = if state.accept_badge.trim().is_empty() {
            DEFAULT_ACCEPT_BADGE_LABEL
        } else {
            state.accept_badge.as_str()
        };

        let main_layout = self.create_text_layout(&primary_text, &main_format, 960.0, 64.0)?;
        let main_metrics = measure_layout(&main_layout)?;

        let source_layout = match source_chip_text.as_deref() {
            Some(src) => Some(self.create_text_layout(src, &badge_format, 240.0, 48.0)?),
            None => None,
        };
        let source_metrics = match source_layout.as_ref() {
            Some(l) => Some(measure_layout(l)?),
            None => None,
        };

        let keycap_layout = self.create_text_layout(keycap_text, &badge_format, 240.0, 48.0)?;
        let keycap_metrics = measure_layout(&keycap_layout)?;

        let pad_x = (12.0 * scale).round();
        let dot_diameter = (8.0 * scale).round();
        let gap = (8.0 * scale).round();
        let chip_pad_x = (6.5 * scale).round();
        let chip_h = (19.0 * scale).round();

        let main_w = main_metrics.widthIncludingTrailingWhitespace.ceil();
        let main_h = main_metrics.height.ceil();

        let source_w = source_metrics
            .as_ref()
            .map_or(0.0, |m| m.widthIncludingTrailingWhitespace.ceil() + chip_pad_x * 2.0);
        let keycap_w = keycap_metrics.widthIncludingTrailingWhitespace.ceil() + chip_pad_x * 2.0;

        let mut total_w = pad_x + dot_diameter + gap + main_w + gap + keycap_w + pad_x;
        if source_w > 0.0 {
            total_w += source_w + gap * 0.75;
        }
        let close_w = if self.hovered { chip_h + gap * 0.5 } else { 0.0 };
        total_w += close_w;
        let pill_h = if is_suggesting {
            (34.0 * scale).round()
        } else {
            (26.0 * scale).round()
        };

        let geom = compute_dock_geometry(
            self.place,
            work_area,
            dpi,
            total_w.ceil() as i32,
            pill_h.ceil() as i32,
        );
        self.middle = (geom.x + geom.width / 2, geom.y + geom.height / 2);
        // Up to the edge, so that it is easy to hit.
        self.close_from = if self.hovered {
            geom.x + geom.width - (close_w + pad_x * 0.5) as i32
        } else {
            i32::MAX
        };

        self.surface.ensure_size(geom.width, geom.height)?;

        let bind_rect = RECT {
            left: 0,
            top: 0,
            right: geom.width,
            bottom: geom.height,
        };
        unsafe {
            self.dc_target
                .BindDC(self.surface.mem_dc, &bind_rect)
                .map_err(|e| CoreError::Render(format!("Dock BindDC failed: {e}")))?;
        }

        let draw_res = unsafe {
            self.dc_target.BeginDraw();
            self.dc_target
                .SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
            self.dc_target.Clear(Some(&D2D1_COLOR_F {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            }));

            let w = geom.width as f32;
            let h = geom.height as f32;
            let radius = (h - 2.0) * 0.5;

            let outer_rect = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: 0.5,
                    top: 0.5,
                    right: (w - 0.5).max(1.0),
                    bottom: (h - 0.5).max(1.0),
                },
                radiusX: radius,
                radiusY: radius,
            };

            let bg_brush = self.create_brush(palette.bg)?;
            let border_brush = self.create_brush(palette.border)?;
            let inner_brush = self.create_brush(palette.inner_highlight)?;
            self.dc_target.FillRoundedRectangle(&outer_rect, &bg_brush);
            self.dc_target
                .DrawRoundedRectangle(&outer_rect, &border_brush, (1.0 * scale).max(1.0), None);

            let inner_rect = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: 1.5,
                    top: 1.5,
                    right: (w - 1.5).max(2.0),
                    bottom: (h - 1.5).max(2.0),
                },
                radiusX: (radius - 1.0).max(2.0),
                radiusY: (radius - 1.0).max(2.0),
            };
            self.dc_target
                .DrawRoundedRectangle(&inner_rect, &inner_brush, 1.0, None);

            // Glowing status dot
            let dot_cx = pad_x + dot_diameter * 0.5;
            let dot_cy = h * 0.5;
            let glow_brush = self.create_brush(palette.dot_glow)?;
            let dot_brush = self.create_brush(palette.dot_core)?;
            self.dc_target.FillEllipse(
                &D2D1_ELLIPSE {
                    point: D2D_POINT_2F { x: dot_cx, y: dot_cy },
                    radiusX: dot_diameter * 0.88,
                    radiusY: dot_diameter * 0.88,
                },
                &glow_brush,
            );
            self.dc_target.FillEllipse(
                &D2D1_ELLIPSE {
                    point: D2D_POINT_2F { x: dot_cx, y: dot_cy },
                    radiusX: dot_diameter * 0.45,
                    radiusY: dot_diameter * 0.45,
                },
                &dot_brush,
            );

            // Primary text (suggestion preview or idle status)
            let mut cursor_x = pad_x + dot_diameter + gap;
            let text_brush = self.create_brush(if is_suggesting {
                palette.text_primary
            } else {
                palette.text_muted
            })?;
            let text_y = ((h - main_h) * 0.5).max(1.0);
            self.dc_target.DrawTextLayout(
                D2D_POINT_2F {
                    x: cursor_x,
                    y: text_y,
                },
                &main_layout,
                &text_brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );
            cursor_x += main_w + gap;

            // Optional source pill (e.g. "Kumru", "Stil")
            if let (Some(src_layout), Some(src_metrics)) = (&source_layout, &source_metrics) {
                let chip_y = ((h - chip_h) * 0.5).max(2.0);
                let src_rr = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: cursor_x,
                        top: chip_y,
                        right: cursor_x + source_w,
                        bottom: chip_y + chip_h,
                    },
                    radiusX: chip_h * 0.5,
                    radiusY: chip_h * 0.5,
                };
                let src_bg_brush = self.create_brush(palette.source_bg)?;
                let src_txt_brush = self.create_brush(palette.source_text)?;
                self.dc_target.FillRoundedRectangle(&src_rr, &src_bg_brush);
                let src_text_x = cursor_x + (source_w - src_metrics.widthIncludingTrailingWhitespace) * 0.5;
                let src_text_y = chip_y + (chip_h - src_metrics.height) * 0.5;
                self.dc_target.DrawTextLayout(
                    D2D_POINT_2F {
                        x: src_text_x,
                        y: src_text_y,
                    },
                    src_layout,
                    &src_txt_brush,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                );
                cursor_x += source_w + gap * 0.75;
            }

            // Accept keycap badge
            let badge_y = ((h - chip_h) * 0.5).max(2.0);
            let badge_rr = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: cursor_x,
                    top: badge_y,
                    right: (cursor_x + keycap_w).min(w - pad_x * 0.5),
                    bottom: badge_y + chip_h,
                },
                radiusX: chip_h * 0.5,
                radiusY: chip_h * 0.5,
            };
            let badge_bg_brush = self.create_brush(palette.badge_bg)?;
            let badge_border_brush = self.create_brush(palette.badge_border)?;
            let badge_txt_brush = self.create_brush(palette.badge_text)?;
            self.dc_target
                .FillRoundedRectangle(&badge_rr, &badge_bg_brush);
            self.dc_target.DrawRoundedRectangle(
                &badge_rr,
                &badge_border_brush,
                (1.0 * scale).max(1.0),
                None,
            );

            let badge_text_x =
                cursor_x + (keycap_w - keycap_metrics.widthIncludingTrailingWhitespace) * 0.5;
            let badge_text_y = badge_y + (chip_h - keycap_metrics.height) * 0.5;
            self.dc_target.DrawTextLayout(
                D2D_POINT_2F {
                    x: badge_text_x,
                    y: badge_text_y,
                },
                &keycap_layout,
                &badge_txt_brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );

            if self.hovered {
                let (cx, cy) = (cursor_x + keycap_w + gap * 0.5 + chip_h * 0.5, h * 0.5);
                let r = chip_h * 0.5;
                let circle = D2D1_ELLIPSE { point: D2D_POINT_2F { x: cx, y: cy }, radiusX: r, radiusY: r };
                self.dc_target.FillEllipse(&circle, &badge_bg_brush);
                let arm = chip_h * 0.19;
                for (dx, dy) in [(arm, arm), (arm, -arm)] {
                    self.dc_target.DrawLine(
                        D2D_POINT_2F { x: cx - dx, y: cy - dy },
                        D2D_POINT_2F { x: cx + dx, y: cy + dy },
                        &badge_txt_brush,
                        (1.4 * scale).max(1.0),
                        None,
                    );
                }
            }

            self.dc_target.EndDraw(None, None)
        };

        if let Err(err) = draw_res {
            if err.code() == D2DERR_RECREATE_TARGET {
                warn!("Dock Direct2D target lost; recreating");
                self.dc_target = create_dc_render_target(&self.d2d_factory)?;
            } else {
                return Err(CoreError::Render(format!("Dock EndDraw failed: {err}")));
            }
        }

        self.present_layered(geom.x, geom.y, geom.width, geom.height)
    }

    fn present_layered(
        &mut self,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), CoreError> {
        let dst_pt = POINT { x, y };
        let size = SIZE {
            cx: width,
            cy: height,
        };
        let src_pt = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };

        unsafe {
            UpdateLayeredWindow(
                self.hwnd,
                None,
                Some(&dst_pt),
                Some(&size),
                self.surface.mem_dc,
                Some(&src_pt),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
            .map_err(|e| CoreError::Render(format!("Dock UpdateLayeredWindow failed: {e}")))?;

            let _ = SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            if !self.visible {
                let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                self.visible = true;
            }
        }
        Ok(())
    }

    fn create_text_format(
        &self,
        font_size_px: f32,
        weight: DWRITE_FONT_WEIGHT,
    ) -> Result<IDWriteTextFormat, CoreError> {
        let fmt = unsafe {
            self.dwrite_factory.CreateTextFormat(
                DEFAULT_FONT_FAMILY,
                None,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                font_size_px.max(8.0),
                TURKISH_LOCALE,
            )
        }
        .map_err(|e| CoreError::Render(format!("Dock CreateTextFormat failed: {e}")))?;

        unsafe {
            let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        }
        Ok(fmt)
    }

    fn create_text_layout(
        &self,
        text: &str,
        format: &IDWriteTextFormat,
        max_w: f32,
        max_h: f32,
    ) -> Result<IDWriteTextLayout, CoreError> {
        let wide = HSTRING::from(text);
        unsafe {
            self.dwrite_factory
                .CreateTextLayout(wide.as_wide(), format, max_w, max_h)
        }
        .map_err(|e| CoreError::Render(format!("Dock CreateTextLayout failed: {e}")))
    }

    fn create_brush(&self, color: ColorRgba) -> Result<ID2D1SolidColorBrush, CoreError> {
        let d2d_color = D2D1_COLOR_F {
            r: color.r,
            g: color.g,
            b: color.b,
            a: color.a,
        };
        unsafe { self.dc_target.CreateSolidColorBrush(&d2d_color, None) }
            .map_err(|e| CoreError::Render(format!("Dock CreateSolidColorBrush failed: {e}")))
    }
}

impl Drop for DockUiState {
    fn drop(&mut self) {
        self.hide_window();
        if !self.hwnd.is_invalid() {
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
            self.hwnd = HWND::default();
        }
    }
}

fn dock_thread_main(
    rx: Receiver<DockCmd>,
    init_tx: Sender<Result<isize, CoreError>>,
    initial: DockState,
    place: DockPlace,
    events: Sender<DockEvent>,
) {
    let _com = match ComGuard::init() {
        Ok(guard) => guard,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let mut ui = match DockUiState::new(place) {
        Ok(state) => state,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    let hwnd_raw = ui.hwnd.0 as isize;
    let mut shown = initial;
    ui.redraw(&shown);
    let _ = init_tx.send(Ok(hwnd_raw));

    let mut msg = MSG::default();
    loop {
        let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
        if ret.0 <= 0 {
            break;
        }
        if msg.message == WM_APP_DOCK_QUEUE {
            let mut latest: Option<DockState> = None;
            let mut shutdown = false;
            while let Ok(cmd) = rx.try_recv() {
                match cmd {
                    DockCmd::Update(s) => latest = Some(*s),
                    DockCmd::Shutdown => {
                        shutdown = true;
                        break;
                    }
                }
            }
            if shutdown {
                ui.hide_window();
                break;
            }
            if let Some(state) = latest {
                shown = state;
                ui.redraw(&shown);
            }
            continue;
        }
        if msg.hwnd == ui.hwnd {
            if let Some(event) = ui.on_mouse(&msg, &shown) {
                let _ = events.send(event);
            }
        }
        unsafe {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

fn create_dc_render_target(factory: &ID2D1Factory) -> Result<ID2D1DCRenderTarget, CoreError> {
    let props = D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
        usage: D2D1_RENDER_TARGET_USAGE_NONE,
        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
    };
    unsafe { factory.CreateDCRenderTarget(&props) }
        .map_err(|e| CoreError::Render(format!("Dock CreateDCRenderTarget failed: {e}")))
}

fn measure_layout(layout: &IDWriteTextLayout) -> Result<DWRITE_TEXT_METRICS, CoreError> {
    let mut metrics = DWRITE_TEXT_METRICS::default();
    unsafe { layout.GetMetrics(&mut metrics) }
        .map_err(|e| CoreError::Render(format!("Dock GetMetrics failed: {e}")))?;
    Ok(metrics)
}

/// Of the monitor `place` is on or nearest to, else of the primary one.
fn query_work_area_and_dpi(place: DockPlace) -> (Rect, u32) {
    let (pt, fallback) = match place {
        Some((x, y)) => (POINT { x, y }, MONITOR_DEFAULTTONEAREST),
        None => (POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY),
    };
    let hmon = unsafe { MonitorFromPoint(pt, fallback) };
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let work_area = if unsafe { GetMonitorInfoW(hmon, &mut info) }.as_bool() {
        let rc = info.rcWork;
        Rect::new(rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top)
    } else {
        Rect::new(0, 0, 1920, 1040)
    };

    let mut dpi_x: u32 = 96;
    let mut dpi_y: u32 = 96;
    let dpi = if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }.is_ok()
        && dpi_x >= 96
    {
        dpi_x
    } else {
        96
    };
    (work_area, dpi)
}

fn register_dock_class(hinstance: HINSTANCE) -> Result<(), CoreError> {
    let res = DOCK_CLASS_REGISTERED.get_or_init(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS,
            hCursor: unsafe { LoadCursorW(None, IDC_SIZEALL) }.unwrap_or_default(),
            lpfnWndProc: Some(dock_wnd_proc),
            hInstance: hinstance,
            lpszClassName: DOCK_CLASS_NAME,
            ..Default::default()
        };
        let atom = unsafe { RegisterClassExW(&wc) };
        if atom == 0 {
            let err = windows_core::Error::from_win32();
            if err.code() != ERROR_CLASS_ALREADY_EXISTS.to_hresult() {
                return Err(format!("RegisterClassExW(dock) failed: {err}"));
            }
        }
        Ok(())
    });

    match res {
        Ok(()) => Ok(()),
        Err(msg) => Err(CoreError::Render(msg.clone())),
    }
}

fn create_dock_window() -> Result<HWND, CoreError> {
    let hmodule = unsafe { GetModuleHandleW(None) }
        .map_err(|e| CoreError::Render(format!("GetModuleHandleW failed: {e}")))?;
    let hinstance: HINSTANCE = hmodule.into();
    register_dock_class(hinstance)?;

    let ex_style = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    let hwnd = unsafe {
        CreateWindowExW(
            ex_style,
            DOCK_CLASS_NAME,
            w!("TrAutocompleteDock"),
            WS_POPUP,
            0,
            0,
            1,
            1,
            None,
            None,
            hinstance,
            None,
        )
    }
    .map_err(|e| CoreError::Render(format!("CreateWindowExW(dock) failed: {e}")))?;

    Ok(hwnd)
}

unsafe extern "system" fn dock_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_NCHITTEST => LRESULT(HTCLIENT as isize),
        WM_ERASEBKGND => LRESULT(1),
        WM_SETFOCUS => LRESULT(0),
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_geometry_centers_horizontally_above_taskbar() {
        let work = Rect::new(0, 0, 1920, 1040);
        let geom = compute_dock_geometry(None, work, 96, 220, 32);
        assert_eq!(geom.x, (1920 - 220) / 2);
        assert_eq!(geom.y, 1040 - 32 - 14);
        assert_eq!(geom.width, 220);
        assert_eq!(geom.height, 32);
    }

    #[test]
    fn dock_geometry_scales_margin_with_dpi() {
        let work = Rect::new(0, 0, 2560, 1392);
        let geom = compute_dock_geometry(None, work, 144, 300, 48);
        assert_eq!(geom.y, 1392 - 48 - 21);
        assert_eq!(geom.dpi, 144);
    }

    #[test]
    fn a_moved_dock_grows_around_its_middle_and_stays_on_the_screen() {
        let work = Rect::new(-1920, 0, 1920, 1040);
        let small = compute_dock_geometry(Some((-900, 300)), work, 96, 200, 26);
        let large = compute_dock_geometry(Some((-900, 300)), work, 96, 400, 34);
        assert_eq!((small.x, small.y), (-1000, 287));
        assert_eq!((large.x, large.y), (-1100, 283));
        // Dragged beyond the corner, or its monitor is gone.
        let corner = compute_dock_geometry(Some((5000, 5000)), work, 96, 200, 26);
        assert_eq!((corner.x, corner.y), (-200, 1014));
        let other = compute_dock_geometry(Some((-5000, -50)), work, 96, 200, 26);
        assert_eq!((other.x, other.y), (-1920, 0));
    }

    #[test]
    fn the_light_engine_is_not_named() {
        let light = DockState { ai_backend_label: String::new(), ..DockState::default() };
        assert_eq!(light.idle_text(), "TR Flow");
        assert_eq!(DockState { ai_active: false, ..DockState::default() }.idle_text(), "TR Flow");
        assert_eq!(DockState::default().idle_text(), "TR · Kumru");
        let large = DockState { ai_backend_label: "TRFlow-Bilge-5B WSP".into(), ..DockState::default() };
        assert_eq!(large.idle_text(), "TR · Bilge-5B WSP");
    }

    #[test]
    fn truncate_dock_preview_respects_unicode_boundaries() {
        let s = "teşekkürler görüşmek üzere yarın öğleden sonra";
        let truncated = truncate_dock_preview(s, 18);
        assert_eq!(truncated.chars().count(), 18);
        assert!(truncated.ends_with('…'));
        assert_eq!(truncate_dock_preview("merhaba", 18), "merhaba");
    }
}
