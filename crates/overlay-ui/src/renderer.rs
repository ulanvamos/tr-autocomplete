//! Direct2D + DirectWrite per-pixel alpha layered Win32 overlay renderer.
//!
//! Uses a dedicated UI thread with a hidden click-through non-activating `WS_EX_LAYERED`
//! window, `ID2D1DCRenderTarget` bound to a 32-bit premultiplied DIBSection, and
//! `UpdateLayeredWindow` for crisp, artifact-free transparency on Windows 10/11 without
//! ever calling `GetDC`/`GetPixel` or stealing input focus.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use thiserror::Error;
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
    D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_DEFAULT,
    D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_METRICS, DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetMonitorInfoW,
    MonitorFromPoint, SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER,
    BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITORINFO,
    MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, PostMessageW,
    RegisterClassExW, SetWindowPos, ShowWindow, TranslateMessage, UpdateLayeredWindow, CS_HREDRAW,
    CS_VREDRAW, HTTRANSPARENT, HWND_TOPMOST, MA_NOACTIVATE, MSG, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WM_APP, WM_ERASEBKGND,
    WM_MOUSEACTIVATE, WM_NCHITTEST, WM_SETFOCUS, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use core_types::{CoreError, OverlayRenderer, Rect, RenderCommand, RenderMode};

use crate::layout::{
    compute_overlay_geometry_with_badge, list_rows, refine_geometry_with_measured_size,
    DEFAULT_ACCEPT_BADGE_LABEL, MAX_INLINE_FONT_HEIGHT_PX, MIN_INLINE_FONT_HEIGHT_PX,
};
use crate::theme::{ColorRgba, ThemeColors, ThemeResolver};

const OVERLAY_CLASS_NAME: PCWSTR = w!("TrAutocompleteOverlayWindowClass");
const WM_APP_PROCESS_QUEUE: u32 = WM_APP + 1;
const DEFAULT_FONT_FAMILY: PCWSTR = w!("Segoe UI");
const TURKISH_LOCALE: PCWSTR = w!("tr-TR");

static CLASS_REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();

/// Internal renderer errors converted into [`CoreError::Render`].
#[derive(Debug, Error)]
enum RendererError {
    #[error("Win32 API `{op}` failed: {detail}")]
    Win32 { op: &'static str, detail: String },

    #[error("Direct2D/DirectWrite `{op}` failed: {source}")]
    Com {
        op: &'static str,
        #[source]
        source: windows_core::Error,
    },

    #[error("overlay UI thread terminated unexpectedly")]
    ThreadDisconnected,
}

impl From<RendererError> for CoreError {
    fn from(err: RendererError) -> Self {
        CoreError::Render(err.to_string())
    }
}

enum UiRequest {
    Render(Box<RenderCommand>),
    Hide,
    SetBadgeLabel(String),
    Shutdown,
}

/// Hardware-accelerated Direct2D + DirectWrite click-through layered overlay renderer.
///
/// Owns a dedicated Win32 UI thread so COM initialization, `HWND` message pumping,
/// `UpdateLayeredWindow`, and `DestroyWindow` all execute on their creating thread while
/// keeping `Direct2DOverlayRenderer` safely [`Send`].
pub struct Direct2DOverlayRenderer {
    tx: Sender<UiRequest>,
    hwnd_raw: isize,
    badge_label: String,
    visible: bool,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for Direct2DOverlayRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Direct2DOverlayRenderer")
            .field("hwnd_raw", &self.hwnd_raw)
            .field("badge_label", &self.badge_label)
            .field("worker_active", &self.worker.is_some())
            .finish()
    }
}

impl Direct2DOverlayRenderer {
    /// Creates and initializes the hidden click-through layered overlay window,
    /// Direct2D factory/DC render target, and DirectWrite factory on a dedicated UI thread.
    pub fn new() -> Result<Self, CoreError> {
        let (cmd_tx, cmd_rx) = unbounded::<UiRequest>();
        let (init_tx, init_rx) = bounded::<Result<isize, CoreError>>(1);

        let worker = thread::Builder::new()
            .name("overlay-ui".to_string())
            .spawn(move || {
                ui_thread_main(cmd_rx, init_tx);
            })
            .map_err(|e| {
                CoreError::Render(format!("failed to spawn overlay-ui worker thread: {e}"))
            })?;

        match init_rx.recv() {
            Ok(Ok(hwnd_raw)) => Ok(Self {
                tx: cmd_tx,
                hwnd_raw,
                badge_label: DEFAULT_ACCEPT_BADGE_LABEL.to_string(),
                visible: false,
                worker: Some(worker),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(RendererError::ThreadDisconnected.into())
            }
        }
    }

    /// Updates the floating pill keycap badge label (e.g. `"→"`, `"Ctrl+Space"`, `"Tab ⇥"`,
    /// `"Tab / →"`). Takes effect on the next render without restarting the UI thread.
    pub fn set_badge_label(&mut self, label: &str) {
        let effective = if label.trim().is_empty() {
            DEFAULT_ACCEPT_BADGE_LABEL
        } else {
            label
        };
        self.badge_label = effective.to_string();
        let _ = self.tx.send(UiRequest::SetBadgeLabel(self.badge_label.clone()));
        self.wake_ui_thread();
    }

    /// Returns the currently configured floating pill keycap badge label.
    #[must_use]
    pub fn badge_label(&self) -> &str {
        &self.badge_label
    }

    fn wake_ui_thread(&self) {
        if self.hwnd_raw != 0 {
            let hwnd = HWND(self.hwnd_raw as *mut c_void);
            // SAFETY: `PostMessageW` is documented thread-safe for posting custom `WM_APP`
            // messages to an existing window on another thread.
            let _ = unsafe { PostMessageW(hwnd, WM_APP_PROCESS_QUEUE, WPARAM(0), LPARAM(0)) };
        }
    }
}

impl OverlayRenderer for Direct2DOverlayRenderer {
    fn render(&mut self, cmd: &RenderCommand) -> Result<(), CoreError> {
        if cmd.mode == RenderMode::Suppressed || cmd.suggestion.is_none() || cmd.caret.rect.is_none() {
            return self.hide();
        }
        self.tx
            .send(UiRequest::Render(Box::new(cmd.clone())))
            .map_err(|_| CoreError::from(RendererError::ThreadDisconnected))?;
        self.visible = true;
        self.wake_ui_thread();
        Ok(())
    }

    fn hide(&mut self) -> Result<(), CoreError> {
        // Fast-path: never wake the UI thread or context-switch when overlay is already hidden!
        if !self.visible {
            return Ok(());
        }
        self.tx
            .send(UiRequest::Hide)
            .map_err(|_| CoreError::from(RendererError::ThreadDisconnected))?;
        self.visible = false;
        self.wake_ui_thread();
        Ok(())
    }
}

impl Drop for Direct2DOverlayRenderer {
    fn drop(&mut self) {
        let _ = self.tx.send(UiRequest::Shutdown);
        self.wake_ui_thread();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// RAII guard for apartment-threaded COM initialization on the UI thread.
struct ComGuard {
    initialized: bool,
}

impl ComGuard {
    fn init() -> Result<Self, RendererError> {
        // SAFETY: Called once at UI thread startup before creating COM interfaces.
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self { initialized: true })
        } else {
            Err(RendererError::Com {
                op: "CoInitializeEx",
                source: windows_core::Error::from(hr),
            })
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.initialized {
            // SAFETY: Matches successful `CoInitializeEx` on the same thread after all COM
            // objects have been dropped.
            unsafe { CoUninitialize() };
        }
    }
}

/// Offscreen 32-bit premultiplied BGRA DIBSection selected into a memory DC for
/// Direct2D `ID2D1DCRenderTarget` + `UpdateLayeredWindow`.
///
/// Uses 64-px bucketed high-water-mark capacity so width changes during typing/prefix-consumption
/// reuse the existing GDI DIBSection without kernel `CreateDIBSection`/`DeleteObject` churn.
struct SurfaceBuffer {
    mem_dc: HDC,
    bitmap: HBITMAP,
    original_obj: HGDIOBJ,
    bits: *mut u8,
    width: i32,
    height: i32,
    cap_width: i32,
    cap_height: i32,
}

impl SurfaceBuffer {
    fn new() -> Result<Self, RendererError> {
        // SAFETY: `CreateCompatibleDC(HDC::default())` allocates a screen-compatible memory
        // DC without calling `GetDC` or sampling screen pixels.
        let mem_dc = unsafe { CreateCompatibleDC(HDC::default()) };
        if mem_dc.is_invalid() {
            return Err(RendererError::Win32 {
                op: "CreateCompatibleDC",
                detail: windows_core::Error::from_win32().to_string(),
            });
        }
        Ok(Self {
            mem_dc,
            bitmap: HBITMAP::default(),
            original_obj: HGDIOBJ::default(),
            bits: std::ptr::null_mut(),
            width: 0,
            height: 0,
            cap_width: 0,
            cap_height: 0,
        })
    }

    fn ensure_size(&mut self, width: i32, height: i32) -> Result<(), RendererError> {
        let width = width.max(1);
        let height = height.max(1);

        // Reuse existing DIBSection whenever active dimensions fit within capacity (and aren't >4x oversized).
        let fits = !self.bitmap.is_invalid()
            && width <= self.cap_width
            && height <= self.cap_height
            && self.cap_width <= width.saturating_mul(4).max(256)
            && self.cap_height <= height.saturating_mul(4).max(128);
        if fits {
            self.width = width;
            self.height = height;
            return Ok(());
        }

        let cap_w = ((width + 63) & !63).max(64);
        let cap_h = ((height + 63) & !63).max(64);

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: cap_w,
                // Negative height produces a top-down DIB matching Direct2D's coordinate origin.
                biHeight: -cap_h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `bmi` is fully initialized; `bits_ptr` receives the DIB pixel buffer owned
        // by the returned `HBITMAP`.
        let new_bitmap = unsafe {
            CreateDIBSection(
                self.mem_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits_ptr,
                None,
                0,
            )
        }
        .map_err(|e| RendererError::Win32 {
            op: "CreateDIBSection",
            detail: e.to_string(),
        })?;

        if new_bitmap.is_invalid() || bits_ptr.is_null() {
            if !new_bitmap.is_invalid() {
                unsafe {
                    let _ = DeleteObject(new_bitmap);
                }
            }
            return Err(RendererError::Win32 {
                op: "CreateDIBSection",
                detail: "returned null bitmap or bits pointer".into(),
            });
        }

        // SAFETY: Selecting `new_bitmap` into `self.mem_dc` returns the previously selected
        // object. On first allocation we retain the stock bitmap in `original_obj` for clean
        // restoration on drop; on subsequent resizes we delete the replaced DIBSection.
        let prev = unsafe { SelectObject(self.mem_dc, new_bitmap) };
        if self.bitmap.is_invalid() {
            self.original_obj = prev;
        } else {
            unsafe {
                let _ = DeleteObject(self.bitmap);
            }
        }

        self.bitmap = new_bitmap;
        self.bits = bits_ptr.cast::<u8>();
        self.width = width;
        self.height = height;
        self.cap_width = cap_w;
        self.cap_height = cap_h;
        Ok(())
    }
}

impl Drop for SurfaceBuffer {
    fn drop(&mut self) {
        // SAFETY: Restores original GDI object before deleting our DIBSection and memory DC.
        unsafe {
            if !self.original_obj.is_invalid() {
                let _ = SelectObject(self.mem_dc, self.original_obj);
            }
            if !self.bitmap.is_invalid() {
                let _ = DeleteObject(self.bitmap);
            }
            if !self.mem_dc.is_invalid() {
                let _ = DeleteDC(self.mem_dc);
            }
        }
    }
}

#[inline]
fn d2d_color(c: ColorRgba) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: c.r,
        g: c.g,
        b: c.b,
        a: c.a,
    }
}

#[derive(Clone, PartialEq, Eq)]
struct TextFormatKey {
    family: Option<String>,
    size_bits: u32,
    weight: i32,
}

struct UiThreadState {
    hwnd: HWND,
    d2d_factory: ID2D1Factory,
    dc_target: ID2D1DCRenderTarget,
    /// Single reusable D2D solid color brush (updated via `SetColor`, recreated on target loss).
    solid_brush: ID2D1SolidColorBrush,
    dwrite_factory: IDWriteFactory,
    /// Tiny LRU cache of `IDWriteTextFormat` objects so typing never recreates COM text formats.
    format_cache: Vec<(TextFormatKey, IDWriteTextFormat)>,
    surface: SurfaceBuffer,
    theme_resolver: ThemeResolver,
    badge_label: String,
    visible: bool,
}

impl UiThreadState {
    fn new() -> Result<Self, RendererError> {
        let hwnd = create_overlay_window()?;

        let d2d_factory: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }.map_err(
                |source| RendererError::Com {
                    op: "D2D1CreateFactory",
                    source,
                },
            )?;

        let dc_target = create_dc_render_target(&d2d_factory)?;
        let solid_brush = create_solid_brush(&dc_target, ColorRgba::from_u8(0, 0, 0, 255))?;

        let dwrite_factory: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.map_err(|source| {
                RendererError::Com {
                    op: "DWriteCreateFactory",
                    source,
                }
            })?;

        let surface = SurfaceBuffer::new()?;

        Ok(Self {
            hwnd,
            d2d_factory,
            dc_target,
            solid_brush,
            dwrite_factory,
            format_cache: Vec::with_capacity(8),
            surface,
            theme_resolver: ThemeResolver::new(),
            badge_label: DEFAULT_ACCEPT_BADGE_LABEL.to_string(),
            visible: false,
        })
    }

    /// Drains all pending requests, coalescing bursty `Render` / `Hide` commands so fast typing
    /// only paints the single newest state.
    fn drain_commands(&mut self, rx: &Receiver<UiRequest>) -> bool {
        let mut latest_cmd: Option<Option<Box<RenderCommand>>> = None; // Some(Some(cmd))=Render, Some(None)=Hide
        let mut should_shutdown = false;

        while let Ok(req) = rx.try_recv() {
            match req {
                UiRequest::Render(cmd) => {
                    latest_cmd = Some(Some(cmd));
                }
                UiRequest::Hide => {
                    latest_cmd = Some(None);
                }
                UiRequest::SetBadgeLabel(label) => {
                    self.badge_label = if label.trim().is_empty() {
                        DEFAULT_ACCEPT_BADGE_LABEL.to_string()
                    } else {
                        label
                    };
                }
                UiRequest::Shutdown => {
                    self.hide_window();
                    should_shutdown = true;
                    break;
                }
            }
        }

        if !should_shutdown {
            match latest_cmd {
                Some(Some(cmd)) => {
                    if let Err(err) = self.render_command(&cmd) {
                        debug!(error = %err, "Overlay render failed");
                    }
                }
                Some(None) => self.hide_window(),
                None => {}
            }
        }
        should_shutdown
    }

    fn hide_window(&mut self) {
        if self.visible {
            // SAFETY: `self.hwnd` is valid and owned by this UI thread.
            unsafe {
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
            self.visible = false;
        }
    }

    fn render_command(&mut self, cmd: &RenderCommand) -> Result<(), RendererError> {
        if cmd.mode == RenderMode::Suppressed {
            self.hide_window();
            return Ok(());
        }

        let Some(suggestion) = cmd.suggestion.as_ref() else {
            self.hide_window();
            return Ok(());
        };

        let display = suggestion.display_text();
        if display.is_empty() {
            self.hide_window();
            return Ok(());
        }

        let Some(caret_rect) = cmd.caret.rect else {
            self.hide_window();
            return Ok(());
        };

        let (monitor_bounds, dpi) = query_monitor_work_area_and_dpi(caret_rect);
        let Some(mut geom) =
            compute_overlay_geometry_with_badge(cmd, monitor_bounds, dpi, &self.badge_label)
        else {
            self.hide_window();
            return Ok(());
        };

        let theme = self.theme_resolver.resolve_palette(cmd.caret.is_dark_theme);

        match cmd.mode {
            RenderMode::Suppressed => {
                self.hide_window();
                Ok(())
            }
            RenderMode::InlineGhost => {
                let font_size = cmd
                    .caret
                    .font_height_px
                    .filter(|h| h.is_finite() && *h > 0.0)
                    .unwrap_or_else(|| caret_rect.height.max(12) as f32)
                    .clamp(MIN_INLINE_FONT_HEIGHT_PX, MAX_INLINE_FONT_HEIGHT_PX);

                let text_format = self.create_text_format(
                    cmd.caret.font_family.as_deref(),
                    font_size,
                    DWRITE_FONT_WEIGHT_NORMAL,
                )?;
                let layout = self.create_text_layout(display, &text_format, 4096.0, 256.0)?;
                let metrics = measure_layout(&layout)?;

                let scale = geom.dpi as f32 / 96.0;
                let pad_right = (8.0 * scale).ceil() as i32;
                let measured_w = (metrics.widthIncludingTrailingWhitespace.ceil() as i32)
                    .saturating_add(pad_right)
                    .max(1);
                let measured_h = (metrics.height.ceil() as i32)
                    .max(caret_rect.height)
                    .max(12);

                refine_geometry_with_measured_size(
                    &mut geom,
                    caret_rect,
                    font_size,
                    measured_w,
                    measured_h,
                    monitor_bounds,
                );

                self.draw_inline_ghost(&geom, &layout, &metrics, &theme)?;
                self.present_layered(geom.x, geom.y, geom.width, geom.height)
            }
            RenderMode::FloatingPill if !cmd.list.is_empty() => {
                self.render_list(cmd, geom, caret_rect, monitor_bounds, &theme)
            }
            RenderMode::FloatingPill => {
                let scale = geom.dpi as f32 / 96.0;
                let pill_font_px = 13.5 * scale;
                let badge_font_px = 11.5 * scale;

                let text_format =
                    self.create_text_format(None, pill_font_px, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
                let badge_format =
                    self.create_text_format(None, badge_font_px, DWRITE_FONT_WEIGHT_MEDIUM)?;

                let text_layout = self.create_text_layout(display, &text_format, 2048.0, 128.0)?;
                let badge_layout =
                    self.create_text_layout(&self.badge_label, &badge_format, 512.0, 64.0)?;

                let text_metrics = measure_layout(&text_layout)?;
                let badge_metrics = measure_layout(&badge_layout)?;

                let pad_x = (10.0 * scale).round();
                let pad_y = (6.0 * scale).round();
                let gap_x = (10.0 * scale).round();
                let badge_pad_x = (6.0 * scale).round();
                let badge_pad_y = (2.5 * scale).round();

                let text_w = text_metrics.widthIncludingTrailingWhitespace.ceil();
                let text_h = text_metrics.height.ceil();
                let badge_text_w = badge_metrics.widthIncludingTrailingWhitespace.ceil();
                let badge_text_h = badge_metrics.height.ceil();

                let badge_w = badge_text_w + badge_pad_x * 2.0;
                let badge_h = (badge_text_h + badge_pad_y * 2.0).max(18.0 * scale);
                let content_h = text_h.max(badge_h);

                let measured_w = (pad_x * 2.0 + text_w + gap_x + badge_w)
                    .ceil()
                    .max(72.0 * scale) as i32;
                let measured_h = (pad_y * 2.0 + content_h).ceil().max(26.0 * scale) as i32;

                refine_geometry_with_measured_size(
                    &mut geom,
                    caret_rect,
                    pill_font_px,
                    measured_w,
                    measured_h,
                    monitor_bounds,
                );

                let pill_layout = PillDrawLayout {
                    scale,
                    pad_x,
                    text_w,
                    text_h,
                    gap_x,
                    badge_w,
                    badge_h,
                    badge_text_w,
                    badge_text_h,
                };

                self.draw_floating_pill(&geom, &text_layout, &badge_layout, &pill_layout, &theme)?;
                self.present_layered(geom.x, geom.y, geom.width, geom.height)
            }
        }
    }

    /// Draws the open list of alternatives: one row each, the selected one marked and with the key
    /// that accepts it.
    fn render_list(
        &mut self,
        cmd: &RenderCommand,
        mut geom: crate::layout::OverlayGeometry,
        caret_rect: Rect,
        monitor_bounds: Option<Rect>,
        theme: &ThemeColors,
    ) -> Result<(), RendererError> {
        let scale = geom.dpi as f32 / 96.0;
        let font_px = 13.5 * scale;
        let format = self.create_text_format(None, font_px, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
        let badge_format =
            self.create_text_format(None, 11.5 * scale, DWRITE_FONT_WEIGHT_MEDIUM)?;
        let badge = self.create_text_layout(&self.badge_label, &badge_format, 512.0, 64.0)?;
        let badge_size = measure_layout(&badge)?;

        let mut rows = Vec::with_capacity(cmd.list.len());
        let (mut text_w, mut text_h) = (0.0_f32, badge_size.height);
        for (index, word) in list_rows(cmd) {
            let layout = self.create_text_layout(word, &format, 2048.0, 128.0)?;
            let size = measure_layout(&layout)?;
            text_w = text_w.max(size.widthIncludingTrailingWhitespace);
            text_h = text_h.max(size.height);
            rows.push((index == cmd.selected, layout, size.height));
        }

        // Around the rows, inside a row at its sides and above and below its text.
        let (edge, pad_x, pad_y) = (4.0 * scale, 8.0 * scale, 4.0 * scale);
        let badge_w = badge_size.widthIncludingTrailingWhitespace;
        let row_h = (text_h + pad_y * 2.0).ceil();
        let width = (edge * 2.0 + pad_x * 2.0 + text_w + 14.0 * scale + badge_w).ceil();
        let height = (edge * 2.0 + row_h * rows.len() as f32).ceil();
        refine_geometry_with_measured_size(
            &mut geom,
            caret_rect,
            font_px,
            width as i32,
            height as i32,
            monitor_bounds,
        );

        let rounded = |left: f32, top: f32, right: f32, bottom: f32, radius: f32| D2D1_ROUNDED_RECT {
            rect: D2D_RECT_F { left, top, right, bottom },
            radiusX: radius,
            radiusY: radius,
        };
        self.execute_d2d_frame(geom.width, geom.height, |rt, brush| {
            let frame = rounded(0.5, 0.5, width - 0.5, height - 0.5, 7.0 * scale);
            // SAFETY: `rt` is between `BeginDraw` and `EndDraw`, and `brush`/layouts are valid.
            unsafe {
                brush.SetColor(&d2d_color(theme.pill_background));
                rt.FillRoundedRectangle(&frame, brush);
                brush.SetColor(&d2d_color(theme.pill_border));
                rt.DrawRoundedRectangle(&frame, brush, 1.0, None);
                for (i, (selected, layout, text_height)) in rows.iter().enumerate() {
                    let top = edge + row_h * i as f32;
                    let at = |x: f32, h: f32| D2D_POINT_2F { x, y: top + (row_h - h) * 0.5 };
                    if *selected {
                        let row = rounded(edge, top, width - edge, top + row_h, 4.0 * scale);
                        brush.SetColor(&d2d_color(theme.tab_badge_background));
                        rt.FillRoundedRectangle(&row, brush);
                        brush.SetColor(&d2d_color(theme.tab_badge_text));
                        rt.DrawTextLayout(
                            at(width - edge - pad_x - badge_w, badge_size.height),
                            &badge,
                            brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                        );
                        rt.DrawTextLayout(
                            at(edge + pad_x, *text_height),
                            layout,
                            brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                        );
                    } else {
                        brush.SetColor(&d2d_color(theme.pill_text));
                        rt.DrawTextLayout(
                            at(edge + pad_x, *text_height),
                            layout,
                            brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                        );
                    }
                }
            }
            Ok(())
        })?;
        self.present_layered(geom.x, geom.y, geom.width, geom.height)
    }

    fn create_text_format(
        &mut self,
        font_family: Option<&str>,
        font_size_px: f32,
        weight: DWRITE_FONT_WEIGHT,
    ) -> Result<IDWriteTextFormat, RendererError> {
        let trimmed_family = font_family.map(str::trim).filter(|s| !s.is_empty());
        let key = TextFormatKey {
            family: trimmed_family.map(str::to_owned),
            size_bits: font_size_px.to_bits(),
            weight: weight.0,
        };
        if let Some((_, fmt)) = self.format_cache.iter().find(|(k, _)| *k == key) {
            return Ok(fmt.clone());
        }

        let custom_family = trimmed_family.map(HSTRING::from);
        let family_ptr = match &custom_family {
            Some(h) => PCWSTR(h.as_ptr()),
            None => DEFAULT_FONT_FAMILY,
        };

        // SAFETY: `family_ptr` and `TURKISH_LOCALE` are valid null-terminated UTF-16 strings
        // for the duration of this call.
        let fmt = unsafe {
            self.dwrite_factory.CreateTextFormat(
                family_ptr,
                None,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                font_size_px,
                TURKISH_LOCALE,
            )
        }
        .map_err(|source| RendererError::Com {
            op: "CreateTextFormat",
            source,
        })?;

        unsafe {
            let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        }

        if self.format_cache.len() >= 8 {
            self.format_cache.remove(0);
        }
        self.format_cache.push((key, fmt.clone()));
        Ok(fmt)
    }

    fn create_text_layout(
        &self,
        text: &str,
        format: &IDWriteTextFormat,
        max_width: f32,
        max_height: f32,
    ) -> Result<IDWriteTextLayout, RendererError> {
        let utf16: Vec<u16> = text.encode_utf16().collect();
        // SAFETY: `utf16` slice stays valid for the duration of `CreateTextLayout`.
        unsafe {
            self.dwrite_factory
                .CreateTextLayout(&utf16, format, max_width, max_height)
        }
        .map_err(|source| RendererError::Com {
            op: "CreateTextLayout",
            source,
        })
    }

    fn draw_inline_ghost(
        &mut self,
        geom: &crate::layout::OverlayGeometry,
        layout: &IDWriteTextLayout,
        metrics: &DWRITE_TEXT_METRICS,
        theme: &ThemeColors,
    ) -> Result<(), RendererError> {
        self.execute_d2d_frame(geom.width, geom.height, |rt, brush| {
            let y_offset = ((geom.height as f32 - metrics.height) * 0.5).max(0.0);
            // SAFETY: `rt` is between `BeginDraw` and `EndDraw`, and `layout`/`brush` are valid.
            unsafe {
                brush.SetColor(&d2d_color(theme.ghost_text));
                rt.DrawTextLayout(
                    D2D_POINT_2F { x: 0.0, y: y_offset },
                    layout,
                    brush,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                );
            }
            Ok(())
        })
    }

    fn draw_floating_pill(
        &mut self,
        geom: &crate::layout::OverlayGeometry,
        text_layout: &IDWriteTextLayout,
        badge_layout: &IDWriteTextLayout,
        pl: &PillDrawLayout,
        theme: &ThemeColors,
    ) -> Result<(), RendererError> {
        let width_f = geom.width as f32;
        let height_f = geom.height as f32;

        self.execute_d2d_frame(geom.width, geom.height, |rt, brush| {
            let pill_radius = 7.0 * pl.scale;
            let pill_rect = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: 0.5,
                    top: 0.5,
                    right: (width_f - 0.5).max(1.0),
                    bottom: (height_f - 0.5).max(1.0),
                },
                radiusX: pill_radius,
                radiusY: pill_radius,
            };

            let badge_x = pl.pad_x + pl.text_w + pl.gap_x;
            let badge_y = ((height_f - pl.badge_h) * 0.5).max(1.0);
            let badge_radius = 4.0 * pl.scale;
            let badge_rect = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: badge_x,
                    top: badge_y,
                    right: (badge_x + pl.badge_w).min(width_f - 1.0),
                    bottom: (badge_y + pl.badge_h).min(height_f - 1.0),
                },
                radiusX: badge_radius,
                radiusY: badge_radius,
            };

            let text_y = ((height_f - pl.text_h) * 0.5).max(0.0);
            let badge_text_x = badge_x + ((pl.badge_w - pl.badge_text_w) * 0.5).max(0.0);
            let badge_text_y = badge_y + ((pl.badge_h - pl.badge_text_h) * 0.5).max(0.0);

            // SAFETY: `rt` is actively inside a `BeginDraw`/`EndDraw` pair and `brush`/layouts
            // were created from compatible factories.
            unsafe {
                brush.SetColor(&d2d_color(theme.pill_background));
                rt.FillRoundedRectangle(&pill_rect, brush);
                brush.SetColor(&d2d_color(theme.pill_border));
                rt.DrawRoundedRectangle(&pill_rect, brush, 1.0, None);

                brush.SetColor(&d2d_color(theme.pill_text));
                rt.DrawTextLayout(
                    D2D_POINT_2F {
                        x: pl.pad_x,
                        y: text_y,
                    },
                    text_layout,
                    brush,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                );

                brush.SetColor(&d2d_color(theme.tab_badge_background));
                rt.FillRoundedRectangle(&badge_rect, brush);
                brush.SetColor(&d2d_color(theme.tab_badge_border));
                rt.DrawRoundedRectangle(&badge_rect, brush, 1.0, None);

                brush.SetColor(&d2d_color(theme.tab_badge_text));
                rt.DrawTextLayout(
                    D2D_POINT_2F {
                        x: badge_text_x,
                        y: badge_text_y,
                    },
                    badge_layout,
                    brush,
                    D2D1_DRAW_TEXT_OPTIONS_NONE,
                );
            }

            Ok(())
        })
    }

    fn execute_d2d_frame<F>(
        &mut self,
        width: i32,
        height: i32,
        mut draw: F,
    ) -> Result<(), RendererError>
    where
        F: FnMut(&ID2D1DCRenderTarget, &ID2D1SolidColorBrush) -> Result<(), RendererError>,
    {
        for attempt in 0..2 {
            self.surface.ensure_size(width, height)?;
            let bind_rect = RECT {
                left: 0,
                top: 0,
                right: self.surface.width,
                bottom: self.surface.height,
            };

            // SAFETY: `self.surface.mem_dc` has an active 32bpp premultiplied DIBSection
            // matching `bind_rect`.
            unsafe {
                self.dc_target
                    .BindDC(self.surface.mem_dc, &bind_rect)
                    .map_err(|source| RendererError::Com {
                        op: "ID2D1DCRenderTarget::BindDC",
                        source,
                    })?;

                self.dc_target.BeginDraw();
                self.dc_target.Clear(Some(&D2D1_COLOR_F {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 0.0,
                }));
                // Grayscale AA preserves valid premultiplied alpha on layered windows
                // (ClearType causes color fringes on transparent surfaces).
                self.dc_target
                    .SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
            }

            let draw_result = draw(&self.dc_target, &self.solid_brush);
            let end_result = unsafe { self.dc_target.EndDraw(None, None) };

            draw_result?;

            match end_result {
                Ok(()) => return Ok(()),
                Err(err) if err.code() == D2DERR_RECREATE_TARGET && attempt == 0 => {
                    debug!("Direct2D DC render target lost; recreating");
                    self.dc_target = create_dc_render_target(&self.d2d_factory)?;
                    self.solid_brush =
                        create_solid_brush(&self.dc_target, ColorRgba::from_u8(0, 0, 0, 255))?;
                }
                Err(source) => {
                    return Err(RendererError::Com {
                        op: "ID2D1DCRenderTarget::EndDraw",
                        source,
                    });
                }
            }
        }

        Ok(())
    }

    fn present_layered(
        &mut self,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), RendererError> {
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

        // SAFETY: `self.hwnd` has `WS_EX_LAYERED`, `HDC::default()` specifies the screen DC
        // without calling `GetDC`, and `self.surface.mem_dc` holds our premultiplied DIBSection.
        unsafe {
            UpdateLayeredWindow(
                self.hwnd,
                HDC::default(),
                Some(&dst_pt),
                Some(&size),
                self.surface.mem_dc,
                Some(&src_pt),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
        }
        .map_err(|e| RendererError::Win32 {
            op: "UpdateLayeredWindow",
            detail: e.to_string(),
        })?;

        // SAFETY: `UpdateLayeredWindow` already set the window position and size;
        // only assert `HWND_TOPMOST` and visibility without redundant move/resize passes.
        unsafe {
            if !self.visible {
                let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
            }
            SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        }
        .map_err(|e| RendererError::Win32 {
            op: "SetWindowPos",
            detail: e.to_string(),
        })?;

        self.visible = true;
        Ok(())
    }
}

impl Drop for UiThreadState {
    fn drop(&mut self) {
        if !self.hwnd.is_invalid() {
            // SAFETY: `DestroyWindow` executes on the same UI thread that called `CreateWindowExW`.
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
            self.hwnd = HWND::default();
        }
    }
}

struct PillDrawLayout {
    scale: f32,
    pad_x: f32,
    text_w: f32,
    text_h: f32,
    gap_x: f32,
    badge_w: f32,
    badge_h: f32,
    badge_text_w: f32,
    badge_text_h: f32,
}

fn ui_thread_main(cmd_rx: Receiver<UiRequest>, init_tx: Sender<Result<isize, CoreError>>) {
    let _com = match ComGuard::init() {
        Ok(guard) => guard,
        Err(err) => {
            let _ = init_tx.send(Err(err.into()));
            return;
        }
    };

    let mut state = match UiThreadState::new() {
        Ok(state) => state,
        Err(err) => {
            let _ = init_tx.send(Err(err.into()));
            return;
        }
    };

    let hwnd_raw = state.hwnd.0 as isize;
    if init_tx.send(Ok(hwnd_raw)).is_err() {
        return;
    }

    let mut msg = MSG::default();
    loop {
        // SAFETY: Standard Win32 message pump for the UI thread's own message queue.
        let status = unsafe { GetMessageW(&mut msg, HWND::default(), 0, 0) };
        if status.0 <= 0 {
            if status.0 < 0 {
                warn!("GetMessageW returned error on overlay-ui thread");
            }
            break;
        }

        if msg.message == WM_APP_PROCESS_QUEUE {
            if state.drain_commands(&cmd_rx) {
                break;
            }
            continue;
        }

        unsafe {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        if state.drain_commands(&cmd_rx) {
            break;
        }
    }
}

fn ensure_window_class_registered(hinstance: HINSTANCE) -> Result<(), RendererError> {
    let result = CLASS_REGISTERED.get_or_init(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinstance,
            lpszClassName: OVERLAY_CLASS_NAME,
            ..Default::default()
        };

        // SAFETY: `wc` is valid and `OVERLAY_CLASS_NAME` has static lifetime.
        let atom = unsafe { RegisterClassExW(&wc) };
        if atom == 0 {
            let err = windows_core::Error::from_win32();
            if err.code() != ERROR_CLASS_ALREADY_EXISTS.to_hresult() {
                return Err(err.to_string());
            }
        }
        Ok(())
    });

    result.clone().map_err(|detail| RendererError::Win32 {
        op: "RegisterClassExW",
        detail,
    })
}

fn create_overlay_window() -> Result<HWND, RendererError> {
    // SAFETY: Passing `None` returns the current module handle.
    let hmodule = unsafe { GetModuleHandleW(None) }.map_err(|e| RendererError::Win32 {
        op: "GetModuleHandleW",
        detail: e.to_string(),
    })?;
    let hinstance = HINSTANCE(hmodule.0);

    ensure_window_class_registered(hinstance)?;

    let ex_style = WS_EX_LAYERED
        | WS_EX_TRANSPARENT
        | WS_EX_TOPMOST
        | WS_EX_NOACTIVATE
        | WS_EX_TOOLWINDOW;

    // SAFETY: Creates a hidden (`WS_POPUP`, no `WS_VISIBLE`) click-through non-activating
    // topmost tool window registered with `overlay_wnd_proc`.
    let hwnd = unsafe {
        CreateWindowExW(
            ex_style,
            OVERLAY_CLASS_NAME,
            w!("tr-autocomplete-overlay"),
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
    .map_err(|e| RendererError::Win32 {
        op: "CreateWindowExW",
        detail: e.to_string(),
    })?;

    if hwnd.is_invalid() {
        return Err(RendererError::Win32 {
            op: "CreateWindowExW",
            detail: "returned null HWND".into(),
        });
    }

    Ok(hwnd)
}

fn create_dc_render_target(
    factory: &ID2D1Factory,
) -> Result<ID2D1DCRenderTarget, RendererError> {
    let props = D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        // Operate at 1:1 physical pixels in the DIBSection; we apply monitor DPI explicitly.
        dpiX: 96.0,
        dpiY: 96.0,
        usage: D2D1_RENDER_TARGET_USAGE_NONE,
        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
    };

    // SAFETY: `props` specifies a supported premultiplied BGRA8 DC render target.
    unsafe { factory.CreateDCRenderTarget(&props) }.map_err(|source| RendererError::Com {
        op: "CreateDCRenderTarget",
        source,
    })
}

fn create_solid_brush(
    rt: &ID2D1DCRenderTarget,
    color: ColorRgba,
) -> Result<ID2D1SolidColorBrush, RendererError> {
    let d2d_color = D2D1_COLOR_F {
        r: color.r,
        g: color.g,
        b: color.b,
        a: color.a,
    };
    // SAFETY: `rt` is a valid DC render target.
    unsafe { rt.CreateSolidColorBrush(&d2d_color, None) }.map_err(|source| RendererError::Com {
        op: "CreateSolidColorBrush",
        source,
    })
}

fn measure_layout(layout: &IDWriteTextLayout) -> Result<DWRITE_TEXT_METRICS, RendererError> {
    let mut metrics = DWRITE_TEXT_METRICS::default();
    // SAFETY: `layout` is a valid DirectWrite text layout and `metrics` is writable.
    unsafe { layout.GetMetrics(&mut metrics) }.map_err(|source| RendererError::Com {
        op: "IDWriteTextLayout::GetMetrics",
        source,
    })?;
    Ok(metrics)
}

fn query_monitor_work_area_and_dpi(caret_rect: Rect) -> (Option<Rect>, u32) {
    let pt = POINT {
        x: caret_rect.x,
        y: caret_rect.y,
    };

    // SAFETY: `MonitorFromPoint` always returns a valid handle with `MONITOR_DEFAULTTONEAREST`
    // when at least one display is attached, or null in headless sessions.
    let hmon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    if hmon.is_invalid() {
        return (None, 96);
    }

    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let bounds = if unsafe { GetMonitorInfoW(hmon, &mut info) }.as_bool() {
        let rc = info.rcWork;
        Some(Rect::new(
            rc.left,
            rc.top,
            rc.right.saturating_sub(rc.left),
            rc.bottom.saturating_sub(rc.top),
        ))
    } else {
        None
    };

    let mut dpi_x: u32 = 96;
    let mut dpi_y: u32 = 96;
    let dpi = if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }
        .is_ok()
        && dpi_x > 0
    {
        dpi_x
    } else {
        96
    };

    (bounds, dpi)
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_ERASEBKGND => LRESULT(1),
        WM_SETFOCUS => LRESULT(0),
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{CaretContext, Suggestion, SuggestionSource};

    #[test]
    fn direct2d_overlay_renderer_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Direct2DOverlayRenderer>();
    }

    #[test]
    fn direct2d_overlay_renderer_lifecycle_render_and_hide() {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetForegroundWindow, GetWindowLongW, GWL_EXSTYLE,
        };

        let mut renderer = Direct2DOverlayRenderer::new()
            .expect("Direct2DOverlayRenderer should initialize on Windows");

        // Verify all required non-activating click-through extended styles are set.
        let overlay_hwnd = HWND(renderer.hwnd_raw as *mut c_void);
        let ex_style = unsafe { GetWindowLongW(overlay_hwnd, GWL_EXSTYLE) } as u32;
        let expected_flags = (WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOPMOST
            | WS_EX_NOACTIVATE
            | WS_EX_TOOLWINDOW)
            .0;
        assert_eq!(
            ex_style & expected_flags,
            expected_flags,
            "overlay HWND missing required non-activating layered flags: {ex_style:#x}"
        );

        let fg_before = unsafe { GetForegroundWindow() };

        // Render suppressed -> stays hidden cleanly.
        let suppressed = RenderCommand {
            mode: RenderMode::Suppressed,
            suggestion: None,
            caret: CaretContext::default(),
            ..RenderCommand::default()
        };
        renderer.render(&suppressed).expect("render suppressed");

        // Render inline ghost with Turkish diacritics -> succeeds without stealing focus.
        let inline_cmd = RenderCommand {
            mode: RenderMode::InlineGhost,
            suggestion: Some(Suggestion::AppendSuffix {
                suffix: "şekkürler".into(),
                confidence: 0.92,
                source: SuggestionSource::Lexicon,
            }),
            caret: CaretContext {
                rect: Some(Rect::new(120, 120, 2, 20)),
                font_height_px: Some(16.0),
                font_family: Some("Segoe UI".into()),
                is_end_of_line: true,
                is_dark_theme: Some(false),
                ..CaretContext::default()
            },
            ..RenderCommand::default()
        };
        renderer.render(&inline_cmd).expect("render inline ghost");
        let fg_after_inline = unsafe { GetForegroundWindow() };
        assert_ne!(
            fg_after_inline, overlay_hwnd,
            "overlay must never steal focus on inline render"
        );
        assert_eq!(fg_after_inline, fg_before);

        // Default pill badge is Right arrow (`→`), and can be updated dynamically.
        assert_eq!(renderer.badge_label(), DEFAULT_ACCEPT_BADGE_LABEL);
        renderer.set_badge_label("Ctrl+Space");
        assert_eq!(renderer.badge_label(), "Ctrl+Space");

        // Render floating pill in dark mode.
        let pill_cmd = RenderCommand {
            mode: RenderMode::FloatingPill,
            suggestion: Some(Suggestion::ReplaceCurrentWord {
                backspaces: 3,
                replacement: "çok".into(),
                display: "çok".into(),
                confidence: 0.95,
                source: SuggestionSource::Deasciifier,
            }),
            caret: CaretContext {
                rect: Some(Rect::new(160, 160, 2, 20)),
                font_height_px: Some(16.0),
                is_end_of_line: false,
                is_dark_theme: Some(true),
                ..CaretContext::default()
            },
            ..RenderCommand::default()
        };
        renderer.render(&pill_cmd).expect("render floating pill");
        let fg_after_pill = unsafe { GetForegroundWindow() };
        assert_ne!(
            fg_after_pill, overlay_hwnd,
            "overlay must never steal focus on floating pill render"
        );
        assert_eq!(fg_after_pill, fg_before);

        // Render the open list of alternatives.
        let list_cmd = RenderCommand {
            list: ["gidiyorum", "gidelim", "gideceğim"].map(String::from).to_vec(),
            selected: 1,
            ..pill_cmd
        };
        renderer.render(&list_cmd).expect("render list");
        assert_eq!(unsafe { GetForegroundWindow() }, fg_before);

        // Hide immediately and drop cleanly.
        renderer.hide().expect("hide overlay");
        drop(renderer);
    }
}
