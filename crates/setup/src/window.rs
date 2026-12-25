//! The installer's window: one page and a highlighter, like TR Flow itself. While it installs, the
//! marker moves over the headline as far as the work has come.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use windows::core::{w, Interface, Result, HSTRING, PCWSTR};
use windows::Foundation::Numerics::Matrix3x2;
use windows::Win32::Foundation::{BOOL, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_BEZIER_SEGMENT, D2D1_COLOR_F, D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_BEGIN_HOLLOW,
    D2D1_FIGURE_END_CLOSED, D2D1_FIGURE_END_OPEN, D2D_POINT_2F, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1PathGeometry,
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_HWND_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_ROUNDED_RECT,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextLayout, IDWriteTextLayout1,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT, DWRITE_TEXT_METRICS, DWRITE_TEXT_RANGE,
};
use windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, InvalidateRect, MonitorFromPoint, ScreenToClient, ValidateRect, MONITORINFO,
    MONITOR_DEFAULTTOPRIMARY,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, VK_ESCAPE, VK_RETURN, VK_SPACE,
};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::steps::{self, Progress};
use crate::zip;

const WIDTH: f32 = 640.0;
const HEIGHT: f32 = 400.0;
const LEFT: f32 = 52.0;
const TIMER: usize = 1;
/// What the user types and how TR Flow finishes it; shown while the files are copied.
const EXAMPLES: [(&str, &str); 3] = [
    ("Görüşmek üz", "ere"),
    ("Çok teşekkür ", "ederim"),
    ("Merhaba, toplantı iç", "in"),
];
/// Seconds each example takes.
const EXAMPLE_TIME: f32 = 2.7;
/// How long the finished window stays; TR Flow opens meanwhile.
const FAREWELL: f32 = 1.8;

const INK: u32 = 0x17_211b;
const SOFT: u32 = 0x3b_473f;
const WHITE: u32 = 0xff_ffff;
/// Marker and page colour.
const GREEN: (u32, u32) = (0xb9_ee1f, 0xdc_f8b0);
const PINK: (u32, u32) = (0xff_7cc4, 0xff_c9e5);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Action {
    Install,
    Close,
}

struct Button {
    action: Action,
    label: &'static str,
    area: D2D_RECT_F,
    main: bool,
}

struct Ui {
    d2d: ID2D1Factory,
    write: IDWriteFactory,
    font: PCWSTR,
    stroke: ID2D1PathGeometry,
    streaks: ID2D1PathGeometry,
    target: Option<ID2D1HwndRenderTarget>,
    buttons: Vec<Button>,
    hover: Option<Action>,
    pressed: Option<Action>,
    size: u64,
    update: bool,
    work: Option<Arc<Mutex<Progress>>>,
    now: Option<Progress>,
    /// When the current page appeared.
    since: Instant,
    /// Share of the headline the marker covers; follows the progress smoothly.
    marked: f32,
    calm: bool,
    /// The page the window's title names.
    titled: &'static str,
}

thread_local! {
    static UI: RefCell<Option<Ui>> = const { RefCell::new(None) };
}

pub fn run() {
    if let Err(err) = open() {
        // SAFETY: the text outlives the call.
        unsafe {
            let text = HSTRING::from(format!("Kurulum penceresi açılamadı: {err}"));
            MessageBoxW(None, &text, w!("TR Flow kurulumu"), MB_OK | MB_ICONERROR);
        }
    }
}

fn open() -> Result<()> {
    let ui = Ui::new()?;
    let title = HSTRING::from(ui.title());
    UI.with(|cell| *cell.borrow_mut() = Some(ui));
    // SAFETY: Win32 calls on the thread that owns the window.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSW {
            style: CS_DROPSHADOW | CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            // The brand icon the build script embeds.
            hIcon: LoadIconW(instance, PCWSTR(1 as _)).unwrap_or_default(),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            lpszClassName: w!("TRFlowKurulum"),
            ..Default::default()
        };
        RegisterClassW(&class);
        let monitor = MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY);
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        let _ = GetMonitorInfoW(monitor, &mut info);
        let (mut dpi, mut dpi_y) = (96, 96);
        let _ = GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dpi, &mut dpi_y);
        let px = |v: f32| (v * dpi as f32 / 96.0).round() as i32;
        let area = info.rcWork;
        let hwnd = CreateWindowExW(
            WS_EX_APPWINDOW,
            class.lpszClassName,
            &title,
            WS_POPUP | WS_MINIMIZEBOX | WS_SYSMENU,
            (area.left + area.right - px(WIDTH)) / 2,
            (area.top + area.bottom - px(HEIGHT)) / 2,
            px(WIDTH),
            px(HEIGHT),
            None,
            None,
            instance,
            None,
        )?;
        // Windows 10 does not know this and keeps square corners.
        let corners = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corners).cast(),
            size_of_val(&corners) as u32,
        );
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
        SetTimer(hwnd, TIMER, 15, None);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}

/// Runs `f` with the window's state, unless a call further up is using it.
fn with_ui<T>(f: impl FnOnce(&mut Ui) -> T) -> Option<T> {
    UI.with(|cell| cell.try_borrow_mut().ok().and_then(|mut ui| ui.as_mut().map(f)))
}

extern "system" fn window_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    // SAFETY: Win32 calls about the window this message is for.
    unsafe {
        let scale = GetDpiForWindow(hwnd).max(96) as f32 / 96.0;
        let point = |x: i32, y: i32| (x as f32 / scale, y as f32 / scale);
        let (x, y) = (i32::from(lp.0 as i16), i32::from((lp.0 >> 16) as i16));
        match msg {
            WM_PAINT => {
                with_ui(|ui| {
                    // The graphics device can go away; the next frame starts afresh.
                    if ui.draw(hwnd).is_err() {
                        ui.target = None;
                    }
                });
                let _ = ValidateRect(hwnd, None);
            }
            WM_ERASEBKGND => return LRESULT(1),
            WM_TIMER => match with_ui(Ui::tick) {
                Some(Tick::Redraw(title)) => {
                    if let Some(title) = title {
                        let _ = SetWindowTextW(hwnd, &HSTRING::from(title));
                    }
                    let _ = InvalidateRect(hwnd, None, false);
                }
                Some(Tick::Close) => {
                    let _ = DestroyWindow(hwnd);
                }
                _ => {}
            },
            WM_NCHITTEST => {
                let mut at = POINT { x, y };
                let _ = ScreenToClient(hwnd, &mut at);
                let (x, y) = point(at.x, at.y);
                let on_button = with_ui(|ui| ui.button_at(x, y).is_some()).unwrap_or(true);
                // Everything else moves the window.
                return LRESULT(if on_button { HTCLIENT } else { HTCAPTION } as isize);
            }
            WM_NCMOUSEMOVE | WM_MOUSEMOVE => {
                let over = (msg == WM_MOUSEMOVE).then(|| point(x, y));
                let changed = with_ui(|ui| {
                    let hover = over.and_then(|(x, y)| ui.button_at(x, y));
                    std::mem::replace(&mut ui.hover, hover) != hover
                });
                if changed == Some(true) {
                    let _ = InvalidateRect(hwnd, None, false);
                }
                return DefWindowProcW(hwnd, msg, wp, lp);
            }
            WM_SETCURSOR if with_ui(|ui| ui.hover.is_some()) == Some(true) => {
                SetCursor(LoadCursorW(None, IDC_HAND).unwrap_or_default());
                return LRESULT(1);
            }
            WM_LBUTTONDOWN => {
                let (x, y) = point(x, y);
                with_ui(|ui| ui.pressed = ui.button_at(x, y));
                SetCapture(hwnd);
                let _ = InvalidateRect(hwnd, None, false);
            }
            WM_LBUTTONUP => {
                let _ = ReleaseCapture();
                let (x, y) = point(x, y);
                let action = with_ui(|ui| ui.pressed.take().filter(|a| ui.button_at(x, y) == Some(*a)));
                act(hwnd, action.flatten());
            }
            WM_KEYDOWN => {
                let key = wp.0 as u16;
                let wanted = if key == VK_ESCAPE.0 {
                    Some(Action::Close)
                } else if key == VK_RETURN.0 || key == VK_SPACE.0 {
                    Some(Action::Install)
                } else {
                    None
                };
                let offered = with_ui(|ui| {
                    wanted.filter(|w| ui.buttons.iter().any(|b| b.action == *w))
                });
                act(hwnd, offered.flatten());
            }
            WM_DPICHANGED => {
                let to = &*(lp.0 as *const RECT);
                with_ui(|ui| ui.target = None);
                let (w, h) = (to.right - to.left, to.bottom - to.top);
                let _ = SetWindowPos(hwnd, None, to.left, to.top, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
            }
            // Closing halfway would leave the thread's files behind.
            WM_CLOSE if with_ui(|ui| ui.is_working()) == Some(true) => {}
            WM_DESTROY => PostQuitMessage(0),
            _ => return DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
    LRESULT(0)
}

fn act(hwnd: HWND, action: Option<Action>) {
    // SAFETY: calls about our own window.
    unsafe {
        match action {
            Some(Action::Install) => {
                with_ui(Ui::install);
            }
            Some(Action::Close) => {
                let _ = DestroyWindow(hwnd);
                return;
            }
            None => {}
        }
        let _ = InvalidateRect(hwnd, None, false);
    }
}

enum Tick {
    Nothing,
    /// With the window's new title when the page changed.
    Redraw(Option<&'static str>),
    Close,
}

impl Ui {
    fn new() -> Result<Self> {
        // SAFETY: plain factory calls; the settings call writes one BOOL.
        unsafe {
            let d2d: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let write: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let mut fonts = None;
            write.GetSystemFontCollection(&mut fonts, false)?;
            let variable = w!("Segoe UI Variable Display");
            let (mut index, mut found) = (0, BOOL(0));
            if let Some(fonts) = fonts {
                fonts.FindFamilyName(variable, &mut index, &mut found)?;
            }
            let mut animate = BOOL(1);
            let _ = SystemParametersInfoW(
                SPI_GETCLIENTAREAANIMATION,
                0,
                Some((&raw mut animate).cast()),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            );
            let (stroke, streaks) = marker(&d2d)?;
            Ok(Self {
                d2d,
                write,
                font: if found.as_bool() { variable } else { w!("Segoe UI") },
                stroke,
                streaks,
                target: None,
                buttons: Vec::new(),
                hover: None,
                pressed: None,
                size: zip::unpacked_size(steps::PACKAGE),
                update: steps::target().is_some_and(|d| d.join("TRFlow.exe").is_file()),
                work: None,
                now: None,
                since: Instant::now(),
                marked: 0.0,
                calm: !animate.as_bool(),
                titled: "",
            })
        }
    }

    fn is_working(&self) -> bool {
        matches!(self.now, Some(Progress::Working(..)))
    }

    fn title(&self) -> &'static str {
        match self.now {
            None => "TR Flow kurulumu",
            Some(Progress::Working(..)) => "TR Flow kuruluyor",
            Some(Progress::Done) => "TR Flow kuruldu",
            Some(Progress::Failed(_)) => "TR Flow kurulamadı",
        }
    }

    fn install(&mut self) {
        self.work = Some(steps::start(self.size));
        self.now = Some(Progress::Working(0.0, "Dosyalar açılıyor"));
        self.show_page();
    }

    fn show_page(&mut self) {
        self.since = Instant::now();
        self.marked = 0.0;
        self.hover = None;
        self.pressed = None;
    }

    fn button_at(&self, x: f32, y: f32) -> Option<Action> {
        let inside = |r: &D2D_RECT_F| x >= r.left && x < r.right && y >= r.top && y < r.bottom;
        self.buttons.iter().find(|b| inside(&b.area)).map(|b| b.action)
    }

    /// One step of the animation.
    fn tick(&mut self) -> Tick {
        let next = self.work.as_ref().and_then(|w| w.lock().ok().map(|p| p.clone()));
        if next.is_some() && next != self.now {
            self.now = next;
        }
        let title = Some(self.title()).filter(|t| *t != self.titled);
        if let Some(title) = title {
            self.titled = title;
            self.show_page();
        }
        let age = self.since.elapsed().as_secs_f32();
        if self.now == Some(Progress::Done) && age > FAREWELL {
            return Tick::Close;
        }
        let before = self.marked;
        self.marked = match self.now {
            Some(Progress::Working(share, _)) if self.calm => share,
            Some(Progress::Working(share, _)) => before + (share - before) * 0.12,
            _ if self.calm => 1.0,
            // A short pause, then one sweep of the hand.
            _ => sweep((age - 0.18) / 0.55),
        };
        let example = self.is_working() && !self.calm;
        if title.is_some() || example || (self.marked - before).abs() > 0.0005 {
            Tick::Redraw(title)
        } else {
            Tick::Nothing
        }
    }

    fn text(&self, text: &str, size: f32, weight: i32, width: f32) -> Result<IDWriteTextLayout> {
        let text: Vec<u16> = text.encode_utf16().collect();
        // SAFETY: the text and the format outlive the calls that read them.
        unsafe {
            let format = self.write.CreateTextFormat(
                self.font,
                None,
                DWRITE_FONT_WEIGHT(weight),
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                size,
                w!("tr-TR"),
            )?;
            let layout = self.write.CreateTextLayout(&text, &format, width, 400.0)?;
            if size > 30.0 {
                // Large letters look loose without this.
                let all = DWRITE_TEXT_RANGE { startPosition: 0, length: text.len() as u32 };
                layout.cast::<IDWriteTextLayout1>()?.SetCharacterSpacing(0.0, -size * 0.036, 0.0, all)?;
            }
            Ok(layout)
        }
    }

    fn draw(&mut self, hwnd: HWND) -> Result<()> {
        let failed = matches!(self.now, Some(Progress::Failed(_)));
        let (mark, page) = if failed { PINK } else { GREEN };
        let (first, marked, below) = match &self.now {
            None if self.update => (
                "TR Flow’u",
                "yenileyelim",
                "Ayarların, notların ve indirdiğin modeller yerinde kalır.".to_string(),
            ),
            None => (
                "TR Flow’u",
                "kuralım",
                "Yazarken sıradaki kelimeyi önerir. İnternet istemez, yazdıkların bu bilgisayarda kalır."
                    .to_string(),
            ),
            Some(Progress::Working(_, step)) => ("TR Flow", "yerleşiyor", (*step).to_string()),
            Some(Progress::Done) => ("TR Flow", "hazır", "Şimdi açılıyor.".to_string()),
            Some(Progress::Failed(text)) => ("TR Flow", "kurulamadı", text.trim().to_string()),
        };
        let first = self.text(first, 62.0, 700, WIDTH)?;
        let marked = self.text(marked, 62.0, 700, WIDTH)?;
        let below = self.text(&below, 18.0, 400, 470.0)?;
        let target = self.target(hwnd)?;
        self.buttons.clear();

        // SAFETY: drawing calls between BeginDraw and EndDraw with objects of this target.
        unsafe {
            let brush = |c: u32, alpha: f32| target.CreateSolidColorBrush(&color(c, alpha), None);
            let (ink, soft) = (brush(INK, 1.0)?, brush(SOFT, 1.0)?);
            let put = |layout: &IDWriteTextLayout, x: f32, y: f32, brush: &_| {
                let at = D2D_POINT_2F { x, y };
                target.DrawTextLayout(at, layout, brush, D2D1_DRAW_TEXT_OPTIONS_NONE);
            };
            target.BeginDraw();
            target.SetTransform(&Matrix3x2::identity());
            target.Clear(Some(&color(page, 1.0)));

            let version = concat!("Sürüm ", env!("CARGO_PKG_VERSION"));
            put(&self.text(version, 15.0, 600, 200.0)?, LEFT, 32.0, &soft);
            put(&first, LEFT - 3.0, 78.0, &ink);

            let paint = |area: D2D_RECT_F, share: f32| -> Result<()> {
                let visible = D2D_RECT_F {
                    left: area.left - 4.0,
                    top: area.top - 4.0,
                    right: area.left + (area.right - area.left + 4.0) * share,
                    bottom: area.bottom + 4.0,
                };
                target.PushAxisAlignedClip(&visible, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
                target.SetTransform(&Matrix3x2 {
                    M11: (area.right - area.left) / 300.0,
                    M12: 0.0,
                    M21: 0.0,
                    M22: (area.bottom - area.top) / 60.0,
                    M31: area.left,
                    M32: area.top,
                });
                target.FillGeometry(&self.stroke, &brush(mark, 1.0)?, None);
                target.DrawGeometry(&self.streaks, &brush(WHITE, 0.28)?, 2.2, None);
                target.SetTransform(&Matrix3x2::identity());
                target.PopAxisAlignedClip();
                Ok(())
            };
            // The marker lies under the word, a little wider than it.
            let word = measure(&marked)?;
            let area = D2D_RECT_F {
                left: LEFT - 11.0,
                top: 163.0,
                right: LEFT + word.width + 9.0,
                bottom: 222.0,
            };
            paint(area, self.marked)?;
            put(&marked, LEFT - 3.0, 146.0, &ink);
            put(&below, LEFT, 240.0, &soft);

            if self.is_working() {
                let age = if self.calm { EXAMPLE_TIME - 0.1 } else { self.since.elapsed().as_secs_f32() };
                let (typed, rest) = EXAMPLES[(age / EXAMPLE_TIME) as usize % EXAMPLES.len()];
                let age = age % EXAMPLE_TIME;
                let card = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F { left: LEFT, top: 296.0, right: WIDTH - LEFT, bottom: 360.0 },
                    radiusX: 14.0,
                    radiusY: 14.0,
                };
                target.FillRoundedRectangle(&card, &brush(WHITE, 1.0)?);
                // Typed by 0.9 s, suggested at 1.1 s, accepted at 1.7 s.
                let count = typed.chars().count();
                let shown = ((age / 0.9 * count as f32) as usize).min(count);
                let shown = self.text(&typed.chars().take(shown).collect::<String>(), 23.0, 600, 500.0)?;
                let (x, y) = (LEFT + 22.0, 311.0);
                let mut end = x + measure(&shown)?.widthIncludingTrailingWhitespace;
                let caret_at = |x: f32| D2D_RECT_F { left: x + 1.0, top: y + 3.0, right: x + 3.0, bottom: y + 30.0 };
                if age > 1.1 {
                    let rest = self.text(rest, 23.0, 600, 300.0)?;
                    let width = measure(&rest)?.width;
                    if age > 1.7 {
                        let under = D2D_RECT_F { left: end - 3.0, top: y + 4.0, right: end + width + 4.0, bottom: y + 30.0 };
                        paint(under, sweep((age - 1.7) / 0.35))?;
                        put(&rest, end, y, &ink);
                        end += width;
                    } else {
                        put(&rest, end, y, &brush(SOFT, 0.5)?);
                    }
                }
                put(&shown, x, y, &ink);
                target.FillRectangle(&caret_at(end), &ink);
            }

            let mut buttons = Vec::new();
            let mut left = LEFT;
            let mut add = |action, label: &'static str, main: bool| -> Result<()> {
                let width = measure(&self.text(label, 16.0, 600, 300.0)?)?.width + 44.0;
                let area = D2D_RECT_F { left, top: 314.0, right: left + width, bottom: 360.0 };
                buttons.push(Button { action, label, area, main });
                left += width + 10.0;
                Ok(())
            };
            match self.now {
                None => add(Action::Install, if self.update { "Yenile" } else { "Kur" }, true)?,
                Some(Progress::Failed(_)) => {
                    add(Action::Install, "Tekrar dene", true)?;
                    add(Action::Close, "Kapat", false)?;
                }
                _ => {}
            }
            for b in &buttons {
                let down = self.pressed == Some(b.action);
                let over = self.hover == Some(b.action);
                let lift = if over && !down { 1.0 } else { 0.0 };
                let shape = |inset: f32| D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: b.area.left + inset,
                        top: b.area.top + inset - lift,
                        right: b.area.right - inset,
                        bottom: b.area.bottom - inset - lift,
                    },
                    radiusX: 12.0,
                    radiusY: 12.0,
                };
                let label = self.text(b.label, 16.0, 600, 300.0)?;
                if b.main {
                    target.FillRoundedRectangle(&shape(0.0), &brush(INK, if down { 0.8 } else { 1.0 })?);
                    put(&label, b.area.left + 22.0, b.area.top + 11.5 - lift, &brush(WHITE, 1.0)?);
                } else {
                    target.DrawRoundedRectangle(&shape(1.0), &ink, 2.0, None);
                    put(&label, b.area.left + 22.0, b.area.top + 11.5 - lift, &ink);
                }
            }
            if self.now.is_none() {
                let mb = self.size.div_ceil(1024 * 1024);
                let facts = format!("Diskte {mb} MB yer kaplar, yönetici izni istemez.\nTicari olmayan kullanım için ücretsizdir.");
                put(&self.text(&facts, 14.0, 400, 380.0)?, left + 10.0, 317.0, &soft);
            }

            // A cross to leave, except halfway through.
            if !self.is_working() && self.now != Some(Progress::Done) {
                let area = D2D_RECT_F { left: WIDTH - 58.0, top: 20.0, right: WIDTH - 20.0, bottom: 58.0 };
                if self.hover == Some(Action::Close) && !failed {
                    let shape = D2D1_ROUNDED_RECT { rect: area, radiusX: 10.0, radiusY: 10.0 };
                    target.FillRoundedRectangle(&shape, &brush(INK, 0.09)?);
                }
                let (x, y) = (WIDTH - 39.0, 39.0);
                for d in [6.0, -6.0] {
                    let (a, b) = (D2D_POINT_2F { x: x - 6.0, y: y - d }, D2D_POINT_2F { x: x + 6.0, y: y + d });
                    target.DrawLine(a, b, &ink, 2.2, None);
                }
                buttons.push(Button { action: Action::Close, label: "", area, main: false });
            }
            self.buttons = buttons;
            target.EndDraw(None, None)
        }
    }

    fn target(&mut self, hwnd: HWND) -> Result<ID2D1HwndRenderTarget> {
        if let Some(target) = &self.target {
            return Ok(target.clone());
        }
        // SAFETY: the window belongs to this thread and outlives the target.
        unsafe {
            let mut area = RECT::default();
            GetClientRect(hwnd, &mut area)?;
            let dpi = GetDpiForWindow(hwnd) as f32;
            let look = D2D1_RENDER_TARGET_PROPERTIES { dpiX: dpi, dpiY: dpi, ..Default::default() };
            let place = D2D1_HWND_RENDER_TARGET_PROPERTIES {
                hwnd,
                pixelSize: D2D_SIZE_U { width: area.right as u32, height: area.bottom as u32 },
                ..Default::default()
            };
            let target = self.d2d.CreateHwndRenderTarget(&look, &place)?;
            self.target = Some(target.clone());
            Ok(target)
        }
    }
}

fn measure(layout: &IDWriteTextLayout) -> Result<DWRITE_TEXT_METRICS> {
    let mut m = DWRITE_TEXT_METRICS::default();
    // SAFETY: writes into the struct above.
    unsafe { layout.GetMetrics(&mut m)? };
    Ok(m)
}

fn color(rgb: u32, a: f32) -> D2D1_COLOR_F {
    let part = |shift: u32| ((rgb >> shift) & 0xff) as f32 / 255.0;
    D2D1_COLOR_F { r: part(16), g: part(8), b: part(0), a }
}

/// Quick start, soft end.
fn sweep(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

/// TR Flow's marker stroke in a 300 by 60 field: uneven edges and two dry streaks.
fn marker(d2d: &ID2D1Factory) -> Result<(ID2D1PathGeometry, ID2D1PathGeometry)> {
    let p = |(x, y): (f32, f32)| D2D_POINT_2F { x, y };
    let curve = |a, b, c| D2D1_BEZIER_SEGMENT { point1: p(a), point2: p(b), point3: p(c) };
    // SAFETY: each sink is filled and closed before its geometry is used.
    unsafe {
        let stroke = d2d.CreatePathGeometry()?;
        let sink = stroke.Open()?;
        sink.BeginFigure(p((5.0, 7.0)), D2D1_FIGURE_BEGIN_FILLED);
        sink.AddBezier(&curve((40.0, 2.0), (90.0, 6.0), (150.0, 3.0)));
        sink.AddBezier(&curve((210.0, 0.0), (262.0, 5.0), (296.0, 2.0)));
        for at in [(299.0, 12.0), (294.0, 20.0), (300.0, 31.0), (295.0, 41.0), (298.0, 55.0)] {
            sink.AddLine(p(at));
        }
        sink.AddBezier(&curve((250.0, 60.0), (200.0, 54.0), (140.0, 58.0)));
        sink.AddBezier(&curve((80.0, 62.0), (50.0, 55.0), (3.0, 59.0)));
        for at in [(6.0, 47.0), (0.0, 38.0), (5.0, 27.0), (1.0, 17.0)] {
            sink.AddLine(p(at));
        }
        sink.EndFigure(D2D1_FIGURE_END_CLOSED);
        sink.Close()?;

        let streaks = d2d.CreatePathGeometry()?;
        let sink = streaks.Open()?;
        sink.BeginFigure(p((8.0, 17.0)), D2D1_FIGURE_BEGIN_HOLLOW);
        sink.AddBezier(&curve((90.0, 13.0), (190.0, 20.0), (292.0, 14.0)));
        sink.EndFigure(D2D1_FIGURE_END_OPEN);
        sink.BeginFigure(p((20.0, 43.0)), D2D1_FIGURE_BEGIN_HOLLOW);
        sink.AddBezier(&curve((120.0, 47.0), (200.0, 40.0), (288.0, 45.0)));
        sink.EndFigure(D2D1_FIGURE_END_OPEN);
        sink.Close()?;
        Ok((stroke, streaks))
    }
}
