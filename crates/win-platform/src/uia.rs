//! Two-stage fail-closed focus gate and UIA / Win32 caret coordinate chain.
//!
//! Stage 1 (pure Win32, zero COM/UIA) runs FIRST on every focus or caret check so denylisted
//! processes (e.g. VS Code, Cursor, terminals, password managers) and fullscreen games NEVER
//! trigger Chromium's lazy accessibility tree.
//!
//! Stage 2 runs asynchronously on a dedicated MTA COM worker thread (`COINIT_MULTITHREADED`)
//! and only flips `focus_verified = true` after confirming non-password, non-sensitive-title,
//! enabled, non-read-only editable focus.

use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{AppCategory, CaretContext, CoreError, FocusState, Rect};
use crossbeam_channel::{bounded, Sender};
use tracing::{debug, warn};
use windows::core::BSTR;
use windows::Win32::Foundation::{CloseHandle, BOOL, HWND, POINT, RECT};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_USE_IMMERSIVE_DARK_MODE};
use windows::Win32::Graphics::Gdi::{
    ClientToScreen, MonitorFromPoint, MonitorFromWindow, MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
    SAFEARRAY,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationElement, IUIAutomationTextPattern,
    IUIAutomationTextPattern2, IUIAutomationTextRange, IUIAutomationValuePattern,
    TextPatternRangeEndpoint_End, TextPatternRangeEndpoint_Start, TextUnit_Character,
    UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_FontNameAttributeId,
    UIA_FontSizeAttributeId, UIA_TextPattern2Id, UIA_TextPatternId, UIA_ValuePatternId,
};
use windows::Win32::UI::HiDpi::{
    GetAwarenessFromDpiAwarenessContext, GetDpiForMonitor, GetWindowDpiAwarenessContext,
    LogicalToPhysicalPointForPerMonitorDPI, DPI_AWARENESS_PER_MONITOR_AWARE, MDT_EFFECTIVE_DPI,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, GetForegroundWindow, GetGUIThreadInfo, GetWindowLongW, GetWindowRect,
    GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, GUITHREADINFO, GWL_STYLE,
};

use crate::hook::monotonic_now_ms;
use crate::classic_edit;
use crate::policy::{
    classify_app_category, is_chromium_or_electron, is_fullscreen_game, is_process_denylisted,
    is_sensitive_window_title, normalize_process_basename,
};

/// How long the first key after a focus change waits to learn whether it may be read. Without it
/// that letter would be lost, and what follows would look like a word of its own.
const VERIFY_WAIT: Duration = Duration::from_millis(150);

/// Longest wait for the worker when TR Flow ends.
const END_WAIT: Duration = Duration::from_secs(2);

/// How long the first answer counts that nothing can be written in the window in front.
const ASK_AGAIN_MS: u64 = 300;
/// How often that time doubles.
const ASK_AGAIN_DOUBLINGS: u32 = 4;

/// Standard Win32 `ES_PASSWORD` Edit control window style bit (`0x0020`).
pub const ES_PASSWORD_STYLE: i32 = 0x0020;

/// Maximum time `query_caret` waits for the MTA UIA worker before falling back to Win32.
const CARET_QUERY_TIMEOUT: Duration = Duration::from_millis(45);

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

/// Stage-1 pure-Win32 metadata gathered without touching COM or UIA.
#[derive(Debug, Clone, Default)]
struct Stage1Info {
    hwnd: isize,
    thread_id: u32,
    process_name: String,
    window_title: String,
    app_category: AppCategory,
    is_denylisted: bool,
    is_fullscreen_game: bool,
    is_sensitive_title: bool,
    has_es_password: bool,
    is_chromium_or_electron: bool,
}

impl Stage1Info {
    fn blocks_uia(&self) -> bool {
        self.hwnd == 0
            || self.is_denylisted
            || self.is_fullscreen_game
            || self.is_sensitive_title
            || self.has_es_password
    }
}

#[derive(Debug, Clone, Default)]
struct CachedFocus {
    hwnd: isize,
    generation: u64,
    state: FocusState,
    stage1: Option<Arc<Stage1Info>>,
    dark_theme: Option<bool>,
    /// When the answer came or was last asked for again.
    asked_at_ms: u64,
    /// How often it was asked for again since the focus changed.
    asked_again: u32,
}

impl CachedFocus {
    fn store(&mut self, answer: CachedFocus) {
        let same_focus = (self.hwnd, self.generation) == (answer.hwnd, answer.generation);
        let asked_again = if same_focus { self.asked_again } else { 0 };
        *self = CachedFocus { asked_again, ..answer };
    }

    /// Whether to ask again now that a key was typed where nothing seems to be written. A browser
    /// that was still loading, or an answer that failed, would otherwise silence a field until the
    /// focus changes. Asked ever less often, since most such places really are none.
    fn ask_again(&mut self, now_ms: u64) -> bool {
        let settled = self.state.focus_verified || self.state.is_password || self.state.is_denylisted;
        let pause = ASK_AGAIN_MS << self.asked_again.min(ASK_AGAIN_DOUBLINGS);
        if settled || now_ms.saturating_sub(self.asked_at_ms) < pause {
            return false;
        }
        self.asked_at_ms = now_ms;
        self.asked_again += 1;
        true
    }
}

/// TTL-cached wrapper around `SHQueryUserNotificationState()` (500 ms TTL, invalidated on focus change)
/// so steady typing never performs a Shell COM/RPC call on every keystroke.
static FULLSCREEN_CACHE_MS: AtomicU64 = AtomicU64::new(0);
static FULLSCREEN_CACHE_VAL: AtomicBool = AtomicBool::new(false);

#[inline]
fn is_fullscreen_game_cached() -> bool {
    let now = crate::hook::monotonic_now_ms();
    let last = FULLSCREEN_CACHE_MS.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 500 {
        return FULLSCREEN_CACHE_VAL.load(Ordering::Relaxed);
    }
    let val = is_fullscreen_game();
    FULLSCREEN_CACHE_VAL.store(val, Ordering::Relaxed);
    FULLSCREEN_CACHE_MS.store(now.max(1), Ordering::Relaxed);
    val
}

#[inline]
fn invalidate_fullscreen_cache() {
    FULLSCREEN_CACHE_MS.store(0, Ordering::Relaxed);
}

enum UiaRequest {
    VerifyFocus {
        hwnd: isize,
        generation: u64,
    },
    QueryCaret {
        hwnd: isize,
        stage1: Arc<Stage1Info>,
        dark_theme: Option<bool>,
        reply: Sender<CaretContext>,
    },
    ReadAroundCaret {
        chars: usize,
        reply: Sender<Option<(String, String)>>,
    },
    Shutdown,
}

/// Shared fail-closed focus coordinator and dedicated MTA COM worker for UIA queries.
pub struct UiaWorker {
    tx: Sender<UiaRequest>,
    generation: Arc<AtomicU64>,
    is_menu_open: Arc<AtomicBool>,
    cache: Arc<(Mutex<CachedFocus>, Condvar)>,
    /// Generation already waited for, so that a slow window costs the wait only once.
    waited_for: AtomicU64,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl UiaWorker {
    /// Spawns the dedicated MTA COM UIA worker thread.
    pub fn start(is_menu_open: Arc<AtomicBool>) -> Result<Self, CoreError> {
        let (tx, rx) = bounded::<UiaRequest>(64);
        let generation = Arc::new(AtomicU64::new(1));
        let cache = Arc::new((Mutex::new(CachedFocus::default()), Condvar::new()));

        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_gen = Arc::clone(&generation);
        let worker_menu = Arc::clone(&is_menu_open);
        let worker_cache = Arc::clone(&cache);

        let handle = thread::Builder::new()
            .name("win-platform-uia".into())
            .spawn(move || {
                uia_worker_loop(rx, worker_stop, worker_gen, worker_menu, worker_cache);
            })
            .map_err(|e| CoreError::Platform(format!("failed to spawn UIA MTA worker: {e}")))?;

        Ok(Self {
            tx,
            generation,
            is_menu_open,
            cache,
            waited_for: AtomicU64::new(0),
            stop,
            handle: Some(handle),
        })
    }

    /// Returns a lightweight non-blocking handle for the event hook thread to invalidate
    /// focus immediately (fail-closed) and trigger async Stage-2 verification.
    pub fn focus_notifier(&self) -> FocusNotifier {
        FocusNotifier {
            tx: self.tx.clone(),
            generation: Arc::clone(&self.generation),
        }
    }

    /// Queries the current focus state with strict fail-closed semantics.
    ///
    /// If the foreground HWND has changed or async UIA verification has not yet completed,
    /// dispatches a verification job and waits on a Condvar up to [`VERIFY_WAIT`] for it,
    /// waking in microseconds instead of sleeping on a 15.6 ms Windows timer tick.
    pub fn query_focus(&self) -> Result<FocusState, CoreError> {
        let fg_hwnd = foreground_hwnd_isize();
        let menu_open = self.is_menu_open.load(Ordering::Acquire);
        let cur_gen = self.generation.load(Ordering::Acquire);

        if fg_hwnd == 0 {
            return Ok(FocusState {
                is_menu_open: menu_open,
                ..FocusState::default()
            });
        }

        if let Some(state) = self.cached_focus(fg_hwnd, cur_gen, menu_open) {
            let again = |mut cache: std::sync::MutexGuard<'_, CachedFocus>| {
                cache.ask_again(monotonic_now_ms())
            };
            if self.cache.0.lock().is_ok_and(again) {
                // Nobody waits for it: this key stays unread, a later one finds the new answer.
                let _ = self.tx.try_send(UiaRequest::VerifyFocus {
                    hwnd: fg_hwnd,
                    generation: cur_gen,
                });
            }
            return Ok(state);
        }

        // Not yet verified for this (hwnd, generation): run Stage 1 immediately and trigger
        // async Stage 2 UIA verification if Stage 1 did not already block.
        let stage1 = collect_stage1_info(fg_hwnd);
        if !stage1.blocks_uia() {
            let _ = self.tx.try_send(UiaRequest::VerifyFocus {
                hwnd: fg_hwnd,
                generation: cur_gen,
            });
            if self.waited_for.swap(cur_gen, Ordering::AcqRel) != cur_gen {
                let deadline = Instant::now() + VERIFY_WAIT;
                let (lock, cv) = &*self.cache;
                let mut maybe_guard = lock.lock().ok();
                while let Some(guard) = maybe_guard.take() {
                    if guard.hwnd == fg_hwnd && guard.generation == cur_gen {
                        let mut state = guard.state.clone();
                        state.is_menu_open = menu_open;
                        if is_fullscreen_game_cached() {
                            state.is_fullscreen_game = true;
                            state.focus_verified = false;
                        }
                        return Ok(state);
                    }
                    if self.generation.load(Ordering::Acquire) != cur_gen {
                        break;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let rem = deadline.saturating_duration_since(now);
                    if let Ok((g, _)) = cv.wait_timeout(guard, rem) {
                        maybe_guard = Some(g);
                    }
                }
            }
        }

        let probe = UiaFocusProbe {
            hwnd: stage1.hwnd,
            process_name: stage1.process_name,
            window_title: stage1.window_title,
            is_menu_open: menu_open,
            is_fullscreen_game: stage1.is_fullscreen_game,
            has_es_password_style: stage1.has_es_password,
            uia_verified: None,
        };
        Ok(evaluate_focus_gate(&probe))
    }

    fn cached_focus(&self, hwnd: isize, generation: u64, menu_open: bool) -> Option<FocusState> {
        let guard = self.cache.0.lock().ok()?;
        if guard.hwnd != hwnd || guard.generation != generation {
            return None;
        }
        let mut state = guard.state.clone();
        state.is_menu_open = menu_open;
        // Keep fullscreen state fresh via 500 ms TTL cache without touching COM on every keystroke.
        if is_fullscreen_game_cached() {
            state.is_fullscreen_game = true;
            state.focus_verified = false;
        }
        Some(state)
    }

    /// Queries the active caret bounding box, control bounds, font metrics, and dark theme.
    ///
    /// Reuses Stage-1 metadata + DWM dark-mode cached on `(hwnd, generation)` to avoid running
    /// `collect_stage1_info()` twice per keystroke!
    pub fn query_caret(&self) -> Result<CaretContext, CoreError> {
        let fg_hwnd = foreground_hwnd_isize();
        if fg_hwnd == 0 {
            return Ok(CaretContext::default());
        }
        let cur_gen = self.generation.load(Ordering::Acquire);

        let cached_s1 = self.cache.0.lock().ok().and_then(|g| {
            if g.hwnd == fg_hwnd && g.generation == cur_gen {
                g.stage1.as_ref().map(|s1| (Arc::clone(s1), g.dark_theme))
            } else {
                None
            }
        });

        let (stage1, dark_theme) = match cached_s1 {
            Some(hit) => hit,
            None => (
                Arc::new(collect_stage1_info(fg_hwnd)),
                detect_dark_theme(HWND(fg_hwnd as *mut c_void)),
            ),
        };

        if stage1.blocks_uia() {
            return Ok(CaretContext {
                rect: None,
                control_bounds: None,
                font_height_px: None,
                font_family: None,
                is_end_of_line: false,
                is_dark_theme: dark_theme,
                app_category: stage1.app_category,
                process_name: stage1.process_name.clone(),
                window_title: stage1.window_title.clone(),
                is_chromium_or_electron: stage1.is_chromium_or_electron,
            });
        }

        let (reply_tx, reply_rx) = bounded(1);
        if self
            .tx
            .try_send(UiaRequest::QueryCaret {
                hwnd: fg_hwnd,
                stage1: Arc::clone(&stage1),
                dark_theme,
                reply: reply_tx,
            })
            .is_ok()
        {
            if let Ok(ctx) = reply_rx.recv_timeout(CARET_QUERY_TIMEOUT) {
                return Ok(ctx);
            }
        }

        // Bounded fallback to pure Win32 Tier-2 caret query if UIA MTA worker timed out.
        Ok(query_caret_win32_fallback(&stage1))
    }

    /// Up to `chars` characters in front of the caret and the one behind it, from UI Automation or
    /// else from the window itself. `None` if the
    /// application does not tell, or not in time. Only for a field that passed the focus gate.
    pub fn read_around_caret(&self, chars: usize) -> Option<(String, String)> {
        let (reply, answer) = bounded(1);
        self.tx.try_send(UiaRequest::ReadAroundCaret { chars, reply }).ok()?;
        answer.recv_timeout(CARET_QUERY_TIMEOUT).ok()?
    }
}

impl Drop for UiaWorker {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            end_worker(&self.stop, &self.tx, UiaRequest::Shutdown, handle);
        }
    }
}

/// Ends the thread behind `tx`. One that waits for a program that hangs is left behind: it ends with
/// the process, which would otherwise stay and keep TR Flow from being started again.
fn end_worker<T>(stop: &AtomicBool, tx: &Sender<T>, shutdown: T, handle: JoinHandle<()>) {
    stop.store(true, Ordering::Release);
    // Wakes it if it waits for a request; with a full queue it is awake anyway.
    let _ = tx.try_send(shutdown);
    let deadline = Instant::now() + END_WAIT;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            warn!("the UIA worker did not end in time");
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let _ = handle.join();
}

/// Lock-free handle used by the WinEvent callback to fail-closed immediately on focus change
/// and schedule async Stage-2 UIA verification.
#[derive(Clone)]
pub struct FocusNotifier {
    tx: Sender<UiaRequest>,
    generation: Arc<AtomicU64>,
}

impl FocusNotifier {
    /// Immediately invalidates any previously verified focus (fail-closed) and queues async
    /// Stage-2 verification for `hwnd`.
    pub fn notify_focus_changed(&self, hwnd: isize) {
        invalidate_fullscreen_cache();
        let next_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        // Focus events name the control inside the window, but `query_focus` asks about the window.
        let foreground = foreground_hwnd_isize();
        let target_hwnd = if foreground != 0 { foreground } else { hwnd };
        if target_hwnd != 0 {
            let _ = self.tx.try_send(UiaRequest::VerifyFocus {
                hwnd: target_hwnd,
                generation: next_gen,
            });
        }
    }
}

struct ComMtaGuard {
    initialized: bool,
}

impl ComMtaGuard {
    fn init() -> Self {
        // SAFETY: Initializes COM in MTA mode for the dedicated UIA worker thread.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self {
            initialized: hr.is_ok(),
        }
    }
}

impl Drop for ComMtaGuard {
    fn drop(&mut self) {
        if self.initialized {
            // SAFETY: Balances `CoInitializeEx` on the same thread.
            unsafe { CoUninitialize() };
        }
    }
}

fn uia_worker_loop(
    rx: crossbeam_channel::Receiver<UiaRequest>,
    stop: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    is_menu_open: Arc<AtomicBool>,
    cache: Arc<(Mutex<CachedFocus>, Condvar)>,
) {
    let _com = ComMtaGuard::init();
    // SAFETY: COM is initialized in MTA mode on this thread; `CUIAutomation` is MTA-safe.
    let automation: Option<IUIAutomation> =
        unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok() };

    if automation.is_none() {
        warn!("CUIAutomation initialization failed; focus gate will remain fail-closed");
    }

    while let Ok(req) = rx.recv() {
        // What still waits no longer matters, and the request to end may not have found room.
        if stop.load(Ordering::Acquire) {
            break;
        }
        match req {
            UiaRequest::Shutdown => break,
            UiaRequest::VerifyFocus {
                mut hwnd,
                generation: mut generation_id,
            } => {
                // Coalesce bursty focus events to verify only the latest pending focus target.
                while let Ok(next) = rx.try_recv() {
                    match next {
                        UiaRequest::VerifyFocus {
                            hwnd: next_hwnd,
                            generation: next_gen,
                        } => {
                            hwnd = next_hwnd;
                            generation_id = next_gen;
                        }
                        UiaRequest::QueryCaret {
                            hwnd: caret_hwnd,
                            stage1,
                            dark_theme,
                            reply,
                        } => {
                            let ctx = query_caret_on_worker(
                                automation.as_ref(),
                                caret_hwnd,
                                &stage1,
                                dark_theme,
                            );
                            let _ = reply.send(ctx);
                        }
                        UiaRequest::ReadAroundCaret { chars, reply } => {
                            let _ = reply.send(read_around_caret(automation.as_ref(), chars));
                        }
                        UiaRequest::Shutdown => return,
                    }
                }

                // Skip stale request if a newer focus change already invalidated it.
                if generation.load(Ordering::Acquire) != generation_id {
                    continue;
                }

                let stage1 = Arc::new(collect_stage1_info(hwnd));
                let dark_theme = detect_dark_theme(HWND(hwnd as *mut c_void));
                let menu_open = is_menu_open.load(Ordering::Acquire);

                // Stage 1 gate: NEVER touch COM/UIA when denylisted, fullscreen, sensitive, or ES_PASSWORD!
                let uia_verified = if stage1.blocks_uia() {
                    None
                } else {
                    automation.as_ref().and_then(inspect_focused_element_uia)
                };

                let probe = UiaFocusProbe {
                    hwnd: stage1.hwnd,
                    process_name: stage1.process_name.clone(),
                    window_title: stage1.window_title.clone(),
                    is_menu_open: menu_open,
                    is_fullscreen_game: stage1.is_fullscreen_game,
                    has_es_password_style: stage1.has_es_password,
                    uia_verified,
                };
                let state = evaluate_focus_gate(&probe);

                // Commit only if generation is still current and wake any waiting `query_focus` immediately!
                if generation.load(Ordering::Acquire) == generation_id {
                    let (lock, cv) = &*cache;
                    if let Ok(mut guard) = lock.lock() {
                        guard.store(CachedFocus {
                            hwnd,
                            generation: generation_id,
                            state,
                            stage1: Some(stage1),
                            dark_theme,
                            asked_at_ms: monotonic_now_ms(),
                            asked_again: 0,
                        });
                        cv.notify_all();
                    }
                }
            }
            UiaRequest::QueryCaret {
                hwnd,
                stage1,
                dark_theme,
                reply,
            } => {
                let ctx = query_caret_on_worker(automation.as_ref(), hwnd, &stage1, dark_theme);
                let _ = reply.send(ctx);
            }
            UiaRequest::ReadAroundCaret { chars, reply } => {
                let _ = reply.send(read_around_caret(automation.as_ref(), chars));
            }
        }
    }
}

fn inspect_focused_element_uia(uia: &IUIAutomation) -> Option<UiaElementInfo> {
    // SAFETY: Called exclusively on the MTA COM UIA worker thread.
    let element: IUIAutomationElement = unsafe { uia.GetFocusedElement().ok()? };

    // Without an answer nothing is verified, and it is asked again later.
    if unsafe { element.CurrentIsPassword() }.ok()?.as_bool() {
        return Some(UiaElementInfo {
            is_password_property: true,
            is_enabled: false,
            is_editable_control: false,
            is_read_only: true,
        });
    }

    // Secondary native HWND ES_PASSWORD check on the focused element itself.
    if let Ok(native_hwnd) = unsafe { element.CurrentNativeWindowHandle() } {
        if !native_hwnd.0.is_null() && has_es_password_style(native_hwnd) {
            return Some(UiaElementInfo {
                is_password_property: true,
                is_enabled: false,
                is_editable_control: false,
                is_read_only: true,
            });
        }
    }

    let is_enabled = unsafe { element.CurrentIsEnabled().map(|b| b.as_bool()).unwrap_or(false) };
    if !is_enabled {
        return Some(UiaElementInfo {
            is_password_property: false,
            is_enabled: false,
            is_editable_control: false,
            is_read_only: true,
        });
    }

    let control_type = unsafe { element.CurrentControlType().ok() };
    let is_edit_or_doc = control_type == Some(UIA_EditControlTypeId)
        || control_type == Some(UIA_DocumentControlTypeId);

    let has_text_pattern = unsafe {
        element
            .GetCurrentPatternAs::<IUIAutomationTextPattern2>(UIA_TextPattern2Id)
            .is_ok()
            || element
                .GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
                .is_ok()
    };

    let value_pattern = unsafe {
        element
            .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
            .ok()
    };

    let is_read_only = value_pattern
        .as_ref()
        .and_then(|vp| unsafe { vp.CurrentIsReadOnly().ok() })
        .map(|b| b.as_bool())
        .unwrap_or(false);

    let is_editable_control = is_edit_or_doc || has_text_pattern || value_pattern.is_some();

    Some(UiaElementInfo {
        is_password_property: false,
        is_enabled,
        is_editable_control,
        is_read_only,
    })
}

fn query_caret_on_worker(
    automation: Option<&IUIAutomation>,
    hwnd_raw: isize,
    stage1: &Stage1Info,
    dark_theme: Option<bool>,
) -> CaretContext {
    let fg_hwnd = HWND(hwnd_raw as *mut c_void);

    if stage1.blocks_uia() {
        return CaretContext {
            rect: None,
            control_bounds: None,
            font_height_px: None,
            font_family: None,
            is_end_of_line: false,
            is_dark_theme: dark_theme,
            app_category: stage1.app_category,
            process_name: stage1.process_name.clone(),
            window_title: stage1.window_title.clone(),
            is_chromium_or_electron: stage1.is_chromium_or_electron,
        };
    }

    let mut ctx = CaretContext {
        rect: None,
        control_bounds: None,
        font_height_px: None,
        font_family: None,
        is_end_of_line: true,
        is_dark_theme: dark_theme,
        app_category: stage1.app_category,
        process_name: stage1.process_name.clone(),
        window_title: stage1.window_title.clone(),
        is_chromium_or_electron: stage1.is_chromium_or_electron,
    };

    // Tier 1: UIA TextPattern2::GetCaretRange -> TextPattern::GetSelection
    if let Some(uia) = automation {
        if let Some(tier1) = query_caret_tier1_uia(uia, fg_hwnd) {
            ctx.rect = tier1.caret_rect;
            ctx.control_bounds = tier1.control_bounds;
            ctx.font_height_px = tier1.font_height_px;
            ctx.font_family = tier1.font_family;
            ctx.is_end_of_line = tier1.is_end_of_line;
        }
    }

    // Tier 2: Win32 GetGUIThreadInfo + ClientToScreen fallback
    if ctx.rect.is_none() || ctx.control_bounds.is_none() {
        let fallback = query_caret_win32_fallback(stage1);
        if ctx.rect.is_none() {
            ctx.rect = fallback.rect;
        }
        if ctx.control_bounds.is_none() {
            ctx.control_bounds = fallback.control_bounds;
        }
    }

    ctx
}

struct Tier1CaretResult {
    caret_rect: Option<Rect>,
    control_bounds: Option<Rect>,
    font_height_px: Option<f32>,
    font_family: Option<String>,
    is_end_of_line: bool,
}

fn query_caret_tier1_uia(uia: &IUIAutomation, fg_hwnd: HWND) -> Option<Tier1CaretResult> {
    let element: IUIAutomationElement = unsafe { uia.GetFocusedElement().ok()? };

    let control_bounds = unsafe { element.CurrentBoundingRectangle().ok() }
        .map(win32_rect_to_core_rect)
        .filter(|r| !r.is_empty());

    let range = get_caret_text_range(&element);
    let Some(range) = range else {
        return Some(Tier1CaretResult {
            caret_rect: None,
            control_bounds,
            font_height_px: None,
            font_family: None,
            is_end_of_line: true,
        });
    };

    // Primary bounding rect directly from caret range.
    let mut caret_rect = extract_first_rect_from_range(&range);

    // Chromium 0-length collapsed range fallback: clone range, step back 1 character
    // via MoveEndpointByUnit (or ExpandToEnclosingUnit(Character)) and take its right edge.
    if caret_rect.is_none() || caret_rect.is_some_and(|r| r.height <= 0) {
        if let Some(prev_char_rect) = chromium_collapsed_range_fallback(&range) {
            caret_rect = Some(prev_char_rect);
        }
    }

    // Normalize coordinates to PerMonitorV2 physical pixels if needed.
    let target_hwnd = unsafe { element.CurrentNativeWindowHandle().ok() }
        .filter(|h| !h.0.is_null())
        .unwrap_or(fg_hwnd);
    if let Some(r) = caret_rect {
        caret_rect = Some(normalize_rect_to_physical_pixels(target_hwnd, r));
    }

    let is_end_of_line = detect_end_of_line(&range);

    let dpi = monitor_dpi_for_rect_or_hwnd(caret_rect, target_hwnd);
    let (font_height_px, font_family) = extract_font_attributes(&range, dpi);

    Some(Tier1CaretResult {
        caret_rect,
        control_bounds,
        font_height_px,
        font_family,
        is_end_of_line,
    })
}

fn read_around_caret(automation: Option<&IUIAutomation>, chars: usize) -> Option<(String, String)> {
    automation.and_then(|uia| read_around_caret_uia(uia, chars)).or_else(|| {
        let mut gui = GUITHREADINFO { cbSize: size_of::<GUITHREADINFO>() as u32, ..Default::default() };
        // SAFETY: Fills a local value for the thread in front.
        unsafe { GetGUIThreadInfo(0, &mut gui) }.ok()?;
        classic_edit::read_around_caret(gui.hwndFocus, chars)
    })
}

fn read_around_caret_uia(uia: &IUIAutomation, chars: usize) -> Option<(String, String)> {
    // SAFETY: Called exclusively on the MTA COM UIA worker thread.
    unsafe {
        let caret = get_caret_text_range(&uia.GetFocusedElement().ok()?)?;
        let (start, end) = (TextPatternRangeEndpoint_Start, TextPatternRangeEndpoint_End);
        let before = caret.Clone().ok()?;
        before.MoveEndpointByRange(end, &caret, start).ok()?;
        before.MoveEndpointByUnit(start, TextUnit_Character, -(chars as i32)).ok()?;
        let after = caret.Clone().ok()?;
        after.MoveEndpointByRange(start, &caret, end).ok()?;
        after.MoveEndpointByUnit(end, TextUnit_Character, 1).ok()?;
        Some((before.GetText(-1).ok()?.to_string(), after.GetText(-1).ok()?.to_string()))
    }
}

fn get_caret_text_range(element: &IUIAutomationElement) -> Option<IUIAutomationTextRange> {
    // 1. Prefer TextPattern2::GetCaretRange
    if let Ok(tp2) =
        unsafe { element.GetCurrentPatternAs::<IUIAutomationTextPattern2>(UIA_TextPattern2Id) }
    {
        let mut is_active = BOOL(0);
        if let Ok(range) = unsafe { tp2.GetCaretRange(&mut is_active) } {
            return Some(range);
        }
    }

    // 2. Fallback to TextPattern::GetSelection()[0]
    if let Ok(tp) =
        unsafe { element.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId) }
    {
        if let Ok(selection) = unsafe { tp.GetSelection() } {
            let count = unsafe { selection.Length().unwrap_or(0) };
            if count > 0 {
                if let Ok(range) = unsafe { selection.GetElement(0) } {
                    return Some(range);
                }
            }
        }
    }

    None
}

fn chromium_collapsed_range_fallback(range: &IUIAutomationTextRange) -> Option<Rect> {
    let cloned = unsafe { range.Clone().ok()? };

    // Try moving the start endpoint backward by 1 character to measure the preceding glyph.
    let moved = unsafe {
        cloned
            .MoveEndpointByUnit(TextPatternRangeEndpoint_Start, TextUnit_Character, -1)
            .unwrap_or(0)
    };

    if moved != 0 {
        if let Some(char_rect) = extract_first_rect_from_range(&cloned) {
            if char_rect.height > 0 {
                return Some(Rect::new(
                    char_rect.right(),
                    char_rect.y,
                    2,
                    char_rect.height,
                ));
            }
        }
    }

    // Fallback: ExpandToEnclosingUnit(TextUnit_Character) on a fresh clone.
    let expanded = unsafe { range.Clone().ok()? };
    if unsafe { expanded.ExpandToEnclosingUnit(TextUnit_Character).is_ok() } {
        if let Some(char_rect) = extract_first_rect_from_range(&expanded) {
            if char_rect.height > 0 {
                return Some(Rect::new(
                    char_rect.right(),
                    char_rect.y,
                    2,
                    char_rect.height,
                ));
            }
        }
    }

    None
}

fn detect_end_of_line(range: &IUIAutomationTextRange) -> bool {
    let Ok(probe) = (unsafe { range.Clone() }) else {
        return true;
    };
    let moved = unsafe {
        probe
            .MoveEndpointByUnit(TextPatternRangeEndpoint_End, TextUnit_Character, 1)
            .unwrap_or(0)
    };
    if moved <= 0 {
        return true;
    }
    match unsafe { probe.GetText(1) } {
        Ok(bstr) => {
            let s = bstr.to_string();
            s.is_empty() || s.starts_with('\r') || s.starts_with('\n')
        }
        Err(_) => true,
    }
}

fn extract_font_attributes(
    range: &IUIAutomationTextRange,
    dpi: u32,
) -> (Option<f32>, Option<String>) {
    let font_height_px = unsafe { range.GetAttributeValue(UIA_FontSizeAttributeId).ok() }
        .and_then(|var| f64::try_from(&var).ok())
        .filter(|&pt| pt > 1.0 && pt < 400.0)
        .map(|pt| (pt as f32) * (dpi as f32) / 72.0);

    let font_family = unsafe { range.GetAttributeValue(UIA_FontNameAttributeId).ok() }
        .and_then(|var| BSTR::try_from(&var).ok())
        .map(|b| b.to_string())
        .filter(|s| !s.trim().is_empty());

    (font_height_px, font_family)
}

fn extract_first_rect_from_range(range: &IUIAutomationTextRange) -> Option<Rect> {
    let psa: *mut SAFEARRAY = unsafe { range.GetBoundingRectangles().ok()? };
    if psa.is_null() {
        return None;
    }

    let result = read_first_rect_from_safearray(psa);

    // SAFETY: Release the SAFEARRAY allocated by UIA COM server.
    unsafe {
        let _ = SafeArrayDestroy(psa);
    }

    result
}

#[link(name = "oleaut32")]
extern "system" {
    fn SafeArrayDestroy(psa: *mut SAFEARRAY) -> i32;
}

fn read_first_rect_from_safearray(psa: *const SAFEARRAY) -> Option<Rect> {
    // SAFETY: `psa` is a non-null SAFEARRAY returned by `GetBoundingRectangles` containing
    // contiguous `f64` values `[left, top, width, height, ...]`.
    let sa = unsafe { &*psa };
    if sa.cDims == 0 || sa.pvData.is_null() || sa.cbElements as usize != size_of::<f64>() {
        return None;
    }
    let count = sa.rgsabound[0].cElements as usize;
    if count < 4 {
        return None;
    }

    let doubles = unsafe { std::slice::from_raw_parts(sa.pvData as *const f64, count) };
    let left = doubles[0];
    let top = doubles[1];
    let width = doubles[2];
    let height = doubles[3];

    if !left.is_finite() || !top.is_finite() || !width.is_finite() || !height.is_finite() {
        return None;
    }

    let w = width.round() as i32;
    let h = height.round() as i32;
    if h <= 0 && w <= 0 {
        return None;
    }

    Some(Rect::new(
        left.round() as i32,
        top.round() as i32,
        w.max(1),
        h.max(1),
    ))
}

/// Tier 2 Win32 caret fallback (`GetGUIThreadInfo` + `ClientToScreen` + physical DPI).
fn query_caret_win32_fallback(stage1: &Stage1Info) -> CaretContext {
    let fg_hwnd = HWND(stage1.hwnd as *mut c_void);
    let mut caret_rect = None;
    let mut control_bounds = None;

    let mut gui = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };

    // SAFETY: `cbSize` is initialized; `GetGUIThreadInfo` writes into stack-owned `gui`.
    if unsafe { GetGUIThreadInfo(stage1.thread_id, &mut gui).is_ok() } {
        if !gui.hwndCaret.0.is_null() {
            let rc = gui.rcCaret;
            if rc.right > rc.left || rc.bottom > rc.top {
                let mut tl = POINT {
                    x: rc.left,
                    y: rc.top,
                };
                let mut br = POINT {
                    x: rc.right,
                    y: rc.bottom,
                };
                // SAFETY: `gui.hwndCaret` is a valid HWND reported by `GetGUIThreadInfo`.
                let ok1 = unsafe { ClientToScreen(gui.hwndCaret, &mut tl).as_bool() };
                let ok2 = unsafe { ClientToScreen(gui.hwndCaret, &mut br).as_bool() };
                if ok1 && ok2 {
                    let raw = Rect::new(
                        tl.x,
                        tl.y,
                        (br.x - tl.x).max(1),
                        (br.y - tl.y).max(1),
                    );
                    caret_rect = Some(normalize_rect_to_physical_pixels(gui.hwndCaret, raw));
                }
            }
        }

        let bounds_hwnd = if !gui.hwndFocus.0.is_null() {
            gui.hwndFocus
        } else {
            fg_hwnd
        };
        let mut wr = RECT::default();
        if unsafe { GetWindowRect(bounds_hwnd, &mut wr).is_ok() } {
            let r = win32_rect_to_core_rect(wr);
            if !r.is_empty() {
                control_bounds = Some(normalize_rect_to_physical_pixels(bounds_hwnd, r));
            }
        }
    }

    CaretContext {
        rect: caret_rect,
        control_bounds,
        font_height_px: caret_rect.map(|r| r.height as f32),
        font_family: None,
        is_end_of_line: true,
        is_dark_theme: detect_dark_theme(fg_hwnd),
        app_category: stage1.app_category,
        process_name: stage1.process_name.clone(),
        window_title: stage1.window_title.clone(),
        is_chromium_or_electron: stage1.is_chromium_or_electron,
    }
}

/// Converts a logical screen-space `Rect` to PerMonitorV2 physical pixels when the target
/// window is not itself Per-Monitor DPI aware.
fn normalize_rect_to_physical_pixels(hwnd: HWND, rect: Rect) -> Rect {
    if hwnd.0.is_null() {
        return rect;
    }

    // SAFETY: Standard Win32 DPI awareness inspection for `hwnd`.
    let awareness = unsafe {
        let ctx = GetWindowDpiAwarenessContext(hwnd);
        GetAwarenessFromDpiAwarenessContext(ctx)
    };
    if awareness == DPI_AWARENESS_PER_MONITOR_AWARE {
        return rect;
    }

    let mut tl = POINT {
        x: rect.x,
        y: rect.y,
    };
    let mut br = POINT {
        x: rect.right(),
        y: rect.bottom(),
    };

    // SAFETY: `LogicalToPhysicalPointForPerMonitorDPI` converts in-place without side effects.
    let ok1 = unsafe { LogicalToPhysicalPointForPerMonitorDPI(hwnd, &mut tl).as_bool() };
    let ok2 = unsafe { LogicalToPhysicalPointForPerMonitorDPI(hwnd, &mut br).as_bool() };
    if ok1 && ok2 {
        Rect::new(tl.x, tl.y, (br.x - tl.x).max(1), (br.y - tl.y).max(1))
    } else {
        rect
    }
}

fn monitor_dpi_for_rect_or_hwnd(rect: Option<Rect>, hwnd: HWND) -> u32 {
    let hmon = if let Some(r) = rect {
        let pt = POINT { x: r.x, y: r.y };
        unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) }
    } else {
        unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) }
    };

    let mut dpi_x: u32 = 96;
    let mut dpi_y: u32 = 96;
    if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y).is_ok() }
        && dpi_y > 0
    {
        dpi_y
    } else {
        96
    }
}

fn win32_rect_to_core_rect(rc: RECT) -> Rect {
    Rect::new(
        rc.left,
        rc.top,
        rc.right.saturating_sub(rc.left),
        rc.bottom.saturating_sub(rc.top),
    )
}

/// Collects Stage-1 Win32 metadata for `hwnd_raw` without touching COM or UIA.
fn collect_stage1_info(hwnd_raw: isize) -> Stage1Info {
    let hwnd = HWND(hwnd_raw as *mut c_void);
    if hwnd.0.is_null() {
        return Stage1Info::default();
    }

    let mut pid: u32 = 0;
    // SAFETY: `GetWindowThreadProcessId` writes the process ID into `pid`.
    let thread_id = unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };

    let process_name = query_process_basename(pid);
    let window_title = query_window_title(hwnd);
    let is_denylisted = is_process_denylisted(&process_name);
    let fullscreen = is_fullscreen_game_cached();
    let sensitive = is_sensitive_window_title(&window_title);
    let has_es_password = check_focused_hwnd_es_password(thread_id, hwnd);
    let app_category = classify_app_category(&process_name, &window_title);
    let chromium = is_chromium_or_electron(&process_name);

    debug!(
        hwnd = hwnd_raw,
        process = %process_name,
        denylisted = is_denylisted,
        fullscreen = fullscreen,
        sensitive = sensitive,
        es_password = has_es_password,
        "stage-1 focus probe"
    );

    Stage1Info {
        hwnd: hwnd_raw,
        thread_id,
        process_name,
        window_title,
        app_category,
        is_denylisted,
        is_fullscreen_game: fullscreen,
        is_sensitive_title: sensitive,
        has_es_password,
        is_chromium_or_electron: chromium,
    }
}

/// Returns the current foreground window handle as `isize` (0 if none).
pub fn foreground_hwnd_isize() -> isize {
    // SAFETY: `GetForegroundWindow` is thread-safe and returns a handle or null.
    unsafe { GetForegroundWindow().0 as isize }
}

/// Returns the Win32 thread ID owning the current foreground window (0 if none).
pub fn foreground_thread_id() -> u32 {
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.0.is_null() {
        return 0;
    }
    unsafe { GetWindowThreadProcessId(hwnd, None) }
}

fn query_process_basename(pid: u32) -> String {
    if pid == 0 {
        return String::new();
    }
    // SAFETY: Least-privilege `PROCESS_QUERY_LIMITED_INFORMATION` open + close.
    let Ok(handle) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }) else {
        return String::new();
    };

    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe {
        QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            windows::core::PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok()
    };
    let _ = unsafe { CloseHandle(handle) };

    if !ok || len == 0 {
        return String::new();
    }
    let full = String::from_utf16_lossy(&buf[..len as usize]);
    normalize_process_basename(&full)
}

fn query_window_title(hwnd: HWND) -> String {
    // SAFETY: `GetWindowTextLengthW` / `GetWindowTextW` safely handle cross-process windows.
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    if len <= 0 {
        return String::new();
    }
    let mut buf = vec![0u16; (len as usize) + 1];
    let copied = unsafe { GetWindowTextW(hwnd, &mut buf) };
    if copied <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buf[..copied as usize])
}

fn check_focused_hwnd_es_password(thread_id: u32, fg_hwnd: HWND) -> bool {
    if has_es_password_style(fg_hwnd) {
        return true;
    }
    if thread_id == 0 {
        return false;
    }
    let mut gui = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    if unsafe { GetGUIThreadInfo(thread_id, &mut gui).is_ok() } && !gui.hwndFocus.0.is_null() {
        return has_es_password_style(gui.hwndFocus);
    }
    false
}

/// Checks whether a classic Win32 Edit/RichEdit control has the `ES_PASSWORD` (`0x0020`) style bit.
fn has_es_password_style(hwnd: HWND) -> bool {
    if hwnd.0.is_null() {
        return false;
    }
    let mut cls = [0u16; 64];
    let len = unsafe { GetClassNameW(hwnd, &mut cls) };
    if len <= 0 {
        return false;
    }
    let class_name = String::from_utf16_lossy(&cls[..len as usize]).to_ascii_lowercase();
    let is_edit_class = class_name == "edit" || class_name.contains("richedit");
    if !is_edit_class {
        return false;
    }
    let style = unsafe { GetWindowLongW(hwnd, GWL_STYLE) };
    (style & ES_PASSWORD_STYLE) != 0
}

fn detect_dark_theme(hwnd: HWND) -> Option<bool> {
    // Only query per-window DWM immersive dark mode here; `overlay-ui::ThemeResolver` already
    // caches the global HKCU `AppsUseLightTheme` registry key for 5 s when this returns `None`.
    if !hwnd.0.is_null() {
        let mut dark: BOOL = BOOL(0);
        let hr = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&mut dark as *mut BOOL).cast::<c_void>(),
                size_of::<BOOL>() as u32,
            )
        };
        if hr.is_ok() {
            return Some(dark.as_bool());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Whether a worker that takes `each` for a request ends within three seconds, with its queue full.
    fn ends_in_time(each: Duration) -> bool {
        let (tx, rx) = bounded::<u32>(4);
        let stop = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            // Busy already while the queue fills up.
            thread::sleep(each);
            while let Ok(request) = rx.recv() {
                if seen.load(Ordering::Acquire) || request == 0 {
                    break;
                }
                thread::sleep(each);
            }
        });
        while tx.try_send(1).is_ok() {}
        let (done, wait) = bounded(1);
        thread::spawn(move || {
            end_worker(&stop, &tx, 0, handle);
            let _ = done.send(());
        });
        wait.recv_timeout(Duration::from_secs(3)).is_ok()
    }

    #[test]
    fn ending_does_not_wait_for_a_full_queue_or_a_program_that_hangs() {
        assert!(ends_in_time(Duration::from_millis(50)), "full queue");
        assert!(ends_in_time(Duration::from_secs(60)), "program that hangs");
    }

    /// Types for `ms` with a key every 30 ms and returns when it was asked again. `answer` is what the
    /// application says then.
    fn asked_while_typing(cache: &mut CachedFocus, ms: u64, answer: &UiaFocusProbe) -> Vec<u64> {
        let mut asked = Vec::new();
        for now in (0..ms).step_by(30) {
            if cache.ask_again(now) {
                asked.push(now);
                cache.store(answer_at(now, answer));
            }
        }
        asked
    }

    fn answer_at(now: u64, probe: &UiaFocusProbe) -> CachedFocus {
        CachedFocus {
            hwnd: 1,
            generation: 7,
            state: evaluate_focus_gate(probe),
            asked_at_ms: now,
            ..Default::default()
        }
    }

    #[test]
    fn a_field_taken_for_something_else_at_first_is_recognised_later() {
        let ready = valid_probe();
        let silent = UiaFocusProbe { uia_verified: None, ..valid_probe() };
        let mut page = valid_probe();
        page.uia_verified.as_mut().unwrap().is_editable_control = false;
        for first in [silent, page] {
            let mut cache = answer_at(0, &first);
            assert!(!cache.state.can_suggest());
            let asked = asked_while_typing(&mut cache, 2_000, &ready);
            assert_eq!(asked, [300], "once, not with every key");
            assert!(cache.state.can_suggest());
        }
    }

    #[test]
    fn where_nothing_can_be_written_it_is_asked_ever_less_often() {
        let silent = UiaFocusProbe { uia_verified: None, ..valid_probe() };
        let asked = asked_while_typing(&mut answer_at(0, &silent), 60_000, &silent);
        assert!((5..=20).contains(&asked.len()), "{asked:?}");
        assert!(asked.windows(2).last().unwrap().iter().max().unwrap() - asked[asked.len() - 2] >= 4_000);
        // Another window starts from the beginning.
        let mut cache = answer_at(60_000, &silent);
        assert!(cache.ask_again(60_300));
    }

    #[test]
    fn passwords_and_forbidden_programs_are_not_asked_about_again() {
        let mut password = valid_probe();
        password.uia_verified.as_mut().unwrap().is_password_property = true;
        let title = UiaFocusProbe { window_title: "Şifre".into(), ..valid_probe() };
        let editor = UiaFocusProbe { process_name: "code.exe".into(), ..valid_probe() };
        for probe in [password, title, editor, valid_probe()] {
            assert_eq!(asked_while_typing(&mut answer_at(0, &probe), 60_000, &probe), []);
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
