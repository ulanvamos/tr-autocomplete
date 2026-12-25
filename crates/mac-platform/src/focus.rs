//! What has the focus, whether TR Flow may read it, and where its caret is, asked through the
//! Accessibility API.
//!
//! Everything fails closed: without a clear answer nothing is suggested. Programs that are kept out
//! (terminals, password managers) are recognised by name and never asked anything.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use block2::RcBlock;
use core_types::keys::monotonic_now_ms;
use core_types::policy::{
    classify_app_category, evaluate_focus_gate, is_chromium_or_electron, is_process_denylisted,
    is_sensitive_window_title, UiaElementInfo, UiaFocusProbe,
};
use core_types::{CaretContext, FocusState, Rect};
use crossbeam_channel::{unbounded, Receiver, Sender};
use objc2_app_kit::{
    NSRunningApplication, NSWorkspace, NSWorkspaceDidActivateApplicationNotification,
};
use objc2_foundation::NSNotification;
use tracing::debug;

use crate::ffi::{
    kCFBooleanTrue, kCFRunLoopDefaultMode, AXObserverAddNotification, AXObserverCreate,
    AXObserverGetRunLoopSource, AXUIElementCopyAttributeValue,
    AXUIElementCopyParameterizedAttributeValue, AXUIElementCreateApplication,
    AXUIElementCreateSystemWide, AXUIElementIsAttributeSettable, AXUIElementSetAttributeValue,
    AXUIElementSetMessagingTimeout, CFAttributedStringGetAttributes, CFAttributedStringGetLength,
    CFAttributedStringGetTypeID, CFDictionaryGetTypeID, CFDictionaryGetValue, CFGetTypeID, CFRange,
    CFRunLoopAddSource, CFRunLoopGetCurrent, CFRunLoopRemoveSource, CFRunLoopRunInMode,
    CFRunLoopStop, CFTypeRef, CGRect, Cf, IsSecureEventInputEnabled,
};
use crate::tap::{KeyFilter, RawEvent};
use crate::typed::LastTyped;

/// Longest wait for one answer. A program that hangs must not hold up TR Flow for long.
const ANSWER_LIMIT_SECS: f32 = 0.1;
/// How long an answer counts that nothing would correct: an unclear one, since browsers need a moment
/// until they describe their pages, and any answer from a program that does not report its changes.
const UNWATCHED_FOR: Duration = Duration::from_millis(250);
/// How long the first key after a focus change waits for a program that does not say yet what has the
/// focus. Without it that letter would be lost, and what follows would look like a word of its own.
const FIRST_ANSWER_WAIT: Duration = Duration::from_millis(150);
/// Longest wait for an application to show the letters that were typed before the caret is believed.
const CATCH_UP_WAIT: Duration = Duration::from_millis(80);
/// How long a clear answer counts in a program that reports its changes. Some forget one.
const WATCHED_FOR: Duration = Duration::from_secs(1);

/// The program in front, as the main thread reports it.
#[derive(Debug, Default)]
pub struct Front {
    pid: AtomicI32,
    /// Counts focus changes. Anything learned under an earlier number is void.
    generation: AtomicU64,
    /// Counts changes of window titles, which can turn an ordinary page into a login page.
    titles: AtomicU64,
    /// The program whose changes are being reported, 0 if there is none.
    watched: AtomicI32,
    /// Counts the times the focus turned out to be elsewhere without a report.
    unreported: AtomicU32,
    name: Mutex<(i32, String)>,
    menu_open: AtomicBool,
}

impl Front {
    /// The program in front as a number, 0 if there is none. It is another number after a change of
    /// the focus that was not reported, so that what was typed before is not taken for the beginning.
    #[must_use]
    pub fn window(&self) -> isize {
        match self.pid.load(Ordering::Acquire) {
            pid if pid <= 0 => 0,
            pid => (self.unreported.load(Ordering::Acquire) as isize) << 32 | pid as isize,
        }
    }

    /// Another number whenever text would now go somewhere else.
    #[must_use]
    pub fn target(&self) -> isize {
        self.generation.load(Ordering::Acquire) as isize
    }

    #[must_use]
    pub fn is_menu_open(&self) -> bool {
        self.menu_open.load(Ordering::Acquire)
    }

    fn name_of(&self, pid: i32) -> String {
        self.name.lock().ok().filter(|n| n.0 == pid).map(|n| n.1.clone()).unwrap_or_default()
    }
}

/// Bundle identifier of a program, or the name of its file if it has none.
fn program_name(app: &NSRunningApplication) -> String {
    if let Some(id) = app.bundleIdentifier() {
        return id.to_string();
    }
    app.executableURL()
        .and_then(|url| url.lastPathComponent())
        .map(|name| name.to_string())
        .unwrap_or_default()
}

/// Reports focus changes to the daemon: program switches from the workspace, and changes inside the
/// program in front from an accessibility observer on a thread of its own.
pub struct FocusWatcher {
    pub front: Arc<Front>,
    stop: Arc<AtomicBool>,
    run_loop: Arc<AtomicPtr<c_void>>,
    handle: Option<JoinHandle<()>>,
}

struct Reporter {
    front: Arc<Front>,
    filter: Arc<KeyFilter>,
}

impl Reporter {
    fn focus_changed(&self) {
        self.filter.disarm();
        self.front.generation.fetch_add(1, Ordering::AcqRel);
        let event = RawEvent::FocusChanged { window: self.front.window(), at: monotonic_now_ms() };
        let _ = self.filter.tx.try_send(event);
    }

    fn program_changed(&self, pid: i32, name: String) {
        if let Ok(mut current) = self.front.name.lock() {
            *current = (pid, name);
        }
        self.front.menu_open.store(false, Ordering::Release);
        self.front.pid.store(pid, Ordering::Release);
        self.focus_changed();
    }
}

impl FocusWatcher {
    pub fn start(filter: Arc<KeyFilter>) -> std::io::Result<Self> {
        let front = Arc::new(Front::default());
        let reporter = Arc::new(Reporter { front: Arc::clone(&front), filter });
        let run_loop = Arc::new(AtomicPtr::new(ptr::null_mut()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = unbounded();

        follow_programs(Arc::clone(&reporter), tx, Arc::clone(&run_loop));

        let (own_loop, stopped) = (Arc::clone(&run_loop), Arc::clone(&stop));
        let handle = thread::Builder::new().name("mac-platform-focus".into()).spawn(move || {
            // SAFETY: A thread's run loop lives as long as the thread, which `drop` waits for.
            own_loop.store(unsafe { CFRunLoopGetCurrent() }.cast_mut(), Ordering::Release);
            observe_loop(&reporter, &rx, &stopped);
        })?;
        Ok(Self { front, stop, run_loop, handle: Some(handle) })
    }
}

impl Drop for FocusWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        wake(&self.run_loop);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn wake(run_loop: &AtomicPtr<c_void>) {
    let run_loop = run_loop.load(Ordering::Acquire);
    if !run_loop.is_null() {
        // SAFETY: Set by the thread itself; `FocusWatcher` lives as long as the process or joins it.
        unsafe { CFRunLoopStop(run_loop) };
    }
}

/// Reports the program in front, now and whenever another one comes to the front.
fn follow_programs(
    reporter: Arc<Reporter>,
    tx: Sender<i32>,
    run_loop: Arc<AtomicPtr<c_void>>,
) {
    let workspace = NSWorkspace::sharedWorkspace();
    let update = move || {
        let Some(app) = NSWorkspace::sharedWorkspace().frontmostApplication() else {
            return;
        };
        let pid = app.processIdentifier();
        reporter.program_changed(pid, program_name(&app));
        let _ = tx.send(pid);
        wake(&run_loop);
    };
    update();
    let block = RcBlock::new(move |_: std::ptr::NonNull<NSNotification>| update());
    // SAFETY: The name is a constant of AppKit, and the block may run on any thread. The observer is
    // never removed: TR Flow follows the programs until it ends.
    let observer = unsafe {
        workspace.notificationCenter().addObserverForName_object_queue_usingBlock(
            Some(NSWorkspaceDidActivateApplicationNotification),
            None,
            None,
            &block,
        )
    };
    std::mem::forget(observer);
}

const FOCUS_CHANGED: [&str; 2] = ["AXFocusedUIElementChanged", "AXFocusedWindowChanged"];
const MENU_OPENED: &str = "AXMenuOpened";
const MENU_CLOSED: &str = "AXMenuClosed";
const TITLE_CHANGED: &str = "AXTitleChanged";

extern "C" fn on_notification(
    _observer: CFTypeRef,
    _element: CFTypeRef,
    name: CFTypeRef,
    user: *mut c_void,
) {
    // SAFETY: `user` is the reporter the observing thread keeps alive, `name` a live string.
    unsafe {
        let reporter = &*user.cast::<Reporter>();
        match Cf::retained(name).and_then(|n| n.to_text()).as_deref() {
            Some(MENU_OPENED) => {
                reporter.filter.disarm();
                reporter.front.menu_open.store(true, Ordering::Release);
            }
            Some(MENU_CLOSED) => reporter.front.menu_open.store(false, Ordering::Release),
            // Not a change of the focus: a document gets a new title with its first letter.
            Some(TITLE_CHANGED) => {
                reporter.front.titles.fetch_add(1, Ordering::AcqRel);
            }
            _ => reporter.focus_changed(),
        }
    }
}

/// Watches the program in front until TR Flow stops.
fn observe_loop(reporter: &Arc<Reporter>, rx: &Receiver<i32>, stop: &AtomicBool) {
    let mut watched: Option<(i32, Cf)> = None;
    while !stop.load(Ordering::Acquire) {
        let front =
            rx.try_iter().last().unwrap_or_else(|| reporter.front.pid.load(Ordering::Acquire));
        // A program that has just started may not answer yet; then this is tried again in a second.
        if watched.as_ref().map(|w| w.0) != Some(front) && crate::accessibility_granted() {
            reporter.front.watched.store(0, Ordering::Release);
            if let Some((_, observer)) = watched.take() {
                // SAFETY: Takes the observer off this thread's run loop before it is released.
                unsafe {
                    CFRunLoopRemoveSource(
                        CFRunLoopGetCurrent(),
                        AXObserverGetRunLoopSource(observer.raw()),
                        kCFRunLoopDefaultMode,
                    );
                }
            }
            if !is_process_denylisted(&reporter.front.name_of(front)) {
                watched = observe(front, reporter).map(|observer| (front, observer));
                if watched.is_some() {
                    reporter.front.watched.store(front, Ordering::Release);
                }
            }
        }
        // SAFETY: Runs this thread's own loop. Returns early if `wake` is called.
        let finished = unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0, 0) };
        // Without anything to observe the loop returns at once.
        const NOTHING_TO_RUN: i32 = 1;
        if finished == NOTHING_TO_RUN {
            if let Ok(pid) = rx.recv_timeout(Duration::from_millis(500)) {
                debug!(pid, "Another program came to the front");
            }
        }
    }
}

fn observe(pid: i32, reporter: &Arc<Reporter>) -> Option<Cf> {
    let app = Element::of_program(pid)?;
    app.ask_for_page_contents();
    let mut raw = ptr::null();
    // SAFETY: `raw` receives an object this function owns; the reporter outlives the thread's loop.
    unsafe {
        if AXObserverCreate(pid, on_notification, &mut raw) != 0 {
            return None;
        }
        let observer = Cf::owned(raw)?;
        let user = Arc::as_ptr(reporter).cast_mut().cast::<c_void>();
        let add = |name: &str| {
            let name = Cf::string(name);
            AXObserverAddNotification(observer.raw(), app.0.raw(), name.raw(), user) == 0
        };
        // Only a program that reports both kinds of focus changes can be relied on.
        if !FOCUS_CHANGED.into_iter().all(add) {
            return None;
        }
        for name in [MENU_OPENED, MENU_CLOSED, TITLE_CHANGED] {
            add(name);
        }
        CFRunLoopAddSource(
            CFRunLoopGetCurrent(),
            AXObserverGetRunLoopSource(observer.raw()),
            kCFRunLoopDefaultMode,
        );
        // What had the focus before the observer was there may have changed since.
        reporter.focus_changed();
        Some(observer)
    }
}

/// Something on the screen that answers accessibility questions.
#[derive(Debug, Clone)]
struct Element(Cf);

impl Element {
    fn of_program(pid: i32) -> Option<Self> {
        // SAFETY: Any number is allowed; one without a program just gives no answers.
        unsafe {
            static LIMIT_SET: std::sync::Once = std::sync::Once::new();
            LIMIT_SET.call_once(|| {
                // On the system-wide element the limit counts for every question this process asks.
                if let Some(all) = Cf::owned(AXUIElementCreateSystemWide()) {
                    AXUIElementSetMessagingTimeout(all.raw(), ANSWER_LIMIT_SECS);
                }
            });
            Cf::owned(AXUIElementCreateApplication(pid)).map(Self)
        }
    }

    /// Chromium and Electron describe their pages only after being asked to.
    fn ask_for_page_contents(&self) {
        // SAFETY: Sets a boolean; programs that do not know the name refuse it.
        unsafe {
            for name in ["AXManualAccessibility", "AXEnhancedUserInterface"] {
                let name = Cf::string(name);
                if AXUIElementSetAttributeValue(self.0.raw(), name.raw(), kCFBooleanTrue) == 0 {
                    break;
                }
            }
        }
    }

    /// What has the focus in this program. Safari describes a page only once it has been asked, so a
    /// missing answer is asked for again until `patience` runs out.
    fn focused(&self, patience: Duration) -> Option<Self> {
        let start = Instant::now();
        loop {
            if let Some(element) = self.get("AXFocusedUIElement") {
                return Some(Self(element));
            }
            if start.elapsed() >= patience {
                return None;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Waits until the text in front of the caret ends with what was typed.
    fn catch_up(&self, typed: &mut LastTyped) {
        let wanted = typed.len_utf16() as isize;
        if wanted == 0 {
            return;
        }
        let start = Instant::now();
        loop {
            // Not every program lets its text be read; then there is nothing to compare.
            let Some(caret) = self.get("AXSelectedTextRange").and_then(|v| v.to_range()) else {
                return;
            };
            let at = caret.location + caret.length;
            let from = (at - wanted).max(0);
            let before = if at == 0 {
                Some(String::new())
            } else {
                Cf::from_range(CFRange { location: from, length: at - from })
                    .and_then(|range| self.ask("AXStringForRange", &range))
                    .and_then(|text| text.to_text())
            };
            match before {
                None => return,
                Some(text) if typed.fits(&text) => return,
                Some(_) if start.elapsed() >= CATCH_UP_WAIT => {
                    // The program has changed the text itself. Waiting for every letter is no use.
                    typed.forget();
                    return;
                }
                Some(_) => thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    fn get(&self, name: &str) -> Option<Cf> {
        let name = Cf::string(name);
        let mut out = ptr::null();
        // SAFETY: `out` receives an object this function owns if the call succeeds.
        unsafe {
            (AXUIElementCopyAttributeValue(self.0.raw(), name.raw(), &mut out) == 0)
                .then(|| Cf::owned(out))
                .flatten()
        }
    }

    fn ask(&self, name: &str, parameter: &Cf) -> Option<Cf> {
        let name = Cf::string(name);
        let mut out = ptr::null();
        // SAFETY: As in `get`.
        unsafe {
            (AXUIElementCopyParameterizedAttributeValue(
                self.0.raw(),
                name.raw(),
                parameter.raw(),
                &mut out,
            ) == 0)
                .then(|| Cf::owned(out))
                .flatten()
        }
    }

    fn can_set(&self, name: &str) -> bool {
        let name = Cf::string(name);
        let mut out = 0;
        // SAFETY: `out` is one byte, as the function expects.
        unsafe {
            AXUIElementIsAttributeSettable(self.0.raw(), name.raw(), &mut out) == 0 && out != 0
        }
    }

    fn text(&self, name: &str) -> String {
        self.get(name).and_then(|v| v.to_text()).unwrap_or_default()
    }

    fn bounds(&self) -> Option<Rect> {
        let at = self.get("AXPosition")?.to_point()?;
        let size = self.get("AXSize")?.to_size()?;
        to_rect(CGRect { origin: at, size }).filter(|r| !r.is_empty())
    }

    fn inspect(&self) -> UiaElementInfo {
        let role = self.text("AXRole");
        let is_password_property = self.text("AXSubrole") == "AXSecureTextField";
        let is_text = matches!(role.as_str(), "AXTextField" | "AXTextArea" | "AXComboBox");
        let selection = self.can_set("AXSelectedTextRange");
        // Editors on web pages are often described as a group whose selection can be set.
        let is_editable_control = is_text || (selection && role != "AXStaticText" && role != "AXWebArea");
        UiaElementInfo {
            is_password_property,
            is_enabled: self.get("AXEnabled").and_then(|v| v.to_bool()).unwrap_or(true),
            is_editable_control,
            is_read_only: !(self.can_set("AXValue") || (selection && !is_text)),
        }
    }

    fn caret(&self) -> Option<Caret> {
        let bounds = self.bounds();
        let selection = self.get("AXSelectedTextRange").and_then(|v| v.to_range());
        let near = |r: &Rect| r.height > 0 && bounds.is_none_or(|b| lies_in(r, &b));

        let range = |location, length| CFRange { location, length };
        let rect_of = |r: CFRange| {
            to_rect(self.ask("AXBoundsForRange", &Cf::from_range(r)?)?.to_rect()?)
        };
        // Exactly between two letters if the application can say that, else after the last letter.
        let rect = selection
            .and_then(|s| {
                let at = s.location + s.length;
                rect_of(range(at, 0)).filter(near).or_else(|| {
                    let before = rect_of(range(at - 1, 1)).filter(|_| at > 0).filter(near)?;
                    Some(Rect::new(before.right() - 1, before.y, 1, before.height))
                })
            })
            .or_else(|| self.marker_caret().filter(near))?;

        let next = selection.and_then(|s| {
            let at = s.location + s.length;
            let count = self.get("AXNumberOfCharacters").and_then(|v| v.to_f64());
            if count.is_some_and(|c| at as f64 >= c) {
                return None;
            }
            self.ask("AXStringForRange", &Cf::from_range(range(at, 1))?)?.to_text()
        });
        let is_end_of_line = next.is_none_or(|t| t.is_empty() || t.starts_with(['\n', '\r']));
        let font = selection.and_then(|s| {
            let at = s.location + s.length;
            self.font(range((at - 1).max(0), 1))
        });
        Some(Caret { rect, bounds, is_end_of_line, font })
    }

    /// Where web pages keep their caret.
    fn marker_caret(&self) -> Option<Rect> {
        let selected = self.get("AXSelectedTextMarkerRange")?;
        to_rect(self.ask("AXBoundsForTextMarkerRange", &selected)?.to_rect()?)
    }

    fn font(&self, range: CFRange) -> Option<(Option<String>, f32)> {
        let text = self.ask("AXAttributedStringForRange", &Cf::from_range(range)?)?;
        // SAFETY: The types are checked before the functions for them are called, and the
        // dictionaries live as long as `text`.
        unsafe {
            if CFGetTypeID(text.raw()) != CFAttributedStringGetTypeID()
                || CFAttributedStringGetLength(text.raw()) == 0
            {
                return None;
            }
            let attributes = CFAttributedStringGetAttributes(text.raw(), 0, ptr::null_mut());
            let font = CFDictionaryGetValue(attributes, Cf::string("AXFont").raw());
            if font.is_null() || CFGetTypeID(font) != CFDictionaryGetTypeID() {
                return None;
            }
            let value = |name: &str| Cf::retained(CFDictionaryGetValue(font, Cf::string(name).raw()));
            let size = value("AXFontSize")?.to_f64()? as f32;
            // The exact face ("Helvetica-Bold"), so that the suggestion looks like the text.
            let name = value("AXFontName").and_then(|v| v.to_text()).filter(|n| !n.is_empty());
            (size > 1.0 && size < 400.0).then_some((name, size))
        }
    }
}

struct Caret {
    rect: Rect,
    bounds: Option<Rect>,
    is_end_of_line: bool,
    font: Option<(Option<String>, f32)>,
}

fn to_rect(r: CGRect) -> Option<Rect> {
    let all = [r.origin.x, r.origin.y, r.size.width, r.size.height];
    all.iter().all(|v| v.is_finite() && v.abs() < 1e6).then(|| {
        Rect::new(
            r.origin.x.round() as i32,
            r.origin.y.round() as i32,
            r.size.width.round() as i32,
            r.size.height.round() as i32,
        )
    })
}

/// Whether the caret is where the text field is. Some programs answer with the corner of the screen.
fn lies_in(caret: &Rect, field: &Rect) -> bool {
    const SLACK: i32 = 12;
    caret.x >= field.x - SLACK
        && caret.x <= field.right() + SLACK
        && caret.y >= field.y - SLACK
        && caret.bottom() <= field.bottom() + SLACK
}

/// What an answer was true for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Moment {
    pid: i32,
    generation: u64,
    titles: u64,
}

struct Known {
    moment: Moment,
    at: Instant,
    state: FocusState,
    element: Option<Element>,
}

/// Whether an answer of this `age` still counts.
fn still_counts(then: Moment, now: Moment, verified: bool, watched: bool, age: Duration) -> bool {
    then == now && age < if verified && watched { WATCHED_FOR } else { UNWATCHED_FOR }
}

/// Answers the daemon's questions, remembering what is known until the focus changes.
pub struct FocusReader {
    front: Arc<Front>,
    known: Mutex<Option<Known>>,
}

impl FocusReader {
    pub fn new(front: Arc<Front>) -> Self {
        Self { front, known: Mutex::new(None) }
    }

    /// The state of the focus and the element that has it, if TR Flow may work there.
    fn look(&self) -> (FocusState, Option<Element>) {
        let now = Moment {
            pid: self.front.pid.load(Ordering::Acquire),
            generation: self.front.generation.load(Ordering::Acquire),
            titles: self.front.titles.load(Ordering::Acquire),
        };
        let pid = now.pid;
        let watched = self.front.watched.load(Ordering::Acquire) == pid;
        // The system hides the keys while a password is typed anywhere.
        // SAFETY: Takes nothing and returns a flag.
        let secure = unsafe { IsSecureEventInputEnabled() } != 0;
        let live = |mut state: FocusState| {
            state.is_menu_open = self.front.is_menu_open();
            if secure {
                state.is_password = true;
                state.focus_verified = false;
            }
            state
        };
        if pid <= 0 || !crate::accessibility_granted() {
            return (FocusState::default(), None);
        }
        let Ok(mut known) = self.known.lock() else {
            return (FocusState::default(), None);
        };
        if let Some(k) = known.as_ref() {
            if still_counts(k.moment, now, k.state.focus_verified, watched, k.at.elapsed()) {
                return (live(k.state.clone()), k.element.clone());
            }
        }

        let process_name = self.front.name_of(pid);
        let mut probe = UiaFocusProbe { process_name, ..UiaFocusProbe::default() };
        let mut element = None;
        if !is_process_denylisted(&probe.process_name) && !secure {
            if let Some(app) = Element::of_program(pid) {
                probe.window_title = app
                    .get("AXFocusedWindow")
                    .map(|w| Element(w).text("AXTitle"))
                    .unwrap_or_default();
                if !is_sensitive_window_title(&probe.window_title) {
                    let first = known.as_ref().is_none_or(|k| {
                        (k.moment.pid, k.moment.generation) != (pid, now.generation)
                    });
                    element = app.focused(if first { FIRST_ANSWER_WAIT } else { Duration::ZERO });
                    probe.uia_verified = element.as_ref().map(Element::inspect);
                }
            }
        }
        let before = known.as_ref().filter(|k| (k.moment.pid, k.moment.generation) == (pid, now.generation));
        if let (Some(Element(old)), Some(Element(new))) =
            (before.and_then(|k| k.element.as_ref()), element.as_ref())
        {
            if !old.is_same(new) {
                self.front.unreported.fetch_add(1, Ordering::AcqRel);
            }
        }
        probe.hwnd = self.front.window();
        let state = evaluate_focus_gate(&probe);
        debug!(program = %state.process_name, watched, field = ?probe.uia_verified,
            verified = state.focus_verified, "looked at the focus");
        let element = element.filter(|_| state.focus_verified);
        *known = Some(Known {
            moment: now,
            at: Instant::now(),
            state: state.clone(),
            element: element.clone(),
        });
        (live(state), element)
    }

    pub fn focus(&self) -> FocusState {
        self.look().0
    }

    pub fn caret(&self, typed: &mut LastTyped) -> CaretContext {
        let (focus, element) = self.look();
        let mut ctx = CaretContext {
            app_category: classify_app_category(&focus.process_name, &focus.window_title),
            is_chromium_or_electron: is_chromium_or_electron(&focus.process_name),
            process_name: focus.process_name,
            window_title: focus.window_title,
            is_end_of_line: true,
            ..CaretContext::default()
        };
        let caret = element.and_then(|e| {
            e.catch_up(typed);
            e.caret()
        });
        debug!(caret = ?caret.as_ref().map(|c| (c.rect, c.bounds, c.is_end_of_line)), "looked for the caret");
        if let Some(caret) = caret {
            ctx.rect = Some(caret.rect);
            ctx.control_bounds = caret.bounds;
            ctx.is_end_of_line = caret.is_end_of_line;
            // Without a font, from the height of the line, which has some air around the letters.
            let (family, size) =
                caret.font.unwrap_or((None, (caret.rect.height as f32 * 0.8).round()));
            ctx.font_family = family;
            ctx.font_height_px = Some(size);
        }
        ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_caret_outside_its_field_is_not_believed() {
        let field = Rect::new(100, 200, 300, 40);
        assert!(lies_in(&Rect::new(150, 205, 1, 18), &field));
        assert!(lies_in(&Rect::new(400, 205, 1, 18), &field));
        assert!(!lies_in(&Rect::new(0, 1080, 0, 0), &field));
        assert!(!lies_in(&Rect::new(150, 600, 1, 18), &field));
    }

    #[test]
    fn unusable_rectangles_are_dropped() {
        let mut r = CGRect::default();
        r.origin.x = f64::INFINITY;
        assert_eq!(to_rect(r), None);
        r.origin.x = 1.6;
        assert_eq!(to_rect(r), Some(Rect::new(2, 0, 0, 0)));
    }

    #[test]
    fn an_answer_lasts_only_as_long_as_something_would_correct_it() {
        let then = Moment { pid: 7, generation: 3, titles: 1 };
        let ms = Duration::from_millis;
        assert!(still_counts(then, then, true, true, ms(900)));
        assert!(!still_counts(then, then, true, true, ms(1_100)));
        // The program does not report its changes: the field may be a password by now.
        assert!(still_counts(then, then, true, false, ms(100)));
        assert!(!still_counts(then, then, true, false, ms(300)));
        assert!(!still_counts(then, then, false, true, ms(300)));
        // The tab shows a login page now, or another program is in front.
        for now in [
            Moment { titles: 2, ..then },
            Moment { generation: 4, ..then },
            Moment { pid: 8, ..then },
        ] {
            assert!(!still_counts(then, now, true, true, ms(0)));
        }
    }

    #[test]
    fn a_change_nobody_reported_is_another_window() {
        let front = Front::default();
        assert_eq!(front.window(), 0);
        front.pid.store(42, Ordering::Release);
        let before = front.window();
        front.unreported.fetch_add(1, Ordering::AcqRel);
        assert_ne!(front.window(), before);
        assert_ne!(front.window(), 0);
        let target = front.target();
        front.generation.fetch_add(1, Ordering::AcqRel);
        assert_ne!(front.target(), target);
    }

    #[test]
    fn nothing_in_front_means_nothing_is_suggested() {
        let reader = FocusReader::new(Arc::default());
        assert!(!reader.focus().can_suggest());
        assert_eq!(reader.caret(&mut LastTyped::default()).rect, None);
    }
}
