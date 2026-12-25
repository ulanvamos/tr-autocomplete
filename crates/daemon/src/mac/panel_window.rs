//! TR Flow's window: the page of the local server in a `WKWebView`, under a title bar that shows only
//! its three buttons. Closing it does not end TR Flow, which stays in the menu bar.

use std::cell::RefCell;
use std::sync::Mutex;

use block2::{DynBlock, RcBlock};
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{Bool, ProtocolObject};
use objc2::{define_class, msg_send, AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSAlert, NSAlertFirstButtonReturn, NSApplication, NSApplicationActivationPolicy,
    NSBackingStoreType, NSColor, NSEvent, NSEventModifierFlags, NSEventType, NSImage, NSScreen,
    NSWindow, NSWindowDelegate, NSWindowStyleMask, NSWindowTitleVisibility, NSWorkspace,
};
use objc2_foundation::{
    NSData, NSDistributedNotificationCenter, NSNotification, NSObject, NSObjectProtocol, NSPoint,
    NSRect, NSSize, NSString, NSURLRequest, NSURL,
};
use objc2_web_kit::{
    WKFrameInfo, WKNavigationAction, WKNavigationActionPolicy, WKNavigationDelegate,
    WKScriptMessage, WKScriptMessageHandler, WKUIDelegate, WKUserContentController, WKUserScript,
    WKUserScriptInjectionTime, WKWebView, WKWebViewConfiguration, WKWebsiteDataStore,
    WKWindowFeatures,
};

const OPEN_NOTE: &str = "dev.trflow.TRFlow.open";
const SIZE: NSSize = NSSize::new(1180.0, 730.0);
const MIN_SIZE: NSSize = NSSize::new(720.0, 520.0);

/// What to do when the program is opened again.
static ON_OPEN: Mutex<Option<Box<dyn Fn() + Send>>> = Mutex::new(None);

struct Panel {
    window: Retained<NSWindow>,
    _delegate: Retained<PanelDelegate>,
}

thread_local! {
    static PANEL: RefCell<Option<Panel>> = const { RefCell::new(None) };
}

struct PanelState {
    /// The page's own address, the only one shown here.
    url: String,
}

define_class!(
    // SAFETY: NSObject may be subclassed, and `PanelDelegate` does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "TRFlowPanelDelegate"]
    #[ivars = PanelState]
    struct PanelDelegate;

    // SAFETY: Nothing is required of implementors.
    unsafe impl NSObjectProtocol for PanelDelegate {}

    // SAFETY: The method has the signature of the protocol.
    unsafe impl NSWindowDelegate for PanelDelegate {
        #[unsafe(method(windowWillClose:))]
        fn will_close(&self, _note: &NSNotification) {
            let main = self.mtm();
            // Not in the middle of closing: the window still uses itself here.
            DispatchQueue::main().exec_async(|| drop(PANEL.take()));
            NSApplication::sharedApplication(main)
                .setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        }
    }

    // SAFETY: As above.
    unsafe impl WKScriptMessageHandler for PanelDelegate {
        #[unsafe(method(userContentController:didReceiveScriptMessage:))]
        fn did_receive(&self, _controller: &WKUserContentController, message: &WKScriptMessage) {
            // SAFETY: Reads what the page has sent.
            let body = unsafe { message.body() };
            let Some(text) = body.downcast_ref::<NSString>() else { return };
            let window = PANEL.with_borrow(|p| p.as_ref().map(|p| p.window.clone()));
            let Some(window) = window else { return };
            match text.to_string().as_str() {
                "drag" => start_drag(&window),
                "minimize" => window.miniaturize(None),
                "close" => window.performClose(None),
                _ => {}
            }
        }
    }

    // SAFETY: As above. Every path calls the handler once, as WebKit demands.
    unsafe impl WKNavigationDelegate for PanelDelegate {
        /// The page holds the session token, so nothing else is ever loaded in this window.
        #[unsafe(method(webView:decidePolicyForNavigationAction:decisionHandler:))]
        fn decide_policy(
            &self,
            _page: &WKWebView,
            action: &WKNavigationAction,
            decide: &DynBlock<dyn Fn(WKNavigationActionPolicy)>,
        ) {
            let target = address_of(action);
            if target.starts_with(&self.ivars().url) {
                decide.call((WKNavigationActionPolicy::Allow,));
            } else {
                open_in_browser(&target);
                decide.call((WKNavigationActionPolicy::Cancel,));
            }
        }
    }

    // SAFETY: As above.
    unsafe impl WKUIDelegate for PanelDelegate {
        #[unsafe(method_id(webView:createWebViewWithConfiguration:forNavigationAction:windowFeatures:))]
        fn create_web_view(
            &self,
            _page: &WKWebView,
            _config: &WKWebViewConfiguration,
            action: &WKNavigationAction,
            _features: &WKWindowFeatures,
        ) -> Option<Retained<WKWebView>> {
            open_in_browser(&address_of(action));
            None
        }

        #[unsafe(method(webView:runJavaScriptAlertPanelWithMessage:initiatedByFrame:completionHandler:))]
        fn alert(
            &self,
            _page: &WKWebView,
            message: &NSString,
            _frame: &WKFrameInfo,
            done: &DynBlock<dyn Fn()>,
        ) {
            ask(message, &["Tamam"], self.mtm());
            done.call(());
        }

        #[unsafe(method(webView:runJavaScriptConfirmPanelWithMessage:initiatedByFrame:completionHandler:))]
        fn confirm(
            &self,
            _page: &WKWebView,
            message: &NSString,
            _frame: &WKFrameInfo,
            done: &DynBlock<dyn Fn(Bool)>,
        ) {
            done.call((Bool::new(ask(message, &["Evet", "Vazgeç"], self.mtm())),));
        }
    }
);

/// Shows a question; whether the first button was pressed.
fn ask(message: &NSString, buttons: &[&str], main: MainThreadMarker) -> bool {
    let alert = NSAlert::new(main);
    alert.setMessageText(&NSString::from_str("TR Flow"));
    alert.setInformativeText(message);
    for title in buttons {
        alert.addButtonWithTitle(&NSString::from_str(title));
    }
    alert.runModal() == NSAlertFirstButtonReturn
}

fn address_of(action: &WKNavigationAction) -> String {
    // SAFETY: Reads the address the page wants to go to.
    unsafe { action.request() }
        .URL()
        .and_then(|url| url.absoluteString())
        .map(|s| s.to_string())
        .unwrap_or_default()
}

fn open_in_browser(address: &str) {
    if address.starts_with("https://") || address.starts_with("http://") {
        if let Some(url) = NSURL::URLWithString(&NSString::from_str(address)) {
            NSWorkspace::sharedWorkspace().openURL(&url);
        }
    }
}

/// Lets the window follow the mouse, as if its title bar had been pressed.
fn start_drag(window: &NSWindow) {
    if NSEvent::pressedMouseButtons() & 1 == 0 {
        return;
    }
    let press = NSEvent::mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure(
        NSEventType::LeftMouseDown,
        window.mouseLocationOutsideOfEventStream(),
        NSEventModifierFlags::empty(),
        0.0,
        window.windowNumber(),
        None,
        0,
        1,
        1.0,
    );
    if let Some(press) = press {
        window.performWindowDragWithEvent(&press);
    }
}

/// Runs before the page's own scripts. The page knows the window of the Windows version; this gives it
/// the same way to talk to this one. Its address changes with every start, so the theme is told too.
fn first_script(dark: bool) -> String {
    let theme = if dark { "dark" } else { "light" };
    format!(
        "window.chrome = {{ webview: {{ postMessage: (m) => \
         window.webkit.messageHandlers.trflow.postMessage(m) }} }};\
         localStorage.setItem('trflow-theme', '{theme}');\
         document.documentElement.classList.add('mac-window');"
    )
}

/// Shows the window, creating it if needed.
pub fn open(url: &str, dark: bool, icon_png: &'static [u8]) {
    let url = url.to_string();
    DispatchQueue::main().exec_async(move || {
        let Some(main) = MainThreadMarker::new() else { return };
        let app = NSApplication::sharedApplication(main);
        app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
        if let Some(icon) = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(icon_png)) {
            // SAFETY: Set on the main thread.
            unsafe { app.setApplicationIconImage(Some(&icon)) };
        }
        let window = PANEL.with_borrow_mut(|panel| {
            panel.get_or_insert_with(|| create(&url, dark, main)).window.clone()
        });
        if window.isMiniaturized() {
            window.deminiaturize(None);
        }
        window.makeKeyAndOrderFront(None);
        #[allow(deprecated)] // The replacement does nothing while another program is active.
        app.activateIgnoringOtherApps(true);
    });
}

fn create(url: &str, dark: bool, main: MainThreadMarker) -> Panel {
    let state = PanelState { url: url.to_string() };
    let delegate = PanelDelegate::alloc(main).set_ivars(state);
    // SAFETY: The initialiser of NSObject.
    let delegate: Retained<PanelDelegate> = unsafe { msg_send![super(delegate), init] };

    let room = NSScreen::mainScreen(main).map_or(SIZE, |s| s.visibleFrame().size);
    let size =
        NSSize::new(SIZE.width.min(room.width * 0.92), SIZE.height.min(room.height * 0.9));
    let frame = NSRect::new(NSPoint::ZERO, size);
    // SAFETY: The window is not freed by closing it, but when `PANEL` lets go of it.
    let window = unsafe {
        let window = NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(main),
            frame,
            NSWindowStyleMask::Titled
                | NSWindowStyleMask::Closable
                | NSWindowStyleMask::Miniaturizable
                | NSWindowStyleMask::Resizable
                | NSWindowStyleMask::FullSizeContentView,
            NSBackingStoreType::Buffered,
            false,
        );
        window.setReleasedWhenClosed(false);
        window
    };
    window.setTitle(&NSString::from_str("TR Flow"));
    window.setTitleVisibility(NSWindowTitleVisibility::Hidden);
    window.setTitlebarAppearsTransparent(true);
    window.setContentMinSize(MIN_SIZE);
    // Same colours as the page, so nothing flashes while it loads.
    let (r, g, b) = if dark { (31.0, 41.0, 23.0) } else { (222.0, 249.0, 176.0) };
    let color =
        NSColor::colorWithSRGBRed_green_blue_alpha(r / 255.0, g / 255.0, b / 255.0, 1.0);
    window.setBackgroundColor(Some(&color));
    window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

    // SAFETY: Everything is created and used on the main thread; the delegate lives as long as the
    // window, see `Panel`.
    let page = unsafe {
        let config = WKWebViewConfiguration::new(main);
        // What is typed here, API keys included, is not for the web view to remember.
        config.setWebsiteDataStore(&WKWebsiteDataStore::nonPersistentDataStore(main));
        let scripts = config.userContentController();
        scripts.addUserScript(&WKUserScript::initWithSource_injectionTime_forMainFrameOnly(
            WKUserScript::alloc(main),
            &NSString::from_str(&first_script(dark)),
            WKUserScriptInjectionTime::AtDocumentStart,
            true,
        ));
        scripts.addScriptMessageHandler_name(
            ProtocolObject::from_ref(&*delegate),
            &NSString::from_str("trflow"),
        );
        let page = WKWebView::initWithFrame_configuration(WKWebView::alloc(main), frame, &config);
        page.setNavigationDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        page.setUIDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        if let Some(address) = NSURL::URLWithString(&NSString::from_str(url)) {
            page.loadRequest(&NSURLRequest::requestWithURL(&address));
        }
        page
    };
    window.setContentView(Some(&page));
    window.makeFirstResponder(Some(&page));
    window.center();
    Panel { window, _delegate: delegate }
}

/// Shows the window of the TR Flow that runs already.
pub(super) fn open_again() {
    if let Some(on_open) = ON_OPEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        on_open();
    }
}

/// Calls `on_open` whenever the program is opened again.
pub fn listen_for_open_requests(on_open: impl Fn() + Send + 'static) {
    *ON_OPEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(on_open));
    DispatchQueue::main().exec_async(|| {
        let block = RcBlock::new(|_: std::ptr::NonNull<NSNotification>| open_again());
        // SAFETY: The block takes the notification it gets.
        let observer = unsafe {
            NSDistributedNotificationCenter::defaultCenter()
                .addObserverForName_object_queue_usingBlock(
                    Some(&NSString::from_str(OPEN_NOTE)),
                    None,
                    None,
                    &block,
                )
        };
        std::mem::forget(observer);
    });
}

/// Asks the TR Flow that runs already to show its window.
pub fn request_open() -> bool {
    // SAFETY: A notification without contents.
    unsafe {
        NSDistributedNotificationCenter::defaultCenter()
            .postNotificationName_object_userInfo_deliverImmediately(
                &NSString::from_str(OPEN_NOTE),
                None,
                None,
                true,
            );
    }
    true
}
