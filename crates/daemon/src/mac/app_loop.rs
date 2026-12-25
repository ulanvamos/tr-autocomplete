//! AppKit wants the main thread, so TR Flow's own loop runs on a second one.

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use objc2::rc::Retained;
use objc2::runtime::{ProtocolObject, Sel};
use objc2::{define_class, msg_send, sel, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSApplicationTerminateReply,
    NSEventModifierFlags, NSMenu, NSMenuItem,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

static QUIT: AtomicBool = AtomicBool::new(false);

/// Whether the user, or macOS while logging out, has asked TR Flow to end.
#[must_use]
pub fn quit_requested() -> bool {
    QUIT.load(Ordering::Acquire)
}

define_class!(
    // SAFETY: NSObject may be subclassed, and `Delegate` does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "TRFlowDelegate"]
    struct Delegate;

    // SAFETY: Nothing is required of implementors.
    unsafe impl NSObjectProtocol for Delegate {}

    // SAFETY: The methods have the signatures of the protocol.
    unsafe impl NSApplicationDelegate for Delegate {
        /// The daemon saves what it knows and then ends the process.
        #[unsafe(method(applicationShouldTerminate:))]
        fn should_terminate(&self, _app: &NSApplication) -> NSApplicationTerminateReply {
            QUIT.store(true, Ordering::Release);
            NSApplicationTerminateReply::TerminateLater
        }

        /// The program was opened again although it runs.
        #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
        fn should_reopen(&self, _app: &NSApplication, _visible: bool) -> bool {
            super::panel_window::open_again();
            false
        }
    }
);

fn item(
    title: &str,
    action: Sel,
    key: &str,
    modifiers: NSEventModifierFlags,
    main: MainThreadMarker,
) -> Retained<NSMenuItem> {
    // SAFETY: AppKit's own actions; whoever has the focus answers them.
    let item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(main),
            &NSString::from_str(title),
            Some(action),
            &NSString::from_str(key),
        )
    };
    item.setKeyEquivalentModifierMask(modifiers);
    item
}

/// The menu at the top of the screen while the window is open. Copying and pasting with the keyboard
/// only works in the page because the menu has entries for it.
fn main_menu(main: MainThreadMarker) -> Retained<NSMenu> {
    let command = NSEventModifierFlags::Command;
    let shift = command | NSEventModifierFlags::Shift;
    let menus = [
        (
            "TR Flow",
            vec![
                item("TR Flow'u Gizle", sel!(hide:), "h", command, main),
                item("TR Flow'dan Çık", sel!(terminate:), "q", command, main),
            ],
        ),
        (
            "Düzen",
            vec![
                item("Geri Al", sel!(undo:), "z", command, main),
                item("Yinele", sel!(redo:), "z", shift, main),
                item("Kes", sel!(cut:), "x", command, main),
                item("Kopyala", sel!(copy:), "c", command, main),
                item("Yapıştır", sel!(paste:), "v", command, main),
                item("Tümünü Seç", sel!(selectAll:), "a", command, main),
            ],
        ),
        (
            "Pencere",
            vec![
                item("Küçült", sel!(performMiniaturize:), "m", command, main),
                item("Kapat", sel!(performClose:), "w", command, main),
            ],
        ),
    ];
    let bar = NSMenu::new(main);
    for (title, items) in menus {
        let menu = NSMenu::initWithTitle(NSMenu::alloc(main), &NSString::from_str(title));
        for item in &items {
            menu.addItem(item);
        }
        let holder = NSMenuItem::new(main);
        holder.setSubmenu(Some(&menu));
        bar.addItem(&holder);
    }
    bar
}

/// Runs `daemon` on a thread of its own and AppKit on this one, which has to be the main thread. The
/// process ends as soon as `daemon` returns.
pub fn run_with_event_loop(daemon: impl FnOnce() -> bool + Send + 'static) -> ExitCode {
    let Some(main) = MainThreadMarker::new() else {
        return ExitCode::FAILURE;
    };
    let app = NSApplication::sharedApplication(main);
    // In the menu bar only. The window adds TR Flow to the Dock while it is open.
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    // SAFETY: The initialiser of NSObject.
    let delegate: Retained<Delegate> = unsafe { msg_send![Delegate::alloc(main), init] };
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    app.setMainMenu(Some(&main_menu(main)));

    let started = thread::Builder::new().name("trflow-daemon".into()).spawn(move || {
        // A panic must not leave a program behind that is there but does nothing.
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(daemon)).unwrap_or(false);
        std::process::exit(i32::from(!ok));
    });
    if started.is_err() {
        return ExitCode::FAILURE;
    }
    app.run();
    ExitCode::SUCCESS
}
