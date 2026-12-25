//! TR Flow's icon in the menu bar with its menu, and `⌃⌥P`, which pauses it anywhere.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::Sender;
use dispatch2::{DispatchQueue, DispatchTime};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, sel, AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSControlStateValueOff, NSControlStateValueOn, NSFont, NSImage, NSMenu, NSMenuDelegate,
    NSMenuItem, NSPopover, NSPopoverBehavior, NSStatusBar, NSStatusItem, NSTextField,
    NSVariableStatusItemLength, NSView, NSViewController,
};
use objc2_foundation::{
    NSData, NSObject, NSObjectProtocol, NSPoint, NSRect, NSRectEdge, NSSize, NSString,
};
use tracing::warn;

use crate::tray::{TrayCommand, TraySharedState};

const ICON: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/trflow_menu_bar.png"));

/// The commands in the order of the menu's tags.
const COMMANDS: [TrayCommand; 10] = [
    TrayCommand::OpenDashboard,
    TrayCommand::TogglePause,
    TrayCommand::ToggleLastApp,
    TrayCommand::ToggleDock,
    TrayCommand::ToggleDeasciify,
    TrayCommand::ToggleSemantic,
    TrayCommand::CycleAcceptKey,
    TrayCommand::ShowStatus,
    TrayCommand::ResetProfile,
    TrayCommand::Exit,
];

/// One line of the menu; `None` draws a separator.
type Entry = Option<(TrayCommand, String, bool)>;

fn entries(s: &TraySharedState) -> Vec<Entry> {
    let state = |on: bool| if on { "Açık" } else { "Kapalı" };
    let line = |cmd, text: String, on| Some((cmd, text, on));
    let engine =
        if s.semantic_backend_label.is_empty() { "Kumru" } else { &s.semantic_backend_label };
    let mut all = vec![
        line(TrayCommand::OpenDashboard, "TR Flow'u Aç".into(), false),
        None,
        line(
            TrayCommand::TogglePause,
            format!("{} (⌃⌥P)", if s.paused { "Devam Et" } else { "Duraklat" }),
            false,
        ),
    ];
    if let Some((name, on)) = &s.last_app {
        let text = format!("Öneriler ({name}): {}", state(*on));
        all.push(line(TrayCommand::ToggleLastApp, text, false));
    }
    all.extend([
        line(TrayCommand::ToggleDock, "Durum Kapsülü".into(), s.dock_visible),
        line(TrayCommand::ToggleDeasciify, "Harf Düzeltme (cok → çok)".into(), s.deasciify_enabled),
        line(TrayCommand::ToggleSemantic, format!("Yapay Zekâ ({engine})"), s.semantic_enabled),
        line(TrayCommand::CycleAcceptKey, format!("Kabul Tuşu: {}", s.accept_key_label), false),
        line(TrayCommand::ShowStatus, "Durum".into(), false),
        line(TrayCommand::ResetProfile, "Öğrenilen Stili Sıfırla".into(), false),
        None,
        line(TrayCommand::Exit, "Çıkış".into(), false),
    ]);
    all
}

struct TargetState {
    commands: Sender<TrayCommand>,
    shared: Arc<Mutex<TraySharedState>>,
}

const PERMISSION_TAG: isize = -1;

define_class!(
    // SAFETY: NSObject may be subclassed, and `MenuTarget` does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "TRFlowMenuTarget"]
    #[ivars = TargetState]
    struct MenuTarget;

    impl MenuTarget {
        #[unsafe(method(pick:))]
        fn pick(&self, item: &NSMenuItem) {
            if item.tag() == PERMISSION_TAG {
                std::thread::spawn(mac_platform::open_accessibility_settings);
            } else if let Some(cmd) =
                usize::try_from(item.tag()).ok().and_then(|i| COMMANDS.get(i))
            {
                let _ = self.ivars().commands.send(*cmd);
            }
        }
    }

    // SAFETY: Nothing is required of implementors.
    unsafe impl NSObjectProtocol for MenuTarget {}

    // SAFETY: The method has the signature of the protocol.
    unsafe impl NSMenuDelegate for MenuTarget {
        /// The menu is written anew each time it opens.
        #[unsafe(method(menuNeedsUpdate:))]
        fn needs_update(&self, menu: &NSMenu) {
            menu.removeAllItems();
            if !mac_platform::accessibility_granted() {
                menu.addItem(&self.item("Erişilebilirlik İzni Ver…", PERMISSION_TAG, false));
                menu.addItem(&NSMenuItem::separatorItem(self.mtm()));
            }
            let Ok(shared) = self.ivars().shared.lock() else { return };
            for entry in entries(&shared) {
                match entry {
                    Some((cmd, text, on)) => {
                        let tag = COMMANDS.iter().position(|c| *c == cmd).unwrap_or(0) as isize;
                        menu.addItem(&self.item(&text, tag, on));
                    }
                    None => menu.addItem(&NSMenuItem::separatorItem(self.mtm())),
                }
            }
        }
    }
);

impl MenuTarget {
    fn item(&self, text: &str, tag: isize, on: bool) -> Retained<NSMenuItem> {
        // SAFETY: `pick:` takes the item that was chosen, and this object lives as long as the menu.
        unsafe {
            let item = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(self.mtm()),
                &NSString::from_str(text),
                Some(sel!(pick:)),
                &NSString::new(),
            );
            item.setTarget(Some(self));
            item.setTag(tag);
            item.setState(if on { NSControlStateValueOn } else { NSControlStateValueOff });
            item
        }
    }
}

struct MenuBarUi {
    item: Retained<NSStatusItem>,
    _target: Retained<MenuTarget>,
    note: Option<Retained<NSPopover>>,
}

thread_local! {
    static UI: RefCell<Option<MenuBarUi>> = const { RefCell::new(None) };
}

/// The tray's handle to the menu bar.
#[derive(Debug)]
pub(crate) struct MenuBar;

impl MenuBar {
    pub(crate) fn create(commands: Sender<TrayCommand>, shared: Arc<Mutex<TraySharedState>>) -> Self {
        DispatchQueue::main().exec_async(move || {
            let Some(main) = MainThreadMarker::new() else { return };
            register_hotkey(commands.clone());
            let target = MenuTarget::alloc(main).set_ivars(TargetState { commands, shared });
            // SAFETY: The initialiser of NSObject.
            let target: Retained<MenuTarget> = unsafe { msg_send![super(target), init] };
            let menu = NSMenu::new(main);
            menu.setDelegate(Some(ProtocolObject::from_ref(&*target)));
            let item =
                NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
            if let Some(button) = item.button(main) {
                if let Some(icon) = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(ICON)) {
                    icon.setSize(NSSize::new(18.0, 18.0));
                    // Drawn in the colour of the menu bar.
                    icon.setTemplate(true);
                    button.setImage(Some(&icon));
                }
                button.setToolTip(Some(&NSString::from_str("TR Flow")));
            }
            item.setMenu(Some(&menu));
            UI.set(Some(MenuBarUi { item, _target: target, note: None }));
        });
        Self
    }

    /// Points at the icon with a few words that go away by themselves.
    pub(crate) fn show_note(&self, title: &str, text: &str) {
        let (title, text) = (title.to_string(), text.to_string());
        DispatchQueue::main().exec_async(move || {
            let Some(main) = MainThreadMarker::new() else { return };
            UI.with_borrow_mut(|ui| {
                let Some(ui) = ui else { return };
                let Some(button) = ui.item.button(main) else { return };
                let note = note_popover(&title, &text, main);
                note.showRelativeToRect_ofView_preferredEdge(
                    button.bounds(),
                    &button,
                    NSRectEdge::MinY,
                );
                ui.note = Some(note);
            });
            let later = DispatchTime::try_from(Duration::from_secs(8)).unwrap_or(DispatchTime::NOW);
            let _ = DispatchQueue::main().after(later, || {
                UI.with_borrow_mut(|ui| {
                    if let Some(note) = ui.as_mut().and_then(|ui| ui.note.take()) {
                        note.close();
                    }
                });
            });
        });
    }

    pub(crate) fn remove(&self) {
        DispatchQueue::main().exec_async(|| {
            if let Some(ui) = UI.take() {
                NSStatusBar::systemStatusBar().removeStatusItem(&ui.item);
            }
        });
    }
}

fn note_popover(title: &str, text: &str, main: MainThreadMarker) -> Retained<NSPopover> {
    const WIDTH: f64 = 300.0;
    const EDGE: f64 = 14.0;
    let view = NSView::new(main);
    let mut top = EDGE;
    // From the bottom upwards, as AppKit counts.
    for (words, font) in
        [(text, NSFont::systemFontOfSize(12.5)), (title, NSFont::boldSystemFontOfSize(13.0))]
    {
        let label = NSTextField::wrappingLabelWithString(&NSString::from_str(words), main);
        label.setFont(Some(&font));
        label.setPreferredMaxLayoutWidth(WIDTH - EDGE * 2.0);
        let height = label.intrinsicContentSize().height;
        label.setFrame(NSRect::new(
            NSPoint::new(EDGE, top),
            NSSize::new(WIDTH - EDGE * 2.0, height),
        ));
        view.addSubview(&label);
        top += height + 4.0;
    }
    let size = NSSize::new(WIDTH, top + EDGE - 4.0);
    view.setFrameSize(size);
    let controller = NSViewController::new(main);
    controller.setView(&view);
    let note = NSPopover::new(main);
    note.setContentViewController(Some(&controller));
    note.setContentSize(size);
    note.setBehavior(NSPopoverBehavior::ApplicationDefined);
    note
}

#[repr(C)]
struct EventHotKeyId {
    signature: u32,
    id: u32,
}

#[repr(C)]
struct EventTypeSpec {
    class: u32,
    kind: u32,
}

type HotKeyHandler =
    extern "C" fn(call: *mut c_void, event: *mut c_void, user: *mut c_void) -> i32;

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    fn GetApplicationEventTarget() -> *mut c_void;
    fn InstallEventHandler(
        target: *mut c_void,
        handler: HotKeyHandler,
        count: usize,
        kinds: *const EventTypeSpec,
        user: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn RegisterEventHotKey(
        code: u32,
        modifiers: u32,
        id: EventHotKeyId,
        target: *mut c_void,
        options: u32,
        out: *mut *mut c_void,
    ) -> i32;
}

extern "C" fn on_hotkey(_call: *mut c_void, _event: *mut c_void, user: *mut c_void) -> i32 {
    // SAFETY: `user` is the sender `register_hotkey` never frees.
    let _ = unsafe { &*user.cast::<Sender<TrayCommand>>() }.send(TrayCommand::TogglePause);
    0
}

/// `⌃⌥P`. Works without the Accessibility permission.
fn register_hotkey(commands: Sender<TrayCommand>) {
    const KEY_P: u32 = 35;
    const CONTROL_OPTION: u32 = 0x1000 | 0x0800;
    const PRESSED: EventTypeSpec =
        EventTypeSpec { class: u32::from_be_bytes(*b"keyb"), kind: 5 };
    let user = Box::into_raw(Box::new(commands)).cast::<c_void>();
    let id = EventHotKeyId { signature: u32::from_be_bytes(*b"TRFl"), id: 1 };
    let (mut handler, mut key) = (ptr::null_mut(), ptr::null_mut());
    // SAFETY: Called once on the main thread; `user` stays valid until the process ends.
    let status = unsafe {
        let target = GetApplicationEventTarget();
        match InstallEventHandler(target, on_hotkey, 1, &PRESSED, user, &mut handler) {
            0 => RegisterEventHotKey(KEY_P, CONTROL_OPTION, id, target, 0, &mut key),
            failed => failed,
        }
    };
    if status != 0 {
        warn!(status, "The shortcut for pausing is not available");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_of_the_menu_leads_to_its_command() {
        let state = TraySharedState {
            last_app: Some(("Notlar".into(), true)),
            dock_visible: true,
            accept_key_label: "Sağ Ok (→)".into(),
            ..TraySharedState::default()
        };
        let lines: Vec<_> = entries(&state).into_iter().flatten().collect();
        assert_eq!(lines.len(), COMMANDS.len());
        for (cmd, text, _) in &lines {
            assert!(COMMANDS.contains(cmd), "{text}");
        }
        assert_eq!(lines[2].1, "Öneriler (Notlar): Açık");
        assert!(lines[3].2);
        assert!(!entries(&TraySharedState::default())
            .iter()
            .flatten()
            .any(|l| l.0 == TrayCommand::ToggleLastApp));
    }
}
