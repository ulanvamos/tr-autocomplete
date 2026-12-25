//! The parts of Core Foundation, Core Graphics, Accessibility and the keyboard layout services that
//! TR Flow calls, as declared in Apple's headers.

use std::ffi::c_void;
use std::ptr::{self, NonNull};

pub type CFTypeRef = *const c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CGPoint {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CGSize {
    pub width: f64,
    pub height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CGRect {
    pub origin: CGPoint,
    pub size: CGSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CFRange {
    pub location: isize,
    pub length: isize,
}

pub const UTF8: u32 = 0x0800_0100;
pub const CF_NUMBER_F64: isize = 13;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    pub static kCFRunLoopCommonModes: CFTypeRef;
    pub static kCFRunLoopDefaultMode: CFTypeRef;
    pub static kCFBooleanTrue: CFTypeRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFRelease(value: CFTypeRef);
    fn CFRetain(value: CFTypeRef) -> CFTypeRef;
    fn CFEqual(a: CFTypeRef, b: CFTypeRef) -> u8;
    pub fn CFGetTypeID(value: CFTypeRef) -> usize;
    pub fn CFStringGetTypeID() -> usize;
    pub fn CFBooleanGetTypeID() -> usize;
    pub fn CFNumberGetTypeID() -> usize;
    pub fn CFDictionaryGetTypeID() -> usize;
    pub fn CFBooleanGetValue(value: CFTypeRef) -> u8;
    pub fn CFNumberGetValue(value: CFTypeRef, kind: isize, out: *mut c_void) -> u8;
    fn CFStringCreateWithBytes(
        alloc: CFTypeRef,
        bytes: *const u8,
        len: isize,
        encoding: u32,
        external: u8,
    ) -> CFTypeRef;
    fn CFStringGetLength(value: CFTypeRef) -> isize;
    fn CFStringGetMaximumSizeForEncoding(len: isize, encoding: u32) -> isize;
    fn CFStringGetCString(value: CFTypeRef, out: *mut u8, size: isize, encoding: u32) -> u8;
    fn CFDictionaryCreate(
        alloc: CFTypeRef,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        count: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFTypeRef;
    pub fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    pub fn CFDataGetBytePtr(data: CFTypeRef) -> *const u8;
    pub fn CFDataGetLength(data: CFTypeRef) -> isize;
    pub fn CFArrayGetCount(array: CFTypeRef) -> isize;
    pub fn CFArrayGetValueAtIndex(array: CFTypeRef, index: isize) -> CFTypeRef;
    pub fn CFAttributedStringGetTypeID() -> usize;
    pub fn CFAttributedStringGetLength(value: CFTypeRef) -> isize;
    pub fn CFAttributedStringGetAttributes(
        value: CFTypeRef,
        at: isize,
        range: *mut CFRange,
    ) -> CFTypeRef;
    pub fn CFMachPortCreateRunLoopSource(
        alloc: CFTypeRef,
        port: CFTypeRef,
        order: isize,
    ) -> CFTypeRef;
    pub fn CFMachPortInvalidate(port: CFTypeRef);
    pub fn CFRunLoopGetCurrent() -> CFTypeRef;
    pub fn CFRunLoopAddSource(run_loop: CFTypeRef, source: CFTypeRef, mode: CFTypeRef);
    pub fn CFRunLoopRemoveSource(run_loop: CFTypeRef, source: CFTypeRef, mode: CFTypeRef);
    pub fn CFRunLoopRunInMode(mode: CFTypeRef, seconds: f64, return_after_source: u8) -> i32;
    pub fn CFRunLoopStop(run_loop: CFTypeRef);
}

pub type AXObserverCallback =
    extern "C" fn(observer: CFTypeRef, element: CFTypeRef, name: CFTypeRef, user: *mut c_void);
pub type CGEventTapCallback =
    extern "C" fn(proxy: *mut c_void, kind: u32, event: CFTypeRef, user: *mut c_void) -> CFTypeRef;

pub const AX_VALUE_POINT: u32 = 1;
pub const AX_VALUE_SIZE: u32 = 2;
pub const AX_VALUE_RECT: u32 = 3;
pub const AX_VALUE_RANGE: u32 = 4;

pub const TAP_SESSION: u32 = 1;
pub const TAP_HEAD: u32 = 0;
pub const TAP_ACTIVE: u32 = 0;
pub const EVENT_LEFT_DOWN: u32 = 1;
pub const EVENT_RIGHT_DOWN: u32 = 3;
pub const EVENT_KEY_DOWN: u32 = 10;
pub const EVENT_KEY_UP: u32 = 11;
pub const EVENT_TAP_TIMEOUT: u32 = 0xFFFF_FFFE;
pub const EVENT_TAP_BY_USER: u32 = 0xFFFF_FFFF;
pub const FIELD_KEYCODE: u32 = 9;
pub const FIELD_USER_DATA: u32 = 42;
pub const FLAG_CAPS: u64 = 0x1_0000;
pub const FLAG_SHIFT: u64 = 0x2_0000;
pub const FLAG_CONTROL: u64 = 0x4_0000;
pub const FLAG_OPTION: u64 = 0x8_0000;
pub const FLAG_COMMAND: u64 = 0x10_0000;

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    pub static kAXTrustedCheckOptionPrompt: CFTypeRef;

    pub fn AXIsProcessTrusted() -> u8;
    pub fn AXIsProcessTrustedWithOptions(options: CFTypeRef) -> u8;
    pub fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
    pub fn AXUIElementCreateSystemWide() -> CFTypeRef;
    pub fn AXUIElementSetMessagingTimeout(element: CFTypeRef, seconds: f32) -> i32;
    pub fn AXUIElementCopyAttributeValue(
        element: CFTypeRef,
        name: CFTypeRef,
        out: *mut CFTypeRef,
    ) -> i32;
    pub fn AXUIElementCopyParameterizedAttributeValue(
        element: CFTypeRef,
        name: CFTypeRef,
        parameter: CFTypeRef,
        out: *mut CFTypeRef,
    ) -> i32;
    pub fn AXUIElementIsAttributeSettable(
        element: CFTypeRef,
        name: CFTypeRef,
        out: *mut u8,
    ) -> i32;
    pub fn AXUIElementSetAttributeValue(
        element: CFTypeRef,
        name: CFTypeRef,
        value: CFTypeRef,
    ) -> i32;
    pub fn AXValueCreate(kind: u32, value: *const c_void) -> CFTypeRef;
    pub fn AXValueGetTypeID() -> usize;
    pub fn AXValueGetValue(value: CFTypeRef, kind: u32, out: *mut c_void) -> u8;
    pub fn AXObserverCreate(pid: i32, callback: AXObserverCallback, out: *mut CFTypeRef) -> i32;
    pub fn AXObserverAddNotification(
        observer: CFTypeRef,
        element: CFTypeRef,
        name: CFTypeRef,
        user: *mut c_void,
    ) -> i32;
    pub fn AXObserverGetRunLoopSource(observer: CFTypeRef) -> CFTypeRef;

    pub fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        mask: u64,
        callback: CGEventTapCallback,
        user: *mut c_void,
    ) -> CFTypeRef;
    pub fn CGEventTapEnable(tap: CFTypeRef, enable: bool);
    pub fn CGEventGetIntegerValueField(event: CFTypeRef, field: u32) -> i64;
    pub fn CGEventSetIntegerValueField(event: CFTypeRef, field: u32, value: i64);
    pub fn CGEventGetFlags(event: CFTypeRef) -> u64;
    pub fn CGEventSetFlags(event: CFTypeRef, flags: u64);
    pub fn CGEventCreateKeyboardEvent(source: CFTypeRef, code: u16, down: bool) -> CFTypeRef;
    pub fn CGEventKeyboardSetUnicodeString(event: CFTypeRef, len: usize, text: *const u16);
    pub fn CGEventPost(tap: u32, event: CFTypeRef);
}

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    pub static kTISPropertyUnicodeKeyLayoutData: CFTypeRef;
    #[cfg(test)]
    pub static kTISPropertyInputSourceID: CFTypeRef;

    pub fn TISCopyCurrentKeyboardLayoutInputSource() -> CFTypeRef;
    pub fn TISGetInputSourceProperty(source: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    #[cfg(test)]
    pub fn TISCreateInputSourceList(filter: CFTypeRef, all: u8) -> CFTypeRef;
    pub fn LMGetKbdType() -> u8;
    pub fn UCKeyTranslate(
        layout: *const c_void,
        code: u16,
        action: u16,
        modifiers: u32,
        keyboard: u32,
        options: u32,
        dead_state: *mut u32,
        max: usize,
        len: *mut usize,
        out: *mut u16,
    ) -> i32;
    pub fn IsSecureEventInputEnabled() -> u8;
}

/// An owned Core Foundation object.
#[derive(Debug)]
pub struct Cf(NonNull<c_void>);

// SAFETY: Reference counts are atomic, and the objects kept here (strings, accessibility elements,
// values) are immutable or answer from any thread.
unsafe impl Send for Cf {}
// SAFETY: As above.
unsafe impl Sync for Cf {}

impl Cf {
    /// Takes over an object from a function with "Create" or "Copy" in its name.
    ///
    /// # Safety
    /// `raw` is null or an object the caller has to release.
    pub unsafe fn owned(raw: CFTypeRef) -> Option<Self> {
        NonNull::new(raw.cast_mut()).map(Self)
    }

    /// Keeps an object that belongs to someone else.
    ///
    /// # Safety
    /// `raw` is null or a live object.
    pub unsafe fn retained(raw: CFTypeRef) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        Self::owned(CFRetain(raw))
    }

    #[must_use]
    pub fn string(text: &str) -> Self {
        // SAFETY: The bytes are valid UTF-8 for the length given.
        unsafe {
            Self::owned(CFStringCreateWithBytes(
                ptr::null(),
                text.as_ptr(),
                text.len() as isize,
                UTF8,
                0,
            ))
        }
        .expect("a CFString from valid UTF-8")
    }

    /// `{ key: value }`.
    ///
    /// # Safety
    /// Both are live objects.
    pub unsafe fn dictionary(key: CFTypeRef, value: CFTypeRef) -> Option<Self> {
        Self::owned(CFDictionaryCreate(
            ptr::null(),
            &key,
            &value,
            1,
            ptr::addr_of!(kCFTypeDictionaryKeyCallBacks),
            ptr::addr_of!(kCFTypeDictionaryValueCallBacks),
        ))
    }

    #[must_use]
    pub fn raw(&self) -> CFTypeRef {
        self.0.as_ptr()
    }

    #[must_use]
    pub fn is_same(&self, other: &Self) -> bool {
        // SAFETY: Both objects are alive.
        unsafe { CFEqual(self.raw(), other.raw()) != 0 }
    }

    fn is(&self, kind: usize) -> bool {
        // SAFETY: The object is alive.
        unsafe { CFGetTypeID(self.raw()) == kind }
    }

    #[must_use]
    pub fn to_text(&self) -> Option<String> {
        // SAFETY: The type is checked first, and the buffer has the size passed along.
        unsafe {
            if !self.is(CFStringGetTypeID()) {
                return None;
            }
            let size = CFStringGetMaximumSizeForEncoding(CFStringGetLength(self.raw()), UTF8) + 1;
            let mut buf = vec![0u8; usize::try_from(size).ok()?];
            if CFStringGetCString(self.raw(), buf.as_mut_ptr(), size, UTF8) == 0 {
                return None;
            }
            buf.truncate(buf.iter().position(|&b| b == 0).unwrap_or(buf.len()));
            String::from_utf8(buf).ok()
        }
    }

    #[must_use]
    pub fn to_bool(&self) -> Option<bool> {
        // SAFETY: The type is checked first.
        unsafe { self.is(CFBooleanGetTypeID()).then(|| CFBooleanGetValue(self.raw()) != 0) }
    }

    #[must_use]
    pub fn to_f64(&self) -> Option<f64> {
        let mut out = 0.0_f64;
        // SAFETY: The type is checked first, and `out` has the type asked for.
        unsafe {
            (self.is(CFNumberGetTypeID())
                && CFNumberGetValue(self.raw(), CF_NUMBER_F64, ptr::addr_of_mut!(out).cast()) != 0)
                .then_some(out)
        }
    }

    /// Reads an `AXValue`. `T` has to be the C type that belongs to `kind`.
    fn ax_value<T: Default>(&self, kind: u32) -> Option<T> {
        let mut out = T::default();
        // SAFETY: The type is checked first; `AXValueGetValue` checks `kind` and fills `out`.
        unsafe {
            (self.is(AXValueGetTypeID())
                && AXValueGetValue(self.raw(), kind, ptr::addr_of_mut!(out).cast()) != 0)
                .then_some(out)
        }
    }

    #[must_use]
    pub fn to_point(&self) -> Option<CGPoint> {
        self.ax_value(AX_VALUE_POINT)
    }

    #[must_use]
    pub fn to_size(&self) -> Option<CGSize> {
        self.ax_value(AX_VALUE_SIZE)
    }

    #[must_use]
    pub fn to_rect(&self) -> Option<CGRect> {
        self.ax_value(AX_VALUE_RECT)
    }

    #[must_use]
    pub fn to_range(&self) -> Option<CFRange> {
        self.ax_value(AX_VALUE_RANGE)
    }

    #[must_use]
    pub fn from_range(range: CFRange) -> Option<Self> {
        // SAFETY: `range` has the type that belongs to `AX_VALUE_RANGE`.
        unsafe { Self::owned(AXValueCreate(AX_VALUE_RANGE, ptr::addr_of!(range).cast())) }
    }
}

impl Drop for Cf {
    fn drop(&mut self) {
        // SAFETY: This value owns one reference.
        unsafe { CFRelease(self.raw()) }
    }
}

impl Clone for Cf {
    fn clone(&self) -> Self {
        // SAFETY: The object is alive, so it cannot be null.
        unsafe { Self::retained(self.raw()).unwrap_unchecked() }
    }
}
