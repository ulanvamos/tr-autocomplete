# TR Flow for macOS: trial version

**Why.** The website answers "Mac'te var mı?" with no. The user approved a trial version on
2026-12-25 and tests it on a Mac of their own; it is not a public release.

## Goals
- Turkish completion in every Mac application: grey suggestion, `→` accepts, `↑` opens the list.
- Status capsule, menu bar icon, the same window with the same highlighter design.
- Local models (llama.cpp with Metal), the built-in model and the user's own API all work.
- Silent in password fields, and wherever it is not sure that text can be typed.
- One source tree. The Windows version behaves exactly as before.

## Not included
Intel Macs, App Store, paid signing and notarisation, updating itself (the button opens the
releases page), and any change to the website or to published releases.

## Constraints
- Apple Silicon, macOS 13 or later. No Mac is attached to the development computer: `cargo check`
  runs locally, everything else on GitHub's `macos` runners.
- Signed ad hoc. macOS ties the Accessibility permission to the signature, so each new build has to
  be allowed again.
- Only the Accessibility permission is needed: it covers reading keys, reading the caret and typing.

## Approaches
1. **Native code per system behind the existing traits (chosen).** Keeps the look and the latency;
   about a fifth of the code gets a second version.
2. Input method (InputMethodKit). Exact caret without a permission, but it replaces the user's
   keyboard layout and cannot show the capsule or list the way the Windows version does.
3. Cross-platform UI toolkit. Would redraw the Windows version too, which must not change.

## Parts
| Part | Windows | macOS |
| --- | --- | --- |
| Keys | `WH_KEYBOARD_LL` | `CGEventTap` on its own thread |
| Letters | `ToUnicodeEx` | `UCKeyTranslate`, dead keys included |
| Focus, caret | UI Automation | Accessibility API, 100 ms limit per call |
| Typing | `SendInput` | `CGEventPost`, tagged, one character at a time |
| Overlay, capsule | Direct2D | `NSPanel` that never takes the focus |
| Window | WebView2 | `WKWebView` |
| Tray | `Shell_NotifyIcon` | `NSStatusItem`, `⌃⌥P` |
| Encryption | DPAPI | ChaCha20-Poly1305, key in the Keychain |
| Start at login | registry | `~/Library/LaunchAgents` |
| Data | `%LOCALAPPDATA%\TrAutocomplete` | `~/Library/Application Support/TRFlow` |

Keys keep their Windows numbers in the settings, because the page already uses them. A program is
known by its bundle identifier. Coordinates are points from the top left of the main screen, so the
existing layout code works with a scale of 1.

Without the permission the program runs, shows a card that explains it, and starts working as soon
as it is granted, without a restart.
