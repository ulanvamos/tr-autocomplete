//! Reads what stands around the caret of a classic text box (`Edit`, `RichEdit`) with window
//! messages. Many of them, such as those of older .NET programs, do not tell UI Automation.

use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::Controls::{
    EM_GETLINE, EM_GETPASSWORDCHAR, EM_GETSEL, EM_LINEFROMCHAR, EM_LINEINDEX, EM_LINELENGTH,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, GetWindowLongW, SendMessageTimeoutW, ES_PASSWORD, GWL_STYLE, SMTO_ABORTIFHUNG,
    WM_GETTEXTLENGTH,
};

/// How long the program may take for one of the few answers.
const ANSWER_MS: u32 = 15;
/// Longer lines are not read.
const LINE_CHARS: usize = 4096;

/// Up to `chars` characters in front of the caret and the one behind it. `None` for a password, for
/// any other kind of window, and if the program does not answer in time.
pub(crate) fn read_around_caret(window: HWND, chars: usize) -> Option<(String, String)> {
    let mut class = [0u16; 128];
    // SAFETY: Reads the class and the style of a window; a missing one is answered with 0.
    let (length, style) =
        unsafe { (GetClassNameW(window, &mut class), GetWindowLongW(window, GWL_STYLE)) };
    let class = String::from_utf16_lossy(&class[..length.max(0) as usize]);
    if !is_text_box(&class) || style & ES_PASSWORD != 0 {
        return None;
    }

    // Not every password box has the style.
    if ask(window, EM_GETPASSWORDCHAR, 0, 0)? != 0 {
        return None;
    }

    // The answer has 16 bits for each end. Behind that `Edit` cuts the place off without a word and
    // `RichEdit` returns -1.
    if ask(window, WM_GETTEXTLENGTH, 0, 0)? >= 0xFFFF {
        return None;
    }
    let selection = ask(window, EM_GETSEL, 0, 0)?;
    let (caret, end) = (selection & 0xFFFF, selection >> 16 & 0xFFFF);
    let line = ask(window, EM_LINEFROMCHAR, caret, 0)?;
    let line_start = ask(window, EM_LINEINDEX, line, 0)?;
    let text = read_line(window, line)?;
    let mut before = text.get(..caret.checked_sub(line_start)?)?.to_vec();
    if before.len() < chars && line > 0 {
        // The line above, and its break unless the text is only wrapped there.
        let above_start = ask(window, EM_LINEINDEX, line - 1, 0)?;
        let mut above = match read_line(window, line - 1) {
            Some(above) => above,
            // Too long to be read, but it ends there. What it ends with does not matter then.
            None if (LINE_CHARS..line_start.saturating_sub(above_start))
                .contains(&ask(window, EM_LINELENGTH, above_start, 0)?) => Vec::new(),
            None => return None,
        };
        if above_start + above.len() < line_start {
            above.push(u16::from(b'\n'));
        }
        above.append(&mut before);
        before = above;
    }
    let before = String::from_utf16_lossy(&before[before.len().saturating_sub(chars)..]);
    let after = end.checked_sub(line_start).and_then(|end| text.get(end..=end)).unwrap_or_default();
    Some((before, String::from_utf16_lossy(after)))
}

fn read_line(window: HWND, line: usize) -> Option<Vec<u16>> {
    let mut text = vec![0u16; LINE_CHARS];
    text[0] = LINE_CHARS as u16;
    let length = ask(window, EM_GETLINE, line, text.as_mut_ptr() as isize)?;
    if length >= LINE_CHARS {
        return None;
    }
    text.truncate(length);
    Some(text)
}

fn ask(window: HWND, message: u32, wparam: usize, lparam: isize) -> Option<usize> {
    let mut answer = 0;
    // SAFETY: The messages used here take numbers, except for `EM_GETLINE` with its buffer of the
    // size it names. Windows copies that one between programs.
    let sent = unsafe {
        SendMessageTimeoutW(
            window,
            message,
            WPARAM(wparam),
            LPARAM(lparam),
            SMTO_ABORTIFHUNG,
            ANSWER_MS,
            Some(&mut answer),
        )
    };
    (sent.0 != 0).then_some(answer)
}

/// Whether windows of this class understand the messages used here.
fn is_text_box(class: &str) -> bool {
    // .NET puts the original name between its own: `WindowsForms10.EDIT.app.0...`.
    let name = class.strip_prefix("WindowsForms10.").and_then(|c| c.split('.').next()).unwrap_or(class);
    let name = name.to_ascii_lowercase();
    name == "edit" || name.starts_with("richedit")
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::LibraryLoader::LoadLibraryW;
    use windows::Win32::UI::Controls::{EM_SETLIMITTEXT, EM_SETPASSWORDCHAR, EM_SETSEL};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, SendMessageW, SetWindowLongW, ES_AUTOHSCROLL, ES_MULTILINE,
        WINDOW_EX_STYLE, WINDOW_STYLE, WM_SETTEXT, WS_POPUP,
    };

    /// A real text box nobody sees.
    struct TextBox(HWND);

    impl TextBox {
        fn new(class: PCWSTR, style: i32, width: i32, text: &str) -> Self {
            let style = WS_POPUP | WINDOW_STYLE(style as u32);
            let text = HSTRING::from(text);
            // SAFETY: Creates a window of this thread that is never shown.
            Self(unsafe {
                CreateWindowExW(WINDOW_EX_STYLE(0), class, &text, style, 0, 0, width, 200, None, None, None, None)
            }
            .unwrap())
        }

        /// For texts too long to create the box with.
        fn filled(class: PCWSTR, text: &str) -> Self {
            let new = Self::new(class, ES_MULTILINE, 600, "");
            let text = HSTRING::from(text);
            // SAFETY: Raises the limit and sets the text of a window of this thread; the text ends with 0.
            unsafe {
                SendMessageW(new.0, EM_SETLIMITTEXT, WPARAM(1_000_000), LPARAM(0));
                SendMessageW(new.0, WM_SETTEXT, WPARAM(0), LPARAM(text.as_ptr() as isize));
            }
            new
        }

        fn line_start(&self, line: usize) -> usize {
            // SAFETY: Asks a window of this thread for a number.
            unsafe { SendMessageW(self.0, EM_LINEINDEX, WPARAM(line), LPARAM(0)) }.0 as usize
        }

        fn around(&self, start: usize, end: usize, chars: usize) -> Option<(String, String)> {
            // SAFETY: Selects text in a window of this thread.
            unsafe { SendMessageW(self.0, EM_SETSEL, WPARAM(start), LPARAM(end as isize)) };
            read_around_caret(self.0, chars)
        }
    }

    impl Drop for TextBox {
        fn drop(&mut self) {
            // SAFETY: The window belongs to this thread.
            let _ = unsafe { DestroyWindow(self.0) };
        }
    }

    fn pair(before: &str, after: &str) -> Option<(String, String)> {
        Some((before.into(), after.into()))
    }

    #[test]
    fn reads_only_the_few_characters_around_the_caret() {
        let text = TextBox::new(w!("EDIT"), 0, 600, "selam şığ dünya");
        assert_eq!(text.around(9, 9, 3), pair("şığ", " "));
        assert_eq!(text.around(8, 8, 3), pair(" şı", "ğ"));
        assert_eq!(text.around(2, 2, 3), pair("se", "l"));
        assert_eq!(text.around(15, 15, 3), pair("nya", ""));
        // Selected text counts neither as in front nor as behind.
        assert_eq!(text.around(6, 9, 3), pair("am ", " "));
        assert_eq!(TextBox::new(w!("EDIT"), 0, 600, "").around(0, 0, 3), pair("", ""));
    }

    #[test]
    fn a_new_line_and_a_wrapped_word_are_told_apart() {
        let lines = TextBox::new(w!("EDIT"), ES_MULTILINE, 600, "selam\r\nme\r\n");
        assert_eq!(lines.around(9, 9, 3), pair("\nme", ""));
        assert_eq!(lines.around(11, 11, 3), pair("me\n", ""));
        // Too narrow for the word, so that it goes on in the next line without a space.
        let long = "m".repeat(200);
        let wrapped = TextBox::new(w!("EDIT"), ES_MULTILINE, 120, &long);
        for caret in 1..200 {
            let (before, _) = wrapped.around(caret, caret, 3).unwrap();
            assert_eq!(before.len(), caret.min(3), "{caret}");
        }
    }

    #[test]
    fn a_line_too_long_to_read_ends_in_front_of_the_next_one() {
        // SAFETY: Loads the system's rich text box, which registers its class.
        unsafe { LoadLibraryW(w!("msftedit.dll")) }.unwrap();
        // `EDIT` wraps every 1024 characters, whatever its style.
        let long = "m".repeat(LINE_CHARS + 100);
        let style = ES_MULTILINE | ES_AUTOHSCROLL;
        let text = TextBox::new(w!("RICHEDIT50W"), style, 600, &format!("{long}\r\nme ya"));
        let next = text.line_start(1);
        assert!(next > LINE_CHARS, "wrapped at {next}");
        // The break is there: without it the word would look like the first one in the box.
        assert_eq!(text.around(next + 2, next + 2, 3), pair("\nme", " "));
        assert_eq!(text.around(next, next, 3), pair("\n", "m"));
        assert_eq!(text.around(next + 5, next + 5, 3), pair(" ya", "\r"));
        assert_eq!(text.around(50, 50, 3), None, "the long line itself is not read");
    }

    #[test]
    fn nothing_is_said_about_texts_too_long_for_the_answer() {
        // SAFETY: Loads the system's rich text box, which registers its class.
        unsafe { LoadLibraryW(w!("msftedit.dll")) }.unwrap();
        for class in [w!("EDIT"), w!("RICHEDIT50W")] {
            // Lines, because long ones are not read anyway.
            let long = TextBox::filled(class, &"selam dünya\r\n".repeat(6_000));
            for caret in [65_534, 65_535, 65_536, 65_540, 70_000] {
                assert_eq!(long.around(caret, caret, 3), None, "{caret}");
            }
            let short = TextBox::filled(class, &"selam dünya\r\n".repeat(4_000));
            assert!(short.around(40_005, 40_005, 3).is_some());
        }
    }

    #[test]
    fn rich_text_boxes_answer_too() {
        // SAFETY: Loads the system's rich text box, which registers its class.
        unsafe { LoadLibraryW(w!("msftedit.dll")) }.unwrap();
        let text = TextBox::new(w!("RICHEDIT50W"), ES_MULTILINE, 600, "selam\r\nmerhaba me");
        // These end every paragraph with a carriage return.
        assert_eq!(text.around(16, 16, 3), pair(" me", "\r"));
        assert_eq!(text.around(8, 8, 3), pair("\rme", "r"));
    }

    #[test]
    fn a_password_is_never_read() {
        let password = TextBox::new(w!("EDIT"), ES_PASSWORD, 600, "gizli");
        assert_eq!(password.around(3, 3, 3), None);
        // Made one later. The style of these does not have to tell.
        // SAFETY: Loads the system's rich text box, which registers its class.
        unsafe { LoadLibraryW(w!("msftedit.dll")) }.unwrap();
        for class in [w!("EDIT"), w!("RICHEDIT50W")] {
            let later = TextBox::new(class, 0, 600, "gizli");
            assert!(later.around(3, 3, 3).is_some());
            // SAFETY: Hides the text of a window of this thread, and takes back what tells of it.
            unsafe {
                SendMessageW(later.0, EM_SETPASSWORDCHAR, WPARAM(usize::from(b'*')), LPARAM(0));
                let style = GetWindowLongW(later.0, GWL_STYLE) & !ES_PASSWORD;
                SetWindowLongW(later.0, GWL_STYLE, style);
            }
            assert_eq!(later.around(3, 3, 3), None);
        }
        let label = TextBox::new(w!("STATIC"), 0, 600, "selam");
        assert_eq!(label.around(3, 3, 3), None);
    }

    #[test]
    fn knows_text_boxes_by_their_class() {
        for class in [
            "Edit",
            "RICHEDIT50W",
            "RichEdit20W",
            "WindowsForms10.EDIT.app.0.2c040a7_r6_ad1",
            "WindowsForms10.RichEdit20W.app.0.2c040a7_r6_ad1",
        ] {
            assert!(is_text_box(class), "{class}");
        }
        for class in ["Button", "Chrome_WidgetWin_1", "_WwG", "EditorPane", "MyEdit", "WindowsForms10.Window.8.app.0"] {
            assert!(!is_text_box(class), "{class}");
        }
    }
}
