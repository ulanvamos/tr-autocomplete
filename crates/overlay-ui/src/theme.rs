//! Theme resolver backed by the Windows `AppsUseLightTheme` registry key with
//! cached refresh intervals (zero GDI `GetDC`/`GetPixel` sampling).

use std::time::{Duration, Instant};

use windows::core::w;
use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};

/// Default interval between registry re-reads of `AppsUseLightTheme`.
pub const DEFAULT_THEME_REFRESH_INTERVAL: Duration = Duration::from_secs(5);

/// Normalized RGBA color in linear `[0.0, 1.0]` channel units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorRgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl ColorRgba {
    /// Creates a color directly from normalized `[0.0, 1.0]` components.
    #[inline]
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Creates a color from 8-bit `0..=255` RGBA components.
    #[inline]
    #[must_use]
    pub const fn from_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    /// Computes the WCAG 2.1 relative luminance of the opaque RGB components.
    #[must_use]
    pub fn relative_luminance(&self) -> f32 {
        fn linearize(c: f32) -> f32 {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.03928 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * linearize(self.r) + 0.7152 * linearize(self.g) + 0.0722 * linearize(self.b)
    }

    /// Computes the WCAG 2.1 contrast ratio between `self` (foreground, alpha-composited over
    /// `background`) and `background`.
    #[must_use]
    pub fn contrast_ratio_over(&self, background: ColorRgba) -> f32 {
        let a = self.a.clamp(0.0, 1.0);
        let composited = ColorRgba::new(
            self.r * a + background.r * (1.0 - a),
            self.g * a + background.g * (1.0 - a),
            self.b * a + background.b * (1.0 - a),
            1.0,
        );
        let l1 = composited.relative_luminance();
        let l2 = background.relative_luminance();
        let (lighter, darker) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (lighter + 0.05) / (darker + 0.05)
    }
}

/// Complete color palette for inline ghost text and floating pill rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemeColors {
    pub is_dark: bool,
    pub ghost_text: ColorRgba,
    pub pill_background: ColorRgba,
    pub pill_border: ColorRgba,
    pub pill_text: ColorRgba,
    pub tab_badge_background: ColorRgba,
    pub tab_badge_border: ColorRgba,
    pub tab_badge_text: ColorRgba,
}

impl ThemeColors {
    /// Warm editorial light theme palette (Wispr Flow alabaster) with WCAG AA contrast.
    #[must_use]
    pub const fn light() -> Self {
        Self {
            is_dark: false,
            // Warm slate ghost gray (#6B6A65 @ 88% alpha) -> ~4.4:1 contrast over #FFFFFF.
            ghost_text: ColorRgba::from_u8(107, 106, 101, 224),
            // Translucent warm alabaster pill (#FAF9F6 @ 96% alpha).
            pill_background: ColorRgba::from_u8(250, 249, 246, 245),
            // Crisp warm hairline border (#D8D6CE @ 92% alpha).
            pill_border: ColorRgba::from_u8(216, 214, 206, 235),
            // Deep obsidian editorial ink (#171716).
            pill_text: ColorRgba::from_u8(23, 23, 22, 255),
            // Tactile warm keycap surface (#EEEDE8).
            tab_badge_background: ColorRgba::from_u8(238, 237, 232, 255),
            // Keycap rim (#CFCDC4).
            tab_badge_border: ColorRgba::from_u8(207, 205, 196, 255),
            // Keycap label (#52514D).
            tab_badge_text: ColorRgba::from_u8(82, 81, 77, 255),
        }
    }

    /// Sleek matte obsidian dark theme palette (Wispr Flow dark) with WCAG AA contrast.
    #[must_use]
    pub const fn dark() -> Self {
        Self {
            is_dark: true,
            // Warm silver-gray ghost text (#A8A7A0 @ 88% alpha) -> ~6.3:1 contrast over #1E1E1E.
            ghost_text: ColorRgba::from_u8(168, 167, 160, 224),
            // Translucent matte obsidian pill (#171716 @ 95% alpha).
            pill_background: ColorRgba::from_u8(23, 23, 22, 242),
            // Crisp specular dark rim (#42423E @ 92% alpha).
            pill_border: ColorRgba::from_u8(66, 66, 62, 235),
            // Warm porcelain ink (#F5F4F0).
            pill_text: ColorRgba::from_u8(245, 244, 240, 255),
            // Elevated obsidian keycap chip (#2A2A28).
            tab_badge_background: ColorRgba::from_u8(42, 42, 40, 255),
            // Subtle keycap rim (#4D4D48).
            tab_badge_border: ColorRgba::from_u8(77, 77, 72, 255),
            // Crisp keycap label (#D6D5CE).
            tab_badge_text: ColorRgba::from_u8(214, 213, 206, 255),
        }
    }

    /// Returns the palette matching `is_dark`.
    #[inline]
    #[must_use]
    pub const fn for_mode(is_dark: bool) -> Self {
        if is_dark {
            Self::dark()
        } else {
            Self::light()
        }
    }
}

/// Reads `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\AppsUseLightTheme`.
///
/// Returns `Some(true)` if Windows apps use dark theme (`AppsUseLightTheme == 0`),
/// `Some(false)` if apps use light theme (`AppsUseLightTheme != 0`), or `None` if
/// the registry value cannot be queried.
#[must_use]
pub fn read_system_apps_dark_theme() -> Option<bool> {
    let mut value: u32 = 1;
    let mut size = std::mem::size_of::<u32>() as u32;

    // SAFETY: `RegGetValueW` writes at most `size` bytes into `value` when `RRF_RT_REG_DWORD`
    // is specified, and opens/closes the subkey internally without leaking handles.
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut value as *mut u32).cast()),
            Some(&mut size),
        )
    };

    if status == ERROR_SUCCESS {
        Some(value == 0)
    } else {
        None
    }
}

/// Cached theme resolver that respects per-caret theme overrides and refreshes the
/// Windows `AppsUseLightTheme` registry preference on a configurable interval.
#[derive(Debug, Clone)]
pub struct ThemeResolver {
    refresh_interval: Duration,
    cached_system_dark: Option<bool>,
    last_checked: Option<Instant>,
}

impl Default for ThemeResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl ThemeResolver {
    /// Creates a resolver with [`DEFAULT_THEME_REFRESH_INTERVAL`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_refresh_interval(DEFAULT_THEME_REFRESH_INTERVAL)
    }

    /// Creates a resolver with a custom registry refresh interval.
    #[must_use]
    pub fn with_refresh_interval(refresh_interval: Duration) -> Self {
        Self {
            refresh_interval,
            cached_system_dark: None,
            last_checked: None,
        }
    }

    /// Resolves whether dark theme should be used, prioritizing `caret_is_dark_theme`
    /// when provided and otherwise falling back to the cached Windows registry value.
    pub fn resolve_is_dark(&mut self, caret_is_dark_theme: Option<bool>) -> bool {
        if let Some(is_dark) = caret_is_dark_theme {
            return is_dark;
        }
        self.system_is_dark()
    }

    /// Resolves the full [`ThemeColors`] palette for the current caret context.
    pub fn resolve_palette(&mut self, caret_is_dark_theme: Option<bool>) -> ThemeColors {
        ThemeColors::for_mode(self.resolve_is_dark(caret_is_dark_theme))
    }

    /// Returns the cached Windows dark-theme preference, refreshing from HKCU when stale.
    pub fn system_is_dark(&mut self) -> bool {
        let now = Instant::now();
        let needs_refresh = match self.last_checked {
            None => true,
            Some(prev) => now.duration_since(prev) >= self.refresh_interval,
        };

        if needs_refresh {
            self.cached_system_dark = Some(read_system_apps_dark_theme().unwrap_or(false));
            self.last_checked = Some(now);
        }

        self.cached_system_dark.unwrap_or(false)
    }

    /// Invalidates the cached registry value so the next resolution re-queries HKCU.
    pub fn invalidate_cache(&mut self) {
        self.last_checked = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_palette_has_accessible_contrast() {
        let light = ThemeColors::light();
        assert!(!light.is_dark);

        let white_bg = ColorRgba::from_u8(255, 255, 255, 255);
        // Ghost text muted gray should be readable (>= 3.5:1) yet clearly softer than black (< 8:1).
        let ghost_contrast = light.ghost_text.contrast_ratio_over(white_bg);
        assert!(
            (3.5..=8.0).contains(&ghost_contrast),
            "unexpected light ghost contrast: {ghost_contrast}"
        );

        // Pill text over pill background must exceed WCAG AAA (>= 7:1).
        let pill_text_contrast = light.pill_text.contrast_ratio_over(light.pill_background);
        assert!(
            pill_text_contrast >= 10.0,
            "light pill text contrast too low: {pill_text_contrast}"
        );

        // Tab badge label over badge background must exceed WCAG AA (>= 4.5:1).
        let badge_contrast = light
            .tab_badge_text
            .contrast_ratio_over(light.tab_badge_background);
        assert!(
            badge_contrast >= 4.5,
            "light tab badge contrast too low: {badge_contrast}"
        );

        // Pill background should be translucent (alpha < 1.0, > 0.8).
        assert!(light.pill_background.a > 0.8 && light.pill_background.a < 1.0);
    }

    #[test]
    fn dark_palette_has_accessible_contrast() {
        let dark = ThemeColors::dark();
        assert!(dark.is_dark);

        let dark_editor_bg = ColorRgba::from_u8(30, 30, 30, 255);
        let ghost_contrast = dark.ghost_text.contrast_ratio_over(dark_editor_bg);
        assert!(
            (4.0..=9.0).contains(&ghost_contrast),
            "unexpected dark ghost contrast: {ghost_contrast}"
        );

        let pill_text_contrast = dark.pill_text.contrast_ratio_over(dark.pill_background);
        assert!(
            pill_text_contrast >= 10.0,
            "dark pill text contrast too low: {pill_text_contrast}"
        );

        let badge_contrast = dark
            .tab_badge_text
            .contrast_ratio_over(dark.tab_badge_background);
        assert!(
            badge_contrast >= 4.5,
            "dark tab badge contrast too low: {badge_contrast}"
        );

        assert!(dark.pill_background.a > 0.8 && dark.pill_background.a < 1.0);
    }

    #[test]
    fn theme_resolver_respects_caret_override_and_caches_registry() {
        let mut resolver = ThemeResolver::with_refresh_interval(Duration::from_secs(60));

        assert!(resolver.resolve_is_dark(Some(true)));
        assert!(!resolver.resolve_is_dark(Some(false)));
        assert!(resolver.resolve_palette(Some(true)).is_dark);
        assert!(!resolver.resolve_palette(Some(false)).is_dark);

        // Fallback to cached registry query must not panic and remains consistent across calls.
        let first = resolver.resolve_is_dark(None);
        let second = resolver.resolve_is_dark(None);
        assert_eq!(first, second);

        resolver.invalidate_cache();
        let third = resolver.resolve_is_dark(None);
        assert_eq!(first, third);
    }
}
