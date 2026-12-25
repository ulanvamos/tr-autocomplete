//! Simple shapes and text, first listed and then painted, so that a picture can be checked without a
//! screen.

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::{
    NSBezierPath, NSColor, NSFont, NSFontAttributeName, NSFontWeight, NSFontWeightMedium,
    NSFontWeightRegular, NSFontWeightSemibold, NSForegroundColorAttributeName, NSLineCapStyle,
    NSStringDrawing,
};
use objc2_foundation::{NSDictionary, NSPoint, NSRect, NSSize, NSString};

use crate::theme::ColorRgba;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weight {
    Regular,
    Medium,
    Semibold,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Font {
    /// The face of the text around it; the system's own if `None` or not installed.
    pub name: Option<String>,
    pub size: f32,
    pub weight: Weight,
}

impl Font {
    pub const fn system(size: f32, weight: Weight) -> Self {
        Self { name: None, size, weight }
    }

    fn load(&self) -> Retained<NSFont> {
        let size = f64::from(self.size);
        let named = self
            .name
            .as_deref()
            // Names with a dot belong to the system font, which is only given out below.
            .filter(|n| !n.starts_with('.'))
            .and_then(|n| NSFont::fontWithName_size(&NSString::from_str(n), size));
        named.unwrap_or_else(|| {
            // SAFETY: Constants of AppKit.
            let weight: NSFontWeight = unsafe {
                match self.weight {
                    Weight::Regular => NSFontWeightRegular,
                    Weight::Medium => NSFontWeightMedium,
                    Weight::Semibold => NSFontWeightSemibold,
                }
            };
            NSFont::systemFontOfSize_weight(size, weight)
        })
    }
}

/// Left, top, width and height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Area {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Area {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    fn path(&self, radius: f32) -> Retained<NSBezierPath> {
        let at = NSPoint::new(f64::from(self.x), f64::from(self.y));
        let size = NSSize::new(f64::from(self.w), f64::from(self.h));
        let radius = f64::from(radius.min(self.w / 2.0).min(self.h / 2.0));
        NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
            NSRect::new(at, size),
            radius,
            radius,
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Fill { area: Area, radius: f32, color: ColorRgba },
    Outline { area: Area, radius: f32, color: ColorRgba },
    Line { from: (f32, f32), to: (f32, f32), width: f32, color: ColorRgba },
    Text { at: (f32, f32), text: String, font: Font, color: ColorRgba },
}

fn ns_color(c: ColorRgba) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(
        f64::from(c.r),
        f64::from(c.g),
        f64::from(c.b),
        f64::from(c.a),
    )
}

type Attributes = Retained<NSDictionary<NSString, AnyObject>>;

fn attributes(font: &Font, color: Option<ColorRgba>) -> Attributes {
    let font = font.load();
    let color = ns_color(color.unwrap_or(ColorRgba::new(0.0, 0.0, 0.0, 1.0)));
    // SAFETY: Constants of AppKit; each value has the type its key asks for.
    let keys = unsafe { [NSFontAttributeName, NSForegroundColorAttributeName] };
    let values: [&AnyObject; 2] = [font.as_ref(), color.as_ref()];
    NSDictionary::from_slices(&keys, &values)
}

/// Width and height of a line of text.
pub fn measure(text: &str, font: &Font) -> (f32, f32) {
    // SAFETY: The attributes have the right types, see `attributes`.
    let size =
        unsafe { NSString::from_str(text).sizeWithAttributes(Some(&attributes(font, None))) };
    (size.width as f32, size.height as f32)
}

/// Paints into the current graphics context, whose origin has to be at the top left.
pub fn paint(shapes: &[Shape]) {
    for shape in shapes {
        match shape {
            Shape::Fill { area, radius, color } => {
                ns_color(*color).setFill();
                area.path(*radius).fill();
            }
            Shape::Outline { area, radius, color } => {
                ns_color(*color).setStroke();
                area.path(*radius).stroke();
            }
            Shape::Line { from, to, width, color } => {
                ns_color(*color).setStroke();
                let path = NSBezierPath::bezierPath();
                path.setLineWidth(f64::from(*width));
                path.setLineCapStyle(NSLineCapStyle::Round);
                path.moveToPoint(NSPoint::new(f64::from(from.0), f64::from(from.1)));
                path.lineToPoint(NSPoint::new(f64::from(to.0), f64::from(to.1)));
                path.stroke();
            }
            Shape::Text { at, text, font, color } => {
                let at = NSPoint::new(f64::from(at.0), f64::from(at.1));
                // SAFETY: As in `measure`.
                unsafe {
                    NSString::from_str(text)
                        .drawAtPoint_withAttributes(at, Some(&attributes(font, Some(*color))));
                }
            }
        }
    }
}

/// A PNG of the shapes at twice their size, on a grey ground.
#[cfg(test)]
pub fn picture(shapes: &[Shape], width: i32, height: i32) -> Vec<u8> {
    use objc2::AnyThread;
    use objc2_app_kit::{
        NSAffineTransformNSAppKitAdditions, NSBitmapImageFileType, NSBitmapImageRep,
        NSDeviceRGBColorSpace, NSGraphicsContext,
    };
    use objc2_foundation::NSAffineTransform;

    let (w, h) = (width as isize, height as isize);
    // SAFETY: AppKit allocates the pixels itself; the sizes describe 8-bit RGBA.
    let bitmap = unsafe {
        NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
            NSBitmapImageRep::alloc(), std::ptr::null_mut(), w * 2, h * 2, 8, 4, true, false,
            NSDeviceRGBColorSpace, 0, 0,
        )
    }
    .expect("a bitmap");
    let context = NSGraphicsContext::graphicsContextWithBitmapImageRep(&bitmap).expect("a context");
    let context = NSGraphicsContext::graphicsContextWithCGContext_flipped(&context.CGContext(), true);
    NSGraphicsContext::setCurrentContext(Some(&context));
    let flip = NSAffineTransform::transform();
    flip.translateXBy_yBy(0.0, f64::from(height) * 2.0);
    flip.scaleXBy_yBy(2.0, -2.0);
    flip.concat();
    let ground = Area::new(0.0, 0.0, width as f32, height as f32);
    paint(&[Shape::Fill { area: ground, radius: 0.0, color: ColorRgba::from_u8(236, 236, 236, 255) }]);
    paint(shapes);
    NSGraphicsContext::setCurrentContext(None);
    // SAFETY: No properties are given.
    unsafe {
        bitmap.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
    }
    .expect("a PNG")
    .to_vec()
}

/// Leaves a picture for a person to look at, if `TRFLOW_PICTURES` names a folder.
#[cfg(test)]
pub fn save_picture(name: &str, shapes: &[Shape], width: i32, height: i32) {
    let png = picture(shapes, width, height);
    assert!(png.len() > 200, "{name} is empty");
    if let Some(dir) = std::env::var_os("TRFLOW_PICTURES") {
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}
