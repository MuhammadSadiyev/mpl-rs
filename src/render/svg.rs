//! Pure-Rust SVG vector backend with native `<text>` or glyph-outline `<path>` modes.

use std::fmt::Write as _;

use crate::color::Color;
use crate::geom::{Bbox, Path, PathCmd, Point2};
use crate::plot::Marker;
use crate::render::{
    FillRule, LineCap, LineJoin, MarkerBatch, PaintStyle, Renderer, sanitize_dash_intervals,
    snap_coord,
};
use crate::text::{HAlign, TextEngine, TextRun};
use crate::{Error, Result};

/// Controls how [`SvgRenderer`] emits text runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SvgTextMode {
    /// Native SVG `<text>` elements positioned with exact alphabetic baseline `y`
    /// and `text-anchor` (small files, selectable text).
    #[default]
    Text,
    /// Converts glyph outlines into `<path>` elements (font-independent rendering).
    Paths,
}

/// Zero-extra-dependency SVG writer implementing [`Renderer`].
#[derive(Debug, Clone)]
pub struct SvgRenderer {
    width_px: f64,
    height_px: f64,
    dpi: f64,
    text_mode: SvgTextMode,
    defs: String,
    body: String,
    next_clip_id: usize,
    clip_depth: usize,
}

impl SvgRenderer {
    /// Creates a new SVG renderer with default [`SvgTextMode::Text`].
    pub fn new(width_px: f64, height_px: f64, dpi: f64) -> Result<Self> {
        if !width_px.is_finite()
            || !height_px.is_finite()
            || !dpi.is_finite()
            || width_px <= 0.0
            || height_px <= 0.0
            || dpi <= 0.0
        {
            return Err(Error::InvalidFigureSize {
                width: width_px,
                height: height_px,
                dpi,
            });
        }
        Ok(Self {
            width_px,
            height_px,
            dpi,
            text_mode: SvgTextMode::Text,
            defs: String::new(),
            body: String::with_capacity(4096),
            next_clip_id: 0,
            clip_depth: 0,
        })
    }

    pub fn with_text_mode(mut self, mode: SvgTextMode) -> Self {
        self.text_mode = mode;
        self
    }

    pub fn fill_background(&mut self, color: Color) {
        if color.a == 0 {
            return;
        }
        let mut style = format!(
            "<rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"{}\"",
            fmt_num(self.width_px),
            fmt_num(self.height_px),
            color.to_svg_hex()
        );
        if color.a < 255 {
            let _ = write!(style, " fill-opacity=\"{}\"", fmt_opacity(color));
        }
        style.push_str("/>\n");
        self.body.push_str(&style);
    }

    /// Finalizes and returns the complete SVG XML document.
    pub fn finish(mut self) -> String {
        while self.clip_depth > 0 {
            self.body.push_str("</g>\n");
            self.clip_depth -= 1;
        }
        let mut out = String::with_capacity(self.defs.len() + self.body.len() + 256);
        let w = fmt_num(self.width_px);
        let h = fmt_num(self.height_px);
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
        );
        if !self.defs.is_empty() {
            out.push_str("<defs>\n");
            out.push_str(&self.defs);
            out.push_str("</defs>\n");
        }
        out.push_str(&self.body);
        out.push_str("</svg>\n");
        out
    }

    /// Writes the finished SVG document to any `std::io::Write`.
    pub fn write_to(self, mut writer: impl std::io::Write) -> Result<()> {
        let svg = self.finish();
        writer.write_all(svg.as_bytes())?;
        Ok(())
    }

    /// Saves the finished SVG document to a file path.
    pub fn save(self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let svg = self.finish();
        std::fs::write(path, svg.as_bytes())?;
        Ok(())
    }
}

impl Renderer for SvgRenderer {
    fn width_px(&self) -> f64 {
        self.width_px
    }

    fn height_px(&self) -> f64 {
        self.height_px
    }

    fn dpi(&self) -> f64 {
        self.dpi
    }

    fn is_vector(&self) -> bool {
        true
    }

    fn clear(&mut self, color: Color) -> Result<()> {
        self.fill_background(color);
        Ok(())
    }

    fn draw_image(
        &mut self,
        dst: Bbox,
        width: u32,
        height: u32,
        rgba: &[u8],
        nearest: bool,
    ) -> Result<()> {
        let dst_w = dst.width();
        let dst_h = dst.height();
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if !dst.is_valid()
            || dst_w <= 0.0
            || dst_h <= 0.0
            || width == 0
            || height == 0
            || expected == 0
            || rgba.len() < expected
        {
            return Ok(());
        }

        #[cfg(feature = "png")]
        {
            let mut png_buf = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png_buf, width, height);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_depth(png::BitDepth::Eight);
                encoder.set_compression(png::Compression::Fast);
                encoder.set_filter(png::Filter::Up);
                let mut writer = encoder
                    .write_header()
                    .map_err(|e| Error::Render(format!("SVG inline PNG header error: {e}")))?;
                writer
                    .write_image_data(&rgba[..expected])
                    .map_err(|e| Error::Render(format!("SVG inline PNG encode error: {e}")))?;
            }
            let b64 = encode_base64(&png_buf);
            let rendering = if nearest {
                " image-rendering=\"pixelated\""
            } else {
                ""
            };
            let _ = writeln!(
                self.body,
                "<image x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" preserveAspectRatio=\"none\"{rendering} href=\"data:image/png;base64,{b64}\"/>",
                fmt_num(dst.x0),
                fmt_num(dst.y0),
                fmt_num(dst_w),
                fmt_num(dst_h),
            );
            Ok(())
        }

        #[cfg(not(feature = "png"))]
        {
            let _ = nearest;
            const MAX_FALLBACK_DIM: usize = 64;
            let img_w = width as usize;
            let img_h = height as usize;
            let out_w = img_w.min(MAX_FALLBACK_DIM);
            let out_h = img_h.min(MAX_FALLBACK_DIM);
            let cw = dst_w / out_w as f64;
            let ch = dst_h / out_h as f64;

            for oy in 0..out_h {
                let sy = ((oy * 2 + 1) * img_h / (out_h * 2)).min(img_h - 1);
                let y = dst.y0 + oy as f64 * ch;
                for ox in 0..out_w {
                    let sx = ((ox * 2 + 1) * img_w / (out_w * 2)).min(img_w - 1);
                    let off = (sy * img_w + sx) * 4;
                    let c = Color::rgba(rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]);
                    if c.a == 0 {
                        continue;
                    }
                    let x = dst.x0 + ox as f64 * cw;
                    let _ = write!(
                        self.body,
                        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{}\"",
                        fmt_num(x),
                        fmt_num(y),
                        fmt_num(cw),
                        fmt_num(ch),
                        c.to_svg_hex()
                    );
                    if c.a < 255 {
                        let _ = write!(self.body, " fill-opacity=\"{}\"", fmt_opacity(c));
                    }
                    self.body.push_str(" shape-rendering=\"crispEdges\"/>\n");
                }
            }
            Ok(())
        }
    }

    fn draw_markers(&mut self, batch: &MarkerBatch) -> Result<()> {
        for inst in &batch.instances {
            if !inst.x.is_finite()
                || !inst.y.is_finite()
                || !inst.radius_px.is_finite()
                || inst.radius_px <= 0.0
            {
                continue;
            }
            let r = inst.radius_px as f64;
            let fill_attr = if inst.fill.a > 0 {
                let mut f = format!("fill=\"{}\"", inst.fill.to_svg_hex());
                if inst.fill.a < 255 {
                    let _ = write!(f, " fill-opacity=\"{}\"", fmt_opacity(inst.fill));
                }
                f
            } else {
                "fill=\"none\"".to_string()
            };
            let stroke_attr = match inst.stroke {
                Some(sc)
                    if sc.a > 0
                        && inst.stroke_width_px.is_finite()
                        && inst.stroke_width_px > 0.0 =>
                {
                    let mut s = format!(
                        " stroke=\"{}\" stroke-width=\"{}\"",
                        sc.to_svg_hex(),
                        fmt_num(inst.stroke_width_px as f64)
                    );
                    if sc.a < 255 {
                        let _ = write!(s, " stroke-opacity=\"{}\"", fmt_opacity(sc));
                    }
                    s
                }
                _ => String::new(),
            };
            let cx = inst.x as f64;
            let cy = inst.y as f64;
            match batch.marker {
                Marker::Circle => {
                    let _ = writeln!(
                        self.body,
                        "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" {fill_attr}{stroke_attr}/>",
                        fmt_num(cx),
                        fmt_num(cy),
                        fmt_num(r)
                    );
                }
                Marker::Square => {
                    let _ = writeln!(
                        self.body,
                        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" {fill_attr}{stroke_attr}/>",
                        fmt_num(cx - r),
                        fmt_num(cy - r),
                        fmt_num(r * 2.0),
                        fmt_num(r * 2.0)
                    );
                }
                Marker::TriangleUp => {
                    let _ = writeln!(
                        self.body,
                        "<path d=\"M{} {} L{} {} L{} {} Z\" {fill_attr}{stroke_attr}/>",
                        fmt_num(cx),
                        fmt_num(cy - r),
                        fmt_num(cx + r),
                        fmt_num(cy + r),
                        fmt_num(cx - r),
                        fmt_num(cy + r),
                    );
                }
                Marker::Cross => {
                    let sc = inst.stroke.unwrap_or(inst.fill);
                    if sc.a > 0 {
                        let sw = (inst.stroke_width_px.max(1.0)) as f64;
                        let op = if sc.a < 255 {
                            format!(" stroke-opacity=\"{}\"", fmt_opacity(sc))
                        } else {
                            String::new()
                        };
                        let _ = writeln!(
                            self.body,
                            "<path d=\"M{} {} L{} {} M{} {} L{} {}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"{op}/>",
                            fmt_num(cx - r),
                            fmt_num(cy - r),
                            fmt_num(cx + r),
                            fmt_num(cy + r),
                            fmt_num(cx - r),
                            fmt_num(cy + r),
                            fmt_num(cx + r),
                            fmt_num(cy - r),
                            sc.to_svg_hex(),
                            fmt_num(sw)
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn draw_path(&mut self, path: &Path, style: &PaintStyle) -> Result<()> {
        if path.is_empty() || (style.fill.is_none() && style.stroke.is_none()) {
            return Ok(());
        }
        let snap = style.pixel_snap && style.stroke.is_some();
        let snap_pt = |p: Point2| -> Option<(String, String)> {
            if !p.is_finite() {
                return None;
            }
            let x = if snap {
                snap_coord(p.x, style.stroke_width_px)
            } else {
                p.x
            };
            let y = if snap {
                snap_coord(p.y, style.stroke_width_px)
            } else {
                p.y
            };
            Some((fmt_num(x), fmt_num(y)))
        };

        let mut d = String::with_capacity(path.len() * 14);
        let mut has_cmd = false;
        let mut have_move = false;

        for &cmd in path.cmds() {
            match cmd {
                PathCmd::MoveTo(p) => {
                    if let Some((x, y)) = snap_pt(p) {
                        if !d.is_empty() {
                            d.push(' ');
                        }
                        let _ = write!(d, "M{x} {y}");
                        has_cmd = true;
                        have_move = true;
                    } else {
                        have_move = false;
                    }
                }
                PathCmd::LineTo(p) => {
                    if have_move && let Some((x, y)) = snap_pt(p) {
                        let _ = write!(d, " L{x} {y}");
                    } else if let Some((x, y)) = snap_pt(p) {
                        if !d.is_empty() {
                            d.push(' ');
                        }
                        let _ = write!(d, "M{x} {y}");
                        has_cmd = true;
                        have_move = true;
                    }
                }
                PathCmd::QuadTo { ctrl, to } => {
                    if have_move
                        && let (Some((x1, y1)), Some((x, y))) = (snap_pt(ctrl), snap_pt(to))
                    {
                        let _ = write!(d, " Q{x1} {y1} {x} {y}");
                    }
                }
                PathCmd::CubicTo { ctrl1, ctrl2, to } => {
                    if have_move
                        && let (Some((x1, y1)), Some((x2, y2)), Some((x, y))) =
                            (snap_pt(ctrl1), snap_pt(ctrl2), snap_pt(to))
                    {
                        let _ = write!(d, " C{x1} {y1} {x2} {y2} {x} {y}");
                    }
                }
                PathCmd::Close => {
                    if have_move {
                        d.push_str(" Z");
                    }
                }
            }
        }

        if !has_cmd {
            return Ok(());
        }

        let _ = write!(self.body, "<path d=\"{d}\"");

        match style.fill {
            Some(c) if c.a > 0 => {
                let _ = write!(self.body, " fill=\"{}\"", c.to_svg_hex());
                if c.a < 255 {
                    let _ = write!(self.body, " fill-opacity=\"{}\"", fmt_opacity(c));
                }
                if style.fill_rule == FillRule::EvenOdd {
                    self.body.push_str(" fill-rule=\"evenodd\"");
                }
            }
            _ => self.body.push_str(" fill=\"none\""),
        }

        if let Some(c) = style.stroke
            && c.a > 0
            && style.stroke_width_px.is_finite()
            && style.stroke_width_px > 0.0
        {
            let _ = write!(
                self.body,
                " stroke=\"{}\" stroke-width=\"{}\"",
                c.to_svg_hex(),
                fmt_num(style.stroke_width_px)
            );
            if c.a < 255 {
                let _ = write!(self.body, " stroke-opacity=\"{}\"", fmt_opacity(c));
            }
            let join = match style.line_join {
                LineJoin::Bevel => "bevel",
                LineJoin::Round => "round",
                LineJoin::Miter => "miter",
            };
            let cap = match style.line_cap {
                LineCap::Butt => "butt",
                LineCap::Round => "round",
                LineCap::Square => "square",
            };
            let _ = write!(
                self.body,
                " stroke-linejoin=\"{join}\" stroke-linecap=\"{cap}\""
            );
            if let Some(dash) = style.dash_px.as_deref().and_then(sanitize_dash_intervals) {
                self.body.push_str(" stroke-dasharray=\"");
                for (i, v) in dash.iter().enumerate() {
                    if i > 0 {
                        self.body.push(' ');
                    }
                    self.body.push_str(&fmt_num(*v));
                }
                self.body.push('"');
            }
        }

        self.body.push_str("/>\n");
        Ok(())
    }

    fn draw_text(&mut self, run: &TextRun, text_engine: &TextEngine) -> Result<()> {
        if run.text.is_empty()
            || !run.anchor.is_finite()
            || !run.font_size_px.is_finite()
            || run.font_size_px <= 0.0
            || run.color.a == 0
        {
            return Ok(());
        }

        match self.text_mode {
            SvgTextMode::Paths => {
                let path = text_engine.run_to_path(run);
                self.draw_path(&path, &PaintStyle::fill(run.color))
            }
            SvgTextMode::Text => {
                let layout = text_engine.layout_run(run);
                if layout.lines.is_empty() {
                    return Ok(());
                }
                let text_anchor = match run.h_align {
                    HAlign::Left => "start",
                    HAlign::Center => "middle",
                    HAlign::Right => "end",
                };
                let family = escape_xml(text_engine.family_name());
                let fill = run.color.to_svg_hex();
                let font_size = fmt_num(run.font_size_px);
                let rot = if run.rotation_deg.is_finite() {
                    run.rotation_deg
                } else {
                    0.0
                };
                let has_rot = rot.abs() > 1e-6;

                if has_rot {
                    let _ = writeln!(
                        self.body,
                        "<g transform=\"translate({} {}) rotate({})\">",
                        fmt_num(run.anchor.x),
                        fmt_num(run.anchor.y),
                        fmt_num(-rot)
                    );
                }

                for line in &layout.lines {
                    let (x, y) = if has_rot {
                        (fmt_num(0.0), fmt_num(line.baseline_y_local))
                    } else {
                        (
                            fmt_num(run.anchor.x),
                            fmt_num(run.anchor.y + line.baseline_y_local),
                        )
                    };
                    let escaped = escape_xml(&line.text);
                    let _ = write!(
                        self.body,
                        "<text x=\"{x}\" y=\"{y}\" font-family=\"{family}\" font-size=\"{font_size}\" fill=\"{fill}\""
                    );
                    if run.color.a < 255 {
                        let _ = write!(self.body, " fill-opacity=\"{}\"", fmt_opacity(run.color));
                    }
                    // Intentionally omit `dominant-baseline` and use exact alphabetic baseline `y`
                    // computed by TextEngine so cross-viewer vertical alignment stays deterministic.
                    let _ = writeln!(self.body, " text-anchor=\"{text_anchor}\">{escaped}</text>");
                }

                if has_rot {
                    self.body.push_str("</g>\n");
                }
                Ok(())
            }
        }
    }

    fn push_clip(&mut self, rect: Bbox) -> Result<()> {
        let id = format!("clip-{}", self.next_clip_id);
        self.next_clip_id += 1;

        let (x, y, w, h) = if rect.is_valid() {
            (rect.x0, rect.y0, rect.width(), rect.height())
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let _ = writeln!(
            self.defs,
            "<clipPath id=\"{id}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath>",
            fmt_num(x),
            fmt_num(y),
            fmt_num(w),
            fmt_num(h)
        );
        let _ = writeln!(self.body, "<g clip-path=\"url(#{id})\">");
        self.clip_depth += 1;
        Ok(())
    }

    fn pop_clip(&mut self) -> Result<()> {
        if self.clip_depth > 0 {
            self.body.push_str("</g>\n");
            self.clip_depth -= 1;
        }
        Ok(())
    }
}

/// Formats a finite `f64` cleanly with at most 2 decimal places, trimming trailing zeros
/// and eliminating `"-0"`. Never emits `NaN` or `inf`.
pub(crate) fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let rounded = (v * 100.0).round() / 100.0;
    let clean = if rounded.abs() < 0.005 { 0.0 } else { rounded };
    let mut s = format!("{clean:.2}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" { "0".to_string() } else { s }
}

fn fmt_opacity(c: Color) -> String {
    let op = c.opacity();
    let mut s = format!("{op:.3}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

/// Escapes XML special characters `&`, `<`, `>`, `"`, and `'`.
pub(crate) fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Zero-dependency RFC 4648 standard base64 encoder with `=` padding.
#[cfg(feature = "png")]
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for &[a, b, c] in chunks {
        let n = ((a as u32) << 16) | ((b as u32) << 8) | (c as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    match rem {
        [a] => {
            let n = (*a as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = ((*a as u32) << 16) | ((*b as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bundled-font")]
    use crate::text::VAlign;

    #[test]
    fn xml_escaping_handles_all_special_chars() {
        assert_eq!(
            escape_xml("A < B & C > D \"'test'"),
            "A &lt; B &amp; C &gt; D &quot;&apos;test&apos;"
        );
    }

    #[test]
    fn non_finite_coordinates_never_leak_into_svg() {
        let mut r = SvgRenderer::new(200.0, 100.0, 96.0).unwrap();
        let mut path = Path::new();
        path.move_to(Point2::new(10.0, 10.0));
        path.line_to(Point2::new(f64::NAN, 20.0));
        path.line_to(Point2::new(f64::INFINITY, f64::NEG_INFINITY));
        path.line_to(Point2::new(100.0, 50.0));
        r.draw_path(&path, &PaintStyle::stroke(Color::TAB_BLUE, 2.0))
            .unwrap();
        let svg = r.finish();
        assert!(!svg.contains("NaN"));
        assert!(!svg.contains("inf"));
        assert!(!svg.contains("Inf"));
        assert!(svg.contains("<path "));
    }

    #[test]
    fn clip_path_push_pop_is_balanced() {
        let mut r = SvgRenderer::new(100.0, 100.0, 96.0).unwrap();
        r.push_clip(Bbox::from_xywh(10.0, 10.0, 50.0, 50.0))
            .unwrap();
        r.draw_rect(
            Bbox::from_xywh(0.0, 0.0, 100.0, 100.0),
            &PaintStyle::fill(Color::TAB_ORANGE),
        )
        .unwrap();
        r.pop_clip().unwrap();
        let svg = r.finish();
        assert!(svg.contains("<clipPath id=\"clip-0\">"));
        assert_eq!(svg.matches("<g clip-path=").count(), 1);
        assert_eq!(svg.matches("</g>").count(), 1);
    }

    #[test]
    fn fmt_num_is_compact_and_eliminates_neg_zero() {
        assert_eq!(fmt_num(-0.0), "0");
        assert_eq!(fmt_num(-0.0001), "0");
        assert_eq!(fmt_num(12.3456789), "12.35");
        assert_eq!(fmt_num(12.0), "12");
        assert_eq!(fmt_num(12.50), "12.5");
        assert_eq!(fmt_num(f64::NAN), "0");
    }

    #[cfg(feature = "png")]
    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn draw_image_emits_inline_png_or_bounded_rect_fallback() {
        let mut r = SvgRenderer::new(200.0, 200.0, 100.0).unwrap();
        // 200x200 4-quadrant image: TL=red, TR=green, BL=blue, BR=yellow.
        // Verifies full-image downsampling (not cropping) when `png` feature is off.
        let mut rgba = Vec::with_capacity(200 * 200 * 4);
        for y in 0..200 {
            for x in 0..200 {
                let c = match (y < 100, x < 100) {
                    (true, true) => [255u8, 0, 0, 255],
                    (true, false) => [0, 255, 0, 255],
                    (false, true) => [0, 0, 255, 255],
                    (false, false) => [255, 255, 0, 255],
                };
                rgba.extend_from_slice(&c);
            }
        }
        r.draw_image(
            Bbox::from_xywh(10.0, 20.0, 100.0, 80.0),
            200,
            200,
            &rgba,
            true,
        )
        .unwrap();
        let svg = r.finish();

        #[cfg(feature = "png")]
        {
            assert!(svg.contains("href=\"data:image/png;base64,"));
            assert!(svg.contains("image-rendering=\"pixelated\""));
        }
        #[cfg(not(feature = "png"))]
        {
            let rect_count = svg.matches("<rect ").count();
            assert_eq!(rect_count, 64 * 64);
            for hex in ["#ff0000", "#00ff00", "#0000ff", "#ffff00"] {
                assert!(
                    svg.contains(hex),
                    "expected downsampled quadrant color {hex} in SVG fallback"
                );
            }
        }
    }

    #[cfg(feature = "bundled-font")]
    #[test]
    fn text_mode_vs_paths_mode_and_escaped_label() {
        let engine = TextEngine::bundled();

        let mut rt = SvgRenderer::new(300.0, 120.0, 96.0)
            .unwrap()
            .with_text_mode(SvgTextMode::Text);
        let run = TextRun::new(
            "A < B & C > D",
            Point2::new(150.0, 60.0),
            14.0,
            Color::BLACK,
        )
        .h_align(HAlign::Center)
        .v_align(VAlign::Center)
        .rotation_deg(90.0);
        rt.draw_text(&run, &engine).unwrap();
        let svg_text = rt.finish();
        assert!(svg_text.contains("<text "));
        assert!(svg_text.contains("text-anchor=\"middle\""));
        assert!(!svg_text.contains("dominant-baseline"));
        assert!(svg_text.contains("A &lt; B &amp; C &gt; D"));
        assert!(svg_text.contains("rotate(-90)"));

        let mut rp = SvgRenderer::new(300.0, 120.0, 96.0)
            .unwrap()
            .with_text_mode(SvgTextMode::Paths);
        rp.draw_text(&run, &engine).unwrap();
        let svg_paths = rp.finish();
        assert!(!svg_paths.contains("<text "));
        assert!(svg_paths.contains("<path "));
    }
}
