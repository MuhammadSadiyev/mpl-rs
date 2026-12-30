//! Font shaping, multiline text layout, rotation bounding boxes, and glyph outlines.

use std::sync::Arc;

use rustybuzz::ttf_parser::{GlyphId, OutlineBuilder};
use rustybuzz::{Face, UnicodeBuffer};

use crate::color::Color;
use crate::geom::{Affine2D, Bbox, Path, Point2};
use crate::{Error, Result};

/// Backing storage for font bytes without global mutable state.
#[derive(Debug, Clone)]
enum FontData {
    #[cfg(feature = "bundled-font")]
    Static(&'static [u8]),
    Shared(Arc<[u8]>),
}

impl FontData {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(feature = "bundled-font")]
            FontData::Static(bytes) => bytes,
            FontData::Shared(arc) => arc.as_ref(),
        }
    }
}

/// Stateless, thread-safe (`Send + Sync + 'static`) text shaping and glyph outline engine.
#[derive(Debug, Clone)]
pub struct TextEngine {
    data: FontData,
    family_name: String,
    units_per_em: f64,
    ascender: f64,
    descender: f64,
    line_gap: f64,
}

impl TextEngine {
    /// Loads the bundled open-license DejaVu Sans font (requires `bundled-font` feature).
    #[cfg(feature = "bundled-font")]
    pub fn bundled() -> Self {
        static BYTES: &[u8] = include_bytes!("../assets/fonts/DejaVuSans.ttf");
        let face = Face::from_slice(BYTES, 0).expect("bundled DejaVuSans.ttf must be valid");
        Self {
            data: FontData::Static(BYTES),
            family_name: "DejaVu Sans".to_string(),
            units_per_em: face.units_per_em() as f64,
            ascender: face.ascender() as f64,
            descender: face.descender() as f64,
            line_gap: face.line_gap() as f64,
        }
    }

    /// Loads a TrueType/OpenType font from owned shared bytes.
    ///
    /// Works even when the `bundled-font` feature is disabled.
    pub fn from_bytes(bytes: Arc<[u8]>, family_name: impl Into<String>) -> Result<Self> {
        let face = Face::from_slice(&bytes, 0)
            .ok_or_else(|| Error::Font("invalid or unsupported font data".to_string()))?;
        let units_per_em = face.units_per_em() as f64;
        if !units_per_em.is_finite() || units_per_em <= 0.0 {
            return Err(Error::Font("font has invalid units_per_em".to_string()));
        }
        let ascender = face.ascender() as f64;
        let descender = face.descender() as f64;
        let line_gap = face.line_gap() as f64;
        Ok(Self {
            data: FontData::Shared(bytes),
            family_name: family_name.into(),
            units_per_em,
            ascender,
            descender,
            line_gap,
        })
    }

    /// Returns the font family name (used by SVG `<text>` output).
    #[inline]
    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    #[inline]
    fn face(&self) -> Face<'_> {
        Face::from_slice(self.data.as_slice(), 0).expect("validated font bytes remain valid")
    }

    /// Creates a borrowed shaping session that parses the font face once and can be reused
    /// across many `measure_text` / `layout_run` / `run_to_path` calls.
    #[inline]
    pub fn session(&self) -> TextSession<'_> {
        TextSession {
            engine: self,
            face: self.face(),
        }
    }

    /// Measures `(width_px, height_px)` for a text string at `font_size_px`.
    #[inline]
    pub fn measure_text(&self, text: &str, font_size_px: f64) -> (f64, f64) {
        self.session().measure_text(text, font_size_px)
    }

    /// Computes shaped line positions and the exact rotated 4-corner display bounding box.
    #[inline]
    pub fn layout_run(&self, run: &TextRun) -> TextLayout {
        self.session().layout_run(run)
    }

    /// Converts all shaped glyphs of `run` into a display-space [`Path`] with Y-flip,
    /// font scaling, alignment, and rotation applied.
    #[inline]
    pub fn run_to_path(&self, run: &TextRun) -> Path {
        self.session().run_to_path(run)
    }
}

/// Borrowed font-shaping session reusing a single parsed `rustybuzz::Face`.
pub struct TextSession<'a> {
    engine: &'a TextEngine,
    face: Face<'a>,
}

impl TextSession<'_> {
    /// Measures `(width_px, height_px)` for a text string at `font_size_px`.
    pub fn measure_text(&self, text: &str, font_size_px: f64) -> (f64, f64) {
        let run = TextRun::new(text, Point2::new(0.0, 0.0), font_size_px, Color::BLACK);
        let layout = self.layout_run(&run);
        (layout.block_width_px, layout.block_height_px)
    }

    /// Computes shaped line positions and the exact rotated 4-corner display bounding box.
    pub fn layout_run(&self, run: &TextRun) -> TextLayout {
        let scale = font_scale(run.font_size_px, self.engine.units_per_em);
        let ascent_px = self.engine.ascender.max(0.0) * scale;
        let descent_px = (-self.engine.descender).max(0.0) * scale;
        let natural_line_h = ascent_px + descent_px + self.engine.line_gap.max(0.0) * scale;
        let line_advance_px = natural_line_h * run.line_spacing.max(0.5);

        if run.text.is_empty() || scale == 0.0 {
            return TextLayout {
                bbox: Bbox::from_xywh(run.anchor.x, run.anchor.y, 0.0, 0.0),
                block_width_px: 0.0,
                block_height_px: 0.0,
                ascent_px,
                descent_px,
                lines: Vec::new(),
            };
        }

        let raw_lines: Vec<&str> = split_clean_lines(&run.text).collect();
        let mut widths = Vec::with_capacity(raw_lines.len());
        let mut block_width_px = 0.0_f64;

        for &line in &raw_lines {
            let w = shape_line_advance(&self.face, line) * scale;
            if w > block_width_px {
                block_width_px = w;
            }
            widths.push(w);
        }

        let n_lines = raw_lines.len();
        let block_height_px = if n_lines == 0 {
            0.0
        } else {
            ascent_px + descent_px + (n_lines - 1) as f64 * line_advance_px
        };

        let local_x0 = match run.h_align {
            HAlign::Left => 0.0,
            HAlign::Center => -block_width_px * 0.5,
            HAlign::Right => -block_width_px,
        };
        let local_y0 = match run.v_align {
            VAlign::Top => 0.0,
            VAlign::Center => -block_height_px * 0.5,
            VAlign::Baseline => -ascent_px,
            VAlign::Bottom => -block_height_px,
        };

        let mut lines = Vec::with_capacity(n_lines);
        for (i, (&text, w)) in raw_lines.iter().zip(widths).enumerate() {
            let x_offset_local = match run.h_align {
                HAlign::Left => 0.0,
                HAlign::Center => -w * 0.5,
                HAlign::Right => -w,
            };
            let baseline_y_local = local_y0 + ascent_px + i as f64 * line_advance_px;
            lines.push(PositionedLine {
                text: text.to_string(),
                width_px: w,
                baseline_y_local,
                x_offset_local,
            });
        }

        let local_rect = Bbox::from_extents(
            local_x0,
            local_y0,
            local_x0 + block_width_px,
            local_y0 + block_height_px,
        );
        let local_to_display = run.local_to_display();
        let bbox = local_to_display.transform_bbox(local_rect);

        TextLayout {
            bbox,
            block_width_px,
            block_height_px,
            ascent_px,
            descent_px,
            lines,
        }
    }

    /// Converts all shaped glyphs of `run` into a display-space [`Path`] using the reused face.
    pub fn run_to_path(&self, run: &TextRun) -> Path {
        let scale = font_scale(run.font_size_px, self.engine.units_per_em);
        if run.text.is_empty() || scale == 0.0 {
            return Path::new();
        }

        let layout = self.layout_run(run);
        let local_to_display = run.local_to_display();
        let mut path = Path::new();

        for line in &layout.lines {
            if line.text.is_empty() {
                continue;
            }
            let mut buffer = UnicodeBuffer::new();
            buffer.push_str(&line.text);
            let shaped = rustybuzz::shape(&self.face, &[], buffer);

            let mut pen_x_units = 0.0_f64;
            let mut pen_y_units = 0.0_f64;

            for (info, pos) in shaped
                .glyph_infos()
                .iter()
                .zip(shaped.glyph_positions().iter())
            {
                let mut builder = GlyphPathBuilder {
                    path: &mut path,
                    origin_x_local: line.x_offset_local,
                    baseline_y_local: line.baseline_y_local,
                    pen_x_units: pen_x_units + pos.x_offset as f64,
                    pen_y_units: pen_y_units + pos.y_offset as f64,
                    scale,
                    local_to_display,
                };
                if let Ok(gid) = u16::try_from(info.glyph_id) {
                    self.face.outline_glyph(GlyphId(gid), &mut builder);
                }
                pen_x_units += pos.x_advance as f64;
                pen_y_units += pos.y_advance as f64;
            }
        }

        path
    }
}

/// Horizontal text alignment relative to `TextRun::anchor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Vertical text alignment relative to `TextRun::anchor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VAlign {
    Top,
    Center,
    #[default]
    Baseline,
    Bottom,
}

/// Positioned text drawing specification.
///
/// Rotation convention (Matplotlib-compatible): `rotation_deg` is counter-clockwise
/// visual angle in degrees (so `90.0` reads bottom-to-top). In Y-down display space
/// this corresponds to `Affine2D::rotate_deg(-rotation_deg)`.
#[derive(Debug, Clone, PartialEq)]
pub struct TextRun {
    pub text: String,
    pub anchor: Point2,
    pub font_size_px: f64,
    pub color: Color,
    pub h_align: HAlign,
    pub v_align: VAlign,
    pub rotation_deg: f64,
    pub line_spacing: f64,
}

impl TextRun {
    pub fn new(text: impl Into<String>, anchor: Point2, font_size_px: f64, color: Color) -> Self {
        Self {
            text: text.into(),
            anchor,
            font_size_px,
            color,
            h_align: HAlign::Left,
            v_align: VAlign::Baseline,
            rotation_deg: 0.0,
            line_spacing: 1.15,
        }
    }

    pub fn h_align(mut self, align: HAlign) -> Self {
        self.h_align = align;
        self
    }

    pub fn v_align(mut self, align: VAlign) -> Self {
        self.v_align = align;
        self
    }

    pub fn rotation_deg(mut self, deg: f64) -> Self {
        self.rotation_deg = deg;
        self
    }

    pub fn line_spacing(mut self, spacing: f64) -> Self {
        self.line_spacing = spacing;
        self
    }

    /// Affine mapping from run-local coordinates (Y-down, origin at anchor) to display space.
    #[inline]
    pub fn local_to_display(&self) -> Affine2D {
        let rot = if self.rotation_deg.is_finite() {
            -self.rotation_deg
        } else {
            0.0
        };
        Affine2D::rotate_deg(rot).then(Affine2D::translate(self.anchor.x, self.anchor.y))
    }
}

/// Metrics and local baseline offset for a single shaped line.
#[derive(Debug, Clone, PartialEq)]
pub struct PositionedLine {
    pub text: String,
    pub width_px: f64,
    pub baseline_y_local: f64,
    pub x_offset_local: f64,
}

/// Full shaped layout and display-space bounding box of a [`TextRun`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextLayout {
    pub bbox: Bbox,
    pub block_width_px: f64,
    pub block_height_px: f64,
    pub ascent_px: f64,
    pub descent_px: f64,
    pub lines: Vec<PositionedLine>,
}

#[inline]
fn font_scale(font_size_px: f64, units_per_em: f64) -> f64 {
    if font_size_px.is_finite() && font_size_px > 0.0 && units_per_em > 0.0 {
        font_size_px / units_per_em
    } else {
        0.0
    }
}

#[inline]
fn split_clean_lines(text: &str) -> impl Iterator<Item = &str> {
    text.split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
}

fn shape_line_advance(face: &Face<'_>, line: &str) -> f64 {
    if line.is_empty() {
        return 0.0;
    }
    let mut buffer = UnicodeBuffer::new();
    buffer.push_str(line);
    let shaped = rustybuzz::shape(face, &[], buffer);
    shaped
        .glyph_positions()
        .iter()
        .map(|p| p.x_advance as f64)
        .sum()
}

struct GlyphPathBuilder<'a> {
    path: &'a mut Path,
    origin_x_local: f64,
    baseline_y_local: f64,
    pen_x_units: f64,
    pen_y_units: f64,
    scale: f64,
    local_to_display: Affine2D,
}

impl GlyphPathBuilder<'_> {
    #[inline]
    fn map(&self, fx: f32, fy: f32) -> Point2 {
        let lx = self.origin_x_local + (self.pen_x_units + fx as f64) * self.scale;
        // Y-flip from font Y-up space to display Y-down space.
        let ly = self.baseline_y_local - (self.pen_y_units + fy as f64) * self.scale;
        self.local_to_display.transform_point(Point2::new(lx, ly))
    }
}

impl OutlineBuilder for GlyphPathBuilder<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to(self.map(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to(self.map(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.path.quad_to(self.map(x1, y1), self.map(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.path
            .cubic_to(self.map(x1, y1), self.map(x2, y2), self.map(x, y));
    }

    fn close(&mut self) {
        self.path.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_rejects_invalid_font() {
        let bad: Arc<[u8]> = Arc::from(b"not a valid font".as_slice());
        assert!(matches!(
            TextEngine::from_bytes(bad, "Bad"),
            Err(Error::Font(_))
        ));
    }

    #[cfg(feature = "bundled-font")]
    mod bundled_tests {
        use super::*;
        use crate::geom::PathCmd;

        fn assert_close(a: f64, b: f64, tol: f64) {
            assert!(
                (a - b).abs() <= tol,
                "expected {a} and {b} within {tol} (diff = {})",
                (a - b).abs()
            );
        }

        #[test]
        fn single_line_and_empty_metrics() {
            let engine = TextEngine::bundled();
            assert_eq!(engine.family_name(), "DejaVu Sans");

            let empty = engine.layout_run(&TextRun::new(
                "",
                Point2::new(10.0, 20.0),
                16.0,
                Color::BLACK,
            ));
            assert_eq!(empty.block_width_px, 0.0);
            assert_eq!(empty.block_height_px, 0.0);
            assert!(empty.lines.is_empty());

            let run = TextRun::new("Hello World", Point2::new(100.0, 50.0), 16.0, Color::BLACK);
            let layout = engine.layout_run(&run);
            assert!(layout.block_width_px > 0.0);
            assert!(layout.ascent_px > 0.0);
            assert!(layout.descent_px > 0.0);
            assert_close(
                layout.block_height_px,
                layout.ascent_px + layout.descent_px,
                1e-9,
            );
            assert_eq!(layout.lines.len(), 1);
            // Determinism check.
            assert_eq!(layout, engine.layout_run(&run));
        }

        #[test]
        fn multiline_increases_height_and_emits_no_newline_tofu_glyph() {
            let engine = TextEngine::bundled();
            let l1 = TextRun::new("Line 1", Point2::new(0.0, 0.0), 16.0, Color::BLACK);
            let l2 = TextRun::new("Line 2", Point2::new(0.0, 0.0), 16.0, Color::BLACK);
            let both = TextRun::new(
                "Line 1\r\nLine 2",
                Point2::new(0.0, 0.0),
                16.0,
                Color::BLACK,
            );

            let m1 = engine.layout_run(&l1);
            let m_both = engine.layout_run(&both);
            assert_eq!(m_both.lines.len(), 2);
            assert!(m_both.block_height_px > m1.block_height_px * 1.8);

            // Glyph outline count for "Line 1\r\nLine 2" must exactly match sum of the two lines.
            let p1 = engine.run_to_path(&l1);
            let p2 = engine.run_to_path(&l2);
            let p_both = engine.run_to_path(&both);
            assert_eq!(p_both.len(), p1.len() + p2.len());
        }

        #[test]
        fn alignment_anchors_correctly() {
            let engine = TextEngine::bundled();
            let anchor = Point2::new(100.0, 200.0);

            let centered = engine.layout_run(
                &TextRun::new("Sample", anchor, 20.0, Color::BLACK)
                    .h_align(HAlign::Center)
                    .v_align(VAlign::Center),
            );
            let c = centered.bbox.center();
            assert_close(c.x, anchor.x, 1e-9);
            assert_close(c.y, anchor.y, 1e-9);

            let top_right = engine.layout_run(
                &TextRun::new("Sample", anchor, 20.0, Color::BLACK)
                    .h_align(HAlign::Right)
                    .v_align(VAlign::Top),
            );
            assert_close(top_right.bbox.x1, anchor.x, 1e-9);
            assert_close(top_right.bbox.y0, anchor.y, 1e-9);

            let bot_left = engine.layout_run(
                &TextRun::new("Sample", anchor, 20.0, Color::BLACK)
                    .h_align(HAlign::Left)
                    .v_align(VAlign::Bottom),
            );
            assert_close(bot_left.bbox.x0, anchor.x, 1e-9);
            assert_close(bot_left.bbox.y1, anchor.y, 1e-9);

            let baseline = engine.layout_run(
                &TextRun::new("Sample", anchor, 20.0, Color::BLACK)
                    .h_align(HAlign::Left)
                    .v_align(VAlign::Baseline),
            );
            assert_close(baseline.lines[0].baseline_y_local, 0.0, 1e-9);
        }

        #[test]
        fn rotation_90_swaps_extents_and_45_matches_corners() {
            let engine = TextEngine::bundled();
            let anchor = Point2::new(250.0, 150.0);

            let r0 = engine.layout_run(
                &TextRun::new("Amplitude (mV)", anchor, 16.0, Color::BLACK)
                    .h_align(HAlign::Center)
                    .v_align(VAlign::Center),
            );
            let r90 = engine.layout_run(
                &TextRun::new("Amplitude (mV)", anchor, 16.0, Color::BLACK)
                    .h_align(HAlign::Center)
                    .v_align(VAlign::Center)
                    .rotation_deg(90.0),
            );
            assert_close(r90.bbox.width(), r0.bbox.height(), 1e-9);
            assert_close(r90.bbox.height(), r0.bbox.width(), 1e-9);

            let r45 = engine.layout_run(
                &TextRun::new("Amplitude (mV)", anchor, 16.0, Color::BLACK)
                    .h_align(HAlign::Center)
                    .v_align(VAlign::Center)
                    .rotation_deg(45.0),
            );
            let s = std::f64::consts::FRAC_1_SQRT_2;
            let expected_span = (r0.block_width_px + r0.block_height_px) * s;
            assert_close(r45.bbox.width(), expected_span, 1e-9);
            assert_close(r45.bbox.height(), expected_span, 1e-9);
        }

        #[test]
        fn run_to_path_emits_finite_quad_and_close_within_bbox() {
            let engine = TextEngine::bundled();
            let run = TextRun::new("Og8", Point2::new(100.0, 100.0), 24.0, Color::BLACK)
                .h_align(HAlign::Center)
                .v_align(VAlign::Center);
            let layout = engine.layout_run(&run);
            let path = engine.run_to_path(&run);
            assert!(!path.is_empty());

            let has_quad = path
                .cmds()
                .iter()
                .any(|c| matches!(c, PathCmd::QuadTo { .. }));
            let has_close = path.cmds().iter().any(|c| matches!(c, PathCmd::Close));
            assert!(has_quad && has_close);

            let pbox = path.bbox().expect("finite glyph bbox");
            // Allow small overhang for italic/sidebearings/overshoot curves.
            let generous = layout.bbox.expand(8.0, 8.0);
            assert!(pbox.x0 >= generous.x0 && pbox.x1 <= generous.x1);
            assert!(pbox.y0 >= generous.y0 && pbox.y1 <= generous.y1);
        }

        #[test]
        fn rotation_90_ccw_reads_bottom_to_top_matching_svg_neg_90() {
            let engine = TextEngine::bundled();
            let anchor = Point2::new(100.0, 100.0);
            let a_run = TextRun::new("A", anchor, 24.0, Color::BLACK).rotation_deg(90.0);
            let ab_run = TextRun::new("Ab", anchor, 24.0, Color::BLACK).rotation_deg(90.0);

            let p_a = engine.run_to_path(&a_run);
            let p_ab = engine.run_to_path(&ab_run);
            let box_a = p_a.bbox().unwrap();
            let box_ab = p_ab.bbox().unwrap();

            // Adding 'b' after 'A' at +90 deg CCW must extend upward (smaller display y),
            // matching SVG `rotate(-90)` in Y-down coordinates.
            assert!(
                box_ab.y0 < box_a.y0 - 4.0,
                "expected 'Ab' top {} strictly above 'A' top {}",
                box_ab.y0,
                box_a.y0
            );
            assert_close(box_ab.y1, box_a.y1, 1.5);
        }
    }
}
