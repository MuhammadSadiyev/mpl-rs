//! Publication-quality vector PDF backend powered by `pdf-writer` and `miniz_oxide`.

use std::collections::HashMap;

use pdf_writer::types::{LineCapStyle, LineJoinStyle};
use pdf_writer::{Content, Filter, Finish, Name, Pdf, Rect, Ref, TextStr};

use crate::color::Color;
use crate::geom::{Bbox, Path, PathCmd, Point2};
use crate::plot::Marker;
use crate::render::{
    FillRule, LineCap, LineJoin, MarkerBatch, PaintStyle, Renderer, sanitize_dash_intervals,
};
use crate::text::{TextEngine, TextRun};
use crate::{Error, Result};

/// Controls how [`PdfRenderer`] emits text runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PdfTextMode {
    /// Converts glyph outlines via `TextEngine` into PDF paths (100% portable,
    /// zero missing-font issues, Unicode/minus/Uzbek diacritics exact everywhere).
    #[default]
    Paths,
}

/// Configuration options for PDF export.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfOptions {
    pub text_mode: PdfTextMode,
    pub compress: bool,
    /// Flate compression level in `0..=10` (default `1` for fast batch export).
    pub compression_level: u8,
    pub title: Option<String>,
}

impl Default for PdfOptions {
    fn default() -> Self {
        Self {
            text_mode: PdfTextMode::Paths,
            compress: true,
            compression_level: 1,
            title: None,
        }
    }
}

impl PdfOptions {
    pub fn with_text_mode(mut self, mode: PdfTextMode) -> Self {
        self.text_mode = mode;
        self
    }

    pub fn with_compress(mut self, compress: bool) -> Self {
        self.compress = compress;
        self
    }

    pub fn with_compression_level(mut self, level: u8) -> Self {
        self.compression_level = level.min(10);
        self
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GState {
    fill_rgb: Option<(u8, u8, u8)>,
    stroke_rgb: Option<(u8, u8, u8)>,
    fill_a: u8,
    stroke_a: u8,
    line_width_q: Option<u32>,
    line_join: Option<LineJoin>,
    line_cap: Option<LineCap>,
    dashed: bool,
}

impl Default for GState {
    fn default() -> Self {
        Self {
            fill_rgb: None,
            stroke_rgb: None,
            fill_a: 255,
            stroke_a: 255,
            line_width_q: None,
            line_join: None,
            line_cap: None,
            dashed: false,
        }
    }
}

struct PendingImage {
    width: u32,
    height: u32,
    rgb_zlib: Vec<u8>,
    smask_zlib: Option<Vec<u8>>,
    interpolate: bool,
}

/// Vector PDF renderer implementing [`Renderer`].
///
/// Uses exact `width_in * 72` × `height_in * 72` pt `MediaBox`, Y-flip into PDF user space,
/// deduplicated `/ExtGState` alpha dictionaries, Flate-compressed `/DeviceRGB` + `/SMask`
/// image XObjects, and exact quadratic-to-cubic degree elevation for TrueType glyph outlines.
pub struct PdfRenderer {
    width_px: f64,
    height_px: f64,
    dpi: f64,
    px_to_pt: f64,
    page_w_pt: f64,
    page_h_pt: f64,
    options: PdfOptions,
    content: Content,
    state: GState,
    state_stack: Vec<GState>,
    ext_gstates: Vec<(u8, u8)>,
    ext_gstate_map: HashMap<(u8, u8), usize>,
    images: Vec<PendingImage>,
    clip_depth: usize,
}

impl PdfRenderer {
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
        let px_to_pt = 72.0 / dpi;
        Ok(Self {
            width_px,
            height_px,
            dpi,
            px_to_pt,
            page_w_pt: width_px * px_to_pt,
            page_h_pt: height_px * px_to_pt,
            options: PdfOptions::default(),
            content: Content::new(),
            state: GState::default(),
            state_stack: Vec::new(),
            ext_gstates: Vec::new(),
            ext_gstate_map: HashMap::new(),
            images: Vec::new(),
            clip_depth: 0,
        })
    }

    pub fn with_options(mut self, options: PdfOptions) -> Self {
        self.options = options;
        self
    }

    #[inline]
    fn to_x(&self, x_px: f64) -> f32 {
        (x_px * self.px_to_pt) as f32
    }

    #[inline]
    fn to_y(&self, y_px: f64) -> f32 {
        (self.page_h_pt - y_px * self.px_to_pt) as f32
    }

    #[inline]
    fn to_len(&self, l_px: f64) -> f32 {
        (l_px * self.px_to_pt) as f32
    }

    fn apply_alpha(&mut self, fill_a: u8, stroke_a: u8) {
        if self.state.fill_a == fill_a && self.state.stroke_a == stroke_a {
            return;
        }
        let key = (fill_a, stroke_a);
        let idx = *self.ext_gstate_map.entry(key).or_insert_with(|| {
            let id = self.ext_gstates.len();
            self.ext_gstates.push(key);
            id
        });
        let name = format!("GS{idx}");
        self.content.set_parameters(Name(name.as_bytes()));
        self.state.fill_a = fill_a;
        self.state.stroke_a = stroke_a;
    }

    fn apply_fill_color(&mut self, color: Color) {
        let rgb = (color.r, color.g, color.b);
        if self.state.fill_rgb != Some(rgb) {
            self.content.set_fill_rgb(
                color.r as f32 / 255.0,
                color.g as f32 / 255.0,
                color.b as f32 / 255.0,
            );
            self.state.fill_rgb = Some(rgb);
        }
    }

    fn apply_stroke_color(&mut self, color: Color) {
        let rgb = (color.r, color.g, color.b);
        if self.state.stroke_rgb != Some(rgb) {
            self.content.set_stroke_rgb(
                color.r as f32 / 255.0,
                color.g as f32 / 255.0,
                color.b as f32 / 255.0,
            );
            self.state.stroke_rgb = Some(rgb);
        }
    }

    fn apply_stroke_style(
        &mut self,
        width_px: f64,
        join: LineJoin,
        cap: LineCap,
        dash_px: Option<&[f64]>,
    ) {
        let w_pt = self.to_len(width_px);
        let w_q = (w_pt.max(0.0) * 1024.0).round() as u32;
        if self.state.line_width_q != Some(w_q) {
            self.content.set_line_width(w_pt);
            self.state.line_width_q = Some(w_q);
        }
        if self.state.line_join != Some(join) {
            let sk = match join {
                LineJoin::Bevel => LineJoinStyle::BevelJoin,
                LineJoin::Round => LineJoinStyle::RoundJoin,
                LineJoin::Miter => LineJoinStyle::MiterJoin,
            };
            self.content.set_line_join(sk);
            self.state.line_join = Some(join);
        }
        if self.state.line_cap != Some(cap) {
            let sk = match cap {
                LineCap::Butt => LineCapStyle::ButtCap,
                LineCap::Round => LineCapStyle::RoundCap,
                LineCap::Square => LineCapStyle::ProjectingSquareCap,
            };
            self.content.set_line_cap(sk);
            self.state.line_cap = Some(cap);
        }
        if let Some(dash) = dash_px.and_then(sanitize_dash_intervals) {
            let vals: Vec<f32> = dash.into_iter().map(|d| self.to_len(d)).collect();
            self.content.set_dash_pattern(vals, 0.0);
            self.state.dashed = true;
        } else if self.state.dashed {
            self.content.set_dash_pattern([], 0.0);
            self.state.dashed = false;
        }
    }

    /// Finalizes and returns the complete PDF document bytes.
    pub fn finish(mut self) -> Vec<u8> {
        while self.clip_depth > 0 {
            self.content.restore_state();
            self.clip_depth -= 1;
        }

        let mut pdf = Pdf::new();
        let mut next_id = 1i32;
        let mut alloc = || {
            let r = Ref::new(next_id);
            next_id += 1;
            r
        };

        let catalog_id = alloc();
        let pages_id = alloc();
        let page_id = alloc();
        let content_id = alloc();

        let gs_refs: Vec<Ref> = (0..self.ext_gstates.len()).map(|_| alloc()).collect();
        let img_refs: Vec<(Ref, Option<Ref>)> = self
            .images
            .iter()
            .map(|im| (alloc(), im.smask_zlib.as_ref().map(|_| alloc())))
            .collect();
        let info_id = self.options.title.as_ref().map(|_| alloc());

        pdf.catalog(catalog_id).pages(pages_id);
        pdf.pages(pages_id).kids([page_id]).count(1);

        if let (Some(id), Some(title)) = (info_id, self.options.title.as_deref()) {
            pdf.document_info(id).title(TextStr(title));
        }

        // Write /ExtGState dictionaries.
        for (&(fill_a, stroke_a), &gs_ref) in self.ext_gstates.iter().zip(gs_refs.iter()) {
            let mut gs = pdf.ext_graphics(gs_ref);
            gs.non_stroking_alpha(fill_a as f32 / 255.0);
            gs.stroking_alpha(stroke_a as f32 / 255.0);
            gs.finish();
        }

        // Write /XObject image dictionaries (+ optional /SMask).
        for (im, &(im_ref, smask_opt)) in self.images.iter().zip(img_refs.iter()) {
            if let (Some(sm_ref), Some(sm_data)) = (smask_opt, im.smask_zlib.as_deref()) {
                let mut sm = pdf.image_xobject(sm_ref, sm_data);
                sm.width(im.width as i32)
                    .height(im.height as i32)
                    .bits_per_component(8)
                    .filter(Filter::FlateDecode);
                sm.color_space().device_gray();
                sm.finish();
            }

            let mut xobj = pdf.image_xobject(im_ref, &im.rgb_zlib);
            xobj.width(im.width as i32)
                .height(im.height as i32)
                .bits_per_component(8)
                .interpolate(im.interpolate)
                .filter(Filter::FlateDecode);
            xobj.color_space().device_rgb();
            if let Some(sm_ref) = smask_opt {
                xobj.s_mask(sm_ref);
            }
            xobj.finish();
        }

        // Write page content stream (Flate-compressed by default).
        let raw_content = self.content.finish();
        if self.options.compress {
            let level = self.options.compression_level.min(10);
            let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&raw_content, level);
            pdf.stream(content_id, &compressed)
                .filter(Filter::FlateDecode);
        } else {
            pdf.stream(content_id, &raw_content);
        }

        // Write Page dictionary and /Resources.
        {
            let mut page = pdf.page(page_id);
            page.parent(pages_id)
                .media_box(Rect::new(
                    0.0,
                    0.0,
                    self.page_w_pt as f32,
                    self.page_h_pt as f32,
                ))
                .contents(content_id);

            if !gs_refs.is_empty() || !img_refs.is_empty() {
                let mut resources = page.resources();
                if !gs_refs.is_empty() {
                    let mut gs_dict = resources.ext_g_states();
                    for (idx, &gs_ref) in gs_refs.iter().enumerate() {
                        let name = format!("GS{idx}");
                        gs_dict.pair(Name(name.as_bytes()), gs_ref);
                    }
                    gs_dict.finish();
                }
                if !img_refs.is_empty() {
                    let mut xo_dict = resources.x_objects();
                    for (idx, &(im_ref, _)) in img_refs.iter().enumerate() {
                        let name = format!("Im{idx}");
                        xo_dict.pair(Name(name.as_bytes()), im_ref);
                    }
                    xo_dict.finish();
                }
                resources.finish();
            }
            page.finish();
        }

        pdf.finish()
    }
}

/// Exact degree elevation of a quadratic Bézier curve `(p0, q, p2)` into cubic control points
/// `(c1, c2)` such that `C(t) == Q(t)` identically for all `t ∈ [0, 1]`.
#[inline]
pub(crate) fn elevate_quad_to_cubic(p0: Point2, q: Point2, p2: Point2) -> (Point2, Point2) {
    const TWO_THIRDS: f64 = 2.0 / 3.0;
    let c1 = Point2::new(
        p0.x + TWO_THIRDS * (q.x - p0.x),
        p0.y + TWO_THIRDS * (q.y - p0.y),
    );
    let c2 = Point2::new(
        p2.x + TWO_THIRDS * (q.x - p2.x),
        p2.y + TWO_THIRDS * (q.y - p2.y),
    );
    (c1, c2)
}

impl Renderer for PdfRenderer {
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
        if color.a == 0 {
            return Ok(());
        }
        let rect = Bbox::from_xywh(0.0, 0.0, self.width_px, self.height_px);
        self.draw_rect(rect, &PaintStyle::fill(color))
    }

    fn draw_path(&mut self, path: &Path, style: &PaintStyle) -> Result<()> {
        let do_fill = style.fill.is_some_and(|c| c.a > 0);
        let do_stroke = style.stroke.is_some_and(|c| c.a > 0)
            && style.stroke_width_px.is_finite()
            && style.stroke_width_px > 0.0;
        if path.is_empty() || (!do_fill && !do_stroke) {
            return Ok(());
        }

        let target_fill_a = if do_fill {
            style.fill.unwrap().a
        } else {
            self.state.fill_a
        };
        let target_stroke_a = if do_stroke {
            style.stroke.unwrap().a
        } else {
            self.state.stroke_a
        };
        self.apply_alpha(target_fill_a, target_stroke_a);

        if let Some(fc) = style.fill.filter(|_| do_fill) {
            self.apply_fill_color(fc);
        }
        if let Some(sc) = style.stroke.filter(|_| do_stroke) {
            self.apply_stroke_color(sc);
            self.apply_stroke_style(
                style.stroke_width_px,
                style.line_join,
                style.line_cap,
                style.dash_px.as_deref(),
            );
        }

        let mut has_cmd = false;
        let mut cur_pt: Option<Point2> = None;
        let mut start_pt: Option<Point2> = None;

        for &cmd in path.cmds() {
            match cmd {
                PathCmd::MoveTo(p) => {
                    if p.is_finite() {
                        self.content.move_to(self.to_x(p.x), self.to_y(p.y));
                        cur_pt = Some(p);
                        start_pt = Some(p);
                        has_cmd = true;
                    } else {
                        cur_pt = None;
                        start_pt = None;
                    }
                }
                PathCmd::LineTo(p) => {
                    if p.is_finite() {
                        if cur_pt.is_some() {
                            self.content.line_to(self.to_x(p.x), self.to_y(p.y));
                        } else {
                            self.content.move_to(self.to_x(p.x), self.to_y(p.y));
                            start_pt = Some(p);
                            has_cmd = true;
                        }
                        cur_pt = Some(p);
                    }
                }
                PathCmd::QuadTo { ctrl, to } => {
                    if let Some(p0) = cur_pt
                        && ctrl.is_finite()
                        && to.is_finite()
                    {
                        let (c1, c2) = elevate_quad_to_cubic(p0, ctrl, to);
                        self.content.cubic_to(
                            self.to_x(c1.x),
                            self.to_y(c1.y),
                            self.to_x(c2.x),
                            self.to_y(c2.y),
                            self.to_x(to.x),
                            self.to_y(to.y),
                        );
                        cur_pt = Some(to);
                    }
                }
                PathCmd::CubicTo { ctrl1, ctrl2, to } => {
                    if cur_pt.is_some() && ctrl1.is_finite() && ctrl2.is_finite() && to.is_finite()
                    {
                        self.content.cubic_to(
                            self.to_x(ctrl1.x),
                            self.to_y(ctrl1.y),
                            self.to_x(ctrl2.x),
                            self.to_y(ctrl2.y),
                            self.to_x(to.x),
                            self.to_y(to.y),
                        );
                        cur_pt = Some(to);
                    }
                }
                PathCmd::Close => {
                    if start_pt.is_some() {
                        self.content.close_path();
                        cur_pt = start_pt;
                    }
                }
            }
        }

        if !has_cmd {
            return Ok(());
        }

        match (do_fill, do_stroke, style.fill_rule) {
            (true, false, FillRule::Winding) => {
                self.content.fill_nonzero();
            }
            (true, false, FillRule::EvenOdd) => {
                self.content.fill_even_odd();
            }
            (false, true, _) => {
                self.content.stroke();
            }
            (true, true, FillRule::Winding) => {
                self.content.fill_nonzero_and_stroke();
            }
            (true, true, FillRule::EvenOdd) => {
                self.content.fill_even_odd_and_stroke();
            }
            (false, false, _) => {}
        }

        Ok(())
    }

    fn draw_markers(&mut self, batch: &MarkerBatch) -> Result<()> {
        const KAPPA: f32 = 0.552_284_8;
        for inst in &batch.instances {
            if !inst.x.is_finite()
                || !inst.y.is_finite()
                || !inst.radius_px.is_finite()
                || inst.radius_px <= 0.0
            {
                continue;
            }
            let cx = self.to_x(inst.x as f64);
            let cy = self.to_y(inst.y as f64);
            let r = self.to_len(inst.radius_px as f64);

            if batch.marker == Marker::Cross {
                let sc = inst.stroke.unwrap_or(inst.fill);
                if sc.a == 0 {
                    continue;
                }
                let sw_px = inst.stroke_width_px.max(1.0) as f64;
                self.apply_alpha(self.state.fill_a, sc.a);
                self.apply_stroke_color(sc);
                self.apply_stroke_style(sw_px, LineJoin::Bevel, LineCap::Butt, None);
                self.content.move_to(cx - r, cy - r);
                self.content.line_to(cx + r, cy + r);
                self.content.move_to(cx - r, cy + r);
                self.content.line_to(cx + r, cy - r);
                self.content.stroke();
                continue;
            }

            let do_fill = inst.fill.a > 0;
            let do_stroke = inst.stroke.is_some_and(|c| c.a > 0)
                && inst.stroke_width_px.is_finite()
                && inst.stroke_width_px > 0.0;
            if !do_fill && !do_stroke {
                continue;
            }

            let fill_a = if do_fill {
                inst.fill.a
            } else {
                self.state.fill_a
            };
            let stroke_a = if do_stroke {
                inst.stroke.unwrap().a
            } else {
                self.state.stroke_a
            };
            self.apply_alpha(fill_a, stroke_a);
            if do_fill {
                self.apply_fill_color(inst.fill);
            }
            if let Some(sc) = inst.stroke.filter(|_| do_stroke) {
                self.apply_stroke_color(sc);
                self.apply_stroke_style(
                    inst.stroke_width_px as f64,
                    LineJoin::Bevel,
                    LineCap::Butt,
                    None,
                );
            }

            match batch.marker {
                Marker::Circle => {
                    let k = r * KAPPA;
                    self.content.move_to(cx + r, cy);
                    self.content
                        .cubic_to(cx + r, cy + k, cx + k, cy + r, cx, cy + r);
                    self.content
                        .cubic_to(cx - k, cy + r, cx - r, cy + k, cx - r, cy);
                    self.content
                        .cubic_to(cx - r, cy - k, cx - k, cy - r, cx, cy - r);
                    self.content
                        .cubic_to(cx + k, cy - r, cx + r, cy - k, cx + r, cy);
                    self.content.close_path();
                }
                Marker::Square => {
                    self.content.rect(cx - r, cy - r, r * 2.0, r * 2.0);
                }
                Marker::TriangleUp => {
                    // Apex points up (+Y in PDF user space).
                    self.content.move_to(cx, cy + r);
                    self.content.line_to(cx + r, cy - r);
                    self.content.line_to(cx - r, cy - r);
                    self.content.close_path();
                }
                Marker::Cross => unreachable!(),
            }

            match (do_fill, do_stroke) {
                (true, false) => {
                    self.content.fill_nonzero();
                }
                (false, true) => {
                    self.content.stroke();
                }
                (true, true) => {
                    self.content.fill_nonzero_and_stroke();
                }
                (false, false) => {}
            }
        }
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
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let expected = pixel_count.saturating_mul(4);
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

        let mut rgb = Vec::with_capacity(pixel_count * 3);
        let mut alpha = Vec::with_capacity(pixel_count);
        let mut has_alpha = false;
        for &[r, g, b, a] in rgba[..expected].as_chunks::<4>().0 {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
            alpha.push(a);
            if a < 255 {
                has_alpha = true;
            }
        }

        let level = self.options.compression_level.min(10);
        let rgb_zlib = miniz_oxide::deflate::compress_to_vec_zlib(&rgb, level);
        let smask_zlib =
            has_alpha.then(|| miniz_oxide::deflate::compress_to_vec_zlib(&alpha, level));

        let idx = self.images.len();
        self.images.push(PendingImage {
            width,
            height,
            rgb_zlib,
            smask_zlib,
            interpolate: !nearest,
        });

        let x_pt = self.to_x(dst.x0);
        let y_pt_bottom = self.to_y(dst.y1);
        let w_pt = self.to_len(dst_w);
        let h_pt = self.to_len(dst_h);
        let name = format!("Im{idx}");

        self.content.save_state();
        self.state_stack.push(self.state);
        self.apply_alpha(255, self.state.stroke_a);
        self.content
            .transform([w_pt, 0.0, 0.0, h_pt, x_pt, y_pt_bottom]);
        self.content.x_object(Name(name.as_bytes()));
        self.content.restore_state();
        if let Some(prev) = self.state_stack.pop() {
            self.state = prev;
        }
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
        match self.options.text_mode {
            PdfTextMode::Paths => {
                let path = text_engine.run_to_path(run);
                self.draw_path(
                    &path,
                    &PaintStyle::fill(run.color).with_fill_rule(FillRule::Winding),
                )
            }
        }
    }

    fn push_clip(&mut self, rect: Bbox) -> Result<()> {
        self.content.save_state();
        self.state_stack.push(self.state);
        self.clip_depth += 1;

        if rect.is_valid() {
            let x = self.to_x(rect.x0);
            let y_bottom = self.to_y(rect.y1);
            let w = self.to_len(rect.width());
            let h = self.to_len(rect.height());
            self.content.rect(x, y_bottom, w, h);
        } else {
            self.content.rect(0.0, 0.0, 0.0, 0.0);
        }
        self.content.clip_nonzero();
        self.content.end_path();
        Ok(())
    }

    fn pop_clip(&mut self) -> Result<()> {
        if self.clip_depth > 0 {
            self.content.restore_state();
            self.clip_depth -= 1;
            if let Some(prev) = self.state_stack.pop() {
                self.state = prev;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_to_degree_elevation_is_exact_at_midpoint() {
        let p0 = Point2::new(10.0, 20.0);
        let q = Point2::new(60.0, 95.0);
        let p2 = Point2::new(110.0, 15.0);
        let (c1, c2) = elevate_quad_to_cubic(p0, q, p2);

        // Quadratic B(0.5) = 0.25*p0 + 0.5*q + 0.25*p2
        let qx = 0.25 * p0.x + 0.5 * q.x + 0.25 * p2.x;
        let qy = 0.25 * p0.y + 0.5 * q.y + 0.25 * p2.y;
        // Cubic B(0.5) = 0.125*p0 + 0.375*c1 + 0.375*c2 + 0.125*p2
        let cx = 0.125 * p0.x + 0.375 * c1.x + 0.375 * c2.x + 0.125 * p2.x;
        let cy = 0.125 * p0.y + 0.375 * c1.y + 0.375 * c2.y + 0.125 * p2.y;

        assert!((qx - cx).abs() < 1e-12);
        assert!((qy - cy).abs() < 1e-12);
    }

    #[test]
    fn pdf_ext_gstate_deduplicates_and_smask_emitted_only_for_alpha() {
        // 1. Repeated translucent draw deduplicates to a single /ExtGState entry.
        // Opaque image emits NO /SMask.
        let mut r_opaque = PdfRenderer::new(200.0, 100.0, 100.0).unwrap();
        let half_blue = Color::TAB_BLUE.with_alpha(0.5);
        r_opaque
            .draw_rect(
                Bbox::from_xywh(10.0, 10.0, 40.0, 40.0),
                &PaintStyle::fill(half_blue),
            )
            .unwrap();
        r_opaque
            .draw_rect(
                Bbox::from_xywh(60.0, 10.0, 40.0, 40.0),
                &PaintStyle::fill(half_blue),
            )
            .unwrap();
        let opaque_rgba = [255u8, 0, 0, 255, 0, 255, 0, 255];
        r_opaque
            .draw_image(
                Bbox::from_xywh(10.0, 60.0, 40.0, 20.0),
                2,
                1,
                &opaque_rgba,
                true,
            )
            .unwrap();
        let bytes_opaque = r_opaque.finish();
        let txt_opaque = String::from_utf8_lossy(&bytes_opaque);
        assert!(txt_opaque.starts_with("%PDF-"));
        // `/GS0` = (128, 255) shared by both translucent rects; `/GS1` = (255, 255) restored for image.
        // Without deduplication there would be a `/GS2`.
        assert!(txt_opaque.contains("/GS0"));
        assert!(txt_opaque.contains("/GS1"));
        assert!(!txt_opaque.contains("/GS2"));
        assert!(!txt_opaque.contains("/SMask"));
        assert!(txt_opaque.contains("/Interpolate false"));

        // 2. Transparent image pixel emits /SMask and bilinear emits /Interpolate true.
        let mut r_alpha = PdfRenderer::new(200.0, 100.0, 100.0).unwrap();
        let alpha_rgba = [255u8, 0, 0, 255, 0, 0, 0, 0];
        r_alpha
            .draw_image(
                Bbox::from_xywh(10.0, 10.0, 40.0, 20.0),
                2,
                1,
                &alpha_rgba,
                false,
            )
            .unwrap();
        let bytes_alpha = r_alpha.finish();
        let txt_alpha = String::from_utf8_lossy(&bytes_alpha);
        assert!(txt_alpha.contains("/SMask"));
        assert!(txt_alpha.contains("/Interpolate true"));
    }

    #[test]
    fn push_pop_clip_synchronizes_cached_alpha_and_dash_state() {
        let mut r = PdfRenderer::new(200.0, 100.0, 72.0)
            .unwrap()
            .with_options(PdfOptions::default().with_compress(false));

        let seg = [Point2::new(10.0, 50.0), Point2::new(190.0, 50.0)];
        // 1. Opaque solid line before clip.
        r.draw_polyline(&seg, &PaintStyle::stroke(Color::BLACK, 1.0))
            .unwrap();
        // 2. Inside clip: translucent (alpha = 0.3) + dashed line.
        r.push_clip(Bbox::from_xywh(20.0, 10.0, 160.0, 80.0))
            .unwrap();
        r.draw_polyline(
            &seg,
            &PaintStyle::stroke(Color::TAB_BLUE.with_alpha(0.3), 2.0).with_dash(vec![4.0, 2.0]),
        )
        .unwrap();
        r.pop_clip().unwrap();
        // 3. After pop_clip: translucent (alpha = 0.3) + SOLID line.
        // Because `pop_clip` restored the pre-clip cached state (alpha=255, dashed=false),
        // the PDF stream MUST re-emit `/GS0 gs` after `Q` and MUST NOT emit ` d` after `Q`.
        r.draw_polyline(
            &seg,
            &PaintStyle::stroke(Color::TAB_BLUE.with_alpha(0.3), 2.0),
        )
        .unwrap();

        let bytes = r.finish();
        let txt = String::from_utf8_lossy(&bytes);
        let q_end = txt
            .rfind("\nQ\n")
            .expect("expected Q restore_state in stream");
        let stream_end = txt[q_end..]
            .find("endstream")
            .map(|rel| q_end + rel)
            .unwrap_or(txt.len());
        let after_q = &txt[q_end..stream_end];

        assert!(
            after_q.contains("/GS0 gs"),
            "expected /GS0 gs re-emitted after Q, got: {after_q:?}"
        );
        assert!(
            !after_q.contains(" d\n"),
            "expected no dash operator after Q for solid line, got: {after_q:?}"
        );
    }

    #[test]
    fn pdf_draw_image_preserves_top_red_bottom_blue_orientation() {
        let mut r = PdfRenderer::new(100.0, 100.0, 72.0)
            .unwrap()
            .with_options(PdfOptions::default().with_compress(false));
        // 1x2 image: row 0 (top) = pure red, row 1 (bottom) = pure blue.
        let rgba = [255u8, 0, 0, 255, 0, 0, 255, 255];
        r.draw_image(Bbox::from_xywh(10.0, 20.0, 40.0, 60.0), 1, 2, &rgba, true)
            .unwrap();
        let pdf = r.finish();
        let txt = String::from_utf8_lossy(&pdf);

        // In PDF Y-up coordinates (page_h = 100): y_bottom = 100 - (20 + 60) = 20, height = 60.
        assert!(
            txt.contains("40 0 0 60 10 20 cm"),
            "expected exact Y-up image transform matrix"
        );

        // Inflate the Image XObject stream and confirm row 0 is red, row 1 is blue.
        let mut pos = 0usize;
        let mut found_rgb = false;
        while let Some(rel) = pdf[pos..].windows(6).position(|w| w == b"stream") {
            let s_start = pos + rel;
            let after = s_start + 6;
            let data_start = if pdf.get(after) == Some(&b'\r') && pdf.get(after + 1) == Some(&b'\n')
            {
                after + 2
            } else if pdf.get(after) == Some(&b'\n') {
                after + 1
            } else {
                pos = after;
                continue;
            };
            let header_lo = pdf[..s_start]
                .windows(3)
                .rposition(|w| w == b"obj")
                .unwrap_or(0);
            let header = &pdf[header_lo..s_start];
            let end_rel = pdf[data_start..]
                .windows(9)
                .position(|w| w == b"endstream")
                .unwrap();
            let mut data_end = data_start + end_rel;
            if data_end > data_start && pdf[data_end - 1] == b'\n' {
                data_end -= 1;
            }
            if data_end > data_start && pdf[data_end - 1] == b'\r' {
                data_end -= 1;
            }
            if header.windows(6).any(|w| w == b"/Image")
                && header.windows(12).any(|w| w == b"/FlateDecode")
            {
                let inflated =
                    miniz_oxide::inflate::decompress_to_vec_zlib(&pdf[data_start..data_end])
                        .unwrap();
                assert_eq!(inflated, vec![255, 0, 0, 0, 0, 255]);
                found_rgb = true;
            }
            pos = data_start + end_rel + 9;
        }
        assert!(found_rgb, "expected inflated RGB Image XObject stream");
    }
}
