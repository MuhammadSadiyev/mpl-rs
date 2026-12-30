//! Deterministic CPU raster backend powered by `tiny-skia` and `png`.

mod line;
mod marker;

use tiny_skia::{
    Color as SkColor, FillRule as SkFillRule, LineCap as SkLineCap, LineJoin as SkLineJoin, Mask,
    Paint, PathBuilder, Pixmap, Stroke, StrokeDash, Transform,
};

use crate::color::Color;
use crate::geom::{Bbox, Path, PathCmd, Point2};
use crate::render::{
    FillRule, LineCap, LineJoin, MarkerBatch, PaintStyle, Renderer, sanitize_dash_intervals,
    snap_coord,
};
use crate::text::{TextEngine, TextRun};
use crate::{Error, Result};

/// PNG deflate compression level preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PngCompression {
    /// Fastest encoding (`png::Compression::Fast`, default).
    #[default]
    Fast,
    /// Balanced speed and file size (`png::Compression::Balanced`).
    Balanced,
    /// Smallest file size (`png::Compression::High`).
    Best,
}

/// Options controlling PNG encoding in [`RasterRenderer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PngOptions {
    pub compression: PngCompression,
}

/// High-speed CPU rasterizer implementing [`Renderer`].
///
/// Reuses a single cached [`Mask`] across `push_clip`/`pop_clip` cycles by clearing
/// only the previously painted dirty rows instead of reallocating per clip.
pub struct RasterRenderer {
    pixmap: Pixmap,
    width: u32,
    height: u32,
    dpi: f64,
    clip_stack: Vec<Bbox>,
    clip_mask: Option<Mask>,
    mask_dirty: bool,
    mask_applied_rect: Option<(usize, usize, usize, usize)>,
    clip_is_empty: bool,
    solid_fill: Option<Color>,
    #[cfg(test)]
    mask_alloc_count: usize,
    #[cfg(test)]
    mask_fill_count: usize,
}

impl RasterRenderer {
    /// Creates a new raster canvas filled with `Color::WHITE`.
    pub fn new(width_px: u32, height_px: u32, dpi: f64) -> Result<Self> {
        if width_px == 0 || height_px == 0 || !dpi.is_finite() || dpi <= 0.0 {
            return Err(Error::InvalidFigureSize {
                width: width_px as f64,
                height: height_px as f64,
                dpi,
            });
        }
        let mut pixmap = Pixmap::new(width_px, height_px)
            .ok_or_else(|| Error::Render("failed to allocate tiny-skia pixmap".to_string()))?;
        pixmap.fill(to_sk_color(Color::WHITE));
        Ok(Self {
            pixmap,
            width: width_px,
            height: height_px,
            dpi,
            clip_stack: Vec::new(),
            clip_mask: None,
            mask_dirty: false,
            mask_applied_rect: None,
            clip_is_empty: false,
            solid_fill: Some(Color::WHITE),
            #[cfg(test)]
            mask_alloc_count: 0,
            #[cfg(test)]
            mask_fill_count: 0,
        })
    }

    /// Clears the entire canvas to `color`.
    pub fn clear(&mut self, color: Color) {
        if color == Color::WHITE {
            self.pixmap.data_mut().fill(255);
        } else {
            self.pixmap.fill(to_sk_color(color));
        }
        self.solid_fill = Some(color);
    }

    /// Returns the demultiplied sRGBA color at pixel `(x, y)`.
    pub fn pixel_rgba(&self, x: u32, y: u32) -> Option<Color> {
        let p = self.pixmap.pixel(x, y)?.demultiply();
        Some(Color::rgba(p.red(), p.green(), p.blue(), p.alpha()))
    }

    /// Encodes the canvas as PNG bytes using default [`PngOptions`] (`PngCompression::Fast`),
    /// `Filter::Up`, and a `pHYs` DPI chunk.
    ///
    /// Automatically writes **24-bit RGB** when all pixels are opaque (`alpha == 255`),
    /// and demultiplied **32-bit RGBA** when any pixel is translucent.
    pub fn encode_png(&self) -> Result<Vec<u8>> {
        self.encode_png_with_options(&PngOptions::default())
    }

    /// Encodes the canvas as PNG bytes using custom [`PngOptions`].
    pub fn encode_png_with_options(&self, options: &PngOptions) -> Result<Vec<u8>> {
        let raw = self.pixmap.data();
        let all_opaque = raw.as_chunks::<4>().0.iter().all(|px| px[3] == 255);
        let (compression, filter) = match options.compression {
            PngCompression::Fast => (png::Compression::Fast, png::Filter::Up),
            PngCompression::Balanced => (png::Compression::Balanced, png::Filter::Adaptive),
            PngCompression::Best => (png::Compression::High, png::Filter::Adaptive),
        };

        let mut buf = Vec::with_capacity((self.width as usize * self.height as usize) / 2);
        {
            let mut encoder = png::Encoder::new(&mut buf, self.width, self.height);
            encoder.set_color(if all_opaque {
                png::ColorType::Rgb
            } else {
                png::ColorType::Rgba
            });
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(compression);
            encoder.set_filter(filter);

            let ppm = (self.dpi / 0.0254).round().clamp(1.0, u32::MAX as f64) as u32;
            encoder.set_pixel_dims(Some(png::PixelDimensions {
                xppu: ppm,
                yppu: ppm,
                unit: png::Unit::Meter,
            }));

            let mut writer = encoder
                .write_header()
                .map_err(|e| Error::Render(format!("PNG header error: {e}")))?;

            if all_opaque {
                let mut rgb = Vec::with_capacity(self.width as usize * self.height as usize * 3);
                for px in raw.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                }
                writer
                    .write_image_data(&rgb)
                    .map_err(|e| Error::Render(format!("PNG encode error: {e}")))?;
            } else {
                let mut rgba = Vec::with_capacity(raw.len());
                for p in self.pixmap.pixels() {
                    let d = p.demultiply();
                    rgba.extend_from_slice(&[d.red(), d.green(), d.blue(), d.alpha()]);
                }
                writer
                    .write_image_data(&rgba)
                    .map_err(|e| Error::Render(format!("PNG encode error: {e}")))?;
            }
        }
        Ok(buf)
    }

    /// Encodes and writes the canvas as a PNG file at `path`.
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.encode_png()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Returns the exact integer pixel clip rect `(x0, y0, x1, y1)` matching `ensure_clip_mask`,
    /// or `None` when the clip intersection is empty.
    #[inline]
    fn effective_clip_rect_usize(&self) -> Option<(usize, usize, usize, usize)> {
        let w = self.width as usize;
        let h = self.height as usize;
        let Some(&rect) = self.clip_stack.last() else {
            return Some((0, 0, w, h));
        };
        if !rect.is_valid() {
            return None;
        }
        let x0 = rect.x0.floor().clamp(0.0, w as f64) as usize;
        let y0 = rect.y0.floor().clamp(0.0, h as f64) as usize;
        let x1 = rect.x1.ceil().clamp(0.0, w as f64) as usize;
        let y1 = rect.y1.ceil().clamp(0.0, h as f64) as usize;
        (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
    }

    /// Updates the single cached clip mask for the top of `clip_stack`.
    ///
    /// Returns `false` when the active clip intersection is empty (caller must skip drawing).
    fn ensure_clip_mask(&mut self) -> bool {
        let Some(&rect) = self.clip_stack.last() else {
            self.clip_is_empty = false;
            self.mask_dirty = false;
            return true;
        };

        if !self.mask_dirty {
            return !self.clip_is_empty;
        }

        let w = self.width as usize;
        let h = self.height as usize;

        let next_rect = if rect.is_valid() {
            let x0 = rect.x0.floor().clamp(0.0, w as f64) as usize;
            let y0 = rect.y0.floor().clamp(0.0, h as f64) as usize;
            let x1 = rect.x1.ceil().clamp(0.0, w as f64) as usize;
            let y1 = rect.y1.ceil().clamp(0.0, h as f64) as usize;
            if x0 < x1 && y0 < y1 {
                Some((x0, y0, x1, y1))
            } else {
                None
            }
        } else {
            None
        };

        let Some((x0, y0, x1, y1)) = next_rect else {
            self.clip_is_empty = true;
            self.mask_dirty = false;
            return false;
        };

        self.clip_is_empty = false;
        if self.mask_applied_rect == Some((x0, y0, x1, y1)) && self.clip_mask.is_some() {
            self.mask_dirty = false;
            return true;
        }
        if self.clip_mask.is_none() {
            self.clip_mask = Mask::new(self.width, self.height);
            #[cfg(test)]
            {
                self.mask_alloc_count += 1;
            }
        }

        if let Some(mask) = self.clip_mask.as_mut() {
            let data = mask.data_mut();
            // Clear only the previously painted rows (zero allocation).
            if let Some((_px0, py0, _px1, py1)) = self.mask_applied_rect {
                let start = py0 * w;
                let end = py1 * w;
                data[start..end].fill(0);
            }
            for row in y0..y1 {
                let row_start = row * w;
                data[(row_start + x0)..(row_start + x1)].fill(255);
            }
            self.mask_applied_rect = Some((x0, y0, x1, y1));
            #[cfg(test)]
            {
                self.mask_fill_count += 1;
            }
        }

        self.mask_dirty = false;
        true
    }
}

impl Renderer for RasterRenderer {
    fn width_px(&self) -> f64 {
        self.width as f64
    }

    fn height_px(&self) -> f64 {
        self.height as f64
    }

    fn dpi(&self) -> f64 {
        self.dpi
    }

    fn clear(&mut self, color: Color) -> Result<()> {
        if color == Color::WHITE {
            self.pixmap.data_mut().fill(255);
        } else if color.a == 0 {
            self.pixmap.data_mut().fill(0);
        } else {
            self.pixmap.fill(to_sk_color(color));
        }
        self.solid_fill = Some(color);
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
        let Some((cx0, cy0, cx1, cy1)) = self.effective_clip_rect_usize() else {
            return Ok(());
        };
        let x_lo = (dst.x0.floor().max(cx0 as f64) as usize).min(cx1);
        let y_lo = (dst.y0.floor().max(cy0 as f64) as usize).min(cy1);
        let x_hi = (dst.x1.ceil().min(cx1 as f64) as usize).min(cx1);
        let y_hi = (dst.y1.ceil().min(cy1 as f64) as usize).min(cy1);
        if x_lo >= x_hi || y_lo >= y_hi {
            return Ok(());
        }

        self.solid_fill = None;
        let canvas_w = self.width as usize;
        let data = self.pixmap.data_mut();
        let img_w = width as usize;
        let img_h = height as usize;

        if nearest {
            for iy in y_lo..y_hi {
                let v = ((iy as f64 + 0.5) - dst.y0) / dst_h;
                let sy =
                    ((v * img_h as f64).floor() as isize).clamp(0, img_h as isize - 1) as usize;
                let src_row = sy * img_w;
                let dst_row = iy * canvas_w;
                for ix in x_lo..x_hi {
                    let u = ((ix as f64 + 0.5) - dst.x0) / dst_w;
                    let sx =
                        ((u * img_w as f64).floor() as isize).clamp(0, img_w as isize - 1) as usize;
                    let soff = (src_row + sx) * 4;
                    let sa = rgba[soff + 3] as u32;
                    if sa > 0 {
                        blend_bytes(
                            data,
                            dst_row + ix,
                            rgba[soff] as u32,
                            rgba[soff + 1] as u32,
                            rgba[soff + 2] as u32,
                            sa,
                            255,
                        );
                    }
                }
            }
        } else {
            let max_x = (img_w - 1) as f64;
            let max_y = (img_h - 1) as f64;
            for iy in y_lo..y_hi {
                let v = ((iy as f64 + 0.5) - dst.y0) / dst_h;
                let fy = (v * img_h as f64 - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(img_h - 1);
                let wy = fy - y0 as f64;
                let wy0 = 1.0 - wy;
                let dst_row = iy * canvas_w;

                for ix in x_lo..x_hi {
                    let u = ((ix as f64 + 0.5) - dst.x0) / dst_w;
                    let fx = (u * img_w as f64 - 0.5).clamp(0.0, max_x);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(img_w - 1);
                    let wx = fx - x0 as f64;
                    let wx0 = 1.0 - wx;

                    let w00 = wx0 * wy0;
                    let w10 = wx * wy0;
                    let w01 = wx0 * wy;
                    let w11 = wx * wy;

                    let s00 = (y0 * img_w + x0) * 4;
                    let s10 = (y0 * img_w + x1) * 4;
                    let s01 = (y1 * img_w + x0) * 4;
                    let s11 = (y1 * img_w + x1) * 4;

                    // Interpolate in premultiplied alpha space so transparent NaN cells
                    // never bleed dark halos into neighboring colors.
                    let a00 = rgba[s00 + 3] as f64 / 255.0;
                    let a10 = rgba[s10 + 3] as f64 / 255.0;
                    let a01 = rgba[s01 + 3] as f64 / 255.0;
                    let a11 = rgba[s11 + 3] as f64 / 255.0;

                    let pa = (w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11) * 255.0;
                    if pa <= 0.5 {
                        continue;
                    }
                    let pr = w00 * (rgba[s00] as f64 * a00)
                        + w10 * (rgba[s10] as f64 * a10)
                        + w01 * (rgba[s01] as f64 * a01)
                        + w11 * (rgba[s11] as f64 * a11);
                    let pg = w00 * (rgba[s00 + 1] as f64 * a00)
                        + w10 * (rgba[s10 + 1] as f64 * a10)
                        + w01 * (rgba[s01 + 1] as f64 * a01)
                        + w11 * (rgba[s11 + 1] as f64 * a11);
                    let pb = w00 * (rgba[s00 + 2] as f64 * a00)
                        + w10 * (rgba[s10 + 2] as f64 * a10)
                        + w01 * (rgba[s01 + 2] as f64 * a01)
                        + w11 * (rgba[s11 + 2] as f64 * a11);

                    let inv_a = 255.0 / pa;
                    let sr = (pr * inv_a).round().clamp(0.0, 255.0) as u32;
                    let sg = (pg * inv_a).round().clamp(0.0, 255.0) as u32;
                    let sb = (pb * inv_a).round().clamp(0.0, 255.0) as u32;
                    let sa = pa.round().clamp(0.0, 255.0) as u32;
                    blend_bytes(data, dst_row + ix, sr, sg, sb, sa, 255);
                }
            }
        }
        Ok(())
    }

    fn draw_markers(&mut self, batch: &MarkerBatch) -> Result<()> {
        if batch.instances.is_empty() {
            return Ok(());
        }
        let Some(clip) = self.effective_clip_rect_usize() else {
            return Ok(());
        };
        self.solid_fill = None;
        let _ = marker::rasterize_marker_batch(
            self.pixmap.data_mut(),
            self.width as usize,
            batch,
            clip,
        );
        Ok(())
    }

    fn draw_rect(&mut self, rect: Bbox, style: &PaintStyle) -> Result<()> {
        if !rect.is_valid() || (style.fill.is_none() && style.stroke.is_none()) {
            return Ok(());
        }
        // Fast-path opaque/translucent axis-aligned fill directly into pixmap bytes
        // (avoids redundant tiny-skia full-canvas fill_path overhead for bg/axes_bg).
        if style.stroke.is_none()
            && let Some(fill_color) = style.fill
        {
            if fill_color.a == 0 {
                return Ok(());
            }
            let w = self.width as usize;
            let h = self.height as usize;
            let Some(clip) = self.effective_clip_rect_usize() else {
                return Ok(());
            };
            let covers_canvas = clip == (0, 0, w, h)
                && rect.x0 <= 0.0
                && rect.y0 <= 0.0
                && rect.x1 >= self.width as f64
                && rect.y1 >= self.height as f64;
            if covers_canvas && self.solid_fill == Some(fill_color) {
                return Ok(());
            }
            fill_axis_aligned_rect(self.pixmap.data_mut(), w, rect, fill_color, clip);
            self.solid_fill = (covers_canvas && fill_color.a == 255).then_some(fill_color);
            return Ok(());
        }
        self.solid_fill = None;
        let path = Path::rect(rect);
        self.draw_path(&path, style)
    }

    fn draw_path(&mut self, path: &Path, style: &PaintStyle) -> Result<()> {
        if path.is_empty() || (style.fill.is_none() && style.stroke.is_none()) {
            return Ok(());
        }
        self.solid_fill = None;

        // Fast-path: strictly clipped, mask-free anti-aliased OPAQUE solid polyline rasterizer.
        // Translucent lines (`a < 255`) fall through to tiny-skia so multi-segment joins never
        // double-blend into dark dots.
        if style.fill.is_none()
            && style.dash_px.is_none()
            && let Some(stroke_color) = style.stroke
            && stroke_color.a == 255
            && style.stroke_width_px.is_finite()
            && style.stroke_width_px > 0.0
            && line::is_polyline_only(path)
        {
            if let Some(clip) = self.effective_clip_rect_usize() {
                line::rasterize_solid_polyline(
                    self.pixmap.data_mut(),
                    self.width as usize,
                    path,
                    stroke_color,
                    style.stroke_width_px,
                    style.pixel_snap,
                    clip,
                );
            }
            return Ok(());
        }

        if !self.ensure_clip_mask() {
            return Ok(());
        }
        let Some(sk_path) = build_sk_path(
            path,
            style.pixel_snap && style.stroke.is_some(),
            style.stroke_width_px,
        ) else {
            return Ok(());
        };
        let mask_ref = if self.clip_stack.is_empty() {
            None
        } else {
            self.clip_mask.as_ref()
        };

        if let Some(fill_color) = style.fill
            && fill_color.a > 0
        {
            let mut paint = Paint::default();
            paint.set_color(to_sk_color(fill_color));
            paint.anti_alias = true;
            let rule = match style.fill_rule {
                FillRule::Winding => SkFillRule::Winding,
                FillRule::EvenOdd => SkFillRule::EvenOdd,
            };
            self.pixmap
                .fill_path(&sk_path, &paint, rule, Transform::identity(), mask_ref);
        }

        if let Some(stroke_color) = style.stroke
            && stroke_color.a > 0
            && style.stroke_width_px.is_finite()
            && style.stroke_width_px > 0.0
        {
            let mut paint = Paint::default();
            paint.set_color(to_sk_color(stroke_color));
            paint.anti_alias = true;

            let dash = style
                .dash_px
                .as_deref()
                .and_then(sanitize_dash_intervals)
                .and_then(|vals| {
                    let f32_vals: Vec<f32> = vals.into_iter().map(|v| v as f32).collect();
                    StrokeDash::new(f32_vals, 0.0)
                });

            let stroke = Stroke {
                width: style.stroke_width_px as f32,
                line_join: match style.line_join {
                    LineJoin::Bevel => SkLineJoin::Bevel,
                    LineJoin::Round => SkLineJoin::Round,
                    LineJoin::Miter => SkLineJoin::Miter,
                },
                line_cap: match style.line_cap {
                    LineCap::Butt => SkLineCap::Butt,
                    LineCap::Round => SkLineCap::Round,
                    LineCap::Square => SkLineCap::Square,
                },
                dash,
                ..Stroke::default()
            };
            self.pixmap
                .stroke_path(&sk_path, &paint, &stroke, Transform::identity(), mask_ref);
        }

        Ok(())
    }

    fn draw_text(&mut self, run: &TextRun, text_engine: &TextEngine) -> Result<()> {
        if run.text.is_empty() || run.color.a == 0 {
            return Ok(());
        }
        let path = text_engine.run_to_path(run);
        self.draw_path(
            &path,
            &PaintStyle::fill(run.color).with_fill_rule(FillRule::Winding),
        )
    }

    fn push_clip(&mut self, rect: Bbox) -> Result<()> {
        let canvas = Bbox::from_xywh(0.0, 0.0, self.width as f64, self.height as f64);
        let parent = self.clip_stack.last().copied().unwrap_or(canvas);
        let effective = intersect_bboxes(parent, rect);
        self.clip_stack.push(effective);
        self.mask_dirty = true;
        Ok(())
    }

    fn pop_clip(&mut self) -> Result<()> {
        self.clip_stack.pop();
        self.mask_dirty = true;
        Ok(())
    }
}

#[inline]
fn to_sk_color(c: Color) -> SkColor {
    SkColor::from_rgba8(c.r, c.g, c.b, c.a)
}

/// Rasterizes a [`MarkerBatch`] onto a transparent, straight-RGBA8 buffer tightly
/// aligned to `plot_bbox` for embedding inside vector backends (PDF/SVG).
pub(crate) fn rasterize_markers_to_rgba(
    plot_bbox: Bbox,
    batch: &MarkerBatch,
) -> Option<(Bbox, u32, u32, Vec<u8>)> {
    if !plot_bbox.is_valid() || batch.instances.is_empty() {
        return None;
    }
    let x0 = plot_bbox.x0.floor();
    let y0 = plot_bbox.y0.floor();
    let x1 = plot_bbox.x1.ceil();
    let y1 = plot_bbox.y1.ceil();
    let w = (x1 - x0).max(1.0) as u32;
    let h = (y1 - y0).max(1.0) as u32;
    let byte_len = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    let mut buf = vec![0u8; byte_len];

    let ox = x0 as f32;
    let oy = y0 as f32;
    let shifted = MarkerBatch {
        marker: batch.marker,
        instances: batch
            .instances
            .iter()
            .map(|inst| crate::render::MarkerInstance {
                x: inst.x - ox,
                y: inst.y - oy,
                ..*inst
            })
            .collect(),
        rasterized: false,
    };
    let _ = marker::rasterize_marker_batch(
        &mut buf,
        w as usize,
        &shifted,
        (0, 0, w as usize, h as usize),
    );

    // Demultiply premultiplied RGBA -> straight RGBA so `draw_image` never introduces dark halos.
    for px in buf.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            let half = a / 2;
            px[0] = (((px[0] as u32) * 255 + half) / a).min(255) as u8;
            px[1] = (((px[1] as u32) * 255 + half) / a).min(255) as u8;
            px[2] = (((px[2] as u32) * 255 + half) / a).min(255) as u8;
        }
    }

    Some((Bbox::from_xywh(x0, y0, w as f64, h as f64), w, h, buf))
}

/// Directly fills an axis-aligned rectangle strictly bounded to `clip`.
fn fill_axis_aligned_rect(
    data: &mut [u8],
    canvas_w: usize,
    rect: Bbox,
    color: Color,
    clip: (usize, usize, usize, usize),
) {
    let (cx0, cy0, cx1, cy1) = clip;
    let x0 = (rect.x0.floor().max(cx0 as f64) as usize).min(cx1);
    let y0 = (rect.y0.floor().max(cy0 as f64) as usize).min(cy1);
    let x1 = (rect.x1.ceil().min(cx1 as f64) as usize).min(cx1);
    let y1 = (rect.y1.ceil().min(cy1 as f64) as usize).min(cy1);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    if color.a == 255 {
        let px = [color.r, color.g, color.b, 255u8];
        if x0 == 0 && x1 == canvas_w {
            let start = y0 * canvas_w * 4;
            let end = y1 * canvas_w * 4;
            if color.r == color.g && color.g == color.b {
                data[start..end].fill(color.r);
            } else {
                for chunk in data[start..end].as_chunks_mut::<4>().0 {
                    *chunk = px;
                }
            }
        } else {
            for iy in y0..y1 {
                let row = iy * canvas_w;
                for chunk in data[(row + x0) * 4..(row + x1) * 4].as_chunks_mut::<4>().0 {
                    *chunk = px;
                }
            }
        }
    } else {
        let sr = color.r as u32;
        let sg = color.g as u32;
        let sb = color.b as u32;
        let sa = color.a as u32;
        for iy in y0..y1 {
            let row = iy * canvas_w;
            for ix in x0..x1 {
                blend_bytes(data, row + ix, sr, sg, sb, sa, 255);
            }
        }
    }
}

/// Exact fast integer `src_over` premultiplied blend directly into `[r, g, b, a]` bytes.
///
/// Uses `((x + 128) * 257) >> 16` for exact `x / 255` rounding with zero float math.
#[inline(always)]
pub(super) fn blend_bytes(
    data: &mut [u8],
    pixel_idx: usize,
    sr: u32,
    sg: u32,
    sb: u32,
    sa: u32,
    cov_u8: u32,
) {
    let alpha = ((cov_u8 * sa + 128) * 257) >> 16;
    if alpha == 0 {
        return;
    }
    let off = pixel_idx * 4;
    if alpha >= 255 {
        data[off] = sr as u8;
        data[off + 1] = sg as u8;
        data[off + 2] = sb as u8;
        data[off + 3] = 255;
        return;
    }
    let inv = 255 - alpha;
    let out_a = ((255 * alpha + data[off + 3] as u32 * inv + 128) * 257) >> 16;
    let r = ((sr * alpha + data[off] as u32 * inv + 128) * 257) >> 16;
    let g = ((sg * alpha + data[off + 1] as u32 * inv + 128) * 257) >> 16;
    let b = ((sb * alpha + data[off + 2] as u32 * inv + 128) * 257) >> 16;
    data[off] = r.min(out_a) as u8;
    data[off + 1] = g.min(out_a) as u8;
    data[off + 2] = b.min(out_a) as u8;
    data[off + 3] = out_a as u8;
}

fn intersect_bboxes(a: Bbox, b: Bbox) -> Bbox {
    if !a.is_valid() || !b.is_valid() {
        return Bbox::empty();
    }
    let x0 = a.x0.max(b.x0);
    let y0 = a.y0.max(b.y0);
    let x1 = a.x1.min(b.x1);
    let y1 = a.y1.min(b.y1);
    if x0 < x1 && y0 < y1 {
        Bbox { x0, y0, x1, y1 }
    } else {
        Bbox::empty()
    }
}

/// Converts an `f64` [`Path`] into a `tiny_skia::Path`, narrowing `f64 -> f32` strictly
/// at this final pixel boundary and skipping non-finite coordinates.
fn build_sk_path(path: &Path, snap: bool, stroke_width_px: f64) -> Option<tiny_skia::Path> {
    let mut pb = PathBuilder::new();
    let to_f32 = |p: Point2| -> Option<(f32, f32)> {
        if !p.is_finite() {
            return None;
        }
        let x = if snap {
            snap_coord(p.x, stroke_width_px)
        } else {
            p.x
        };
        let y = if snap {
            snap_coord(p.y, stroke_width_px)
        } else {
            p.y
        };
        let fx = x as f32;
        let fy = y as f32;
        (fx.is_finite() && fy.is_finite()).then_some((fx, fy))
    };

    let mut have_move = false;
    for &cmd in path.cmds() {
        match cmd {
            PathCmd::MoveTo(p) => {
                if let Some((x, y)) = to_f32(p) {
                    pb.move_to(x, y);
                    have_move = true;
                } else {
                    have_move = false;
                }
            }
            PathCmd::LineTo(p) => {
                if let Some((x, y)) = to_f32(p) {
                    if have_move {
                        pb.line_to(x, y);
                    } else {
                        pb.move_to(x, y);
                        have_move = true;
                    }
                }
            }
            PathCmd::QuadTo { ctrl, to } => {
                if have_move && let (Some((x1, y1)), Some((x, y))) = (to_f32(ctrl), to_f32(to)) {
                    pb.quad_to(x1, y1, x, y);
                }
            }
            PathCmd::CubicTo { ctrl1, ctrl2, to } => {
                if have_move
                    && let (Some((x1, y1)), Some((x2, y2)), Some((x, y))) =
                        (to_f32(ctrl1), to_f32(ctrl2), to_f32(to))
                {
                    pb.cubic_to(x1, y1, x2, y2, x, y);
                }
            }
            PathCmd::Close => {
                if have_move {
                    pb.close();
                }
            }
        }
    }

    pb.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{HAlign, VAlign};

    #[test]
    fn clip_mask_restricts_pixels_nests_and_reuses_single_allocation() {
        let mut r = RasterRenderer::new(100, 100, 100.0).unwrap();

        // Outer clip: [20..80, 20..80]
        r.push_clip(Bbox::from_xywh(20.0, 20.0, 60.0, 60.0))
            .unwrap();
        // Inner nested clip: [40..100, 40..100] -> effective intersection [40..80, 40..80]
        r.push_clip(Bbox::from_xywh(40.0, 40.0, 60.0, 60.0))
            .unwrap();
        // Call `draw_path` directly to exercise the cached `tiny_skia::Mask` path.
        r.draw_path(
            &Path::rect(Bbox::from_xywh(0.0, 0.0, 100.0, 100.0)),
            &PaintStyle::fill(Color::TAB_BLUE),
        )
        .unwrap();
        r.pop_clip().unwrap();

        // Draw another rect under the outer clip to force mask dirty update & reuse.
        r.draw_path(
            &Path::rect(Bbox::from_xywh(20.0, 20.0, 15.0, 15.0)),
            &PaintStyle::fill(Color::TAB_ORANGE),
        )
        .unwrap();
        r.pop_clip().unwrap();

        // Disjoint nested clip produces empty intersection and draws nothing.
        r.push_clip(Bbox::from_xywh(0.0, 0.0, 10.0, 10.0)).unwrap();
        r.push_clip(Bbox::from_xywh(50.0, 50.0, 10.0, 10.0))
            .unwrap();
        r.draw_path(
            &Path::rect(Bbox::from_xywh(0.0, 0.0, 100.0, 100.0)),
            &PaintStyle::fill(Color::TAB_RED),
        )
        .unwrap();
        r.pop_clip().unwrap();
        r.pop_clip().unwrap();

        assert_eq!(r.mask_alloc_count, 1);
        assert_eq!(r.pixel_rgba(50, 50), Some(Color::TAB_BLUE)); // inside nested clip
        assert_eq!(r.pixel_rgba(90, 90), Some(Color::WHITE)); // outside outer clip
        assert_eq!(r.pixel_rgba(25, 25), Some(Color::TAB_ORANGE)); // inside outer clip
        assert_eq!(r.pixel_rgba(5, 5), Some(Color::WHITE)); // disjoint clip drew nothing
    }

    #[test]
    fn pop_clip_restores_unmasked_draw_and_same_rect_skips_refill() {
        let mut r = RasterRenderer::new(100, 100, 100.0).unwrap();
        let clip_rect = Bbox::from_xywh(20.0, 20.0, 40.0, 40.0);

        r.push_clip(clip_rect).unwrap();
        r.draw_path(
            &Path::rect(Bbox::from_xywh(0.0, 0.0, 100.0, 100.0)),
            &PaintStyle::fill(Color::TAB_BLUE),
        )
        .unwrap();
        let fills_after_first = r.mask_fill_count;
        assert_eq!(fills_after_first, 1);
        r.pop_clip().unwrap();

        // Pushing the identical clip rect again must reuse the mask without refilling.
        r.push_clip(clip_rect).unwrap();
        r.draw_path(
            &Path::rect(Bbox::from_xywh(0.0, 0.0, 100.0, 100.0)),
            &PaintStyle::fill(Color::TAB_GREEN),
        )
        .unwrap();
        assert_eq!(r.mask_fill_count, fills_after_first);
        r.pop_clip().unwrap();

        // After stack is empty, drawing passes mask=None so pixels outside the old clip render.
        r.draw_path(
            &Path::rect(Bbox::from_xywh(80.0, 80.0, 15.0, 15.0)),
            &PaintStyle::fill(Color::TAB_RED),
        )
        .unwrap();
        assert_eq!(r.pixel_rgba(85, 85), Some(Color::TAB_RED));
        assert_eq!(r.pixel_rgba(10, 10), Some(Color::WHITE));
    }

    #[test]
    fn invalid_dash_arrays_never_panic() {
        let mut r = RasterRenderer::new(80, 40, 96.0).unwrap();
        let pts = [Point2::new(5.0, 20.0), Point2::new(75.0, 20.0)];

        for bad_dash in [
            vec![],
            vec![0.0],
            vec![-2.0, 4.0],
            vec![f64::NAN, 4.0],
            vec![f64::INFINITY, 2.0],
        ] {
            let style = PaintStyle::stroke(Color::TAB_GREEN, 2.0).with_dash(bad_dash);
            r.draw_polyline(&pts, &style).unwrap();
        }
        // Solid fallback still drew pixels on the line.
        assert_ne!(r.pixel_rgba(40, 20), Some(Color::WHITE));
    }

    #[test]
    fn png_encode_preserves_dimensions_and_phys_dpi() {
        let dpi = 150.0;
        let mut r = RasterRenderer::new(64, 32, dpi).unwrap();
        r.draw_rect(
            Bbox::from_xywh(10.0, 8.0, 44.0, 16.0),
            &PaintStyle::fill(Color::TAB_BLUE),
        )
        .unwrap();
        let bytes = r.encode_png().unwrap();

        let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        let reader = decoder.read_info().unwrap();
        let info = reader.info();
        assert_eq!(info.width, 64);
        assert_eq!(info.height, 32);

        let expected_ppm = (dpi / 0.0254).round() as u32;
        let dims = info.pixel_dims.expect("pHYs chunk must be present");
        assert_eq!(dims.unit, png::Unit::Meter);
        assert_eq!(dims.xppu, expected_ppm);
        assert_eq!(dims.yppu, expected_ppm);
    }

    #[cfg(feature = "bundled-font")]
    #[test]
    fn draw_rotated_text_renders_visible_pixels() {
        let engine = TextEngine::bundled();
        let mut r = RasterRenderer::new(120, 120, 96.0).unwrap();
        let run = TextRun::new("MPL", Point2::new(60.0, 60.0), 28.0, Color::BLACK)
            .h_align(HAlign::Center)
            .v_align(VAlign::Center)
            .rotation_deg(45.0);
        r.draw_text(&run, &engine).unwrap();

        let mut non_white = 0usize;
        for y in 0..120 {
            for x in 0..120 {
                if r.pixel_rgba(x, y) != Some(Color::WHITE) {
                    non_white += 1;
                }
            }
        }
        assert!(
            non_white > 100,
            "expected visible text pixels, got {non_white}"
        );
    }

    #[test]
    fn translucent_polyline_has_no_double_blended_vertex_dot() {
        let mut r = RasterRenderer::new(100, 100, 100.0).unwrap();
        let pts = [
            Point2::new(10.0, 50.0),
            Point2::new(50.0, 50.0),
            Point2::new(90.0, 50.0),
        ];
        r.draw_polyline(&pts, &PaintStyle::stroke(Color::BLACK.with_alpha(0.5), 4.0))
            .unwrap();

        // Vertex pixel (50, 50) must match interior pixels (30, 50) and (70, 50).
        assert_eq!(r.pixel_rgba(50, 50), r.pixel_rgba(30, 50));
        assert_eq!(r.pixel_rgba(50, 50), r.pixel_rgba(70, 50));
    }

    #[test]
    fn axis_aligned_solid_line_respects_butt_cap() {
        let mut r = RasterRenderer::new(80, 80, 100.0).unwrap();
        r.draw_polyline(
            &[Point2::new(40.0, 20.0), Point2::new(40.0, 60.0)],
            &PaintStyle::stroke(Color::TAB_BLUE, 6.0).with_cap(LineCap::Butt),
        )
        .unwrap();

        assert_eq!(r.pixel_rgba(40, 18), Some(Color::WHITE));
        assert_eq!(r.pixel_rgba(40, 19), Some(Color::WHITE));
        assert_eq!(r.pixel_rgba(40, 20), Some(Color::TAB_BLUE));
        assert_eq!(r.pixel_rgba(40, 59), Some(Color::TAB_BLUE));
        assert_eq!(r.pixel_rgba(40, 60), Some(Color::WHITE));
        assert_eq!(r.pixel_rgba(40, 61), Some(Color::WHITE));
    }

    #[test]
    fn draw_image_nearest_and_bilinear_respect_clip_and_transparent_nan() {
        // 2x1 image: left = pure red opaque, right = transparent black (NaN).
        let rgba = [255u8, 0, 0, 255, 0, 0, 0, 0];

        // Nearest: sharp split inside clip, zero bleed outside clip.
        let mut r_near = RasterRenderer::new(40, 20, 100.0).unwrap();
        r_near
            .push_clip(Bbox::from_xywh(10.0, 5.0, 20.0, 10.0))
            .unwrap();
        r_near
            .draw_image(Bbox::from_xywh(0.0, 0.0, 40.0, 20.0), 2, 1, &rgba, true)
            .unwrap();
        r_near.pop_clip().unwrap();
        assert_eq!(r_near.pixel_rgba(5, 10), Some(Color::WHITE)); // clipped out
        assert_eq!(r_near.pixel_rgba(15, 10), Some(Color::rgb(255, 0, 0))); // left half
        assert_eq!(r_near.pixel_rgba(25, 10), Some(Color::WHITE)); // right transparent half
        assert_eq!(r_near.pixel_rgba(35, 10), Some(Color::WHITE)); // clipped out

        // Bilinear next to transparent black (0,0,0,0) must blend red -> white with NO dark halo.
        let mut r_lin = RasterRenderer::new(40, 10, 100.0).unwrap();
        r_lin
            .draw_image(Bbox::from_xywh(0.0, 0.0, 40.0, 10.0), 2, 1, &rgba, false)
            .unwrap();
        let mid = r_lin.pixel_rgba(20, 5).unwrap();
        assert_eq!(
            mid.r, 255,
            "red channel must stay 255 (no dark halo), got {mid:?}"
        );
        assert!(
            mid.g > 100 && mid.b > 100,
            "expected smooth pink transition over white background, got {mid:?}"
        );
    }

    #[test]
    fn png_opaque_uses_rgb24_and_compression_levels_work() {
        let mut r = RasterRenderer::new(240, 160, 100.0).unwrap();
        // Rich opaque scene: color bands/rects + anti-aliased diagonal polylines.
        for i in 0..40 {
            let x = (i * 6) as f64;
            r.draw_rect(
                Bbox::from_xywh(x, ((i * 7) % 120) as f64, 5.0, 36.0),
                &PaintStyle::fill(Color::tab10(i)),
            )
            .unwrap();
        }
        for k in 0..10 {
            let pts: Vec<Point2> = (0..40)
                .map(|j| {
                    let x = j as f64 * 6.0;
                    let y = 80.0 + ((j as f64 * 0.35 + k as f64 * 0.6).sin()) * 60.0;
                    Point2::new(x, y)
                })
                .collect();
            r.draw_polyline(&pts, &PaintStyle::stroke(Color::tab10(k + 3), 1.5))
                .unwrap();
        }
        let fast = r
            .encode_png_with_options(&PngOptions {
                compression: PngCompression::Fast,
            })
            .unwrap();
        let balanced = r
            .encode_png_with_options(&PngOptions {
                compression: PngCompression::Balanced,
            })
            .unwrap();
        let best = r
            .encode_png_with_options(&PngOptions {
                compression: PngCompression::Best,
            })
            .unwrap();

        for bytes in [&fast, &balanced, &best] {
            let reader = png::Decoder::new(std::io::Cursor::new(bytes))
                .read_info()
                .unwrap();
            assert_eq!(reader.info().color_type, png::ColorType::Rgb);
            assert_eq!(reader.info().bit_depth, png::BitDepth::Eight);
        }
        assert!(
            balanced.len() <= fast.len(),
            "balanced ({}) should be <= fast ({})",
            balanced.len(),
            fast.len()
        );
        assert!(
            best.len() <= balanced.len(),
            "best ({}) should be <= balanced ({})",
            best.len(),
            balanced.len()
        );
    }
}
