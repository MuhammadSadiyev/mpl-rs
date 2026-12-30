//! Backend-agnostic rendering trait, paint styles, batch marker API,
//! and feature-gated SVG/Raster backends.

use crate::Result;
use crate::color::Color;
use crate::figure::{Figure, LegendSwatch, ResolvedItem, ResolvedLayout};
use crate::geom::{Bbox, Path, Point2};
use crate::plot::Marker;
use crate::text::{TextEngine, TextRun};

#[cfg(feature = "svg")]
pub mod svg;

#[cfg(feature = "raster")]
pub mod raster;

#[cfg(feature = "pdf")]
pub mod pdf;

/// Converts typographic points (`1/72` inch) to display pixels at `dpi`.
#[inline]
pub fn pt_to_px(pt: f64, dpi: f64) -> f64 {
    pt * dpi / 72.0
}

/// Polygon fill rule used when filling vector paths (including glyph outlines).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillRule {
    #[default]
    Winding,
    EvenOdd,
}

/// Corner join style for stroked paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineJoin {
    /// Default join — prevents miter spikes on dense M4 polylines.
    #[default]
    Bevel,
    Round,
    Miter,
}

/// Endpoint cap style for stroked paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineCap {
    #[default]
    Butt,
    Round,
    Square,
}

/// Paint styling for [`Renderer::draw_path`]. All lengths are in display pixels (`_px`).
#[derive(Debug, Clone, PartialEq)]
pub struct PaintStyle {
    pub fill: Option<Color>,
    pub stroke: Option<Color>,
    pub stroke_width_px: f64,
    pub dash_px: Option<Vec<f64>>,
    pub fill_rule: FillRule,
    pub line_join: LineJoin,
    pub line_cap: LineCap,
    /// When `true`, snaps coordinates to pixel centers (for odd widths) or boundaries
    /// (for even widths) to keep crisp 1px axes spines and grid lines.
    pub pixel_snap: bool,
}

impl Default for PaintStyle {
    fn default() -> Self {
        Self {
            fill: None,
            stroke: None,
            stroke_width_px: 1.0,
            dash_px: None,
            fill_rule: FillRule::Winding,
            line_join: LineJoin::Bevel,
            line_cap: LineCap::Butt,
            pixel_snap: false,
        }
    }
}

impl PaintStyle {
    pub fn fill(color: Color) -> Self {
        Self {
            fill: Some(color),
            ..Self::default()
        }
    }

    pub fn stroke(color: Color, width_px: f64) -> Self {
        Self {
            stroke: Some(color),
            stroke_width_px: width_px,
            ..Self::default()
        }
    }

    pub fn with_fill(mut self, color: Color) -> Self {
        self.fill = Some(color);
        self
    }

    pub fn with_stroke(mut self, color: Color, width_px: f64) -> Self {
        self.stroke = Some(color);
        self.stroke_width_px = width_px;
        self
    }

    pub fn with_dash(mut self, dash_px: Vec<f64>) -> Self {
        self.dash_px = Some(dash_px);
        self
    }

    pub fn with_fill_rule(mut self, fill_rule: FillRule) -> Self {
        self.fill_rule = fill_rule;
        self
    }

    pub fn with_join(mut self, line_join: LineJoin) -> Self {
        self.line_join = line_join;
        self
    }

    pub fn with_cap(mut self, line_cap: LineCap) -> Self {
        self.line_cap = line_cap;
        self
    }

    pub fn with_pixel_snap(mut self, snap: bool) -> Self {
        self.pixel_snap = snap;
        self
    }
}

/// A single positioned marker instance inside a [`MarkerBatch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerInstance {
    pub x: f32,
    pub y: f32,
    pub radius_px: f32,
    pub fill: Color,
    pub stroke: Option<Color>,
    pub stroke_width_px: f32,
}

/// A batch of markers sharing the same [`Marker`] shape (enables fast stamp caching).
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerBatch {
    pub marker: Marker,
    pub instances: Vec<MarkerInstance>,
    pub rasterized: bool,
}

/// First-class vector/text rendering backend interface.
///
/// All coordinates and sizes passed to a `Renderer` are strictly in display pixels (`_px`).
pub trait Renderer {
    fn width_px(&self) -> f64;
    fn height_px(&self) -> f64;
    fn dpi(&self) -> f64;

    /// Returns `true` for vector backends (PDF/SVG) that support embedded rasterized layers.
    fn is_vector(&self) -> bool {
        false
    }

    /// Clears the entire canvas to `color` (including `Color::TRANSPARENT`).
    fn clear(&mut self, color: Color) -> Result<()>;

    /// Draws an arbitrary vector path with optional fill and/or stroke.
    fn draw_path(&mut self, path: &Path, style: &PaintStyle) -> Result<()>;

    /// Draws a batch of homogeneous markers (raster backends cache alpha stamps).
    fn draw_markers(&mut self, batch: &MarkerBatch) -> Result<()>;

    /// Draws an RGBA8 (straight, row-major top-to-bottom) image into `dst`.
    fn draw_image(
        &mut self,
        dst: Bbox,
        width: u32,
        height: u32,
        rgba: &[u8],
        nearest: bool,
    ) -> Result<()>;

    /// Draws a shaped text run. Vector backends may emit native `<text>` or outlines;
    /// raster backends convert glyph outlines via `text_engine`.
    fn draw_text(&mut self, run: &TextRun, text_engine: &TextEngine) -> Result<()>;

    /// Pushes an axis-aligned clip rectangle (intersected with any active clip).
    fn push_clip(&mut self, rect: Bbox) -> Result<()>;

    /// Pops the most recently pushed clip rectangle.
    fn pop_clip(&mut self) -> Result<()>;

    /// Convenience helper that builds a rectangular [`Path`] and calls [`Renderer::draw_path`].
    fn draw_rect(&mut self, rect: Bbox, style: &PaintStyle) -> Result<()> {
        if !rect.is_valid() {
            return Ok(());
        }
        let path = Path::rect(rect);
        self.draw_path(&path, style)
    }

    /// Convenience helper that splits `points` on non-finite coordinates and calls [`Renderer::draw_path`].
    fn draw_polyline(&mut self, points: &[Point2], style: &PaintStyle) -> Result<()> {
        if points.len() < 2 {
            return Ok(());
        }
        let mut path = Path::with_capacity(points.len());
        let mut in_subpath = false;
        for &p in points {
            if !p.is_finite() {
                in_subpath = false;
                continue;
            }
            if !in_subpath {
                path.move_to(p);
                in_subpath = true;
            } else {
                path.line_to(p);
            }
        }
        if !path.is_empty() {
            self.draw_path(&path, style)?;
        }
        Ok(())
    }
}

/// Snaps a pixel coordinate for crisp axis-aligned strokes.
///
/// Odd rounded pixel widths snap to `.5` pixel centers; even widths snap to `.0` boundaries.
#[cfg(any(feature = "svg", feature = "raster"))]
#[inline]
pub(crate) fn snap_coord(v: f64, stroke_width_px: f64) -> f64 {
    let w_rounded = stroke_width_px.max(0.0).round() as i64;
    if w_rounded % 2 == 1 {
        v.floor() + 0.5
    } else {
        v.round()
    }
}

/// Validates dash intervals and duplicates odd-length patterns to an even pair count.
///
/// Returns `None` if empty, non-finite, or containing any interval `<= 0.0`.
#[cfg(any(feature = "svg", feature = "raster", feature = "pdf"))]
pub(crate) fn sanitize_dash_intervals(dash: &[f64]) -> Option<Vec<f64>> {
    if dash.is_empty() || !dash.iter().all(|&d| d.is_finite() && d > 0.0) {
        return None;
    }
    let mut out = dash.to_vec();
    if out.len() % 2 == 1 {
        let len = out.len();
        out.extend_from_within(..len);
    }
    Some(out)
}

/// Renders a pre-computed [`ResolvedLayout`] using exact Matplotlib Z-order:
/// clear figure background → axes background → major grid → clipped `PlotItem`s
/// (stably sorted by `zorder`) → spines → major & minor ticks & labels & offset texts →
/// title/xlabel/ylabel → legend.
pub fn draw_layout(
    figure: &Figure,
    layout: &ResolvedLayout,
    text_engine: &TextEngine,
    renderer: &mut dyn Renderer,
) -> Result<()> {
    // 1. Clear figure background (supports Color::TRANSPARENT properly).
    renderer.clear(figure.get_facecolor())?;

    let grid_style =
        PaintStyle::stroke(Color::GRID_GRAY.with_alpha(0.6), 0.75).with_pixel_snap(true);
    let legend_bg = PaintStyle::fill(Color::WHITE.with_alpha(0.88))
        .with_stroke(Color::GRID_GRAY, 0.8)
        .with_pixel_snap(true);

    for ax in &layout.axes {
        let pb = ax.plot_bbox;

        // 2. Axes background (skip redundant fill when matching figure facecolor).
        if ax.facecolor != figure.get_facecolor() && ax.facecolor.a > 0 {
            renderer.draw_rect(pb, &PaintStyle::fill(ax.facecolor))?;
        }

        // 3. Major grid (behind data items, pixel-snapped).
        if ax.show_grid {
            let mut g_style = grid_style.clone();
            g_style.stroke_width_px = ax.grid_width_px;
            for tick in &ax.x_ticks {
                renderer.draw_polyline(
                    &[
                        Point2::new(tick.pos_px, pb.y0),
                        Point2::new(tick.pos_px, pb.y1),
                    ],
                    &g_style,
                )?;
            }
            for tick in &ax.y_ticks {
                renderer.draw_polyline(
                    &[
                        Point2::new(pb.x0, tick.pos_px),
                        Point2::new(pb.x1, tick.pos_px),
                    ],
                    &g_style,
                )?;
            }
        }

        // 4. Unified PlotItems sorted stably by zorder + data annotations (strictly clipped to plot_bbox).
        renderer.push_clip(pb)?;
        for item in &ax.items {
            match item {
                ResolvedItem::Path { path, style } => renderer.draw_path(path, style)?,
                ResolvedItem::Markers(batch) => {
                    #[cfg(feature = "raster")]
                    if batch.rasterized && renderer.is_vector() {
                        if let Some((dst, w, h, rgba)) =
                            crate::render::raster::rasterize_markers_to_rgba(pb, batch)
                        {
                            renderer.draw_image(dst, w, h, &rgba, true)?;
                        }
                        continue;
                    }
                    renderer.draw_markers(batch)?;
                }
                ResolvedItem::Image {
                    dst,
                    width,
                    height,
                    rgba,
                    nearest,
                } => renderer.draw_image(*dst, *width, *height, rgba, *nearest)?,
            }
        }
        for ann in &ax.annotations {
            renderer.draw_text(ann, text_engine)?;
        }
        renderer.pop_clip()?;

        // 5. Spines (crisp pixel-snapped border around plot_bbox).
        let spine_style = PaintStyle::stroke(Color::BLACK, ax.spine_width_px).with_pixel_snap(true);
        renderer.draw_rect(pb, &spine_style)?;

        // 6. Outward major ticks, minor ticks, tick labels, and offset texts.
        let minor_len = ax.tick_len_px * 0.55;
        for &pos_px in &ax.x_minor_ticks {
            renderer.draw_polyline(
                &[
                    Point2::new(pos_px, pb.y1),
                    Point2::new(pos_px, pb.y1 + minor_len),
                ],
                &spine_style,
            )?;
        }
        for &pos_px in &ax.y_minor_ticks {
            renderer.draw_polyline(
                &[
                    Point2::new(pb.x0 - minor_len, pos_px),
                    Point2::new(pb.x0, pos_px),
                ],
                &spine_style,
            )?;
        }
        for tick in &ax.x_ticks {
            renderer.draw_polyline(
                &[
                    Point2::new(tick.pos_px, pb.y1),
                    Point2::new(tick.pos_px, pb.y1 + ax.tick_len_px),
                ],
                &spine_style,
            )?;
            renderer.draw_text(&tick.label, text_engine)?;
        }
        for tick in &ax.y_ticks {
            renderer.draw_polyline(
                &[
                    Point2::new(pb.x0 - ax.tick_len_px, tick.pos_px),
                    Point2::new(pb.x0, tick.pos_px),
                ],
                &spine_style,
            )?;
            renderer.draw_text(&tick.label, text_engine)?;
        }
        if let Some(ref xo) = ax.x_offset_text {
            renderer.draw_text(xo, text_engine)?;
        }
        if let Some(ref yo) = ax.y_offset_text {
            renderer.draw_text(yo, text_engine)?;
        }

        // 6b. Optional colorbar attached to the right side of the axes.
        if let Some(ref cb) = ax.colorbar {
            renderer.draw_image(cb.bar_bbox, 1, cb.gradient_height, &cb.gradient_rgba, false)?;
            let cb_spine =
                PaintStyle::stroke(Color::BLACK, cb.spine_width_px).with_pixel_snap(true);
            renderer.draw_rect(cb.bar_bbox, &cb_spine)?;
            let cb_minor_len = cb.tick_len_px * 0.55;
            for &pos_px in &cb.minor_ticks {
                renderer.draw_polyline(
                    &[
                        Point2::new(cb.bar_bbox.x1, pos_px),
                        Point2::new(cb.bar_bbox.x1 + cb_minor_len, pos_px),
                    ],
                    &cb_spine,
                )?;
            }
            for tick in &cb.ticks {
                renderer.draw_polyline(
                    &[
                        Point2::new(cb.bar_bbox.x1, tick.pos_px),
                        Point2::new(cb.bar_bbox.x1 + cb.tick_len_px, tick.pos_px),
                    ],
                    &cb_spine,
                )?;
                renderer.draw_text(&tick.label, text_engine)?;
            }
            if let Some(ref off) = cb.offset_text {
                renderer.draw_text(off, text_engine)?;
            }
            if let Some(ref label) = cb.label {
                renderer.draw_text(label, text_engine)?;
            }
        }

        // 7. Title, xlabel, ylabel.
        if let Some(ref title) = ax.title {
            renderer.draw_text(title, text_engine)?;
        }
        if let Some(ref xl) = ax.xlabel {
            renderer.draw_text(xl, text_engine)?;
        }
        if let Some(ref yl) = ax.ylabel {
            renderer.draw_text(yl, text_engine)?;
        }

        // 8. Legend (line, marker, or patch swatch per item type).
        if let Some(ref legend) = ax.legend {
            renderer.draw_rect(legend.box_bbox, &legend_bg)?;
            for entry in &legend.entries {
                match &entry.swatch {
                    LegendSwatch::Line { p0, p1, style } => {
                        renderer.draw_polyline(&[*p0, *p1], style)?;
                    }
                    LegendSwatch::Marker {
                        marker,
                        center,
                        radius_px,
                        fill,
                        stroke,
                        stroke_width_px,
                    } => {
                        renderer.draw_markers(&MarkerBatch {
                            marker: *marker,
                            instances: vec![MarkerInstance {
                                x: center.x as f32,
                                y: center.y as f32,
                                radius_px: *radius_px as f32,
                                fill: *fill,
                                stroke: *stroke,
                                stroke_width_px: *stroke_width_px as f32,
                            }],
                            rasterized: false,
                        })?;
                    }
                    LegendSwatch::Patch { rect, style } => {
                        renderer.draw_rect(*rect, style)?;
                    }
                }
                renderer.draw_text(&entry.label, text_engine)?;
            }
        }
    }

    // 9. Optional centered figure-level super-title.
    if let Some(ref st) = layout.suptitle {
        renderer.draw_text(st, text_engine)?;
    }

    Ok(())
}
