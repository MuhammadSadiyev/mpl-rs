//! Figure container, subplot management, and resolved layout types.

mod colorbar;
mod layout;
mod legend;

pub use layout::compute_layout;

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::axes::{Axes, AxesId};
use crate::color::Color;
use crate::geom::{Bbox, Path, Point2, ViewportTransform};
use crate::plot::Marker;
use crate::render::{MarkerBatch, PaintStyle};
use crate::scale::ScaleKind;
use crate::text::{TextEngine, TextRun};
use crate::{Error, Result};

#[cfg(feature = "pdf")]
use crate::render::pdf::{PdfOptions, PdfRenderer};
#[cfg(feature = "raster")]
use crate::render::raster::{PngOptions, RasterRenderer};
#[cfg(feature = "svg")]
use crate::render::svg::{SvgRenderer, SvgTextMode};

static NEXT_FIG_ID: AtomicU64 = AtomicU64::new(1);

/// Subplot grid span `(rows, cols, row_start..row_end, col_start..col_end)` (0-based half-open).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubplotSlot {
    pub rows: usize,
    pub cols: usize,
    pub row_start: usize,
    pub row_end: usize,
    pub col_start: usize,
    pub col_end: usize,
}

/// Top-level lifetime-free, thread-safe (`Send + Sync + 'static`) figure container.
#[derive(Debug, Clone)]
pub struct Figure {
    id: u64,
    width_in: f64,
    height_in: f64,
    dpi: f64,
    facecolor: Color,
    suptitle: Option<String>,
    suptitle_size_pt: f64,
    subplots: Vec<(SubplotSlot, Axes)>,
}

impl Default for Figure {
    fn default() -> Self {
        Self::new()
    }
}

impl Figure {
    /// Creates a new figure (`8.0 x 5.0` inches at `100.0` DPI).
    pub fn new() -> Self {
        Self {
            id: NEXT_FIG_ID.fetch_add(1, Ordering::Relaxed),
            width_in: 8.0,
            height_in: 5.0,
            dpi: 100.0,
            facecolor: Color::WHITE,
            suptitle: None,
            suptitle_size_pt: 14.0,
            subplots: Vec::new(),
        }
    }

    pub fn size_inches(mut self, width_in: f64, height_in: f64) -> Self {
        self.width_in = width_in;
        self.height_in = height_in;
        self
    }

    pub fn dpi(mut self, dpi: f64) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn facecolor(mut self, color: Color) -> Self {
        self.facecolor = color;
        self
    }

    /// Sets a centered figure-level super-title above all subplot titles.
    pub fn suptitle(&mut self, title: impl Into<String>) -> &mut Self {
        self.suptitle = Some(title.into());
        self
    }

    /// Builder-style setter for the centered figure-level super-title.
    pub fn with_suptitle(mut self, title: impl Into<String>) -> Self {
        self.suptitle = Some(title.into());
        self
    }

    #[inline]
    pub fn suptitle_text(&self) -> Option<&str> {
        self.suptitle.as_deref()
    }

    #[inline]
    pub fn suptitle_size_pt(&self) -> f64 {
        self.suptitle_size_pt
    }

    /// Adds a subplot at `(rows, cols, index)` (1-based) and validates the grid specification.
    pub fn try_add_subplot(&mut self, rows: usize, cols: usize, index: usize) -> Result<AxesId> {
        let total = rows.checked_mul(cols).unwrap_or(0);
        if rows == 0 || cols == 0 || index == 0 || index > total {
            return Err(Error::InvalidSubplot { rows, cols, index });
        }
        let zero = index - 1;
        let r = zero / cols;
        let c = zero % cols;
        let id = AxesId {
            fig_id: self.id,
            index: self.subplots.len(),
        };
        self.subplots.push((
            SubplotSlot {
                rows,
                cols,
                row_start: r,
                row_end: r + 1,
                col_start: c,
                col_end: c + 1,
            },
            Axes::new(),
        ));
        Ok(id)
    }

    /// Adds a subplot at `(rows, cols, index)` (1-based), panicking on invalid grid parameters.
    pub fn add_subplot(&mut self, rows: usize, cols: usize, index: usize) -> AxesId {
        self.try_add_subplot(rows, cols, index)
            .expect("invalid subplot specification")
    }

    /// Adds a spanning subplot occupying `row_span` × `col_span` (0-based half-open)
    /// on a `(rows, cols)` GridSpec grid.
    pub fn try_add_subplot_span(
        &mut self,
        rows: usize,
        cols: usize,
        row_span: Range<usize>,
        col_span: Range<usize>,
    ) -> Result<AxesId> {
        if rows == 0
            || cols == 0
            || row_span.start >= row_span.end
            || row_span.end > rows
            || col_span.start >= col_span.end
            || col_span.end > cols
        {
            return Err(Error::InvalidSubplotSpan {
                rows,
                cols,
                row_start: row_span.start,
                row_end: row_span.end,
                col_start: col_span.start,
                col_end: col_span.end,
            });
        }
        let id = AxesId {
            fig_id: self.id,
            index: self.subplots.len(),
        };
        self.subplots.push((
            SubplotSlot {
                rows,
                cols,
                row_start: row_span.start,
                row_end: row_span.end,
                col_start: col_span.start,
                col_end: col_span.end,
            },
            Axes::new(),
        ));
        Ok(id)
    }

    /// Adds a spanning subplot, panicking on invalid grid span parameters.
    pub fn add_subplot_span(
        &mut self,
        rows: usize,
        cols: usize,
        row_span: Range<usize>,
        col_span: Range<usize>,
    ) -> AxesId {
        self.try_add_subplot_span(rows, cols, row_span, col_span)
            .expect("invalid subplot span specification")
    }

    /// Returns a mutable reference to the axes identified by `id`, or `Err(Error::InvalidAxesId)`.
    pub fn try_axes_mut(&mut self, id: AxesId) -> Result<&mut Axes> {
        if id.fig_id != self.id {
            return Err(Error::InvalidAxesId);
        }
        self.subplots
            .get_mut(id.index)
            .map(|(_, ax)| ax)
            .ok_or(Error::InvalidAxesId)
    }

    /// Returns a mutable reference to the axes identified by `id`, panicking if invalid.
    pub fn axes_mut(&mut self, id: AxesId) -> &mut Axes {
        self.try_axes_mut(id)
            .expect("invalid AxesId for this Figure")
    }

    /// Mutates the axes identified by `id` via a scoped closure.
    pub fn try_with_axes<R>(&mut self, id: AxesId, f: impl FnOnce(&mut Axes) -> R) -> Result<R> {
        let ax = self.try_axes_mut(id)?;
        Ok(f(ax))
    }

    /// Mutates the axes identified by `id` via a scoped closure, panicking if invalid.
    pub fn with_axes<R>(&mut self, id: AxesId, f: impl FnOnce(&mut Axes) -> R) -> R {
        f(self.axes_mut(id))
    }

    #[inline]
    pub fn width_in(&self) -> f64 {
        self.width_in
    }

    #[inline]
    pub fn height_in(&self) -> f64 {
        self.height_in
    }

    #[inline]
    pub fn get_dpi(&self) -> f64 {
        self.dpi
    }

    #[inline]
    pub fn width_px(&self) -> f64 {
        self.width_in * self.dpi
    }

    #[inline]
    pub fn height_px(&self) -> f64 {
        self.height_in * self.dpi
    }

    #[inline]
    pub fn get_facecolor(&self) -> Color {
        self.facecolor
    }

    #[inline]
    pub fn subplots(&self) -> &[(SubplotSlot, Axes)] {
        &self.subplots
    }

    /// Computes the complete pixel-space layout without mutating `self`.
    pub fn compute_layout(&self, text_engine: &TextEngine) -> Result<ResolvedLayout> {
        compute_layout(self, text_engine)
    }

    /// Renders this figure to PNG bytes using the provided `TextEngine`.
    #[cfg(feature = "raster")]
    pub fn render_png_bytes(&self, text_engine: &TextEngine) -> Result<Vec<u8>> {
        self.render_png_bytes_with_options(text_engine, &PngOptions::default())
    }

    /// Renders this figure to PNG bytes with custom [`PngOptions`].
    #[cfg(feature = "raster")]
    pub fn render_png_bytes_with_options(
        &self,
        text_engine: &TextEngine,
        options: &PngOptions,
    ) -> Result<Vec<u8>> {
        let layout = self.compute_layout(text_engine)?;
        let w = layout.width_px.round().max(1.0) as u32;
        let h = layout.height_px.round().max(1.0) as u32;
        let mut renderer = RasterRenderer::new(w, h, layout.dpi)?;
        crate::render::draw_layout(self, &layout, text_engine, &mut renderer)?;
        renderer.encode_png_with_options(options)
    }

    /// Renders and saves this figure as a PNG file using the bundled DejaVu Sans font.
    #[cfg(all(feature = "raster", feature = "bundled-font"))]
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        self.save_png_with_options(path, &PngOptions::default())
    }

    /// Renders and saves this figure as a PNG file with custom [`PngOptions`].
    #[cfg(all(feature = "raster", feature = "bundled-font"))]
    pub fn save_png_with_options(
        &self,
        path: impl AsRef<std::path::Path>,
        options: &PngOptions,
    ) -> Result<()> {
        let engine = TextEngine::bundled();
        let bytes = self.render_png_bytes_with_options(&engine, options)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Renders this figure to an SVG XML string using the provided `TextEngine` and text mode.
    #[cfg(feature = "svg")]
    pub fn render_svg_string(&self, text_engine: &TextEngine, mode: SvgTextMode) -> Result<String> {
        let layout = self.compute_layout(text_engine)?;
        let mut renderer =
            SvgRenderer::new(layout.width_px, layout.height_px, layout.dpi)?.with_text_mode(mode);
        crate::render::draw_layout(self, &layout, text_engine, &mut renderer)?;
        Ok(renderer.finish())
    }

    /// Renders and saves this figure as an SVG file using the bundled DejaVu Sans font.
    #[cfg(all(feature = "svg", feature = "bundled-font"))]
    pub fn save_svg(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let engine = TextEngine::bundled();
        let svg = self.render_svg_string(&engine, SvgTextMode::Text)?;
        std::fs::write(path, svg.as_bytes())?;
        Ok(())
    }

    /// Renders this figure to PDF bytes using the provided `TextEngine` and [`PdfOptions`].
    #[cfg(feature = "pdf")]
    pub fn render_pdf_bytes(
        &self,
        text_engine: &TextEngine,
        options: &PdfOptions,
    ) -> Result<Vec<u8>> {
        let layout = self.compute_layout(text_engine)?;
        let mut renderer = PdfRenderer::new(layout.width_px, layout.height_px, layout.dpi)?
            .with_options(options.clone());
        crate::render::draw_layout(self, &layout, text_engine, &mut renderer)?;
        Ok(renderer.finish())
    }

    /// Renders this figure to PDF bytes using the bundled DejaVu Sans font and default options.
    #[cfg(all(feature = "pdf", feature = "bundled-font"))]
    pub fn render_pdf(&self) -> Result<Vec<u8>> {
        let engine = TextEngine::bundled();
        self.render_pdf_bytes(&engine, &PdfOptions::default())
    }

    /// Renders this figure to PDF bytes using the bundled DejaVu Sans font and custom options.
    #[cfg(all(feature = "pdf", feature = "bundled-font"))]
    pub fn render_pdf_with_options(&self, options: &PdfOptions) -> Result<Vec<u8>> {
        let engine = TextEngine::bundled();
        self.render_pdf_bytes(&engine, options)
    }

    /// Renders and saves this figure as a PDF file using the bundled DejaVu Sans font.
    #[cfg(all(feature = "pdf", feature = "bundled-font"))]
    pub fn save_pdf(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.render_pdf()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Renders and saves this figure as a PDF file with custom [`PdfOptions`].
    #[cfg(all(feature = "pdf", feature = "bundled-font"))]
    pub fn save_pdf_with_options(
        &self,
        path: impl AsRef<std::path::Path>,
        options: &PdfOptions,
    ) -> Result<()> {
        let bytes = self.render_pdf_with_options(options)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
    /// Saves this figure by inferring the output format from the file extension
    /// (`.png`, `.svg`, or `.pdf`, case-insensitive).
    #[cfg(feature = "bundled-font")]
    pub fn savefig(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "png" => {
                #[cfg(feature = "raster")]
                {
                    self.save_png(path)
                }
                #[cfg(not(feature = "raster"))]
                {
                    Err(Error::Render(
                        "PNG output requires the `raster` feature".to_string(),
                    ))
                }
            }
            "svg" => {
                #[cfg(feature = "svg")]
                {
                    self.save_svg(path)
                }
                #[cfg(not(feature = "svg"))]
                {
                    Err(Error::Render(
                        "SVG output requires the `svg` feature".to_string(),
                    ))
                }
            }
            "pdf" => {
                #[cfg(feature = "pdf")]
                {
                    self.save_pdf(path)
                }
                #[cfg(not(feature = "pdf"))]
                {
                    Err(Error::Render(
                        "PDF output requires the `pdf` feature".to_string(),
                    ))
                }
            }
            _ => Err(Error::Render(format!(
                "unsupported output extension '.{ext}' (expected .png, .svg, or .pdf)"
            ))),
        }
    }
}

/// A resolved tick mark and formatted label run in display pixel coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedTick {
    pub value: f64,
    pub pos_px: f64,
    pub label: TextRun,
}

/// A resolved drawable item in display pixel coordinates (sorted stably by `zorder`).
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedItem {
    Path {
        path: Path,
        style: PaintStyle,
    },
    Markers(MarkerBatch),
    Image {
        dst: Bbox,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        nearest: bool,
    },
}

/// A resolved vertical colorbar positioned to the right of a subplot.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedColorbar {
    pub bar_bbox: Bbox,
    pub gradient_rgba: Vec<u8>,
    pub gradient_height: u32,
    pub ticks: Vec<ResolvedTick>,
    pub minor_ticks: Vec<f64>,
    pub offset_text: Option<TextRun>,
    pub label: Option<TextRun>,
    pub tick_len_px: f64,
    pub spine_width_px: f64,
}

/// Visual legend swatch matching the originating [`PlotItem`](crate::plot::PlotItem) type.
#[derive(Debug, Clone, PartialEq)]
pub enum LegendSwatch {
    Line {
        p0: Point2,
        p1: Point2,
        style: PaintStyle,
    },
    Marker {
        marker: Marker,
        center: Point2,
        radius_px: f64,
        fill: Color,
        stroke: Option<Color>,
        stroke_width_px: f64,
    },
    Patch {
        rect: Bbox,
        style: PaintStyle,
    },
}

/// A single entry inside a resolved legend box.
#[derive(Debug, Clone, PartialEq)]
pub struct LegendEntry {
    pub swatch: LegendSwatch,
    pub label: TextRun,
}

/// A resolved legend box positioned inside a subplot.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLegend {
    pub box_bbox: Bbox,
    pub entries: Vec<LegendEntry>,
}

/// All pixel-space geometry, ticks, labels, resolved items, and legend for one subplot.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAxes {
    pub plot_bbox: Bbox,
    /// Viewport transform mapping **scaled** axis coordinates to display pixels.
    pub viewport: ViewportTransform,
    /// Resolved data-space limits (pre-scale, useful for inspecting autoscale/sticky zero/log defaults).
    pub data_xlim: (f64, f64),
    pub data_ylim: (f64, f64),
    pub x_scale: ScaleKind,
    pub y_scale: ScaleKind,
    pub facecolor: Color,
    pub show_grid: bool,
    pub tick_len_px: f64,
    pub spine_width_px: f64,
    pub grid_width_px: f64,
    pub x_ticks: Vec<ResolvedTick>,
    pub y_ticks: Vec<ResolvedTick>,
    pub x_minor_ticks: Vec<f64>,
    pub y_minor_ticks: Vec<f64>,
    pub x_offset_text: Option<TextRun>,
    pub y_offset_text: Option<TextRun>,
    pub title: Option<TextRun>,
    pub xlabel: Option<TextRun>,
    pub ylabel: Option<TextRun>,
    pub items: Vec<ResolvedItem>,
    pub annotations: Vec<TextRun>,
    pub colorbar: Option<ResolvedColorbar>,
    pub legend: Option<ResolvedLegend>,
}

/// Complete resolved layout produced by [`compute_layout`] (detached from drawing).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLayout {
    pub width_px: f64,
    pub height_px: f64,
    pub dpi: f64,
    pub facecolor: Color,
    pub suptitle: Option<TextRun>,
    pub axes: Vec<ResolvedAxes>,
}

impl ResolvedLayout {
    /// Returns `(name, display_bbox)` for every text element across all subplots.
    pub fn all_text_bboxes(&self, text_engine: &TextEngine) -> Vec<(String, Bbox)> {
        let session = text_engine.session();
        let mut out = Vec::new();
        if let Some(ref st) = self.suptitle {
            out.push(("figure.suptitle".to_string(), session.layout_run(st).bbox));
        }
        for (idx, ax) in self.axes.iter().enumerate() {
            if let Some(ref t) = ax.title {
                out.push((format!("ax{idx}.title"), session.layout_run(t).bbox));
            }
            if let Some(ref xl) = ax.xlabel {
                out.push((format!("ax{idx}.xlabel"), session.layout_run(xl).bbox));
            }
            if let Some(ref yl) = ax.ylabel {
                out.push((format!("ax{idx}.ylabel"), session.layout_run(yl).bbox));
            }
            if let Some(ref xo) = ax.x_offset_text {
                out.push((format!("ax{idx}.x_offset"), session.layout_run(xo).bbox));
            }
            if let Some(ref yo) = ax.y_offset_text {
                out.push((format!("ax{idx}.y_offset"), session.layout_run(yo).bbox));
            }
            for (ti, tick) in ax.x_ticks.iter().enumerate() {
                out.push((
                    format!("ax{idx}.x_tick[{ti}]"),
                    session.layout_run(&tick.label).bbox,
                ));
            }
            for (ti, tick) in ax.y_ticks.iter().enumerate() {
                out.push((
                    format!("ax{idx}.y_tick[{ti}]"),
                    session.layout_run(&tick.label).bbox,
                ));
            }
            for (ai, ann) in ax.annotations.iter().enumerate() {
                out.push((format!("ax{idx}.text[{ai}]"), session.layout_run(ann).bbox));
            }
            if let Some(ref cb) = ax.colorbar {
                for (ti, tick) in cb.ticks.iter().enumerate() {
                    out.push((
                        format!("ax{idx}.cb_tick[{ti}]"),
                        session.layout_run(&tick.label).bbox,
                    ));
                }
                if let Some(ref off) = cb.offset_text {
                    out.push((format!("ax{idx}.cb_offset"), session.layout_run(off).bbox));
                }
                if let Some(ref lbl) = cb.label {
                    out.push((format!("ax{idx}.cb_label"), session.layout_run(lbl).bbox));
                }
            }
            if let Some(ref legend) = ax.legend {
                for (li, entry) in legend.entries.iter().enumerate() {
                    out.push((
                        format!("ax{idx}.legend[{li}]"),
                        session.layout_run(&entry.label).bbox,
                    ));
                }
            }
        }
        out
    }
}
