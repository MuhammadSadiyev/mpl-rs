//! Scientific 2D plot items (`Line2D`, `ScatterPlot`, `BarPlot`, `FillBetweenPlot`),
//! histogram binning, and unified `PlotItem` with `zorder`.

use crate::color::{Color, Colormap, Normalize};
use crate::data::DataSeries;
use crate::text::{HAlign, VAlign};

/// Stroke dash pattern presets (lengths in typographic points, scaled via `pt_to_px`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineStyle {
    #[default]
    Solid,
    Dashed,
    Dotted,
    DashDot,
}

impl LineStyle {
    /// Returns the dash interval sequence in typographic points, or `None` for solid lines.
    #[inline]
    pub const fn dash_pt(self) -> Option<&'static [f64]> {
        match self {
            LineStyle::Solid => None,
            LineStyle::Dashed => Some(&[4.5, 2.5]),
            LineStyle::Dotted => Some(&[1.2, 2.2]),
            LineStyle::DashDot => Some(&[5.0, 2.0, 1.2, 2.0]),
        }
    }
}

/// Marker glyph shape for [`ScatterPlot`] and legend swatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Marker {
    #[default]
    Circle,
    Square,
    TriangleUp,
    Cross,
}

/// Bar chart orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BarOrientation {
    #[default]
    Vertical,
    Horizontal,
}

/// Histogram binning strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bins {
    Count(usize),
    #[default]
    Auto,
}

/// Result of [`compute_histogram`], ready to feed directly into `BarPlot`.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramResult {
    pub centers: Vec<f64>,
    pub heights: Vec<f64>,
    pub edges: Vec<f64>,
    pub bin_width: f64,
}

/// Computes a histogram over finite values in `data` (`NaN`/`±Inf` are filtered out).
///
/// For [`Bins::Auto`], uses `max(Sturges, Freedman–Diaconis)` clamped to `1..=200`.
/// When `density` is `true`, heights are normalized so `sum(heights[i] * bin_width) == 1.0`.
pub fn compute_histogram(data: &[f64], bins: Bins, density: bool) -> HistogramResult {
    let mut vals: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return HistogramResult {
            centers: Vec::new(),
            heights: Vec::new(),
            edges: Vec::new(),
            bin_width: 0.0,
        };
    }

    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    let lo = vals[0];
    let hi = vals[n - 1];
    let span = hi - lo;

    if span <= 0.0 || !span.is_finite() {
        let bw = 1.0;
        let h = if density { 1.0 / bw } else { n as f64 };
        return HistogramResult {
            centers: vec![lo],
            heights: vec![h],
            edges: vec![lo - 0.5, lo + 0.5],
            bin_width: bw,
        };
    }

    let n_bins = match bins {
        Bins::Count(k) => k.max(1),
        Bins::Auto => {
            let sturges = ((n as f64).log2().ceil() as usize).saturating_add(1);
            let q25 = percentile_sorted(&vals, 0.25);
            let q75 = percentile_sorted(&vals, 0.75);
            let iqr = q75 - q25;
            let fd = if iqr > 0.0 {
                let h_fd = 2.0 * iqr * (n as f64).powf(-1.0 / 3.0);
                if h_fd > 0.0 && h_fd.is_finite() {
                    (span / h_fd).ceil().min(200.0) as usize
                } else {
                    sturges
                }
            } else {
                sturges
            };
            sturges.max(fd).clamp(1, 200)
        }
    };

    let bin_width = span / n_bins as f64;
    let mut counts = vec![0usize; n_bins];
    for &v in &vals {
        let mut idx = ((v - lo) / bin_width).floor() as isize;
        if idx < 0 {
            idx = 0;
        } else if idx >= n_bins as isize {
            idx = (n_bins - 1) as isize;
        }
        counts[idx as usize] += 1;
    }

    let edges: Vec<f64> = (0..=n_bins).map(|i| lo + i as f64 * bin_width).collect();
    let centers: Vec<f64> = (0..n_bins)
        .map(|i| lo + (i as f64 + 0.5) * bin_width)
        .collect();
    let norm = if density {
        1.0 / (n as f64 * bin_width)
    } else {
        1.0
    };
    let heights: Vec<f64> = counts.into_iter().map(|c| c as f64 * norm).collect();

    HistogramResult {
        centers,
        heights,
        edges,
        bin_width,
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = idx - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// A 2D polyline series owned by an [`Axes`](crate::axes::Axes).
#[derive(Debug, Clone)]
pub struct Line2D {
    pub x: DataSeries,
    pub y: DataSeries,
    pub color: Color,
    pub linewidth_pt: f64,
    pub linestyle: LineStyle,
    pub label: Option<String>,
    pub zorder: f32,
}

impl Line2D {
    /// Creates a new `Line2D` with default `1.5 pt` solid styling and `zorder = 2.0`.
    pub fn new(x: DataSeries, y: DataSeries, color: Color) -> Self {
        Self {
            x,
            y,
            color,
            linewidth_pt: 1.5,
            linestyle: LineStyle::Solid,
            label: None,
            zorder: 2.0,
        }
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        self.color = color;
        self
    }

    pub fn linewidth(&mut self, width_pt: f64) -> &mut Self {
        self.linewidth_pt = width_pt;
        self
    }

    pub fn linestyle(&mut self, style: LineStyle) -> &mut Self {
        self.linestyle = style;
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.color = self.color.with_alpha(alpha);
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// A 2D scatter plot supporting per-point sizes (`pt²`), colormapped scalar values,
/// markers, alpha, and optional edge strokes.
#[derive(Debug, Clone)]
pub struct ScatterPlot {
    pub x: DataSeries,
    pub y: DataSeries,
    pub marker: Marker,
    /// Uniform marker area in typographic points squared (`pt²`), matching Matplotlib `s`.
    pub size_pt2: f64,
    /// Optional per-point marker areas in `pt²`.
    pub sizes: Option<DataSeries>,
    pub color: Color,
    /// Optional per-point scalar values mapped via `colormap` + `norm`.
    pub values: Option<DataSeries>,
    pub colormap: Colormap,
    pub norm: Normalize,
    pub alpha: f32,
    pub edgecolor: Option<Color>,
    pub edgewidth_pt: f64,
    pub label: Option<String>,
    pub zorder: f32,
    /// When `true` (and the `raster` feature is enabled), vector backends (PDF/SVG)
    /// rasterize this scatter layer into an embedded transparent PNG/image layer while
    /// keeping axes, ticks, text, and colorbars fully vector.
    pub rasterized: bool,
}

impl ScatterPlot {
    pub fn new(x: DataSeries, y: DataSeries, color: Color) -> Self {
        Self {
            x,
            y,
            marker: Marker::Circle,
            size_pt2: 25.0,
            sizes: None,
            color,
            values: None,
            colormap: Colormap::viridis(),
            norm: Normalize::linear(),
            alpha: 1.0,
            edgecolor: None,
            edgewidth_pt: 0.5,
            label: None,
            zorder: 2.5,
            rasterized: false,
        }
    }

    pub fn marker(&mut self, marker: Marker) -> &mut Self {
        self.marker = marker;
        self
    }

    pub fn size(&mut self, area_pt2: f64) -> &mut Self {
        self.size_pt2 = area_pt2;
        self.sizes = None;
        self
    }

    pub fn sizes(&mut self, areas_pt2: impl Into<DataSeries>) -> &mut Self {
        self.sizes = Some(areas_pt2.into());
        self
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        self.color = color;
        self
    }

    pub fn values(&mut self, values: impl Into<DataSeries>) -> &mut Self {
        self.values = Some(values.into());
        self
    }

    pub fn colormap(&mut self, cmap: Colormap) -> &mut Self {
        self.colormap = cmap;
        self
    }

    pub fn norm(&mut self, norm: Normalize) -> &mut Self {
        self.norm = norm;
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.alpha = alpha.clamp(0.0, 1.0);
        self
    }

    pub fn edgecolor(&mut self, color: Color) -> &mut Self {
        self.edgecolor = Some(color);
        self
    }

    pub fn edgewidth(&mut self, width_pt: f64) -> &mut Self {
        self.edgewidth_pt = width_pt;
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }

    pub fn rasterized(&mut self, enabled: bool) -> &mut Self {
        self.rasterized = enabled;
        self
    }
}

/// Vertical or horizontal bar chart series (also used internally by `Axes::hist`).
#[derive(Debug, Clone)]
pub struct BarPlot {
    pub orientation: BarOrientation,
    pub positions: DataSeries,
    pub extents: DataSeries,
    pub base: Option<DataSeries>,
    pub base_scalar: f64,
    pub thickness: f64,
    pub color: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth_pt: f64,
    pub alpha: f32,
    pub label: Option<String>,
    pub zorder: f32,
}

impl BarPlot {
    pub fn new(
        orientation: BarOrientation,
        positions: DataSeries,
        extents: DataSeries,
        color: Color,
    ) -> Self {
        Self {
            orientation,
            positions,
            extents,
            base: None,
            base_scalar: 0.0,
            thickness: 0.8,
            color,
            edgecolor: None,
            edgewidth_pt: 0.8,
            alpha: 1.0,
            label: None,
            zorder: 1.8,
        }
    }

    pub fn width(&mut self, w: f64) -> &mut Self {
        self.thickness = w;
        self
    }

    pub fn bottom(&mut self, bottoms: impl Into<DataSeries>) -> &mut Self {
        self.base = Some(bottoms.into());
        self
    }

    pub fn bottom_scalar(&mut self, bottom: f64) -> &mut Self {
        self.base = None;
        self.base_scalar = bottom;
        self
    }

    pub fn left(&mut self, lefts: impl Into<DataSeries>) -> &mut Self {
        self.base = Some(lefts.into());
        self
    }

    pub fn left_scalar(&mut self, left: f64) -> &mut Self {
        self.base = None;
        self.base_scalar = left;
        self
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        self.color = color;
        self
    }

    pub fn edgecolor(&mut self, color: Color) -> &mut Self {
        self.edgecolor = Some(color);
        self
    }

    pub fn edgewidth(&mut self, width_pt: f64) -> &mut Self {
        self.edgewidth_pt = width_pt;
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.alpha = alpha.clamp(0.0, 1.0);
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// Filled area between two curves `(x, y1)` and `(x, y2)`, splitting on `NaN`/`Inf`.
#[derive(Debug, Clone)]
pub struct FillBetweenPlot {
    pub x: DataSeries,
    pub y1: DataSeries,
    pub y2: DataSeries,
    pub color: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth_pt: f64,
    pub label: Option<String>,
    pub zorder: f32,
}

impl FillBetweenPlot {
    pub fn new(x: DataSeries, y1: DataSeries, y2: DataSeries, color: Color) -> Self {
        Self {
            x,
            y1,
            y2,
            color: color.with_alpha(0.3),
            edgecolor: None,
            edgewidth_pt: 1.0,
            label: None,
            zorder: 1.5,
        }
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        let a = self.color.a;
        self.color = Color::rgba(
            color.r,
            color.g,
            color.b,
            if color.a < 255 { color.a } else { a },
        );
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.color = self.color.with_alpha(alpha);
        self
    }

    pub fn edgecolor(&mut self, color: Color) -> &mut Self {
        self.edgecolor = Some(color);
        self
    }

    pub fn edgewidth(&mut self, width_pt: f64) -> &mut Self {
        self.edgewidth_pt = width_pt;
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// Resampling mode for [`ImagePlot`] (`imshow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Interpolation {
    #[default]
    Nearest,
    Bilinear,
}

/// Vertical origin placement for [`ImagePlot`] (`imshow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ImageOrigin {
    /// Row `0` sits at the top of the plot (default, matching Matplotlib).
    #[default]
    Upper,
    /// Row `0` sits at the bottom of the plot.
    Lower,
}

/// 2D row-major scalar raster grid rendered via `imshow` and `Renderer::draw_image`.
#[derive(Debug, Clone)]
pub struct ImagePlot {
    pub data: DataSeries,
    pub rows: usize,
    pub cols: usize,
    pub colormap: Colormap,
    pub norm: Normalize,
    pub interpolation: Interpolation,
    pub origin: ImageOrigin,
    /// Optional data-space extent `(x0, x1, y0, y1)`.
    pub extent: Option<(f64, f64, f64, f64)>,
    /// Color used for `NaN`/`Inf` or out-of-domain (`<= 0` under `LogNorm`) cells.
    pub bad_color: Color,
    pub alpha: f32,
    pub label: Option<String>,
    pub zorder: f32,
}

impl ImagePlot {
    pub fn new(data: DataSeries, rows: usize, cols: usize) -> Self {
        Self {
            data,
            rows,
            cols,
            colormap: Colormap::viridis(),
            norm: Normalize::linear(),
            interpolation: Interpolation::Nearest,
            origin: ImageOrigin::Upper,
            extent: None,
            bad_color: Color::TRANSPARENT,
            alpha: 1.0,
            label: None,
            zorder: 1.0,
        }
    }

    pub fn colormap(&mut self, cmap: Colormap) -> &mut Self {
        self.colormap = cmap;
        self
    }

    pub fn norm(&mut self, norm: Normalize) -> &mut Self {
        self.norm = norm;
        self
    }

    pub fn interpolation(&mut self, interp: Interpolation) -> &mut Self {
        self.interpolation = interp;
        self
    }

    pub fn origin(&mut self, origin: ImageOrigin) -> &mut Self {
        self.origin = origin;
        self
    }

    pub fn extent(&mut self, x0: f64, x1: f64, y0: f64, y1: f64) -> &mut Self {
        self.extent = Some((x0, x1, y0, y1));
        self
    }

    pub fn bad_color(&mut self, color: Color) -> &mut Self {
        self.bad_color = color;
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.alpha = alpha.clamp(0.0, 1.0);
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// Specification for a vertical colorbar attached to the right side of an [`Axes`](crate::axes::Axes).
#[derive(Debug, Clone)]
pub struct ColorbarSpec {
    pub colormap: Option<Colormap>,
    pub norm: Option<Normalize>,
    pub label: Option<String>,
    pub width_pt: f64,
    pub pad_pt: f64,
    pub tick_size_pt: Option<f64>,
    pub label_size_pt: Option<f64>,
}

impl Default for ColorbarSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl ColorbarSpec {
    pub fn new() -> Self {
        Self {
            colormap: None,
            norm: None,
            label: None,
            width_pt: 12.0,
            pad_pt: 6.0,
            tick_size_pt: None,
            label_size_pt: None,
        }
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn colormap(&mut self, cmap: Colormap) -> &mut Self {
        self.colormap = Some(cmap);
        self
    }

    pub fn norm(&mut self, norm: Normalize) -> &mut Self {
        self.norm = Some(norm);
        self
    }

    pub fn width_pt(&mut self, width_pt: f64) -> &mut Self {
        self.width_pt = width_pt;
        self
    }

    pub fn pad_pt(&mut self, pad_pt: f64) -> &mut Self {
        self.pad_pt = pad_pt;
        self
    }

    pub fn tick_size_pt(&mut self, size_pt: f64) -> &mut Self {
        self.tick_size_pt = Some(size_pt);
        self
    }

    pub fn label_size_pt(&mut self, size_pt: f64) -> &mut Self {
        self.label_size_pt = Some(size_pt);
        self
    }
}

/// Legend placement position inside a subplot's `plot_bbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LegendLoc {
    #[default]
    Best,
    UpperRight,
    UpperLeft,
    LowerRight,
    LowerLeft,
    UpperCenter,
    LowerCenter,
    CenterRight,
    CenterLeft,
}

/// Orientation axis for an infinite reference line (`axhline` / `axvline`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefLineAxis {
    Horizontal,
    Vertical,
}

/// Infinite horizontal or vertical reference line across `plot_bbox`.
#[derive(Debug, Clone)]
pub struct RefLine {
    pub axis: RefLineAxis,
    pub value: f64,
    pub color: Color,
    pub linewidth_pt: f64,
    pub linestyle: LineStyle,
    pub label: Option<String>,
    pub zorder: f32,
}

impl RefLine {
    pub fn horizontal(y: f64) -> Self {
        Self {
            axis: RefLineAxis::Horizontal,
            value: y,
            color: Color::BLACK,
            linewidth_pt: 1.2,
            linestyle: LineStyle::Solid,
            label: None,
            zorder: 2.2,
        }
    }

    pub fn vertical(x: f64) -> Self {
        Self {
            axis: RefLineAxis::Vertical,
            value: x,
            color: Color::BLACK,
            linewidth_pt: 1.2,
            linestyle: LineStyle::Solid,
            label: None,
            zorder: 2.2,
        }
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        self.color = color;
        self
    }

    pub fn linewidth(&mut self, width_pt: f64) -> &mut Self {
        self.linewidth_pt = width_pt;
        self
    }

    pub fn linestyle(&mut self, style: LineStyle) -> &mut Self {
        self.linestyle = style;
        self
    }

    pub fn alpha(&mut self, alpha: f32) -> &mut Self {
        self.color = self.color.with_alpha(alpha);
        self
    }

    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.label = Some(label.into());
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// Data-coordinate text annotation placed inside a subplot's `plot_bbox`.
#[derive(Debug, Clone)]
pub struct TextAnnotation {
    pub x: f64,
    pub y: f64,
    pub text: String,
    pub color: Color,
    pub fontsize_pt: f64,
    pub h_align: HAlign,
    pub v_align: VAlign,
    pub rotation_deg: f64,
    pub zorder: f32,
}

impl TextAnnotation {
    pub fn new(x: f64, y: f64, text: impl Into<String>) -> Self {
        Self {
            x,
            y,
            text: text.into(),
            color: Color::BLACK,
            fontsize_pt: 9.0,
            h_align: HAlign::Left,
            v_align: VAlign::Baseline,
            rotation_deg: 0.0,
            zorder: 3.5,
        }
    }

    pub fn color(&mut self, color: Color) -> &mut Self {
        self.color = color;
        self
    }

    pub fn fontsize(&mut self, size_pt: f64) -> &mut Self {
        self.fontsize_pt = size_pt;
        self
    }

    pub fn ha(&mut self, align: HAlign) -> &mut Self {
        self.h_align = align;
        self
    }

    pub fn va(&mut self, align: VAlign) -> &mut Self {
        self.v_align = align;
        self
    }

    pub fn rotation_deg(&mut self, deg: f64) -> &mut Self {
        self.rotation_deg = deg;
        self
    }

    pub fn zorder(&mut self, z: f32) -> &mut Self {
        self.zorder = z;
        self
    }
}

/// Unified plot item stored in [`Axes`](crate::axes::Axes) and sorted stably by `zorder`.
#[derive(Debug, Clone)]
pub enum PlotItem {
    Line(Line2D),
    Scatter(ScatterPlot),
    Bar(BarPlot),
    FillBetween(FillBetweenPlot),
    Image(ImagePlot),
    RefLine(RefLine),
}

impl PlotItem {
    #[inline]
    pub fn zorder(&self) -> f32 {
        match self {
            PlotItem::Line(l) => l.zorder,
            PlotItem::Scatter(s) => s.zorder,
            PlotItem::Bar(b) => b.zorder,
            PlotItem::FillBetween(f) => f.zorder,
            PlotItem::Image(im) => im.zorder,
            PlotItem::RefLine(r) => r.zorder,
        }
    }

    #[inline]
    pub fn label(&self) -> Option<&str> {
        match self {
            PlotItem::Line(l) => l.label.as_deref(),
            PlotItem::Scatter(s) => s.label.as_deref(),
            PlotItem::Bar(b) => b.label.as_deref(),
            PlotItem::FillBetween(f) => f.label.as_deref(),
            PlotItem::Image(im) => im.label.as_deref(),
            PlotItem::RefLine(r) => r.label.as_deref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_density_integrates_to_one_and_filters_non_finite() {
        let mut data = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for i in 0..500 {
            data.push((i as f64 / 500.0) * 10.0);
        }

        let res = compute_histogram(&data, Bins::Auto, true);
        assert!(!res.centers.is_empty());
        assert_eq!(res.centers.len(), res.heights.len());
        assert_eq!(res.edges.len(), res.centers.len() + 1);

        let area: f64 = res.heights.iter().map(|&h| h * res.bin_width).sum();
        assert!(
            (area - 1.0).abs() < 1e-9,
            "expected density histogram area 1.0, got {area}"
        );

        let counts = compute_histogram(&data, Bins::Count(10), false);
        assert_eq!(counts.centers.len(), 10);
        let total: f64 = counts.heights.iter().sum();
        assert!((total - 500.0).abs() < 1e-9);
    }

    #[test]
    fn histogram_handles_empty_and_constant_data() {
        let empty = compute_histogram(&[f64::NAN, f64::INFINITY], Bins::Auto, true);
        assert!(empty.centers.is_empty());

        let constant = compute_histogram(&[3.0, 3.0, 3.0], Bins::Auto, true);
        assert_eq!(constant.centers, vec![3.0]);
        assert!((constant.heights[0] * constant.bin_width - 1.0).abs() < 1e-9);
    }

    #[test]
    fn histogram_auto_handles_empty_single_constant_and_zero_iqr_with_nonzero_span() {
        let cases: &[(&str, &[f64])] = &[
            ("empty", &[]),
            ("single", &[3.0]),
            ("constant", &[5.0, 5.0, 5.0]),
            ("zero_iqr_nonzero_span", &[5.0, 5.0, 5.0, 5.0, 5.0, 10.0]),
        ];
        for &(name, data) in cases {
            for density in [false, true] {
                let res = compute_histogram(data, Bins::Auto, density);
                assert_eq!(res.centers.len(), res.heights.len(), "{name}");
                assert!(
                    res.centers.iter().all(|v| v.is_finite()),
                    "{name}: non-finite centers"
                );
                assert!(
                    res.heights.iter().all(|v| v.is_finite() && *v >= 0.0),
                    "{name}: invalid heights"
                );
                if !data.is_empty() && density {
                    let area: f64 = res.heights.iter().map(|&h| h * res.bin_width).sum();
                    assert!(
                        (area - 1.0).abs() < 1e-9,
                        "{name}: expected density area 1.0, got {area}"
                    );
                }
            }
        }
    }
}
