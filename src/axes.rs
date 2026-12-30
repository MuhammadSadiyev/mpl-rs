//! Subplot axes model and borrow-checker-safe [`AxesId`] handle.

use crate::color::Color;
use crate::data::DataSeries;
use crate::plot::{
    BarOrientation, BarPlot, Bins, ColorbarSpec, FillBetweenPlot, ImagePlot, LegendLoc, Line2D,
    PlotItem, RefLine, ScatterPlot, TextAnnotation, compute_histogram,
};
use crate::scale::ScaleKind;
use crate::ticker::{MaxNLocator, ScalarFormatter};

/// Copyable, lifetime-free handle referencing an [`Axes`] inside a specific [`Figure`](crate::figure::Figure).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxesId {
    pub(crate) fig_id: u64,
    pub(crate) index: usize,
}

/// Explicit tick positions and optional verbatim labels set via `set_xticks` / `set_yticks`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CustomTicks {
    pub positions: Vec<f64>,
    pub labels: Option<Vec<String>>,
}

/// A rectilinear 2D plot area owning its unified `PlotItem` list, scales, limits,
/// labels, ticks, and legend settings.
#[derive(Debug, Clone)]
pub struct Axes {
    items: Vec<PlotItem>,
    color_cycle_idx: usize,
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    x_custom_ticks: Option<CustomTicks>,
    y_custom_ticks: Option<CustomTicks>,
    grid: bool,
    show_legend: bool,
    legend_loc: LegendLoc,
    colorbar: Option<ColorbarSpec>,
    annotations: Vec<TextAnnotation>,
    facecolor: Color,
    pub(crate) title_size_pt: f64,
    pub(crate) label_size_pt: f64,
    pub(crate) tick_size_pt: f64,
    pub(crate) legend_size_pt: f64,
    pub(crate) x_locator: MaxNLocator,
    pub(crate) y_locator: MaxNLocator,
    pub(crate) x_formatter: ScalarFormatter,
    pub(crate) y_formatter: ScalarFormatter,
}

impl Default for Axes {
    fn default() -> Self {
        Self::new()
    }
}

impl Axes {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            color_cycle_idx: 0,
            title: None,
            xlabel: None,
            ylabel: None,
            xlim: None,
            ylim: None,
            x_scale: ScaleKind::Linear,
            y_scale: ScaleKind::Linear,
            x_custom_ticks: None,
            y_custom_ticks: None,
            grid: false,
            show_legend: false,
            legend_loc: LegendLoc::Best,
            colorbar: None,
            annotations: Vec::new(),
            facecolor: Color::WHITE,
            title_size_pt: 12.0,
            label_size_pt: 10.0,
            tick_size_pt: 9.0,
            legend_size_pt: 8.5,
            x_locator: MaxNLocator::default(),
            y_locator: MaxNLocator::default(),
            x_formatter: ScalarFormatter::default(),
            y_formatter: ScalarFormatter::default(),
        }
    }

    #[inline]
    fn next_color(&mut self) -> Color {
        let c = Color::tab10(self.color_cycle_idx);
        self.color_cycle_idx += 1;
        c
    }

    /// Adds a 2D line series to this axes, automatically advancing the `tab10` color cycle.
    ///
    /// Length mismatches (`x.len() != y.len()`) do not panic here; they are returned as
    /// `Err(Error::DimensionMismatch)` during layout/rendering.
    pub fn plot(&mut self, x: impl Into<DataSeries>, y: impl Into<DataSeries>) -> &mut Line2D {
        let color = self.next_color();
        self.items
            .push(PlotItem::Line(Line2D::new(x.into(), y.into(), color)));
        match self.items.last_mut() {
            Some(PlotItem::Line(l)) => l,
            _ => unreachable!(),
        }
    }

    /// Adds a 2D scatter plot to this axes.
    pub fn scatter(
        &mut self,
        x: impl Into<DataSeries>,
        y: impl Into<DataSeries>,
    ) -> &mut ScatterPlot {
        let color = self.next_color();
        self.items.push(PlotItem::Scatter(ScatterPlot::new(
            x.into(),
            y.into(),
            color,
        )));
        match self.items.last_mut() {
            Some(PlotItem::Scatter(s)) => s,
            _ => unreachable!(),
        }
    }

    /// Adds a vertical bar chart to this axes.
    pub fn bar(
        &mut self,
        x: impl Into<DataSeries>,
        heights: impl Into<DataSeries>,
    ) -> &mut BarPlot {
        let color = self.next_color();
        self.items.push(PlotItem::Bar(BarPlot::new(
            BarOrientation::Vertical,
            x.into(),
            heights.into(),
            color,
        )));
        match self.items.last_mut() {
            Some(PlotItem::Bar(b)) => b,
            _ => unreachable!(),
        }
    }

    /// Adds a horizontal bar chart to this axes.
    pub fn barh(
        &mut self,
        y: impl Into<DataSeries>,
        widths: impl Into<DataSeries>,
    ) -> &mut BarPlot {
        let color = self.next_color();
        self.items.push(PlotItem::Bar(BarPlot::new(
            BarOrientation::Horizontal,
            y.into(),
            widths.into(),
            color,
        )));
        match self.items.last_mut() {
            Some(PlotItem::Bar(b)) => b,
            _ => unreachable!(),
        }
    }

    /// Adds a filled region between `(x, y1)` and `(x, y2)`, splitting on `NaN`/`Inf`.
    pub fn fill_between(
        &mut self,
        x: impl Into<DataSeries>,
        y1: impl Into<DataSeries>,
        y2: impl Into<DataSeries>,
    ) -> &mut FillBetweenPlot {
        let color = self.next_color();
        self.items.push(PlotItem::FillBetween(FillBetweenPlot::new(
            x.into(),
            y1.into(),
            y2.into(),
            color,
        )));
        match self.items.last_mut() {
            Some(PlotItem::FillBetween(f)) => f,
            _ => unreachable!(),
        }
    }

    /// Computes a histogram and adds it as a [`BarPlot`] (zero code duplication).
    pub fn hist(&mut self, data: &[f64], bins: Bins, density: bool) -> &mut BarPlot {
        let res = compute_histogram(data, bins, density);
        let bw = res.bin_width;
        let bar = self.bar(res.centers, res.heights);
        bar.width(bw);
        bar
    }

    /// Adds a 2D row-major scalar raster grid (`rows * cols` elements).
    pub fn imshow(
        &mut self,
        data: impl Into<DataSeries>,
        rows: usize,
        cols: usize,
    ) -> &mut ImagePlot {
        self.items
            .push(PlotItem::Image(ImagePlot::new(data.into(), rows, cols)));
        match self.items.last_mut() {
            Some(PlotItem::Image(im)) => im,
            _ => unreachable!(),
        }
    }

    /// Attaches (or mutates) a vertical colorbar on the right side of this axes.
    pub fn colorbar(&mut self) -> &mut ColorbarSpec {
        self.colorbar.get_or_insert_with(ColorbarSpec::new)
    }

    /// Adds an infinite horizontal reference line at `y` (does not advance the color cycle).
    pub fn axhline(&mut self, y: f64) -> &mut RefLine {
        self.items.push(PlotItem::RefLine(RefLine::horizontal(y)));
        match self.items.last_mut() {
            Some(PlotItem::RefLine(r)) => r,
            _ => unreachable!(),
        }
    }

    /// Adds an infinite vertical reference line at `x` (does not advance the color cycle).
    pub fn axvline(&mut self, x: f64) -> &mut RefLine {
        self.items.push(PlotItem::RefLine(RefLine::vertical(x)));
        match self.items.last_mut() {
            Some(PlotItem::RefLine(r)) => r,
            _ => unreachable!(),
        }
    }

    /// Adds a data-coordinate text annotation inside this axes' `plot_bbox`.
    pub fn text(&mut self, x: f64, y: f64, s: impl Into<String>) -> &mut TextAnnotation {
        self.annotations.push(TextAnnotation::new(x, y, s));
        self.annotations.last_mut().unwrap()
    }

    pub fn set_title(&mut self, title: impl Into<String>) -> &mut Self {
        self.title = Some(title.into());
        self
    }

    pub fn set_xlabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.xlabel = Some(label.into());
        self
    }

    pub fn set_ylabel(&mut self, label: impl Into<String>) -> &mut Self {
        self.ylabel = Some(label.into());
        self
    }

    /// Sets explicit X-axis limits. Inverted limits (`min > max`) are supported.
    pub fn set_xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.xlim = Some((min, max));
        self
    }

    /// Sets explicit Y-axis limits. Inverted limits (`min > max`) are supported.
    pub fn set_ylim(&mut self, min: f64, max: f64) -> &mut Self {
        self.ylim = Some((min, max));
        self
    }

    pub fn set_xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.x_scale = scale;
        self
    }

    pub fn set_yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.y_scale = scale;
        self
    }

    pub fn set_xscale_log(&mut self) -> &mut Self {
        self.x_scale = ScaleKind::log10();
        self
    }

    pub fn set_yscale_log(&mut self) -> &mut Self {
        self.y_scale = ScaleKind::log10();
        self
    }

    pub fn grid(&mut self, enabled: bool) -> &mut Self {
        self.grid = enabled;
        self
    }

    pub fn legend(&mut self, enabled: bool) -> &mut Self {
        self.show_legend = enabled;
        self
    }

    /// Enables the legend and configures its placement strategy.
    pub fn legend_loc(&mut self, loc: LegendLoc) -> &mut Self {
        self.legend_loc = loc;
        self.show_legend = true;
        self
    }

    pub fn set_facecolor(&mut self, color: Color) -> &mut Self {
        self.facecolor = color;
        self
    }

    pub fn set_x_locator(&mut self, locator: MaxNLocator) -> &mut Self {
        self.x_locator = locator;
        self
    }

    pub fn set_y_locator(&mut self, locator: MaxNLocator) -> &mut Self {
        self.y_locator = locator;
        self
    }

    pub fn set_x_formatter(&mut self, formatter: ScalarFormatter) -> &mut Self {
        self.x_formatter = formatter;
        self
    }

    pub fn set_y_formatter(&mut self, formatter: ScalarFormatter) -> &mut Self {
        self.y_formatter = formatter;
        self
    }

    /// Sets explicit X-axis tick positions and optional verbatim labels.
    ///
    /// If `labels` is `Some` and its length differs from `positions`, layout/rendering
    /// returns `Err(Error::DimensionMismatch)`.
    pub fn set_xticks(&mut self, positions: Vec<f64>, labels: Option<Vec<String>>) -> &mut Self {
        self.x_custom_ticks = Some(CustomTicks { positions, labels });
        self
    }

    /// Sets explicit Y-axis tick positions and optional verbatim labels.
    ///
    /// If `labels` is `Some` and its length differs from `positions`, layout/rendering
    /// returns `Err(Error::DimensionMismatch)`.
    pub fn set_yticks(&mut self, positions: Vec<f64>, labels: Option<Vec<String>>) -> &mut Self {
        self.y_custom_ticks = Some(CustomTicks { positions, labels });
        self
    }

    #[inline]
    pub(crate) fn x_custom_ticks(&self) -> Option<&CustomTicks> {
        self.x_custom_ticks.as_ref()
    }

    #[inline]
    pub(crate) fn y_custom_ticks(&self) -> Option<&CustomTicks> {
        self.y_custom_ticks.as_ref()
    }

    #[inline]
    pub fn items(&self) -> &[PlotItem] {
        &self.items
    }

    #[inline]
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    #[inline]
    pub fn xlabel(&self) -> Option<&str> {
        self.xlabel.as_deref()
    }

    #[inline]
    pub fn ylabel(&self) -> Option<&str> {
        self.ylabel.as_deref()
    }

    #[inline]
    pub fn xlim(&self) -> Option<(f64, f64)> {
        self.xlim
    }

    #[inline]
    pub fn ylim(&self) -> Option<(f64, f64)> {
        self.ylim
    }

    #[inline]
    pub fn x_scale(&self) -> ScaleKind {
        self.x_scale
    }

    #[inline]
    pub fn y_scale(&self) -> ScaleKind {
        self.y_scale
    }

    #[inline]
    pub fn has_grid(&self) -> bool {
        self.grid
    }

    #[inline]
    pub fn has_legend(&self) -> bool {
        self.show_legend
    }

    #[inline]
    pub fn get_legend_loc(&self) -> LegendLoc {
        self.legend_loc
    }

    #[inline]
    pub fn colorbar_spec(&self) -> Option<&ColorbarSpec> {
        self.colorbar.as_ref()
    }

    #[inline]
    pub fn annotations(&self) -> &[TextAnnotation] {
        &self.annotations
    }

    #[inline]
    pub fn facecolor(&self) -> Color {
        self.facecolor
    }
}
