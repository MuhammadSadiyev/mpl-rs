//! High-performance static plotting library inspired by Matplotlib.

pub mod axes;
pub mod color;
pub mod data;
pub mod figure;
pub mod geom;
pub mod plot;
pub mod render;
pub mod scale;
pub mod text;
pub mod ticker;

pub use axes::{Axes, AxesId};
pub use color::{Color, Colormap, Normalize, ResolvedNorm};
pub use data::{DataSeries, Monotonicity, SeriesStats, decimate_line, finite_segments};
pub use figure::{
    Figure, LegendEntry, LegendSwatch, ResolvedAxes, ResolvedColorbar, ResolvedItem,
    ResolvedLayout, ResolvedLegend, ResolvedTick, SubplotSlot, compute_layout,
};
pub use geom::{
    Affine2D, Bbox, Path, PathCmd, Point2, ViewportTransform, clip_line_padding_px,
    clip_polyline_to_path, clip_segment,
};
pub use plot::{
    BarOrientation, BarPlot, Bins, ColorbarSpec, FillBetweenPlot, HistogramResult, ImageOrigin,
    ImagePlot, Interpolation, LegendLoc, Line2D, LineStyle, Marker, PlotItem, RefLine, RefLineAxis,
    ScatterPlot, TextAnnotation, compute_histogram,
};
#[cfg(feature = "pdf")]
pub use render::pdf::{PdfOptions, PdfRenderer, PdfTextMode};
#[cfg(feature = "raster")]
pub use render::raster::{PngCompression, PngOptions, RasterRenderer};
#[cfg(feature = "svg")]
pub use render::svg::{SvgRenderer, SvgTextMode};
pub use render::{
    FillRule, LineCap, LineJoin, MarkerBatch, MarkerInstance, PaintStyle, Renderer, draw_layout,
    pt_to_px,
};
pub use scale::{LinearScale, LogScale, Scale, ScaleKind};
pub use text::{HAlign, TextEngine, TextLayout, TextRun, VAlign};
pub use ticker::{
    FormattedTicks, Formatter, Locator, LogFormatter, LogLocator, MaxNLocator, ScalarFormatter,
};

/// Library-wide error type for `mpl-rs`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("dimension mismatch: x has {x_len} elements, y has {y_len}")]
    DimensionMismatch { x_len: usize, y_len: usize },

    #[error("invalid axes id (figure mismatch or out-of-bounds index)")]
    InvalidAxesId,

    #[error("invalid subplot specification: ({rows}, {cols}, {index})")]
    InvalidSubplot {
        rows: usize,
        cols: usize,
        index: usize,
    },

    #[error(
        "invalid subplot span: grid=({rows}, {cols}), rows={row_start}..{row_end}, cols={col_start}..{col_end}"
    )]
    InvalidSubplotSpan {
        rows: usize,
        cols: usize,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    },

    #[error("invalid color specification: {0:?}")]
    InvalidColor(String),

    #[error("invalid figure size: width={width}, height={height}, dpi={dpi}")]
    InvalidFigureSize { width: f64, height: f64, dpi: f64 },

    #[error("font error: {0}")]
    Font(String),

    #[error("render error: {0}")]
    Render(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `mpl-rs`.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn core_types_are_send_sync_static() {
        assert_send_sync_static::<Error>();
        assert_send_sync_static::<Color>();
        assert_send_sync_static::<Point2>();
        assert_send_sync_static::<Bbox>();
        assert_send_sync_static::<Affine2D>();
        assert_send_sync_static::<ViewportTransform>();
        assert_send_sync_static::<Path>();
        assert_send_sync_static::<DataSeries>();
        assert_send_sync_static::<SeriesStats>();
        assert_send_sync_static::<LinearScale>();
        assert_send_sync_static::<MaxNLocator>();
        assert_send_sync_static::<ScalarFormatter>();
        assert_send_sync_static::<FormattedTicks>();
        assert_send_sync_static::<TextEngine>();
        assert_send_sync_static::<TextRun>();
        assert_send_sync_static::<TextLayout>();
        assert_send_sync_static::<PaintStyle>();
    }

    #[cfg(feature = "bundled-font")]
    #[test]
    fn bundled_dejavu_font_and_license_are_valid() {
        let font_bytes = include_bytes!("../assets/fonts/DejaVuSans.ttf");
        let face = rustybuzz::Face::from_slice(font_bytes, 0)
            .expect("DejaVuSans.ttf should parse cleanly");
        assert!(face.number_of_glyphs() > 1000);

        let license = include_str!("../assets/fonts/LICENSE");
        assert!(
            license.contains("Bitstream Vera") && license.contains("DejaVu"),
            "LICENSE should contain official Bitstream Vera / DejaVu license text"
        );
    }
}
