//! PyO3 + NumPy + Rayon Python bindings for `mpl-rs`.

use std::sync::{Arc, OnceLock, RwLock};

use ::mpl_rs::{
    AxesId, Bins, Color, Colormap, DataSeries, Error, Figure, HAlign, ImageOrigin, Interpolation,
    LegendLoc, LineStyle, Marker, Normalize, PdfOptions, PngCompression, PngOptions, ScaleKind,
    SvgTextMode, TextEngine, VAlign,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

static ENGINE: OnceLock<TextEngine> = OnceLock::new();

#[inline]
fn text_engine() -> &'static TextEngine {
    ENGINE.get_or_init(TextEngine::bundled)
}

fn map_err(err: Error) -> PyErr {
    match err {
        Error::Io(io) => PyIOError::new_err(io.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn lock_read(fig: &Arc<RwLock<Figure>>) -> PyResult<std::sync::RwLockReadGuard<'_, Figure>> {
    fig.read()
        .map_err(|_| PyValueError::new_err("figure lock poisoned"))
}

fn lock_write(fig: &Arc<RwLock<Figure>>) -> PyResult<std::sync::RwLockWriteGuard<'_, Figure>> {
    fig.write()
        .map_err(|_| PyValueError::new_err("figure lock poisoned"))
}

/// Extracts a 1D numeric input into an owned `DataSeries`.
///
/// Fast-paths C-contiguous `float64` NumPy arrays via `as_slice()` with zero Python loop.
fn extract_1d(obj: &Bound<'_, PyAny>) -> PyResult<DataSeries> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return match arr.as_slice() {
            Ok(slice) => Ok(DataSeries::from(slice)),
            Err(_) => Ok(DataSeries::from_vec(
                arr.as_array().iter().copied().collect(),
            )),
        };
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok(DataSeries::from_vec(vec));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok(DataSeries::from_vec(vec));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok(DataSeries::from_vec(vec));
    }
    let vec: Vec<f64> = obj.extract()?;
    Ok(DataSeries::from_vec(vec))
}

/// Extracts a 2D numeric array into a row-major `DataSeries` plus `(rows, cols)`.
///
/// Explicitly verifies `is_c_contiguous()` before `as_slice()`; Fortran-order (`arr.T`)
/// and strided views (`arr[::2, ::2]`) iterate strictly via `view.rows()` in logical order.
fn extract_2d(obj: &Bound<'_, PyAny>) -> PyResult<(DataSeries, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let series = if arr.is_c_contiguous()
            && let Ok(slice) = arr.as_slice()
        {
            DataSeries::from(slice)
        } else {
            let view = arr.as_array();
            let mut vec = Vec::with_capacity(rows * cols);
            for row in view.rows() {
                for &v in row {
                    vec.push(v);
                }
            }
            DataSeries::from_vec(vec)
        };
        return Ok((series, rows, cols));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let vec: Vec<f64> = if arr.is_c_contiguous()
            && let Ok(slice) = arr.as_slice()
        {
            slice.iter().map(|&v| v as f64).collect()
        } else {
            let view = arr.as_array();
            let mut out = Vec::with_capacity(rows * cols);
            for row in view.rows() {
                for &v in row {
                    out.push(v as f64);
                }
            }
            out
        };
        return Ok((DataSeries::from_vec(vec), rows, cols));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let vec: Vec<f64> = if arr.is_c_contiguous()
            && let Ok(slice) = arr.as_slice()
        {
            slice.iter().map(|&v| v as f64).collect()
        } else {
            let view = arr.as_array();
            let mut out = Vec::with_capacity(rows * cols);
            for row in view.rows() {
                for &v in row {
                    out.push(v as f64);
                }
            }
            out
        };
        return Ok((DataSeries::from_vec(vec), rows, cols));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        let vec: Vec<f64> = if arr.is_c_contiguous()
            && let Ok(slice) = arr.as_slice()
        {
            slice.iter().map(|&v| v as f64).collect()
        } else {
            let view = arr.as_array();
            let mut out = Vec::with_capacity(rows * cols);
            for row in view.rows() {
                for &v in row {
                    out.push(v as f64);
                }
            }
            out
        };
        return Ok((DataSeries::from_vec(vec), rows, cols));
    }
    let grid: Vec<Vec<f64>> = obj.extract()?;
    let rows = grid.len();
    if rows == 0 {
        return Err(PyValueError::new_err("2D image array must not be empty"));
    }
    let cols = grid[0].len();
    if cols == 0 {
        return Err(PyValueError::new_err(
            "2D image array must have non-zero columns",
        ));
    }
    let mut flat = Vec::with_capacity(rows * cols);
    for row in grid {
        if row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "ragged 2D array: expected {cols} columns, got {}",
                row.len()
            )));
        }
        flat.extend(row);
    }
    Ok((DataSeries::from_vec(flat), rows, cols))
}

fn parse_color(spec: &str) -> PyResult<Color> {
    let s = spec.trim();
    if s.starts_with('#') {
        return Color::from_hex(s).map_err(map_err);
    }
    match s.to_ascii_lowercase().as_str() {
        "tab:blue" | "c0" | "blue" | "b" => Ok(Color::TAB_BLUE),
        "tab:orange" | "c1" | "orange" => Ok(Color::TAB_ORANGE),
        "tab:green" | "c2" | "green" | "g" => Ok(Color::TAB_GREEN),
        "tab:red" | "c3" | "red" | "r" => Ok(Color::TAB_RED),
        "tab:purple" | "c4" | "purple" => Ok(Color::TAB_PURPLE),
        "tab:brown" | "c5" | "brown" => Ok(Color::TAB_BROWN),
        "tab:pink" | "c6" | "pink" => Ok(Color::TAB_PINK),
        "tab:gray" | "tab:grey" | "c7" | "gray" | "grey" => Ok(Color::TAB_GRAY),
        "tab:olive" | "c8" | "olive" => Ok(Color::TAB_OLIVE),
        "tab:cyan" | "c9" | "cyan" | "c" => Ok(Color::TAB_CYAN),
        "black" | "k" => Ok(Color::BLACK),
        "white" | "w" => Ok(Color::WHITE),
        "transparent" | "none" => Ok(Color::TRANSPARENT),
        _ => Color::from_hex(s).map_err(map_err),
    }
}

fn parse_linestyle(spec: &str) -> PyResult<LineStyle> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "-" | "solid" => Ok(LineStyle::Solid),
        "--" | "dashed" => Ok(LineStyle::Dashed),
        ":" | "dotted" => Ok(LineStyle::Dotted),
        "-." | "dashdot" => Ok(LineStyle::DashDot),
        other => Err(PyValueError::new_err(format!(
            "unknown linestyle: {other:?}"
        ))),
    }
}

fn parse_marker(spec: &str) -> PyResult<Marker> {
    match spec.trim() {
        "o" | "circle" => Ok(Marker::Circle),
        "s" | "square" => Ok(Marker::Square),
        "^" | "triangle_up" => Ok(Marker::TriangleUp),
        "x" | "X" | "cross" => Ok(Marker::Cross),
        other => Err(PyValueError::new_err(format!("unknown marker: {other:?}"))),
    }
}

fn parse_colormap(spec: &str) -> PyResult<Colormap> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "viridis" => Ok(Colormap::viridis()),
        "plasma" => Ok(Colormap::plasma()),
        "inferno" => Ok(Colormap::inferno()),
        "coolwarm" => Ok(Colormap::coolwarm()),
        "rdbu" => Ok(Colormap::rdbu()),
        other => Err(PyValueError::new_err(format!(
            "unknown colormap: {other:?}"
        ))),
    }
}

fn parse_norm(norm: Option<&str>, vmin: Option<f64>, vmax: Option<f64>) -> PyResult<Normalize> {
    match norm
        .unwrap_or("linear")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "linear" => Ok(Normalize::Linear { vmin, vmax }),
        "log" => Ok(Normalize::Log { vmin, vmax }),
        other => Err(PyValueError::new_err(format!("unknown norm: {other:?}"))),
    }
}

fn parse_legend_loc(spec: &str) -> PyResult<LegendLoc> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "best" => Ok(LegendLoc::Best),
        "upper right" => Ok(LegendLoc::UpperRight),
        "upper left" => Ok(LegendLoc::UpperLeft),
        "lower right" => Ok(LegendLoc::LowerRight),
        "lower left" => Ok(LegendLoc::LowerLeft),
        "upper center" => Ok(LegendLoc::UpperCenter),
        "lower center" => Ok(LegendLoc::LowerCenter),
        "center right" => Ok(LegendLoc::CenterRight),
        "center left" => Ok(LegendLoc::CenterLeft),
        other => Err(PyValueError::new_err(format!(
            "unknown legend loc: {other:?}"
        ))),
    }
}

fn parse_scale(spec: &str) -> PyResult<ScaleKind> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "linear" => Ok(ScaleKind::Linear),
        "log" => Ok(ScaleKind::log10()),
        other => Err(PyValueError::new_err(format!("unknown scale: {other:?}"))),
    }
}

fn parse_halign(spec: &str) -> PyResult<HAlign> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "left" => Ok(HAlign::Left),
        "center" => Ok(HAlign::Center),
        "right" => Ok(HAlign::Right),
        other => Err(PyValueError::new_err(format!("unknown ha: {other:?}"))),
    }
}

fn parse_valign(spec: &str) -> PyResult<VAlign> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "top" => Ok(VAlign::Top),
        "center" => Ok(VAlign::Center),
        "baseline" => Ok(VAlign::Baseline),
        "bottom" => Ok(VAlign::Bottom),
        other => Err(PyValueError::new_err(format!("unknown va: {other:?}"))),
    }
}

fn parse_interpolation(spec: &str) -> PyResult<Interpolation> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "nearest" => Ok(Interpolation::Nearest),
        "bilinear" => Ok(Interpolation::Bilinear),
        other => Err(PyValueError::new_err(format!(
            "unknown interpolation: {other:?}"
        ))),
    }
}

fn parse_origin(spec: &str) -> PyResult<ImageOrigin> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "upper" => Ok(ImageOrigin::Upper),
        "lower" => Ok(ImageOrigin::Lower),
        other => Err(PyValueError::new_err(format!("unknown origin: {other:?}"))),
    }
}

fn parse_png_compression(spec: &str) -> PyResult<PngCompression> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "fast" => Ok(PngCompression::Fast),
        "balanced" => Ok(PngCompression::Balanced),
        "best" | "high" => Ok(PngCompression::Best),
        other => Err(PyValueError::new_err(format!(
            "unknown png compression: {other:?} (expected 'fast', 'balanced', or 'best')"
        ))),
    }
}

fn try_extract_str_seq(obj: &Bound<'_, PyAny>) -> Option<Vec<String>> {
    if obj.is_instance_of::<pyo3::types::PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>()
    {
        return None;
    }
    let iter = obj.try_iter().ok()?;
    let mut out = Vec::new();
    for item in iter {
        let item = item.ok()?;
        let s: String = item.extract().ok()?;
        out.push(s);
    }
    (!out.is_empty()).then_some(out)
}

fn extract_bar_positions(obj: &Bound<'_, PyAny>) -> PyResult<(DataSeries, Option<Vec<String>>)> {
    // Fast-path numeric NumPy arrays without string probing.
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let s = match arr.as_slice() {
            Ok(slice) => DataSeries::from(slice),
            Err(_) => DataSeries::from_vec(arr.as_array().iter().copied().collect()),
        };
        return Ok((s, None));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok((DataSeries::from_vec(vec), None));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok((DataSeries::from_vec(vec), None));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let vec: Vec<f64> = match arr.as_slice() {
            Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
            Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
        };
        return Ok((DataSeries::from_vec(vec), None));
    }
    if let Some(labels) = try_extract_str_seq(obj) {
        let pos: Vec<f64> = (0..labels.len()).map(|i| i as f64).collect();
        return Ok((DataSeries::from_vec(pos), Some(labels)));
    }
    Ok((extract_1d(obj)?, None))
}

fn parse_bins(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Bins> {
    let Some(val) = obj else {
        return Ok(Bins::Auto);
    };
    if val.is_none() {
        return Ok(Bins::Auto);
    }
    if let Ok(s) = val.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Bins::Auto),
            other => Err(PyValueError::new_err(format!(
                "unknown bins mode: {other:?}"
            ))),
        };
    }
    let n: usize = val.extract()?;
    if n == 0 {
        return Err(PyValueError::new_err("bins must be >= 1"));
    }
    Ok(Bins::Count(n))
}

#[pyclass(name = "Figure")]
pub struct PyFigure {
    inner: Arc<RwLock<Figure>>,
}

#[pymethods]
impl PyFigure {
    #[new]
    #[pyo3(signature = (figsize=(8.0, 5.0), dpi=150.0, facecolor=None))]
    fn new(figsize: (f64, f64), dpi: f64, facecolor: Option<&str>) -> PyResult<Self> {
        let mut fig = Figure::new().size_inches(figsize.0, figsize.1).dpi(dpi);
        if let Some(fc) = facecolor {
            fig = fig.facecolor(parse_color(fc)?);
        }
        Ok(Self {
            inner: Arc::new(RwLock::new(fig)),
        })
    }

    fn add_subplot(&self, rows: usize, cols: usize, index: usize) -> PyResult<PyAxes> {
        let id = lock_write(&self.inner)?
            .try_add_subplot(rows, cols, index)
            .map_err(map_err)?;
        Ok(PyAxes {
            fig: Arc::clone(&self.inner),
            id,
        })
    }

    fn add_subplot_span(
        &self,
        rows: usize,
        cols: usize,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> PyResult<PyAxes> {
        let id = lock_write(&self.inner)?
            .try_add_subplot_span(rows, cols, row_start..row_end, col_start..col_end)
            .map_err(map_err)?;
        Ok(PyAxes {
            fig: Arc::clone(&self.inner),
            id,
        })
    }

    fn suptitle(&self, title: &str) -> PyResult<()> {
        lock_write(&self.inner)?.suptitle(title);
        Ok(())
    }

    #[pyo3(signature = (compression="fast"))]
    fn render_png<'py>(&self, py: Python<'py>, compression: &str) -> PyResult<Bound<'py, PyBytes>> {
        let opts = PngOptions {
            compression: parse_png_compression(compression)?,
        };
        let fig = Arc::clone(&self.inner);
        let bytes = py
            .detach(move || {
                let guard = fig
                    .read()
                    .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
                guard.render_png_bytes_with_options(text_engine(), &opts)
            })
            .map_err(map_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (paths=false))]
    fn render_svg(&self, py: Python<'_>, paths: bool) -> PyResult<String> {
        let fig = Arc::clone(&self.inner);
        let mode = if paths {
            SvgTextMode::Paths
        } else {
            SvgTextMode::Text
        };
        py.detach(move || {
            let guard = fig
                .read()
                .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
            guard.render_svg_string(text_engine(), mode)
        })
        .map_err(map_err)
    }

    #[pyo3(signature = (compress=true, compression_level=1))]
    fn render_pdf<'py>(
        &self,
        py: Python<'py>,
        compress: bool,
        compression_level: u8,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let fig = Arc::clone(&self.inner);
        let opts = PdfOptions::default()
            .with_compress(compress)
            .with_compression_level(compression_level);
        let bytes = py
            .detach(move || {
                let guard = fig
                    .read()
                    .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
                guard.render_pdf_bytes(text_engine(), &opts)
            })
            .map_err(map_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (path, compression="fast"))]
    fn save_png(&self, py: Python<'_>, path: &str, compression: &str) -> PyResult<()> {
        let opts = PngOptions {
            compression: parse_png_compression(compression)?,
        };
        let fig = Arc::clone(&self.inner);
        let path_buf = path.to_owned();
        py.detach(move || {
            let guard = fig
                .read()
                .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
            let bytes = guard.render_png_bytes_with_options(text_engine(), &opts)?;
            std::fs::write(path_buf, bytes)?;
            Ok(())
        })
        .map_err(map_err)
    }

    fn savefig(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let fig = Arc::clone(&self.inner);
        let path_buf = path.to_owned();
        py.detach(move || {
            let guard = fig
                .read()
                .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
            guard.savefig(&path_buf)
        })
        .map_err(map_err)
    }

    /// Jupyter / IPython inline PNG display hook.
    fn _repr_png_<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.render_png(py, "fast")
    }

    /// Jupyter / IPython inline SVG display hook.
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        self.render_svg(py, false)
    }

    #[pyo3(signature = (path, paths=false))]
    fn save_svg(&self, py: Python<'_>, path: &str, paths: bool) -> PyResult<()> {
        let fig = Arc::clone(&self.inner);
        let path_buf = path.to_owned();
        let mode = if paths {
            SvgTextMode::Paths
        } else {
            SvgTextMode::Text
        };
        py.detach(move || {
            let guard = fig
                .read()
                .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
            let svg = guard.render_svg_string(text_engine(), mode)?;
            std::fs::write(path_buf, svg.as_bytes())?;
            Ok(())
        })
        .map_err(map_err)
    }

    #[pyo3(signature = (path, compress=true, compression_level=1))]
    fn save_pdf(
        &self,
        py: Python<'_>,
        path: &str,
        compress: bool,
        compression_level: u8,
    ) -> PyResult<()> {
        let fig = Arc::clone(&self.inner);
        let path_buf = path.to_owned();
        let opts = PdfOptions::default()
            .with_compress(compress)
            .with_compression_level(compression_level);
        py.detach(move || {
            let guard = fig
                .read()
                .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
            let bytes = guard.render_pdf_bytes(text_engine(), &opts)?;
            std::fs::write(path_buf, bytes)?;
            Ok(())
        })
        .map_err(map_err)
    }
}

#[pyclass(name = "Axes")]
pub struct PyAxes {
    fig: Arc<RwLock<Figure>>,
    id: AxesId,
}

#[pymethods]
impl PyAxes {
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y, *, color=None, linewidth=None, linestyle=None, alpha=None, label=None, zorder=None))]
    fn plot(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let xs = extract_1d(x)?;
        let ys = extract_1d(y)?;
        let col = color.map(parse_color).transpose()?;
        let ls = linestyle.map(parse_linestyle).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let line = ax.plot(xs, ys);
        if let Some(c) = col {
            line.color(c);
        }
        if let Some(lw) = linewidth {
            line.linewidth(lw);
        }
        if let Some(s) = ls {
            line.linestyle(s);
        }
        if let Some(a) = alpha {
            line.alpha(a);
        }
        if let Some(l) = label {
            line.label(l);
        }
        if let Some(z) = zorder {
            line.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y, *, s=None, c=None, cmap=None, norm=None, vmin=None, vmax=None, alpha=None, marker=None, edgecolor=None, edgewidth=None, label=None, zorder=None, rasterized=false))]
    fn scatter(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        s: Option<&Bound<'_, PyAny>>,
        c: Option<&Bound<'_, PyAny>>,
        cmap: Option<&str>,
        norm: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: Option<f32>,
        marker: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        label: Option<&str>,
        zorder: Option<f32>,
        rasterized: bool,
    ) -> PyResult<()> {
        let xs = extract_1d(x)?;
        let ys = extract_1d(y)?;

        let mut size_scalar: Option<f64> = None;
        let mut size_array: Option<DataSeries> = None;
        if let Some(so) = s
            && !so.is_none()
        {
            if let Ok(v) = so.extract::<f64>() {
                size_scalar = Some(v);
            } else {
                size_array = Some(extract_1d(so)?);
            }
        }

        let mut color_single: Option<Color> = None;
        let mut color_values: Option<DataSeries> = None;
        if let Some(co) = c
            && !co.is_none()
        {
            if let Ok(cs) = co.extract::<String>() {
                color_single = Some(parse_color(&cs)?);
            } else {
                color_values = Some(extract_1d(co)?);
            }
        }

        let parsed_cmap = cmap.map(parse_colormap).transpose()?;
        let parsed_norm = if norm.is_some() || vmin.is_some() || vmax.is_some() {
            Some(parse_norm(norm, vmin, vmax)?)
        } else {
            None
        };
        let parsed_marker = marker.map(parse_marker).transpose()?;
        let parsed_ec = edgecolor.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let sc = ax.scatter(xs, ys);
        if let Some(sz) = size_scalar {
            sc.size(sz);
        }
        if let Some(szs) = size_array {
            sc.sizes(szs);
        }
        if let Some(col) = color_single {
            sc.color(col);
        }
        if let Some(vals) = color_values {
            sc.values(vals);
        }
        if let Some(cm) = parsed_cmap {
            sc.colormap(cm);
        }
        if let Some(nm) = parsed_norm {
            sc.norm(nm);
        }
        if let Some(a) = alpha {
            sc.alpha(a);
        }
        if let Some(m) = parsed_marker {
            sc.marker(m);
        }
        if let Some(ec) = parsed_ec {
            sc.edgecolor(ec);
        }
        if let Some(ew) = edgewidth {
            sc.edgewidth(ew);
        }
        if let Some(l) = label {
            sc.label(l);
        }
        if let Some(z) = zorder {
            sc.zorder(z);
        }
        sc.rasterized(rasterized);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, height, *, width=None, bottom=None, color=None, edgecolor=None, edgewidth=None, alpha=None, label=None, zorder=None))]
    fn bar(
        &self,
        x: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
        width: Option<f64>,
        bottom: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let (xs, cat_labels) = extract_bar_positions(x)?;
        let hs = extract_1d(height)?;
        let (b_scalar, b_arr) = extract_optional_scalar_or_1d(bottom)?;
        let col = color.map(parse_color).transpose()?;
        let ec = edgecolor.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let b = ax.bar(xs, hs);
        if let Some(w) = width {
            b.width(w);
        }
        if let Some(bs) = b_scalar {
            b.bottom_scalar(bs);
        } else if let Some(ba) = b_arr {
            b.bottom(ba);
        }
        if let Some(c) = col {
            b.color(c);
        }
        if let Some(e) = ec {
            b.edgecolor(e);
        }
        if let Some(ew) = edgewidth {
            b.edgewidth(ew);
        }
        if let Some(a) = alpha {
            b.alpha(a);
        }
        if let Some(l) = label {
            b.label(l);
        }
        if let Some(z) = zorder {
            b.zorder(z);
        }
        if let Some(labels) = cat_labels {
            let pos: Vec<f64> = (0..labels.len()).map(|i| i as f64).collect();
            ax.set_xticks(pos, Some(labels));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (y, width, *, height=None, left=None, color=None, edgecolor=None, edgewidth=None, alpha=None, label=None, zorder=None))]
    fn barh(
        &self,
        y: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
        height: Option<f64>,
        left: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let (ys, cat_labels) = extract_bar_positions(y)?;
        let ws = extract_1d(width)?;
        let (l_scalar, l_arr) = extract_optional_scalar_or_1d(left)?;
        let col = color.map(parse_color).transpose()?;
        let ec = edgecolor.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let b = ax.barh(ys, ws);
        if let Some(h) = height {
            b.width(h);
        }
        if let Some(ls) = l_scalar {
            b.left_scalar(ls);
        } else if let Some(la) = l_arr {
            b.left(la);
        }
        if let Some(c) = col {
            b.color(c);
        }
        if let Some(e) = ec {
            b.edgecolor(e);
        }
        if let Some(ew) = edgewidth {
            b.edgewidth(ew);
        }
        if let Some(a) = alpha {
            b.alpha(a);
        }
        if let Some(l) = label {
            b.label(l);
        }
        if let Some(z) = zorder {
            b.zorder(z);
        }
        if let Some(labels) = cat_labels {
            let pos: Vec<f64> = (0..labels.len()).map(|i| i as f64).collect();
            ax.set_yticks(pos, Some(labels));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y1, y2, *, color=None, alpha=None, edgecolor=None, edgewidth=None, label=None, zorder=None))]
    fn fill_between(
        &self,
        x: &Bound<'_, PyAny>,
        y1: &Bound<'_, PyAny>,
        y2: &Bound<'_, PyAny>,
        color: Option<&str>,
        alpha: Option<f32>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let xs = extract_1d(x)?;
        let y1s = extract_1d(y1)?;
        let y2s = extract_1d(y2)?;
        let col = color.map(parse_color).transpose()?;
        let ec = edgecolor.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let fb = ax.fill_between(xs, y1s, y2s);
        if let Some(c) = col {
            fb.color(c);
        }
        if let Some(a) = alpha {
            fb.alpha(a);
        }
        if let Some(e) = ec {
            fb.edgecolor(e);
        }
        if let Some(ew) = edgewidth {
            fb.edgewidth(ew);
        }
        if let Some(l) = label {
            fb.label(l);
        }
        if let Some(z) = zorder {
            fb.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (data, *, bins=None, density=false, color=None, alpha=None, edgecolor=None, edgewidth=None, label=None, zorder=None))]
    fn hist(
        &self,
        data: &Bound<'_, PyAny>,
        bins: Option<&Bound<'_, PyAny>>,
        density: bool,
        color: Option<&str>,
        alpha: Option<f32>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let ds = extract_1d(data)?;
        let parsed_bins = parse_bins(bins)?;
        let col = color.map(parse_color).transpose()?;
        let ec = edgecolor.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let b = ax.hist(ds.as_slice(), parsed_bins, density);
        if let Some(c) = col {
            b.color(c);
        }
        if let Some(a) = alpha {
            b.alpha(a);
        }
        if let Some(e) = ec {
            b.edgecolor(e);
        }
        if let Some(ew) = edgewidth {
            b.edgewidth(ew);
        }
        if let Some(l) = label {
            b.label(l);
        }
        if let Some(z) = zorder {
            b.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (data, *, cmap=None, norm=None, vmin=None, vmax=None, interpolation=None, origin=None, extent=None, bad_color=None, alpha=None, label=None, zorder=None))]
    fn imshow(
        &self,
        data: &Bound<'_, PyAny>,
        cmap: Option<&str>,
        norm: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        interpolation: Option<&str>,
        origin: Option<&str>,
        extent: Option<(f64, f64, f64, f64)>,
        bad_color: Option<&str>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let (series, rows, cols) = extract_2d(data)?;
        let parsed_cmap = cmap.map(parse_colormap).transpose()?;
        let parsed_norm = if norm.is_some() || vmin.is_some() || vmax.is_some() {
            Some(parse_norm(norm, vmin, vmax)?)
        } else {
            None
        };
        let parsed_interp = interpolation.map(parse_interpolation).transpose()?;
        let parsed_origin = origin.map(parse_origin).transpose()?;
        let parsed_bad = bad_color.map(parse_color).transpose()?;

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let im = ax.imshow(series, rows, cols);
        if let Some(cm) = parsed_cmap {
            im.colormap(cm);
        }
        if let Some(nm) = parsed_norm {
            im.norm(nm);
        }
        if let Some(it) = parsed_interp {
            im.interpolation(it);
        }
        if let Some(orig) = parsed_origin {
            im.origin(orig);
        }
        if let Some((x0, x1, y0, y1)) = extent {
            im.extent(x0, x1, y0, y1);
        }
        if let Some(bc) = parsed_bad {
            im.bad_color(bc);
        }
        if let Some(a) = alpha {
            im.alpha(a);
        }
        if let Some(l) = label {
            im.label(l);
        }
        if let Some(z) = zorder {
            im.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, label=None, cmap=None, norm=None, vmin=None, vmax=None, width_pt=None, pad_pt=None))]
    fn colorbar(
        &self,
        label: Option<&str>,
        cmap: Option<&str>,
        norm: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
    ) -> PyResult<()> {
        let parsed_cmap = cmap.map(parse_colormap).transpose()?;
        let parsed_norm = if norm.is_some() || vmin.is_some() || vmax.is_some() {
            Some(parse_norm(norm, vmin, vmax)?)
        } else {
            None
        };

        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let cb = ax.colorbar();
        if let Some(l) = label {
            cb.label(l);
        }
        if let Some(cm) = parsed_cmap {
            cb.colormap(cm);
        }
        if let Some(nm) = parsed_norm {
            cb.norm(nm);
        }
        if let Some(w) = width_pt {
            cb.width_pt(w);
        }
        if let Some(p) = pad_pt {
            cb.pad_pt(p);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (y, *, color=None, linewidth=None, linestyle=None, alpha=None, label=None, zorder=None))]
    fn axhline(
        &self,
        y: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let col = color.map(parse_color).transpose()?;
        let ls = linestyle.map(parse_linestyle).transpose()?;
        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let rl = ax.axhline(y);
        if let Some(c) = col {
            rl.color(c);
        }
        if let Some(lw) = linewidth {
            rl.linewidth(lw);
        }
        if let Some(s) = ls {
            rl.linestyle(s);
        }
        if let Some(a) = alpha {
            rl.alpha(a);
        }
        if let Some(l) = label {
            rl.label(l);
        }
        if let Some(z) = zorder {
            rl.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, *, color=None, linewidth=None, linestyle=None, alpha=None, label=None, zorder=None))]
    fn axvline(
        &self,
        x: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: Option<f32>,
        label: Option<&str>,
        zorder: Option<f32>,
    ) -> PyResult<()> {
        let col = color.map(parse_color).transpose()?;
        let ls = linestyle.map(parse_linestyle).transpose()?;
        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let rl = ax.axvline(x);
        if let Some(c) = col {
            rl.color(c);
        }
        if let Some(lw) = linewidth {
            rl.linewidth(lw);
        }
        if let Some(s) = ls {
            rl.linestyle(s);
        }
        if let Some(a) = alpha {
            rl.alpha(a);
        }
        if let Some(l) = label {
            rl.label(l);
        }
        if let Some(z) = zorder {
            rl.zorder(z);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, y, s, *, color=None, fontsize=None, ha=None, va=None, rotation=None))]
    fn text(
        &self,
        x: f64,
        y: f64,
        s: &str,
        color: Option<&str>,
        fontsize: Option<f64>,
        ha: Option<&str>,
        va: Option<&str>,
        rotation: Option<f64>,
    ) -> PyResult<()> {
        let col = color.map(parse_color).transpose()?;
        let h_align = ha.map(parse_halign).transpose()?;
        let v_align = va.map(parse_valign).transpose()?;
        let mut guard = lock_write(&self.fig)?;
        let ax = guard.try_axes_mut(self.id).map_err(map_err)?;
        let ann = ax.text(x, y, s);
        if let Some(c) = col {
            ann.color(c);
        }
        if let Some(fs) = fontsize {
            ann.fontsize(fs);
        }
        if let Some(h) = h_align {
            ann.ha(h);
        }
        if let Some(v) = v_align {
            ann.va(v);
        }
        if let Some(r) = rotation {
            ann.rotation_deg(r);
        }
        Ok(())
    }

    fn set_title(&self, title: &str) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_title(title);
        Ok(())
    }

    fn set_xlabel(&self, label: &str) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_xlabel(label);
        Ok(())
    }

    fn set_ylabel(&self, label: &str) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_ylabel(label);
        Ok(())
    }

    fn set_xlim(&self, min: f64, max: f64) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_xlim(min, max);
        Ok(())
    }

    fn set_ylim(&self, min: f64, max: f64) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_ylim(min, max);
        Ok(())
    }

    fn set_xscale(&self, scale: &str) -> PyResult<()> {
        let sk = parse_scale(scale)?;
        let mut guard = lock_write(&self.fig)?;
        guard.try_axes_mut(self.id).map_err(map_err)?.set_xscale(sk);
        Ok(())
    }

    fn set_yscale(&self, scale: &str) -> PyResult<()> {
        let sk = parse_scale(scale)?;
        let mut guard = lock_write(&self.fig)?;
        guard.try_axes_mut(self.id).map_err(map_err)?.set_yscale(sk);
        Ok(())
    }

    #[pyo3(signature = (ticks, labels=None))]
    fn set_xticks(&self, ticks: &Bound<'_, PyAny>, labels: Option<Vec<String>>) -> PyResult<()> {
        let positions = extract_1d(ticks)?;
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_xticks(positions.as_slice().to_vec(), labels);
        Ok(())
    }

    #[pyo3(signature = (ticks, labels=None))]
    fn set_yticks(&self, ticks: &Bound<'_, PyAny>, labels: Option<Vec<String>>) -> PyResult<()> {
        let positions = extract_1d(ticks)?;
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_yticks(positions.as_slice().to_vec(), labels);
        Ok(())
    }

    #[pyo3(signature = (enabled=true))]
    fn grid(&self, enabled: bool) -> PyResult<()> {
        let mut guard = lock_write(&self.fig)?;
        guard.try_axes_mut(self.id).map_err(map_err)?.grid(enabled);
        Ok(())
    }

    #[pyo3(signature = (loc="best"))]
    fn legend(&self, loc: &str) -> PyResult<()> {
        let parsed = parse_legend_loc(loc)?;
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .legend_loc(parsed);
        Ok(())
    }

    fn set_facecolor(&self, color: &str) -> PyResult<()> {
        let c = parse_color(color)?;
        let mut guard = lock_write(&self.fig)?;
        guard
            .try_axes_mut(self.id)
            .map_err(map_err)?
            .set_facecolor(c);
        Ok(())
    }
}

fn extract_optional_scalar_or_1d(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<f64>, Option<DataSeries>)> {
    let Some(val) = obj else {
        return Ok((None, None));
    };
    if val.is_none() {
        return Ok((None, None));
    }
    if let Ok(s) = val.extract::<f64>() {
        Ok((Some(s), None))
    } else {
        Ok((None, Some(extract_1d(val)?)))
    }
}

/// Renders multiple `Figure` instances in parallel using Rayon with the GIL released.
#[pyfunction]
fn render_batch_png<'py>(
    py: Python<'py>,
    figures: Vec<PyRef<'_, PyFigure>>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let handles: Vec<Arc<RwLock<Figure>>> =
        figures.into_iter().map(|f| Arc::clone(&f.inner)).collect();
    // Validate locks cleanly before dropping GIL.
    for h in &handles {
        drop(lock_read(h)?);
    }

    let results: ::mpl_rs::Result<Vec<Vec<u8>>> = py.detach(move || {
        let engine = text_engine();
        handles
            .par_iter()
            .map(|h| {
                let guard = h
                    .read()
                    .map_err(|_| Error::Render("figure lock poisoned".to_string()))?;
                guard.render_png_bytes(engine)
            })
            .collect()
    });

    let buffers = results.map_err(map_err)?;
    Ok(buffers.into_iter().map(|b| PyBytes::new(py, &b)).collect())
}

/// Creates a figure and a grid of subplots, matching Matplotlib's return shape:
/// `(fig, ax)` for `1x1`, `(fig, [ax1, ...])` for `1xN`/`Nx1`, and `(fig, [[...], ...])` for `MxN`.
#[pyfunction]
#[pyo3(signature = (nrows=1, ncols=1, *, figsize=(8.0, 5.0), dpi=150.0, facecolor=None))]
fn subplots<'py>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    figsize: (f64, f64),
    dpi: f64,
    facecolor: Option<&str>,
) -> PyResult<Py<PyAny>> {
    if nrows == 0 || ncols == 0 {
        return Err(PyValueError::new_err(format!(
            "invalid subplot grid: ({nrows}, {ncols})"
        )));
    }
    let mut fig = Figure::new().size_inches(figsize.0, figsize.1).dpi(dpi);
    if let Some(fc) = facecolor {
        fig = fig.facecolor(parse_color(fc)?);
    }
    let total = nrows
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("subplot grid overflow"))?;
    let mut ids = Vec::with_capacity(total);
    for idx in 1..=total {
        ids.push(fig.try_add_subplot(nrows, ncols, idx).map_err(map_err)?);
    }
    let arc = Arc::new(RwLock::new(fig));
    let py_fig = Py::new(
        py,
        PyFigure {
            inner: Arc::clone(&arc),
        },
    )?;
    if nrows == 1 && ncols == 1 {
        let py_ax = Py::new(
            py,
            PyAxes {
                fig: arc,
                id: ids[0],
            },
        )?;
        Ok((py_fig, py_ax).into_pyobject(py)?.into_any().unbind())
    } else if nrows == 1 || ncols == 1 {
        let mut axes = Vec::with_capacity(total);
        for id in ids {
            axes.push(Py::new(
                py,
                PyAxes {
                    fig: Arc::clone(&arc),
                    id,
                },
            )?);
        }
        Ok((py_fig, axes).into_pyobject(py)?.into_any().unbind())
    } else {
        let mut grid = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let mut row = Vec::with_capacity(ncols);
            for c in 0..ncols {
                row.push(Py::new(
                    py,
                    PyAxes {
                        fig: Arc::clone(&arc),
                        id: ids[r * ncols + c],
                    },
                )?);
            }
            grid.push(row);
        }
        Ok((py_fig, grid).into_pyobject(py)?.into_any().unbind())
    }
}

#[pymodule]
fn mpl_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFigure>()?;
    m.add_class::<PyAxes>()?;
    m.add_function(wrap_pyfunction!(subplots, m)?)?;
    m.add_function(wrap_pyfunction!(render_batch_png, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsers_accept_valid_aliases_and_reject_unknown() {
        assert_eq!(parse_color("tab:blue").unwrap(), Color::TAB_BLUE);
        assert_eq!(parse_color("C1").unwrap(), Color::TAB_ORANGE);
        assert_eq!(parse_color("#ff00aa").unwrap(), Color::rgb(255, 0, 170));
        assert!(parse_color("not_a_color").is_err());

        assert_eq!(parse_linestyle("--").unwrap(), LineStyle::Dashed);
        assert_eq!(parse_linestyle("dashdot").unwrap(), LineStyle::DashDot);
        assert!(parse_linestyle("zigzag").is_err());

        assert_eq!(parse_legend_loc("best").unwrap(), LegendLoc::Best);
        assert_eq!(
            parse_legend_loc("upper right").unwrap(),
            LegendLoc::UpperRight
        );
        assert!(parse_legend_loc("nowhere").is_err());

        assert_eq!(parse_png_compression("fast").unwrap(), PngCompression::Fast);
        assert_eq!(
            parse_png_compression("balanced").unwrap(),
            PngCompression::Balanced
        );
        assert_eq!(parse_png_compression("best").unwrap(), PngCompression::Best);
        assert!(parse_png_compression("ultra").is_err());

        assert!(parse_colormap("viridis").is_ok());
        assert!(parse_colormap("rdbu").is_ok());
        assert!(parse_colormap("unknown_cmap").is_err());
    }
}
