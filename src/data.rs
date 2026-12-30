//! Owned/shared data series with lazy cached statistics and M4/subpixel decimation.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::geom::{Bbox, Point2, ViewportTransform};
use crate::{Error, Result};

/// Backing storage for a lifetime-free [`DataSeries`].
#[derive(Debug, Clone)]
enum SeriesBuf {
    Owned(Vec<f64>),
    Shared(Arc<[f64]>),
}

impl SeriesBuf {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            SeriesBuf::Owned(v) => v.as_slice(),
            SeriesBuf::Shared(a) => a.as_ref(),
        }
    }
}

/// Monotonicity classification computed over finite values in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Monotonicity {
    /// No finite element decreases relative to the previous finite element.
    Increasing,
    /// At least one decrease occurs and no increase occurs.
    Decreasing,
    /// Both increases and decreases occur.
    NonMonotonic,
}

/// Lazily computed `O(n)` summary statistics cached per [`DataSeries`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesStats {
    pub finite_bounds: Option<(f64, f64)>,
    pub monotonicity: Monotonicity,
    pub has_non_finite: bool,
    pub finite_count: usize,
}

/// A `'static + Send + Sync` 1D numeric series with zero-copy `Vec`/`Arc` ownership
/// and one-shot lazy statistics caching.
#[derive(Debug, Clone)]
pub struct DataSeries {
    buf: SeriesBuf,
    stats: OnceLock<SeriesStats>,
}

impl DataSeries {
    /// Creates a new owned series from a `Vec<f64>` without copying.
    #[inline]
    pub fn from_vec(values: Vec<f64>) -> Self {
        Self {
            buf: SeriesBuf::Owned(values),
            stats: OnceLock::new(),
        }
    }

    /// Creates a new shared series from an `Arc<[f64]>` without copying.
    #[inline]
    pub fn from_arc(values: Arc<[f64]>) -> Self {
        Self {
            buf: SeriesBuf::Shared(values),
            stats: OnceLock::new(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        self.buf.as_slice()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Returns cached summary statistics, computing them in a single `O(n)` pass on first access.
    #[inline]
    pub fn stats(&self) -> SeriesStats {
        *self.stats.get_or_init(|| compute_stats(self.as_slice()))
    }
}

impl From<Vec<f64>> for DataSeries {
    #[inline]
    fn from(values: Vec<f64>) -> Self {
        Self::from_vec(values)
    }
}

impl From<Arc<[f64]>> for DataSeries {
    #[inline]
    fn from(values: Arc<[f64]>) -> Self {
        Self::from_arc(values)
    }
}

impl From<&[f64]> for DataSeries {
    #[inline]
    fn from(values: &[f64]) -> Self {
        Self::from_vec(values.to_vec())
    }
}

impl From<&Vec<f64>> for DataSeries {
    #[inline]
    fn from(values: &Vec<f64>) -> Self {
        Self::from_vec(values.clone())
    }
}

impl<const N: usize> From<[f64; N]> for DataSeries {
    #[inline]
    fn from(values: [f64; N]) -> Self {
        Self::from_vec(values.to_vec())
    }
}

fn compute_stats(slice: &[f64]) -> SeriesStats {
    let mut has_non_finite = false;
    let mut start = 0usize;
    let mut first = 0.0_f64;
    let mut found = false;

    for (i, &v) in slice.iter().enumerate() {
        if v.is_finite() {
            first = v;
            start = i + 1;
            found = true;
            break;
        }
        has_non_finite = true;
    }

    if !found {
        return SeriesStats {
            finite_bounds: None,
            monotonicity: Monotonicity::Increasing,
            has_non_finite,
            finite_count: 0,
        };
    }

    let mut min_v = first;
    let mut max_v = first;
    let mut prev_v = first;
    let mut finite_count = 1usize;
    let mut has_inc = false;
    let mut has_dec = false;

    for &v in &slice[start..] {
        if !v.is_finite() {
            has_non_finite = true;
            continue;
        }
        finite_count += 1;
        if v < min_v {
            min_v = v;
        } else if v > max_v {
            max_v = v;
        }
        if v > prev_v {
            has_inc = true;
        } else if v < prev_v {
            has_dec = true;
        }
        prev_v = v;
    }

    let monotonicity = match (has_inc, has_dec) {
        (true, true) => Monotonicity::NonMonotonic,
        (false, true) => Monotonicity::Decreasing,
        _ => Monotonicity::Increasing,
    };

    SeriesStats {
        finite_bounds: Some((min_v, max_v)),
        monotonicity,
        has_non_finite,
        finite_count,
    }
}

/// Iterates over maximal contiguous index ranges where both `xs[i]` and `ys[i]` are finite.
///
/// Any `NaN`, `+Inf`, or `-Inf` in either slice splits the output into separate segments.
pub fn finite_segments<'a>(
    xs: &'a [f64],
    ys: &'a [f64],
) -> impl Iterator<Item = Range<usize>> + 'a {
    let len = xs.len().min(ys.len());
    let mut idx = 0usize;

    std::iter::from_fn(move || {
        while idx < len && !(xs[idx].is_finite() && ys[idx].is_finite()) {
            idx += 1;
        }
        if idx >= len {
            return None;
        }
        let start = idx;
        idx += 1;
        while idx < len && xs[idx].is_finite() && ys[idx].is_finite() {
            idx += 1;
        }
        Some(start..idx)
    })
}

/// Decimates a `(xs, ys)` line series for the given viewport transform and pixel padding.
///
/// 1. Validates equal lengths (`Error::DimensionMismatch`).
/// 2. Splits FIRST into maximal contiguous `is_finite()` segments so `NaN`/`Inf` gaps
///    inside a single pixel column are never bridged (fast-pathing `O(1)` when cached
///    stats confirm zero non-finite elements).
/// 3. Runs M4 pixel-column decimation for monotonic increasing or decreasing `xs`,
///    or display-space subpixel deduplication for non-monotonic `xs`.
pub fn decimate_line(
    xs: &DataSeries,
    ys: &DataSeries,
    vt: &ViewportTransform,
    pad_px: f64,
) -> Result<Vec<Vec<Point2>>> {
    if xs.len() != ys.len() {
        return Err(Error::DimensionMismatch {
            x_len: xs.len(),
            y_len: ys.len(),
        });
    }
    if xs.len() < 2 {
        return Ok(Vec::new());
    }

    let x_slice = xs.as_slice();
    let y_slice = ys.as_slice();
    let x_stats = xs.stats();
    let y_stats = ys.stats();
    let mono = x_stats.monotonicity;
    let clip_bounds = vt.padded_data_bbox(pad_px);
    let mut segments = Vec::new();

    if !x_stats.has_non_finite && !y_stats.has_non_finite {
        let out = match mono {
            Monotonicity::Increasing | Monotonicity::Decreasing => {
                m4_segment(x_slice, y_slice, mono, clip_bounds, vt, pad_px)
            }
            Monotonicity::NonMonotonic => subpixel_dedup_segment(x_slice, y_slice, vt),
        };
        if out.len() >= 2 {
            segments.push(out);
        }
        return Ok(segments);
    }

    for seg in finite_segments(x_slice, y_slice) {
        if seg.len() < 2 {
            continue;
        }
        let sx = &x_slice[seg.clone()];
        let sy = &y_slice[seg];
        let out = match mono {
            Monotonicity::Increasing | Monotonicity::Decreasing => {
                m4_segment(sx, sy, mono, clip_bounds, vt, pad_px)
            }
            Monotonicity::NonMonotonic => subpixel_dedup_segment(sx, sy, vt),
        };
        if out.len() >= 2 {
            segments.push(out);
        }
    }

    Ok(segments)
}

/// Emits up to 4 bucket indices `[first, min, max, last]` in strictly increasing
/// original chronological order without duplicate indices.
#[inline]
fn flush_bucket(
    wx: &[f64],
    wy: &[f64],
    first_i: usize,
    min_i: usize,
    max_i: usize,
    last_i: usize,
    out: &mut Vec<Point2>,
) {
    let mut idxs = [first_i, min_i, max_i, last_i];
    idxs.sort_unstable();
    let mut prev: Option<usize> = None;
    for i in idxs {
        if prev != Some(i) {
            out.push(Point2::new(wx[i], wy[i]));
            prev = Some(i);
        }
    }
}

fn m4_segment(
    sx: &[f64],
    sy: &[f64],
    mono: Monotonicity,
    clip_bounds: Bbox,
    vt: &ViewportTransform,
    pad_px: f64,
) -> Vec<Point2> {
    let n = sx.len();
    let vis_x0 = clip_bounds.x0;
    let vis_x1 = clip_bounds.x1;

    let (left, right) = match mono {
        Monotonicity::Increasing => (
            sx.partition_point(|&x| x < vis_x0),
            sx.partition_point(|&x| x <= vis_x1),
        ),
        Monotonicity::Decreasing => (
            sx.partition_point(|&x| x > vis_x1),
            sx.partition_point(|&x| x >= vis_x0),
        ),
        Monotonicity::NonMonotonic => unreachable!(),
    };

    if left == n || right == 0 {
        return Vec::new();
    }

    let win_start = left.saturating_sub(1);
    let win_end = (right + 1).min(n);
    let wx = &sx[win_start..win_end];
    let wy = &sy[win_start..win_end];
    let m = wx.len();
    if m < 2 {
        return Vec::new();
    }

    // Constant-x (vertical line) guard: avoid division by zero.
    if (wx[m - 1] - wx[0]).abs() == 0.0 {
        let mut min_i = 0usize;
        let mut max_i = 0usize;
        let mut min_y = wy[0];
        let mut max_y = wy[0];
        for (i, &y) in wy.iter().enumerate().skip(1) {
            if y < min_y {
                min_y = y;
                min_i = i;
            }
            if y > max_y {
                max_y = y;
                max_i = i;
            }
        }
        let mut out = Vec::with_capacity(4);
        flush_bucket(wx, wy, 0, min_i, max_i, m - 1, &mut out);
        return out;
    }

    let disp_w = vt.display_bbox.width();
    let x0 = vt.x_lim.0;
    let px_per_x = disp_w / (vt.x_lim.1 - x0);
    let pad = if pad_px.is_finite() {
        pad_px.max(0.0)
    } else {
        0.0
    };
    let bias = pad.ceil().max(0.0) + 16.0;
    let bias_i64 = bias as i64;
    let estimated = ((disp_w.ceil() as usize) + 8).saturating_mul(4).min(m);
    let mut out = Vec::with_capacity(estimated);

    // Handle optional exterior first neighbor (may lie far outside padded viewport).
    let inner_start = if wx[0] < vis_x0 || wx[0] > vis_x1 {
        out.push(Point2::new(wx[0], wy[0]));
        1
    } else {
        0
    };

    // Handle optional exterior last neighbor outside hot loop.
    let (inner_end, trailing_ext) =
        if m > inner_start + 1 && (wx[m - 1] < vis_x0 || wx[m - 1] > vis_x1) {
            (m - 1, Some(m - 1))
        } else {
            (m, None)
        };

    // Exact biased `floor()` across negative padding `[-pad..0.0)`:
    // for every point inside `[vis_x0, vis_x1]`, `(x - x0) * px_per_x + bias >= 15.0 > 0.0`,
    // so `((rel + bias) as i64) - bias_i64` matches `rel.floor() as i64` without merging
    // `[-1, 0)` and `[0, 1)`.
    if inner_start < inner_end {
        let mut cur_col = (((wx[inner_start] - x0) * px_per_x + bias) as i64) - bias_i64;
        let mut first_i = inner_start;
        let mut min_i = inner_start;
        let mut max_i = inner_start;
        let mut last_i = inner_start;
        let mut min_y = wy[inner_start];
        let mut max_y = wy[inner_start];

        let xs_in = &wx[(inner_start + 1)..inner_end];
        let ys_in = &wy[(inner_start + 1)..inner_end];

        for (off, (&x, &y)) in xs_in.iter().zip(ys_in.iter()).enumerate() {
            let i = inner_start + 1 + off;
            let col = (((x - x0) * px_per_x + bias) as i64) - bias_i64;
            if col == cur_col {
                if y < min_y {
                    min_y = y;
                    min_i = i;
                } else if y > max_y {
                    max_y = y;
                    max_i = i;
                }
                last_i = i;
            } else {
                flush_bucket(wx, wy, first_i, min_i, max_i, last_i, &mut out);
                cur_col = col;
                first_i = i;
                min_i = i;
                max_i = i;
                last_i = i;
                min_y = y;
                max_y = y;
            }
        }
        flush_bucket(wx, wy, first_i, min_i, max_i, last_i, &mut out);
    }

    if let Some(last_ext) = trailing_ext {
        out.push(Point2::new(wx[last_ext], wy[last_ext]));
    }

    out
}

fn subpixel_dedup_segment(sx: &[f64], sy: &[f64], vt: &ViewportTransform) -> Vec<Point2> {
    const MIN_DIST_SQ_PX: f64 = 0.25; // 0.5 px minimum step

    let n = sx.len();
    let mut out = Vec::with_capacity(n.min(4096));

    // Hoist viewport affine constants out of the 1M-point hot loop (zero divisions/branches).
    let x0 = vt.x_lim.0;
    let y0 = vt.y_lim.0;
    let scale_x = vt.display_bbox.width() / (vt.x_lim.1 - x0);
    let scale_y = if vt.y_down {
        -(vt.display_bbox.height() / (vt.y_lim.1 - y0))
    } else {
        vt.display_bbox.height() / (vt.y_lim.1 - y0)
    };
    let disp_x0 = vt.display_bbox.x0;
    let disp_y0 = if vt.y_down {
        vt.display_bbox.y1
    } else {
        vt.display_bbox.y0
    };

    out.push(Point2::new(sx[0], sy[0]));
    let mut last_dx = disp_x0 + (sx[0] - x0) * scale_x;
    let mut last_dy = disp_y0 + (sy[0] - y0) * scale_y;

    for (&x, &y) in sx[1..(n - 1)].iter().zip(sy[1..(n - 1)].iter()) {
        let dx_p = disp_x0 + (x - x0) * scale_x;
        let dy_p = disp_y0 + (y - y0) * scale_y;
        let ddx = dx_p - last_dx;
        let ddy = dy_p - last_dy;
        if ddx * ddx + ddy * ddy >= MIN_DIST_SQ_PX {
            out.push(Point2::new(x, y));
            last_dx = dx_p;
            last_dy = dy_p;
        }
    }

    let last = Point2::new(sx[n - 1], sy[n - 1]);
    if out.last() != Some(&last) || out.len() == 1 {
        out.push(last);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Bbox;

    fn make_vt(x_lim: (f64, f64), y_lim: (f64, f64), w: f64, h: f64) -> ViewportTransform {
        ViewportTransform::from_limits(x_lim, y_lim, Bbox::from_xywh(0.0, 0.0, w, h), true).unwrap()
    }

    #[test]
    fn data_series_conversions_and_lazy_stats() {
        let s_vec = DataSeries::from(vec![1.0, 2.0, 2.0, 5.0]);
        assert_eq!(
            s_vec.stats(),
            SeriesStats {
                finite_bounds: Some((1.0, 5.0)),
                monotonicity: Monotonicity::Increasing,
                has_non_finite: false,
                finite_count: 4,
            }
        );

        let arc: Arc<[f64]> = Arc::from([10.0, 5.0, f64::NAN, 2.0, -3.0]);
        let s_arc = DataSeries::from(arc);
        assert_eq!(
            s_arc.stats(),
            SeriesStats {
                finite_bounds: Some((-3.0, 10.0)),
                monotonicity: Monotonicity::Decreasing,
                has_non_finite: true,
                finite_count: 4,
            }
        );

        let raw = vec![1.0, 3.0, 2.0, 4.0];
        let s_ref = DataSeries::from(&raw);
        let s_slice = DataSeries::from(raw.as_slice());
        assert_eq!(s_ref.stats().monotonicity, Monotonicity::NonMonotonic);
        assert_eq!(s_slice.stats().finite_bounds, Some((1.0, 4.0)));

        let s_all_nan = DataSeries::from([f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(s_all_nan.stats().finite_bounds, None);
        assert!(s_all_nan.stats().has_non_finite);
        assert_eq!(s_all_nan.stats().finite_count, 0);

        let s_empty = DataSeries::from(Vec::new());
        assert!(s_empty.is_empty());
        assert_eq!(s_empty.stats().finite_bounds, None);

        let s_const = DataSeries::from([5.0, 5.0, 5.0]);
        assert_eq!(s_const.stats().finite_bounds, Some((5.0, 5.0)));
    }

    #[test]
    fn decimate_line_dimension_mismatch_errors() {
        let xs = DataSeries::from([0.0, 1.0, 2.0]);
        let ys = DataSeries::from([0.0, 1.0]);
        let vt = make_vt((0.0, 2.0), (0.0, 2.0), 100.0, 100.0);
        assert!(matches!(
            decimate_line(&xs, &ys, &vt, 0.0),
            Err(Error::DimensionMismatch { x_len: 3, y_len: 2 })
        ));
    }

    #[test]
    fn same_pixel_column_nan_never_bridges() {
        // All finite points fall inside pixel column 0 (x in [0.0, 0.5] on [0, 100] -> 100 px).
        let xs = DataSeries::from([0.0, 0.1, 0.2, 0.3, 0.4]);
        let ys = DataSeries::from([0.0, 1.0, f64::NAN, 2.0, 3.0]);
        let vt = make_vt((0.0, 100.0), (0.0, 10.0), 100.0, 100.0);
        let segs = decimate_line(&xs, &ys, &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0], vec![Point2::new(0.0, 0.0), Point2::new(0.1, 1.0)]);
        assert_eq!(segs[1], vec![Point2::new(0.3, 2.0), Point2::new(0.4, 3.0)]);
    }

    #[test]
    fn decreasing_x_m4_keeps_exterior_neighbors_and_viewport_span() {
        let xs = DataSeries::from([100.0, 60.0, 50.0, 30.0, 10.0, 0.0]);
        let ys = DataSeries::from([0.0, 1.0, 5.0, 2.0, 8.0, 4.0]);
        let vt = make_vt((20.0, 40.0), (0.0, 10.0), 200.0, 100.0);
        let segs = decimate_line(&xs, &ys, &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 1);
        // Should include right-side exterior neighbor x=50 and left-side neighbor x=10.
        assert_eq!(segs[0].first().unwrap().x, 50.0);
        assert_eq!(segs[0].last().unwrap().x, 10.0);

        // Two-point segment spanning completely across viewport is preserved.
        let span_x = DataSeries::from([100.0, 0.0]);
        let span_y = DataSeries::from([0.0, 10.0]);
        let span_segs = decimate_line(&span_x, &span_y, &vt, 0.0).unwrap();
        assert_eq!(span_segs.len(), 1);
        assert_eq!(span_segs[0].len(), 2);
    }

    #[test]
    fn constant_x_vertical_line_has_no_nan_and_no_duplicates() {
        let xs = DataSeries::from([5.0, 5.0, 5.0, 5.0, 5.0]);
        let ys = DataSeries::from([2.0, 10.0, -3.0, 4.0, 2.0]);
        let vt = make_vt((0.0, 10.0), (-5.0, 12.0), 200.0, 100.0);
        let segs = decimate_line(&xs, &ys, &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0],
            vec![
                Point2::new(5.0, 2.0),
                Point2::new(5.0, 10.0),
                Point2::new(5.0, -3.0),
                Point2::new(5.0, 2.0),
            ]
        );
        assert!(segs[0].iter().all(|p| p.is_finite()));
    }

    #[test]
    fn m4_preserves_chronological_order_and_deduplicates_indices() {
        // One pixel column containing first(0), max(1), min(2), last(3)
        let wx = [0.01, 0.02, 0.03, 0.04];
        let wy = [0.0, 9.0, -8.0, 1.0];
        let mut out = Vec::new();
        flush_bucket(&wx, &wy, 0, 2, 1, 3, &mut out);
        assert_eq!(
            out,
            vec![
                Point2::new(0.01, 0.0),
                Point2::new(0.02, 9.0),
                Point2::new(0.03, -8.0),
                Point2::new(0.04, 1.0),
            ]
        );

        // Duplicate min/first and max/last indices emit only 2 points.
        out.clear();
        flush_bucket(&wx, &wy, 0, 0, 3, 3, &mut out);
        assert_eq!(out, vec![Point2::new(0.01, 0.0), Point2::new(0.04, 1.0)]);
    }

    #[test]
    fn m4_100k_preserves_every_pixel_column_extrema() {
        let n = 100_000usize;
        let width_px = 400.0;
        let xs_vec: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let ys_vec: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64;
                (t * 0.037).sin() + if i == 50_123 { 5.0 } else { 0.0 }
            })
            .collect();

        let vt = make_vt((0.0, 1.0), (-2.0, 6.0), width_px, 300.0);
        let xs = DataSeries::from(xs_vec.clone());
        let ys = DataSeries::from(ys_vec.clone());
        let segs = decimate_line(&xs, &ys, &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 1);
        let out = &segs[0];
        assert!(out.len() <= (4.0 * width_px) as usize + 8);

        // Verify per-column min and max match the raw 100K input exactly.
        let mut raw_cols = std::collections::HashMap::<i64, (f64, f64)>::new();
        for (&x, &y) in xs_vec.iter().zip(ys_vec.iter()) {
            let col = ((x - 0.0) * width_px).floor() as i64;
            raw_cols
                .entry(col)
                .and_modify(|e| {
                    e.0 = e.0.min(y);
                    e.1 = e.1.max(y);
                })
                .or_insert((y, y));
        }
        let mut out_cols = std::collections::HashMap::<i64, (f64, f64)>::new();
        for p in out {
            let col = ((p.x - 0.0) * width_px).floor() as i64;
            out_cols
                .entry(col)
                .and_modify(|e| {
                    e.0 = e.0.min(p.y);
                    e.1 = e.1.max(p.y);
                })
                .or_insert((p.y, p.y));
        }
        assert_eq!(raw_cols, out_cols);
    }

    #[test]
    fn non_monotonic_subpixel_dedup_reduces_cluster_and_keeps_excursions() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        // Tight subpixel cluster around (0.5, 0.5).
        for i in 0..500 {
            let jitter = ((i % 5) as f64 - 2.0) * 1e-5;
            x.push(0.5 + jitter);
            y.push(0.5 - jitter);
        }
        // Big excursion then return to cluster.
        x.push(0.9);
        y.push(0.9);
        x.push(0.1);
        y.push(0.2);

        let vt = make_vt((0.0, 1.0), (0.0, 1.0), 100.0, 100.0);
        let segs = decimate_line(&DataSeries::from(x), &DataSeries::from(y), &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 1);
        assert!(segs[0].len() < 10);
        assert!(segs[0].contains(&Point2::new(0.9, 0.9)));
        assert_eq!(*segs[0].last().unwrap(), Point2::new(0.1, 0.2));
    }

    #[test]
    fn m4_exterior_neighbor_does_not_collapse_visible_columns() {
        let mut xs_vec = vec![-1e9];
        let mut ys_vec = vec![0.0];
        for i in 0..=1000 {
            let x = i as f64 * 0.1; // 0.0 ..= 100.0
            xs_vec.push(x);
            ys_vec.push((x * 0.5).sin());
        }

        let vt = make_vt((0.0, 100.0), (-2.0, 2.0), 100.0, 100.0);
        let segs = decimate_line(
            &DataSeries::from(xs_vec),
            &DataSeries::from(ys_vec),
            &vt,
            0.0,
        )
        .unwrap();
        assert_eq!(segs.len(), 1);
        let out = &segs[0];
        assert_eq!(out[0].x, -1e9);

        let visible_cols: std::collections::HashSet<i64> = out
            .iter()
            .filter(|p| p.x >= 0.0 && p.x <= 100.0)
            .map(|p| p.x.floor() as i64)
            .collect();
        assert!(
            visible_cols.len() >= 100,
            "expected >= 100 distinct visible columns, got {}",
            visible_cols.len()
        );
    }

    #[test]
    fn non_monotonic_subpixel_dedup_always_keeps_close_last_point() {
        // Non-monotonic x sequence where the final point is only 0.01 px from the prior kept point.
        let xs = DataSeries::from([0.0, 0.5, 0.2, 0.5, 0.5001]);
        let ys = DataSeries::from([0.0, 0.5, 0.2, 0.5, 0.5001]);
        let vt = make_vt((0.0, 1.0), (0.0, 1.0), 100.0, 100.0);
        let segs = decimate_line(&xs, &ys, &vt, 0.0).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(*segs[0].last().unwrap(), Point2::new(0.5001, 0.5001));
    }

    #[test]
    fn m4_negative_padding_columns_never_merge_with_zero_column() {
        // 1 px per data unit with 5 px padding -> visible window [-5.0, 105.0].
        // Points in [-1.0, 0.0) belong to column -1; points in [0.0, 1.0) belong to column 0.
        // Without exact biased floor(), [-1, 0) and [0, 1) would merge into bucket 0,
        // dropping one column's extrema.
        let xs = DataSeries::from([-3.0, -0.9, -0.5, -0.2, -0.1, 0.1, 0.4, 0.6, 0.9, 3.0]);
        let ys = DataSeries::from([0.0, 1.0, 10.0, -10.0, 2.0, 3.0, 20.0, -20.0, 4.0, 0.0]);
        let vt = make_vt((0.0, 100.0), (-25.0, 25.0), 100.0, 100.0);

        let segs = decimate_line(&xs, &ys, &vt, 5.0).unwrap();
        assert_eq!(segs.len(), 1);
        let out = &segs[0];

        // Extrema of column -1 (+10, -10) AND column 0 (+20, -20) must ALL survive.
        assert!(out.contains(&Point2::new(-0.5, 10.0)));
        assert!(out.contains(&Point2::new(-0.2, -10.0)));
        assert!(out.contains(&Point2::new(0.4, 20.0)));
        assert!(out.contains(&Point2::new(0.6, -20.0)));
    }
}
