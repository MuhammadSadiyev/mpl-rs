//! Strict `f64` 2D geometry, affine transforms, paths, and viewport clipping.

/// A 2D point in `f64` precision.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    #[inline]
    pub fn distance_sq(self, other: Point2) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }
}

/// An axis-aligned bounding box in `f64` precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bbox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Bbox {
    /// Returns an empty sentinel bounding box suitable for incremental expansion.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            x0: f64::INFINITY,
            y0: f64::INFINITY,
            x1: f64::NEG_INFINITY,
            y1: f64::NEG_INFINITY,
        }
    }

    /// Creates a bounding box from corner extents, normalizing `min`/`max` when finite.
    pub fn from_extents(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
            Self {
                x0: x0.min(x1),
                y0: y0.min(y1),
                x1: x0.max(x1),
                y1: y0.max(y1),
            }
        } else {
            Self::empty()
        }
    }

    /// Creates a bounding box from origin `(x, y)` and extents `(w, h)`.
    #[inline]
    pub fn from_xywh(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self::from_extents(x, y, x + w, y + h)
    }

    /// Computes the tight bounding box over all finite points in `points`.
    ///
    /// Returns `None` if no finite point exists.
    pub fn from_points(points: impl IntoIterator<Item = Point2>) -> Option<Self> {
        let mut bbox = Self::empty();
        for p in points {
            bbox.include_point(p);
        }
        bbox.is_valid().then_some(bbox)
    }

    /// Returns `true` when all bounds are finite and `x0 <= x1 && y0 <= y1`.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.x0.is_finite()
            && self.y0.is_finite()
            && self.x1.is_finite()
            && self.y1.is_finite()
            && self.x0 <= self.x1
            && self.y0 <= self.y1
    }

    #[inline]
    pub fn width(&self) -> f64 {
        if self.is_valid() {
            self.x1 - self.x0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn height(&self) -> f64 {
        if self.is_valid() {
            self.y1 - self.y0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn center(&self) -> Point2 {
        Point2::new(
            self.x0 + (self.x1 - self.x0) * 0.5,
            self.y0 + (self.y1 - self.y0) * 0.5,
        )
    }

    /// Expands this bounding box to include `p`, ignoring non-finite coordinates.
    #[inline]
    pub fn include_point(&mut self, p: Point2) {
        if !p.is_finite() {
            return;
        }
        if p.x < self.x0 {
            self.x0 = p.x;
        }
        if p.x > self.x1 {
            self.x1 = p.x;
        }
        if p.y < self.y0 {
            self.y0 = p.y;
        }
        if p.y > self.y1 {
            self.y1 = p.y;
        }
    }

    /// Returns the union of `self` and `other`, ignoring invalid boxes.
    pub fn union(&self, other: Bbox) -> Bbox {
        match (self.is_valid(), other.is_valid()) {
            (false, false) => Bbox::empty(),
            (true, false) => *self,
            (false, true) => other,
            (true, true) => Bbox {
                x0: self.x0.min(other.x0),
                y0: self.y0.min(other.y0),
                x1: self.x1.max(other.x1),
                y1: self.y1.max(other.y1),
            },
        }
    }

    /// Expands the box symmetrically by `(pad_x, pad_y)` on each side.
    pub fn expand(&self, pad_x: f64, pad_y: f64) -> Bbox {
        self.expand_sides(pad_x, pad_y, pad_x, pad_y)
    }

    /// Expands the box independently on each side.
    pub fn expand_sides(&self, left: f64, top: f64, right: f64, bottom: f64) -> Bbox {
        if !self.is_valid() {
            return Bbox::empty();
        }
        Bbox::from_extents(
            self.x0 - left,
            self.y0 - top,
            self.x1 + right,
            self.y1 + bottom,
        )
    }

    /// Returns `true` if `p` is finite and lies inside or on the boundary of `self`.
    #[inline]
    pub fn contains(&self, p: Point2) -> bool {
        self.is_valid()
            && p.is_finite()
            && p.x >= self.x0
            && p.x <= self.x1
            && p.y >= self.y0
            && p.y <= self.y1
    }

    /// Returns `true` if `self` and `other` share non-zero interior overlap.
    ///
    /// Edge-touching boxes are NOT considered intersecting.
    #[inline]
    pub fn intersects(&self, other: Bbox) -> bool {
        self.is_valid()
            && other.is_valid()
            && self.x0 < other.x1
            && self.x1 > other.x0
            && self.y0 < other.y1
            && self.y1 > other.y0
    }
}

/// A 2D affine transformation in `f64` precision.
///
/// Transforms a point `(x, y)` to:
/// - `x' = a * x + c * y + e`
/// - `y' = b * x + d * y + f`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Affine2D {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    #[inline]
    pub const fn translate(tx: f64, ty: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: ty,
        }
    }

    #[inline]
    pub const fn scale(sx: f64, sy: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: 0.0,
            f: 0.0,
        }
    }

    #[inline]
    pub fn rotate_rad(theta: f64) -> Self {
        let (sin, cos) = theta.sin_cos();
        Self {
            a: cos,
            b: sin,
            c: -sin,
            d: cos,
            e: 0.0,
            f: 0.0,
        }
    }

    #[inline]
    pub fn rotate_deg(deg: f64) -> Self {
        Self::rotate_rad(deg.to_radians())
    }

    /// Rotates counter-clockwise by `theta` radians around `(cx, cy)`.
    pub fn rotate_around(theta: f64, cx: f64, cy: f64) -> Self {
        Self::translate(-cx, -cy)
            .then(Self::rotate_rad(theta))
            .then(Self::translate(cx, cy))
    }

    /// Composes `self` followed by `next` (`p -> next(self(p))`).
    #[inline]
    pub fn then(self, next: Affine2D) -> Affine2D {
        Affine2D {
            a: next.a * self.a + next.c * self.b,
            b: next.b * self.a + next.d * self.b,
            c: next.a * self.c + next.c * self.d,
            d: next.b * self.c + next.d * self.d,
            e: next.a * self.e + next.c * self.f + next.e,
            f: next.b * self.e + next.d * self.f + next.f,
        }
    }

    /// Returns the inverse transform, or `None` if the matrix is singular or non-finite.
    pub fn invert(&self) -> Option<Affine2D> {
        let det = self.a * self.d - self.b * self.c;
        if !det.is_finite() || det.abs() <= 1e-30 {
            return None;
        }
        let inv_det = 1.0 / det;
        let inv = Affine2D {
            a: self.d * inv_det,
            b: -self.b * inv_det,
            c: -self.c * inv_det,
            d: self.a * inv_det,
            e: (self.c * self.f - self.d * self.e) * inv_det,
            f: (self.b * self.e - self.a * self.f) * inv_det,
        };
        (inv.a.is_finite()
            && inv.b.is_finite()
            && inv.c.is_finite()
            && inv.d.is_finite()
            && inv.e.is_finite()
            && inv.f.is_finite())
        .then_some(inv)
    }

    #[inline]
    pub fn transform_point(&self, p: Point2) -> Point2 {
        Point2::new(
            self.a * p.x + self.c * p.y + self.e,
            self.b * p.x + self.d * p.y + self.f,
        )
    }

    /// Returns the tight axis-aligned bounding box of the transformed corners of `bbox`.
    pub fn transform_bbox(&self, bbox: Bbox) -> Bbox {
        if !bbox.is_valid() {
            return Bbox::empty();
        }
        let corners = [
            Point2::new(bbox.x0, bbox.y0),
            Point2::new(bbox.x1, bbox.y0),
            Point2::new(bbox.x1, bbox.y1),
            Point2::new(bbox.x0, bbox.y1),
        ];
        let mut out = Bbox::empty();
        for c in corners {
            out.include_point(self.transform_point(c));
        }
        out
    }

    /// Builds an affine mapping from `src` to `dst`.
    ///
    /// Returns `None` if either box is invalid or `src` has zero width or height.
    pub fn from_bboxes(src: Bbox, dst: Bbox) -> Option<Affine2D> {
        if !src.is_valid() || !dst.is_valid() {
            return None;
        }
        let sw = src.width();
        let sh = src.height();
        if sw <= 0.0 || sh <= 0.0 {
            return None;
        }
        let sx = dst.width() / sw;
        let sy = dst.height() / sh;
        let t = Affine2D {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: dst.x0 - src.x0 * sx,
            f: dst.y0 - src.y0 * sy,
        };
        (sx.is_finite() && sy.is_finite() && t.e.is_finite() && t.f.is_finite()).then_some(t)
    }
}

/// High-precision `data <-> display` viewport mapping in `f64`.
///
/// Supports directed axis limits (`x_lim`, `y_lim`), including inverted axes such as
/// `xlim(10.0, 0.0)`. Always subtracts the origin before scaling to avoid catastrophic
/// cancellation on large-offset ranges such as `[1e9, 1e9 + 1e-3]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportTransform {
    pub x_lim: (f64, f64),
    pub y_lim: (f64, f64),
    pub display_bbox: Bbox,
    pub y_down: bool,
}

impl ViewportTransform {
    /// Creates a validated viewport transform from an axis-aligned `data_bbox`.
    ///
    /// Returns `None` if either bounding box is invalid or has a non-positive span.
    pub fn new(data_bbox: Bbox, display_bbox: Bbox, y_down: bool) -> Option<Self> {
        if !data_bbox.is_valid() {
            return None;
        }
        Self::from_limits(
            (data_bbox.x0, data_bbox.x1),
            (data_bbox.y0, data_bbox.y1),
            display_bbox,
            y_down,
        )
    }

    /// Creates a validated viewport transform from directed axis limits `(x0, x1)` and `(y0, y1)`.
    ///
    /// Inverted axes (`x0 > x1` or `y0 > y1`) are supported. Returns `None` if any limit is
    /// non-finite, either span is zero or non-finite, or `display_bbox` is invalid/empty.
    pub fn from_limits(
        x_lim: (f64, f64),
        y_lim: (f64, f64),
        display_bbox: Bbox,
        y_down: bool,
    ) -> Option<Self> {
        if !x_lim.0.is_finite()
            || !x_lim.1.is_finite()
            || !y_lim.0.is_finite()
            || !y_lim.1.is_finite()
            || !display_bbox.is_valid()
        {
            return None;
        }
        let data_dx = x_lim.1 - x_lim.0;
        let data_dy = y_lim.1 - y_lim.0;
        if !data_dx.is_finite()
            || !data_dy.is_finite()
            || data_dx == 0.0
            || data_dy == 0.0
            || display_bbox.width() <= 0.0
            || display_bbox.height() <= 0.0
        {
            return None;
        }
        Some(Self {
            x_lim,
            y_lim,
            display_bbox,
            y_down,
        })
    }

    /// Returns the normalized axis-aligned bounding box of the visible data limits.
    #[inline]
    pub fn data_bbox(&self) -> Bbox {
        Bbox::from_extents(self.x_lim.0, self.y_lim.0, self.x_lim.1, self.y_lim.1)
    }

    /// Maps a point from data space to display (pixel) space.
    #[inline]
    pub fn data_to_display(&self, p: Point2) -> Point2 {
        let data_dx = self.x_lim.1 - self.x_lim.0;
        let data_dy = self.y_lim.1 - self.y_lim.0;
        let disp_w = self.display_bbox.x1 - self.display_bbox.x0;
        let disp_h = self.display_bbox.y1 - self.display_bbox.y0;

        let tx = (p.x - self.x_lim.0) / data_dx;
        let ty = (p.y - self.y_lim.0) / data_dy;

        let x = self.display_bbox.x0 + tx * disp_w;
        let y = if self.y_down {
            self.display_bbox.y1 - ty * disp_h
        } else {
            self.display_bbox.y0 + ty * disp_h
        };
        Point2::new(x, y)
    }

    /// Maps a point from display (pixel) space back to data space.
    #[inline]
    pub fn display_to_data(&self, p: Point2) -> Point2 {
        let data_dx = self.x_lim.1 - self.x_lim.0;
        let data_dy = self.y_lim.1 - self.y_lim.0;
        let disp_w = self.display_bbox.x1 - self.display_bbox.x0;
        let disp_h = self.display_bbox.y1 - self.display_bbox.y0;

        let tx = (p.x - self.display_bbox.x0) / disp_w;
        let ty = if self.y_down {
            (self.display_bbox.y1 - p.y) / disp_h
        } else {
            (p.y - self.display_bbox.y0) / disp_h
        };

        Point2::new(self.x_lim.0 + tx * data_dx, self.y_lim.0 + ty * data_dy)
    }

    /// Expands the normalized data bbox outward by the data-space equivalent of `pad_px` pixels.
    ///
    /// Uses `.abs()` on axis spans so padding always expands outward even when an axis is
    /// inverted (`x_lim = (10.0, 0.0)`) or display coordinates are `y_down`.
    pub fn padded_data_bbox(&self, pad_px: f64) -> Bbox {
        let pad = if pad_px.is_finite() {
            pad_px.max(0.0)
        } else {
            0.0
        };
        let dx = pad * ((self.x_lim.1 - self.x_lim.0).abs() / self.display_bbox.width().abs());
        let dy = pad * ((self.y_lim.1 - self.y_lim.0).abs() / self.display_bbox.height().abs());
        self.data_bbox().expand(dx, dy)
    }
}

/// Returns the display-space pixel padding for viewport pre-clipping of a stroked line.
#[inline]
pub fn clip_line_padding_px(linewidth: f64) -> f64 {
    let lw = if linewidth.is_finite() {
        linewidth.max(0.0)
    } else {
        0.0
    };
    lw * 2.0 + 4.0
}

/// A single vector path command in `f64` precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathCmd {
    MoveTo(Point2),
    LineTo(Point2),
    QuadTo {
        ctrl: Point2,
        to: Point2,
    },
    CubicTo {
        ctrl1: Point2,
        ctrl2: Point2,
        to: Point2,
    },
    Close,
}

/// A backend-agnostic 2D vector path stored in `f64` precision.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Path {
    cmds: Vec<PathCmd>,
}

impl Path {
    #[inline]
    pub fn new() -> Self {
        Self { cmds: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            cmds: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn move_to(&mut self, p: Point2) {
        self.cmds.push(PathCmd::MoveTo(p));
    }

    #[inline]
    pub fn line_to(&mut self, p: Point2) {
        self.cmds.push(PathCmd::LineTo(p));
    }

    #[inline]
    pub fn quad_to(&mut self, ctrl: Point2, to: Point2) {
        self.cmds.push(PathCmd::QuadTo { ctrl, to });
    }

    #[inline]
    pub fn cubic_to(&mut self, ctrl1: Point2, ctrl2: Point2, to: Point2) {
        self.cmds.push(PathCmd::CubicTo { ctrl1, ctrl2, to });
    }

    #[inline]
    pub fn close(&mut self) {
        self.cmds.push(PathCmd::Close);
    }

    /// Creates a closed rectangular path for `bbox`.
    pub fn rect(bbox: Bbox) -> Self {
        if !bbox.is_valid() {
            return Self::new();
        }
        let mut p = Self::with_capacity(5);
        p.move_to(Point2::new(bbox.x0, bbox.y0));
        p.line_to(Point2::new(bbox.x1, bbox.y0));
        p.line_to(Point2::new(bbox.x1, bbox.y1));
        p.line_to(Point2::new(bbox.x0, bbox.y1));
        p.close();
        p
    }

    #[inline]
    pub fn cmds(&self) -> &[PathCmd] {
        &self.cmds
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cmds.len()
    }

    /// Returns a new path with every point transformed by `affine`.
    pub fn transform(&self, affine: Affine2D) -> Path {
        let mut out = Path::with_capacity(self.cmds.len());
        for &cmd in &self.cmds {
            let transformed = match cmd {
                PathCmd::MoveTo(p) => PathCmd::MoveTo(affine.transform_point(p)),
                PathCmd::LineTo(p) => PathCmd::LineTo(affine.transform_point(p)),
                PathCmd::QuadTo { ctrl, to } => PathCmd::QuadTo {
                    ctrl: affine.transform_point(ctrl),
                    to: affine.transform_point(to),
                },
                PathCmd::CubicTo { ctrl1, ctrl2, to } => PathCmd::CubicTo {
                    ctrl1: affine.transform_point(ctrl1),
                    ctrl2: affine.transform_point(ctrl2),
                    to: affine.transform_point(to),
                },
                PathCmd::Close => PathCmd::Close,
            };
            out.cmds.push(transformed);
        }
        out
    }

    /// Appends all commands from `other` onto `self`.
    #[inline]
    pub fn extend_from_path(&mut self, other: &Path) {
        self.cmds.extend_from_slice(&other.cmds);
    }

    /// Computes the control-point bounding box over all finite coordinates in the path.
    pub fn bbox(&self) -> Option<Bbox> {
        let mut bbox = Bbox::empty();
        for &cmd in &self.cmds {
            match cmd {
                PathCmd::MoveTo(p) | PathCmd::LineTo(p) => bbox.include_point(p),
                PathCmd::QuadTo { ctrl, to } => {
                    bbox.include_point(ctrl);
                    bbox.include_point(to);
                }
                PathCmd::CubicTo { ctrl1, ctrl2, to } => {
                    bbox.include_point(ctrl1);
                    bbox.include_point(ctrl2);
                    bbox.include_point(to);
                }
                PathCmd::Close => {}
            }
        }
        bbox.is_valid().then_some(bbox)
    }
}

/// Clips a line segment `(p0, p1)` against `bounds` using Liang–Barsky in `f64`.
///
/// Returns `None` if either endpoint is non-finite, `bounds` is invalid, or the
/// segment does not intersect `bounds`.
pub fn clip_segment(p0: Point2, p1: Point2, bounds: Bbox) -> Option<(Point2, Point2)> {
    if !bounds.is_valid() || !p0.is_finite() || !p1.is_finite() {
        return None;
    }

    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }

    if dx == 0.0 && dy == 0.0 {
        return bounds.contains(p0).then_some((p0, p1));
    }

    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let tests = [
        (-dx, p0.x - bounds.x0),
        (dx, bounds.x1 - p0.x),
        (-dy, p0.y - bounds.y0),
        (dy, bounds.y1 - p0.y),
    ];

    for (p, q) in tests {
        if !q.is_finite() {
            return None;
        }
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
            continue;
        }
        let r = q / p;
        if p < 0.0 {
            if r > t1 {
                return None;
            }
            if r > t0 {
                t0 = r;
            }
        } else {
            if r < t0 {
                return None;
            }
            if r < t1 {
                t1 = r;
            }
        }
    }

    let c0 = if t0 == 0.0 {
        p0
    } else {
        Point2::new(
            (p0.x + t0 * dx).clamp(bounds.x0, bounds.x1),
            (p0.y + t0 * dy).clamp(bounds.y0, bounds.y1),
        )
    };
    let c1 = if t1 == 1.0 {
        p1
    } else {
        Point2::new(
            (p0.x + t1 * dx).clamp(bounds.x0, bounds.x1),
            (p0.y + t1 * dy).clamp(bounds.y0, bounds.y1),
        )
    };

    Some((c0, c1))
}

/// Clips a polyline to `clip_bounds`, splitting into separate subpaths on non-finite
/// points (`NaN`/`Inf`) and whenever a segment leaves the clip rectangle.
pub fn clip_polyline_to_path(points: &[Point2], clip_bounds: Bbox) -> Path {
    if !clip_bounds.is_valid() || points.len() < 2 {
        return Path::new();
    }

    let mut path = Path::with_capacity(points.len());
    let mut prev: Option<Point2> = None;
    let mut last_out: Option<Point2> = None;

    for &p in points {
        if !p.is_finite() {
            prev = None;
            last_out = None;
            continue;
        }
        if let Some(p0) = prev {
            if let Some((c0, c1)) = clip_segment(p0, p, clip_bounds) {
                let connected = matches!(
                    last_out,
                    Some(last) if last.x == c0.x && last.y == c0.y
                );
                if connected {
                    path.line_to(c1);
                } else {
                    path.move_to(c0);
                    path.line_to(c1);
                }
                last_out = Some(c1);
            } else {
                last_out = None;
            }
        }
        prev = Some(p);
    }

    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} and {b} to be within {tol} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn affine_identity_translate_scale_rotate_and_composition() {
        let p = Point2::new(2.0, 3.0);
        assert_eq!(Affine2D::identity().transform_point(p), p);

        let t = Affine2D::translate(10.0, -4.0);
        assert_eq!(t.transform_point(p), Point2::new(12.0, -1.0));

        let s = Affine2D::scale(3.0, 2.0);
        assert_eq!(s.transform_point(p), Point2::new(6.0, 6.0));

        let r90 = Affine2D::rotate_rad(FRAC_PI_2);
        let rp = r90.transform_point(Point2::new(1.0, 0.0));
        assert_close(rp.x, 0.0, 1e-12);
        assert_close(rp.y, 1.0, 1e-12);

        let composed = s.then(t).then(Affine2D::rotate_deg(90.0));
        let cp = composed.transform_point(p);
        let expected =
            Affine2D::rotate_deg(90.0).transform_point(t.transform_point(s.transform_point(p)));
        assert_close(cp.x, expected.x, 1e-12);
        assert_close(cp.y, expected.y, 1e-12);
    }

    #[test]
    fn affine_invert_round_trip_and_singular() {
        let m = Affine2D::translate(-5.0, 7.0)
            .then(Affine2D::scale(2.5, -4.0))
            .then(Affine2D::rotate_deg(37.0));
        let inv = m.invert().expect("invertible");
        let p = Point2::new(123.456, -789.012);
        let rt = inv.transform_point(m.transform_point(p));
        assert_close(rt.x, p.x, 1e-10);
        assert_close(rt.y, p.y, 1e-10);

        assert!(Affine2D::scale(1.0, 0.0).invert().is_none());
        assert!(Affine2D::scale(0.0, 0.0).invert().is_none());
        let nan_m = Affine2D::translate(f64::NAN, 0.0);
        assert!(nan_m.invert().is_none());
    }

    #[test]
    fn affine_transform_bbox_rotations() {
        let unit = Bbox::from_extents(-1.0, -2.0, 1.0, 2.0);
        let b90 = Affine2D::rotate_deg(90.0).transform_bbox(unit);
        assert_close(b90.x0, -2.0, 1e-12);
        assert_close(b90.x1, 2.0, 1e-12);
        assert_close(b90.y0, -1.0, 1e-12);
        assert_close(b90.y1, 1.0, 1e-12);

        let sq = Bbox::from_extents(-1.0, -1.0, 1.0, 1.0);
        let b45 = Affine2D::rotate_deg(45.0).transform_bbox(sq);
        let half_diag = 2.0_f64.sqrt();
        assert_close(b45.x0, -half_diag, 1e-12);
        assert_close(b45.x1, half_diag, 1e-12);
        assert_close(b45.y0, -half_diag, 1e-12);
        assert_close(b45.y1, half_diag, 1e-12);
    }

    #[test]
    fn affine_from_bboxes_handles_invalid_and_zero_span() {
        let src = Bbox::from_extents(0.0, 0.0, 10.0, 20.0);
        let dst = Bbox::from_extents(100.0, 200.0, 300.0, 600.0);
        let m = Affine2D::from_bboxes(src, dst).unwrap();
        assert_eq!(
            m.transform_point(Point2::new(5.0, 10.0)),
            Point2::new(200.0, 400.0)
        );

        assert!(Affine2D::from_bboxes(Bbox::from_extents(1.0, 0.0, 1.0, 5.0), dst).is_none());
        assert!(Affine2D::from_bboxes(Bbox::empty(), dst).is_none());
    }

    #[test]
    fn viewport_transform_round_trip_and_y_down() {
        let data = Bbox::from_extents(-10.0, 0.0, 10.0, 100.0);
        let disp = Bbox::from_extents(50.0, 20.0, 450.0, 220.0);

        let vt_down = ViewportTransform::new(data, disp, true).unwrap();
        // Data bottom-left maps to display bottom-left (max y when y_down=true).
        assert_eq!(
            vt_down.data_to_display(Point2::new(-10.0, 0.0)),
            Point2::new(50.0, 220.0)
        );
        assert_eq!(
            vt_down.data_to_display(Point2::new(10.0, 100.0)),
            Point2::new(450.0, 20.0)
        );
        let p = Point2::new(3.5, 42.25);
        let rt = vt_down.display_to_data(vt_down.data_to_display(p));
        assert_close(rt.x, p.x, 1e-12);
        assert_close(rt.y, p.y, 1e-12);

        let vt_up = ViewportTransform::new(data, disp, false).unwrap();
        assert_eq!(
            vt_up.data_to_display(Point2::new(-10.0, 0.0)),
            Point2::new(50.0, 20.0)
        );
        assert_eq!(
            vt_up.data_to_display(Point2::new(10.0, 100.0)),
            Point2::new(450.0, 220.0)
        );
    }

    #[test]
    fn viewport_transform_preserves_f64_precision_on_large_offset() {
        let base = 1_000_000_000.0_f64;
        let span = 0.001_f64;
        // Confirm f32 would completely collapse this range to zero width.
        assert_eq!(base as f32, (base + span) as f32);

        let data = Bbox::from_extents(base, base, base + span, base + span);
        let disp = Bbox::from_extents(0.0, 0.0, 1000.0, 500.0);
        let vt = ViewportTransform::new(data, disp, true).unwrap();

        // Exact endpoints map with zero error.
        assert_eq!(
            vt.data_to_display(Point2::new(data.x0, data.y0)),
            Point2::new(0.0, 500.0)
        );
        assert_eq!(
            vt.data_to_display(Point2::new(data.x1, data.y1)),
            Point2::new(1000.0, 0.0)
        );

        // At 1e9, f64 ULP is ~1.19e-7, so 0.5 ULP over a 0.001 span is ~0.06 px on 1000 px.
        let mid_data = Point2::new(base + span * 0.5, base + span * 0.5);
        let mid_disp = vt.data_to_display(mid_data);
        assert_close(mid_disp.x, 500.0, 0.1);
        assert_close(mid_disp.y, 250.0, 0.1);

        // An exact f64 midpoint (no input rounding error between bounds and query)
        // maps to display midpoint within sub-nanopixel tolerance.
        let exact_x0 = 1_000_000_000.0_f64;
        let exact_x1 = exact_x0 + 8192.0 * (2.0_f64.powi(-23)); // exactly 8192 ULPs (~0.000977)
        let exact_data = Bbox::from_extents(exact_x0, exact_x0, exact_x1, exact_x1);
        let exact_vt = ViewportTransform::new(exact_data, disp, true).unwrap();
        let exact_mid = Point2::new(
            exact_x0 + 4096.0 * (2.0_f64.powi(-23)),
            exact_x0 + 4096.0 * (2.0_f64.powi(-23)),
        );
        let exact_disp = exact_vt.data_to_display(exact_mid);
        assert_close(exact_disp.x, 500.0, 1e-12);
        assert_close(exact_disp.y, 250.0, 1e-12);
    }

    #[test]
    fn bbox_nan_handling_and_intersects() {
        let pts = [
            Point2::new(f64::NAN, 1.0),
            Point2::new(2.0, f64::INFINITY),
            Point2::new(-1.0, 4.0),
            Point2::new(3.0, -2.0),
        ];
        let b = Bbox::from_points(pts).unwrap();
        assert_eq!(b, Bbox::from_extents(-1.0, -2.0, 3.0, 4.0));

        assert!(
            Bbox::from_points([
                Point2::new(f64::NAN, f64::NAN),
                Point2::new(f64::INFINITY, 0.0),
            ])
            .is_none()
        );

        let a = Bbox::from_extents(0.0, 0.0, 10.0, 10.0);
        assert!(a.intersects(Bbox::from_extents(5.0, 5.0, 15.0, 15.0)));
        assert!(!a.intersects(Bbox::from_extents(10.0, 0.0, 20.0, 10.0))); // edge-touching
        assert!(!a.intersects(Bbox::from_extents(11.0, 0.0, 20.0, 10.0))); // disjoint
        assert!(!a.intersects(Bbox::empty()));
    }

    #[test]
    fn clip_segment_all_cases() {
        let b = Bbox::from_extents(0.0, 0.0, 10.0, 10.0);

        // Fully inside.
        assert_eq!(
            clip_segment(Point2::new(1.0, 2.0), Point2::new(8.0, 9.0), b),
            Some((Point2::new(1.0, 2.0), Point2::new(8.0, 9.0)))
        );
        // Fully outside.
        assert!(clip_segment(Point2::new(-5.0, 2.0), Point2::new(-1.0, 8.0), b).is_none());
        // Single edge crossing.
        let (c0, c1) = clip_segment(Point2::new(-10.0, 5.0), Point2::new(4.0, 5.0), b).unwrap();
        assert_eq!(c0, Point2::new(0.0, 5.0));
        assert_eq!(c1, Point2::new(4.0, 5.0));
        // Two edge crossings.
        let (c0, c1) = clip_segment(Point2::new(-5.0, -5.0), Point2::new(15.0, 15.0), b).unwrap();
        assert_eq!(c0, Point2::new(0.0, 0.0));
        assert_eq!(c1, Point2::new(10.0, 10.0));
        // On-boundary horizontal and vertical segments.
        assert_eq!(
            clip_segment(Point2::new(-2.0, 0.0), Point2::new(12.0, 0.0), b),
            Some((Point2::new(0.0, 0.0), Point2::new(10.0, 0.0)))
        );
        assert_eq!(
            clip_segment(Point2::new(10.0, -2.0), Point2::new(10.0, 12.0), b),
            Some((Point2::new(10.0, 0.0), Point2::new(10.0, 10.0)))
        );
        // Non-finite endpoints.
        assert!(clip_segment(Point2::new(f64::NAN, 5.0), Point2::new(5.0, 5.0), b).is_none());
        assert!(clip_segment(Point2::new(0.0, 0.0), Point2::new(f64::INFINITY, 5.0), b).is_none());
    }

    #[test]
    fn padded_clipping_preserves_thick_edge_line_and_splits_nan() {
        let data = Bbox::from_extents(0.0, 0.0, 100.0, 100.0);
        let disp = Bbox::from_extents(0.0, 0.0, 200.0, 200.0); // 2 px per data unit
        let vt = ViewportTransform::new(data, disp, true).unwrap();
        let pad_px = clip_line_padding_px(4.0); // 12 px = 6 data units
        let clip_bounds = vt.padded_data_bbox(pad_px);

        // Slightly outside top edge (y = 102, only 4 px outside) -> kept.
        let near_edge = [Point2::new(10.0, 102.0), Point2::new(90.0, 102.0)];
        let p = clip_polyline_to_path(&near_edge, clip_bounds);
        assert_eq!(p.len(), 2);

        // Far outside (y = 120, 40 px outside) -> dropped.
        let far_out = [Point2::new(10.0, 120.0), Point2::new(90.0, 120.0)];
        assert!(clip_polyline_to_path(&far_out, clip_bounds).is_empty());

        // NaN in the middle splits into 2 MoveTo subpaths.
        let with_nan = [
            Point2::new(10.0, 10.0),
            Point2::new(30.0, 30.0),
            Point2::new(50.0, f64::NAN),
            Point2::new(70.0, 70.0),
            Point2::new(90.0, 90.0),
        ];
        let split = clip_polyline_to_path(&with_nan, clip_bounds);
        let move_count = split
            .cmds()
            .iter()
            .filter(|c| matches!(c, PathCmd::MoveTo(_)))
            .count();
        assert_eq!(move_count, 2);
    }

    #[test]
    fn viewport_padded_bbox_expands_outward_for_inverted_x_and_y_down() {
        let disp = Bbox::from_extents(0.0, 0.0, 200.0, 100.0);
        let vt = ViewportTransform::from_limits((10.0, 0.0), (0.0, 100.0), disp, true).unwrap();

        // Inverted X maps x=10 to left edge and x=0 to right edge.
        assert_eq!(
            vt.data_to_display(Point2::new(10.0, 0.0)),
            Point2::new(0.0, 100.0)
        );
        assert_eq!(
            vt.data_to_display(Point2::new(0.0, 100.0)),
            Point2::new(200.0, 0.0)
        );
        let p = Point2::new(7.25, 33.5);
        let rt = vt.display_to_data(vt.data_to_display(p));
        assert_close(rt.x, p.x, 1e-12);
        assert_close(rt.y, p.y, 1e-12);

        // Padding of 10 px must expand outward on all 4 sides despite negative X scale and y_down.
        let padded = vt.padded_data_bbox(10.0);
        assert_close(padded.x0, -0.5, 1e-12);
        assert_close(padded.x1, 10.5, 1e-12);
        assert_close(padded.y0, -10.0, 1e-12);
        assert_close(padded.y1, 110.0, 1e-12);
    }

    #[test]
    fn clip_polyline_splits_on_inf_and_drops_isolated_points() {
        let b = Bbox::from_extents(0.0, 0.0, 100.0, 100.0);

        let with_infs = [
            Point2::new(10.0, 10.0),
            Point2::new(20.0, 20.0),
            Point2::new(30.0, f64::INFINITY),
            Point2::new(40.0, 40.0),
            Point2::new(50.0, 50.0),
            Point2::new(f64::NEG_INFINITY, 60.0),
            Point2::new(70.0, 70.0),
            Point2::new(80.0, 80.0),
        ];
        let split = clip_polyline_to_path(&with_infs, b);
        let move_count = split
            .cmds()
            .iter()
            .filter(|c| matches!(c, PathCmd::MoveTo(_)))
            .count();
        assert_eq!(move_count, 3);

        // Isolated finite points surrounded by NaN or ±Inf emit zero commands (no dangling MoveTo).
        assert!(
            clip_polyline_to_path(
                &[
                    Point2::new(f64::NAN, 0.0),
                    Point2::new(50.0, 50.0),
                    Point2::new(f64::NAN, 0.0),
                ],
                b
            )
            .is_empty()
        );
        assert!(
            clip_polyline_to_path(
                &[
                    Point2::new(f64::INFINITY, 0.0),
                    Point2::new(50.0, 50.0),
                    Point2::new(f64::NEG_INFINITY, 0.0),
                ],
                b
            )
            .is_empty()
        );
    }

    #[test]
    fn path_supports_quad_cubic_and_close_commands() {
        let mut p = Path::new();
        p.move_to(Point2::new(0.0, 0.0));
        p.quad_to(Point2::new(10.0, 20.0), Point2::new(20.0, 0.0));
        p.cubic_to(
            Point2::new(25.0, -10.0),
            Point2::new(35.0, 30.0),
            Point2::new(40.0, 0.0),
        );
        p.close();

        assert_eq!(p.len(), 4);
        assert_eq!(p.bbox(), Some(Bbox::from_extents(0.0, -10.0, 40.0, 30.0)));

        let shifted = p.transform(Affine2D::translate(5.0, -2.0));
        assert!(matches!(shifted.cmds()[1], PathCmd::QuadTo { .. }));
        assert!(matches!(shifted.cmds()[2], PathCmd::CubicTo { .. }));
        assert!(matches!(shifted.cmds()[3], PathCmd::Close));
        assert_eq!(
            shifted.bbox(),
            Some(Bbox::from_extents(5.0, -12.0, 45.0, 28.0))
        );
    }
}
