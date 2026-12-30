//! Axis scale transformations (`Linear`, `Log`).

/// Maps coordinates between data space and transformed axis space.
///
/// Contract: non-finite or out-of-domain inputs (for example `<= 0.0` in [`LogScale`])
/// MUST return `f64::NAN` rather than panicking.
pub trait Scale: Send + Sync {
    /// Transforms a data value into axis space, returning `f64::NAN` if out of domain.
    fn forward(&self, value: f64) -> f64;

    /// Transforms an axis-space value back into data space, returning `f64::NAN` if invalid.
    fn inverse(&self, value: f64) -> f64;

    /// Returns `true` when `value` maps to a finite axis-space coordinate.
    #[inline]
    fn is_in_domain(&self, value: f64) -> bool {
        self.forward(value).is_finite()
    }
}

/// Identity linear axis scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LinearScale;

impl Scale for LinearScale {
    #[inline]
    fn forward(&self, value: f64) -> f64 {
        if value.is_finite() { value } else { f64::NAN }
    }

    #[inline]
    fn inverse(&self, value: f64) -> f64 {
        if value.is_finite() { value } else { f64::NAN }
    }
}

/// Logarithmic axis scale with configurable base (default `10.0`).
///
/// Values `<= 0.0` or non-finite return `f64::NAN`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogScale {
    pub base: f64,
}

impl Default for LogScale {
    fn default() -> Self {
        Self { base: 10.0 }
    }
}

impl LogScale {
    pub const fn new(base: f64) -> Self {
        Self { base }
    }

    #[inline]
    fn valid_base(&self) -> bool {
        self.base.is_finite() && self.base > 0.0 && self.base != 1.0
    }
}

impl Scale for LogScale {
    #[inline]
    fn forward(&self, value: f64) -> f64 {
        if self.valid_base() && value.is_finite() && value > 0.0 {
            let out = value.log(self.base);
            if out.is_finite() { out } else { f64::NAN }
        } else {
            f64::NAN
        }
    }

    #[inline]
    fn inverse(&self, value: f64) -> f64 {
        if self.valid_base() && value.is_finite() {
            let out = self.base.powf(value);
            if out.is_finite() { out } else { f64::NAN }
        } else {
            f64::NAN
        }
    }
}

/// Concrete axis scale selection stored on `Axes`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ScaleKind {
    #[default]
    Linear,
    Log {
        base: f64,
    },
}

impl ScaleKind {
    pub const fn log10() -> Self {
        Self::Log { base: 10.0 }
    }

    #[inline]
    pub const fn is_log(self) -> bool {
        matches!(self, ScaleKind::Log { .. })
    }
}

impl Scale for ScaleKind {
    #[inline]
    fn forward(&self, value: f64) -> f64 {
        match *self {
            ScaleKind::Linear => LinearScale.forward(value),
            ScaleKind::Log { base } => LogScale::new(base).forward(value),
        }
    }

    #[inline]
    fn inverse(&self, value: f64) -> f64 {
        match *self {
            ScaleKind::Linear => LinearScale.inverse(value),
            ScaleKind::Log { base } => LogScale::new(base).inverse(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_scale_round_trip_and_non_finite_contract() {
        let s: Box<dyn Scale> = Box::new(LinearScale);
        for v in [-1e12, -0.5, 0.0, 42.25, 1e12] {
            assert_eq!(s.forward(v), v);
            assert_eq!(s.inverse(v), v);
            assert!(s.is_in_domain(v));
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(s.forward(bad).is_nan());
            assert!(s.inverse(bad).is_nan());
            assert!(!s.is_in_domain(bad));
        }
    }

    #[test]
    fn log_scale_domain_and_round_trip() {
        let log10 = LogScale::default();
        assert!((log10.forward(1.0) - 0.0).abs() < 1e-12);
        assert!((log10.forward(1000.0) - 3.0).abs() < 1e-12);
        assert!((log10.forward(0.01) - (-2.0)).abs() < 1e-12);
        assert!((log10.inverse(-2.0) - 0.01).abs() < 1e-12);

        for bad in [-10.0, -0.0, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(log10.forward(bad).is_nan(), "expected NaN for {bad}");
            assert!(!log10.is_in_domain(bad));
        }

        let sk = ScaleKind::log10();
        assert!(sk.is_log());
        assert!((sk.inverse(sk.forward(42.5)) - 42.5).abs() < 1e-10);
    }
}
