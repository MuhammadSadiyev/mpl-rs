//! Axis tick location (`MaxNLocator`) and formatting (`ScalarFormatter`).

/// Generates tick positions within a visible data interval `[vmin, vmax]`.
pub trait Locator: Send + Sync {
    fn tick_values(&self, vmin: f64, vmax: f64) -> Vec<f64>;
}

/// Chooses evenly spaced human-readable ticks using nice step multipliers `[1, 2, 2.5, 5, 10]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxNLocator {
    /// Target maximum number of intervals (bins) across the range.
    pub nbins: usize,
    /// Candidate normalized step multipliers in `(0, 10]`.
    pub steps: Vec<f64>,
    /// Minimum desired tick count inside `[vmin, vmax]` when span is positive.
    pub min_n_ticks: usize,
}

impl Default for MaxNLocator {
    fn default() -> Self {
        Self {
            nbins: 6,
            steps: vec![1.0, 2.0, 2.5, 5.0, 10.0],
            min_n_ticks: 2,
        }
    }
}

impl MaxNLocator {
    pub fn with_nbins(mut self, nbins: usize) -> Self {
        self.nbins = nbins.max(1);
        self
    }

    fn collect_ticks(lo: f64, hi: f64, step: f64) -> Option<Vec<f64>> {
        if !step.is_finite() || step <= 0.0 {
            return None;
        }
        let tol = step * 1e-9;
        let k_start = ((lo - tol) / step).ceil();
        let k_end = ((hi + tol) / step).floor();
        if !k_start.is_finite()
            || !k_end.is_finite()
            || k_start.abs() >= 1e14
            || k_end.abs() >= 1e14
        {
            return None;
        }
        let i0 = k_start as i64;
        let i1 = k_end as i64;
        if i1 < i0 {
            return Some(Vec::new());
        }
        let count = (i1 - i0 + 1) as usize;
        if count > 1000 {
            return None;
        }
        let mut ticks = Vec::with_capacity(count);
        for k in i0..=i1 {
            let mut v = (k as f64) * step;
            if v.abs() < step * 1e-12 || v == 0.0 {
                v = 0.0; // Never emit -0.0
            }
            if v.is_finite() {
                ticks.push(v);
            }
        }
        Some(ticks)
    }
}

impl Locator for MaxNLocator {
    fn tick_values(&self, vmin: f64, vmax: f64) -> Vec<f64> {
        if !vmin.is_finite() || !vmax.is_finite() {
            return Vec::new();
        }
        let (lo, hi) = if vmin <= vmax {
            (vmin, vmax)
        } else {
            (vmax, vmin)
        };
        if lo == hi {
            return vec![if lo == 0.0 { 0.0 } else { lo }];
        }
        let span = hi - lo;
        if !span.is_finite() || span <= 0.0 {
            return if lo < 0.0 && hi > 0.0 {
                vec![lo, 0.0, hi]
            } else {
                vec![lo, hi]
            };
        }

        let nbins = self.nbins.max(1) as f64;
        let min_ticks = self.min_n_ticks.max(1);
        let raw_step = span / nbins;
        if !raw_step.is_finite() || raw_step <= 0.0 {
            return vec![lo, hi];
        }

        let default_steps = [1.0, 2.0, 2.5, 5.0, 10.0];
        let steps = if self.steps.is_empty() {
            &default_steps[..]
        } else {
            self.steps.as_slice()
        };

        let mut exp = raw_step.log10().floor();
        let mut chosen_step = None;

        // First find the smallest nice step >= raw_step.
        'outer: for _ in 0..3 {
            let base = 10.0_f64.powf(exp);
            for &s in steps {
                if s.is_finite() && s > 0.0 {
                    let candidate = s * base;
                    if candidate >= raw_step * (1.0 - 1e-12) {
                        chosen_step = Some((exp, s));
                        break 'outer;
                    }
                }
            }
            exp += 1.0;
        }

        let Some((mut cur_exp, cur_s)) = chosen_step else {
            return vec![lo, hi];
        };

        let mut cur_idx = steps
            .iter()
            .position(|&s| (s - cur_s).abs() <= 1e-12)
            .unwrap_or(0);

        let mut best: Vec<f64> = Vec::new();
        for _ in 0..16 {
            let step = steps[cur_idx] * 10.0_f64.powf(cur_exp);
            match Self::collect_ticks(lo, hi, step) {
                Some(ticks) if ticks.len() >= min_ticks => return ticks,
                Some(ticks) => {
                    if ticks.len() > best.len() {
                        best = ticks;
                    }
                }
                None => break,
            }
            if cur_idx == 0 {
                cur_idx = steps.len() - 1;
                cur_exp -= 1.0;
            } else {
                cur_idx -= 1;
            }
        }

        if best.is_empty() { vec![lo, hi] } else { best }
    }
}

/// Formatted tick labels and an optional shared axis offset/exponent string (e.g. `"+1e6"`, `"1e-6"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormattedTicks {
    pub labels: Vec<String>,
    pub offset_text: Option<String>,
}

/// Formats tick values into display strings and an optional shared offset/multiplier label.
pub trait Formatter: Send + Sync {
    fn format_ticks(&self, ticks: &[f64]) -> FormattedTicks;
}

/// Matplotlib-inspired scalar tick formatter with additive offset extraction,
/// scientific multiplier extraction, minimal uniform decimal precision, and
/// strict elimination of float noise and negative zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarFormatter {
    pub use_offset: bool,
    pub use_scientific: bool,
    /// Scientific mode triggers when `order_of_mag <= lo || order_of_mag >= hi`.
    pub sci_power_limits: (i32, i32),
    /// Additive offset triggers when `max(|tick|) / span >= 10^offset_threshold`.
    pub offset_threshold: i32,
}

impl Default for ScalarFormatter {
    fn default() -> Self {
        Self {
            use_offset: true,
            use_scientific: true,
            sci_power_limits: (-4, 5),
            offset_threshold: 4,
        }
    }
}

impl Formatter for ScalarFormatter {
    fn format_ticks(&self, ticks: &[f64]) -> FormattedTicks {
        if ticks.is_empty() {
            return FormattedTicks {
                labels: Vec::new(),
                offset_text: None,
            };
        }

        let finite: Vec<f64> = ticks.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return FormattedTicks {
                labels: vec![String::new(); ticks.len()],
                offset_text: None,
            };
        }

        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &finite {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let span = hi - lo;

        // Zero-span (single tick or identical ticks).
        if span == 0.0 || !span.is_finite() {
            let labels = ticks
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        format_single_clean(v)
                    } else {
                        String::new()
                    }
                })
                .collect();
            return FormattedTicks {
                labels,
                offset_text: None,
            };
        }

        let abs_max = lo.abs().max(hi.abs());

        // 1. Additive offset extraction for large-offset, narrow-span ranges.
        let mut offset = 0.0_f64;
        if self.use_offset {
            let threshold = 10.0_f64.powi(self.offset_threshold);
            if abs_max / span >= threshold {
                let range_oom = span.log10().floor() as i32;
                let ave = lo + 0.5 * span;
                let ave_oom = if ave == 0.0 {
                    0
                } else {
                    ave.abs().log10().floor() as i32
                };
                let round_oom = (range_oom + 2).min(ave_oom);
                let unit = 10.0_f64.powi(round_oom);
                if unit.is_finite() && unit > 0.0 {
                    let candidate = (ave / unit).round() * unit;
                    if candidate.is_finite() && candidate != 0.0 {
                        offset = candidate;
                    }
                }
            }
        }

        let rel_ticks: Vec<f64> = ticks
            .iter()
            .map(|&v| if v.is_finite() { v - offset } else { f64::NAN })
            .collect();

        // 2. Scientific exponent extraction on the offset-subtracted values.
        let rel_max = rel_ticks
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .fold(0.0_f64, f64::max);

        let mut order_of_mag = 0i32;
        if self.use_scientific && rel_max > 0.0 {
            let oom = rel_max.log10().floor() as i32;
            if oom <= self.sci_power_limits.0 || oom >= self.sci_power_limits.1 {
                order_of_mag = oom;
            }
        }

        let scale_factor = if order_of_mag == 0 {
            1.0
        } else {
            10.0_f64.powi(order_of_mag)
        };
        let scaled: Vec<f64> = rel_ticks
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    v / scale_factor
                } else {
                    f64::NAN
                }
            })
            .collect();

        // 3. Minimal uniform decimal precision derived from tick spacing `dt`.
        let decimals = choose_decimal_precision(&scaled);

        // 4. Format each tick with strict negative-zero elimination.
        let labels = scaled
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    format_fixed_no_neg_zero(v, decimals)
                } else {
                    String::new()
                }
            })
            .collect();

        // 5. Build optional shared offset/exponent annotation.
        let offset_text = match (order_of_mag != 0, offset != 0.0) {
            (false, false) => None,
            (true, false) => Some(format!("1e{order_of_mag}")),
            (false, true) => Some(format_offset(offset)),
            (true, true) => Some(format!("1e{order_of_mag} {}", format_offset(offset))),
        };

        FormattedTicks {
            labels,
            offset_text,
        }
    }
}

fn choose_decimal_precision(scaled: &[f64]) -> usize {
    const MAX_DECIMALS: usize = 10;

    let mut sorted: Vec<f64> = scaled.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);

    let max_abs = sorted.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let noise_eps = max_abs * 1e-12;
    let mut min_dt = f64::INFINITY;
    for w in sorted.windows(2) {
        let dt = w[1] - w[0];
        if dt > noise_eps && dt < min_dt {
            min_dt = dt;
        }
    }

    let mut first_valid: Option<usize> = None;
    for d in 0..=MAX_DECIMALS {
        let step_d = 10.0_f64.powi(-(d as i32));
        if min_dt.is_finite() && step_d > min_dt * 1.0001 {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(d);
        }
        let scale = 10.0_f64.powi(d as i32);
        let all_clean = sorted.iter().all(|&v| {
            let sv = v * scale;
            sv.is_finite() && (sv - sv.round()).abs() <= 1e-3
        });
        if all_clean {
            return d;
        }
    }
    first_valid
        .map(|d| (d + 1).min(MAX_DECIMALS))
        .unwrap_or(MAX_DECIMALS)
}

fn format_fixed_no_neg_zero(value: f64, decimals: usize) -> String {
    let half = 0.5 * 10.0_f64.powi(-(decimals as i32));
    let clean = if value.abs() < half || value == 0.0 {
        0.0
    } else {
        value
    };
    let s = format!("{clean:.decimals$}");
    if let Some(rest) = s.strip_prefix('-')
        && rest.bytes().all(|b| b == b'0' || b == b'.')
    {
        return rest.to_string();
    }
    s
}

fn format_single_clean(value: f64) -> String {
    if value == 0.0 || value.abs() < 1e-15 {
        return "0".to_string();
    }
    let abs = value.abs();
    if abs < 1e-4 || abs >= 1e6 {
        let exp = abs.log10().floor() as i32;
        let mant = value / 10.0_f64.powi(exp);
        let m = trim_trailing_zeros(format!("{mant:.4}"));
        return format!("{m}e{exp}");
    }
    let mut s = format!("{value:.6}");
    s = trim_trailing_zeros(s);
    if s == "-0" { "0".to_string() } else { s }
}

fn format_offset(offset: f64) -> String {
    let sign = if offset >= 0.0 { "+" } else { "-" };
    let abs = offset.abs();
    let exp = abs.log10().floor() as i32;
    if (-3..=4).contains(&exp) {
        let v = trim_trailing_zeros(format!("{abs:.6}"));
        format!("{sign}{v}")
    } else {
        let mant = abs / 10.0_f64.powi(exp);
        let m = trim_trailing_zeros(format!("{mant:.4}"));
        format!("{sign}{m}e{exp}")
    }
}

fn trim_trailing_zeros(mut s: String) -> String {
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// Logarithmic major/minor tick locator producing powers of `base` (default `10.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogLocator {
    pub base: f64,
    pub numticks: usize,
}

impl Default for LogLocator {
    fn default() -> Self {
        Self {
            base: 10.0,
            numticks: 8,
        }
    }
}

impl LogLocator {
    pub fn new(base: f64) -> Self {
        Self { base, numticks: 8 }
    }

    pub fn with_numticks(mut self, numticks: usize) -> Self {
        self.numticks = numticks.max(2);
        self
    }

    fn valid_range(&self, vmin: f64, vmax: f64) -> Option<(f64, f64)> {
        if !self.base.is_finite() || self.base <= 0.0 || self.base == 1.0 {
            return None;
        }
        if !vmin.is_finite() || !vmax.is_finite() {
            return None;
        }
        let (lo, hi) = if vmin <= vmax {
            (vmin, vmax)
        } else {
            (vmax, vmin)
        };
        if hi <= 0.0 {
            return None;
        }
        let lo = lo.max(f64::MIN_POSITIVE);
        Some((lo, hi))
    }

    /// Returns minor log tick positions (e.g. `[2..=9] * 10^k` for base 10)
    /// when `<= 9` decades are visible.
    pub fn minor_tick_values(&self, vmin: f64, vmax: f64) -> Vec<f64> {
        let Some((lo, hi)) = self.valid_range(vmin, vmax) else {
            return Vec::new();
        };
        if (self.base - 10.0).abs() > 1e-12 {
            return Vec::new();
        }
        let e0 = lo.log10().floor();
        let e1 = hi.log10().ceil();
        if !e0.is_finite() || !e1.is_finite() || (e1 - e0) > 9.0 {
            return Vec::new();
        }
        let i0 = e0 as i32;
        let i1 = e1 as i32;
        let mut out = Vec::new();
        for exp in i0..=i1 {
            let dec = 10.0_f64.powi(exp);
            if !dec.is_finite() || dec <= 0.0 {
                continue;
            }
            for m in 2..=9 {
                let v = dec * m as f64;
                if v.is_finite() && v >= lo * (1.0 - 1e-12) && v <= hi * (1.0 + 1e-12) {
                    out.push(v);
                }
            }
        }
        out
    }
}

impl Locator for LogLocator {
    fn tick_values(&self, vmin: f64, vmax: f64) -> Vec<f64> {
        let Some((lo, hi)) = self.valid_range(vmin, vmax) else {
            return Vec::new();
        };
        let l0 = (lo.log(self.base) - 1e-9).ceil();
        let l1 = (hi.log(self.base) + 1e-9).floor();
        if !l0.is_finite() || !l1.is_finite() {
            return Vec::new();
        }
        let i0 = l0 as i32;
        let i1 = l1 as i32;
        if i1 < i0 {
            // Narrow span with no integer power inside: fall back to endpoints.
            return vec![lo, hi];
        }
        let decades = (i1 - i0 + 1) as usize;
        let stride = decades.div_ceil(self.numticks.max(2)).max(1) as i32;
        let mut ticks = Vec::new();
        let mut exp = i0;
        while exp <= i1 {
            let v = self.base.powi(exp);
            if v.is_finite() && v > 0.0 {
                ticks.push(v);
            }
            exp = exp.saturating_add(stride);
            if stride == 0 {
                break;
            }
        }
        if ticks.len() < 2 && lo != hi {
            return vec![lo, hi];
        }
        ticks
    }
}

/// Formatter for logarithmic axes (`0.1`, `1`, `10`, `100`, `10^-2`, `1e4`, etc.).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogFormatter {
    pub base: f64,
}

impl Default for LogFormatter {
    fn default() -> Self {
        Self { base: 10.0 }
    }
}

impl LogFormatter {
    pub const fn new(base: f64) -> Self {
        Self { base }
    }
}

impl Formatter for LogFormatter {
    fn format_ticks(&self, ticks: &[f64]) -> FormattedTicks {
        let labels = ticks
            .iter()
            .map(|&v| format_log_tick(v, self.base))
            .collect();
        FormattedTicks {
            labels,
            offset_text: None,
        }
    }
}

fn format_log_tick(v: f64, base: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return String::new();
    }
    if base.is_finite() && base > 0.0 && base != 1.0 {
        let exp_f = v.log(base);
        let exp = exp_f.round() as i32;
        if (exp_f - exp as f64).abs() <= 1e-6 {
            if (base - 10.0).abs() <= 1e-12 {
                return match exp {
                    0 => "1".to_string(),
                    1 => "10".to_string(),
                    2 => "100".to_string(),
                    3 => "1000".to_string(),
                    -1 => "0.1".to_string(),
                    -2 => "10^-2".to_string(),
                    -3 => "10^-3".to_string(),
                    e if e >= 4 => format!("1e{e}"),
                    e => format!("10^{e}"),
                };
            }
            return format!("{}^{exp}", trim_trailing_zeros(format!("{base:.4}")));
        }
    }
    format_single_clean(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_n_locator_normal_and_edge_cases() {
        let loc = MaxNLocator::default();

        let t = loc.tick_values(0.0, 10.0);
        assert_eq!(t, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);

        // Zero span returns the single value without panic/NaN.
        assert_eq!(loc.tick_values(5.0, 5.0), vec![5.0]);
        assert_eq!(loc.tick_values(-0.0, -0.0), vec![0.0]);

        // Reversed limits still produce ascending finite ticks.
        assert_eq!(
            loc.tick_values(10.0, 0.0),
            vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        );

        // Non-finite inputs return empty.
        assert!(loc.tick_values(f64::NAN, 1.0).is_empty());
        assert!(loc.tick_values(0.0, f64::INFINITY).is_empty());

        // Extreme small and large spans.
        let tiny = loc.tick_values(0.0, 1e-12);
        assert!(tiny.len() >= 2 && tiny.iter().all(|v| v.is_finite()));
        assert!(*tiny.first().unwrap() >= 0.0 && *tiny.last().unwrap() <= 1e-12 + 1e-20);

        let huge = loc.tick_values(0.0, 1e12);
        assert!(huge.len() >= 2 && huge.iter().all(|v| v.is_finite()));
        assert!(*huge.first().unwrap() >= 0.0 && *huge.last().unwrap() <= 1e12 + 1e3);

        // Overflowed span does not panic.
        let ov = loc.tick_values(-1e308, 1e308);
        assert!(!ov.is_empty() && ov.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn scalar_formatter_removes_float_noise_and_negative_zero() {
        let fmt = ScalarFormatter::default();

        let noisy = fmt.format_ticks(&[0.0, 0.1, 0.2, 0.30000000000000004]);
        assert_eq!(noisy.offset_text, None);
        assert_eq!(noisy.labels, vec!["0.0", "0.1", "0.2", "0.3"]);

        let neg_zero = fmt.format_ticks(&[-0.2, -0.0, -1e-16, 0.2]);
        assert_eq!(neg_zero.offset_text, None);
        let is_neg_zero = |l: &str| {
            l == "-0"
                || l.strip_prefix("-0.")
                    .is_some_and(|frac| frac.bytes().all(|b| b == b'0'))
        };
        assert!(
            neg_zero.labels.iter().all(|l| !is_neg_zero(l)),
            "found negative zero in {:?}",
            neg_zero.labels
        );
        assert_eq!(neg_zero.labels, vec!["-0.2", "0.0", "0.0", "0.2"]);
    }

    #[test]
    fn scalar_formatter_extracts_large_offset_and_uniform_precision() {
        let fmt = ScalarFormatter::default();
        let ticks = [
            1_000_000.0,
            1_000_000.001,
            1_000_000.002,
            1_000_000.003,
            1_000_000.004,
            1_000_000.005,
        ];
        let out = fmt.format_ticks(&ticks);
        assert_eq!(out.offset_text.as_deref(), Some("+1e6"));
        assert_eq!(
            out.labels,
            vec!["0.000", "0.001", "0.002", "0.003", "0.004", "0.005"]
        );
    }

    #[test]
    fn scalar_formatter_scientific_large_small_and_combined() {
        let fmt = ScalarFormatter::default();

        let large = fmt.format_ticks(&[0.0, 1e6, 2e6, 3e6, 4e6, 5e6]);
        assert_eq!(large.offset_text.as_deref(), Some("1e6"));
        assert_eq!(large.labels, vec!["0", "1", "2", "3", "4", "5"]);

        let small = fmt.format_ticks(&[0.0, 1e-6, 2e-6, 3e-6, 4e-6, 5e-6]);
        assert_eq!(small.offset_text.as_deref(), Some("1e-6"));
        assert_eq!(small.labels, vec!["0", "1", "2", "3", "4", "5"]);

        let combined = fmt.format_ticks(&[
            1_000_000.0,
            1_000_000.000_01,
            1_000_000.000_02,
            1_000_000.000_03,
            1_000_000.000_04,
            1_000_000.000_05,
        ]);
        assert_eq!(combined.offset_text.as_deref(), Some("1e-5 +1e6"));
        assert_eq!(combined.labels, vec!["0", "1", "2", "3", "4", "5"]);
    }

    #[test]
    fn scalar_formatter_negative_offset_repeating_decimals_and_single_tick() {
        let fmt = ScalarFormatter::default();

        // Negative offset must format as "-1e6", never "+-1e6".
        let neg_off = fmt.format_ticks(&[
            -1_000_000.005,
            -1_000_000.004,
            -1_000_000.003,
            -1_000_000.002,
            -1_000_000.001,
            -1_000_000.0,
        ]);
        assert_eq!(neg_off.offset_text.as_deref(), Some("-1e6"));
        assert!(!neg_off.offset_text.as_deref().unwrap().contains("+-"));
        assert_eq!(
            neg_off.labels,
            vec!["-0.005", "-0.004", "-0.003", "-0.002", "-0.001", "0.000"]
        );

        // Repeating decimals should stay compact (not 10-digit fallback).
        let rep = fmt.format_ticks(&[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]);
        assert_eq!(rep.offset_text, None);
        assert_eq!(rep.labels, vec!["0.00", "0.33", "0.67", "1.00"]);

        // Single tick formats cleanly without panic or negative zero.
        assert_eq!(fmt.format_ticks(&[5.0]).labels, vec!["5"]);
        assert_eq!(fmt.format_ticks(&[0.0]).labels, vec!["0"]);
        assert_eq!(fmt.format_ticks(&[-0.0]).labels, vec!["0"]);
        assert_eq!(fmt.format_ticks(&[1e-8]).labels, vec!["1e-8"]);
        assert_eq!(fmt.format_ticks(&[1e8]).labels, vec!["1e8"]);
    }

    #[test]
    fn log_locator_and_formatter_cover_narrow_wide_and_invalid_ranges() {
        let loc = LogLocator::default();
        assert_eq!(
            loc.tick_values(0.01, 100.0),
            vec![0.01, 0.1, 1.0, 10.0, 100.0]
        );
        assert!(loc.tick_values(-10.0, 0.0).is_empty());
        assert!(loc.tick_values(f64::NAN, 10.0).is_empty());

        let wide = loc.tick_values(1e-6, 1e12);
        assert!(wide.len() >= 2 && wide.len() <= 10);

        let minor = loc.minor_tick_values(1.0, 10.0);
        assert_eq!(minor.len(), 8); // 2..=9

        let fmt = LogFormatter::default();
        let out = fmt.format_ticks(&[1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e4]);
        assert_eq!(out.offset_text, None);
        assert_eq!(
            out.labels,
            vec!["10^-4", "10^-2", "0.1", "1", "10", "100", "1e4"]
        );
    }
}
