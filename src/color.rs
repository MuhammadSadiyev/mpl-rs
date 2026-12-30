//! Color representation, parsing, default `tab10` palette, `Colormap`, and `Normalize`.

use std::sync::Arc;

use crate::{Error, Result};

/// An 8-bit per channel sRGBA color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub const WHITE: Color = Color::rgb(255, 255, 255);
    pub const BLACK: Color = Color::rgb(0, 0, 0);
    pub const TRANSPARENT: Color = Color::rgba(0, 0, 0, 0);
    pub const GRID_GRAY: Color = Color::rgb(0xB0, 0xB0, 0xB0);

    pub const TAB_BLUE: Color = Color::rgb(0x1F, 0x77, 0xB4);
    pub const TAB_ORANGE: Color = Color::rgb(0xFF, 0x7F, 0x0E);
    pub const TAB_GREEN: Color = Color::rgb(0x2C, 0xA0, 0x2C);
    pub const TAB_RED: Color = Color::rgb(0xD6, 0x27, 0x28);
    pub const TAB_PURPLE: Color = Color::rgb(0x94, 0x67, 0xBD);
    pub const TAB_BROWN: Color = Color::rgb(0x8C, 0x56, 0x4B);
    pub const TAB_PINK: Color = Color::rgb(0xE3, 0x77, 0xC2);
    pub const TAB_GRAY: Color = Color::rgb(0x7F, 0x7F, 0x7F);
    pub const TAB_OLIVE: Color = Color::rgb(0xBC, 0xBD, 0x22);
    pub const TAB_CYAN: Color = Color::rgb(0x17, 0xBE, 0xCF);

    /// Default Matplotlib `tab10` qualitative color cycle.
    pub const TAB10: [Color; 10] = [
        Self::TAB_BLUE,
        Self::TAB_ORANGE,
        Self::TAB_GREEN,
        Self::TAB_RED,
        Self::TAB_PURPLE,
        Self::TAB_BROWN,
        Self::TAB_PINK,
        Self::TAB_GRAY,
        Self::TAB_OLIVE,
        Self::TAB_CYAN,
    ];

    /// Creates a color from 8-bit RGBA components.
    #[inline]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Creates an opaque color from 8-bit RGB components.
    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Creates a color from normalized `f32` channels in `[0.0, 1.0]`.
    ///
    /// Out-of-range values are clamped to `[0.0, 1.0]`; non-finite values map to `0`.
    pub fn from_rgba_f32(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r: f32_to_u8(r),
            g: f32_to_u8(g),
            b: f32_to_u8(b),
            a: f32_to_u8(a),
        }
    }

    /// Returns a copy of this color with its alpha channel replaced by `alpha` in `[0.0, 1.0]`.
    pub fn with_alpha(self, alpha: f32) -> Self {
        Self {
            a: f32_to_u8(alpha),
            ..self
        }
    }

    /// Parses a hexadecimal color string in `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` form.
    ///
    /// The leading `#` is optional and hex digits are case-insensitive.
    pub fn from_hex(hex: &str) -> Result<Self> {
        let trimmed = hex.trim();
        let digits = trimmed.strip_prefix('#').unwrap_or(trimmed);
        let bytes = digits.as_bytes();

        match bytes.len() {
            3 => {
                let r = parse_nibble(bytes[0], hex)?;
                let g = parse_nibble(bytes[1], hex)?;
                let b = parse_nibble(bytes[2], hex)?;
                Ok(Self::rgb(r * 17, g * 17, b * 17))
            }
            4 => {
                let r = parse_nibble(bytes[0], hex)?;
                let g = parse_nibble(bytes[1], hex)?;
                let b = parse_nibble(bytes[2], hex)?;
                let a = parse_nibble(bytes[3], hex)?;
                Ok(Self::rgba(r * 17, g * 17, b * 17, a * 17))
            }
            6 => {
                let r = parse_hex_byte(bytes[0], bytes[1], hex)?;
                let g = parse_hex_byte(bytes[2], bytes[3], hex)?;
                let b = parse_hex_byte(bytes[4], bytes[5], hex)?;
                Ok(Self::rgb(r, g, b))
            }
            8 => {
                let r = parse_hex_byte(bytes[0], bytes[1], hex)?;
                let g = parse_hex_byte(bytes[2], bytes[3], hex)?;
                let b = parse_hex_byte(bytes[4], bytes[5], hex)?;
                let a = parse_hex_byte(bytes[6], bytes[7], hex)?;
                Ok(Self::rgba(r, g, b, a))
            }
            _ => Err(Error::InvalidColor(hex.to_string())),
        }
    }

    /// Formats the RGB channels as lowercase `#rrggbb` for SVG attributes.
    pub fn to_svg_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    /// Returns the normalized alpha channel in `[0.0, 1.0]`.
    #[inline]
    pub fn opacity(self) -> f64 {
        self.a as f64 / 255.0
    }

    /// Returns a color from the Matplotlib `tab10` cycle, wrapping modulo 10.
    #[inline]
    pub const fn tab10(index: usize) -> Color {
        Self::TAB10[index % Self::TAB10.len()]
    }

    #[inline]
    fn lerp(self, other: Color, t: f64) -> Color {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: u8, b: u8| -> u8 {
            (a as f64 + (b as f64 - a as f64) * t)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        Color::rgba(
            mix(self.r, other.r),
            mix(self.g, other.g),
            mix(self.b, other.b),
            mix(self.a, other.a),
        )
    }
}

/// 256-entry lookup table colormap with linear interpolation between samples.
///
/// Backed by `Arc<[Color; 256]>` so `Colormap` is compact (8 bytes) and cheap to clone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Colormap {
    lut: Arc<[Color; 256]>,
}

impl Default for Colormap {
    fn default() -> Self {
        Self::viridis()
    }
}

impl Colormap {
    /// Builds a 256-entry LUT by linearly interpolating evenly spaced control `stops`.
    pub fn from_stops(stops: &[Color]) -> Self {
        let mut lut = [Color::BLACK; 256];
        if stops.is_empty() {
            return Self { lut: Arc::new(lut) };
        }
        if stops.len() == 1 {
            lut.fill(stops[0]);
            return Self { lut: Arc::new(lut) };
        }
        let max_seg = (stops.len() - 1) as f64;
        for (i, entry) in lut.iter_mut().enumerate() {
            let pos = (i as f64 / 255.0) * max_seg;
            let idx = (pos.floor() as usize).min(stops.len() - 2);
            let frac = pos - idx as f64;
            *entry = stops[idx].lerp(stops[idx + 1], frac);
        }
        Self { lut: Arc::new(lut) }
    }

    /// Samples the colormap at normalized coordinate `t ∈ [0.0, 1.0]`.
    ///
    /// Returns `Color::TRANSPARENT` for non-finite `t` (`NaN`/`±Inf`).
    #[inline]
    pub fn sample(&self, t: f64) -> Color {
        if !t.is_finite() {
            return Color::TRANSPARENT;
        }
        let tc = t.clamp(0.0, 1.0) * 255.0;
        let idx = (tc.floor() as usize).min(255);
        if idx == 255 {
            return self.lut[255];
        }
        let frac = tc - idx as f64;
        if frac <= 1e-6 {
            self.lut[idx]
        } else {
            self.lut[idx].lerp(self.lut[idx + 1], frac)
        }
    }

    /// Matplotlib `viridis` perceptually uniform colormap.
    pub fn viridis() -> Self {
        const STOPS: [Color; 11] = [
            Color::rgb(0x44, 0x01, 0x54),
            Color::rgb(0x48, 0x24, 0x75),
            Color::rgb(0x41, 0x44, 0x87),
            Color::rgb(0x35, 0x5F, 0x8D),
            Color::rgb(0x2A, 0x78, 0x8E),
            Color::rgb(0x21, 0x91, 0x8C),
            Color::rgb(0x22, 0xA8, 0x84),
            Color::rgb(0x44, 0xBF, 0x70),
            Color::rgb(0x7A, 0xD1, 0x51),
            Color::rgb(0xBD, 0xDF, 0x26),
            Color::rgb(0xFD, 0xE7, 0x25),
        ];
        Self::from_stops(&STOPS)
    }

    /// Matplotlib `plasma` perceptually uniform colormap.
    pub fn plasma() -> Self {
        const STOPS: [Color; 11] = [
            Color::rgb(0x0D, 0x08, 0x87),
            Color::rgb(0x41, 0x04, 0x9D),
            Color::rgb(0x6A, 0x00, 0xA8),
            Color::rgb(0x8F, 0x0D, 0xA4),
            Color::rgb(0xB1, 0x2A, 0x90),
            Color::rgb(0xCC, 0x47, 0x78),
            Color::rgb(0xE1, 0x64, 0x62),
            Color::rgb(0xF2, 0x84, 0x4B),
            Color::rgb(0xFC, 0xA6, 0x36),
            Color::rgb(0xFC, 0xCE, 0x25),
            Color::rgb(0xF0, 0xF9, 0x21),
        ];
        Self::from_stops(&STOPS)
    }

    /// Matplotlib `inferno` perceptually uniform colormap.
    pub fn inferno() -> Self {
        const STOPS: [Color; 11] = [
            Color::rgb(0x00, 0x00, 0x04),
            Color::rgb(0x1B, 0x0C, 0x41),
            Color::rgb(0x4A, 0x0C, 0x6B),
            Color::rgb(0x78, 0x1C, 0x6D),
            Color::rgb(0xA5, 0x2C, 0x60),
            Color::rgb(0xCF, 0x44, 0x46),
            Color::rgb(0xED, 0x69, 0x25),
            Color::rgb(0xFB, 0x9B, 0x06),
            Color::rgb(0xF7, 0xD1, 0x3D),
            Color::rgb(0xF2, 0xEC, 0x7B),
            Color::rgb(0xFC, 0xFF, 0xA4),
        ];
        Self::from_stops(&STOPS)
    }

    /// Matplotlib `coolwarm` diverging colormap.
    pub fn coolwarm() -> Self {
        const STOPS: [Color; 11] = [
            Color::rgb(0x3B, 0x4C, 0xC0),
            Color::rgb(0x59, 0x77, 0xE3),
            Color::rgb(0x7B, 0x9F, 0xF9),
            Color::rgb(0x9E, 0xBE, 0xFF),
            Color::rgb(0xC0, 0xD4, 0xF5),
            Color::rgb(0xDD, 0xDD, 0xDD),
            Color::rgb(0xF2, 0xCB, 0xB7),
            Color::rgb(0xF7, 0xAC, 0x8E),
            Color::rgb(0xEE, 0x84, 0x68),
            Color::rgb(0xD6, 0x52, 0x44),
            Color::rgb(0xB4, 0x04, 0x26),
        ];
        Self::from_stops(&STOPS)
    }

    /// ColorBrewer `RdBu` diverging colormap (red -> white -> blue).
    pub fn rdbu() -> Self {
        const STOPS: [Color; 11] = [
            Color::rgb(0x67, 0x00, 0x1F),
            Color::rgb(0xB2, 0x18, 0x2B),
            Color::rgb(0xD6, 0x60, 0x4D),
            Color::rgb(0xF4, 0xA5, 0x82),
            Color::rgb(0xFD, 0xDB, 0xC7),
            Color::rgb(0xF7, 0xF7, 0xF7),
            Color::rgb(0xD1, 0xE5, 0xF0),
            Color::rgb(0x92, 0xC5, 0xDE),
            Color::rgb(0x43, 0x93, 0xC3),
            Color::rgb(0x21, 0x66, 0xAC),
            Color::rgb(0x05, 0x30, 0x61),
        ];
        Self::from_stops(&STOPS)
    }
}

/// Maps scalar data values into `[0.0, 1.0]` for [`Colormap::sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Normalize {
    Linear {
        vmin: Option<f64>,
        vmax: Option<f64>,
    },
    Log {
        vmin: Option<f64>,
        vmax: Option<f64>,
    },
}

impl Default for Normalize {
    fn default() -> Self {
        Self::linear()
    }
}

impl Normalize {
    pub const fn linear() -> Self {
        Self::Linear {
            vmin: None,
            vmax: None,
        }
    }

    pub const fn linear_bounds(vmin: f64, vmax: f64) -> Self {
        Self::Linear {
            vmin: Some(vmin),
            vmax: Some(vmax),
        }
    }

    pub const fn log() -> Self {
        Self::Log {
            vmin: None,
            vmax: None,
        }
    }

    pub const fn log_bounds(vmin: f64, vmax: f64) -> Self {
        Self::Log {
            vmin: Some(vmin),
            vmax: Some(vmax),
        }
    }

    /// Resolves automatic bounds against `values`, returning a fast immutable [`ResolvedNorm`].
    pub fn resolve(&self, values: &[f64]) -> ResolvedNorm {
        match *self {
            Normalize::Linear { vmin, vmax } => {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                if vmin.is_none() || vmax.is_none() {
                    for &v in values {
                        if v.is_finite() {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
                let final_lo =
                    vmin.filter(|v| v.is_finite())
                        .unwrap_or(if lo.is_finite() { lo } else { 0.0 });
                let final_hi =
                    vmax.filter(|v| v.is_finite())
                        .unwrap_or(if hi.is_finite() { hi } else { 1.0 });
                ResolvedNorm::Linear {
                    vmin: final_lo,
                    vmax: final_hi,
                }
            }
            Normalize::Log { vmin, vmax } => {
                let explicit_lo = vmin.filter(|v| v.is_finite() && *v > 0.0);
                let explicit_hi = vmax.filter(|v| v.is_finite() && *v > 0.0);
                let (mut data_lo, mut data_hi) = (f64::INFINITY, f64::NEG_INFINITY);
                if explicit_lo.is_none() || explicit_hi.is_none() {
                    for &v in values {
                        if v.is_finite() && v > 0.0 {
                            data_lo = data_lo.min(v);
                            data_hi = data_hi.max(v);
                        }
                    }
                }

                let mut final_lo = explicit_lo.unwrap_or_else(|| {
                    if data_lo.is_finite() {
                        data_lo
                    } else if let Some(h) = explicit_hi {
                        (h * 0.01).clamp(f64::MIN_POSITIVE, 0.1)
                    } else {
                        0.1
                    }
                });
                let mut final_hi = explicit_hi.unwrap_or_else(|| {
                    if data_hi.is_finite() {
                        data_hi
                    } else if let Some(l) = explicit_lo {
                        (l * 100.0).max(10.0)
                    } else {
                        10.0
                    }
                });

                if final_lo > final_hi {
                    std::mem::swap(&mut final_lo, &mut final_hi);
                }

                ResolvedNorm::Log {
                    vmin: final_lo,
                    vmax: final_hi,
                    log_min: final_lo.ln(),
                    log_max: final_hi.ln(),
                }
            }
        }
    }
}

/// Pre-resolved normalization ready for tight per-point evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResolvedNorm {
    Linear {
        vmin: f64,
        vmax: f64,
    },
    Log {
        vmin: f64,
        vmax: f64,
        log_min: f64,
        log_max: f64,
    },
}

impl ResolvedNorm {
    /// Returns the resolved data-space `(vmin, vmax)` bounds.
    #[inline]
    pub fn bounds(&self) -> (f64, f64) {
        match *self {
            ResolvedNorm::Linear { vmin, vmax } => (vmin, vmax),
            ResolvedNorm::Log { vmin, vmax, .. } => (vmin, vmax),
        }
    }

    /// Returns `true` when this normalization is logarithmic.
    #[inline]
    pub fn is_log(&self) -> bool {
        matches!(self, ResolvedNorm::Log { .. })
    }

    /// Normalizes `value` into `[0.0, 1.0]`, returning `f64::NAN` for invalid or
    /// out-of-domain (`<= 0` for `Log`) inputs and `0.5` for zero-span ranges.
    #[inline]
    pub fn apply(&self, value: f64) -> f64 {
        if !value.is_finite() {
            return f64::NAN;
        }
        match *self {
            ResolvedNorm::Linear { vmin, vmax } => {
                let span = vmax - vmin;
                if !span.is_finite() || span == 0.0 {
                    return 0.5;
                }
                ((value - vmin) / span).clamp(0.0, 1.0)
            }
            ResolvedNorm::Log {
                log_min, log_max, ..
            } => {
                if value <= 0.0 {
                    return f64::NAN;
                }
                let span = log_max - log_min;
                if !span.is_finite() || span == 0.0 {
                    return 0.5;
                }
                ((value.ln() - log_min) / span).clamp(0.0, 1.0)
            }
        }
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn parse_nibble(b: u8, original: &str) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(Error::InvalidColor(original.to_string())),
    }
}

#[inline]
fn parse_hex_byte(hi: u8, lo: u8, original: &str) -> Result<u8> {
    Ok((parse_nibble(hi, original)? << 4) | parse_nibble(lo, original)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_hex_all_valid_formats() {
        assert_eq!(
            Color::from_hex("#f0a").unwrap(),
            Color::rgb(0xFF, 0x00, 0xAA)
        );
        assert_eq!(
            Color::from_hex("08F").unwrap(),
            Color::rgb(0x00, 0x88, 0xFF)
        );
        assert_eq!(
            Color::from_hex("#1234").unwrap(),
            Color::rgba(0x11, 0x22, 0x33, 0x44)
        );
        assert_eq!(
            Color::from_hex("abcd").unwrap(),
            Color::rgba(0xAA, 0xBB, 0xCC, 0xDD)
        );
        assert_eq!(Color::from_hex("#1f77b4").unwrap(), Color::TAB_BLUE);
        assert_eq!(Color::from_hex("FF7F0E").unwrap(), Color::TAB_ORANGE);
        assert_eq!(
            Color::from_hex("#1f77b480").unwrap(),
            Color::rgba(0x1F, 0x77, 0xB4, 0x80)
        );
        assert_eq!(Color::from_hex("  #2ca02cff  ").unwrap(), Color::TAB_GREEN);
    }

    #[test]
    fn from_hex_invalid_inputs() {
        for bad in [
            "",
            "#",
            "#12",
            "#12345",
            "#1234567",
            "#123456789",
            "#gggggg",
            "red",
        ] {
            assert!(
                matches!(Color::from_hex(bad), Err(Error::InvalidColor(_))),
                "expected InvalidColor for {bad:?}"
            );
        }
    }

    #[test]
    fn from_rgba_f32_and_with_alpha_clamp() {
        assert_eq!(
            Color::from_rgba_f32(-0.5, 0.5, 1.5, f32::NAN),
            Color::rgba(0, 128, 255, 0)
        );
        assert_eq!(
            Color::TAB_BLUE.with_alpha(0.5),
            Color::rgba(0x1F, 0x77, 0xB4, 128)
        );
        assert_eq!(Color::TAB_BLUE.with_alpha(2.0).a, 255);
        assert_eq!(Color::TAB_BLUE.with_alpha(-1.0).a, 0);
        assert_eq!(Color::TAB_BLUE.with_alpha(f32::INFINITY).a, 0);
    }

    #[test]
    fn tab10_wraps_and_svg_hex_formats() {
        assert_eq!(Color::tab10(0), Color::TAB_BLUE);
        assert_eq!(Color::tab10(9), Color::TAB_CYAN);
        assert_eq!(Color::tab10(10), Color::TAB_BLUE);
        assert_eq!(Color::tab10(21), Color::TAB_ORANGE);
        assert_eq!(Color::TAB_BLUE.to_svg_hex(), "#1f77b4");
        assert_eq!(Color::TRANSPARENT.opacity(), 0.0);
        assert_eq!(Color::WHITE.opacity(), 1.0);
    }

    #[test]
    fn colormap_endpoints_and_nan_safety() {
        let vir = Colormap::viridis();
        assert_eq!(vir.sample(0.0), Color::rgb(0x44, 0x01, 0x54));
        assert_eq!(vir.sample(1.0), Color::rgb(0xFD, 0xE7, 0x25));
        assert_eq!(vir.sample(-5.0), vir.sample(0.0));
        assert_eq!(vir.sample(5.0), vir.sample(1.0));
        assert_eq!(vir.sample(f64::NAN), Color::TRANSPARENT);
        assert_eq!(vir.sample(f64::INFINITY), Color::TRANSPARENT);

        assert_eq!(
            Colormap::coolwarm().sample(0.0),
            Color::rgb(0x3B, 0x4C, 0xC0)
        );
        assert_eq!(
            Colormap::coolwarm().sample(1.0),
            Color::rgb(0xB4, 0x04, 0x26)
        );
        assert_eq!(Colormap::rdbu().sample(0.0), Color::rgb(0x67, 0x00, 0x1F));
        assert_eq!(Colormap::rdbu().sample(1.0), Color::rgb(0x05, 0x30, 0x61));
        assert_eq!(Colormap::plasma().sample(0.0), Color::rgb(0x0D, 0x08, 0x87));
        assert_eq!(
            Colormap::inferno().sample(0.0),
            Color::rgb(0x00, 0x00, 0x04)
        );
    }

    #[test]
    fn normalize_linear_and_log_edge_cases() {
        let lin = Normalize::linear().resolve(&[10.0, f64::NAN, 20.0, 30.0]);
        assert_eq!(lin.apply(10.0), 0.0);
        assert_eq!(lin.apply(20.0), 0.5);
        assert_eq!(lin.apply(30.0), 1.0);
        assert_eq!(lin.apply(100.0), 1.0);
        assert!(lin.apply(f64::NAN).is_nan());

        let zero_span = Normalize::linear().resolve(&[5.0, 5.0]);
        assert_eq!(zero_span.apply(5.0), 0.5);

        let log = Normalize::log().resolve(&[-1.0, 0.0, 1.0, 10.0, 100.0]);
        assert!(log.is_log());
        assert_eq!(log.bounds(), (1.0, 100.0));
        assert!((log.apply(1.0) - 0.0).abs() < 1e-12);
        assert!((log.apply(10.0) - 0.5).abs() < 1e-12);
        assert!((log.apply(100.0) - 1.0).abs() < 1e-12);
        assert!(log.apply(0.0).is_nan());
        assert!(log.apply(-5.0).is_nan());
    }

    #[test]
    fn log_norm_handles_non_positive_and_equal_bounds_without_nan() {
        let neg_lo = Normalize::log_bounds(-5.0, 100.0).resolve(&[1.0, 10.0, 100.0]);
        assert_eq!(neg_lo.bounds(), (1.0, 100.0));
        assert!((0.0..=1.0).contains(&neg_lo.apply(10.0)));

        let zero_lo_no_data = Normalize::log_bounds(0.0, 0.05).resolve(&[]);
        let (lo, hi) = zero_lo_no_data.bounds();
        assert!(lo > 0.0 && lo <= hi && lo.is_finite() && hi.is_finite());
        assert!((0.0..=1.0).contains(&zero_lo_no_data.apply(0.05)));

        let both_neg = Normalize::log_bounds(-10.0, -1.0).resolve(&[-3.0, -2.0]);
        assert_eq!(both_neg.bounds(), (0.1, 10.0));
        assert!((0.0..=1.0).contains(&both_neg.apply(1.0)));

        let equal_bounds = Normalize::log_bounds(5.0, 5.0).resolve(&[1.0, 10.0]);
        assert_eq!(equal_bounds.bounds(), (5.0, 5.0));
        assert_eq!(equal_bounds.apply(5.0), 0.5);
        assert_eq!(equal_bounds.apply(100.0), 0.5);
        assert!(equal_bounds.apply(0.0).is_nan());

        let swapped = Normalize::log_bounds(100.0, 1.0).resolve(&[]);
        assert_eq!(swapped.bounds(), (1.0, 100.0));
        assert!((swapped.apply(10.0) - 0.5).abs() < 1e-12);

        let equal_data = Normalize::log().resolve(&[5.0, 5.0]);
        assert_eq!(equal_data.bounds(), (5.0, 5.0));
        assert_eq!(equal_data.apply(5.0), 0.5);

        let non_pos_data = Normalize::log().resolve(&[-1.0, 0.0]);
        assert_eq!(non_pos_data.bounds(), (0.1, 10.0));
        assert!((0.0..=1.0).contains(&non_pos_data.apply(1.0)));
    }
}
