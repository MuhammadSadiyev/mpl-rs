//! Quantized, memory-bounded SDF marker stamp batch rasterizer.

use std::collections::HashMap;

use crate::plot::Marker;
use crate::render::{MarkerBatch, MarkerInstance};

/// Hard upper bound on cached marker stamps per batch to prevent OOM when
/// thousands of distinct per-point radii are supplied.
pub(super) const MAX_MARKER_STAMPS: usize = 256;

struct MarkerStamp {
    size: usize,
    half: i32,
    fill: Vec<u8>,
    stroke: Option<Vec<u8>>,
}

/// Rasterizes a batch of homogeneous markers using a `0.25 px`-quantized stamp cache
/// capped at [`MAX_MARKER_STAMPS`] entries. Returns the final cache entry count.
pub(super) fn rasterize_marker_batch(
    data: &mut [u8],
    canvas_w: usize,
    batch: &MarkerBatch,
    clip: (usize, usize, usize, usize),
) -> usize {
    let mut cache: HashMap<(u32, u32), MarkerStamp> = HashMap::new();

    for inst in &batch.instances {
        if !inst.x.is_finite()
            || !inst.y.is_finite()
            || !inst.radius_px.is_finite()
            || inst.radius_px <= 0.0
        {
            continue;
        }
        let has_stroke = inst.stroke.is_some_and(|c| c.a > 0)
            && inst.stroke_width_px.is_finite()
            && inst.stroke_width_px > 0.0;
        if inst.fill.a == 0 && !has_stroke {
            continue;
        }

        let r_clamped = inst.radius_px.min(1024.0);
        let sw_clamped = if has_stroke {
            inst.stroke_width_px.min(256.0)
        } else {
            0.0
        };

        let r_q = (r_clamped * 4.0).round().max(1.0) as u32;
        let sw_q = if has_stroke {
            (sw_clamped * 4.0).round().max(1.0) as u32
        } else {
            0
        };
        let key = (r_q, sw_q);

        if let Some(stamp) = cache.get(&key) {
            blit_marker_stamp(data, canvas_w, inst, stamp, clip);
        } else if cache.len() < MAX_MARKER_STAMPS {
            let stamp = build_marker_stamp(batch.marker, r_q as f32 * 0.25, sw_q as f32 * 0.25);
            blit_marker_stamp(data, canvas_w, inst, &stamp, clip);
            cache.insert(key, stamp);
        } else {
            let transient = build_marker_stamp(batch.marker, r_q as f32 * 0.25, sw_q as f32 * 0.25);
            blit_marker_stamp(data, canvas_w, inst, &transient, clip);
        }
    }

    cache.len()
}

fn blit_marker_stamp(
    data: &mut [u8],
    canvas_w: usize,
    inst: &MarkerInstance,
    stamp: &MarkerStamp,
    clip: (usize, usize, usize, usize),
) {
    let (cx0, cy0, cx1, cy1) = clip;
    let bx0 = inst.x.round() as i32 - stamp.half;
    let by0 = inst.y.round() as i32 - stamp.half;
    let size = stamp.size as i32;

    let x_start = bx0.max(cx0 as i32);
    let y_start = by0.max(cy0 as i32);
    let x_end = (bx0 + size).min(cx1 as i32);
    let y_end = (by0 + size).min(cy1 as i32);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let fr = inst.fill.r as u32;
    let fg = inst.fill.g as u32;
    let fb = inst.fill.b as u32;
    let fa = inst.fill.a as u32;

    if fa > 0 {
        let sx_start = (x_start - bx0) as usize;
        let sx_end = (x_end - bx0) as usize;
        let dx_start = x_start as usize;
        let dx_end = x_end as usize;
        for py in y_start..y_end {
            let sy = (py - by0) as usize;
            let srow = sy * stamp.size;
            let drow = (py as usize) * canvas_w;
            let cov_slice = &stamp.fill[srow + sx_start..srow + sx_end];
            let dst_slice = &mut data[(drow + dx_start) * 4..(drow + dx_end) * 4];
            blit_cov_row(dst_slice, cov_slice, fr, fg, fb, fa);
        }
    }

    if let (Some(sc), Some(smask)) = (inst.stroke, stamp.stroke.as_ref())
        && sc.a > 0
    {
        let sr = sc.r as u32;
        let sg = sc.g as u32;
        let sb = sc.b as u32;
        let sa = sc.a as u32;
        let sx_start = (x_start - bx0) as usize;
        let sx_end = (x_end - bx0) as usize;
        let dx_start = x_start as usize;
        let dx_end = x_end as usize;
        for py in y_start..y_end {
            let sy = (py - by0) as usize;
            let srow = sy * stamp.size;
            let drow = (py as usize) * canvas_w;
            let cov_slice = &smask[srow + sx_start..srow + sx_end];
            let dst_slice = &mut data[(drow + dx_start) * 4..(drow + dx_end) * 4];
            blit_cov_row(dst_slice, cov_slice, sr, sg, sb, sa);
        }
    }
}

#[inline(always)]
fn blit_cov_row(dst_bytes: &mut [u8], cov_row: &[u8], sr: u32, sg: u32, sb: u32, sa: u32) {
    let (dst_px, _) = dst_bytes.as_chunks_mut::<4>();
    for (px, &cov_u8) in dst_px.iter_mut().zip(cov_row.iter()) {
        if cov_u8 == 0 {
            continue;
        }
        let alpha = ((cov_u8 as u32 * sa + 128) * 257) >> 16;
        if alpha == 0 {
            continue;
        }
        if alpha >= 255 {
            *px = [sr as u8, sg as u8, sb as u8, 255];
        } else if px[3] == 255 {
            let inv = 255 - alpha;
            px[0] = (((sr * alpha + px[0] as u32 * inv + 128) * 257) >> 16) as u8;
            px[1] = (((sg * alpha + px[1] as u32 * inv + 128) * 257) >> 16) as u8;
            px[2] = (((sb * alpha + px[2] as u32 * inv + 128) * 257) >> 16) as u8;
        } else {
            let inv = 255 - alpha;
            let out_a = ((255 * alpha + px[3] as u32 * inv + 128) * 257) >> 16;
            px[0] = (((sr * alpha + px[0] as u32 * inv + 128) * 257) >> 16).min(out_a) as u8;
            px[1] = (((sg * alpha + px[1] as u32 * inv + 128) * 257) >> 16).min(out_a) as u8;
            px[2] = (((sb * alpha + px[2] as u32 * inv + 128) * 257) >> 16).min(out_a) as u8;
            px[3] = out_a as u8;
        }
    }
}

fn build_marker_stamp(marker: Marker, radius: f32, stroke_w: f32) -> MarkerStamp {
    let extent = (radius + stroke_w * 0.5 + 1.5).ceil() as i32;
    let half = extent.max(1);
    let size = (half * 2 + 1) as usize;
    let mut fill = vec![0u8; size * size];
    let mut stroke = (stroke_w > 0.0).then(|| vec![0u8; size * size]);

    for iy in 0..size {
        let dy = iy as f32 - half as f32;
        for ix in 0..size {
            let dx = ix as f32 - half as f32;
            let sdf = marker_sdf(marker, dx, dy, radius);
            let idx = iy * size + ix;

            if marker == Marker::Cross {
                // Cross is stroke-only; fill mask holds the crisp X shape.
                let cov = (0.5 + stroke_w.max(1.0) * 0.5 - sdf).clamp(0.0, 1.0);
                fill[idx] = (cov * 255.0 + 0.5) as u8;
            } else {
                let fcov = (0.5 - sdf).clamp(0.0, 1.0);
                fill[idx] = (fcov * 255.0 + 0.5) as u8;
                if let Some(ref mut sm) = stroke {
                    let scov = (0.5 + stroke_w * 0.5 - sdf.abs()).clamp(0.0, 1.0);
                    sm[idx] = (scov * 255.0 + 0.5) as u8;
                }
            }
        }
    }

    MarkerStamp {
        size,
        half,
        fill,
        stroke,
    }
}

#[inline]
fn marker_sdf(marker: Marker, dx: f32, dy: f32, r: f32) -> f32 {
    match marker {
        Marker::Circle => (dx * dx + dy * dy).sqrt() - r,
        Marker::Square => dx.abs().max(dy.abs()) - r,
        Marker::TriangleUp => {
            // Triangle with apex at (0, -r) and base corners (±r, +r).
            let p_x = dx.abs();
            let p_y = dy;
            let d_bottom = p_y - r;
            // Right edge from (0, -r) to (r, r): normal points outward (+2r, -r) normalized.
            let ex = r;
            let ey = 2.0 * r;
            let inv = 1.0 / (ex * ex + ey * ey).sqrt();
            let d_side = (p_x * ey - (p_y + r) * ex) * inv;
            d_bottom.max(d_side)
        }
        Marker::Cross => {
            let d1 = dist_to_segment(dx, dy, -r, -r, r, r);
            let d2 = dist_to_segment(dx, dy, -r, r, r, -r);
            d1.min(d2)
        }
    }
}

#[inline]
fn dist_to_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-8 {
        return ((px - x0) * (px - x0) + (py - y0) * (py - y0)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let ex = px - (x0 + t * dx);
    let ey = py - (y0 + t * dy);
    (ex * ex + ey * ey).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;

    #[test]
    fn marker_stamp_cache_quantizes_to_quarter_px_and_caps_at_256() {
        let mut buf = vec![255u8; 64 * 64 * 4];
        let clip = (0, 0, 64, 64);

        // 2.00 and 2.05 both round to 2.00 under 0.25 px quantization -> 1 cache entry.
        let batch_q = MarkerBatch {
            marker: Marker::Circle,
            instances: vec![
                MarkerInstance {
                    x: 20.0,
                    y: 20.0,
                    radius_px: 2.00,
                    fill: Color::TAB_BLUE,
                    stroke: None,
                    stroke_width_px: 0.0,
                },
                MarkerInstance {
                    x: 40.0,
                    y: 40.0,
                    radius_px: 2.05,
                    fill: Color::TAB_ORANGE,
                    stroke: None,
                    stroke_width_px: 0.0,
                },
            ],
            rasterized: false,
        };
        assert_eq!(rasterize_marker_batch(&mut buf, 64, &batch_q, clip), 1);

        // 500 distinct quarter-pixel radii must cap strictly at MAX_MARKER_STAMPS (256).
        let instances: Vec<MarkerInstance> = (0..500)
            .map(|i| MarkerInstance {
                x: 32.0,
                y: 32.0,
                radius_px: 1.0 + i as f32 * 0.25,
                fill: Color::TAB_GREEN.with_alpha(0.2),
                stroke: None,
                stroke_width_px: 0.0,
            })
            .collect();
        let batch_many = MarkerBatch {
            marker: Marker::Square,
            instances,
            rasterized: false,
        };
        let count = rasterize_marker_batch(&mut buf, 64, &batch_many, clip);
        assert_eq!(count, MAX_MARKER_STAMPS);
    }
}
