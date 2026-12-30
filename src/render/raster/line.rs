//! Strictly clipped, mask-free anti-aliased solid polyline rasterizer.

use crate::color::Color;
use crate::geom::{Bbox, Path, PathCmd, Point2, clip_segment};
use crate::render::snap_coord;

use super::blend_bytes;

#[inline]
pub(super) fn is_polyline_only(path: &Path) -> bool {
    path.cmds()
        .iter()
        .all(|c| matches!(c, PathCmd::MoveTo(_) | PathCmd::LineTo(_)))
}

/// Strictly clipped, mask-free, zero-`sqrt` inner-loop anti-aliased polyline rasterizer.
///
/// Every pixel write is strictly bounded to `[cx0..cx1, cy0..cy1]`, guaranteeing zero
/// bleed outside `plot_bbox`. Uses incremental signed perpendicular distance (`d += nx/ny`)
/// with fast fixed-point integer `src_over` blending directly into `pixmap.data_mut()`.
pub(super) fn rasterize_solid_polyline(
    data: &mut [u8],
    canvas_w: usize,
    path: &Path,
    color: Color,
    stroke_width_px: f64,
    pixel_snap: bool,
    clip: (usize, usize, usize, usize),
) {
    let (cx0, cy0, cx1, cy1) = clip;
    let radius = (stroke_width_px * 0.5) as f32;
    let outer_r = radius + 0.5;
    let pad = (outer_r + 1.0) as f64;
    let clip_f64 = Bbox::from_extents(
        cx0 as f64 - pad,
        cy0 as f64 - pad,
        cx1 as f64 + pad,
        cy1 as f64 + pad,
    );

    let sr = color.r as u32;
    let sg = color.g as u32;
    let sb = color.b as u32;
    let sa = color.a as u32;

    let snap_pt = |p: Point2| -> Point2 {
        if pixel_snap {
            Point2::new(
                snap_coord(p.x, stroke_width_px),
                snap_coord(p.y, stroke_width_px),
            )
        } else {
            p
        }
    };

    let mut prev: Option<Point2> = None;
    for &cmd in path.cmds() {
        match cmd {
            PathCmd::MoveTo(p) => {
                prev = p.is_finite().then(|| snap_pt(p));
            }
            PathCmd::LineTo(p) => {
                if !p.is_finite() {
                    prev = None;
                    continue;
                }
                let p1 = snap_pt(p);
                let Some(p0) = prev else {
                    prev = Some(p1);
                    continue;
                };
                prev = Some(p1);

                // Fast-accept or clip in f64 before stepping pixels.
                let (c0, c1) = if clip_f64.contains(p0) && clip_f64.contains(p1) {
                    (p0, p1)
                } else if let Some(seg) = clip_segment(p0, p1, clip_f64) {
                    seg
                } else {
                    continue;
                };

                let x0 = c0.x as f32;
                let y0 = c0.y as f32;
                let x1 = c1.x as f32;
                let y1 = c1.y as f32;
                let dx = x1 - x0;
                let dy = y1 - y0;
                let abs_dx = dx.abs();
                let abs_dy = dy.abs();

                // Axis-aligned vertical fast-path with exact LineCap::Butt overlap.
                if abs_dx < 1e-3 {
                    let x_lo = ((x0 - outer_r).floor().max(cx0 as f32) as usize).min(cx1);
                    let x_hi = ((x0 + outer_r).ceil().min(cx1 as f32) as usize).min(cx1);
                    let y_min = y0.min(y1);
                    let y_max = y0.max(y1);
                    let y_lo = (y_min.floor().max(cy0 as f32) as usize).min(cy1);
                    let y_hi = (y_max.ceil().min(cy1 as f32) as usize).min(cy1);
                    if y_lo >= y_hi {
                        continue;
                    }
                    for ix in x_lo..x_hi {
                        let cov_x = (outer_r - ((ix as f32 + 0.5) - x0).abs()).clamp(0.0, 1.0);
                        let cov_x_u8 = (cov_x * 255.0 + 0.5) as u32;
                        if cov_x_u8 == 0 {
                            continue;
                        }
                        if sa == 255 && cov_x_u8 >= 255 && y_hi > y_lo + 2 {
                            let py_t = y_lo as f32 + 0.5;
                            let ct = (((py_t + 0.5).min(y_max) - (py_t - 0.5).max(y_min))
                                .clamp(0.0, 1.0)
                                * 255.0
                                + 0.5) as u32;
                            blend_bytes(data, y_lo * canvas_w + ix, sr, sg, sb, sa, ct);
                            for iy in (y_lo + 1)..(y_hi - 1) {
                                let off = (iy * canvas_w + ix) * 4;
                                data[off] = sr as u8;
                                data[off + 1] = sg as u8;
                                data[off + 2] = sb as u8;
                                data[off + 3] = 255;
                            }
                            let py_b = (y_hi - 1) as f32 + 0.5;
                            let cb = (((py_b + 0.5).min(y_max) - (py_b - 0.5).max(y_min))
                                .clamp(0.0, 1.0)
                                * 255.0
                                + 0.5) as u32;
                            blend_bytes(data, (y_hi - 1) * canvas_w + ix, sr, sg, sb, sa, cb);
                        } else {
                            for iy in y_lo..y_hi {
                                let py = iy as f32 + 0.5;
                                let cov_y =
                                    ((py + 0.5).min(y_max) - (py - 0.5).max(y_min)).clamp(0.0, 1.0);
                                let c = (cov_x * cov_y * 255.0 + 0.5) as u32;
                                blend_bytes(data, iy * canvas_w + ix, sr, sg, sb, sa, c);
                            }
                        }
                    }
                    continue;
                }

                // Axis-aligned horizontal fast-path with exact LineCap::Butt overlap.
                if abs_dy < 1e-3 {
                    let y_lo = ((y0 - outer_r).floor().max(cy0 as f32) as usize).min(cy1);
                    let y_hi = ((y0 + outer_r).ceil().min(cy1 as f32) as usize).min(cy1);
                    let x_min = x0.min(x1);
                    let x_max = x0.max(x1);
                    let x_lo = (x_min.floor().max(cx0 as f32) as usize).min(cx1);
                    let x_hi = (x_max.ceil().min(cx1 as f32) as usize).min(cx1);
                    if x_lo >= x_hi {
                        continue;
                    }
                    for iy in y_lo..y_hi {
                        let cov_y = (outer_r - ((iy as f32 + 0.5) - y0).abs()).clamp(0.0, 1.0);
                        let cov_y_u8 = (cov_y * 255.0 + 0.5) as u32;
                        if cov_y_u8 == 0 {
                            continue;
                        }
                        let row = iy * canvas_w;
                        for ix in x_lo..x_hi {
                            let px = ix as f32 + 0.5;
                            let cov_x =
                                ((px + 0.5).min(x_max) - (px - 0.5).max(x_min)).clamp(0.0, 1.0);
                            let c = (cov_y * cov_x * 255.0 + 0.5) as u32;
                            blend_bytes(data, row + ix, sr, sg, sb, sa, c);
                        }
                    }
                    continue;
                }

                let len_sq = dx * dx + dy * dy;
                if len_sq < 1e-8 {
                    continue;
                }
                let inv_len = 1.0 / len_sq.sqrt();
                let nx = -dy * inv_len;
                let ny = dx * inv_len;

                // Zero-sqrt incremental signed perpendicular distance along major axis.
                // Split into leading cap, branch-free interior (incremental xc/yc), and
                // trailing cap so the hot interior loop has zero clamps or cap branches.
                let opaque_src = sa == 255;
                if abs_dx >= abs_dy {
                    let x_min = x0.min(x1);
                    let x_max = x0.max(x1);
                    let slope = dy / dx;
                    let half_band = outer_r / ny.abs() + 0.5;
                    let cap_ext = if len_sq >= 16.0 { outer_r } else { 0.5 };
                    let x_lo = ((x_min - cap_ext).floor().max(cx0 as f32) as usize).min(cx1);
                    let x_hi = ((x_max + cap_ext).ceil().min(cx1 as f32) as usize).min(cx1);
                    let x_int_lo = if len_sq >= 16.0 {
                        ((x_min - 0.5).ceil().max(x_lo as f32) as usize).min(x_hi)
                    } else {
                        x_lo
                    };
                    let x_int_hi = if len_sq >= 16.0 {
                        ((x_max - 0.5).floor().max(x_int_lo as f32) as usize + 1).min(x_hi)
                    } else {
                        x_hi
                    };

                    // Leading cap (only for segments >= 4 px).
                    for ix in x_lo..x_int_lo {
                        let px = ix as f32 + 0.5;
                        let yc = y0 + (x_min - x0) * slope;
                        let y_lo = ((yc - half_band).floor().max(cy0 as f32) as usize).min(cy1);
                        let y_hi = ((yc + half_band).ceil().min(cy1 as f32) as usize).min(cy1);
                        let (ex0, ey0) = if x0 <= x1 { (x0, y0) } else { (x1, y1) };
                        let dx_e2 = (px - ex0) * (px - ex0);
                        for iy in y_lo..y_hi {
                            let dy_e = (iy as f32 + 0.5) - ey0;
                            let cov = outer_r - (dx_e2 + dy_e * dy_e).sqrt();
                            if cov > 0.0 {
                                let c = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                blend_bytes(data, iy * canvas_w + ix, sr, sg, sb, sa, c);
                            }
                        }
                    }

                    // Branch-free interior loop.
                    let mut yc = y0 + ((x_int_lo as f32 + 0.5) - x0) * slope;
                    for ix in x_int_lo..x_int_hi {
                        let px = ix as f32 + 0.5;
                        let y_lo = ((yc - half_band).floor().max(cy0 as f32) as usize).min(cy1);
                        let y_hi = ((yc + half_band).ceil().min(cy1 as f32) as usize).min(cy1);
                        let mut d = (px - x0) * nx + ((y_lo as f32 + 0.5) - y0) * ny;
                        if opaque_src {
                            for iy in y_lo..y_hi {
                                let cov = outer_r - d.abs();
                                if cov > 0.0 {
                                    let alpha = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                    let off = (iy * canvas_w + ix) * 4;
                                    if alpha >= 255 {
                                        data[off] = sr as u8;
                                        data[off + 1] = sg as u8;
                                        data[off + 2] = sb as u8;
                                        data[off + 3] = 255;
                                    } else if data[off + 3] == 255 {
                                        let inv = 255 - alpha;
                                        data[off] = (((sr * alpha + data[off] as u32 * inv + 128)
                                            * 257)
                                            >> 16)
                                            as u8;
                                        data[off + 1] =
                                            (((sg * alpha + data[off + 1] as u32 * inv + 128)
                                                * 257)
                                                >> 16)
                                                as u8;
                                        data[off + 2] =
                                            (((sb * alpha + data[off + 2] as u32 * inv + 128)
                                                * 257)
                                                >> 16)
                                                as u8;
                                    } else {
                                        blend_bytes(
                                            data,
                                            iy * canvas_w + ix,
                                            sr,
                                            sg,
                                            sb,
                                            sa,
                                            alpha,
                                        );
                                    }
                                }
                                d += ny;
                            }
                        } else {
                            for iy in y_lo..y_hi {
                                let cov = outer_r - d.abs();
                                if cov > 0.0 {
                                    let c = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                    blend_bytes(data, iy * canvas_w + ix, sr, sg, sb, sa, c);
                                }
                                d += ny;
                            }
                        }
                        yc += slope;
                    }

                    // Trailing cap (only for segments >= 4 px).
                    for ix in x_int_hi..x_hi {
                        let px = ix as f32 + 0.5;
                        let yc = y0 + (x_max - x0) * slope;
                        let y_lo = ((yc - half_band).floor().max(cy0 as f32) as usize).min(cy1);
                        let y_hi = ((yc + half_band).ceil().min(cy1 as f32) as usize).min(cy1);
                        let (ex0, ey0) = if x0 >= x1 { (x0, y0) } else { (x1, y1) };
                        let dx_e2 = (px - ex0) * (px - ex0);
                        for iy in y_lo..y_hi {
                            let dy_e = (iy as f32 + 0.5) - ey0;
                            let cov = outer_r - (dx_e2 + dy_e * dy_e).sqrt();
                            if cov > 0.0 {
                                let c = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                blend_bytes(data, iy * canvas_w + ix, sr, sg, sb, sa, c);
                            }
                        }
                    }
                } else {
                    let y_min = y0.min(y1);
                    let y_max = y0.max(y1);
                    let inv_slope = dx / dy;
                    let half_band = outer_r / nx.abs() + 0.5;
                    let cap_ext = if len_sq >= 16.0 { outer_r } else { 0.5 };
                    let y_lo = ((y_min - cap_ext).floor().max(cy0 as f32) as usize).min(cy1);
                    let y_hi = ((y_max + cap_ext).ceil().min(cy1 as f32) as usize).min(cy1);
                    let y_int_lo = if len_sq >= 16.0 {
                        ((y_min - 0.5).ceil().max(y_lo as f32) as usize).min(y_hi)
                    } else {
                        y_lo
                    };
                    let y_int_hi = if len_sq >= 16.0 {
                        ((y_max - 0.5).floor().max(y_int_lo as f32) as usize + 1).min(y_hi)
                    } else {
                        y_hi
                    };

                    // Leading cap (only for segments >= 4 px).
                    for iy in y_lo..y_int_lo {
                        let py = iy as f32 + 0.5;
                        let xc = x0 + (y_min - y0) * inv_slope;
                        let x_lo = ((xc - half_band).floor().max(cx0 as f32) as usize).min(cx1);
                        let x_hi = ((xc + half_band).ceil().min(cx1 as f32) as usize).min(cx1);
                        let (ex0, ey0) = if y0 <= y1 { (x0, y0) } else { (x1, y1) };
                        let dy_e2 = (py - ey0) * (py - ey0);
                        let row = iy * canvas_w;
                        for ix in x_lo..x_hi {
                            let dx_e = (ix as f32 + 0.5) - ex0;
                            let cov = outer_r - (dx_e * dx_e + dy_e2).sqrt();
                            if cov > 0.0 {
                                let c = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                blend_bytes(data, row + ix, sr, sg, sb, sa, c);
                            }
                        }
                    }

                    // Branch-free interior loop (dominant path for M4 spikes & dense curves).
                    let mut xc = x0 + ((y_int_lo as f32 + 0.5) - y0) * inv_slope;
                    for iy in y_int_lo..y_int_hi {
                        let py = iy as f32 + 0.5;
                        let x_lo = ((xc - half_band).floor().max(cx0 as f32) as usize).min(cx1);
                        let x_hi = ((xc + half_band).ceil().min(cx1 as f32) as usize).min(cx1);
                        let row = iy * canvas_w;
                        let mut d = ((x_lo as f32 + 0.5) - x0) * nx + (py - y0) * ny;
                        let row_slice = &mut data[(row + x_lo) * 4..(row + x_hi) * 4];
                        if opaque_src {
                            for px_bytes in row_slice.as_chunks_mut::<4>().0 {
                                let cov = outer_r - d.abs();
                                if cov > 0.0 {
                                    let alpha = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                    if alpha >= 255 {
                                        *px_bytes = [sr as u8, sg as u8, sb as u8, 255];
                                    } else if px_bytes[3] == 255 {
                                        let inv = 255 - alpha;
                                        px_bytes[0] =
                                            (((sr * alpha + px_bytes[0] as u32 * inv + 128) * 257)
                                                >> 16)
                                                as u8;
                                        px_bytes[1] =
                                            (((sg * alpha + px_bytes[1] as u32 * inv + 128) * 257)
                                                >> 16)
                                                as u8;
                                        px_bytes[2] =
                                            (((sb * alpha + px_bytes[2] as u32 * inv + 128) * 257)
                                                >> 16)
                                                as u8;
                                    } else {
                                        let inv = 255 - alpha;
                                        let out_a =
                                            ((255 * alpha + px_bytes[3] as u32 * inv + 128) * 257)
                                                >> 16;
                                        px_bytes[0] =
                                            (((sr * alpha + px_bytes[0] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[1] =
                                            (((sg * alpha + px_bytes[1] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[2] =
                                            (((sb * alpha + px_bytes[2] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[3] = out_a as u8;
                                    }
                                }
                                d += nx;
                            }
                        } else {
                            for px_bytes in row_slice.as_chunks_mut::<4>().0 {
                                let cov = outer_r - d.abs();
                                if cov > 0.0 {
                                    let cov_u8 = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                    let alpha = ((cov_u8 * sa + 128) * 257) >> 16;
                                    if alpha >= 255 {
                                        *px_bytes = [sr as u8, sg as u8, sb as u8, 255];
                                    } else if alpha > 0 {
                                        let inv = 255 - alpha;
                                        let out_a =
                                            ((255 * alpha + px_bytes[3] as u32 * inv + 128) * 257)
                                                >> 16;
                                        px_bytes[0] =
                                            (((sr * alpha + px_bytes[0] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[1] =
                                            (((sg * alpha + px_bytes[1] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[2] =
                                            (((sb * alpha + px_bytes[2] as u32 * inv + 128) * 257)
                                                >> 16)
                                                .min(out_a)
                                                as u8;
                                        px_bytes[3] = out_a as u8;
                                    }
                                }
                                d += nx;
                            }
                        }
                        xc += inv_slope;
                    }

                    // Trailing cap (only for segments >= 4 px).
                    for iy in y_int_hi..y_hi {
                        let py = iy as f32 + 0.5;
                        let xc = x0 + (y_max - y0) * inv_slope;
                        let x_lo = ((xc - half_band).floor().max(cx0 as f32) as usize).min(cx1);
                        let x_hi = ((xc + half_band).ceil().min(cx1 as f32) as usize).min(cx1);
                        let (ex0, ey0) = if y0 >= y1 { (x0, y0) } else { (x1, y1) };
                        let dy_e2 = (py - ey0) * (py - ey0);
                        let row = iy * canvas_w;
                        for ix in x_lo..x_hi {
                            let dx_e = (ix as f32 + 0.5) - ex0;
                            let cov = outer_r - (dx_e * dx_e + dy_e2).sqrt();
                            if cov > 0.0 {
                                let c = (cov.min(1.0) * 255.0 + 0.5) as u32;
                                blend_bytes(data, row + ix, sr, sg, sb, sa, c);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
