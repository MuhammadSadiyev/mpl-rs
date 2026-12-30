//! Legend layout and fast `64 × 48` occupancy-grid `LegendLoc::Best` placement.

use crate::color::Color;
use crate::geom::{Bbox, PathCmd, Point2};
use crate::plot::{LegendLoc, PlotItem};
use crate::render::{LineCap, LineJoin, PaintStyle, pt_to_px};
use crate::text::{HAlign, TextRun, TextSession, VAlign};

use super::{LegendEntry, LegendSwatch, ResolvedItem, ResolvedLegend};

pub(super) struct LegendContext<'a> {
    pub loc: LegendLoc,
    pub plot_bbox: Bbox,
    pub dpi: f64,
    pub font_size_px: f64,
    pub resolved_items: &'a [ResolvedItem],
    pub annotations: &'a [TextRun],
}

pub(super) fn build_legend(
    items: &[PlotItem],
    ctx: &LegendContext<'_>,
    text_session: &TextSession<'_>,
) -> Option<ResolvedLegend> {
    let labeled: Vec<&PlotItem> = items
        .iter()
        .filter(|it| it.label().is_some_and(|s| !s.is_empty()))
        .collect();
    if labeled.is_empty() {
        return None;
    }

    let dpi = ctx.dpi;
    let plot_bbox = ctx.plot_bbox;
    let pad_x = pt_to_px(6.0, dpi);
    let pad_y = pt_to_px(4.5, dpi);
    let swatch_len = pt_to_px(18.0, dpi);
    let swatch_gap = pt_to_px(6.0, dpi);
    let row_gap = pt_to_px(3.5, dpi);
    let margin = pt_to_px(6.0, dpi);

    let mut max_label_w = 0.0_f64;
    let mut row_h = 0.0_f64;
    for it in &labeled {
        let (w, h) = text_session.measure_text(it.label().unwrap_or(""), ctx.font_size_px);
        max_label_w = max_label_w.max(w);
        row_h = row_h.max(h);
    }

    let box_w = pad_x * 2.0 + swatch_len + swatch_gap + max_label_w;
    let box_h = pad_y * 2.0 + labeled.len() as f64 * row_h + (labeled.len() - 1) as f64 * row_gap;

    let chosen_loc = if ctx.loc == LegendLoc::Best {
        choose_best_legend_loc(
            plot_bbox,
            box_w,
            box_h,
            margin,
            ctx.resolved_items,
            ctx.annotations,
            text_session,
        )
    } else {
        ctx.loc
    };

    let (box_x0, box_y0) = legend_origin(chosen_loc, plot_bbox, box_w, box_h, margin);
    let box_bbox = Bbox::from_xywh(box_x0, box_y0, box_w, box_h);

    let mut entries = Vec::with_capacity(labeled.len());
    for (i, it) in labeled.iter().enumerate() {
        let cy = box_y0 + pad_y + row_h * 0.5 + i as f64 * (row_h + row_gap);
        let sx0 = box_x0 + pad_x;
        let sx1 = sx0 + swatch_len;

        let swatch = match it {
            PlotItem::Line(l) => {
                let stroke_w = pt_to_px(l.linewidth_pt, dpi).max(1.0);
                let mut style = PaintStyle::stroke(l.color, stroke_w)
                    .with_join(LineJoin::Bevel)
                    .with_cap(LineCap::Butt);
                if let Some(d) = l.linestyle.dash_pt() {
                    style = style.with_dash(d.iter().map(|&v| pt_to_px(v, dpi)).collect());
                }
                LegendSwatch::Line {
                    p0: Point2::new(sx0, cy),
                    p1: Point2::new(sx1, cy),
                    style,
                }
            }
            PlotItem::RefLine(rl) => {
                let stroke_w = pt_to_px(rl.linewidth_pt, dpi).max(1.0);
                let mut style = PaintStyle::stroke(rl.color, stroke_w)
                    .with_join(LineJoin::Bevel)
                    .with_cap(LineCap::Butt);
                if let Some(d) = rl.linestyle.dash_pt() {
                    style = style.with_dash(d.iter().map(|&v| pt_to_px(v, dpi)).collect());
                }
                LegendSwatch::Line {
                    p0: Point2::new(sx0, cy),
                    p1: Point2::new(sx1, cy),
                    style,
                }
            }
            PlotItem::Scatter(s) => {
                let fill = if s.values.is_some() {
                    s.colormap.sample(0.65).with_alpha(s.alpha)
                } else {
                    s.color
                        .with_alpha((s.color.opacity() * s.alpha as f64) as f32)
                };
                let stroke = s
                    .edgecolor
                    .map(|c| c.with_alpha((c.opacity() * s.alpha as f64) as f32));
                LegendSwatch::Marker {
                    marker: s.marker,
                    center: Point2::new((sx0 + sx1) * 0.5, cy),
                    radius_px: pt_to_px(3.5, dpi),
                    fill,
                    stroke,
                    stroke_width_px: pt_to_px(s.edgewidth_pt, dpi).max(0.5),
                }
            }
            PlotItem::Bar(b) => {
                let h = (row_h * 0.72).max(4.0);
                let rect = Bbox::from_xywh(sx0, cy - h * 0.5, swatch_len, h);
                let fill = b
                    .color
                    .with_alpha((b.color.opacity() * b.alpha as f64) as f32);
                let mut style = PaintStyle::fill(fill).with_pixel_snap(true);
                if let Some(ec) = b.edgecolor {
                    style = style.with_stroke(ec, pt_to_px(b.edgewidth_pt, dpi).max(0.5));
                }
                LegendSwatch::Patch { rect, style }
            }
            PlotItem::FillBetween(f) => {
                let h = (row_h * 0.72).max(4.0);
                let rect = Bbox::from_xywh(sx0, cy - h * 0.5, swatch_len, h);
                let mut style = PaintStyle::fill(f.color);
                if let Some(ec) = f.edgecolor {
                    style = style.with_stroke(ec, pt_to_px(f.edgewidth_pt, dpi).max(0.5));
                }
                LegendSwatch::Patch { rect, style }
            }
            PlotItem::Image(im) => {
                let h = (row_h * 0.72).max(4.0);
                let rect = Bbox::from_xywh(sx0, cy - h * 0.5, swatch_len, h);
                let style = PaintStyle::fill(im.colormap.sample(0.65).with_alpha(im.alpha));
                LegendSwatch::Patch { rect, style }
            }
        };

        let label = TextRun::new(
            it.label().unwrap_or(""),
            Point2::new(sx1 + swatch_gap, cy),
            ctx.font_size_px,
            Color::BLACK,
        )
        .h_align(HAlign::Left)
        .v_align(VAlign::Center);

        entries.push(LegendEntry { swatch, label });
    }

    Some(ResolvedLegend { box_bbox, entries })
}

fn legend_origin(loc: LegendLoc, pb: Bbox, box_w: f64, box_h: f64, margin: f64) -> (f64, f64) {
    let x_left = pb.x0 + margin;
    let x_right = pb.x1 - margin - box_w;
    let x_center = pb.x0 + (pb.width() - box_w) * 0.5;
    let y_top = pb.y0 + margin;
    let y_bottom = pb.y1 - margin - box_h;
    let y_center = pb.y0 + (pb.height() - box_h) * 0.5;

    match loc {
        LegendLoc::Best | LegendLoc::UpperRight => (x_right, y_top),
        LegendLoc::UpperLeft => (x_left, y_top),
        LegendLoc::LowerRight => (x_right, y_bottom),
        LegendLoc::LowerLeft => (x_left, y_bottom),
        LegendLoc::UpperCenter => (x_center, y_top),
        LegendLoc::LowerCenter => (x_center, y_bottom),
        LegendLoc::CenterRight => (x_right, y_center),
        LegendLoc::CenterLeft => (x_left, y_center),
    }
}

/// Fast `< 0.1 ms` `LegendLoc::Best` placement over a stack-allocated `64 × 48` occupancy grid.
fn choose_best_legend_loc(
    pb: Bbox,
    box_w: f64,
    box_h: f64,
    margin: f64,
    resolved_items: &[ResolvedItem],
    annotations: &[TextRun],
    text_session: &TextSession<'_>,
) -> LegendLoc {
    const GW: usize = 64;
    const GH: usize = 48;
    const CANDIDATES: [LegendLoc; 8] = [
        LegendLoc::UpperRight,
        LegendLoc::UpperLeft,
        LegendLoc::LowerLeft,
        LegendLoc::LowerRight,
        LegendLoc::CenterRight,
        LegendLoc::CenterLeft,
        LegendLoc::LowerCenter,
        LegendLoc::UpperCenter,
    ];

    let pw = pb.width();
    let ph = pb.height();
    if !pb.is_valid() || pw <= 0.0 || ph <= 0.0 {
        return LegendLoc::UpperRight;
    }

    let mut grid = [0u16; GW * GH];
    let inv_w = GW as f64 / pw;
    let inv_h = GH as f64 / ph;

    let to_gx = |x: f64| -> isize { ((x - pb.x0) * inv_w).floor() as isize };
    let to_gy = |y: f64| -> isize { ((y - pb.y0) * inv_h).floor() as isize };

    let mark_cell = |grid: &mut [u16; GW * GH], gx: isize, gy: isize, weight: u16| {
        if gx >= 0 && gx < GW as isize && gy >= 0 && gy < GH as isize {
            let idx = gy as usize * GW + gx as usize;
            grid[idx] = grid[idx].saturating_add(weight);
        }
    };

    let mark_seg = |grid: &mut [u16; GW * GH], p0: Point2, p1: Point2, weight: u16| {
        let gx0 = to_gx(p0.x);
        let gy0 = to_gy(p0.y);
        let gx1 = to_gx(p1.x);
        let gy1 = to_gy(p1.y);
        let steps = (gx1 - gx0).abs().max((gy1 - gy0).abs()).clamp(1, 128);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let gx = (gx0 as f64 + (gx1 - gx0) as f64 * t).round() as isize;
            let gy = (gy0 as f64 + (gy1 - gy0) as f64 * t).round() as isize;
            mark_cell(grid, gx, gy, weight);
        }
    };

    for item in resolved_items {
        match item {
            ResolvedItem::Path { path, style } => {
                let cmds = path.cmds();
                if style.fill.is_some() {
                    let mut min_y = [isize::MAX; GW];
                    let mut max_y = [isize::MIN; GW];
                    let mut first: Option<Point2> = None;
                    let mut prev: Option<Point2> = None;
                    let flush_spans =
                        |grid: &mut [u16; GW * GH],
                         min_y: &mut [isize; GW],
                         max_y: &mut [isize; GW]| {
                            for gx in 0..GW {
                                if min_y[gx] <= max_y[gx] {
                                    let y0 = min_y[gx].max(0) as usize;
                                    let y1 = (max_y[gx].min(GH as isize - 1)) as usize;
                                    for gy in y0..=y1 {
                                        let idx = gy * GW + gx;
                                        grid[idx] = grid[idx].saturating_add(2);
                                    }
                                    min_y[gx] = isize::MAX;
                                    max_y[gx] = isize::MIN;
                                }
                            }
                        };
                    let record_edge =
                        |p0: Point2,
                         p1: Point2,
                         min_y: &mut [isize; GW],
                         max_y: &mut [isize; GW]| {
                            let gx0 = to_gx(p0.x);
                            let gy0 = to_gy(p0.y);
                            let gx1 = to_gx(p1.x);
                            let gy1 = to_gy(p1.y);
                            let steps = (gx1 - gx0).abs().max((gy1 - gy0).abs()).clamp(1, 128);
                            for s in 0..=steps {
                                let t = s as f64 / steps as f64;
                                let gx = (gx0 as f64 + (gx1 - gx0) as f64 * t).round() as isize;
                                let gy = (gy0 as f64 + (gy1 - gy0) as f64 * t).round() as isize;
                                if gx >= 0 && gx < GW as isize {
                                    let u = gx as usize;
                                    min_y[u] = min_y[u].min(gy);
                                    max_y[u] = max_y[u].max(gy);
                                }
                            }
                        };
                    for &cmd in cmds {
                        match cmd {
                            PathCmd::MoveTo(p) => {
                                flush_spans(&mut grid, &mut min_y, &mut max_y);
                                first = Some(p);
                                prev = Some(p);
                            }
                            PathCmd::LineTo(p) => {
                                if let Some(p0) = prev {
                                    record_edge(p0, p, &mut min_y, &mut max_y);
                                }
                                prev = Some(p);
                            }
                            PathCmd::Close => {
                                if let (Some(p0), Some(f)) = (prev, first) {
                                    record_edge(p0, f, &mut min_y, &mut max_y);
                                }
                                flush_spans(&mut grid, &mut min_y, &mut max_y);
                                first = None;
                                prev = None;
                            }
                            _ => {}
                        }
                    }
                    flush_spans(&mut grid, &mut min_y, &mut max_y);
                }
                if style.stroke.is_some() && cmds.len() >= 2 {
                    let step = if cmds.len() > 8192 {
                        (cmds.len() / 4096).max(1)
                    } else {
                        1
                    };
                    if step == 1 {
                        let mut prev: Option<Point2> = None;
                        for &cmd in cmds {
                            match cmd {
                                PathCmd::MoveTo(p) => prev = Some(p),
                                PathCmd::LineTo(p) => {
                                    if let Some(p0) = prev {
                                        mark_seg(&mut grid, p0, p, 1);
                                    }
                                    prev = Some(p);
                                }
                                PathCmd::Close => prev = None,
                                _ => {}
                            }
                        }
                    } else {
                        let mut i = 0;
                        while i < cmds.len() {
                            if let PathCmd::MoveTo(p) | PathCmd::LineTo(p) = cmds[i] {
                                mark_cell(&mut grid, to_gx(p.x), to_gy(p.y), 1);
                            }
                            i += step;
                        }
                    }
                }
            }
            ResolvedItem::Markers(batch) => {
                let n = batch.instances.len();
                let step = (n / 4096).max(1);
                let mut i = 0;
                while i < n {
                    let inst = &batch.instances[i];
                    mark_cell(&mut grid, to_gx(inst.x as f64), to_gy(inst.y as f64), 1);
                    i += step;
                }
            }
            ResolvedItem::Image { .. } => {
                // Skip uniform heatmap backgrounds so overlays/annotations break ties.
            }
        }
    }

    for ann in annotations {
        let b = text_session.layout_run(ann).bbox;
        if !b.is_valid() {
            continue;
        }
        let gx0 = to_gx(b.x0).max(0) as usize;
        let gy0 = to_gy(b.y0).max(0) as usize;
        let gx1 = to_gx(b.x1).min(GW as isize - 1).max(-1);
        let gy1 = to_gy(b.y1).min(GH as isize - 1).max(-1);
        if gx1 >= gx0 as isize && gy1 >= gy0 as isize {
            for gy in gy0..=(gy1 as usize) {
                for gx in gx0..=(gx1 as usize) {
                    let idx = gy * GW + gx;
                    grid[idx] = grid[idx].saturating_add(10);
                }
            }
        }
    }

    let mut best_loc = CANDIDATES[0];
    let mut best_score = u64::MAX;
    for &loc in &CANDIDATES {
        let (x0, y0) = legend_origin(loc, pb, box_w, box_h, margin);
        let gx0 = to_gx(x0).max(0) as usize;
        let gy0 = to_gy(y0).max(0) as usize;
        let gx1 = to_gx(x0 + box_w).min(GW as isize - 1).max(0) as usize;
        let gy1 = to_gy(y0 + box_h).min(GH as isize - 1).max(0) as usize;
        let mut score = 0u64;
        for gy in gy0..=gy1 {
            let row = gy * GW;
            for gx in gx0..=gx1 {
                score += grid[row + gx] as u64;
            }
        }
        if score < best_score {
            best_score = score;
            best_loc = loc;
            if score == 0 {
                break;
            }
        }
    }
    best_loc
}
