//! Two-pass dynamic layout calculation and plot item resolution.

use crate::axes::{Axes, CustomTicks};
use crate::color::Color;
use crate::data::{DataSeries, decimate_line, finite_segments};
use crate::geom::{Bbox, Path, Point2, ViewportTransform, clip_line_padding_px, clip_segment};
use crate::plot::{
    BarOrientation, BarPlot, FillBetweenPlot, ImageOrigin, ImagePlot, Interpolation, Line2D,
    PlotItem, RefLine, RefLineAxis, ScatterPlot,
};
use crate::render::{LineCap, LineJoin, MarkerBatch, MarkerInstance, PaintStyle, pt_to_px};
use crate::scale::{Scale, ScaleKind};
use crate::text::{HAlign, TextEngine, TextRun, TextSession, VAlign};
use crate::ticker::{FormattedTicks, Formatter, Locator, LogFormatter, LogLocator};
use crate::{Error, Result};

use super::colorbar::{build_colorbar, measure_colorbar_margins, resolve_colorbar_source};
use super::legend::{LegendContext, build_legend};
use super::{Figure, ResolvedAxes, ResolvedItem, ResolvedLayout, ResolvedTick, SubplotSlot};

struct AxesMargins {
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
    x_tick_offset: f64,
    max_x_tick_h: f64,
}

/// Performs two-pass dynamic layout calculation using actual `TextEngine` metrics.
pub fn compute_layout(figure: &Figure, text_engine: &TextEngine) -> Result<ResolvedLayout> {
    let width_px = figure.width_px();
    let height_px = figure.height_px();
    let dpi = figure.get_dpi();

    if !figure.width_in.is_finite()
        || !figure.height_in.is_finite()
        || !dpi.is_finite()
        || !width_px.is_finite()
        || !height_px.is_finite()
        || width_px <= 0.0
        || height_px <= 0.0
        || dpi <= 0.0
    {
        return Err(Error::InvalidFigureSize {
            width: figure.width_in,
            height: figure.height_in,
            dpi,
        });
    }

    // Validate all plot item and custom tick dimensions upfront so DimensionMismatch never panics.
    for (_, ax) in figure.subplots() {
        for item in ax.items() {
            validate_item_dims(item)?;
        }
        if let Some(ct) = ax.x_custom_ticks()
            && let Some(ref labels) = ct.labels
            && labels.len() != ct.positions.len()
        {
            return Err(Error::DimensionMismatch {
                x_len: ct.positions.len(),
                y_len: labels.len(),
            });
        }
        if let Some(ct) = ax.y_custom_ticks()
            && let Some(ref labels) = ct.labels
            && labels.len() != ct.positions.len()
        {
            return Err(Error::DimensionMismatch {
                x_len: ct.positions.len(),
                y_len: labels.len(),
            });
        }
    }

    let outer_pad_px = pt_to_px(10.0, dpi);
    let text_session = text_engine.session();

    let (suptitle_run, suptitle_reserve) = match figure.suptitle_text() {
        Some(s) if !s.is_empty() => {
            let st_px = pt_to_px(figure.suptitle_size_pt(), dpi);
            let h = text_session.measure_text(s, st_px).1;
            let run = TextRun::new(
                s,
                Point2::new(width_px * 0.5, outer_pad_px),
                st_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Top);
            (Some(run), h + pt_to_px(8.0, dpi))
        }
        _ => (None, 0.0),
    };

    if figure.subplots().is_empty() {
        return Ok(ResolvedLayout {
            width_px,
            height_px,
            dpi,
            facecolor: figure.get_facecolor(),
            suptitle: suptitle_run,
            axes: Vec::new(),
        });
    }

    let tick_len_px = pt_to_px(3.5, dpi);
    let tick_pad_px = pt_to_px(3.5, dpi);
    let label_pad_px = pt_to_px(5.0, dpi);
    let title_pad_px = pt_to_px(6.0, dpi);
    let offset_pad_px = pt_to_px(3.5, dpi);
    let spine_width_px = pt_to_px(0.8, dpi).max(0.75);
    let grid_width_px = pt_to_px(0.6, dpi).max(0.5);
    let inter_pad_px = pt_to_px(14.0, dpi);

    // Precompute autoscale limits (in data space, scale-aware + sticky zero for bars).
    let limits: Vec<((f64, f64), (f64, f64))> = figure
        .subplots()
        .iter()
        .map(|(_, ax)| resolve_axis_limits(ax))
        .collect();

    let grid_rows = figure
        .subplots()
        .iter()
        .map(|(s, _)| s.rows)
        .max()
        .unwrap_or(1)
        .max(1);
    let grid_cols = figure
        .subplots()
        .iter()
        .map(|(s, _)| s.cols)
        .max()
        .unwrap_or(1)
        .max(1);

    // Pass 1: Measure tick/offset/label/title/colorbar needs for every subplot.
    let mut margins_list = Vec::with_capacity(figure.subplots().len());
    for ((_, ax), &(xlim, ylim)) in figure.subplots().iter().zip(limits.iter()) {
        let tick_px = pt_to_px(ax.tick_size_pt, dpi);
        let label_px = pt_to_px(ax.label_size_pt, dpi);
        let title_px = pt_to_px(ax.title_size_pt, dpi);

        let x_fmt = match ax.x_custom_ticks() {
            Some(ct) => resolve_custom_ticks(ct, ax.x_scale(), xlim, &ax.x_formatter).1,
            None => {
                let x_ticks_raw = axis_ticks(ax.x_scale(), &ax.x_locator, xlim, None);
                format_axis_ticks(ax.x_scale(), &ax.x_formatter, &x_ticks_raw)
            }
        };
        let y_fmt = match ax.y_custom_ticks() {
            Some(ct) => resolve_custom_ticks(ct, ax.y_scale(), ylim, &ax.y_formatter).1,
            None => {
                let y_ticks_raw = axis_ticks(ax.y_scale(), &ax.y_locator, ylim, None);
                format_axis_ticks(ax.y_scale(), &ax.y_formatter, &y_ticks_raw)
            }
        };

        let max_y_tick_w = y_fmt
            .labels
            .iter()
            .map(|l| text_session.measure_text(l, tick_px).0)
            .fold(0.0_f64, f64::max);
        let max_y_tick_h = y_fmt
            .labels
            .iter()
            .map(|l| text_session.measure_text(l, tick_px).1)
            .fold(0.0_f64, f64::max);
        let max_x_tick_h = x_fmt
            .labels
            .iter()
            .map(|l| text_session.measure_text(l, tick_px).1)
            .fold(0.0_f64, f64::max);
        let max_x_tick_w = x_fmt
            .labels
            .iter()
            .map(|l| text_session.measure_text(l, tick_px).0)
            .fold(0.0_f64, f64::max);

        let y_off_h = y_fmt
            .offset_text
            .as_deref()
            .map(|s| text_session.measure_text(s, tick_px).1)
            .unwrap_or(0.0);
        let x_off_h = x_fmt
            .offset_text
            .as_deref()
            .map(|s| text_session.measure_text(s, tick_px).1)
            .unwrap_or(0.0);

        let ylabel_w = ax
            .ylabel()
            .map(|s| text_session.measure_text(s, label_px).1)
            .unwrap_or(0.0);
        let xlabel_h = ax
            .xlabel()
            .map(|s| text_session.measure_text(s, label_px).1)
            .unwrap_or(0.0);
        let title_h = ax
            .title()
            .map(|s| text_session.measure_text(s, title_px).1)
            .unwrap_or(0.0);

        let cb_info = measure_colorbar_margins(
            ax,
            dpi,
            tick_len_px,
            tick_pad_px,
            label_pad_px,
            &text_session,
        );

        let x_tick_offset = (tick_len_px + tick_pad_px)
            .max(max_y_tick_h * 0.5 + 4.0)
            .max(cb_info.max_tick_h * 0.5 + 4.0);

        let left = (tick_len_px
            + tick_pad_px
            + max_y_tick_w
            + if ylabel_w > 0.0 {
                label_pad_px + ylabel_w
            } else {
                0.0
            })
        .max(max_x_tick_w * 0.5 + 2.0);
        let right = (max_x_tick_w * 0.5 + 2.0)
            .max(pt_to_px(8.0, dpi))
            .max(cb_info.right_extra);

        let top_off = y_off_h.max(cb_info.top_offset_h);
        let top = (if top_off > 0.0 {
            offset_pad_px + top_off
        } else {
            0.0
        }) + if title_h > 0.0 {
            title_pad_px + title_h
        } else {
            0.0
        };

        let bottom = x_tick_offset
            + max_x_tick_h
            + if x_off_h > 0.0 {
                offset_pad_px + x_off_h
            } else {
                0.0
            }
            + if xlabel_h > 0.0 {
                label_pad_px + xlabel_h
            } else {
                0.0
            };

        margins_list.push(AxesMargins {
            left,
            right,
            top,
            bottom,
            x_tick_offset,
            max_x_tick_h,
        });
    }

    let normalize_slot = |slot: &SubplotSlot| -> (usize, usize, usize, usize) {
        let (r0, r1) = if grid_rows % slot.rows == 0 {
            let s = grid_rows / slot.rows;
            (slot.row_start * s, slot.row_end * s)
        } else {
            (
                slot.row_start.min(grid_rows - 1),
                slot.row_end.clamp(1, grid_rows),
            )
        };
        let (c0, c1) = if grid_cols % slot.cols == 0 {
            let s = grid_cols / slot.cols;
            (slot.col_start * s, slot.col_end * s)
        } else {
            (
                slot.col_start.min(grid_cols - 1),
                slot.col_end.clamp(1, grid_cols),
            )
        };
        (r0, r1.max(r0 + 1), c0, c1.max(c0 + 1))
    };

    let mut col_left = vec![0.0_f64; grid_cols];
    let mut col_right = vec![0.0_f64; grid_cols];
    let mut row_top = vec![0.0_f64; grid_rows];
    let mut row_bottom = vec![0.0_f64; grid_rows];

    for ((slot, _), m) in figure.subplots().iter().zip(margins_list.iter()) {
        let (r0, r1, c0, c1) = normalize_slot(slot);
        col_left[c0] = col_left[c0].max(m.left);
        col_right[c1 - 1] = col_right[c1 - 1].max(m.right);
        row_top[r0] = row_top[r0].max(m.top);
        row_bottom[r1 - 1] = row_bottom[r1 - 1].max(m.bottom);
    }

    let total_x_margins = outer_pad_px * 2.0
        + col_left.iter().sum::<f64>()
        + col_right.iter().sum::<f64>()
        + inter_pad_px * (grid_cols.saturating_sub(1) as f64);
    let total_y_margins = outer_pad_px * 2.0
        + suptitle_reserve
        + row_top.iter().sum::<f64>()
        + row_bottom.iter().sum::<f64>()
        + inter_pad_px * (grid_rows.saturating_sub(1) as f64);

    let plot_w = ((width_px - total_x_margins) / grid_cols as f64).max(20.0);
    let plot_h = ((height_px - total_y_margins) / grid_rows as f64).max(20.0);

    let mut col_x0 = vec![0.0_f64; grid_cols];
    let mut col_x1 = vec![0.0_f64; grid_cols];
    let mut cursor_x = outer_pad_px;
    for c in 0..grid_cols {
        cursor_x += col_left[c];
        col_x0[c] = cursor_x;
        col_x1[c] = cursor_x + plot_w;
        cursor_x += plot_w + col_right[c] + inter_pad_px;
    }

    let mut row_y0 = vec![0.0_f64; grid_rows];
    let mut row_y1 = vec![0.0_f64; grid_rows];
    let mut cursor_y = outer_pad_px + suptitle_reserve;
    for r in 0..grid_rows {
        cursor_y += row_top[r];
        row_y0[r] = cursor_y;
        row_y1[r] = cursor_y + plot_h;
        cursor_y += plot_h + row_bottom[r] + inter_pad_px;
    }

    let mut plot_bboxes = Vec::with_capacity(figure.subplots().len());
    for (slot, _) in figure.subplots() {
        let (r0, r1, c0, c1) = normalize_slot(slot);
        plot_bboxes.push(Bbox::from_extents(
            col_x0[c0],
            row_y0[r0],
            col_x1[c1 - 1],
            row_y1[r1 - 1],
        ));
    }

    // Pass 2: Build collision-free ticks, minor ticks, offset texts, titles/labels,
    // zorder-sorted resolved items, colorbar, and legend.
    let mut resolved_axes = Vec::with_capacity(figure.subplots().len());
    for (((_, ax), &(xlim, ylim)), (m, plot_bbox)) in figure
        .subplots()
        .iter()
        .zip(limits.iter())
        .zip(margins_list.iter().zip(plot_bboxes))
    {
        let x_scale = ax.x_scale();
        let y_scale = ax.y_scale();
        let scaled_xlim = (x_scale.forward(xlim.0), x_scale.forward(xlim.1));
        let scaled_ylim = (y_scale.forward(ylim.0), y_scale.forward(ylim.1));
        let vt = ViewportTransform::from_limits(scaled_xlim, scaled_ylim, plot_bbox, true)
            .ok_or_else(|| Error::Render("failed to build viewport transform".to_string()))?;

        let tick_px = pt_to_px(ax.tick_size_pt, dpi);
        let label_px = pt_to_px(ax.label_size_pt, dpi);
        let title_px = pt_to_px(ax.title_size_pt, dpi);
        let legend_px = pt_to_px(ax.legend_size_pt, dpi);

        let (x_vals, x_fmt) =
            choose_non_overlapping_x_ticks(ax, xlim, &vt, tick_px, m.x_tick_offset, &text_session);
        let x_ticks: Vec<ResolvedTick> = x_vals
            .into_iter()
            .zip(x_fmt.labels)
            .filter_map(|(v, text)| {
                let sv = x_scale.forward(v);
                if !sv.is_finite() {
                    return None;
                }
                let pos_px = vt.data_to_display(Point2::new(sv, scaled_ylim.0)).x;
                let label = TextRun::new(
                    text,
                    Point2::new(pos_px, plot_bbox.y1 + m.x_tick_offset),
                    tick_px,
                    Color::BLACK,
                )
                .h_align(HAlign::Center)
                .v_align(VAlign::Top);
                Some(ResolvedTick {
                    value: v,
                    pos_px,
                    label,
                })
            })
            .collect();

        let (y_vals, y_fmt) = choose_non_overlapping_y_ticks(
            ax,
            ylim,
            &vt,
            tick_px,
            tick_len_px + tick_pad_px,
            &text_session,
        );
        let y_ticks: Vec<ResolvedTick> = y_vals
            .into_iter()
            .zip(y_fmt.labels)
            .filter_map(|(v, text)| {
                let sv = y_scale.forward(v);
                if !sv.is_finite() {
                    return None;
                }
                let pos_px = vt.data_to_display(Point2::new(scaled_xlim.0, sv)).y;
                let label = TextRun::new(
                    text,
                    Point2::new(plot_bbox.x0 - (tick_len_px + tick_pad_px), pos_px),
                    tick_px,
                    Color::BLACK,
                )
                .h_align(HAlign::Right)
                .v_align(VAlign::Center);
                Some(ResolvedTick {
                    value: v,
                    pos_px,
                    label,
                })
            })
            .collect();

        let x_minor_ticks = match x_scale {
            ScaleKind::Log { base } if ax.x_custom_ticks().is_none() => LogLocator::new(base)
                .minor_tick_values(xlim.0, xlim.1)
                .into_iter()
                .filter_map(|v| {
                    let sv = x_scale.forward(v);
                    sv.is_finite()
                        .then(|| vt.data_to_display(Point2::new(sv, scaled_ylim.0)).x)
                })
                .collect(),
            _ => Vec::new(),
        };
        let y_minor_ticks = match y_scale {
            ScaleKind::Log { base } if ax.y_custom_ticks().is_none() => LogLocator::new(base)
                .minor_tick_values(ylim.0, ylim.1)
                .into_iter()
                .filter_map(|v| {
                    let sv = y_scale.forward(v);
                    sv.is_finite()
                        .then(|| vt.data_to_display(Point2::new(scaled_xlim.0, sv)).y)
                })
                .collect(),
            _ => Vec::new(),
        };

        let final_x_tick_h = x_ticks
            .iter()
            .map(|t| text_session.layout_run(&t.label).bbox.height())
            .fold(m.max_x_tick_h, f64::max);
        let x_tick_bottom = plot_bbox.y1 + m.x_tick_offset + final_x_tick_h;

        let y_offset_text = y_fmt.offset_text.map(|s| {
            TextRun::new(
                s,
                Point2::new(plot_bbox.x0, plot_bbox.y0 - offset_pad_px),
                tick_px,
                Color::BLACK,
            )
            .h_align(HAlign::Left)
            .v_align(VAlign::Bottom)
        });
        let x_offset_text = x_fmt.offset_text.map(|s| {
            TextRun::new(
                s,
                Point2::new(plot_bbox.x1, x_tick_bottom + offset_pad_px),
                tick_px,
                Color::BLACK,
            )
            .h_align(HAlign::Right)
            .v_align(VAlign::Top)
        });

        let title = ax.title().map(|s| {
            let mut y = plot_bbox.y0 - title_pad_px;
            let candidate = TextRun::new(
                s,
                Point2::new(plot_bbox.center().x, y),
                title_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Bottom);
            if let Some(ref yo) = y_offset_text {
                let yo_box = text_session.layout_run(yo).bbox;
                let t_box = text_session.layout_run(&candidate).bbox;
                if t_box.intersects(yo_box.expand(3.0, 3.0)) {
                    y = yo_box.y0 - title_pad_px;
                }
            }
            TextRun::new(
                s,
                Point2::new(plot_bbox.center().x, y),
                title_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Bottom)
        });

        let xlabel = ax.xlabel().map(|s| {
            let mut y = x_tick_bottom + label_pad_px;
            let candidate = TextRun::new(
                s,
                Point2::new(plot_bbox.center().x, y),
                label_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Top);
            if let Some(ref xo) = x_offset_text {
                let xo_box = text_session.layout_run(xo).bbox;
                let xl_box = text_session.layout_run(&candidate).bbox;
                if xl_box.intersects(xo_box.expand(3.0, 3.0)) {
                    y = xo_box.y1 + label_pad_px;
                }
            }
            TextRun::new(
                s,
                Point2::new(plot_bbox.center().x, y),
                label_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Top)
        });

        let max_y_tick_w = y_ticks
            .iter()
            .map(|t| text_session.layout_run(&t.label).bbox.width())
            .fold(0.0_f64, f64::max);
        let ylabel = ax.ylabel().map(|s| {
            let x = plot_bbox.x0 - (tick_len_px + tick_pad_px + max_y_tick_w + label_pad_px);
            TextRun::new(
                s,
                Point2::new(x, plot_bbox.center().y),
                label_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Bottom)
            .rotation_deg(90.0)
        });

        // Sort plot items stably by zorder before resolving into display primitives.
        let mut order: Vec<usize> = (0..ax.items().len()).collect();
        order.sort_by(|&a, &b| ax.items()[a].zorder().total_cmp(&ax.items()[b].zorder()));

        let decimate_threshold = (plot_bbox.width().ceil() as usize).saturating_mul(4);
        let mut resolved_items = Vec::with_capacity(ax.items().len());
        for i in order {
            match &ax.items()[i] {
                PlotItem::Line(line) => {
                    resolved_items.push(resolve_line(
                        line,
                        x_scale,
                        y_scale,
                        &vt,
                        dpi,
                        decimate_threshold,
                    )?);
                }
                PlotItem::Scatter(scatter) => {
                    resolved_items.push(resolve_scatter(scatter, x_scale, y_scale, &vt, dpi));
                }
                PlotItem::Bar(bar) => {
                    resolved_items.push(resolve_bar(bar, x_scale, y_scale, xlim, ylim, &vt, dpi));
                }
                PlotItem::FillBetween(fb) => {
                    resolved_items.push(resolve_fill_between(fb, x_scale, y_scale, &vt, dpi));
                }
                PlotItem::Image(img) => {
                    resolved_items.push(resolve_image(img, x_scale, y_scale, &vt));
                }
                PlotItem::RefLine(rl) => {
                    if let Some(item) = resolve_ref_line(rl, x_scale, y_scale, &vt, dpi) {
                        resolved_items.push(item);
                    }
                }
            }
        }

        let annotations = resolve_annotations(ax, x_scale, y_scale, &vt, dpi);

        let colorbar = resolve_colorbar_source(ax).map(|(cmap, norm, spec)| {
            build_colorbar(
                cmap,
                norm,
                spec,
                ax,
                plot_bbox,
                dpi,
                tick_len_px,
                tick_pad_px,
                label_pad_px,
                offset_pad_px,
                spine_width_px,
                &text_session,
            )
        });

        let legend = if ax.has_legend() {
            build_legend(
                ax.items(),
                &LegendContext {
                    loc: ax.get_legend_loc(),
                    plot_bbox,
                    dpi,
                    font_size_px: legend_px,
                    resolved_items: &resolved_items,
                    annotations: &annotations,
                },
                &text_session,
            )
        } else {
            None
        };

        resolved_axes.push(ResolvedAxes {
            plot_bbox,
            viewport: vt,
            data_xlim: xlim,
            data_ylim: ylim,
            x_scale,
            y_scale,
            facecolor: ax.facecolor(),
            show_grid: ax.has_grid(),
            tick_len_px,
            spine_width_px,
            grid_width_px,
            x_ticks,
            y_ticks,
            x_minor_ticks,
            y_minor_ticks,
            x_offset_text,
            y_offset_text,
            title,
            xlabel,
            ylabel,
            items: resolved_items,
            annotations,
            colorbar,
            legend,
        });
    }

    Ok(ResolvedLayout {
        width_px,
        height_px,
        dpi,
        facecolor: figure.get_facecolor(),
        suptitle: suptitle_run,
        axes: resolved_axes,
    })
}

fn validate_item_dims(item: &PlotItem) -> Result<()> {
    match item {
        PlotItem::Line(l) => {
            if l.x.len() != l.y.len() {
                return Err(Error::DimensionMismatch {
                    x_len: l.x.len(),
                    y_len: l.y.len(),
                });
            }
        }
        PlotItem::Scatter(s) => {
            if s.x.len() != s.y.len() {
                return Err(Error::DimensionMismatch {
                    x_len: s.x.len(),
                    y_len: s.y.len(),
                });
            }
            if let Some(ref sz) = s.sizes
                && sz.len() != s.x.len()
            {
                return Err(Error::DimensionMismatch {
                    x_len: s.x.len(),
                    y_len: sz.len(),
                });
            }
            if let Some(ref vals) = s.values
                && vals.len() != s.x.len()
            {
                return Err(Error::DimensionMismatch {
                    x_len: s.x.len(),
                    y_len: vals.len(),
                });
            }
        }
        PlotItem::Bar(b) => {
            if b.positions.len() != b.extents.len() {
                return Err(Error::DimensionMismatch {
                    x_len: b.positions.len(),
                    y_len: b.extents.len(),
                });
            }
            if let Some(ref base) = b.base
                && base.len() != b.positions.len()
            {
                return Err(Error::DimensionMismatch {
                    x_len: b.positions.len(),
                    y_len: base.len(),
                });
            }
        }
        PlotItem::FillBetween(f) => {
            if f.x.len() != f.y1.len() {
                return Err(Error::DimensionMismatch {
                    x_len: f.x.len(),
                    y_len: f.y1.len(),
                });
            }
            if f.x.len() != f.y2.len() {
                return Err(Error::DimensionMismatch {
                    x_len: f.x.len(),
                    y_len: f.y2.len(),
                });
            }
        }
        PlotItem::Image(img) => {
            let expected = img.rows.saturating_mul(img.cols);
            if img.rows == 0 || img.cols == 0 || img.data.len() != expected {
                return Err(Error::DimensionMismatch {
                    x_len: img.data.len(),
                    y_len: if img.rows == 0 || img.cols == 0 {
                        0
                    } else {
                        expected
                    },
                });
            }
        }
        PlotItem::RefLine(_) => {}
    }
    Ok(())
}

fn resolve_axis_limits(ax: &Axes) -> ((f64, f64), (f64, f64)) {
    let x_scale = ax.x_scale();
    let y_scale = ax.y_scale();

    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;

    let mut x_sticky_zero_low = false;
    let mut x_sticky_zero_high = false;
    let mut y_sticky_zero_low = false;
    let mut y_sticky_zero_high = false;
    let mut x_log_bar_from_zero = false;
    let mut y_log_bar_from_zero = false;
    let mut x_tight = false;
    let mut y_tight = false;
    let mut invert_y_default = false;

    for item in ax.items() {
        match item {
            PlotItem::Line(l) => {
                include_series_bounds(&l.x, x_scale, &mut x_lo, &mut x_hi);
                include_series_bounds(&l.y, y_scale, &mut y_lo, &mut y_hi);
            }
            PlotItem::Scatter(s) => {
                include_series_bounds(&s.x, x_scale, &mut x_lo, &mut x_hi);
                include_series_bounds(&s.y, y_scale, &mut y_lo, &mut y_hi);
            }
            PlotItem::FillBetween(f) => {
                include_series_bounds(&f.x, x_scale, &mut x_lo, &mut x_hi);
                include_series_bounds(&f.y1, y_scale, &mut y_lo, &mut y_hi);
                include_series_bounds(&f.y2, y_scale, &mut y_lo, &mut y_hi);
            }
            PlotItem::Bar(b) => {
                let half_t = b.thickness.abs() * 0.5;
                let ps = b.positions.as_slice();
                let es = b.extents.as_slice();
                let bs = b.base.as_ref().map(|s| s.as_slice());
                for i in 0..ps.len() {
                    let p = ps[i];
                    let e = es[i];
                    let base = bs.map_or(b.base_scalar, |s| s[i]);
                    if !p.is_finite() || !e.is_finite() || !base.is_finite() {
                        continue;
                    }
                    let end = base + e;
                    match b.orientation {
                        BarOrientation::Vertical => {
                            include_val(p - half_t, x_scale, &mut x_lo, &mut x_hi);
                            include_val(p + half_t, x_scale, &mut x_lo, &mut x_hi);
                            if x_scale.is_log() && p > 0.0 && p - half_t <= 0.0 {
                                include_val(p * 0.5, x_scale, &mut x_lo, &mut x_hi);
                            }
                            include_val(base, y_scale, &mut y_lo, &mut y_hi);
                            include_val(end, y_scale, &mut y_lo, &mut y_hi);
                            if base == 0.0 && e >= 0.0 {
                                y_sticky_zero_low = true;
                            }
                            if base == 0.0 && e <= 0.0 {
                                y_sticky_zero_high = true;
                            }
                            if y_scale.is_log() && base <= 0.0 && end > 0.0 {
                                y_log_bar_from_zero = true;
                            }
                        }
                        BarOrientation::Horizontal => {
                            include_val(p - half_t, y_scale, &mut y_lo, &mut y_hi);
                            include_val(p + half_t, y_scale, &mut y_lo, &mut y_hi);
                            if y_scale.is_log() && p > 0.0 && p - half_t <= 0.0 {
                                include_val(p * 0.5, y_scale, &mut y_lo, &mut y_hi);
                            }
                            include_val(base, x_scale, &mut x_lo, &mut x_hi);
                            include_val(end, x_scale, &mut x_lo, &mut x_hi);
                            if base == 0.0 && e >= 0.0 {
                                x_sticky_zero_low = true;
                            }
                            if base == 0.0 && e <= 0.0 {
                                x_sticky_zero_high = true;
                            }
                            if x_scale.is_log() && base <= 0.0 && end > 0.0 {
                                x_log_bar_from_zero = true;
                            }
                        }
                    }
                }
            }
            PlotItem::Image(img) => {
                if let Some((ex0, ex1, ey0, ey1)) = img.extent {
                    include_val(ex0, x_scale, &mut x_lo, &mut x_hi);
                    include_val(ex1, x_scale, &mut x_lo, &mut x_hi);
                    include_val(ey0, y_scale, &mut y_lo, &mut y_hi);
                    include_val(ey1, y_scale, &mut y_lo, &mut y_hi);
                } else {
                    include_val(-0.5, x_scale, &mut x_lo, &mut x_hi);
                    include_val(img.cols as f64 - 0.5, x_scale, &mut x_lo, &mut x_hi);
                    include_val(-0.5, y_scale, &mut y_lo, &mut y_hi);
                    include_val(img.rows as f64 - 0.5, y_scale, &mut y_lo, &mut y_hi);
                    if img.origin == ImageOrigin::Upper {
                        invert_y_default = true;
                    }
                }
                x_tight = true;
                y_tight = true;
            }
            PlotItem::RefLine(rl) => match rl.axis {
                RefLineAxis::Horizontal => include_val(rl.value, y_scale, &mut y_lo, &mut y_hi),
                RefLineAxis::Vertical => include_val(rl.value, x_scale, &mut x_lo, &mut x_hi),
            },
        }
    }

    let auto_x = pad_auto_bounds(
        x_lo,
        x_hi,
        x_scale,
        x_sticky_zero_low,
        x_sticky_zero_high,
        x_log_bar_from_zero,
        x_tight,
    );
    let mut auto_y = pad_auto_bounds(
        y_lo,
        y_hi,
        y_scale,
        y_sticky_zero_low,
        y_sticky_zero_high,
        y_log_bar_from_zero,
        y_tight,
    );
    if ax.ylim().is_none() && invert_y_default && !y_scale.is_log() {
        auto_y = (auto_y.1, auto_y.0);
    }

    let xlim = resolve_explicit_limit(ax.xlim(), x_scale, auto_x);
    let ylim = resolve_explicit_limit(ax.ylim(), y_scale, auto_y);
    (xlim, ylim)
}

#[inline]
fn include_val(v: f64, scale: ScaleKind, lo: &mut f64, hi: &mut f64) {
    if v.is_finite() && (!scale.is_log() || v > 0.0) {
        *lo = lo.min(v);
        *hi = hi.max(v);
    }
}

fn include_series_bounds(s: &DataSeries, scale: ScaleKind, lo: &mut f64, hi: &mut f64) {
    if !scale.is_log() {
        if let Some((a, b)) = s.stats().finite_bounds {
            *lo = lo.min(a);
            *hi = hi.max(b);
        }
        return;
    }
    // For log scale, only strictly positive finite values contribute.
    for &v in s.as_slice() {
        if v.is_finite() && v > 0.0 {
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    }
}

fn resolve_explicit_limit(
    explicit: Option<(f64, f64)>,
    scale: ScaleKind,
    auto: (f64, f64),
) -> (f64, f64) {
    let Some((a, b)) = explicit else {
        return auto;
    };
    if !a.is_finite() || !b.is_finite() {
        return auto;
    }
    if scale.is_log() && (a <= 0.0 || b <= 0.0) {
        return auto;
    }
    if a == b {
        return pad_auto_bounds(a, b, scale, false, false, false, false);
    }
    (a, b)
}

fn pad_auto_bounds(
    lo: f64,
    hi: f64,
    scale: ScaleKind,
    sticky_zero_low: bool,
    sticky_zero_high: bool,
    log_bar_from_zero: bool,
    tight: bool,
) -> (f64, f64) {
    if scale.is_log() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi || hi <= 0.0 {
            return (0.1, 10.0);
        }
        let l0 = scale.forward(lo);
        let l1 = scale.forward(hi);
        if !l0.is_finite() || !l1.is_finite() {
            return (0.1, 10.0);
        }
        if l0 == l1 {
            return (scale.inverse(l0 - 0.5), scale.inverse(l1 + 0.5));
        }
        let pad = if tight { 0.0 } else { (l1 - l0) * 0.05 };
        let l0_out = if log_bar_from_zero {
            (l0 - pad).min(l0 - 0.3)
        } else {
            l0 - pad
        };
        return (scale.inverse(l0_out), scale.inverse(l1 + pad));
    }

    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return (0.0, 1.0);
    }
    if lo == hi {
        return pad_zero_span(lo);
    }
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return (0.0, 1.0);
    }
    let pad = if tight { 0.0 } else { span * 0.05 };
    let out_lo = if sticky_zero_low && lo >= 0.0 {
        0.0
    } else {
        lo - pad
    };
    let out_hi = if sticky_zero_high && hi <= 0.0 {
        0.0
    } else {
        hi + pad
    };
    (out_lo, out_hi)
}

fn pad_zero_span(v: f64) -> (f64, f64) {
    let delta = if v == 0.0 {
        0.05
    } else {
        (v.abs() * 0.05).max(1e-6)
    };
    (v - delta, v + delta)
}

pub(super) fn axis_ticks(
    scale: ScaleKind,
    linear_loc: &dyn Locator,
    lim: (f64, f64),
    numticks_override: Option<usize>,
) -> Vec<f64> {
    let (lo, hi) = if lim.0 <= lim.1 {
        (lim.0, lim.1)
    } else {
        (lim.1, lim.0)
    };
    let mut vals: Vec<f64> = match scale {
        ScaleKind::Linear => linear_loc
            .tick_values(lo, hi)
            .into_iter()
            .filter(|v| {
                let tol = (hi - lo).abs() * 1e-9;
                v.is_finite() && *v >= lo - tol && *v <= hi + tol
            })
            .collect(),
        ScaleKind::Log { base } => {
            let mut loc = LogLocator::new(base);
            if let Some(nt) = numticks_override {
                loc = loc.with_numticks(nt);
            }
            loc.tick_values(lo, hi)
        }
    };
    if vals.is_empty() && lo.is_finite() && hi.is_finite() {
        vals.push(lo);
        if hi != lo {
            vals.push(hi);
        }
    }
    vals
}

pub(super) fn format_axis_ticks(
    scale: ScaleKind,
    linear_fmt: &dyn Formatter,
    ticks: &[f64],
) -> FormattedTicks {
    match scale {
        ScaleKind::Linear => linear_fmt.format_ticks(ticks),
        ScaleKind::Log { base } => LogFormatter::new(base).format_ticks(ticks),
    }
}

fn resolve_custom_ticks(
    ct: &CustomTicks,
    scale: ScaleKind,
    lim: (f64, f64),
    linear_fmt: &dyn Formatter,
) -> (Vec<f64>, FormattedTicks) {
    let (lo, hi) = if lim.0 <= lim.1 {
        (lim.0, lim.1)
    } else {
        (lim.1, lim.0)
    };
    let tol = (hi - lo).abs() * 1e-9;
    let mut vals = Vec::with_capacity(ct.positions.len());
    let mut custom_labels = ct
        .labels
        .as_ref()
        .map(|_| Vec::with_capacity(ct.positions.len()));
    for (idx, &p) in ct.positions.iter().enumerate() {
        if p.is_finite() && scale.forward(p).is_finite() && p >= lo - tol && p <= hi + tol {
            vals.push(p);
            if let (Some(out), Some(src)) = (custom_labels.as_mut(), ct.labels.as_ref()) {
                out.push(src[idx].clone());
            }
        }
    }
    let fmt = match custom_labels {
        Some(labels) => FormattedTicks {
            labels,
            offset_text: None,
        },
        None => format_axis_ticks(scale, linear_fmt, &vals),
    };
    (vals, fmt)
}

fn choose_non_overlapping_x_ticks(
    ax: &Axes,
    xlim: (f64, f64),
    vt: &ViewportTransform,
    tick_px: f64,
    x_tick_offset: f64,
    text_session: &TextSession<'_>,
) -> (Vec<f64>, FormattedTicks) {
    if let Some(ct) = ax.x_custom_ticks() {
        return resolve_custom_ticks(ct, ax.x_scale(), xlim, &ax.x_formatter);
    }
    let scale = ax.x_scale();
    let start_bins = ax.x_locator.nbins.max(2);
    for nbins in (2..=start_bins).rev() {
        let loc = ax.x_locator.clone().with_nbins(nbins);
        let vals = axis_ticks(scale, &loc, xlim, Some(nbins));
        let fmt = format_axis_ticks(scale, &ax.x_formatter, &vals);
        let mut prev_box: Option<Bbox> = None;
        let mut overlaps = false;
        for (&v, label) in vals.iter().zip(fmt.labels.iter()) {
            let sv = scale.forward(v);
            if !sv.is_finite() {
                continue;
            }
            let px = vt.data_to_display(Point2::new(sv, vt.y_lim.0)).x;
            let run = TextRun::new(
                label.as_str(),
                Point2::new(px, vt.display_bbox.y1 + x_tick_offset),
                tick_px,
                Color::BLACK,
            )
            .h_align(HAlign::Center)
            .v_align(VAlign::Top);
            let b = text_session.layout_run(&run).bbox.expand(3.0, 0.0);
            if let Some(pb) = prev_box
                && pb.intersects(b)
            {
                overlaps = true;
                break;
            }
            prev_box = Some(b);
        }
        if !overlaps || nbins == 2 {
            return (vals, fmt);
        }
    }
    unreachable!()
}

fn choose_non_overlapping_y_ticks(
    ax: &Axes,
    ylim: (f64, f64),
    vt: &ViewportTransform,
    tick_px: f64,
    y_tick_offset: f64,
    text_session: &TextSession<'_>,
) -> (Vec<f64>, FormattedTicks) {
    if let Some(ct) = ax.y_custom_ticks() {
        return resolve_custom_ticks(ct, ax.y_scale(), ylim, &ax.y_formatter);
    }
    let scale = ax.y_scale();
    let start_bins = ax.y_locator.nbins.max(2);
    for nbins in (2..=start_bins).rev() {
        let loc = ax.y_locator.clone().with_nbins(nbins);
        let vals = axis_ticks(scale, &loc, ylim, Some(nbins));
        let fmt = format_axis_ticks(scale, &ax.y_formatter, &vals);
        let mut boxes: Vec<Bbox> = vals
            .iter()
            .zip(fmt.labels.iter())
            .filter_map(|(&v, label)| {
                let sv = scale.forward(v);
                if !sv.is_finite() {
                    return None;
                }
                let py = vt.data_to_display(Point2::new(vt.x_lim.0, sv)).y;
                let run = TextRun::new(
                    label.as_str(),
                    Point2::new(vt.display_bbox.x0 - y_tick_offset, py),
                    tick_px,
                    Color::BLACK,
                )
                .h_align(HAlign::Right)
                .v_align(VAlign::Center);
                Some(text_session.layout_run(&run).bbox.expand(0.0, 2.0))
            })
            .collect();
        boxes.sort_by(|a, b| a.y0.total_cmp(&b.y0));
        let overlaps = boxes.windows(2).any(|w| w[0].intersects(w[1]));
        if !overlaps || nbins == 2 {
            return (vals, fmt);
        }
    }
    unreachable!()
}

fn resolve_line(
    line: &Line2D,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
    dpi: f64,
    decimate_threshold: usize,
) -> Result<ResolvedItem> {
    let stroke_width_px = pt_to_px(line.linewidth_pt, dpi).max(0.0);
    let pad_px = clip_line_padding_px(stroke_width_px);
    let clip_bounds = vt.padded_data_bbox(pad_px);

    let (sx_owned, sy_owned);
    let (xs_ref, ys_ref) = if !x_scale.is_log() && !y_scale.is_log() {
        (&line.x, &line.y)
    } else {
        sx_owned = DataSeries::from_vec(
            line.x
                .as_slice()
                .iter()
                .map(|&v| x_scale.forward(v))
                .collect(),
        );
        sy_owned = DataSeries::from_vec(
            line.y
                .as_slice()
                .iter()
                .map(|&v| y_scale.forward(v))
                .collect(),
        );
        (&sx_owned, &sy_owned)
    };

    let mut path = Path::new();
    if xs_ref.len() > decimate_threshold {
        let segments = decimate_line(xs_ref, ys_ref, vt, pad_px)?;
        for seg in segments {
            clip_and_append_display_path(&seg, clip_bounds, vt, &mut path);
        }
    } else {
        let xs = xs_ref.as_slice();
        let ys = ys_ref.as_slice();
        let mut seg_buf = Vec::new();
        for range in finite_segments(xs, ys) {
            if range.len() < 2 {
                continue;
            }
            seg_buf.clear();
            seg_buf.reserve(range.len());
            for i in range {
                seg_buf.push(Point2::new(xs[i], ys[i]));
            }
            clip_and_append_display_path(&seg_buf, clip_bounds, vt, &mut path);
        }
    }

    let dash_px = line
        .linestyle
        .dash_pt()
        .map(|pts| pts.iter().map(|&d| pt_to_px(d, dpi)).collect());

    let mut style = PaintStyle::stroke(line.color, stroke_width_px)
        .with_join(LineJoin::Bevel)
        .with_cap(LineCap::Butt)
        .with_pixel_snap(false);
    if let Some(d) = dash_px {
        style = style.with_dash(d);
    }

    Ok(ResolvedItem::Path { path, style })
}

fn resolve_scatter(
    scatter: &ScatterPlot,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
    dpi: f64,
) -> ResolvedItem {
    let xs = scatter.x.as_slice();
    let ys = scatter.y.as_slice();
    let n = xs.len().min(ys.len());
    let norm = scatter
        .values
        .as_ref()
        .map(|v| scatter.norm.resolve(v.as_slice()));
    let vals = scatter.values.as_ref().map(|v| v.as_slice());
    let sizes = scatter.sizes.as_ref().map(|s| s.as_slice());

    let stroke_w = pt_to_px(scatter.edgewidth_pt, dpi).max(0.0) as f32;
    let stroke = scatter
        .edgecolor
        .map(|c| c.with_alpha((c.opacity() * scatter.alpha as f64) as f32));
    let base_fill = scatter
        .color
        .with_alpha((scatter.color.opacity() * scatter.alpha as f64) as f32);
    let uniform_radius = (pt_to_px(scatter.size_pt2.max(0.0).sqrt(), dpi) * 0.5) as f32;

    let pb = vt.display_bbox;
    let mut instances = Vec::with_capacity(n);

    for i in 0..n {
        let sx = x_scale.forward(xs[i]);
        let sy = y_scale.forward(ys[i]);
        if !sx.is_finite() || !sy.is_finite() {
            continue;
        }
        let dp = vt.data_to_display(Point2::new(sx, sy));
        if !dp.is_finite() {
            continue;
        }
        let radius_px = match sizes {
            Some(sz) => {
                let area = sz[i];
                if !area.is_finite() || area <= 0.0 {
                    continue;
                }
                (pt_to_px(area.sqrt(), dpi) * 0.5) as f32
            }
            None => uniform_radius,
        };
        let pad = radius_px as f64 + stroke_w as f64 + 2.0;
        if dp.x < pb.x0 - pad || dp.x > pb.x1 + pad || dp.y < pb.y0 - pad || dp.y > pb.y1 + pad {
            continue;
        }

        let fill = match (norm, vals) {
            (Some(rn), Some(vs)) => {
                let t = rn.apply(vs[i]);
                if !t.is_finite() {
                    continue;
                }
                scatter.colormap.sample(t).with_alpha(scatter.alpha)
            }
            _ => base_fill,
        };

        instances.push(MarkerInstance {
            x: dp.x as f32,
            y: dp.y as f32,
            radius_px,
            fill,
            stroke,
            stroke_width_px: stroke_w,
        });
    }

    ResolvedItem::Markers(MarkerBatch {
        marker: scatter.marker,
        instances,
        rasterized: scatter.rasterized,
    })
}

fn resolve_bar(
    bar: &BarPlot,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    xlim: (f64, f64),
    ylim: (f64, f64),
    vt: &ViewportTransform,
    dpi: f64,
) -> ResolvedItem {
    let ps = bar.positions.as_slice();
    let es = bar.extents.as_slice();
    let bs = bar.base.as_ref().map(|s| s.as_slice());
    let half_t = bar.thickness.abs() * 0.5;
    let x_floor = xlim.0.min(xlim.1);
    let y_floor = ylim.0.min(ylim.1);

    let mut path = Path::with_capacity(ps.len() * 5);
    for i in 0..ps.len().min(es.len()) {
        let p = ps[i];
        let e = es[i];
        let base = bs.map_or(bar.base_scalar, |s| s[i]);
        if !p.is_finite() || !e.is_finite() || !base.is_finite() {
            continue;
        }
        let (x0, x1, y0, y1) = match bar.orientation {
            BarOrientation::Vertical => {
                let mut c0 = p - half_t;
                let c1 = p + half_t;
                if x_scale.is_log() && p > 0.0 && c0 <= 0.0 {
                    c0 = (p * 0.5).max(x_floor);
                }
                let end = base + e;
                let mut b0 = base;
                let mut b1 = end;
                if y_scale.is_log() {
                    if end <= y_floor && base <= y_floor {
                        continue;
                    }
                    b0 = b0.max(y_floor);
                    b1 = b1.max(y_floor);
                    if (b1 - b0).abs() == 0.0 {
                        continue;
                    }
                }
                (c0, c1, b0, b1)
            }
            BarOrientation::Horizontal => {
                let mut c0 = p - half_t;
                let c1 = p + half_t;
                if y_scale.is_log() && p > 0.0 && c0 <= 0.0 {
                    c0 = (p * 0.5).max(y_floor);
                }
                let end = base + e;
                let mut b0 = base;
                let mut b1 = end;
                if x_scale.is_log() {
                    if end <= x_floor && base <= x_floor {
                        continue;
                    }
                    b0 = b0.max(x_floor);
                    b1 = b1.max(x_floor);
                    if (b1 - b0).abs() == 0.0 {
                        continue;
                    }
                }
                (b0, b1, c0, c1)
            }
        };

        let sx0 = x_scale.forward(x0);
        let sx1 = x_scale.forward(x1);
        let sy0 = y_scale.forward(y0);
        let sy1 = y_scale.forward(y1);
        if !sx0.is_finite() || !sx1.is_finite() || !sy0.is_finite() || !sy1.is_finite() {
            continue;
        }

        let d0 = vt.data_to_display(Point2::new(sx0, sy0));
        let d1 = vt.data_to_display(Point2::new(sx1, sy1));
        let rect = Bbox::from_extents(d0.x, d0.y, d1.x, d1.y);
        if rect.is_valid() && rect.width() > 0.0 && rect.height() > 0.0 {
            path.move_to(Point2::new(rect.x0, rect.y0));
            path.line_to(Point2::new(rect.x1, rect.y0));
            path.line_to(Point2::new(rect.x1, rect.y1));
            path.line_to(Point2::new(rect.x0, rect.y1));
            path.close();
        }
    }

    let fill_color = bar
        .color
        .with_alpha((bar.color.opacity() * bar.alpha as f64) as f32);
    let mut style = PaintStyle::fill(fill_color).with_pixel_snap(true);
    if let Some(ec) = bar.edgecolor {
        style = style
            .with_stroke(ec, pt_to_px(bar.edgewidth_pt, dpi).max(0.5))
            .with_join(LineJoin::Miter);
    }

    ResolvedItem::Path { path, style }
}

fn resolve_fill_between(
    fb: &FillBetweenPlot,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
    dpi: f64,
) -> ResolvedItem {
    let xs = fb.x.as_slice();
    let y1s = fb.y1.as_slice();
    let y2s = fb.y2.as_slice();
    let n = xs.len().min(y1s.len()).min(y2s.len());

    let pb = vt.display_bbox;
    let clamp_box = pb.expand(pb.width() * 2.0, pb.height() * 2.0);
    let clamp_pt = |p: Point2| {
        Point2::new(
            p.x.clamp(clamp_box.x0, clamp_box.x1),
            p.y.clamp(clamp_box.y0, clamp_box.y1),
        )
    };

    let mut path = Path::new();
    let mut idx = 0usize;
    while idx < n {
        // Find start of maximal contiguous finite (sx, sy1, sy2) run.
        while idx < n
            && !(x_scale.forward(xs[idx]).is_finite()
                && y_scale.forward(y1s[idx]).is_finite()
                && y_scale.forward(y2s[idx]).is_finite())
        {
            idx += 1;
        }
        let start = idx;
        while idx < n
            && x_scale.forward(xs[idx]).is_finite()
            && y_scale.forward(y1s[idx]).is_finite()
            && y_scale.forward(y2s[idx]).is_finite()
        {
            idx += 1;
        }
        let end = idx;
        if end - start < 2 {
            continue;
        }

        for i in start..end {
            let dp = clamp_pt(
                vt.data_to_display(Point2::new(x_scale.forward(xs[i]), y_scale.forward(y1s[i]))),
            );
            if i == start {
                path.move_to(dp);
            } else {
                path.line_to(dp);
            }
        }
        for i in (start..end).rev() {
            let dp = clamp_pt(
                vt.data_to_display(Point2::new(x_scale.forward(xs[i]), y_scale.forward(y2s[i]))),
            );
            path.line_to(dp);
        }
        path.close();
    }

    let mut style = PaintStyle::fill(fb.color);
    if let Some(ec) = fb.edgecolor {
        style = style
            .with_stroke(ec, pt_to_px(fb.edgewidth_pt, dpi).max(0.5))
            .with_join(LineJoin::Bevel);
    }

    ResolvedItem::Path { path, style }
}

/// Fuses `f64` Liang–Barsky clipping and `data -> display` mapping in a single pass.
fn clip_and_append_display_path(
    points: &[Point2],
    clip_bounds: Bbox,
    vt: &ViewportTransform,
    dst: &mut Path,
) {
    if !clip_bounds.is_valid() || points.len() < 2 {
        return;
    }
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
                    dst.line_to(vt.data_to_display(c1));
                } else {
                    dst.move_to(vt.data_to_display(c0));
                    dst.line_to(vt.data_to_display(c1));
                }
                last_out = Some(c1);
            } else {
                last_out = None;
            }
        }
        prev = Some(p);
    }
}

fn resolve_image(
    img: &ImagePlot,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
) -> ResolvedItem {
    let rows = img.rows;
    let cols = img.cols;
    let (col_0_x, col_last_x, row_0_y, row_last_y) = match img.extent {
        Some((x0, x1, y0, y1)) => {
            if img.origin == ImageOrigin::Upper {
                (x0, x1, y1, y0)
            } else {
                (x0, x1, y0, y1)
            }
        }
        None => (-0.5, cols as f64 - 0.5, -0.5, rows as f64 - 0.5),
    };

    let d_c0 = vt
        .data_to_display(Point2::new(x_scale.forward(col_0_x), vt.y_lim.0))
        .x;
    let d_c1 = vt
        .data_to_display(Point2::new(x_scale.forward(col_last_x), vt.y_lim.0))
        .x;
    let d_r0 = vt
        .data_to_display(Point2::new(vt.x_lim.0, y_scale.forward(row_0_y)))
        .y;
    let d_r1 = vt
        .data_to_display(Point2::new(vt.x_lim.0, y_scale.forward(row_last_y)))
        .y;

    let flip_x = d_c0 > d_c1;
    let flip_y = d_r0 > d_r1;
    let dst = Bbox::from_extents(d_c0, d_r0, d_c1, d_r1);

    let data = img.data.as_slice();
    let norm = img.norm.resolve(data);
    let mut rgba = Vec::with_capacity(rows * cols * 4);
    for r_out in 0..rows {
        let r_src = if flip_y { rows - 1 - r_out } else { r_out };
        for c_out in 0..cols {
            let c_src = if flip_x { cols - 1 - c_out } else { c_out };
            let val = data[r_src * cols + c_src];
            let color = if !val.is_finite() {
                img.bad_color
            } else {
                let t = norm.apply(val);
                if !t.is_finite() {
                    img.bad_color
                } else {
                    let c = img.colormap.sample(t);
                    c.with_alpha((c.opacity() * img.alpha as f64) as f32)
                }
            };
            rgba.extend_from_slice(&[color.r, color.g, color.b, color.a]);
        }
    }

    ResolvedItem::Image {
        dst,
        width: cols as u32,
        height: rows as u32,
        rgba,
        nearest: img.interpolation == Interpolation::Nearest,
    }
}

fn resolve_ref_line(
    rl: &RefLine,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
    dpi: f64,
) -> Option<ResolvedItem> {
    let pb = vt.display_bbox;
    let mut path = Path::with_capacity(2);
    match rl.axis {
        RefLineAxis::Horizontal => {
            let sy = y_scale.forward(rl.value);
            if !sy.is_finite() {
                return None;
            }
            let py = vt.data_to_display(Point2::new(vt.x_lim.0, sy)).y;
            if !py.is_finite() {
                return None;
            }
            path.move_to(Point2::new(pb.x0, py));
            path.line_to(Point2::new(pb.x1, py));
        }
        RefLineAxis::Vertical => {
            let sx = x_scale.forward(rl.value);
            if !sx.is_finite() {
                return None;
            }
            let px = vt.data_to_display(Point2::new(sx, vt.y_lim.0)).x;
            if !px.is_finite() {
                return None;
            }
            path.move_to(Point2::new(px, pb.y0));
            path.line_to(Point2::new(px, pb.y1));
        }
    }

    let stroke_width_px = pt_to_px(rl.linewidth_pt, dpi).max(0.0);
    let mut style = PaintStyle::stroke(rl.color, stroke_width_px)
        .with_join(LineJoin::Bevel)
        .with_cap(LineCap::Butt)
        .with_pixel_snap(false);
    if let Some(d) = rl.linestyle.dash_pt() {
        style = style.with_dash(d.iter().map(|&v| pt_to_px(v, dpi)).collect());
    }
    Some(ResolvedItem::Path { path, style })
}

fn resolve_annotations(
    ax: &Axes,
    x_scale: ScaleKind,
    y_scale: ScaleKind,
    vt: &ViewportTransform,
    dpi: f64,
) -> Vec<TextRun> {
    let mut out = Vec::with_capacity(ax.annotations().len());
    for ann in ax.annotations() {
        let sx = x_scale.forward(ann.x);
        let sy = y_scale.forward(ann.y);
        if !sx.is_finite() || !sy.is_finite() {
            continue;
        }
        let dp = vt.data_to_display(Point2::new(sx, sy));
        if !dp.is_finite() {
            continue;
        }
        out.push(
            TextRun::new(
                &ann.text,
                dp,
                pt_to_px(ann.fontsize_pt, dpi).max(1.0),
                ann.color,
            )
            .h_align(ann.h_align)
            .v_align(ann.v_align)
            .rotation_deg(ann.rotation_deg),
        );
    }
    out
}
