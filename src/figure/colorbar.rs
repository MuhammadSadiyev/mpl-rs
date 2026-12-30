//! Colorbar margin measurement and layout resolution.

use crate::axes::Axes;
use crate::color::{Color, Colormap, ResolvedNorm};
use crate::geom::{Bbox, Point2};
use crate::plot::{ColorbarSpec, PlotItem};
use crate::render::pt_to_px;
use crate::scale::{Scale, ScaleKind};
use crate::text::{HAlign, TextRun, TextSession, VAlign};
use crate::ticker::{FormattedTicks, LogLocator, MaxNLocator, ScalarFormatter};

use super::ResolvedColorbar;
use super::ResolvedTick;
use super::layout::{axis_ticks, format_axis_ticks};

pub(super) struct ColorbarMarginInfo {
    pub right_extra: f64,
    pub top_offset_h: f64,
    pub max_tick_h: f64,
}

pub(super) fn resolve_colorbar_source(
    ax: &Axes,
) -> Option<(Colormap, ResolvedNorm, &ColorbarSpec)> {
    let spec = ax.colorbar_spec()?;
    let mut last_cmap: Option<Colormap> = None;
    let mut last_norm: Option<ResolvedNorm> = None;

    for item in ax.items().iter().rev() {
        match item {
            PlotItem::Image(img) => {
                last_cmap = Some(img.colormap.clone());
                let norm = spec.norm.unwrap_or(img.norm);
                last_norm = Some(norm.resolve(img.data.as_slice()));
                break;
            }
            PlotItem::Scatter(s) if s.values.is_some() => {
                last_cmap = Some(s.colormap.clone());
                let vals = s.values.as_ref().unwrap().as_slice();
                let norm = spec.norm.unwrap_or(s.norm);
                last_norm = Some(norm.resolve(vals));
                break;
            }
            _ => {}
        }
    }

    let cmap = spec.colormap.clone().or(last_cmap)?;
    let norm = last_norm.or_else(|| spec.norm.map(|n| n.resolve(&[])))?;
    Some((cmap, norm, spec))
}

pub(super) fn measure_colorbar_margins(
    ax: &Axes,
    dpi: f64,
    tick_len_px: f64,
    tick_pad_px: f64,
    label_pad_px: f64,
    text_session: &TextSession<'_>,
) -> ColorbarMarginInfo {
    let Some((_, norm, spec)) = resolve_colorbar_source(ax) else {
        return ColorbarMarginInfo {
            right_extra: 0.0,
            top_offset_h: 0.0,
            max_tick_h: 0.0,
        };
    };

    let cb_pad_px = pt_to_px(spec.pad_pt, dpi).max(0.0);
    let cb_width_px = pt_to_px(spec.width_pt, dpi).max(4.0);
    let cb_tick_px = pt_to_px(spec.tick_size_pt.unwrap_or(ax.tick_size_pt), dpi);
    let cb_label_px = pt_to_px(spec.label_size_pt.unwrap_or(ax.label_size_pt), dpi);
    let cb_scale = if norm.is_log() {
        ScaleKind::log10()
    } else {
        ScaleKind::Linear
    };
    let cb_loc = MaxNLocator::default();
    let cb_fmt_obj = ScalarFormatter::default();
    let cb_vals = axis_ticks(cb_scale, &cb_loc, norm.bounds(), None);
    let cb_fmt = format_axis_ticks(cb_scale, &cb_fmt_obj, &cb_vals);
    let max_cb_tick_w = cb_fmt
        .labels
        .iter()
        .map(|l| text_session.measure_text(l, cb_tick_px).0)
        .fold(0.0_f64, f64::max);
    let max_tick_h = cb_fmt
        .labels
        .iter()
        .map(|l| text_session.measure_text(l, cb_tick_px).1)
        .fold(0.0_f64, f64::max);
    let top_offset_h = cb_fmt
        .offset_text
        .as_deref()
        .map(|s| text_session.measure_text(s, cb_tick_px).1)
        .unwrap_or(0.0);
    let cb_label_w = spec
        .label
        .as_deref()
        .map(|s| text_session.measure_text(s, cb_label_px).1)
        .unwrap_or(0.0);
    let cb_off_w = cb_fmt
        .offset_text
        .as_deref()
        .map(|s| text_session.measure_text(s, cb_tick_px).0)
        .unwrap_or(0.0);
    let cb_ticks_block = tick_len_px
        + tick_pad_px
        + max_cb_tick_w
        + if cb_label_w > 0.0 {
            label_pad_px + cb_label_w
        } else {
            0.0
        };

    ColorbarMarginInfo {
        right_extra: cb_pad_px + cb_width_px + cb_ticks_block.max(cb_off_w),
        top_offset_h,
        max_tick_h,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_colorbar(
    cmap: Colormap,
    norm: ResolvedNorm,
    spec: &ColorbarSpec,
    ax: &Axes,
    plot_bbox: Bbox,
    dpi: f64,
    tick_len_px: f64,
    tick_pad_px: f64,
    label_pad_px: f64,
    offset_pad_px: f64,
    spine_width_px: f64,
    text_session: &TextSession<'_>,
) -> ResolvedColorbar {
    let cb_pad_px = pt_to_px(spec.pad_pt, dpi).max(0.0);
    let cb_width_px = pt_to_px(spec.width_pt, dpi).max(4.0);
    let cb_tick_px = pt_to_px(spec.tick_size_pt.unwrap_or(ax.tick_size_pt), dpi);
    let cb_label_px = pt_to_px(spec.label_size_pt.unwrap_or(ax.label_size_pt), dpi);
    let bar_bbox = Bbox::from_xywh(
        plot_bbox.x1 + cb_pad_px,
        plot_bbox.y0,
        cb_width_px,
        plot_bbox.height(),
    );

    const GRAD_H: u32 = 256;
    let mut gradient_rgba = Vec::with_capacity(GRAD_H as usize * 4);
    for row in 0..GRAD_H {
        // Row 0 is top (vmax -> t = 1.0), row 255 is bottom (vmin -> t = 0.0).
        let t = 1.0 - row as f64 / (GRAD_H - 1) as f64;
        let c = cmap.sample(t);
        gradient_rgba.extend_from_slice(&[c.r, c.g, c.b, c.a]);
    }

    let bounds = norm.bounds();
    let cb_scale = if norm.is_log() {
        ScaleKind::log10()
    } else {
        ScaleKind::Linear
    };
    let scaled_bounds = (cb_scale.forward(bounds.0), cb_scale.forward(bounds.1));
    let cb_loc = MaxNLocator::default();
    let cb_fmt_obj = ScalarFormatter::default();

    let map_y = |v: f64| -> Option<f64> {
        let sv = cb_scale.forward(v);
        if !sv.is_finite() {
            return None;
        }
        let span = scaled_bounds.1 - scaled_bounds.0;
        let t = if span.is_finite() && span != 0.0 {
            (sv - scaled_bounds.0) / span
        } else {
            0.5
        };
        Some(bar_bbox.y1 - t * bar_bbox.height())
    };

    // Choose non-overlapping right-side ticks.
    let mut chosen_vals = Vec::new();
    let mut chosen_fmt = FormattedTicks {
        labels: Vec::new(),
        offset_text: None,
    };
    for nbins in (2..=cb_loc.nbins.max(2)).rev() {
        let loc = cb_loc.clone().with_nbins(nbins);
        let vals = axis_ticks(cb_scale, &loc, bounds, Some(nbins));
        let fmt = format_axis_ticks(cb_scale, &cb_fmt_obj, &vals);
        let mut boxes: Vec<Bbox> = vals
            .iter()
            .zip(fmt.labels.iter())
            .filter_map(|(&v, lbl)| {
                let py = map_y(v)?;
                let run = TextRun::new(
                    lbl.as_str(),
                    Point2::new(bar_bbox.x1 + tick_len_px + tick_pad_px, py),
                    cb_tick_px,
                    Color::BLACK,
                )
                .h_align(HAlign::Left)
                .v_align(VAlign::Center);
                Some(text_session.layout_run(&run).bbox.expand(0.0, 2.0))
            })
            .collect();
        boxes.sort_by(|a, b| a.y0.total_cmp(&b.y0));
        let overlaps = boxes.windows(2).any(|w| w[0].intersects(w[1]));
        if !overlaps || nbins == 2 {
            chosen_vals = vals;
            chosen_fmt = fmt;
            break;
        }
    }

    let ticks: Vec<ResolvedTick> = chosen_vals
        .into_iter()
        .zip(chosen_fmt.labels)
        .filter_map(|(v, text)| {
            let pos_px = map_y(v)?;
            let label = TextRun::new(
                text,
                Point2::new(bar_bbox.x1 + tick_len_px + tick_pad_px, pos_px),
                cb_tick_px,
                Color::BLACK,
            )
            .h_align(HAlign::Left)
            .v_align(VAlign::Center);
            Some(ResolvedTick {
                value: v,
                pos_px,
                label,
            })
        })
        .collect();

    let minor_ticks = if norm.is_log() {
        LogLocator::new(10.0)
            .minor_tick_values(bounds.0, bounds.1)
            .into_iter()
            .filter_map(map_y)
            .collect()
    } else {
        Vec::new()
    };

    let offset_text = chosen_fmt.offset_text.map(|s| {
        TextRun::new(
            s,
            Point2::new(bar_bbox.x0, bar_bbox.y0 - offset_pad_px),
            cb_tick_px,
            Color::BLACK,
        )
        .h_align(HAlign::Left)
        .v_align(VAlign::Bottom)
    });

    let max_cb_tick_w = ticks
        .iter()
        .map(|t| text_session.layout_run(&t.label).bbox.width())
        .fold(0.0_f64, f64::max);

    let label = spec.label.as_deref().map(|s| {
        let x = bar_bbox.x1 + tick_len_px + tick_pad_px + max_cb_tick_w + label_pad_px;
        TextRun::new(
            s,
            Point2::new(x, bar_bbox.center().y),
            cb_label_px,
            Color::BLACK,
        )
        .h_align(HAlign::Center)
        .v_align(VAlign::Top)
        .rotation_deg(90.0)
    });

    ResolvedColorbar {
        bar_bbox,
        gradient_rgba,
        gradient_height: GRAD_H,
        ticks,
        minor_ticks,
        offset_text,
        label,
        tick_len_px,
        spine_width_px,
    }
}
