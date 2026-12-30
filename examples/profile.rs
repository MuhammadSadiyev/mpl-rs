use std::hint::black_box;
use std::time::Instant;

use mpl_rs::{
    Bbox, Color, DataSeries, Figure, LineJoin, PaintStyle, Point2, RasterRenderer, Renderer,
    TextEngine, clip_line_padding_px, clip_polyline_to_path, compute_layout, decimate_line,
    finite_segments,
};

fn build_mono_fig(n: usize, title: &str) -> (Figure, DataSeries, DataSeries) {
    let freq = if n == 100_000 { 0.005 } else { 0.001 };
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y: Vec<f64> = x.iter().map(|&t| (t * freq).sin()).collect();
    let xs = DataSeries::from(x.clone());
    let ys = DataSeries::from(y.clone());
    let mut fig = Figure::new().size_inches(10.0, 5.0).dpi(150.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.plot(x, y)
            .color(Color::TAB_GREEN)
            .linewidth(1.0)
            .label(title);
        ax.set_title(title)
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend(true);
    });
    (fig, xs, ys)
}

fn profile_raster(label: &str, n: usize, engine: &TextEngine) {
    let (fig, _, _) = build_mono_fig(n, label);
    let layout = compute_layout(&fig, engine).unwrap();
    let ax = &layout.axes[0];
    let pb = ax.plot_bbox;
    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let line_cmds = match &ax.items[0] {
        mpl_rs::ResolvedItem::Path { path, .. } => path.len(),
        _ => 0,
    };

    let t0 = Instant::now();
    let mut r = RasterRenderer::new(w, h, layout.dpi).unwrap();
    let fig_rect = Bbox::from_xywh(0.0, 0.0, layout.width_px, layout.height_px);
    r.draw_rect(fig_rect, &PaintStyle::fill(fig.get_facecolor()))
        .unwrap();
    r.draw_rect(pb, &PaintStyle::fill(ax.facecolor)).unwrap();
    if ax.show_grid {
        let g = PaintStyle::stroke(Color::GRID_GRAY.with_alpha(0.6), ax.grid_width_px)
            .with_pixel_snap(true);
        for tick in &ax.x_ticks {
            r.draw_polyline(
                &[
                    Point2::new(tick.pos_px, pb.y0),
                    Point2::new(tick.pos_px, pb.y1),
                ],
                &g,
            )
            .unwrap();
        }
        for tick in &ax.y_ticks {
            r.draw_polyline(
                &[
                    Point2::new(pb.x0, tick.pos_px),
                    Point2::new(pb.x1, tick.pos_px),
                ],
                &g,
            )
            .unwrap();
        }
    }
    let d_bg_grid = t0.elapsed();

    // Measure clip_mask setup via tiny invisible draw inside push_clip.
    let t1 = Instant::now();
    r.push_clip(pb).unwrap();
    r.draw_rect(
        Bbox::from_xywh(pb.x0, pb.y0, 0.1, 0.1),
        &PaintStyle::fill(Color::WHITE.with_alpha(0.0)),
    )
    .unwrap();
    let d_clip_setup = t1.elapsed();

    let t2 = Instant::now();
    for item in &ax.items {
        if let mpl_rs::ResolvedItem::Path { path, style } = item {
            r.draw_path(path, style).unwrap();
        }
    }
    let d_lines_masked = t2.elapsed();
    r.pop_clip().unwrap();

    // Compare lines WITHOUT Mask (same path, fresh canvas).
    let mut r_nomask = RasterRenderer::new(w, h, layout.dpi).unwrap();
    let t2b = Instant::now();
    for item in &ax.items {
        if let mpl_rs::ResolvedItem::Path { path, style } = item {
            r_nomask.draw_path(path, style).unwrap();
        }
    }
    let d_lines_unmasked = t2b.elapsed();

    // Spines + ticks.
    let t3 = Instant::now();
    let spine_style = PaintStyle::stroke(Color::BLACK, ax.spine_width_px).with_pixel_snap(true);
    r.draw_rect(pb, &spine_style).unwrap();
    for tick in &ax.x_ticks {
        r.draw_polyline(
            &[
                Point2::new(tick.pos_px, pb.y1),
                Point2::new(tick.pos_px, pb.y1 + ax.tick_len_px),
            ],
            &spine_style,
        )
        .unwrap();
    }
    for tick in &ax.y_ticks {
        r.draw_polyline(
            &[
                Point2::new(pb.x0 - ax.tick_len_px, tick.pos_px),
                Point2::new(pb.x0, tick.pos_px),
            ],
            &spine_style,
        )
        .unwrap();
    }
    let d_spines_ticks = t3.elapsed();

    // Text calls.
    let mut text_calls = 0usize;
    let mut text_chars = 0usize;
    let t4 = Instant::now();
    for tick in &ax.x_ticks {
        r.draw_text(&tick.label, engine).unwrap();
        text_calls += 1;
        text_chars += tick.label.text.chars().count();
    }
    for tick in &ax.y_ticks {
        r.draw_text(&tick.label, engine).unwrap();
        text_calls += 1;
        text_chars += tick.label.text.chars().count();
    }
    for run in [
        &ax.x_offset_text,
        &ax.y_offset_text,
        &ax.title,
        &ax.xlabel,
        &ax.ylabel,
    ]
    .into_iter()
    .flatten()
    {
        r.draw_text(run, engine).unwrap();
        text_calls += 1;
        text_chars += run.text.chars().count();
    }
    let d_text = t4.elapsed();

    // Legend.
    let t5 = Instant::now();
    if let Some(ref legend) = ax.legend {
        let legend_bg = PaintStyle::fill(Color::WHITE.with_alpha(0.85))
            .with_stroke(Color::GRID_GRAY, 0.8)
            .with_pixel_snap(true);
        r.draw_rect(legend.box_bbox, &legend_bg).unwrap();
        for entry in &legend.entries {
            if let mpl_rs::LegendSwatch::Line { p0, p1, style } = &entry.swatch {
                r.draw_polyline(&[*p0, *p1], style).unwrap();
            }
            r.draw_text(&entry.label, engine).unwrap();
            text_calls += 1;
            text_chars += entry.label.text.chars().count();
        }
    }
    let d_legend = t5.elapsed();

    // Also measure standalone clip_mask fill time with a real visible draw.
    let mut r_mask = RasterRenderer::new(w, h, layout.dpi).unwrap();
    let tm0 = Instant::now();
    r_mask.push_clip(pb).unwrap();
    r_mask
        .draw_rect(
            Bbox::from_xywh(pb.x0, pb.y0, 1.0, 1.0),
            &PaintStyle::fill(Color::BLACK),
        )
        .unwrap();
    let d_mask_real = tm0.elapsed();

    // Also measure png_encode.
    let tp0 = Instant::now();
    let png_bytes = r.encode_png().unwrap();
    let d_png = tp0.elapsed();

    println!("=== RASTER PROFILE: {label} (n={n}, line_cmds={line_cmds}, canvas={w}x{h}) ===");
    println!(
        "  clear + axes_bg + grid : {:>7.2} ms",
        d_bg_grid.as_secs_f64() * 1000.0
    );
    println!(
        "  clip_mask fill (real)  : {:>7.2} ms",
        d_mask_real.as_secs_f64() * 1000.0
    );
    println!(
        "  clip_mask push (noop)  : {:>7.2} ms",
        d_clip_setup.as_secs_f64() * 1000.0
    );
    println!(
        "  lines WITH mask        : {:>7.2} ms",
        d_lines_masked.as_secs_f64() * 1000.0
    );
    println!(
        "  lines WITHOUT mask     : {:>7.2} ms",
        d_lines_unmasked.as_secs_f64() * 1000.0
    );
    println!(
        "  spines + ticks         : {:>7.2} ms",
        d_spines_ticks.as_secs_f64() * 1000.0
    );
    println!(
        "  text ({text_calls} calls, {text_chars} chars): {:>7.2} ms",
        d_text.as_secs_f64() * 1000.0
    );
    println!(
        "  legend                 : {:>7.2} ms",
        d_legend.as_secs_f64() * 1000.0
    );
    println!(
        "  png_encode ({} B) : {:>7.2} ms",
        png_bytes.len(),
        d_png.as_secs_f64() * 1000.0
    );
    println!(
        "  SUM (excl. unmasked)   : {:>7.2} ms\n",
        (d_bg_grid + d_lines_masked + d_spines_ticks + d_text + d_legend + d_png).as_secs_f64()
            * 1000.0
    );
}

fn profile_layout_1m(engine: &TextEngine) {
    let (fig_cold, xs_cold, ys_cold) = build_mono_fig(1_000_000, "1M monotonic");

    // 1. SeriesStats cold vs warm.
    let ts0 = Instant::now();
    black_box(xs_cold.stats());
    black_box(ys_cold.stats());
    let d_stats_cold = ts0.elapsed();

    let ts1 = Instant::now();
    black_box(xs_cold.stats());
    black_box(ys_cold.stats());
    let d_stats_warm = ts1.elapsed();

    // 2. Full compute_layout cold vs warm.
    let tl0 = Instant::now();
    let layout = compute_layout(&fig_cold, engine).unwrap();
    let d_layout_cold = tl0.elapsed();

    let tl1 = Instant::now();
    let _ = compute_layout(&fig_cold, engine).unwrap();
    let d_layout_warm = tl1.elapsed();

    // 3. Layout without lines (pure Pass 1 + Pass 2 text/ticks).
    let mut fig_empty = Figure::new().size_inches(10.0, 5.0).dpi(150.0);
    let ax_e = fig_empty.add_subplot(1, 1, 1);
    fig_empty.with_axes(ax_e, |ax| {
        ax.set_xlim(0.0, 1_000_000.0)
            .set_ylim(-1.1, 1.1)
            .set_title("1M monotonic")
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true);
    });
    let te0 = Instant::now();
    let _ = compute_layout(&fig_empty, engine).unwrap();
    let d_text_ticks = te0.elapsed();

    // 4. finite_segments standalone scan.
    let tf0 = Instant::now();
    let seg_count = finite_segments(xs_cold.as_slice(), ys_cold.as_slice()).count();
    let d_finite = tf0.elapsed();

    // 5. decimate_line standalone (warm stats).
    let vt = &layout.axes[0].viewport;
    let sw_px = match &layout.axes[0].items[0] {
        mpl_rs::ResolvedItem::Path { style, .. } => style.stroke_width_px,
        _ => 1.0,
    };
    let pad_px = clip_line_padding_px(sw_px);
    let td0 = Instant::now();
    let segs = decimate_line(&xs_cold, &ys_cold, vt, pad_px).unwrap();
    let d_decimate = td0.elapsed();

    // 6. clip_polyline_to_path + display transform.
    let clip_bounds = vt.padded_data_bbox(pad_px);
    let tc0 = Instant::now();
    let mut total_cmds = 0usize;
    for seg in &segs {
        let p = clip_polyline_to_path(seg, clip_bounds);
        let mut out_pts = Vec::with_capacity(p.len());
        for &cmd in p.cmds() {
            if let mpl_rs::PathCmd::MoveTo(pt) | mpl_rs::PathCmd::LineTo(pt) = cmd {
                out_pts.push(vt.data_to_display(pt));
            }
        }
        total_cmds += out_pts.len();
        black_box(out_pts);
    }
    let d_clip_xform = tc0.elapsed();

    let _ = LineJoin::Bevel;
    println!("=== LAYOUT + DECIMATE PROFILE: 1M monotonic ===");
    println!(
        "  SeriesStats (cold)     : {:>7.2} ms",
        d_stats_cold.as_secs_f64() * 1000.0
    );
    println!(
        "  SeriesStats (warm)     : {:>7.4} ms",
        d_stats_warm.as_secs_f64() * 1000.0
    );
    println!(
        "  compute_layout (cold)  : {:>7.2} ms",
        d_layout_cold.as_secs_f64() * 1000.0
    );
    println!(
        "  compute_layout (warm)  : {:>7.2} ms",
        d_layout_warm.as_secs_f64() * 1000.0
    );
    println!(
        "  text+ticks only (no ln): {:>7.2} ms",
        d_text_ticks.as_secs_f64() * 1000.0
    );
    println!(
        "  finite_segments ({seg_count})  : {:>7.2} ms",
        d_finite.as_secs_f64() * 1000.0
    );
    println!(
        "  decimate_line (M4)     : {:>7.2} ms",
        d_decimate.as_secs_f64() * 1000.0
    );
    println!(
        "  clip+xform ({total_cmds} pts): {:>7.2} ms\n",
        d_clip_xform.as_secs_f64() * 1000.0
    );
}

fn profile_png_filters(engine: &TextEngine) {
    let (fig, _, _) = build_mono_fig(1_000_000, "1M monotonic");
    let layout = compute_layout(&fig, engine).unwrap();
    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let mut r = RasterRenderer::new(w, h, layout.dpi).unwrap();
    mpl_rs::draw_layout(&fig, &layout, engine, &mut r).unwrap();

    // Extract raw RGBA and RGB bytes once to test png::Filter speed/size accurately.
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = r.pixel_rgba(x, y).unwrap();
            rgba.extend_from_slice(&[c.r, c.g, c.b, c.a]);
            rgb.extend_from_slice(&[c.r, c.g, c.b]);
        }
    }

    println!("=== PNG FILTER BENCH (1M monotonic, {w}x{h}, Compression::Fast) ===");
    for (name, filter) in [
        ("NoFilter", png::Filter::NoFilter),
        ("Sub", png::Filter::Sub),
        ("Up", png::Filter::Up),
        ("Paeth", png::Filter::Paeth),
        ("Adaptive", png::Filter::Adaptive),
    ] {
        for (ctype_name, ctype, data) in [
            ("RGBA", png::ColorType::Rgba, &rgba),
            ("RGB ", png::ColorType::Rgb, &rgb),
        ] {
            let t0 = Instant::now();
            let mut buf = Vec::with_capacity(256 * 1024);
            {
                let mut enc = png::Encoder::new(&mut buf, w, h);
                enc.set_color(ctype);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Fast);
                enc.set_filter(filter);
                let mut wr = enc.write_header().unwrap();
                wr.write_image_data(data).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  {ctype_name} {name:<9}: {:>6.2} ms | {:>8} B",
                ms,
                buf.len()
            );
        }
    }
    println!();
}

fn main() {
    let engine = TextEngine::bundled();
    profile_raster("100K monotonic", 100_000, &engine);
    profile_raster("1M monotonic", 1_000_000, &engine);
    profile_layout_1m(&engine);
    profile_png_filters(&engine);
}
