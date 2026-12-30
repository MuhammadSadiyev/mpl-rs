#![cfg(all(
    feature = "raster",
    feature = "svg",
    feature = "pdf",
    feature = "bundled-font"
))]

use mpl_rs::{
    Color, Figure, LineStyle, Point2, RasterRenderer, SvgTextMode, TextEngine, compute_layout,
    draw_layout,
};

fn build_sample_figure() -> Figure {
    let x: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let y1: Vec<f64> = x.iter().map(|&t| t.sin()).collect();
    let y2: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if (80..120).contains(&i) {
                f64::NAN
            } else {
                t.cos()
            }
        })
        .collect();

    let mut fig = Figure::new().size_inches(10.0, 4.5).dpi(100.0);
    let ax1 = fig.add_subplot(1, 2, 1);
    let ax2 = fig.add_subplot(1, 2, 2);

    fig.with_axes(ax1, |ax| {
        ax.plot(&x, &y1).color(Color::TAB_BLUE).label("sin(x)");
        ax.plot(&x, &y2)
            .color(Color::TAB_ORANGE)
            .linestyle(LineStyle::Dashed)
            .label("cos(x)");
        ax.set_title("Waveforms")
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend(true);
    });
    fig.with_axes(ax2, |ax| {
        ax.plot(&x, &y1).color(Color::TAB_GREEN).label("signal");
        ax.set_title("Copy")
            .set_xlabel("Index")
            .set_ylabel("Amp")
            .grid(true)
            .legend(true);
    });
    fig
}

#[test]
fn render_is_byte_for_byte_deterministic() {
    let engine = TextEngine::bundled();
    let fig = build_sample_figure();

    let png1 = fig.render_png_bytes(&engine).unwrap();
    let png2 = fig.render_png_bytes(&engine).unwrap();
    assert_eq!(png1, png2);

    let svg1 = fig.render_svg_string(&engine, SvgTextMode::Text).unwrap();
    let svg2 = fig.render_svg_string(&engine, SvgTextMode::Text).unwrap();
    assert_eq!(svg1, svg2);
}

#[test]
fn svg_output_is_structurally_valid_and_complete() {
    let engine = TextEngine::bundled();
    let fig = build_sample_figure();
    let svg = fig.render_svg_string(&engine, SvgTextMode::Text).unwrap();

    assert!(svg.starts_with("<svg "));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());
    assert!(svg.contains("<clipPath "));
    assert!(svg.contains("Waveforms"));
    assert!(svg.contains("Copy"));
    assert!(svg.contains("sin(x)"));
    assert!(svg.contains("cos(x)"));
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains("inf"));
    assert!(!svg.contains("Inf"));
    assert!(!svg.contains("dominant-baseline"));
}

#[test]
fn raster_nan_gap_has_zero_orange_pixels_inside_and_nonzero_on_both_sides() {
    let engine = TextEngine::bundled();
    let x: Vec<f64> = (0..=200).map(|i| i as f64 * 0.05).collect(); // 0.0 ..= 10.0
    let y: Vec<f64> = x
        .iter()
        .map(|&t| {
            if (4.0..=6.0).contains(&t) {
                f64::NAN
            } else {
                0.0
            }
        })
        .collect();

    let mut fig = Figure::new().size_inches(6.0, 3.0).dpi(100.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.plot(x, y).color(Color::TAB_ORANGE).linewidth(3.0);
        ax.set_xlim(0.0, 10.0)
            .set_ylim(-1.0, 1.0)
            .grid(false)
            .legend(false);
    });

    let layout = compute_layout(&fig, &engine).unwrap();
    let mut renderer = RasterRenderer::new(
        layout.width_px.round() as u32,
        layout.height_px.round() as u32,
        layout.dpi,
    )
    .unwrap();
    draw_layout(&fig, &layout, &engine, &mut renderer).unwrap();

    let rax = &layout.axes[0];
    let pb = rax.plot_bbox;
    let vt = &rax.viewport;
    let is_orange = |c: Color| c.r > 180 && c.g > 70 && c.b < 110 && c.r > c.b + 90;

    let count_orange_in_data_x = |x0: f64, x1: f64| -> usize {
        let px0 = vt.data_to_display(Point2::new(x0, 0.0)).x.ceil() as u32;
        let px1 = vt.data_to_display(Point2::new(x1, 0.0)).x.floor() as u32;
        let py0 = (pb.y0.ceil() as u32).saturating_add(1);
        let py1 = (pb.y1.floor() as u32).saturating_sub(1);
        let mut count = 0usize;
        for py in py0..py1 {
            for px in px0..=px1 {
                if renderer.pixel_rgba(px, py).is_some_and(is_orange) {
                    count += 1;
                }
            }
        }
        count
    };

    let left_hits = count_orange_in_data_x(0.5, 3.5);
    let gap_hits = count_orange_in_data_x(4.3, 5.7);
    let right_hits = count_orange_in_data_x(6.5, 9.5);

    assert!(left_hits > 0, "expected TAB_ORANGE pixels left of NaN gap");
    assert_eq!(
        gap_hits, 0,
        "expected ZERO TAB_ORANGE pixels inside NaN gap, found {gap_hits}"
    );
    assert!(
        right_hits > 0,
        "expected TAB_ORANGE pixels right of NaN gap"
    );
}

#[test]
fn raster_thick_solid_line_never_bleeds_outside_plot_bbox() {
    let engine = TextEngine::bundled();
    // Thick solid red diagonal + vertical polyline extending far outside xlim/ylim.
    let xs = vec![-10.0, 2.0, 5.0, 5.0, 8.0, 20.0];
    let ys = vec![-50.0, 5.0, -50.0, 50.0, 5.0, 50.0];

    let mut fig = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.plot(xs, ys).color(Color::TAB_RED).linewidth(6.0);
        ax.set_xlim(0.0, 10.0)
            .set_ylim(-10.0, 10.0)
            .set_title("Strict Clip")
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(false)
            .legend(false);
    });

    let layout = compute_layout(&fig, &engine).unwrap();
    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let mut renderer = RasterRenderer::new(w, h, layout.dpi).unwrap();
    draw_layout(&fig, &layout, &engine, &mut renderer).unwrap();

    let pb = layout.axes[0].plot_bbox;
    let cx0 = pb.x0.floor().max(0.0) as u32;
    let cy0 = pb.y0.floor().max(0.0) as u32;
    let cx1 = pb.x1.ceil().min(w as f64) as u32;
    let cy1 = pb.y1.ceil().min(h as f64) as u32;

    let is_red = |c: Color| c.r > 180 && c.g < 90 && c.b < 90 && c.r > c.g + 90;
    let mut inside = 0usize;
    let mut outside = 0usize;

    for y in 0..h {
        for x in 0..w {
            let hit = renderer.pixel_rgba(x, y).is_some_and(is_red);
            if hit {
                if x >= cx0 && x < cx1 && y >= cy0 && y < cy1 {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
    }

    assert!(
        inside > 100,
        "expected visible TAB_RED pixels inside plot_bbox, got {inside}"
    );
    assert_eq!(
        outside, 0,
        "expected ZERO TAB_RED pixels outside plot_bbox [{cx0}..{cx1}, {cy0}..{cy1}], found {outside}"
    );
}

#[test]
fn transparent_figure_produces_rgba_png_with_zero_alpha_bg() {
    let engine = TextEngine::bundled();
    let mut fig = Figure::new()
        .size_inches(4.0, 3.0)
        .dpi(100.0)
        .facecolor(Color::TRANSPARENT);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.set_facecolor(Color::TRANSPARENT);
        ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
            .color(Color::TAB_BLUE)
            .linewidth(2.0);
    });

    let png_bytes = fig.render_png_bytes(&engine).unwrap();
    let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
    let mut reader = decoder.read_info().unwrap();
    assert_eq!(reader.info().color_type, png::ColorType::Rgba);

    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    let pixels = &buf[..frame.buffer_size()];
    // Corner pixel (0, 0) must be completely transparent (alpha == 0).
    assert_eq!(
        pixels[3], 0,
        "expected corner alpha == 0, got {}",
        pixels[3]
    );
    // At least one drawn pixel must be opaque/visible.
    assert!(pixels.as_chunks::<4>().0.iter().any(|px| px[3] > 200));
}

#[test]
fn showcase_2x2_is_deterministic_and_valid_svg() {
    use mpl_rs::{Bins, Colormap, Marker};
    let engine = TextEngine::bundled();

    let build = || {
        let mut fig = Figure::new().size_inches(10.0, 7.0).dpi(100.0);
        let a1 = fig.add_subplot(2, 2, 1);
        let a2 = fig.add_subplot(2, 2, 2);
        let a3 = fig.add_subplot(2, 2, 3);
        let a4 = fig.add_subplot(2, 2, 4);

        fig.with_axes(a1, |ax| {
            ax.fill_between([0.0, 1.0, 2.0], [0.5, 5.0, 50.0], [2.0, 20.0, 200.0])
                .label("band");
            ax.plot([0.0, 1.0, 2.0], [1.0, 10.0, 100.0]).label("log");
            ax.set_yscale_log().set_title("Log").legend(true);
        });
        fig.with_axes(a2, |ax| {
            ax.scatter([1.0, 2.0, 3.0], [3.0, 1.0, 2.0])
                .marker(Marker::TriangleUp)
                .values([0.0, 0.5, 1.0])
                .colormap(Colormap::viridis())
                .alpha(0.7)
                .label("pts");
            ax.set_title("Scatter").legend(true);
        });
        fig.with_axes(a3, |ax| {
            ax.bar([1.0, 2.0, 3.0], [4.0, 8.0, 6.0]).label("bar");
            ax.set_title("Bar").legend(true);
        });
        fig.with_axes(a4, |ax| {
            ax.hist(&[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0], Bins::Count(4), true)
                .label("hist");
            ax.set_title("Hist").legend(true);
        });
        fig
    };

    let f1 = build();
    let f2 = build();
    assert_eq!(
        f1.render_png_bytes(&engine).unwrap(),
        f2.render_png_bytes(&engine).unwrap()
    );
    let svg = f1.render_svg_string(&engine, SvgTextMode::Text).unwrap();
    assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
    assert!(!svg.contains("NaN") && !svg.contains("inf") && !svg.contains("dominant-baseline"));
    assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());
}

#[test]
fn imshow_nan_cell_renders_background_and_bad_color_correctly() {
    use mpl_rs::{Colormap, ImageOrigin, Interpolation, Normalize};
    let engine = TextEngine::bundled();

    // 2x2 grid with top-right cell = NaN.
    let data = vec![0.0, f64::NAN, 1.0, 0.5];

    // 1. Default transparent bad_color lets axes background show through at NaN cell.
    let mut fig_t = Figure::new().size_inches(4.0, 4.0).dpi(100.0);
    let ax = fig_t.add_subplot(1, 1, 1);
    fig_t.with_axes(ax, |ax| {
        ax.imshow(&data, 2, 2)
            .colormap(Colormap::viridis())
            .norm(Normalize::linear_bounds(0.0, 1.0))
            .interpolation(Interpolation::Nearest)
            .origin(ImageOrigin::Upper);
        ax.set_facecolor(Color::rgb(250, 240, 230));
    });
    let lt = compute_layout(&fig_t, &engine).unwrap();
    let mut rt = RasterRenderer::new(
        lt.width_px.round() as u32,
        lt.height_px.round() as u32,
        lt.dpi,
    )
    .unwrap();
    draw_layout(&fig_t, &lt, &engine, &mut rt).unwrap();
    let pb = lt.axes[0].plot_bbox;
    let nan_px = (pb.x0 + pb.width() * 0.75) as u32;
    let nan_py = (pb.y0 + pb.height() * 0.25) as u32;
    assert_eq!(
        rt.pixel_rgba(nan_px, nan_py),
        Some(Color::rgb(250, 240, 230))
    );

    // 2. Explicit bad_color paints NaN cell to that exact color.
    let bad = Color::rgb(12, 34, 56);
    let mut fig_b = Figure::new().size_inches(4.0, 4.0).dpi(100.0);
    let ax = fig_b.add_subplot(1, 1, 1);
    fig_b.with_axes(ax, |ax| {
        ax.imshow(&data, 2, 2)
            .colormap(Colormap::viridis())
            .norm(Normalize::linear_bounds(0.0, 1.0))
            .interpolation(Interpolation::Nearest)
            .bad_color(bad);
    });
    let lb = compute_layout(&fig_b, &engine).unwrap();
    let mut rb = RasterRenderer::new(
        lb.width_px.round() as u32,
        lb.height_px.round() as u32,
        lb.dpi,
    )
    .unwrap();
    draw_layout(&fig_b, &lb, &engine, &mut rb).unwrap();
    let pb2 = lb.axes[0].plot_bbox;
    let nan_px2 = (pb2.x0 + pb2.width() * 0.75) as u32;
    let nan_py2 = (pb2.y0 + pb2.height() * 0.25) as u32;
    assert_eq!(rb.pixel_rgba(nan_px2, nan_py2), Some(bad));

    // SVG inline base64 PNG check.
    let svg = fig_b.render_svg_string(&engine, SvgTextMode::Text).unwrap();
    assert!(svg.contains("href=\"data:image/png;base64,"));
    assert!(svg.contains("image-rendering=\"pixelated\""));

    // Verify ImageOrigin::Upper vs Lower pixel placement:
    // row 0 col 0 = 0.0 (viridis start), row 1 col 0 = 1.0 (viridis end).
    let cmap = Colormap::viridis();
    let tl_u = rb.pixel_rgba(
        (pb2.x0 + pb2.width() * 0.25) as u32,
        (pb2.y0 + pb2.height() * 0.25) as u32,
    );
    let bl_u = rb.pixel_rgba(
        (pb2.x0 + pb2.width() * 0.25) as u32,
        (pb2.y0 + pb2.height() * 0.75) as u32,
    );
    assert_eq!(tl_u, Some(cmap.sample(0.0)));
    assert_eq!(bl_u, Some(cmap.sample(1.0)));

    let mut fig_lo = Figure::new().size_inches(4.0, 4.0).dpi(100.0);
    let ax_lo = fig_lo.add_subplot(1, 1, 1);
    fig_lo.with_axes(ax_lo, |ax| {
        ax.imshow(&data, 2, 2)
            .colormap(Colormap::viridis())
            .norm(Normalize::linear_bounds(0.0, 1.0))
            .interpolation(Interpolation::Nearest)
            .origin(ImageOrigin::Lower);
    });
    let ll = compute_layout(&fig_lo, &engine).unwrap();
    let mut rl = RasterRenderer::new(
        ll.width_px.round() as u32,
        ll.height_px.round() as u32,
        ll.dpi,
    )
    .unwrap();
    draw_layout(&fig_lo, &ll, &engine, &mut rl).unwrap();
    let pbl = ll.axes[0].plot_bbox;
    let tl_l = rl.pixel_rgba(
        (pbl.x0 + pbl.width() * 0.25) as u32,
        (pbl.y0 + pbl.height() * 0.25) as u32,
    );
    let bl_l = rl.pixel_rgba(
        (pbl.x0 + pbl.width() * 0.25) as u32,
        (pbl.y0 + pbl.height() * 0.75) as u32,
    );
    assert_eq!(tl_l, Some(cmap.sample(1.0)));
    assert_eq!(bl_l, Some(cmap.sample(0.0)));
}

#[test]
fn showcase_asymmetric_span_with_colorbar_is_deterministic_and_valid_svg() {
    use mpl_rs::{Bins, Colormap, HAlign, LegendLoc, Normalize, VAlign};
    let engine = TextEngine::bundled();

    let build = || {
        let mut fig = Figure::new().size_inches(12.0, 8.0).dpi(100.0);
        let a_top = fig.add_subplot_span(2, 3, 0..1, 0..2);
        let a_img = fig.add_subplot_span(2, 3, 0..1, 2..3);
        let a_scat = fig.add_subplot_span(2, 3, 1..2, 0..1);
        let a_hist = fig.add_subplot_span(2, 3, 1..2, 1..3);

        fig.with_axes(a_top, |ax| {
            ax.plot([0.0, 1.0, 2.0], [1.0, 10.0, 100.0]).label("exp");
            ax.axhline(10.0)
                .color(Color::TAB_RED)
                .linestyle(LineStyle::Dashed)
                .label("thr");
            ax.set_yscale_log()
                .set_title("Top Span")
                .set_xlabel("X")
                .set_ylabel("Y")
                .legend_loc(LegendLoc::Best);
        });
        fig.with_axes(a_img, |ax| {
            ax.imshow(vec![-1.0, f64::NAN, 0.5, 1.0], 2, 2)
                .colormap(Colormap::coolwarm())
                .norm(Normalize::linear_bounds(-1.0, 1.0));
            ax.text(1.0, 0.0, "NaN")
                .ha(HAlign::Center)
                .va(VAlign::Center);
            ax.colorbar().label("Val");
            ax.set_title("Map").set_xlabel("C").set_ylabel("R");
        });
        fig.with_axes(a_scat, |ax| {
            ax.scatter([1.0, 2.0, 3.0], [2.0, 1.0, 3.0])
                .values([0.0, 0.5, 1.0])
                .colormap(Colormap::viridis());
            ax.colorbar().label("R");
            ax.set_title("Scatter").set_xlabel("X").set_ylabel("Y");
        });
        fig.with_axes(a_hist, |ax| {
            ax.hist(&[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0], Bins::Auto, true)
                .label("hist");
            ax.axvline(2.5)
                .color(Color::BLACK)
                .linestyle(LineStyle::Dashed)
                .label("mean");
            ax.set_title("Hist Span")
                .set_xlabel("Z")
                .set_ylabel("D")
                .legend_loc(LegendLoc::Best);
        });
        fig
    };

    let f1 = build();
    let f2 = build();
    assert_eq!(
        f1.render_png_bytes(&engine).unwrap(),
        f2.render_png_bytes(&engine).unwrap()
    );
    let svg = f1.render_svg_string(&engine, SvgTextMode::Text).unwrap();
    assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
    assert!(!svg.contains("NaN>") && !svg.contains("inf") && !svg.contains("dominant-baseline"));
    assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());

    let layout = compute_layout(&f1, &engine).unwrap();
    let boxes = layout.all_text_bboxes(&engine);
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let (ref na, ba) = boxes[i];
            let (ref nb, bb) = boxes[j];
            assert!(
                !ba.intersects(bb),
                "asymmetric span text collision between {na} ({ba:?}) and {nb} ({bb:?})"
            );
        }
    }
}

#[test]
fn pdf_render_is_byte_for_byte_deterministic() {
    let fig = build_sample_figure();
    let p1 = fig.render_pdf().unwrap();
    let p2 = fig.render_pdf().unwrap();
    assert_eq!(p1, p2);
}

#[test]
fn pdf_structure_mediabox_extgstate_smask_and_flate_content_valid() {
    use mpl_rs::{Colormap, ImageOrigin, Interpolation, Normalize};

    let mut fig = Figure::new().size_inches(6.0, 4.0).dpi(100.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.imshow(vec![0.0, f64::NAN, 0.5, 1.0], 2, 2)
            .colormap(Colormap::coolwarm())
            .norm(Normalize::linear_bounds(0.0, 1.0))
            .interpolation(Interpolation::Nearest)
            .origin(ImageOrigin::Upper)
            .extent(0.0, 4.0, 0.0, 4.0);
        ax.fill_between(
            [0.0, 1.0, 2.0, 3.0],
            [0.5, 1.0, 1.5, 1.0],
            [1.5, 2.5, 3.0, 2.0],
        )
        .color(Color::TAB_BLUE)
        .alpha(0.3)
        .label("band");
        ax.plot([0.0, 1.0, 2.0, 3.0, 4.0], [0.5, 1.5, f64::NAN, 2.5, 3.5])
            .color(Color::TAB_ORANGE)
            .linewidth(2.0)
            .label("line");
        ax.set_title("PDF Check — O‘zbekcha")
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend(true);
    });

    let pdf = fig.render_pdf().unwrap();
    assert!(pdf.starts_with(b"%PDF-"));
    let trimmed = pdf.trim_ascii_end();
    assert!(trimmed.ends_with(b"%%EOF"));

    let raw_text = String::from_utf8_lossy(&pdf);
    assert!(
        raw_text.contains("/MediaBox [0 0 432 288]"),
        "expected exact 6x4 in MediaBox (432x288 pt)"
    );
    assert!(
        raw_text.contains("/ExtGState"),
        "expected /ExtGState for alpha"
    );
    assert!(
        raw_text.contains("/SMask"),
        "expected /SMask for transparent NaN imshow"
    );
    assert!(
        raw_text.contains("/Interpolate false"),
        "expected nearest /Interpolate false"
    );

    // Extract and inflate every FlateDecode stream, verifying the content stream has no NaN/inf.
    let mut pos = 0usize;
    let mut found_vector_content = false;
    while let Some(rel) = pdf[pos..].windows(6).position(|w| w == b"stream") {
        let s_start = pos + rel;
        let after = s_start + 6;
        let data_start = if pdf.get(after) == Some(&b'\r') && pdf.get(after + 1) == Some(&b'\n') {
            after + 2
        } else if pdf.get(after) == Some(&b'\n') {
            after + 1
        } else {
            pos = after;
            continue;
        };
        let header_lo = pdf[..s_start]
            .windows(3)
            .rposition(|w| w == b"obj")
            .unwrap_or(0);
        let header = &pdf[header_lo..s_start];
        let is_flate = header.windows(12).any(|w| w == b"/FlateDecode");
        let is_image = header.windows(6).any(|w| w == b"/Image");

        let end_rel = pdf[data_start..]
            .windows(9)
            .position(|w| w == b"endstream")
            .expect("unterminated PDF stream");
        let mut data_end = data_start + end_rel;
        if data_end > data_start && pdf[data_end - 1] == b'\n' {
            data_end -= 1;
        }
        if data_end > data_start && pdf[data_end - 1] == b'\r' {
            data_end -= 1;
        }

        if is_flate {
            let inflated = miniz_oxide::inflate::decompress_to_vec_zlib(&pdf[data_start..data_end])
                .expect("valid FlateDecode zlib stream");
            if !is_image {
                let content_str = String::from_utf8_lossy(&inflated);
                assert!(
                    !content_str.contains("NaN"),
                    "NaN leaked into PDF content stream"
                );
                assert!(
                    !content_str.contains("inf"),
                    "inf leaked into PDF content stream"
                );
                assert!(
                    !content_str.contains("Inf"),
                    "Inf leaked into PDF content stream"
                );
                if content_str.contains(" Do") && content_str.contains(" gs") {
                    found_vector_content = true;
                }
            }
        }
        pos = data_start + end_rel + 9;
    }

    assert!(
        found_vector_content,
        "expected inflated page content stream with Do and gs"
    );
}

#[test]
fn savefig_dispatches_png_svg_pdf_and_rejects_unknown_ext() {
    let fig = build_sample_figure();
    let dir = std::env::temp_dir().join(format!("mpl_rs_savefig_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let p_png = dir.join("out.png");
    let p_svg = dir.join("out.SVG");
    let p_pdf = dir.join("out.pdf");
    let p_bmp = dir.join("out.bmp");

    fig.savefig(&p_png).unwrap();
    fig.savefig(&p_svg).unwrap();
    fig.savefig(&p_pdf).unwrap();

    assert!(
        std::fs::read(&p_png)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );
    let svg = std::fs::read_to_string(&p_svg).unwrap();
    assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
    assert!(std::fs::read(&p_pdf).unwrap().starts_with(b"%PDF-"));

    let err = fig.savefig(&p_bmp).unwrap_err();
    assert!(matches!(err, mpl_rs::Error::Render(_)));

    let _ = std::fs::remove_dir_all(&dir);
}
