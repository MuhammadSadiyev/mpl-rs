use std::time::Instant;

use mpl_rs::{
    Color, Figure, LineStyle, RasterRenderer, SvgRenderer, SvgTextMode, TextEngine, compute_layout,
    draw_layout,
};

fn bench_scenario(name: &str, x: Vec<f64>, y: Vec<f64>, engine: &TextEngine, warm_first: bool) {
    let mut fig = Figure::new().size_inches(10.0, 5.0).dpi(150.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.plot(x, y)
            .color(Color::TAB_GREEN)
            .linewidth(1.0)
            .label(name);
        ax.set_title(name)
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend(true);
    });

    if warm_first {
        let _ = compute_layout(&fig, engine).unwrap();
    }

    let t0 = Instant::now();
    let layout = compute_layout(&fig, engine).unwrap();
    let t_layout = t0.elapsed();

    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let t1 = Instant::now();
    let mut raster = RasterRenderer::new(w, h, layout.dpi).unwrap();
    draw_layout(&fig, &layout, engine, &mut raster).unwrap();
    let t_raster = t1.elapsed();

    let t2 = Instant::now();
    let png_bytes = raster.encode_png().unwrap();
    let t_png = t2.elapsed();

    let t3 = Instant::now();
    let mut svg_r = SvgRenderer::new(layout.width_px, layout.height_px, layout.dpi)
        .unwrap()
        .with_text_mode(SvgTextMode::Text);
    draw_layout(&fig, &layout, engine, &mut svg_r).unwrap();
    let svg_str = svg_r.finish();
    let t_svg = t3.elapsed();

    println!(
        "{name:<24} | layout+decimate: {:>6.2} ms | rasterize: {:>6.2} ms | png_encode: {:>6.2} ms | total_png: {:>6.2} ms | svg: {:>6.2} ms | png={}B svg={}B",
        t_layout.as_secs_f64() * 1000.0,
        t_raster.as_secs_f64() * 1000.0,
        t_png.as_secs_f64() * 1000.0,
        (t_layout + t_raster + t_png).as_secs_f64() * 1000.0,
        t_svg.as_secs_f64() * 1000.0,
        png_bytes.len(),
        svg_str.len(),
    );
}

fn main() -> Result<(), mpl_rs::Error> {
    let engine = TextEngine::bundled();

    // 1. Generate 1x2 smoke figure (NaN gaps + 1M monotonic M4).
    let x: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let y1: Vec<f64> = x.iter().map(|&t| t.sin()).collect();
    let y2: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if (80..100).contains(&i) {
                f64::NAN
            } else {
                t.cos()
            }
        })
        .collect();
    let big_x: Vec<f64> = (0..1_000_000).map(|i| i as f64).collect();
    let big_y: Vec<f64> = big_x
        .iter()
        .map(|&t| (t * 0.001).sin() + 0.15 * (t * 0.017).cos())
        .collect();

    let mut fig = Figure::new().size_inches(12.0, 4.8).dpi(150.0);
    let ax1 = fig.add_subplot(1, 2, 1);
    let ax2 = fig.add_subplot(1, 2, 2);

    fig.with_axes(ax1, |ax| {
        ax.plot(&x, &y1)
            .color(Color::TAB_BLUE)
            .linewidth(1.8)
            .label("sin(x)");
        ax.plot(&x, &y2)
            .color(Color::TAB_ORANGE)
            .linestyle(LineStyle::Dashed)
            .label("cos(x) + NaN");
        ax.set_title("NaN uzilishlar")
            .set_xlabel("X")
            .set_ylabel("Qiymat")
            .grid(true)
            .legend(true);
    });
    fig.with_axes(ax2, |ax| {
        ax.plot(big_x, big_y)
            .color(Color::TAB_GREEN)
            .linewidth(1.0)
            .label("1M nuqta");
        ax.set_title("1M nuqta (M4)")
            .set_xlabel("Indeks")
            .grid(true)
            .legend(true);
    });

    fig.axes_mut(ax1).set_ylim(-1.4, 1.4);
    fig.axes_mut(ax2).set_ylabel("Amplituda");

    fig.save_png("out.png")?;
    fig.save_svg("out.svg")?;
    let t_pdf0 = Instant::now();
    fig.save_pdf("out.pdf")?;
    let t_pdf = t_pdf0.elapsed();
    let png_size = std::fs::metadata("out.png")?.len();
    let svg_size = std::fs::metadata("out.svg")?.len();
    let pdf_size = std::fs::metadata("out.pdf")?.len();
    println!(
        "Saved out.png ({png_size} bytes), out.svg ({svg_size} bytes), and out.pdf ({pdf_size} bytes, {:.2} ms)\n",
        t_pdf.as_secs_f64() * 1000.0
    );

    // 2. Three-phase timing breakdown across 100K, 1M monotonic (cold & warm), and 1M non-monotonic.
    let x_100k: Vec<f64> = (0..100_000).map(|i| i as f64).collect();
    let y_100k: Vec<f64> = x_100k.iter().map(|&t| (t * 0.005).sin()).collect();
    bench_scenario("100K monotonic (warm)", x_100k, y_100k, &engine, true);

    let x_1m_cold: Vec<f64> = (0..1_000_000).map(|i| i as f64).collect();
    let y_1m_cold: Vec<f64> = x_1m_cold.iter().map(|&t| (t * 0.001).sin()).collect();
    bench_scenario("1M monotonic (cold)", x_1m_cold, y_1m_cold, &engine, false);

    let x_1m_warm: Vec<f64> = (0..1_000_000).map(|i| i as f64).collect();
    let y_1m_warm: Vec<f64> = x_1m_warm.iter().map(|&t| (t * 0.001).sin()).collect();
    bench_scenario("1M monotonic (warm)", x_1m_warm, y_1m_warm, &engine, true);

    let x_nonmono: Vec<f64> = (0..1_000_000)
        .map(|i| (i as f64 * 0.000_73).sin())
        .collect();
    let y_nonmono: Vec<f64> = (0..1_000_000)
        .map(|i| (i as f64 * 0.001_17).cos())
        .collect();
    bench_scenario(
        "1M non-monotonic (warm)",
        x_nonmono,
        y_nonmono,
        &engine,
        true,
    );

    Ok(())
}
