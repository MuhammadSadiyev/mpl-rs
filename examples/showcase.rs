use std::f64::consts::TAU;
use std::time::Instant;

use mpl_rs::{
    Bins, Color, Colormap, Figure, HAlign, ImageOrigin, Interpolation, LegendLoc, LineStyle,
    Marker, Normalize, RasterRenderer, SvgTextMode, TextEngine, VAlign, compute_layout,
    draw_layout,
};

/// Deterministic xorshift64 PRNG (zero extra dependencies, fully reproducible).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn bench_scatter(n: usize, engine: &TextEngine) {
    let mut rng = Rng(0x00C0_FFEE_1234_5678 + n as u64);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let mut s = Vec::with_capacity(n);
    for _ in 0..n {
        let gx = rng.next_normal();
        let gy = rng.next_normal() * 0.8 + gx * 0.35;
        x.push(gx);
        y.push(gy);
        v.push((gx * gx + gy * gy).sqrt());
        s.push(6.0 + (rng.next_f64() * 24.0));
    }

    let mut fig = Figure::new().size_inches(8.0, 5.5).dpi(150.0);
    let ax = fig.add_subplot(1, 1, 1);
    let label = format!("{n} pts");
    fig.with_axes(ax, |ax| {
        ax.scatter(x, y)
            .marker(Marker::Circle)
            .values(v)
            .sizes(s)
            .colormap(Colormap::viridis())
            .norm(Normalize::linear())
            .alpha(0.6)
            .label(label.clone());
        ax.set_title(format!("Scatter ({n} points)"))
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend_loc(LegendLoc::Best);
    });

    // Warm up lazy DataSeries stats once.
    let _ = compute_layout(&fig, engine).unwrap();

    let t0 = Instant::now();
    let layout = compute_layout(&fig, engine).unwrap();
    let d_layout = t0.elapsed();

    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let t1 = Instant::now();
    let mut raster = RasterRenderer::new(w, h, layout.dpi).unwrap();
    draw_layout(&fig, &layout, engine, &mut raster).unwrap();
    let d_raster = t1.elapsed();

    let t2 = Instant::now();
    let png = raster.encode_png().unwrap();
    let d_png = t2.elapsed();

    println!(
        "scatter {:>6} pts | layout: {:>6.2} ms | rasterize: {:>6.2} ms | png_encode: {:>6.2} ms | total: {:>6.2} ms | png={}B",
        n,
        d_layout.as_secs_f64() * 1000.0,
        d_raster.as_secs_f64() * 1000.0,
        d_png.as_secs_f64() * 1000.0,
        (d_layout + d_raster + d_png).as_secs_f64() * 1000.0,
        png.len()
    );
}

fn main() -> Result<(), mpl_rs::Error> {
    let engine = TextEngine::bundled();
    // Asymmetric 2x3 spanning GridSpec layout.
    let mut fig = Figure::new().size_inches(14.0, 9.0).dpi(150.0);

    let ax_log = fig.add_subplot_span(2, 3, 0..1, 0..2);
    let ax_img = fig.add_subplot_span(2, 3, 0..1, 2..3);
    let ax_scat = fig.add_subplot_span(2, 3, 1..2, 0..1);
    let ax_hist = fig.add_subplot_span(2, 3, 1..2, 1..3);

    // 1. Top-left span (0..1, 0..2): Log Y Line2D + fill_between (NaN gap) + axhline + LegendLoc::Best.
    let lx: Vec<f64> = (0..=120).map(|i| i as f64 * 0.1).collect();
    let ly_mean: Vec<f64> = lx
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if (52..62).contains(&i) {
                f64::NAN
            } else {
                10.0_f64.powf(0.25 * t - 0.5)
            }
        })
        .collect();
    let ly_lo: Vec<f64> = ly_mean.iter().map(|&v| v * 0.5).collect();
    let ly_hi: Vec<f64> = ly_mean.iter().map(|&v| v * 2.0).collect();

    fig.with_axes(ax_log, |ax| {
        ax.fill_between(&lx, &ly_lo, &ly_hi)
            .color(Color::TAB_BLUE)
            .alpha(0.25)
            .label("95% CI");
        ax.plot(&lx, &ly_mean)
            .color(Color::TAB_BLUE)
            .linewidth(2.0)
            .label("exp growth");
        ax.axhline(10.0)
            .color(Color::TAB_RED)
            .linestyle(LineStyle::Dashed)
            .linewidth(1.5)
            .label("Threshold = 10");
        ax.set_yscale_log()
            .set_title("Log Scale + Fill Between + axhline (Best legend)")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude")
            .grid(true)
            .legend_loc(LegendLoc::Best);
    });

    // 2. Top-right (0..1, 2..3): 24x24 imshow heatmap (coolwarm, NaN block) + Colorbar + text annotation.
    let rows = 24usize;
    let cols = 24usize;
    let mut grid = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let y = (r as f64 / (rows - 1) as f64) * 2.0 - 1.0;
        for c in 0..cols {
            let x = (c as f64 / (cols - 1) as f64) * 2.0 - 1.0;
            if (10..13).contains(&r) && (10..13).contains(&c) {
                grid.push(f64::NAN);
            } else {
                let v = (x * 2.4).sin() * (y * 2.2).cos();
                grid.push(v.clamp(-1.0, 1.0));
            }
        }
    }

    fig.with_axes(ax_img, |ax| {
        ax.imshow(grid, rows, cols)
            .colormap(Colormap::coolwarm())
            .norm(Normalize::linear_bounds(-1.0, 1.0))
            .interpolation(Interpolation::Nearest)
            .origin(ImageOrigin::Upper)
            .bad_color(Color::rgb(0xD8, 0xD8, 0xD8));
        ax.text(11.0, 11.0, "NaN")
            .color(Color::BLACK)
            .fontsize(8.5)
            .ha(HAlign::Center)
            .va(VAlign::Center);
        ax.colorbar().label("Value");
        ax.set_title("Heatmap (coolwarm, NaN)")
            .set_xlabel("Col")
            .set_ylabel("Row");
    });

    // 3. Bottom-left (1..2, 0..1): 50K viridis scatter (alpha = 0.6) + Colorbar.
    let n_scat = 50_000usize;
    let mut rng = Rng(0xDEAD_BEEF_1234);
    let mut sx = Vec::with_capacity(n_scat);
    let mut sy = Vec::with_capacity(n_scat);
    let mut sv = Vec::with_capacity(n_scat);
    let mut ss = Vec::with_capacity(n_scat);
    for _ in 0..n_scat {
        let px = rng.next_normal();
        let py = rng.next_normal() * 0.75 + px * 0.5;
        sx.push(px);
        sy.push(py);
        sv.push((px * px + py * py).sqrt());
        ss.push(5.0 + rng.next_f64() * 20.0);
    }

    fig.with_axes(ax_scat, |ax| {
        ax.scatter(sx, sy)
            .marker(Marker::Circle)
            .values(sv)
            .sizes(ss)
            .colormap(Colormap::viridis())
            .norm(Normalize::linear())
            .alpha(0.6)
            .rasterized(true);
        ax.colorbar().label("Radius");
        ax.set_title("Scatter 50K (viridis)")
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true);
    });

    // 4. Bottom-right span (1..2, 1..3): Histogram (Auto, density) + Gaussian PDF + axvline + Best legend.
    let mut rng_h = Rng(0xABCD_EF01_9876);
    let samples: Vec<f64> = (0..20_000).map(|_| rng_h.next_normal()).collect();
    let sample_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let pdf_x: Vec<f64> = (0..=200).map(|i| -4.5 + i as f64 * 0.045).collect();
    let inv_sqrt_2pi = 1.0 / TAU.sqrt();
    let pdf_y: Vec<f64> = pdf_x
        .iter()
        .map(|&t| inv_sqrt_2pi * (-0.5 * t * t).exp())
        .collect();

    fig.with_axes(ax_hist, |ax| {
        ax.hist(&samples, Bins::Auto, true)
            .color(Color::TAB_PURPLE)
            .alpha(0.65)
            .edgecolor(Color::WHITE)
            .edgewidth(0.6)
            .label("Samples (n=20K)");
        ax.plot(pdf_x, pdf_y)
            .color(Color::TAB_RED)
            .linewidth(2.0)
            .zorder(3.0)
            .label("N(0, 1) PDF");
        ax.axvline(sample_mean)
            .color(Color::BLACK)
            .linestyle(LineStyle::Dashed)
            .linewidth(1.4)
            .zorder(3.2)
            .label("Sample mean");
        ax.set_title("Histogram (Auto, density) + Mean Line")
            .set_xlabel("Z-score")
            .set_ylabel("Density")
            .grid(true)
            .legend_loc(LegendLoc::Best);
    });

    let t0 = Instant::now();
    let png = fig.render_png_bytes(&engine)?;
    let t_png = t0.elapsed();
    let t1 = Instant::now();
    let svg = fig.render_svg_string(&engine, SvgTextMode::Text)?;
    let t_svg = t1.elapsed();
    let t2 = Instant::now();
    let pdf = fig.render_pdf()?;
    let t_pdf = t2.elapsed();

    std::fs::write("out_showcase.png", &png)?;
    std::fs::write("out_showcase.svg", svg.as_bytes())?;
    std::fs::write("out_showcase.pdf", &pdf)?;
    println!(
        "Saved out_showcase.png ({} B, {:.2} ms), out_showcase.svg ({} B, {:.2} ms), and out_showcase.pdf ({} B, {:.2} ms)\n",
        png.len(),
        t_png.as_secs_f64() * 1000.0,
        svg.len(),
        t_svg.as_secs_f64() * 1000.0,
        pdf.len(),
        t_pdf.as_secs_f64() * 1000.0
    );

    bench_scatter(50_000, &engine);
    bench_scatter(100_000, &engine);

    Ok(())
}
