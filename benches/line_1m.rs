use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use mpl_rs::{Color, Figure, RasterRenderer, TextEngine, compute_layout, draw_layout};

fn make_fig(x: Vec<f64>, y: Vec<f64>, title: &str) -> Figure {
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
    fig
}

fn bench_line_1m(c: &mut Criterion) {
    let engine = TextEngine::bundled();

    let x_mono: Vec<f64> = (0..1_000_000).map(|i| i as f64).collect();
    let y_mono: Vec<f64> = x_mono.iter().map(|&t| (t * 0.001).sin()).collect();
    let fig_mono = make_fig(x_mono, y_mono, "1M monotonic");
    // Prime cached stats once so benchmark measures steady-state render cost.
    let layout_mono = compute_layout(&fig_mono, &engine).unwrap();
    let mut raster_mono = RasterRenderer::new(
        layout_mono.width_px.round() as u32,
        layout_mono.height_px.round() as u32,
        layout_mono.dpi,
    )
    .unwrap();
    draw_layout(&fig_mono, &layout_mono, &engine, &mut raster_mono).unwrap();

    let mut g_mono = c.benchmark_group("line_1m_monotonic");
    g_mono.sample_size(20);
    g_mono.bench_function("layout_decimate", |b| {
        b.iter(|| black_box(compute_layout(black_box(&fig_mono), black_box(&engine)).unwrap()))
    });
    g_mono.bench_function("rasterize", |b| {
        b.iter(|| {
            let mut r = RasterRenderer::new(
                layout_mono.width_px.round() as u32,
                layout_mono.height_px.round() as u32,
                layout_mono.dpi,
            )
            .unwrap();
            draw_layout(
                black_box(&fig_mono),
                black_box(&layout_mono),
                black_box(&engine),
                &mut r,
            )
            .unwrap();
            black_box(r);
        })
    });
    g_mono.bench_function("png_encode", |b| {
        b.iter(|| black_box(raster_mono.encode_png().unwrap()))
    });
    g_mono.finish();

    let x_nm: Vec<f64> = (0..1_000_000)
        .map(|i| (i as f64 * 0.000_73).sin())
        .collect();
    let y_nm: Vec<f64> = (0..1_000_000)
        .map(|i| (i as f64 * 0.001_17).cos())
        .collect();
    let fig_nm = make_fig(x_nm, y_nm, "1M non-monotonic");
    let layout_nm = compute_layout(&fig_nm, &engine).unwrap();
    let mut raster_nm = RasterRenderer::new(
        layout_nm.width_px.round() as u32,
        layout_nm.height_px.round() as u32,
        layout_nm.dpi,
    )
    .unwrap();
    draw_layout(&fig_nm, &layout_nm, &engine, &mut raster_nm).unwrap();

    let mut g_nm = c.benchmark_group("line_1m_non_monotonic");
    g_nm.sample_size(20);
    g_nm.bench_function("layout_decimate", |b| {
        b.iter(|| black_box(compute_layout(black_box(&fig_nm), black_box(&engine)).unwrap()))
    });
    g_nm.bench_function("rasterize", |b| {
        b.iter(|| {
            let mut r = RasterRenderer::new(
                layout_nm.width_px.round() as u32,
                layout_nm.height_px.round() as u32,
                layout_nm.dpi,
            )
            .unwrap();
            draw_layout(
                black_box(&fig_nm),
                black_box(&layout_nm),
                black_box(&engine),
                &mut r,
            )
            .unwrap();
            black_box(r);
        })
    });
    g_nm.bench_function("png_encode", |b| {
        b.iter(|| black_box(raster_nm.encode_png().unwrap()))
    });
    g_nm.finish();
}

criterion_group!(benches, bench_line_1m);
criterion_main!(benches);
