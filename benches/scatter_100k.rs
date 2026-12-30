use std::f64::consts::TAU;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use mpl_rs::{
    Colormap, Figure, LegendLoc, Marker, Normalize, RasterRenderer, TextEngine, compute_layout,
    draw_layout,
};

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

fn make_scatter_fig(n: usize) -> Figure {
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
        s.push(6.0 + rng.next_f64() * 24.0);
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
            .label(label);
        ax.set_title(format!("Scatter ({n} points)"))
            .set_xlabel("X")
            .set_ylabel("Y")
            .grid(true)
            .legend_loc(LegendLoc::Best);
    });
    fig
}

fn bench_scatter_group(c: &mut Criterion, name: &str, n: usize, engine: &TextEngine) {
    let fig = make_scatter_fig(n);
    // Warm up lazy DataSeries stats once.
    let layout = compute_layout(&fig, engine).unwrap();
    let w = layout.width_px.round() as u32;
    let h = layout.height_px.round() as u32;
    let mut raster = RasterRenderer::new(w, h, layout.dpi).unwrap();
    draw_layout(&fig, &layout, engine, &mut raster).unwrap();

    let mut group = c.benchmark_group(name);
    group.sample_size(20);
    group.bench_function("layout", |b| {
        b.iter(|| black_box(compute_layout(black_box(&fig), black_box(engine)).unwrap()))
    });
    group.bench_function("rasterize", |b| {
        b.iter(|| {
            let mut r = RasterRenderer::new(w, h, layout.dpi).unwrap();
            draw_layout(
                black_box(&fig),
                black_box(&layout),
                black_box(engine),
                &mut r,
            )
            .unwrap();
            black_box(r);
        })
    });
    group.bench_function("png_encode", |b| {
        b.iter(|| black_box(raster.encode_png().unwrap()))
    });
    group.finish();
}

fn bench_scatter(c: &mut Criterion) {
    let engine = TextEngine::bundled();
    bench_scatter_group(c, "scatter_50k", 50_000, &engine);
    bench_scatter_group(c, "scatter_100k", 100_000, &engine);
}

criterion_group!(benches, bench_scatter);
criterion_main!(benches);
