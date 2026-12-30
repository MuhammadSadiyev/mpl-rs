# mpl-rs

High-performance static 2D scientific plotting engine in pure Rust (`PNG`, `SVG`, `PDF`) with GIL-free Python/NumPy bindings.

![mpl-rs 2x3 scientific showcase](https://raw.githubusercontent.com/MuhammadSadiyev/mpl-rs/v0.1.0/docs/assets/showcase.png)

## Quickstart

### Python (`pip install` / `maturin develop`)

```python
import numpy as np
import mpl_rs

x = np.linspace(0.0, 10.0, 100_000)
fig, ax = mpl_rs.subplots(1, 1, figsize=(8.0, 5.0), dpi=150.0)
ax.plot(x, np.sin(x), color="tab:blue", linewidth=1.2, label="sin(x)")
ax.set_title("Fast static plot")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.grid(True)
ax.legend("best")
fig.savefig("out.png")  # also supports .svg and .pdf
```

### Rust

```rust
use mpl_rs::{Color, Figure};

fn main() -> mpl_rs::Result<()> {
    let x: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.001).collect();
    let y: Vec<f64> = x.iter().map(|&v| v.sin()).collect();
    let mut fig = Figure::new().size_inches(8.0, 5.0).dpi(150.0);
    let ax = fig.add_subplot(1, 1, 1);
    fig.with_axes(ax, |ax| {
        ax.plot(x, y).color(Color::TAB_BLUE).label("sin(x)");
        ax.set_title("Fast static plot").set_xlabel("X").set_ylabel("Y").grid(true).legend(true);
    });
    fig.savefig("out.png")
}
```

## Benchmarks

Measured with [`benchmarks/vs_matplotlib.py`](https://github.com/MuhammadSadiyev/mpl-rs/blob/v0.1.0/benchmarks/vs_matplotlib.py) on **Intel Core i5-13420H** (8 cores / 12 logical CPUs), **Windows 11 Pro** (`matplotlib 3.11.2`, `numpy 2.6.0`, `dpi=150`, `warmup=2`, `runs=7` with `gc.collect()`):

| Scenario | Matplotlib med (IQR) | `mpl-rs` med (IQR) | Speedup | MPL size | RS size |
|---|---:|---:|---:|---:|---:|
| `1M monotonic (PNG) [build+render]` | 1654.26 (41.77) ms | 57.27 (5.68) ms | **28.9×** | 157,655 B | 572,478 B |
| `1M monotonic (PNG) [render-only]` | 1547.37 (34.60) ms | 44.99 (2.74) ms | **34.4×** | 157,655 B | 572,478 B |
| `1M monotonic (SVG) [build+render]` | 1459.12 (40.25) ms | 23.73 (2.37) ms | **61.5×** | 263,752 B | 69,440 B |
| `1M monotonic (SVG) [render-only]` | 1343.53 (49.48) ms | **9.22** (1.38) ms | **145.7×** | 263,752 B | 69,440 B |
| `1M monotonic (PDF) [build+render]` | 1463.77 (33.91) ms | 24.90 (1.48) ms | **58.8×** | 99,984 B | 58,297 B |
| `1M monotonic (PDF) [render-only]` | 1256.57 (161.95) ms | **10.66** (1.11) ms | **117.9×** | 99,984 B | 58,297 B |
| `100K scatter+cb (PNG)` | 1880.16 (64.71) ms | 129.36 (10.78) ms | **14.5×** | 374,950 B | 430,954 B |
| `100K scatter+cb (PDF rast)` | 2165.18 (169.93) ms | 174.43 (42.87) ms | **12.4×** | 279,887 B | 448,398 B |
| `2×2 report (PNG)` | 2008.58 (193.04) ms | 106.11 (15.42) ms | **18.9×** | 375,001 B | 591,554 B |
| `2×2 report (PDF rast)` | 1956.96 (311.10) ms | 50.90 (6.18) ms | **38.4×** | 198,479 B | 336,909 B |
| `Batch 24×50K (1-thread seq, PNG)` | 5004.85 (229.30) ms | 219.73 (0.82) ms | **22.8×** | 1,162,995 B | 2,746,559 B |
| `Batch 24×50K (parallel 12 cores, PNG)` | 5004.85 (229.30) ms | **85.62** (4.43) ms | **58.5×** | 1,162,995 B | 2,746,559 B |

**PNG compression presets (`2×2 report`, RGB-24, warm `Figure`):**

| Preset | Filter + Deflate | Median (IQR) | File size |
|---|---|---:|---:|
| `fast` (default) | `Filter::Up` + `fdeflate` | 73.02 (6.82) ms | 591,554 B |
| `balanced` | `Filter::Adaptive` + level 6 | 160.64 (6.27) ms | **283,578 B** |
| `best` | `Filter::Adaptive` + level 9 | 368.89 (113.78) ms | 285,462 B |

> **Methodology:** `mpl-rs` applies M4 per-column extrema decimation (preserving exact visual peaks and `NaN` gaps) rather than Matplotlib's chunked path simplification, and Matplotlib uses `layout="constrained"` with matching `NaN` `bad_color="#d8d8d8"` on the `2×2` report for overlap-free parity. `PngCompression::Fast` (`Filter::Up` + `fdeflate`) trades larger PNGs for lower latency, while `Balanced` (`Filter::Adaptive`, deflate level 6) produces a smaller PNG than Matplotlib (`283 KB` vs `375 KB`; `Best` at `miniz_oxide` level 9 is within `+0.7%` on this sparse plot).

### Side-by-Side Visual Comparison

![1M monotonic comparison: Matplotlib vs mpl-rs](https://raw.githubusercontent.com/MuhammadSadiyev/mpl-rs/v0.1.0/docs/assets/bench_1m_comparison.png)

![2x2 report comparison: Matplotlib constrained vs mpl-rs 2-pass auto-layout](https://raw.githubusercontent.com/MuhammadSadiyev/mpl-rs/v0.1.0/docs/assets/bench_2x2_comparison.png)

## v0.1 Scope & Non-Goals

| Category | Status in `v0.1.0` |
|---|---|
| Static export backends | `PNG` (RGB-24 opaque / RGBA-32 translucent), `SVG` (`<text>` or glyph paths), `PDF` (Flate, `/ExtGState`, `/SMask`, vector paths) |
| Plot types | `plot`, `scatter` (optional `rasterized=True`), `bar`, `barh` (category labels, sticky zero), `fill_between`, `hist` (`Auto`/FD/Sturges, density), `imshow` (`Nearest`/`Bilinear`, `NaN` `bad_color`), `axhline`, `axvline`, `text` |
| Layout & styling | 2-pass collision-free auto-layout, `add_subplot_span`, `suptitle`, `Colorbar`, `LegendLoc::Best` (`64×48` grid), custom ticks (`set_xticks`/`set_yticks`), `Linear`/`Log` scales, 5 colormaps (`viridis`, `plasma`, `inferno`, `coolwarm`, `RdBu`) |
| Performance | `f64` transforms, M4 per-column decimation + subpixel dedup, opaque polyline fast-path, stamp-cached scatter, GIL-free Rayon batch rendering (`render_batch_png`) |
| Python DX | NumPy fast-path (`as_slice()`), Fortran/strided 2D safety, `subplots()`, Jupyter `_repr_png_()` / `_repr_svg_()`, PEP 561 `.pyi` + `py.typed` |
| Interactive GUI / widgets (`winit`/`wgpu`) | Non-goal (out of scope) |
| 3D plots & animations | Non-goal (out of scope) |
| TeX / Mathtext engine | Non-goal for `v0.1` |
| Polar / geospatial projections & `.mplstyle` | Non-goal for `v0.1` |
| Selectable embedded PDF fonts | Planned for `v0.2` (`v0.1` exports portable glyph outlines) |

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

Bundled font `assets/fonts/DejaVuSans.ttf` is distributed under the Bitstream Vera / DejaVu Fonts license; see [assets/fonts/LICENSE](assets/fonts/LICENSE).
