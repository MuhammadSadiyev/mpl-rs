"""Honest head-to-head headless benchmark: Matplotlib (Agg/SVG/PDF OO API) vs mpl_rs (PyO3)."""

import gc
import io
import os
from pathlib import Path
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.backends.backend_pdf import FigureCanvasPdf  # noqa: E402
from matplotlib.backends.backend_svg import FigureCanvasSVG  # noqa: E402
from matplotlib.figure import Figure as MplFigure  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import mpl_rs  # noqa: E402


def bench(fn, warmup=2, runs=7):
    gc.collect()
    out = None
    for _ in range(warmup):
        out = fn()
    gc.collect()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    median_ms = statistics.median(times)
    iqr_ms = float(np.percentile(times, 75) - np.percentile(times, 25))
    size = len(out) if isinstance(out, (bytes, str)) else sum(len(b) for b in out)
    return median_ms, iqr_ms, size, out


def make_canvas(fig, fmt):
    if fmt == "png":
        return FigureCanvasAgg(fig)
    if fmt == "svg":
        return FigureCanvasSVG(fig)
    return FigureCanvasPdf(fig)


def canvas_print(canvas, fmt):
    buf = io.BytesIO()
    if fmt == "png":
        canvas.print_png(buf)
    elif fmt == "svg":
        canvas.print_svg(buf)
    else:
        canvas.print_pdf(buf)
    return buf.getvalue()


def save_side_by_side(left_bytes: bytes, right_bytes: bytes, left_title: str, right_title: str, out_path: Path):
    left = Image.open(io.BytesIO(left_bytes)).convert("RGB")
    right = Image.open(io.BytesIO(right_bytes)).convert("RGB")
    header_h = 44
    gap = 12
    h = max(left.height, right.height)
    total_w = left.width + gap + right.width
    sheet = Image.new("RGB", (total_w, h + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype(str(out_path.parent.parent.parent / "assets" / "fonts" / "DejaVuSans.ttf"), 22)
    except OSError:
        font = ImageFont.load_default()

    draw.text((left.width // 2, header_h // 2), left_title, fill=(20, 20, 20), font=font, anchor="mm")
    draw.text((left.width + gap + right.width // 2, header_h // 2), right_title, fill=(20, 20, 20), font=font, anchor="mm")
    draw.line([(left.width + gap // 2, 8), (left.width + gap // 2, h + header_h - 8)], fill=(210, 210, 210), width=2)

    sheet.paste(left, (0, header_h))
    sheet.paste(right, (left.width + gap, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)


def main():
    rng = np.random.default_rng(2026)
    dpi = 150.0
    ncpu = os.cpu_count() or 1
    assets_dir = Path(__file__).resolve().parent.parent / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Environment: matplotlib {matplotlib.__version__}, numpy {np.__version__}, CPUs={ncpu}, dpi={int(dpi)}, warmup=2, runs=7"
    )
    print(
        f"{'Scenario':<38} | {'MPL med (IQR)':>16} | {'RS med (IQR)':>16} | {'Speedup':>7} | {'MPL size':>10} | {'RS size':>10}"
    )
    print("-" * 112)

    def report(name, tm, iqrm, sm, tr, iqrr, sr):
        sp = tm / tr if tr > 0 else float("inf")
        mpl_col = f"{tm:7.2f} ({iqrm:5.2f})"
        rs_col = f"{tr:7.2f} ({iqrr:5.2f})"
        print(
            f"{name:<38} | {mpl_col:>16} | {rs_col:>16} | {sp:>6.1f}x | {sm:>9}B | {sr:>9}B"
        )

    sanity_checks = []

    # 1. 1M monotonic line — dedicated per-format warm Figure & canvas
    x_1m = np.arange(1_000_000, dtype=np.float64)
    y_1m = np.sin(x_1m * 0.001) + 0.15 * np.cos(x_1m * 0.017)

    def make_mpl_1m():
        fig = MplFigure(figsize=(10.0, 5.0), dpi=dpi)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(x_1m, y_1m, color="#2ca02c", linewidth=1.0, label="1M monotonic")
        ax.set_title("1M monotonic")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True)
        ax.legend()
        return fig

    def make_rs_1m():
        fig = mpl_rs.Figure(figsize=(10.0, 5.0), dpi=dpi)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(x_1m, y_1m, color="#2ca02c", linewidth=1.0, label="1M monotonic")
        ax.set_title("1M monotonic")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True)
        ax.legend("best")
        return fig

    for fmt in ("png", "svg", "pdf"):
        # Build + render (total)
        tm_tot, iqrm_tot, sm, out_mpl = bench(
            lambda fmt=fmt: canvas_print(make_canvas(make_mpl_1m(), fmt), fmt),
            warmup=2,
            runs=7,
        )
        tr_tot, iqrr_tot, sr, out_rs = bench(
            lambda fmt=fmt: (
                make_rs_1m().render_png()
                if fmt == "png"
                else make_rs_1m().render_svg()
                if fmt == "svg"
                else make_rs_1m().render_pdf()
            ),
            warmup=2,
            runs=7,
        )
        report(f"1M monotonic ({fmt.upper()}) [build+render]", tm_tot, iqrm_tot, sm, tr_tot, iqrr_tot, sr)

        # Dedicated warm figure & canvas per format (prevents cross-backend cache anomalies).
        warm_mpl = make_mpl_1m()
        warm_canvas = make_canvas(warm_mpl, fmt)
        warm_rs = make_rs_1m()

        tm_rnd, iqrm_rnd, sm2, _ = bench(
            lambda c=warm_canvas, fmt=fmt: canvas_print(c, fmt),
            warmup=2,
            runs=7,
        )
        tr_rnd, iqrr_rnd, sr2, _ = bench(
            lambda f=warm_rs, fmt=fmt: (
                f.render_png()
                if fmt == "png"
                else f.render_svg()
                if fmt == "svg"
                else f.render_pdf()
            ),
            warmup=2,
            runs=7,
        )
        report(f"1M monotonic ({fmt.upper()}) [render-only]", tm_rnd, iqrm_rnd, sm2, tr_rnd, iqrr_rnd, sr2)

        sanity_checks.append((f"MPL 1M {fmt.upper()}", tm_tot, tm_rnd))
        sanity_checks.append((f"RS 1M {fmt.upper()}", tr_tot, tr_rnd))

        if fmt == "png":
            save_side_by_side(
                out_mpl,
                out_rs,
                f"Matplotlib {matplotlib.__version__} (Agg)",
                "mpl-rs (Rust + PyO3)",
                assets_dir / "bench_1m_comparison.png",
            )

    # 2. 100K scatter + colorbar (PNG; PDF with rasterized=True)
    n_sc = 100_000
    sx = rng.normal(0.0, 1.0, n_sc)
    sy = rng.normal(0.0, 0.8, n_sc) + 0.35 * sx
    sv = np.hypot(sx, sy)
    ss = 6.0 + rng.random(n_sc) * 24.0

    for fmt, rast in (("png", False), ("pdf", True)):
        def mpl_sc(fmt=fmt, rast=rast):
            fig = MplFigure(figsize=(8.0, 5.5), dpi=dpi, layout="constrained")
            ax = fig.add_subplot(1, 1, 1)
            sc = ax.scatter(sx, sy, s=ss, c=sv, cmap="viridis", alpha=0.6, linewidths=0, rasterized=rast)
            fig.colorbar(sc, ax=ax, label="Radius")
            ax.set_title("Scatter 100K")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.grid(True)
            return canvas_print(make_canvas(fig, fmt), fmt)

        def rs_sc(fmt=fmt, rast=rast):
            fig = mpl_rs.Figure(figsize=(8.0, 5.5), dpi=dpi)
            ax = fig.add_subplot(1, 1, 1)
            ax.scatter(sx, sy, s=ss, c=sv, cmap="viridis", alpha=0.6, rasterized=rast)
            ax.colorbar(label="Radius")
            ax.set_title("Scatter 100K")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.grid(True)
            return fig.render_png() if fmt == "png" else fig.render_pdf()

        tm, iqrm, sm, _ = bench(mpl_sc, warmup=2, runs=7)
        tr, iqrr, sr, _ = bench(rs_sc, warmup=2, runs=7)
        label = "100K scatter+cb (PDF rast)" if rast else "100K scatter+cb (PNG)"
        report(label, tm, iqrm, sm, tr, iqrr, sr)

    # 3. 2x2 multi-panel scientific report (fair parity: constrained layout + same NaN bad_color)
    lx = np.linspace(0.0, 12.0, 121)
    ly = np.power(10.0, 0.25 * lx - 0.5)
    ly[52:62] = np.nan
    sc2_n = 20_000
    s2x = rng.normal(size=sc2_n)
    s2y = rng.normal(size=sc2_n) * 0.75 + 0.5 * s2x
    s2v = np.hypot(s2x, s2y)
    s2s = 5.0 + rng.random(sc2_n) * 20.0
    yy, xx = np.mgrid[-1:1:32j, -1:1:32j]
    hm = np.sin(xx * 2.4) * np.cos(yy * 2.2)
    hm[14:18, 14:18] = np.nan
    hs = rng.normal(size=20_000)
    pdf_x = np.linspace(-4.5, 4.5, 201)
    pdf_y = np.exp(-0.5 * pdf_x * pdf_x) / np.sqrt(2.0 * np.pi)

    cw_mpl = matplotlib.colormaps["coolwarm"].copy()
    cw_mpl.set_bad("#d8d8d8")

    def make_mpl_2x2(rast):
        fig = MplFigure(figsize=(13.0, 9.0), dpi=dpi, layout="constrained")
        a1 = fig.add_subplot(2, 2, 1)
        a1.fill_between(lx, ly * 0.5, ly * 2.0, color="#1f77b4", alpha=0.25, label="95% CI")
        a1.plot(lx, ly, color="#1f77b4", linewidth=2.0, label="exp growth")
        a1.axhline(10.0, color="#d62728", linestyle="--", label="Threshold")
        a1.set_yscale("log")
        a1.set_title("Log + Fill Between")
        a1.set_xlabel("Time (s)")
        a1.set_ylabel("Amplitude")
        a1.grid(True)
        a1.legend(loc="best")

        a2 = fig.add_subplot(2, 2, 2)
        sc = a2.scatter(s2x, s2y, s=s2s, c=s2v, cmap="viridis", alpha=0.6, linewidths=0, rasterized=rast)
        fig.colorbar(sc, ax=a2, label="Radius")
        a2.set_title("Scatter 20K")
        a2.set_xlabel("X")
        a2.set_ylabel("Y")
        a2.grid(True)

        a3 = fig.add_subplot(2, 2, 3)
        im = a3.imshow(hm, cmap=cw_mpl, vmin=-1.0, vmax=1.0, interpolation="nearest", origin="upper")
        fig.colorbar(im, ax=a3, label="Value")
        a3.set_title("Heatmap 32x32")
        a3.set_xlabel("Col")
        a3.set_ylabel("Row")

        a4 = fig.add_subplot(2, 2, 4)
        a4.hist(hs, bins="auto", density=True, color="#9467bd", alpha=0.65, edgecolor="white", label="Samples")
        a4.plot(pdf_x, pdf_y, color="#d62728", linewidth=2.0, label="N(0,1) PDF")
        a4.set_title("Histogram (density)")
        a4.set_xlabel("Z-score")
        a4.set_ylabel("Density")
        a4.grid(True)
        a4.legend(loc="best")
        return fig

    def make_rs_2x2(rast):
        fig = mpl_rs.Figure(figsize=(13.0, 9.0), dpi=dpi)
        a1 = fig.add_subplot(2, 2, 1)
        a1.fill_between(lx, ly * 0.5, ly * 2.0, color="#1f77b4", alpha=0.25, label="95% CI")
        a1.plot(lx, ly, color="#1f77b4", linewidth=2.0, label="exp growth")
        a1.axhline(10.0, color="#d62728", linestyle="--", label="Threshold")
        a1.set_yscale("log")
        a1.set_title("Log + Fill Between")
        a1.set_xlabel("Time (s)")
        a1.set_ylabel("Amplitude")
        a1.grid(True)
        a1.legend("best")

        a2 = fig.add_subplot(2, 2, 2)
        a2.scatter(s2x, s2y, s=s2s, c=s2v, cmap="viridis", alpha=0.6, rasterized=rast)
        a2.colorbar(label="Radius")
        a2.set_title("Scatter 20K")
        a2.set_xlabel("X")
        a2.set_ylabel("Y")
        a2.grid(True)

        a3 = fig.add_subplot(2, 2, 3)
        a3.imshow(hm, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest", origin="upper", bad_color="#d8d8d8")
        a3.colorbar(label="Value")
        a3.set_title("Heatmap 32x32")
        a3.set_xlabel("Col")
        a3.set_ylabel("Row")

        a4 = fig.add_subplot(2, 2, 4)
        a4.hist(hs, bins="auto", density=True, color="#9467bd", alpha=0.65, edgecolor="white", label="Samples")
        a4.plot(pdf_x, pdf_y, color="#d62728", linewidth=2.0, label="N(0,1) PDF")
        a4.set_title("Histogram (density)")
        a4.set_xlabel("Z-score")
        a4.set_ylabel("Density")
        a4.grid(True)
        a4.legend("best")
        return fig

    for fmt, rast in (("png", False), ("pdf", True)):
        tm, iqrm, sm, out_mpl = bench(
            lambda fmt=fmt, rast=rast: canvas_print(make_canvas(make_mpl_2x2(rast), fmt), fmt),
            warmup=2,
            runs=7,
        )
        tr, iqrr, sr, out_rs = bench(
            lambda fmt=fmt, rast=rast: (
                make_rs_2x2(rast).render_png() if fmt == "png" else make_rs_2x2(rast).render_pdf()
            ),
            warmup=2,
            runs=7,
        )
        label = "2x2 report (PDF rast)" if rast else "2x2 report (PNG)"
        report(label, tm, iqrm, sm, tr, iqrr, sr)
        if fmt == "png":
            save_side_by_side(
                out_mpl,
                out_rs,
                'Matplotlib (layout="constrained")',
                "mpl-rs (2-pass auto-layout)",
                assets_dir / "bench_2x2_comparison.png",
            )

    # 4. Batch 24 charts — 1-thread sequential vs multi-thread parallel (GIL-free Rayon)
    bx = np.linspace(0.0, 20.0, 50_000, dtype=np.float64)
    bys = [np.sin(bx + i * 0.3) + 0.1 * np.cos(bx * 7.0) for i in range(24)]

    def mpl_batch():
        out = []
        for i, y in enumerate(bys):
            fig = MplFigure(figsize=(6.0, 4.0), dpi=dpi)
            ax = fig.add_subplot(1, 1, 1)
            ax.plot(bx, y, color="#1f77b4", linewidth=1.2, label=f"Series {i}")
            ax.set_title(f"Batch Chart {i}")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.grid(True)
            ax.legend()
            out.append(canvas_print(FigureCanvasAgg(fig), "png"))
        return out

    def rs_batch_seq():
        out = []
        for i, y in enumerate(bys):
            fig = mpl_rs.Figure(figsize=(6.0, 4.0), dpi=dpi)
            ax = fig.add_subplot(1, 1, 1)
            ax.plot(bx, y, color="#1f77b4", linewidth=1.2, label=f"Series {i}")
            ax.set_title(f"Batch Chart {i}")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.grid(True)
            ax.legend("best")
            out.append(fig.render_png())
        return out

    def rs_batch_par():
        figs = []
        for i, y in enumerate(bys):
            fig = mpl_rs.Figure(figsize=(6.0, 4.0), dpi=dpi)
            ax = fig.add_subplot(1, 1, 1)
            ax.plot(bx, y, color="#1f77b4", linewidth=1.2, label=f"Series {i}")
            ax.set_title(f"Batch Chart {i}")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.grid(True)
            ax.legend("best")
            figs.append(fig)
        return mpl_rs.render_batch_png(figs)

    tm_b, iqrm_b, sm_b, _ = bench(mpl_batch, warmup=2, runs=5)
    tr_seq, iqrr_seq, sr_seq, _ = bench(rs_batch_seq, warmup=2, runs=5)
    tr_par, iqrr_par, sr_par, _ = bench(rs_batch_par, warmup=2, runs=5)
    report("Batch 24x50K (1-thread seq, PNG)", tm_b, iqrm_b, sm_b, tr_seq, iqrr_seq, sr_seq)
    report(f"Batch 24x50K (parallel {ncpu} cores, PNG)", tm_b, iqrm_b, sm_b, tr_par, iqrr_par, sr_par)

    # 5. PNG compression preset comparison on 2x2 report (warm Figure)
    print("\nPNG compression comparison (2x2 report, RGB-24, warm Figure):")
    warm_2x2 = make_rs_2x2(False)
    preset_sizes = {}
    for preset in ("fast", "balanced", "best"):
        t_ms, iqr_ms, sz, _ = bench(
            lambda p=preset: warm_2x2.render_png(compression=p),
            warmup=2,
            runs=7,
        )
        preset_sizes[preset] = sz
        print(f"  {preset:<10} : {t_ms:>7.2f} ms (IQR {iqr_ms:5.2f} ms) | {sz:>9} B")
    assert preset_sizes["balanced"] < preset_sizes["fast"], (
        f"balanced ({preset_sizes['balanced']}) >= fast ({preset_sizes['fast']})"
    )
    assert preset_sizes["best"] < preset_sizes["fast"], (
        f"best ({preset_sizes['best']}) >= fast ({preset_sizes['fast']})"
    )

    # 6. Automatic sanity check: build+render >= render-only * 0.90
    print("\nSanity check (build+render >= render-only * 0.90):")
    failed = []
    for name, t_tot, t_rnd in sanity_checks:
        ratio = t_tot / t_rnd if t_rnd > 0 else float("inf")
        ok = t_tot >= t_rnd * 0.90
        status = "OK" if ok else "WARN"
        print(f"  [{status}] {name:<14} : total={t_tot:7.2f}ms, render-only={t_rnd:7.2f}ms (ratio={ratio:.2f}x)")
        if not ok:
            failed.append((name, t_tot, t_rnd, ratio))
    if failed:
        print(f"[SANITY CHECK] WARNING: {len(failed)} pair(s) showed jitter/anomaly: {failed}")
    else:
        print("[SANITY CHECK] PASS")

    print(f"\nSaved side-by-side comparison PNGs to: {assets_dir}")
    plt.close("all")


if __name__ == "__main__":
    main()
