from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pytest

import mpl_rs


def test_all_plot_types_and_span_outputs(tmp_path: Path):
    fig = mpl_rs.Figure(figsize=(12.0, 8.0), dpi=120.0)
    ax_top = fig.add_subplot_span(2, 3, 0, 1, 0, 2)
    ax_img = fig.add_subplot_span(2, 3, 0, 1, 2, 3)
    ax_bar = fig.add_subplot_span(2, 3, 1, 2, 0, 1)
    ax_hist = fig.add_subplot_span(2, 3, 1, 2, 1, 3)

    x = np.linspace(0.0, 10.0, 200, dtype=np.float64)
    y = np.exp(0.2 * x)
    y[80:95] = np.nan
    ax_top.fill_between(x, y * 0.5, y * 1.5, color="tab:blue", alpha=0.25, label="CI")
    ax_top.plot(x, y, color="tab:blue", linewidth=1.8, linestyle="-", label="exp")
    ax_top.axhline(5.0, color="red", linestyle="--", label="thr")
    ax_top.set_yscale("log")
    ax_top.set_title("Log + Fill + NaN")
    ax_top.set_xlabel("X")
    ax_top.set_ylabel("Y")
    ax_top.grid(True)
    ax_top.legend("best")

    grid = np.linspace(-1.0, 1.0, 16 * 16, dtype=np.float64).reshape(16, 16)
    grid[6:9, 6:9] = np.nan
    ax_img.imshow(grid, cmap="coolwarm", vmin=-1.0, vmax=1.0, origin="upper", bad_color="#dddddd")
    ax_img.text(7.0, 7.0, "NaN", ha="center", va="center", fontsize=8.0)
    ax_img.colorbar(label="Val")
    ax_img.set_title("Heatmap")

    cats = np.array([1, 2, 3, 4], dtype=np.int64)
    vals = np.array([10.0, 25.0, 15.0, 30.0], dtype=np.float32)
    ax_bar.bar(cats, vals, width=0.6, color="#2ca02c", edgecolor="black", label="bars")
    ax_bar.set_title("Bar")
    ax_bar.legend()

    rng = np.random.default_rng(42)
    samples = rng.normal(0.0, 1.0, 5000)
    ax_hist.hist(samples, bins="auto", density=True, color="tab:purple", alpha=0.7, label="hist")
    ax_hist.axvline(float(np.mean(samples)), color="black", linestyle="--", label="mean")
    ax_hist.set_title("Hist")
    ax_hist.legend("best")

    png = fig.render_png()
    svg = fig.render_svg()
    pdf = fig.render_pdf()

    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert svg.startswith("<svg ") and svg.rstrip().endswith("</svg>")
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")

    p_png = tmp_path / "out.png"
    p_svg = tmp_path / "out.svg"
    p_pdf = tmp_path / "out.pdf"
    fig.save_png(str(p_png))
    fig.save_svg(str(p_svg))
    fig.save_pdf(str(p_pdf))
    assert p_png.read_bytes() == png
    assert p_svg.read_text(encoding="utf-8") == svg
    assert p_pdf.read_bytes() == pdf


def test_numpy_dtypes_non_contiguous_and_lists():
    fig = mpl_rs.Figure(figsize=(8.0, 5.0), dpi=100.0)
    ax = fig.add_subplot(1, 1, 1)

    x_full = np.arange(0, 40, dtype=np.float64)
    y_full = np.sin(x_full * 0.2)
    # Non-contiguous slice views `::2`.
    ax.plot(x_full[::2], y_full[::2], color="C0", label="f64 stride")
    ax.plot(x_full[::2].astype(np.float32), y_full[::2].astype(np.float32), color="C1", label="f32")
    ax.plot([0, 5, 10, 15], [0.0, 0.5, -0.5, 0.2], color="k", label="list")
    ax.scatter(
        np.arange(0, 10, dtype=np.int64),
        np.linspace(-1.0, 1.0, 10, dtype=np.float32),
        s=np.linspace(10.0, 40.0, 10),
        c=np.linspace(0.0, 1.0, 10),
        cmap="viridis",
        alpha=0.7,
        marker="^",
        rasterized=True,
    )
    ax.colorbar(label="v")

    # Non-contiguous 2D slice for imshow.
    big = np.arange(20 * 20, dtype=np.float64).reshape(20, 20)
    ax2 = fig.add_subplot(1, 1, 1)
    ax2.imshow(big[::2, ::2], cmap="plasma", interpolation="bilinear", origin="lower")

    assert fig.render_png()[:8] == b"\x89PNG\r\n\x1a\n"
    pdf = fig.render_pdf(compress=True, compression_level=1)
    assert pdf.startswith(b"%PDF-") and b"/SMask" in pdf


def test_rasterized_scatter_keeps_pdf_compact():
    rng = np.random.default_rng(7)
    x = rng.normal(size=10_000)
    y = rng.normal(size=10_000)
    c = np.hypot(x, y)

    fig_vec = mpl_rs.Figure(figsize=(6.0, 4.0), dpi=120.0)
    ax_v = fig_vec.add_subplot(1, 1, 1)
    ax_v.scatter(x, y, c=c, cmap="viridis", alpha=0.6, rasterized=False)
    pdf_vec = fig_vec.render_pdf()

    fig_ras = mpl_rs.Figure(figsize=(6.0, 4.0), dpi=120.0)
    ax_r = fig_ras.add_subplot(1, 1, 1)
    ax_r.scatter(x, y, c=c, cmap="viridis", alpha=0.6, rasterized=True)
    pdf_ras = fig_ras.render_pdf()

    assert len(pdf_ras) < len(pdf_vec) // 2
    assert b"/SMask" in pdf_ras


def test_error_handling():
    fig = mpl_rs.Figure(figsize=(6.0, 4.0), dpi=100.0)
    with pytest.raises(ValueError):
        fig.add_subplot(0, 1, 1)
    with pytest.raises(ValueError):
        fig.add_subplot_span(2, 2, 1, 1, 0, 1)

    ax = fig.add_subplot(1, 1, 1)
    with pytest.raises(ValueError):
        ax.plot([1.0, 2.0, 3.0], [1.0, 2.0])
        fig.render_png()

    fig2 = mpl_rs.Figure()
    ax2 = fig2.add_subplot(1, 1, 1)
    with pytest.raises(ValueError):
        ax2.plot([1.0, 2.0], [1.0, 2.0], color="not_a_real_color")

    with pytest.raises(OSError):
        fig2.save_png("Z:/definitely/does/not/exist/out.png")


def test_parallel_threadpool_and_batch_png():
    figs = []
    x = np.linspace(0.0, 10.0, 1000)
    for i in range(12):
        f = mpl_rs.Figure(figsize=(5.0, 3.5), dpi=100.0)
        ax = f.add_subplot(1, 1, 1)
        ax.plot(x, np.sin(x + i * 0.2), label=f"s{i}")
        ax.set_title(f"Chart {i}")
        ax.grid(True)
        ax.legend("best")
        figs.append(f)

    batch = mpl_rs.render_batch_png(figs)
    assert len(batch) == len(figs)
    for b in batch:
        assert b[:8] == b"\x89PNG\r\n\x1a\n"

    with ThreadPoolExecutor(max_workers=4) as ex:
        threaded = list(ex.map(lambda f: f.render_png(), figs))
    assert threaded == batch


def test_imshow_fortran_and_sliced_pixel_orientation():
    import io
    from PIL import Image

    # Distinct asymmetric values so any transpose/flip produces different pixels.
    base = np.array(
        [
            [0.0, 2.0, 7.0, 15.0],
            [1.0, 9.0, 3.0, 11.0],
            [14.0, 4.0, 12.0, 5.0],
            [6.0, 13.0, 8.0, 10.0],
        ],
        dtype=np.float64,
    )
    variants = [
        np.ascontiguousarray(base),
        np.asfortranarray(base),
        np.ascontiguousarray(base.T).T,  # Fortran-order view via transpose
    ]

    rendered = []
    for arr in variants:
        fig, ax = mpl_rs.subplots(1, 1, figsize=(4.0, 4.0), dpi=100.0)
        ax.imshow(arr, cmap="viridis", interpolation="nearest", origin="upper")
        rendered.append(Image.open(io.BytesIO(fig.render_png())).tobytes())
    assert rendered[0] == rendered[1] == rendered[2]

    # Strided 2D slice view `::2, ::2` must match its contiguous copy pixel-for-pixel.
    big = np.arange(8 * 8, dtype=np.float64).reshape(8, 8)
    big_t = np.asfortranarray(big)
    strided = big_t[::2, ::2]
    assert not strided.flags["C_CONTIGUOUS"]
    fig_s, ax_s = mpl_rs.subplots(1, 1, figsize=(4.0, 4.0), dpi=100.0)
    ax_s.imshow(strided, cmap="coolwarm", interpolation="nearest", origin="upper")
    fig_c, ax_c = mpl_rs.subplots(1, 1, figsize=(4.0, 4.0), dpi=100.0)
    ax_c.imshow(np.ascontiguousarray(strided), cmap="coolwarm", interpolation="nearest", origin="upper")
    assert fig_s.render_png() == fig_c.render_png()


def test_render_batch_png_duplicate_figure_no_deadlock():
    fig, ax = mpl_rs.subplots(1, 1, figsize=(5.0, 3.0), dpi=100.0)
    ax.plot(np.linspace(0.0, 5.0, 200), np.sin(np.linspace(0.0, 5.0, 200)))
    batch = mpl_rs.render_batch_png([fig, fig, fig, fig])
    assert len(batch) == 4
    assert batch[0] == batch[1] == batch[2] == batch[3]


def test_dx_subplots_category_bar_suptitle_savefig_jupyter_and_compression(tmp_path: Path):
    import io
    from PIL import Image

    # subplots return shapes
    f1, a1 = mpl_rs.subplots(1, 1)
    assert isinstance(a1, mpl_rs.Axes)
    f2, a2 = mpl_rs.subplots(1, 2)
    assert isinstance(a2, list) and len(a2) == 2
    f3, a3 = mpl_rs.subplots(2, 1)
    assert isinstance(a3, list) and len(a3) == 2
    f4, a4 = mpl_rs.subplots(2, 3, figsize=(10.0, 6.0), dpi=100.0)
    assert isinstance(a4, list) and len(a4) == 2 and len(a4[0]) == 3

    # Category string labels for bar and barh + suptitle + savefig + Jupyter hooks
    f2.suptitle("Main Report")
    a2[0].bar(["Q1", "Q2", "Q3"], [10.0, 20.0, 15.0], color="tab:blue", label="rev")
    a2[0].set_title("Vertical")
    a2[0].legend()
    a2[1].barh(["Alpha", "Beta"], [3.0, 7.0], color="tab:orange")
    a2[1].set_title("Horizontal")

    svg = f2._repr_svg_()
    assert svg.startswith("<svg ") and "Main Report" in svg
    assert "Q1" in svg and "Q2" in svg and "Q3" in svg
    assert "Alpha" in svg and "Beta" in svg

    png_fast = f2.render_png(compression="fast")
    png_bal = f2.render_png(compression="balanced")
    png_best = f2.render_png(compression="best")
    assert f2._repr_png_() == png_fast
    assert len(png_best) <= len(png_fast)

    for raw in (png_fast, png_bal, png_best):
        im = Image.open(io.BytesIO(raw))
        assert im.mode == "RGB"

    with pytest.raises(ValueError):
        f2.render_png(compression="ultra")

    p_png = tmp_path / "dx.png"
    p_svg = tmp_path / "dx.svg"
    p_pdf = tmp_path / "dx.pdf"
    f2.savefig(str(p_png))
    f2.savefig(str(p_svg))
    f2.savefig(str(p_pdf))
    assert p_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert p_svg.read_text(encoding="utf-8").startswith("<svg ")
    assert p_pdf.read_bytes().startswith(b"%PDF-")

    with pytest.raises(ValueError):
        f2.savefig(str(tmp_path / "dx.bmp"))

    # Custom ticks & DimensionMismatch
    a1.bar([0.0, 1.0, 2.0], [5.0, 8.0, 6.0])
    a1.set_xticks([0.0, 1.0, 2.0], ["X0", "X1", "X2"])
    a1.set_yticks([0.0, 4.0, 8.0])
    assert "X1" in f1.render_svg()

    a_bad = f3.add_subplot(2, 1, 1)
    a_bad.set_xticks([0.0, 1.0], ["only_one"])
    with pytest.raises(ValueError):
        f3.render_png()
