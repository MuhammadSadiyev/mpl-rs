from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

ArrayLike1D = NDArray[np.float64] | NDArray[np.float32] | NDArray[np.int64] | NDArray[np.int32] | Sequence[float]
ArrayLike2D = (
    NDArray[np.float64]
    | NDArray[np.float32]
    | NDArray[np.int64]
    | NDArray[np.int32]
    | Sequence[Sequence[float]]
)
BarPosLike = ArrayLike1D | Sequence[str]

PngCompression = Literal["fast", "balanced", "best"]
LineStyle = Literal["-", "solid", "--", "dashed", ":", "dotted", "-.", "dashdot"]
Marker = Literal["o", "circle", "s", "square", "^", "triangle_up", "x", "X", "cross"]
ColormapName = Literal["viridis", "plasma", "inferno", "coolwarm", "rdbu"]
NormName = Literal["linear", "log"]
ScaleName = Literal["linear", "log"]
LegendLocName = Literal[
    "best",
    "upper right",
    "upper left",
    "lower right",
    "lower left",
    "upper center",
    "lower center",
    "center right",
    "center left",
]
HAlignName = Literal["left", "center", "right"]
VAlignName = Literal["top", "center", "baseline", "bottom"]
InterpolationName = Literal["nearest", "bilinear"]
OriginName = Literal["upper", "lower"]

class Axes:
    def plot(
        self,
        x: ArrayLike1D,
        y: ArrayLike1D,
        *,
        color: str | None = None,
        linewidth: float | None = None,
        linestyle: LineStyle | str | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def scatter(
        self,
        x: ArrayLike1D,
        y: ArrayLike1D,
        *,
        s: float | ArrayLike1D | None = None,
        c: str | ArrayLike1D | None = None,
        cmap: ColormapName | str | None = None,
        norm: NormName | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float | None = None,
        marker: Marker | str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
        rasterized: bool = False,
    ) -> None: ...
    def bar(
        self,
        x: BarPosLike,
        height: ArrayLike1D,
        *,
        width: float | None = None,
        bottom: float | ArrayLike1D | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def barh(
        self,
        y: BarPosLike,
        width: ArrayLike1D,
        *,
        height: float | None = None,
        left: float | ArrayLike1D | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def fill_between(
        self,
        x: ArrayLike1D,
        y1: ArrayLike1D,
        y2: ArrayLike1D,
        *,
        color: str | None = None,
        alpha: float | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def hist(
        self,
        data: ArrayLike1D,
        *,
        bins: int | Literal["auto"] | None = None,
        density: bool = False,
        color: str | None = None,
        alpha: float | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def imshow(
        self,
        data: ArrayLike2D,
        *,
        cmap: ColormapName | str | None = None,
        norm: NormName | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        interpolation: InterpolationName | str | None = None,
        origin: OriginName | str | None = None,
        extent: tuple[float, float, float, float] | None = None,
        bad_color: str | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def colorbar(
        self,
        *,
        label: str | None = None,
        cmap: ColormapName | str | None = None,
        norm: NormName | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        width_pt: float | None = None,
        pad_pt: float | None = None,
    ) -> None: ...
    def axhline(
        self,
        y: float,
        *,
        color: str | None = None,
        linewidth: float | None = None,
        linestyle: LineStyle | str | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def axvline(
        self,
        x: float,
        *,
        color: str | None = None,
        linewidth: float | None = None,
        linestyle: LineStyle | str | None = None,
        alpha: float | None = None,
        label: str | None = None,
        zorder: float | None = None,
    ) -> None: ...
    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        color: str | None = None,
        fontsize: float | None = None,
        ha: HAlignName | str | None = None,
        va: VAlignName | str | None = None,
        rotation: float | None = None,
    ) -> None: ...
    def set_title(self, title: str) -> None: ...
    def set_xlabel(self, label: str) -> None: ...
    def set_ylabel(self, label: str) -> None: ...
    def set_xlim(self, min: float, max: float) -> None: ...
    def set_ylim(self, min: float, max: float) -> None: ...
    def set_xscale(self, scale: ScaleName | str) -> None: ...
    def set_yscale(self, scale: ScaleName | str) -> None: ...
    def set_xticks(self, ticks: ArrayLike1D, labels: Sequence[str] | None = None) -> None: ...
    def set_yticks(self, ticks: ArrayLike1D, labels: Sequence[str] | None = None) -> None: ...
    def grid(self, enabled: bool = True) -> None: ...
    def legend(self, loc: LegendLocName | str = "best") -> None: ...
    def set_facecolor(self, color: str) -> None: ...

class Figure:
    def __init__(
        self,
        figsize: tuple[float, float] = (8.0, 5.0),
        dpi: float = 150.0,
        facecolor: str | None = None,
    ) -> None: ...
    def add_subplot(self, rows: int, cols: int, index: int) -> Axes: ...
    def add_subplot_span(
        self,
        rows: int,
        cols: int,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
    ) -> Axes: ...
    def suptitle(self, title: str) -> None: ...
    def render_png(self, compression: PngCompression | str = "fast") -> bytes: ...
    def render_svg(self, paths: bool = False) -> str: ...
    def render_pdf(self, compress: bool = True, compression_level: int = 1) -> bytes: ...
    def save_png(self, path: str, compression: PngCompression | str = "fast") -> None: ...
    def save_svg(self, path: str, paths: bool = False) -> None: ...
    def save_pdf(self, path: str, compress: bool = True, compression_level: int = 1) -> None: ...
    def savefig(self, path: str) -> None: ...
    def _repr_png_(self) -> bytes: ...
    def _repr_svg_(self) -> str: ...

@overload
def subplots(
    nrows: Literal[1] = 1,
    ncols: Literal[1] = 1,
    *,
    figsize: tuple[float, float] = (8.0, 5.0),
    dpi: float = 150.0,
    facecolor: str | None = None,
) -> tuple[Figure, Axes]: ...
@overload
def subplots(
    nrows: int,
    ncols: int,
    *,
    figsize: tuple[float, float] = (8.0, 5.0),
    dpi: float = 150.0,
    facecolor: str | None = None,
) -> tuple[Figure, Any]: ...
def render_batch_png(figures: Sequence[Figure]) -> list[bytes]: ...
