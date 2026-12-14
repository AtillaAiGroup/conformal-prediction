"""Swiss-minimal plotting for conformal-prediction diagnostics.

Design language (deliberately distinct from generic chart defaults):
off-white ground, near-black ink, one signal red, Helvetica/Arial,
uppercase letterspaced kickers, a heavy rule under the title block, direct
value labels instead of legends wherever possible, and no chartjunk —
no gridline forests, no spines on three sides, no drop shadows.

Zero-dependency by default: figures are built as a small list of drawing
primitives and rendered to **SVG** (vector text) or **PNG** (a pure-stdlib
rasteriser with embedded Arial-metric outlines) with no third-party package.
``matplotlib`` is an *optional* extra: pass ``backend="matplotlib"`` to
:func:`generate_benchmark_plots` (or use :func:`swiss_matplotlib_style`
in your own code) and the same measured data is drawn with matplotlib in
the same style.  The core library never imports matplotlib.

Every chart plots measured quantities supplied by the caller (or computed
by the benchmark on seeded synthetic data); target coverage is drawn as a
reference line and is never plotted as if it were achieved coverage.
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from .diagnostics import (
    ConditionalRow,
    TradeoffPoint,
    conformal_pvalues,
    conditional_coverage,
    efficiency_coverage_tradeoff,
    group_conditional_audit,
    pvalue_uniformity,
    rolling_coverage,
)

__all__ = [
    "PAPER",
    "INK",
    "SIGNAL",
    "GREY",
    "Figure",
    "save_figure",
    "plot_coverage_by_method",
    "plot_conditional_coverage",
    "plot_tradeoff",
    "plot_pvalue_ecdf",
    "plot_rolling_coverage",
    "plot_interval_band",
    "generate_benchmark_plots",
    "swiss_matplotlib_style",
]

# --- Swiss palette / type --------------------------------------------------- #
PAPER = "#F5F2EB"   # off-white ground
INK = "#111111"     # near-black
SIGNAL = "#D92323"  # the one red: target lines and failures
GREY = "#6E6A61"    # secondary text / reference marks
FAINT = "#D8D2C4"   # hairlines
FONT = "Helvetica, Arial, sans-serif"
_WIDTH, _HEIGHT = 1240, 800
_MARGIN = 64


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# --- Drawing primitives ----------------------------------------------------- #
@dataclass(frozen=True)
class _Rect:
    x: float; y: float; w: float; h: float; fill: str


@dataclass(frozen=True)
class _Line:
    x1: float; y1: float; x2: float; y2: float
    colour: str; width: float = 2.0; dash: Optional[tuple[float, float]] = None


@dataclass(frozen=True)
class _Circle:
    cx: float; cy: float; r: float; fill: str


@dataclass(frozen=True)
class _Text:
    x: float; y: float; text: str; size: float
    colour: str = INK; anchor: str = "start"; bold: bool = False
    spacing: float = 0.0


_Primitive = Union[_Rect, _Line, _Circle, _Text]


@dataclass
class Figure:
    """A Swiss-style figure: primitives plus SVG/PNG renderers."""

    title: str
    width: int = _WIDTH
    height: int = _HEIGHT
    _items: list[_Primitive] = field(default_factory=list)

    # -- construction helpers (used by the plot_* functions) -- #
    def rect(self, x: float, y: float, w: float, h: float, fill: str) -> None:
        self._items.append(_Rect(x, y, w, h, fill))

    def line(self, x1: float, y1: float, x2: float, y2: float,
             colour: str = INK, width: float = 2.0,
             dash: Optional[tuple[float, float]] = None) -> None:
        self._items.append(_Line(x1, y1, x2, y2, colour, width, dash))

    def circle(self, cx: float, cy: float, r: float, fill: str) -> None:
        self._items.append(_Circle(cx, cy, r, fill))

    def text(self, x: float, y: float, text: str, size: float = 14,
             colour: str = INK, anchor: str = "start", bold: bool = False,
             spacing: float = 0.0) -> None:
        # The house style is uppercase ASCII; normalise here so both
        # renderers (SVG text and PNG outlines) show identical words.
        clean = (
            text.upper()
            .replace("α", "ALPHA").replace("—", "-").replace("–", "-")
            .replace("±", "+/-").replace("≤", "<=").replace("≥", ">=")
        )
        self._items.append(_Text(x, y, clean, size, colour, anchor, bold, spacing))

    # -- renderers -- #
    def to_svg(self) -> str:
        """Render as a standalone SVG document (vector text)."""
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
            f'role="img">',
            f"<title>{_escape(self.title)}</title>",
        ]
        for it in self._items:
            if isinstance(it, _Rect):
                out.append(
                    f'<rect x="{it.x:.1f}" y="{it.y:.1f}" width="{it.w:.1f}" '
                    f'height="{it.h:.1f}" fill="{it.fill}"/>'
                )
            elif isinstance(it, _Line):
                dash = (
                    f' stroke-dasharray="{it.dash[0]:.0f} {it.dash[1]:.0f}"'
                    if it.dash else ""
                )
                out.append(
                    f'<line x1="{it.x1:.1f}" y1="{it.y1:.1f}" x2="{it.x2:.1f}" '
                    f'y2="{it.y2:.1f}" stroke="{it.colour}" '
                    f'stroke-width="{it.width:.1f}"{dash}/>'
                )
            elif isinstance(it, _Circle):
                out.append(
                    f'<circle cx="{it.cx:.1f}" cy="{it.cy:.1f}" r="{it.r:.1f}" '
                    f'fill="{it.fill}"/>'
                )
            else:
                # Layout sizes are nominal; both renderers use 1.3x.
                size = it.size * 1.3
                weight = "700" if it.bold else "400"
                spacing = f' letter-spacing="{it.spacing:.1f}"' if it.spacing else ""
                out.append(
                    f'<text x="{it.x:.1f}" y="{it.y:.1f}" font-family="{FONT}" '
                    f'font-size="{size:.1f}" font-weight="{weight}" '
                    f'fill="{it.colour}" text-anchor="{it.anchor}"{spacing}>'
                    f"{_escape(it.text)}</text>"
                )
        out.append("</svg>")
        return "\n".join(out) + "\n"

    def to_png(self) -> bytes:
        """Render as PNG bytes with the pure-stdlib rasteriser."""
        return _render_png(self)

    def save(self, path: Union[str, Path]) -> Path:
        """Write the figure; format is chosen by the ``.svg``/``.png`` suffix."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".svg":
            p.write_text(self.to_svg(), encoding="utf-8")
        elif p.suffix.lower() == ".png":
            p.write_bytes(self.to_png())
        else:
            raise ValueError(f"unsupported figure format: {p.suffix!r} (use .svg or .png)")
        return p


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )


def save_figure(fig: Figure, path: Union[str, Path]) -> Path:
    """Save ``fig`` to ``path`` (``.svg`` or ``.png``); returns the path."""
    return fig.save(path)


def _text_width(text: str, size: float, spacing: float = 0.0,
                bold: bool = False) -> float:
    """Layout width of a label from the embedded Arial-metric advances."""
    from ._fontdata import BOLD, REGULAR
    font = BOLD if bold else REGULAR
    units = sum(font.get(ch, font["?"])[0] for ch in text)
    return units / 128.0 * size * 1.3 + spacing * max(0, len(text) - 1)


def _header(fig: Figure, kicker: str, title: str, subtitle: str,
            big: str = "", big_label: str = "") -> float:
    """Title block: red tick, letterspaced kicker, title, rule. Returns y
    of the plotting area top."""
    fig.rect(0, 0, fig.width, fig.height, PAPER)
    fig.rect(_MARGIN, 52, 56, 10, SIGNAL)
    fig.text(_MARGIN, 92, kicker, 13, INK, bold=True, spacing=2.5)
    fig.text(_MARGIN, 158, title, 44, INK, bold=True)
    if big:
        fig.text(fig.width - _MARGIN, 158, big, 64, SIGNAL, anchor="end", bold=True)
        fig.text(fig.width - _MARGIN, 186, big_label, 11, GREY,
                 anchor="end", bold=True, spacing=2.0)
    fig.text(_MARGIN, 192, subtitle, 13, GREY)
    fig.line(_MARGIN, 216, fig.width - _MARGIN, 216, INK, 2.0)
    return 216.0


def _footer(fig: Figure, note: str) -> None:
    fig.line(_MARGIN, fig.height - 56, fig.width - _MARGIN,
             fig.height - 56, FAINT, 1.0)
    fig.text(_MARGIN, fig.height - 32, note, 11, GREY, spacing=1.0)
    fig.text(fig.width - _MARGIN, fig.height - 32, "ATILLAI.IR", 11, GREY,
             anchor="end", bold=True, spacing=1.5)


# --- Pure-stdlib PNG rasteriser -------------------------------------------- #
# Text is drawn from embedded Liberation Sans outlines (see _fontdata.py),
# so PNG type matches the SVG Helvetica/Arial instead of a bitmap font.
_GLYPH_CACHE: dict = {}


def _glyph(ch: str, bold: bool):
    """(advance_units, [contour, ...]) for a character, parsed once."""
    key = (ch, bold)
    if key not in _GLYPH_CACHE:
        from ._fontdata import BOLD, REGULAR
        font = BOLD if bold else REGULAR
        adv, encoded = font.get(ch, font["?"])
        contours = []
        if encoded:
            for part in encoded.split("|"):
                contours.append([
                    tuple(int(v) for v in pt.split(",")) for pt in part.split()
                ])
        _GLYPH_CACHE[key] = (adv, contours)
    return _GLYPH_CACHE[key]


class _Raster:
    """Minimal RGB raster with the primitives the charts need."""

    def __init__(self, width: int, height: int) -> None:
        self.w, self.h = width, height
        self.px = bytearray(width * height * 3)

    def _span(self, y: int, x0: int, x1: int,
              colour: tuple[int, int, int]) -> None:
        if 0 <= y < self.h:
            x0, x1 = max(0, x0), min(self.w, x1)
            if x1 > x0:
                i = (y * self.w + x0) * 3
                self.px[i : i + (x1 - x0) * 3] = bytes(colour) * (x1 - x0)

    def rect(self, x: float, y: float, w: float, h: float,
             colour: tuple[int, int, int]) -> None:
        for yy in range(max(0, int(y)), min(self.h, int(y + h))):
            self._span(yy, int(x), int(x + w), colour)

    def line(self, x1: float, y1: float, x2: float, y2: float,
             colour: tuple[int, int, int], width: float = 2.0,
             dash: Optional[tuple[float, float]] = None) -> None:
        length = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(length * 2))
        r = max(0, int(width // 2))
        for s in range(steps + 1):
            t = s / steps
            if dash and (t * length) % (dash[0] + dash[1]) > dash[0]:
                continue
            cx, cy = int(x1 + (x2 - x1) * t), int(y1 + (y2 - y1) * t)
            for dy in range(-r, r + 1):
                self._span(cy + dy, cx - r, cx + r + 1, colour)

    def circle(self, cx: float, cy: float, r: float,
               colour: tuple[int, int, int]) -> None:
        for yy in range(int(cy - r), int(cy + r) + 1):
            dx = math.sqrt(max(0.0, r * r - (yy - cy) ** 2))
            self._span(yy, int(cx - dx), int(cx + dx) + 1, colour)

    def text(self, x: float, y: float, text: str, size: float,
             colour: tuple[int, int, int], anchor: str = "start",
             bold: bool = False, spacing: float = 0.0) -> None:
        scale = size * 1.3 / 128.0  # font units -> pixels
        width = _text_width(text, size, spacing, bold)
        if anchor == "middle":
            x -= width / 2
        elif anchor == "end":
            x -= width
        cursor = x
        for ch in text:
            adv, contours = _glyph(ch, bold)
            if contours:
                self._fill_glyph(cursor, y, contours, scale, colour)
            cursor += adv * scale + spacing

    def _fill_glyph(self, ox: float, baseline: float, contours, scale: float,
                    colour: tuple[int, int, int]) -> None:
        edges = []
        ys = []
        for contour in contours:
            pts = [(ox + px * scale, baseline - py * scale)
                   for px, py in contour]
            ys.extend(p[1] for p in pts)
            edges.extend(zip(pts, pts[1:] + pts[:1]))
        for yy in range(max(0, int(min(ys))), min(self.h, int(max(ys)) + 1)):
            scan = yy + 0.5
            nodes = sorted(
                x1 + (scan - y1) / (y2 - y1) * (x2 - x1)
                for (x1, y1), (x2, y2) in edges
                if (y1 <= scan < y2) or (y2 <= scan < y1)
            )
            for a, b in zip(nodes[::2], nodes[1::2]):
                self._span(yy, int(round(a)), int(round(b)), colour)


def _render_png(fig: Figure) -> bytes:
    img = _Raster(fig.width, fig.height)
    img.rect(0, 0, fig.width, fig.height, _rgb(PAPER))
    for it in fig._items:
        if isinstance(it, _Rect):
            img.rect(it.x, it.y, it.w, it.h, _rgb(it.fill))
        elif isinstance(it, _Line):
            img.line(it.x1, it.y1, it.x2, it.y2, _rgb(it.colour), it.width, it.dash)
        elif isinstance(it, _Circle):
            img.circle(it.cx, it.cy, it.r, _rgb(it.fill))
        else:
            img.text(it.x, it.y, it.text, it.size, _rgb(it.colour),
                     it.anchor, it.bold, it.spacing)
    raw = b"".join(
        b"\x00" + bytes(img.px[y * fig.width * 3 : (y + 1) * fig.width * 3])
        for y in range(fig.height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", fig.width, fig.height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


# --- Charts ----------------------------------------------------------------- #
def plot_coverage_by_method(
    rows: Mapping[str, tuple[float, float]],
    target: float = 0.90,
    subtitle: str = "Empirical coverage on seeded synthetic data.",
) -> Figure:
    """Lollipop chart of measured coverage per method vs the target line.

    ``rows`` maps method name to ``(coverage, mean width / set size)`` as
    returned by ``benchmark.run_benchmark``.  Methods below target are
    drawn in signal red; the width is printed next to each coverage.
    """
    fig = Figure("Empirical coverage by method")
    top = _header(
        fig, "Conformal prediction - benchmark results", "Coverage, measured.",
        subtitle, big=f"{target:.0%}", big_label="Target",
    )
    items = sorted(rows.items(), key=lambda kv: -kv[1][0])
    label_w = 300.0
    x0, x1 = _MARGIN + label_w, fig.width - _MARGIN - 170
    lo = min(0.70, min(c for c, _ in rows.values()) - 0.03)
    hi = 1.0

    def X(v: float) -> float:
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    plot_top, plot_bot = top + 44, fig.height - 96
    step = (plot_bot - plot_top) / max(1, len(items))
    for tick in (0.70, 0.80, 0.90, 1.00):
        if tick >= lo:
            fig.line(X(tick), plot_top - 12, X(tick), plot_bot, FAINT, 1.0)
            fig.text(X(tick), plot_top - 22, f"{tick:.2f}", 11, GREY,
                     anchor="middle")
    fig.line(X(target), plot_top - 12, X(target), plot_bot, SIGNAL, 2.0,
             dash=(7, 5))
    fig.text(_MARGIN, plot_top - 22, "Method", 11, GREY,
             bold=True, spacing=1.5)
    fig.text(fig.width - _MARGIN, plot_top - 22, "Cov / width", 11, GREY,
             anchor="end", bold=True, spacing=1.5)
    for i, (name, (cov, width)) in enumerate(items):
        y = plot_top + step * (i + 0.5)
        colour = SIGNAL if cov < target else INK
        fig.text(x0 - 16, y + 5, name.replace("_", " "), 13, INK, anchor="end")
        fig.line(X(lo), y, X(cov), y, FAINT, 2.0)
        fig.circle(X(cov), y, 7, colour)
        fig.text(x1 + 24, y + 5, f"{cov:.3f} / {width:.3f}", 13, colour,
                 bold=cov < target)
    _footer(fig, "Red = below target. Width is mean interval width or set size.")
    return fig


def plot_conditional_coverage(
    rows: Sequence[ConditionalRow],
    target: float = 0.90,
    key_label: str = "Key",
    subtitle: str = "Coverage inside equal-count bins, Wilson 95% intervals.",
) -> Figure:
    """Bar chart of conditional coverage per bin with Wilson whiskers.

    Marginal coverage can hide a failing region; bars below the red target
    line are drawn in red so the failure cannot be averaged away visually.
    """
    if not rows:
        raise ValueError("at least one conditional row is required")
    fig = Figure("Conditional coverage by bin")
    top = _header(
        fig, "Conformal prediction - diagnostics", "Coverage, conditionally.",
        subtitle, big=f"{target:.0%}", big_label="Target",
    )
    x0, x1 = _MARGIN + 70, fig.width - _MARGIN
    y_top, y_bot = top + 60, fig.height - 150
    lo = min(0.5, min(r.coverage_ci[0] for r in rows) - 0.05)

    def Y(v: float) -> float:
        return y_bot - (v - lo) / (1.0 - lo) * (y_bot - y_top)

    for tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        if tick >= lo:
            fig.line(x0, Y(tick), x1, Y(tick), FAINT, 1.0)
            fig.text(x0 - 14, Y(tick) + 5, f"{tick:.1f}", 11, GREY,
                     anchor="end")
    fig.line(x0, Y(target), x1, Y(target), SIGNAL, 2.0, dash=(7, 5))
    slot = (x1 - x0) / len(rows)
    for i, r in enumerate(rows):
        cx = x0 + slot * (i + 0.5)
        colour = SIGNAL if r.coverage < target else INK
        # Dot + whisker (not bars): the axis is truncated to show the
        # failure region, and bar lengths would not be proportional.
        fig.line(cx, Y(target), cx, Y(r.coverage), FAINT, 10.0)
        ci_lo, ci_hi = r.coverage_ci
        fig.line(cx, Y(ci_lo), cx, Y(ci_hi), INK, 2.0)
        fig.line(cx - 16, Y(ci_hi), cx + 16, Y(ci_hi), INK, 2.0)
        fig.line(cx - 16, Y(ci_lo), cx + 16, Y(ci_lo), INK, 2.0)
        fig.circle(cx, Y(r.coverage), 10, colour)
        fig.text(cx, Y(max(r.coverage, ci_hi)) - 14, f"{r.coverage:.3f}",
                 13, colour, anchor="middle", bold=True)
        fig.text(cx, y_bot + 28, r.label, 11, INK, anchor="middle")
        fig.text(cx, y_bot + 50, f"N={r.n} W={r.mean_width:.2f}", 11, GREY,
                 anchor="middle")
    fig.line(x0, y_bot, x1, y_bot, INK, 2.0)
    fig.text((x0 + x1) / 2, y_bot + 82, key_label, 11, GREY,
             anchor="middle", bold=True, spacing=1.5)
    _footer(fig, "Whiskers are Wilson 95% intervals for the bin coverage.")
    return fig


def plot_tradeoff(
    points: Sequence[TradeoffPoint],
    subtitle: str = "Measured coverage against mean width as alpha varies.",
) -> Figure:
    """Efficiency/coverage trade-off curve with alpha labels per point."""
    # A very small alpha on a small calibration set honestly yields an
    # infinite quantile; such points cannot be drawn and are omitted
    # (their coverage/width remain available from the diagnostics API).
    points = [p for p in points if math.isfinite(p.mean_width)]
    if len(points) < 2:
        raise ValueError("at least two finite-width trade-off points are required")
    fig = Figure("Efficiency coverage trade-off")
    top = _header(
        fig, "Conformal prediction - diagnostics", "Sharpness has a price.",
        subtitle,
    )
    pts = sorted(points, key=lambda p: p.mean_width)
    x0, x1 = _MARGIN + 70, fig.width - _MARGIN - 40
    y_top, y_bot = top + 60, fig.height - 150
    w_lo = min(p.mean_width for p in pts) * 0.92
    w_hi = max(p.mean_width for p in pts) * 1.05
    c_lo = max(0.0, min(p.coverage for p in pts) - 0.06)

    def X(v: float) -> float:
        return x0 + (v - w_lo) / (w_hi - w_lo) * (x1 - x0)

    def Y(v: float) -> float:
        return y_bot - (v - c_lo) / (1.0 - c_lo) * (y_bot - y_top)

    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        if tick >= c_lo:
            fig.line(x0, Y(tick), x1, Y(tick), FAINT, 1.0)
            fig.text(x0 - 14, Y(tick) + 5, f"{tick:.1f}", 11, GREY,
                     anchor="end")
    for a, b in zip(pts, pts[1:]):
        fig.line(X(a.mean_width), Y(a.coverage), X(b.mean_width),
                 Y(b.coverage), INK, 2.5)
    for p in pts:
        fig.circle(X(p.mean_width), Y(p.coverage), 7, SIGNAL)
        fig.text(X(p.mean_width) + 14, Y(p.coverage) - 10,
                 f"A={p.alpha:g}", 12, INK, bold=True)
        fig.text(X(p.mean_width), y_bot + 28, f"{p.mean_width:.2f}", 11,
                 GREY, anchor="middle")
    fig.line(x0, y_bot, x1, y_bot, INK, 2.0)
    fig.text((x0 + x1) / 2, y_bot + 58, "Mean interval width", 11, GREY,
             anchor="middle", bold=True, spacing=1.5)
    fig.text(x0 - 14, y_top - 18, "Coverage", 11, GREY, anchor="end",
             bold=True, spacing=1.5)
    _footer(fig, "Each point is measured on held-out data at its own alpha.")
    return fig


def plot_pvalue_ecdf(
    pvalues: Sequence[float],
    subtitle: str = "Conformal p-values against the uniform reference.",
) -> Figure:
    """ECDF of conformal p-values vs the uniform diagonal.

    Under exchangeability p-values are super-uniform and the curve tracks
    the diagonal; a curve bowing above it means scores run larger than
    calibration (under-coverage).  The measured KS distance is printed.
    """
    if not pvalues:
        raise ValueError("at least one p-value is required")
    stats = pvalue_uniformity(pvalues)
    fig = Figure("Conformal p-value ECDF")
    top = _header(
        fig, "Conformal prediction - diagnostics", "P-values, audited.",
        subtitle, big=f"{stats['ks_distance']:.3f}", big_label="KS distance",
    )
    x0, x1 = _MARGIN + 70, fig.width - _MARGIN - 40
    y_top, y_bot = top + 60, fig.height - 150

    def X(v: float) -> float:
        return x0 + v * (x1 - x0)

    def Y(v: float) -> float:
        return y_bot - v * (y_bot - y_top)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        fig.line(x0, Y(tick), x1, Y(tick), FAINT, 1.0)
        fig.text(x0 - 14, Y(tick) + 5, f"{tick:.2f}", 11, GREY, anchor="end")
        fig.text(X(tick), y_bot + 28, f"{tick:.2f}", 11, GREY, anchor="middle")
    fig.line(X(0), Y(0), X(1), Y(1), GREY, 2.0, dash=(7, 5))
    s = sorted(pvalues)
    prev_x, prev_y = X(0), Y(0)
    for i, p in enumerate(s):
        y = Y((i + 1) / len(s))
        fig.line(prev_x, prev_y, X(p), prev_y, SIGNAL, 2.5)
        fig.line(X(p), prev_y, X(p), y, SIGNAL, 2.5)
        prev_x, prev_y = X(p), y
    fig.line(prev_x, prev_y, X(1), prev_y, SIGNAL, 2.5)
    fig.line(x0, y_bot, x1, y_bot, INK, 2.0)
    fig.text((x0 + x1) / 2, y_bot + 58, "P-value", 11, GREY,
             anchor="middle", bold=True, spacing=1.5)
    fig.text(x0 - 14, y_top - 18, "ECDF", 11, GREY, anchor="end",
             bold=True, spacing=1.5)
    _footer(
        fig,
        f"N={len(s)}  FRAC P<=0.10 IS {stats['frac_le_0.10']:.3f} "
        f"(UNIFORM EXPECTS 0.100).",
    )
    return fig


def plot_rolling_coverage(
    covered: Sequence[bool],
    target: float = 0.90,
    window: int = 50,
    subtitle: str = "Rolling empirical coverage of an online forecaster.",
) -> Figure:
    """Rolling-window coverage over time against the target line."""
    series = rolling_coverage(covered, window)
    if not series:
        raise ValueError("covered stream shorter than the rolling window")
    fig = Figure("Rolling coverage")
    top = _header(
        fig, "Conformal prediction - time series", "Coverage over time.",
        subtitle, big=f"{target:.0%}", big_label="Target",
    )
    x0, x1 = _MARGIN + 70, fig.width - _MARGIN - 40
    y_top, y_bot = top + 60, fig.height - 150
    t_lo, t_hi = series[0][0], series[-1][0]
    c_lo = math.floor((min(target, min(c for _, c in series)) - 0.07) * 10) / 10

    def X(t: float) -> float:
        return x0 + (t - t_lo) / max(1, t_hi - t_lo) * (x1 - x0)

    def Y(v: float) -> float:
        return y_bot - (v - c_lo) / (1.0 - c_lo) * (y_bot - y_top)

    for tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        if tick >= c_lo:
            fig.line(x0, Y(tick), x1, Y(tick), FAINT, 1.0)
            fig.text(x0 - 14, Y(tick) + 5, f"{tick:.1f}", 11, GREY,
                     anchor="end")
    fig.line(x0, Y(target), x1, Y(target), SIGNAL, 2.0, dash=(7, 5))
    for (t1, c1), (t2, c2) in zip(series, series[1:]):
        fig.line(X(t1), Y(c1), X(t2), Y(c2), INK, 2.5)
    fig.circle(X(series[-1][0]), Y(series[-1][1]), 7, SIGNAL)
    fig.text(X(series[-1][0]), Y(series[-1][1]) - 18,
             f"{series[-1][1]:.3f}", 13, SIGNAL, anchor="end", bold=True)
    for t in (t_lo, (t_lo + t_hi) // 2, t_hi):
        fig.text(X(t), y_bot + 28, str(t), 11, GREY, anchor="middle")
    fig.line(x0, y_bot, x1, y_bot, INK, 2.0)
    fig.text((x0 + x1) / 2, y_bot + 58,
             f"Step (rolling window {window})", 11, GREY, anchor="middle",
             bold=True, spacing=1.5)
    overall = sum(covered) / len(covered)
    _footer(fig, f"Overall measured coverage {overall:.3f} over {len(covered)} steps.")
    return fig


def plot_interval_band(
    intervals: Sequence[tuple[float, float]],
    y: Sequence[float],
    subtitle: str = "Held-out intervals; red points are misses.",
) -> Figure:
    """Interval band: one vertical interval per observation, sorted by outcome.

    Misses are signal-red dots outside their interval, so both the width
    and the failures are visible at a glance.  At most 80 observations are
    drawn (evenly subsampled after sorting) to keep the figure legible.
    """
    if len(intervals) != len(y) or not y:
        raise ValueError("intervals and y must be non-empty and equal length")
    if not all(math.isfinite(v) for iv in intervals for v in iv):
        raise ValueError("interval band requires finite intervals")
    order = sorted(range(len(y)), key=lambda i: y[i])
    if len(order) > 80:
        order = [order[int(i * len(order) / 80)] for i in range(80)]
    cov = sum(lo <= v <= hi for (lo, hi), v in zip(intervals, y)) / len(y)
    fig = Figure("Prediction intervals on held-out data")
    top = _header(
        fig, "Conformal prediction - intervals", "Intervals, honestly.",
        subtitle, big=f"{cov:.1%}", big_label="Measured coverage",
    )
    x0, x1 = _MARGIN + 70, fig.width - _MARGIN - 40
    y_top, y_bot = top + 60, fig.height - 130
    v_lo = min(min(lo for lo, _ in intervals), min(y))
    v_hi = max(max(hi for _, hi in intervals), max(y))
    pad = 0.05 * (v_hi - v_lo or 1.0)
    v_lo, v_hi = v_lo - pad, v_hi + pad

    def Y(v: float) -> float:
        return y_bot - (v - v_lo) / (v_hi - v_lo) * (y_bot - y_top)

    for k in range(5):
        tick = v_lo + k * (v_hi - v_lo) / 4
        fig.line(x0, Y(tick), x1, Y(tick), FAINT, 1.0)
        fig.text(x0 - 14, Y(tick) + 5, f"{tick:.1f}", 11, GREY, anchor="end")
    slot = (x1 - x0) / len(order)
    for i, idx in enumerate(order):
        cx = x0 + slot * (i + 0.5)
        lo, hi = intervals[idx]
        hit = lo <= y[idx] <= hi
        fig.line(cx, Y(lo), cx, Y(hi), GREY if hit else SIGNAL, 2.0)
        fig.circle(cx, Y(y[idx]), 4.5, INK if hit else SIGNAL)
    fig.line(x0, y_bot, x1, y_bot, INK, 2.0)
    fig.text((x0 + x1) / 2, y_bot + 34,
             "Held-out observations sorted by outcome", 11, GREY,
             anchor="middle", bold=True, spacing=1.5)
    _footer(fig, f"Coverage {cov:.3f} on all {len(y)} held-out points.")
    return fig


# --- Benchmark figure set --------------------------------------------------- #
def _benchmark_plot_data(alpha: float, seed: int) -> dict:
    """Measured data for the figure set, on the benchmark's own seeds.

    Imports are local so ``import conformal_prediction.plotting`` stays
    cheap and free of import cycles.
    """
    from .benchmark import run_benchmark
    from .conformal import SplitConformalRegressor
    from .data import make_regression, make_series, split
    from .timeseries import ACIWrapper, EnbPIForecaster

    rows = run_benchmark(alpha, seed)
    X, y, g = make_regression(900, seed)
    (Xtr, ytr, _), (Xcal, ycal, _), (Xte, yte, gte) = split(
        X, y, seed=1, extra=g
    )
    model = SplitConformalRegressor(alpha).fit(Xtr, ytr, Xcal, ycal)
    intervals = model.predict_interval(Xte)
    cal_scores = [
        abs(v - model.model_.predict_one(x)) for x, v in zip(Xcal, ycal)
    ]
    test_pred = [model.model_.predict_one(x) for x in Xte]
    test_scores = [abs(v - mu) for v, mu in zip(yte, test_pred)]
    conditional = conditional_coverage(
        intervals, yte, [abs(x[0]) for x in Xte], alpha=alpha, n_bins=5
    )
    audit = group_conditional_audit(intervals, yte, gte, alpha=alpha)
    tradeoff = efficiency_coverage_tradeoff(cal_scores, test_pred, yte)
    pvalues = conformal_pvalues(cal_scores, test_scores)

    series = make_series(420, seed, shift_at=340)
    fc = EnbPIForecaster(alpha).fit(series[:320])
    aci = ACIWrapper(alpha, gamma=0.03)
    covered: list[bool] = []
    for t in range(320, 420):
        mu, _lo, _hi = fc.predict_next()
        q = aci.quantile(fc.residuals_)
        ok = mu - q <= series[t] <= mu + q
        covered.append(ok)
        aci.step(ok)
        fc.update(series[t])

    return {
        "rows": rows,
        "intervals": intervals,
        "y_test": yte,
        "conditional": conditional,
        "audit": audit,
        "tradeoff": tradeoff,
        "pvalues": pvalues,
        "covered": covered,
    }


def swiss_matplotlib_style() -> dict:
    """``rcParams`` dict carrying the Swiss style into matplotlib (optional).

    Usage: ``plt.rcParams.update(swiss_matplotlib_style())``.  Returned as
    a plain dict so importing this module never requires matplotlib.
    """
    return {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": GREY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "grid.color": FAINT,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }


def _generate_matplotlib(data: dict, outdir: Path, alpha: float,
                         formats: Sequence[str]) -> list[Path]:
    """Optional matplotlib backend: same measured data, same style."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised via message
        raise ImportError(
            "backend='matplotlib' requires matplotlib: "
            "pip install 'conformal-prediction[plots]'"
        ) from exc
    plt.rcParams.update(swiss_matplotlib_style())
    target = 1.0 - alpha
    written: list[Path] = []

    def finish(fig, name: str) -> None:
        for fmt in formats:
            path = outdir / f"{name}.{fmt}"
            fig.savefig(path, dpi=150)
            written.append(path)
        plt.close(fig)

    rows = sorted(data["rows"].items(), key=lambda kv: kv[1][0])
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter([c for _, (c, _) in rows], range(len(rows)),
               c=[SIGNAL if c < target else INK for _, (c, _) in rows], zorder=3)
    ax.axvline(target, color=SIGNAL, linestyle="--")
    ax.set_yticks(range(len(rows)), [k.replace("_", " ").upper() for k, _ in rows])
    ax.set_xlabel("MEASURED COVERAGE")
    ax.set_title("COVERAGE, MEASURED.", loc="left", fontweight="bold")
    finish(fig, "coverage_by_method")

    cond = data["conditional"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(range(len(cond)), [r.coverage for r in cond], s=90, zorder=3,
               color=[SIGNAL if r.coverage < target else INK for r in cond])
    ax.errorbar(range(len(cond)), [r.coverage for r in cond],
                yerr=[[max(0.0, r.coverage - r.coverage_ci[0]) for r in cond],
                      [max(0.0, r.coverage_ci[1] - r.coverage) for r in cond]],
                fmt="none", ecolor=INK, capsize=6)
    ax.axhline(target, color=SIGNAL, linestyle="--")
    ax.set_xticks(range(len(cond)), [r.label for r in cond])
    ax.set_xlabel("BIN OF |X0|")
    ax.set_ylabel("COVERAGE")
    ax.set_title("COVERAGE, CONDITIONALLY.", loc="left", fontweight="bold")
    finish(fig, "conditional_coverage")

    pts = sorted((p for p in data["tradeoff"] if math.isfinite(p.mean_width)),
                 key=lambda p: p.mean_width)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot([p.mean_width for p in pts], [p.coverage for p in pts],
            color=INK, marker="o", markerfacecolor=SIGNAL)
    for p in pts:
        ax.annotate(f"A={p.alpha:g}", (p.mean_width, p.coverage),
                    textcoords="offset points", xytext=(8, 6))
    ax.set_xlabel("MEAN INTERVAL WIDTH")
    ax.set_ylabel("COVERAGE")
    ax.set_title("SHARPNESS HAS A PRICE.", loc="left", fontweight="bold")
    finish(fig, "tradeoff")

    s = sorted(data["pvalues"])
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--")
    ax.step(s, [(i + 1) / len(s) for i in range(len(s))],
            where="post", color=SIGNAL)
    ax.set_xlabel("P-VALUE")
    ax.set_ylabel("ECDF")
    ax.set_title("P-VALUES, AUDITED.", loc="left", fontweight="bold")
    finish(fig, "pvalue_ecdf")

    roll = rolling_coverage(data["covered"], 50)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot([t for t, _ in roll], [c for _, c in roll], color=INK)
    ax.axhline(target, color=SIGNAL, linestyle="--")
    ax.set_xlabel("STEP (ROLLING WINDOW 50)")
    ax.set_ylabel("COVERAGE")
    ax.set_title("COVERAGE OVER TIME.", loc="left", fontweight="bold")
    finish(fig, "rolling_coverage")

    intervals, y = data["intervals"], data["y_test"]
    order = sorted(range(len(y)), key=lambda i: y[i])[:: max(1, len(y) // 80)][:80]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for i, idx in enumerate(order):
        lo, hi = intervals[idx]
        hit = lo <= y[idx] <= hi
        ax.plot([i, i], [lo, hi], color=GREY if hit else SIGNAL, linewidth=1.2)
        ax.scatter([i], [y[idx]], s=14, color=INK if hit else SIGNAL, zorder=3)
    ax.set_xlabel("HELD-OUT OBSERVATIONS SORTED BY OUTCOME")
    ax.set_title("INTERVALS, HONESTLY.", loc="left", fontweight="bold")
    finish(fig, "interval_band")
    return written


def generate_benchmark_plots(
    outdir: Union[str, Path],
    alpha: float = 0.1,
    seed: int = 42,
    formats: Sequence[str] = ("svg", "png"),
    backend: str = "stdlib",
) -> list[Path]:
    """Write the six-figure diagnostic set for the seeded benchmark.

    Figures: coverage by method, conditional coverage by ``|x0|`` bin,
    efficiency/coverage trade-off, conformal p-value ECDF, rolling online
    coverage (EnbPI+ACI), and the held-out interval band.  All values are
    measured on the benchmark's seeded synthetic data.  ``backend`` is
    ``"stdlib"`` (default, zero dependencies) or ``"matplotlib"``
    (optional extra).  Returns the written paths, sorted.
    """
    bad = [f for f in formats if f not in ("svg", "png")]
    if bad:
        raise ValueError(f"unsupported formats: {bad} (use 'svg'/'png')")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    data = _benchmark_plot_data(alpha, seed)
    if backend == "matplotlib":
        return sorted(_generate_matplotlib(data, out, alpha, formats))
    if backend != "stdlib":
        raise ValueError("backend must be 'stdlib' or 'matplotlib'")
    target = 1.0 - alpha
    figures = {
        "coverage_by_method": plot_coverage_by_method(data["rows"], target),
        "conditional_coverage": plot_conditional_coverage(
            data["conditional"], target, key_label="Bin of |x0| (local difficulty)"
        ),
        "tradeoff": plot_tradeoff(data["tradeoff"]),
        "pvalue_ecdf": plot_pvalue_ecdf(data["pvalues"]),
        "rolling_coverage": plot_rolling_coverage(data["covered"], target),
        "interval_band": plot_interval_band(data["intervals"], data["y_test"]),
    }
    written: list[Path] = []
    for name, fig in figures.items():
        for fmt in formats:
            written.append(fig.save(out / f"{name}.{fmt}"))
    return sorted(written)
