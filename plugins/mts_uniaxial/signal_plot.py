"""A light, fast QPainter plot for the MTS window's live charts.

The window's charts change with every slider movement, so they must redraw in a few
milliseconds and must not import matplotlib (which costs about a second when the window opens).
:class:`SignalPlot` draws lines, scatter points, markers, vertical guides and one x-span on
nice-number axes, with:

- **Decimation.** A line with increasing x is drawn as its per-pixel-column min/max envelope
  (exact, a few thousand vertices for any sample count, filled rather than stroked); other lines
  drop points that land on the same half pixel and are thinned by stride beyond a cap.
- **Layer caching.** Axes and the *static* series are rendered once into two pixmaps (under and
  over the dynamic series); a series set with ``dynamic=True`` (the part a slider moves) is the
  only one drawn on every frame, so dragging repaints in a few milliseconds.
- **An editable span.** The selected x-window stays bright and the rest is dimmed. Drag its
  edges or its body: ``spanMoved`` follows the drag, ``spanEdited`` fires on release (data x).
- **Hover read-out.** The point of the hover series nearest to the mouse is ringed and described
  in the corner by a caller-supplied formatter.

Non-finite values break a line (they are never drawn as zeros).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import style

_MAX_STRIDE_POINTS = 6000
_EDGE_GRAB = 6.0
_VEIL = QColor(244, 245, 247, 190)  # over the part of the plot outside the span


@dataclass
class _Series:
    x: np.ndarray
    y: np.ndarray
    color: QColor
    width: float = 1.6
    kind: str = "line"          # "line" | "scatter"
    size: float = 5.0
    dash: bool = False
    label: str = ""
    z: int = 0
    dynamic: bool = False       # drawn live on every paint (else cached in a layer)
    monotonic: bool = False
    dirty: bool = True                                     # screen geometry must be rebuilt
    polys: List[QPolygonF] = field(default_factory=list)  # cached screen geometry: polylines
    bands: List[QPolygonF] = field(default_factory=list)  # ... per-pixel min/max envelopes
    points: Optional[QPolygonF] = None                     # ... scatter points
    bounds_key: tuple = ("unset",)                         # x-limits the bounds were taken in
    bounds: Optional[Tuple[float, float, float, float]] = None


@dataclass
class _Marker:
    x: float
    y: float
    color: QColor
    shape: str = "star"   # "star" | "circle" | "diamond"
    size: float = 9.0
    label: str = ""


@dataclass
class _VLine:
    x: float
    color: QColor
    dash: bool = True


def nice_ticks(lo: float, hi: float, target: int) -> Tuple[np.ndarray, float]:
    """Round tick positions covering ``lo .. hi`` (about ``target`` of them) and their step."""
    span = hi - lo
    if not (math.isfinite(span) and span > 0):
        return np.array([lo]), 1.0
    raw = span / max(1, target)
    magnitude = 10 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = m * magnitude
        if step >= raw * 0.999:
            break
    start = math.ceil(lo / step - 1e-9) * step
    ticks = np.arange(start, hi + step * 1e-6, step)
    return ticks, step


def format_tick(value: float, step: float) -> str:
    """A tick label with just enough decimals for ``step``; a real minus sign for negatives."""
    if abs(value) < step * 1e-6:
        value = 0.0
    if step >= 1e5 or step < 1e-4:
        text = f"{value:.3g}"
    else:
        exponent = math.floor(math.log10(step) + 1e-9)
        decimals = max(0, -exponent)
        if abs(step / 10 ** exponent - 2.5) < 1e-6:  # 0.25, 2.5: one more digit
            decimals = max(0, 1 - exponent)
        text = f"{value:.{decimals}f}"
    return text.replace("-", "−")


def _finite_runs(mask: np.ndarray):
    """``(start, stop)`` of every run of True in ``mask``."""
    if mask.all():
        return [(0, mask.size)]
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[0::2], edges[1::2]))


def _polygon(xs: np.ndarray, ys: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(x, y) for x, y in zip(xs.tolist(), ys.tolist())])


class SignalPlot(QWidget):
    spanMoved = Signal(float, float)
    spanEdited = Signal(float, float)

    def __init__(self, parent=None, *, x_label: str = "", y_label: str = "", min_height: int = 180):
        super().__init__(parent)
        self.x_label, self.y_label = x_label, y_label
        self._series: Dict[str, _Series] = {}
        self._markers: Dict[str, _Marker] = {}
        self._vlines: Dict[str, _VLine] = {}
        self._span: Optional[List[float]] = None
        self._span_editable = False
        self._span_limits: Optional[Tuple[float, float]] = None
        self._xlim: Optional[Tuple[float, float]] = None
        self._ylim: Optional[Tuple[float, float]] = None
        self._view: Optional[Tuple[float, float, float, float]] = None
        self._plot_rect = QRectF()
        self._geometry_key = None
        self._static_rev = 0          # bumped by every change of the cached layers' content
        self._layers = None           # (key, under QPixmap, over QPixmap)
        self._placeholder = ""
        self._hover_key: Optional[str] = None
        self._hover_format: Optional[Callable[[float, float], str]] = None
        self._mouse: Optional[QPointF] = None
        self._drag: Optional[str] = None            # "lo" | "hi" | "body"
        self._drag_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.legend_corner = "top-left"
        self.setMouseTracking(True)
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._tick_font = QFont(self.font())
        self._tick_font.setPixelSize(11)
        self._label_font = QFont(self.font())
        self._label_font.setPixelSize(11)
        self._label_font.setWeight(QFont.Weight.DemiBold)

    def sizeHint(self) -> QSize:
        return QSize(520, 240)

    def minimumSizeHint(self) -> QSize:
        return QSize(200, self.minimumHeight())

    # ================================================================ content API
    def set_labels(self, x_label: str, y_label: str) -> None:
        if (x_label, y_label) != (self.x_label, self.y_label):
            self.x_label, self.y_label = x_label, y_label
            self._invalidate()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_series(self, key: str, x, y, *, color, width: float = 1.6, kind: str = "line",
                   size: float = 5.0, dash: bool = False, label: str = "", z: int = 0,
                   dynamic: bool = False) -> None:
        """Add or replace a series. ``dynamic``: it changes often (a slider's window), so it is
        drawn live instead of being cached with the axes."""
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        n = min(x.size, y.size)
        x, y = x[:n], y[:n]
        finite = np.isfinite(x)
        monotonic = bool(n < 2 or np.all(np.diff(x[finite]) >= 0))
        old = self._series.get(key)
        self._series[key] = _Series(x, y, QColor(color), width, kind, size, dash, label, z,
                                    dynamic, monotonic)
        if not dynamic or (old is not None and not old.dynamic):
            self._static_rev += 1
        self._view = None  # refit; the other series keep their geometry while the view holds
        self.update()

    def remove_series(self, key: str) -> None:
        if self._series.pop(key, None) is not None:
            self._invalidate()

    def set_marker(self, key: str, x: float, y: float, *, color, shape: str = "star",
                   size: float = 9.0, label: str = "") -> None:
        if not (np.isfinite(x) and np.isfinite(y)):
            self.remove_marker(key)
            return
        self._markers[key] = _Marker(float(x), float(y), QColor(color), shape, size, label)
        self._view = None
        self.update()

    def remove_marker(self, key: str) -> None:
        if self._markers.pop(key, None) is not None:
            self._view = None
            self.update()

    def set_vline(self, key: str, x: float, *, color, dash: bool = True) -> None:
        if not np.isfinite(x):
            self.remove_vline(key)
            return
        self._vlines[key] = _VLine(float(x), QColor(color), dash)
        self._static_rev += 1
        self.update()

    def remove_vline(self, key: str) -> None:
        if self._vlines.pop(key, None) is not None:
            self._static_rev += 1
            self.update()

    def set_span(self, lo: Optional[float], hi: Optional[float] = None, *, editable: bool = False,
                 limits: Optional[Tuple[float, float]] = None) -> None:
        """Highlight ``lo .. hi`` (None removes it). ``editable``: the user may drag it, within
        ``limits`` (data x)."""
        if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
            self._span = None
        else:
            self._span = [float(min(lo, hi)), float(max(lo, hi))]
        self._span_editable = editable
        self._span_limits = limits
        self.update()

    def span(self) -> Optional[Tuple[float, float]]:
        return None if self._span is None else (self._span[0], self._span[1])

    def set_limits(self, xlim=None, ylim=None) -> None:
        """Fix the x and/or y range (data units); None = fit the data."""
        self._xlim = None if xlim is None else (float(xlim[0]), float(xlim[1]))
        self._ylim = None if ylim is None else (float(ylim[0]), float(ylim[1]))
        self._invalidate()

    def set_hover(self, key: Optional[str], formatter: Optional[Callable[[float, float], str]]) -> None:
        self._hover_key, self._hover_format = key, formatter
        self.update()

    def clear(self) -> None:
        self._series.clear()
        self._markers.clear()
        self._vlines.clear()
        self._span = None
        self._invalidate()

    def has_data(self) -> bool:
        return any(s.x.size for s in self._series.values())

    # ================================================================ geometry
    def _invalidate(self) -> None:
        self._view = None
        self._geometry_key = None
        self._static_rev += 1
        self.update()

    def _series_bounds(self, s: _Series):
        """``(x0, x1, y0, y1)`` of a series' finite points inside the x-limits (cached), or None."""
        if s.bounds_key != (self._xlim,):
            s.bounds_key, s.bounds = (self._xlim,), None
            if s.x.size:
                ok = np.isfinite(s.x) & np.isfinite(s.y)
                if self._xlim is not None:
                    ok &= (s.x >= self._xlim[0]) & (s.x <= self._xlim[1])
                if ok.any():
                    x, y = s.x[ok], s.y[ok]
                    s.bounds = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))
        return s.bounds

    def _data_view(self) -> Tuple[float, float, float, float]:
        if self._view is not None:
            return self._view
        xs, ys = [], []
        for s in self._series.values():
            bounds = self._series_bounds(s)
            if bounds is not None:
                xs += bounds[:2]
                ys += bounds[2:]
        for m in self._markers.values():
            if self._xlim is None or self._xlim[0] <= m.x <= self._xlim[1]:
                ys.append(m.y)
        x0, x1 = (min(xs), max(xs)) if xs else (0.0, 1.0)
        y0, y1 = (min(ys), max(ys)) if ys else (0.0, 1.0)
        if self._xlim is not None:
            x0, x1 = self._xlim
        if self._ylim is not None:
            y0, y1 = self._ylim
        else:
            if y1 - y0 <= 0:
                pad = abs(y0) * 0.1 or 1.0
                y0, y1 = y0 - pad, y1 + pad
            pad = (y1 - y0) * 0.06
            y0, y1 = y0 - pad, y1 + pad
        if x1 - x0 <= 0:
            pad = abs(x0) * 0.1 or 1.0
            x0, x1 = x0 - pad, x1 + pad
        elif self._xlim is None:
            pad = (x1 - x0) * 0.02
            x0, x1 = x0 - pad, x1 + pad
        self._view = (x0, x1, y0, y1)
        return self._view

    def _layout(self):
        x0, x1, y0, y1 = self._data_view()
        fm = QFontMetricsF(self._tick_font)
        height = self.height()
        y_ticks, y_step = nice_ticks(y0, y1, max(2, int((height - 50) / 42)))
        y_labels = [format_tick(v, y_step) for v in y_ticks]
        tick_w = max((fm.horizontalAdvance(t) for t in y_labels), default=10.0)
        left = 8 + (16 if self.y_label else 0) + tick_w + 6
        top, right, bottom = 10.0, 14.0, 22 + (16 if self.x_label else 0)
        rect = QRectF(left, top, max(10.0, self.width() - left - right),
                      max(10.0, height - top - bottom))
        x_ticks, x_step = nice_ticks(x0, x1, max(2, int(rect.width() / 86)))
        return rect, (x_ticks, x_step), (y_ticks, y_labels)

    def _to_screen(self, x, y):
        x0, x1, y0, y1 = self._data_view()
        r = self._plot_rect
        sx = r.width() / (x1 - x0)
        sy = r.height() / (y1 - y0)
        return r.left() + (np.asarray(x) - x0) * sx, r.bottom() - (np.asarray(y) - y0) * sy

    def _to_data_x(self, px: float) -> float:
        x0, x1, _y0, _y1 = self._data_view()
        r = self._plot_rect
        return x0 + (px - r.left()) / max(1e-9, r.width()) * (x1 - x0)

    def _build_geometry(self) -> None:
        key = (self._view, self._plot_rect.width(), self._plot_rect.height(),
               self._plot_rect.left(), self._plot_rect.top())
        rebuild_all = key != self._geometry_key
        self._geometry_key = key
        columns = max(1, int(self._plot_rect.width()))
        for s in self._series.values():
            if not (rebuild_all or s.dirty):
                continue
            s.dirty = False
            s.polys, s.bands, s.points = [], [], None
            if s.x.size == 0:
                continue
            ok = np.isfinite(s.x) & np.isfinite(s.y)
            if s.kind == "scatter":
                px, py = self._to_screen(s.x[ok], s.y[ok])
                s.points = _polygon(px, py) if px.size else None
                continue
            for start, stop in _finite_runs(ok):
                x, y = s.x[start:stop], s.y[start:stop]
                px, py = self._to_screen(x, y)
                if s.monotonic and not s.dash and px.size > 3 * columns:
                    # One band per pixel column from its min to its max, padded by half the line
                    # width: the exact envelope, and a fill is far cheaper than a stroke.
                    col = np.floor(px - self._plot_rect.left()).astype(np.int64)
                    starts = np.concatenate([[0], np.flatnonzero(np.diff(col)) + 1])
                    half = s.width / 2.0
                    lo = np.minimum.reduceat(py, starts) - half
                    hi = np.maximum.reduceat(py, starts) + half
                    bx = px[starts]
                    bx = np.concatenate([bx, [px[-1]]])
                    lo, hi = np.concatenate([lo, lo[-1:]]), np.concatenate([hi, hi[-1:]])
                    s.bands.append(_polygon(np.concatenate([bx, bx[::-1]]),
                                            np.concatenate([lo, hi[::-1]])))
                    continue
                if px.size > 2:  # drop points that land on the same half pixel as the previous
                    qx, qy = np.round(px * 2), np.round(py * 2)
                    keep = np.empty(px.size, dtype=bool)
                    keep[0] = keep[-1] = True
                    keep[1:-1] = (qx[1:-1] != qx[:-2]) | (qy[1:-1] != qy[:-2])
                    px, py = px[keep], py[keep]
                if px.size > _MAX_STRIDE_POINTS:
                    stride = int(math.ceil(px.size / _MAX_STRIDE_POINTS))
                    keep = np.r_[np.arange(0, px.size, stride), px.size - 1]
                    px, py = px[keep], py[keep]
                if px.size:
                    s.polys.append(_polygon(px, py))

    # ================================================================ painting
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if not self.has_data():
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.fillRect(self.rect(), QColor(style.SURFACE))
            self._paint_placeholder(p)
            return
        rect, x_ticks, y_ticks = self._layout()
        self._plot_rect = rect
        self._build_geometry()
        dynamic = [s for s in self._series.values() if s.dynamic]
        split = min((s.z for s in dynamic), default=math.inf)
        under, over = self._static_layers(rect, x_ticks, y_ticks, split)
        p.drawPixmap(0, 0, under)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.save()
        p.setClipRect(rect.adjusted(-1, -6, 1, 1))
        for s in sorted(dynamic, key=lambda s: s.z):
            self._paint_series(p, s)
        p.restore()
        if over is not None:
            p.drawPixmap(0, 0, over)
        p.save()
        p.setClipRect(rect.adjusted(-1, -6, 1, 1))
        self._paint_span(p, rect)
        for m in self._markers.values():
            self._paint_marker(p, m)
        p.restore()
        self._paint_legend(p, rect)
        self._paint_hover(p, rect)

    def _static_layers(self, rect, x_ticks, y_ticks, split):
        """The cached background (axes, guides, static series below the dynamic ones) and the
        static series above them (None when there are none)."""
        dpr = self.devicePixelRatioF()
        key = (self._view, (rect.left(), rect.top(), rect.width(), rect.height()),
               (self.width(), self.height()), dpr, self._static_rev, split)
        if self._layers is not None and self._layers[0] == key:
            return self._layers[1], self._layers[2]
        static = sorted((s for s in self._series.values() if not s.dynamic), key=lambda s: s.z)

        def canvas(fill):
            pixmap = QPixmap(max(1, int(math.ceil(self.width() * dpr))),
                             max(1, int(math.ceil(self.height() * dpr))))
            pixmap.setDevicePixelRatio(dpr)
            pixmap.fill(fill)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            return pixmap, painter

        under, p = canvas(QColor(style.SURFACE))
        self._paint_axes(p, rect, *x_ticks, *y_ticks)
        p.setClipRect(rect.adjusted(-1, -6, 1, 1))
        for v in self._vlines.values():
            px = float(self._to_screen(v.x, 0.0)[0])
            pen = QPen(v.color, 1.2)
            if v.dash:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(px, rect.top()), QPointF(px, rect.bottom()))
        for s in static:
            if s.z < split:
                self._paint_series(p, s)
        p.end()
        over = None
        above = [s for s in static if s.z >= split]
        if above:
            over, p = canvas(Qt.GlobalColor.transparent)
            p.setClipRect(rect.adjusted(-1, -6, 1, 1))
            for s in above:
                self._paint_series(p, s)
            p.end()
        self._layers = (key, under, over)
        return under, over

    def _paint_series(self, p: QPainter, s: _Series) -> None:
        if s.kind == "scatter":
            if s.points is None:
                return
            for color, width in ((QColor("#ffffff"), s.size + 2.0), (s.color, s.size)):
                pen = QPen(color, width)  # round points in one call each: a white rim, the dot
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawPoints(s.points)
            return
        if s.bands:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(s.color)
            for band in s.bands:
                p.drawPolygon(band)
        if s.polys:
            pen = QPen(s.color, s.width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            if s.dash:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for poly in s.polys:
                p.drawPolyline(poly)

    def _paint_placeholder(self, p: QPainter) -> None:
        r = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        pen = QPen(QColor("#dfe3e8"), 1.2)
        pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(QColor("#fafbfc"))
        p.drawRoundedRect(r, 8, 8)
        p.setPen(QColor(style.FAINT))
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   self._placeholder or "No data")

    def _paint_axes(self, p, rect, x_ticks, x_step, y_ticks, y_labels) -> None:
        p.setFont(self._tick_font)
        fm = QFontMetricsF(self._tick_font)
        grid = QPen(QColor(style.GRID), 1)
        text = QColor(style.MUTED)
        xs, _ = self._to_screen(x_ticks, np.zeros_like(x_ticks))
        _, ys = self._to_screen(np.zeros_like(y_ticks), y_ticks)
        for px, value in zip(np.atleast_1d(xs).tolist(), x_ticks.tolist()):
            if rect.left() - 0.5 <= px <= rect.right() + 0.5:
                p.setPen(grid)
                p.drawLine(QPointF(px, rect.top()), QPointF(px, rect.bottom()))
                p.setPen(text)
                label = format_tick(value, x_step)
                w = fm.horizontalAdvance(label)
                p.drawText(QPointF(px - w / 2, rect.bottom() + 4 + fm.ascent()), label)
        for py, label in zip(np.atleast_1d(ys).tolist(), y_labels):
            if rect.top() - 0.5 <= py <= rect.bottom() + 0.5:
                p.setPen(grid)
                p.drawLine(QPointF(rect.left(), py), QPointF(rect.right(), py))
                p.setPen(text)
                w = fm.horizontalAdvance(label)
                p.drawText(QPointF(rect.left() - 6 - w, py + fm.ascent() / 2 - 1), label)
        p.setPen(QPen(QColor("#c9ced6"), 1))
        p.drawLine(QPointF(rect.left(), rect.bottom()), QPointF(rect.right(), rect.bottom()))
        p.drawLine(QPointF(rect.left(), rect.top()), QPointF(rect.left(), rect.bottom()))
        p.setFont(self._label_font)
        p.setPen(QColor(style.TEXT_SOFT))
        lfm = QFontMetricsF(self._label_font)
        if self.x_label:
            w = lfm.horizontalAdvance(self.x_label)
            p.drawText(QPointF(rect.center().x() - w / 2, self.height() - 5), self.x_label)
        if self.y_label:
            p.save()
            p.translate(4 + lfm.ascent(), rect.center().y())
            p.rotate(-90)
            w = lfm.horizontalAdvance(self.y_label)
            p.drawText(QPointF(-w / 2, 0), self.y_label)
            p.restore()

    def _span_pixels(self):
        if self._span is None:
            return None
        xs, _ = self._to_screen(np.array(self._span), np.zeros(2))
        return float(xs[0]), float(xs[1])

    def _paint_span(self, p, rect) -> None:
        px = self._span_pixels()
        if px is None:
            return
        a, b = px
        accent = QColor(style.ACCENT)
        if a > rect.left():  # outside the window: dimmed; inside: untouched
            p.fillRect(QRectF(rect.left(), rect.top(), a - rect.left(), rect.height()), _VEIL)
        if b < rect.right():
            p.fillRect(QRectF(b, rect.top(), rect.right() - b, rect.height()), _VEIL)
        edge = QColor(accent)
        edge.setAlpha(150)
        p.setPen(QPen(edge, 1.4))
        p.drawLine(QPointF(a, rect.top()), QPointF(a, rect.bottom()))
        p.drawLine(QPointF(b, rect.top()), QPointF(b, rect.bottom()))
        if self._span_editable:
            hot = self._drag
            if hot is None and self._mouse is not None:
                hot = self._span_hit(self._mouse.x())
            for name, x in (("lo", a), ("hi", b)):
                grip = QRectF(x - 3.5, rect.center().y() - 13, 7, 26)
                p.setPen(QPen(accent, 1.3))
                p.setBrush(QColor("#dbe7ff") if hot in (name, "body") else QColor("#ffffff"))
                p.drawRoundedRect(grip, 3, 3)

    def _paint_marker(self, p, m: _Marker) -> None:
        sx, sy = self._to_screen(m.x, m.y)
        c = QPointF(float(sx), float(sy))
        p.setPen(QPen(QColor("#ffffff"), 1.4))
        p.setBrush(m.color)
        r = m.size
        if m.shape == "star":
            pts = []
            for k in range(10):
                angle = -math.pi / 2 + k * math.pi / 5
                rr = r if k % 2 == 0 else r * 0.45
                pts.append(QPointF(c.x() + rr * math.cos(angle), c.y() + rr * math.sin(angle)))
            p.drawPolygon(QPolygonF(pts))
        elif m.shape == "diamond":
            p.drawPolygon(QPolygonF([QPointF(c.x(), c.y() - r), QPointF(c.x() + r, c.y()),
                                     QPointF(c.x(), c.y() + r), QPointF(c.x() - r, c.y())]))
        else:
            p.drawEllipse(c, r * 0.6, r * 0.6)
        if m.label:
            p.setFont(self._label_font)
            p.setPen(m.color.darker(115))
            p.drawText(QPointF(c.x() + r + 3, c.y() - r * 0.4), m.label)

    def _paint_legend(self, p, rect) -> None:
        entries = [s for s in self._series.values() if s.label]  # in the order they were added
        if not entries:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setFont(self._tick_font)
        fm = QFontMetricsF(self._tick_font)
        line_h = fm.height() + 2
        width = max(fm.horizontalAdvance(s.label) for s in entries) + 34
        height = line_h * len(entries) + 8
        x = rect.left() + 8 if "left" in self.legend_corner else rect.right() - width - 8
        y = rect.top() + 6 if "top" in self.legend_corner else rect.bottom() - height - 6
        p.setPen(QPen(QColor("#e3e7ec"), 1))
        p.setBrush(QColor(255, 255, 255, 225))
        p.drawRoundedRect(QRectF(x, y, width, height), 6, 6)
        for i, s in enumerate(entries):
            cy = y + 4 + line_h * i + line_h / 2
            if s.kind == "scatter":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(s.color)
                p.drawEllipse(QPointF(x + 16, cy), 3.5, 3.5)
            else:
                pen = QPen(s.color, 2)
                if s.dash:
                    pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawLine(QPointF(x + 8, cy), QPointF(x + 24, cy))
            p.setPen(QColor(style.TEXT_SOFT))
            p.drawText(QPointF(x + 30, cy + fm.ascent() / 2 - 1), s.label)

    def _hover_point(self):
        s = self._series.get(self._hover_key) if self._hover_key else None
        if s is None or self._mouse is None or s.x.size == 0:
            return None
        if not self._plot_rect.contains(self._mouse):
            return None
        ok = np.isfinite(s.x) & np.isfinite(s.y)
        if not ok.any():
            return None
        x, y = s.x[ok], s.y[ok]
        if s.monotonic:
            target = self._to_data_x(self._mouse.x())
            i = int(np.clip(np.searchsorted(x, target), 1, x.size - 1)) if x.size > 1 else 0
            if x.size > 1 and abs(x[i - 1] - target) <= abs(x[i] - target):
                i -= 1
        else:
            px, py = self._to_screen(x, y)
            i = int(np.argmin((px - self._mouse.x()) ** 2 + (py - self._mouse.y()) ** 2))
        return float(x[i]), float(y[i])

    def _paint_hover(self, p, rect) -> None:
        if self._drag is not None or self._hover_format is None:
            return
        point = self._hover_point()
        if point is None:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sx, sy = self._to_screen(point[0], point[1])
        c = QPointF(float(sx), float(sy))
        guide = QPen(QColor("#9aa1aa"), 1)
        guide.setStyle(Qt.PenStyle.DotLine)
        p.setPen(guide)
        p.drawLine(QPointF(c.x(), rect.top()), QPointF(c.x(), rect.bottom()))
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.setBrush(QColor(style.TEXT))
        p.drawEllipse(c, 4, 4)
        text = self._hover_format(*point)
        p.setFont(self._tick_font)
        fm = QFontMetricsF(self._tick_font)
        w, h = fm.horizontalAdvance(text) + 16, fm.height() + 8
        box = QRectF(rect.right() - w - 6, rect.top() + 6, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(31, 35, 40, 225))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor("#ffffff"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # ================================================================ interaction
    def _span_hit(self, x: float) -> Optional[str]:
        if not self._span_editable or self._span is None or self._plot_rect.isEmpty():
            return None
        a, b = self._span_pixels()
        if abs(x - a) <= _EDGE_GRAB and abs(x - a) <= abs(x - b):
            return "lo"
        if abs(x - b) <= _EDGE_GRAB:
            return "hi"
        if a < x < b:
            return "body"
        return None

    def _clamp_span(self, lo: float, hi: float) -> Tuple[float, float]:
        if self._span_limits is not None:
            lim_lo, lim_hi = self._span_limits
            lo, hi = max(lim_lo, min(lo, lim_hi)), max(lim_lo, min(hi, lim_hi))
        return lo, hi

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._plot_rect.isEmpty():
            return super().mousePressEvent(event)
        pos = event.position()
        if not self._plot_rect.adjusted(-_EDGE_GRAB, 0, _EDGE_GRAB, 0).contains(pos):
            return
        hit = self._span_hit(pos.x())
        if hit is None:
            return
        self._drag = hit
        self._drag_origin = (self._to_data_x(pos.x()), self._span[0], self._span[1])
        if hit == "body":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        self._mouse = event.position()
        if self._drag is None:
            inside = self._plot_rect.contains(self._mouse)
            hit = self._span_hit(self._mouse.x()) if inside else None
            self.setCursor(Qt.CursorShape.SizeHorCursor if hit in ("lo", "hi")
                           else Qt.CursorShape.OpenHandCursor if hit == "body"
                           else Qt.CursorShape.CrossCursor if self._hover_format and inside
                           else Qt.CursorShape.ArrowCursor)
            self.update()
            return
        x = self._to_data_x(self._mouse.x())
        origin, lo0, hi0 = self._drag_origin
        if self._drag == "lo":
            lo, hi = self._clamp_span(min(x, self._span[1]), self._span[1])
        elif self._drag == "hi":
            lo, hi = self._clamp_span(self._span[0], max(x, self._span[0]))
        else:
            delta = x - origin
            if self._span_limits is not None:
                delta = max(self._span_limits[0] - lo0, min(delta, self._span_limits[1] - hi0))
            lo, hi = lo0 + delta, hi0 + delta
        if [lo, hi] != self._span:
            self._span = [lo, hi]
            self.update()
            self.spanMoved.emit(lo, hi)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            if self._span is not None:
                self.spanEdited.emit(self._span[0], self._span[1])
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._mouse = None
        self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:
        self._geometry_key = None
        super().resizeEvent(event)
