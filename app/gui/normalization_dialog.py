"""The Normalize Intensity tool window: choose a region, try the methods, see what they do.

The dialog edits a *draft* :class:`~app.core.normalization.Normalization`. While it is open the
canvas shows the draft (``CanvasView.set_frame_source``), so every control previews at once;
only Apply makes it the session's normalization (one recorded command). Nothing here touches
the images: a draft and an applied normalization are settings, turned into per-frame lookup
tables on the fly.

What the user sees:

* the region as a rectangle on the image, drawn, moved and resized with the mouse
  (:class:`RegionTool`),
* the region's histogram on the current frame, original and normalized, over the reference's
  (:class:`HistogramPlot`),
* the region's brightness and contrast on every frame of the range, before and after
  (:class:`FramesChart`; click it to go to a frame). The histograms behind it are read on a
  background thread (:class:`HistogramScan`), so the window stays responsive on long sequences.

The MainWindow owns the session: the dialog reports ``applyRequested`` / ``removeRequested`` /
``frameRequested`` and is told about session changes through :meth:`NormalizationDialog.sync`.
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.core.image_sequence import ImageSequence
from app.core.normalization import (
    DEFAULT_METHOD,
    METHODS,
    Normalization,
    clip_region,
    histogram_stats,
    map_histogram,
    region_histogram,
)
from app.scripting.session import FRAME, NORMALIZATION, RANGE

METHOD_LABELS = {
    "gain": "Brightness (gain)",
    "offset": "Brightness (offset)",
    "linear": "Brightness and contrast",
    "percentile": "Percentile range",
    "histogram": "Full histogram",
}
METHOD_HELP = {
    "gain": "Scales each frame so the region is as bright as on the reference frame. "
            "For lighting that flickers or fades.",
    "offset": "Adds a constant so the region is as bright as on the reference frame. "
              "For a drifting black level.",
    "linear": "Matches the region's mean and spread: gain and offset together. "
              "A good first choice.",
    "percentile": "Maps a dark and a bright percentile of the region onto the reference's. "
                  "Highlights, dust and dead pixels beyond them have no influence.",
    "histogram": "Matches the whole gray-value distribution, so it also corrects nonlinear "
                 "changes. The strongest method: it also follows real changes of what the "
                 "region shows.",
}
REGION_HINT = ("Drag on the image to draw the region. Drag inside it to move it, "
               "its edges or corners to resize it.")
EMPTY_HINT = ("Drag a rectangle on the image over the area whose brightness should stay the "
              "same in every frame:\nthe specimen, or a part of the background that does not "
              "change.")

# Chart colors, shared with the Cleanup dialog's palette.
AFTER_COLOR = QColor("#2a78d6")  # normalized
BEFORE_COLOR = QColor("#8a9099")  # original
REFERENCE_FILL = QColor("#dfe3e8")  # the reference frame's histogram (the target)
INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
GRID = QColor("#d6dade")
REGION_COLOR = QColor("#38bdf8")  # the region on the canvas (not an ROI yellow, not a marker green)

_SMOOTH = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0  # display only: hides the comb of a stretch


def _small_font(widget: QWidget, pixels: int = 10) -> QFont:
    font = QFont(widget.font())
    font.setPixelSize(pixels)
    return font


class HistogramScan(QObject):
    """Reads the region histogram of a list of frames without blocking the GUI.

    A plain :class:`ImageSequence` is decoded on a worker thread through its own
    :meth:`~ImageSequence.reader` (decoding releases the interpreter lock); results arrive as
    queued signals on the GUI thread. Other sequences (an aligned pair: two frames) are read
    directly. Every :meth:`start` and :meth:`stop` takes a new token; results of an earlier
    scan, still queued, are dropped by the receiver."""

    frameDone = Signal(int, int, object)  # token, global frame index, histogram
    failed = Signal(int, str)
    finished = Signal(int)

    def __init__(self, parent=None, *, background: bool = True):
        super().__init__(parent)
        self.background = background
        self.token = 0
        self._cancel: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, sequence, region, indices) -> int:
        self.stop()  # takes the new token
        indices = list(indices)
        if not indices:
            self.finished.emit(self.token)
            return self.token
        cancel = self._cancel = threading.Event()
        if self.background and type(sequence) is ImageSequence:
            self._thread = threading.Thread(
                target=self._run, daemon=True, name="ecm-histogram-scan",
                args=(self.token, cancel, sequence.reader(), tuple(region), indices))
            self._thread.start()
        else:
            self._run(self.token, cancel, sequence, tuple(region), indices)
        return self.token

    def stop(self) -> None:
        """Abandon the running scan (its thread ends after the frame it is decoding). Its
        results already queued carry the old token, so they are dropped even when no new scan
        follows."""
        self.token += 1
        if self._cancel is not None:
            self._cancel.set()
        self._cancel = self._thread = None

    def wait(self, timeout: float = 30.0) -> None:
        """Block until the worker thread has ended (tests; the results are still queued)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, token: int, cancel: threading.Event, frames, region, indices) -> None:
        try:
            try:
                for index in indices:
                    if cancel.is_set():
                        return
                    hist = region_histogram(frames.load_bgr(index), region)
                    if cancel.is_set():
                        return
                    self.frameDone.emit(token, index, hist)
            except (OSError, ValueError, IndexError, cv2.error) as exc:
                if not cancel.is_set():
                    self.failed.emit(token, str(exc))
                return
            self.finished.emit(token)
        except RuntimeError:
            pass  # the dialog (and this object) was deleted while a frame was being decoded


class HistogramPlot(QWidget):
    """The region's gray-value distribution on the current frame: the reference frame's as a
    filled shape (the target), the frame's original as a gray line and normalized as a blue
    line. When the method works, the blue line lies on the filled shape."""

    LABEL_H = 13

    def __init__(self):
        super().__init__()
        self._curves = (None, None, None)  # reference, original, normalized
        self.setMinimumSize(260, 104)

    def set_histograms(self, reference, original, normalized) -> None:
        self._curves = tuple(self._curve(h) for h in (reference, original, normalized))
        self.update()

    @staticmethod
    def _curve(hist):
        if hist is None:
            return None
        hist = np.asarray(hist, dtype=np.float64)
        total = hist.sum()
        if total <= 0:
            return None
        # Smoothed for display; what the kernel pushes past pure black or white is put back
        # on the end levels, so a saturated pile-up keeps its full weight.
        spread = np.convolve(hist / total, _SMOOTH)
        half = len(_SMOOTH) // 2
        curve = spread[half:-half].copy()
        curve[0] += spread[:half].sum()
        curve[-1] += spread[-half:].sum()
        return curve

    def _top(self) -> float:
        tops = []
        for curve in self._curves:
            if curve is not None:
                # A saturated pile-up at pure black or white must not flatten everything else.
                inner = float(curve[2:-2].max())
                tops.append(inner if inner > 0 else float(curve.max()))
        return max(tops) * 1.08 if tops and max(tops) > 0 else 1.0

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        rect = QRectF(1, 3, self.width() - 2, self.height() - self.LABEL_H - 4)
        reference, original, normalized = self._curves
        top = self._top()
        painter.setClipRect(rect.adjusted(0, -1, 0, 1))

        def points(curve):
            x = rect.left() + np.arange(256) / 255.0 * rect.width()
            y = rect.bottom() - np.minimum(curve / top, 1.0) * rect.height()
            return [QPointF(float(a), float(b)) for a, b in zip(x, y)]

        if reference is not None:
            outline = points(reference)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(REFERENCE_FILL)
            painter.drawPolygon(QPolygonF([QPointF(rect.left(), rect.bottom()), *outline,
                                           QPointF(rect.right(), rect.bottom())]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for curve, color, width in ((original, BEFORE_COLOR, 1.2), (normalized, AFTER_COLOR, 1.6)):
            if curve is not None:
                painter.setPen(QPen(color, width))
                painter.drawPolyline(QPolygonF(points(curve)))
        painter.setClipping(False)

        painter.setPen(QPen(GRID, 1))
        baseline = rect.bottom() + 0.5
        painter.drawLine(QPointF(rect.left(), baseline), QPointF(rect.right(), baseline))
        painter.setFont(_small_font(self))
        painter.setPen(MUTED)
        labels = QRectF(rect.left(), rect.bottom() + 1, rect.width(), self.LABEL_H)
        painter.drawText(labels, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "0  dark")
        painter.drawText(labels, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "bright  255")


class FramesChart(QWidget):
    """One lane per quantity (each on its own scale) over the frames of the tracked range:
    the original values as a gray line, the normalized ones as a blue line, the reference
    frame's value as a dotted level. Frames not read yet leave a gap. A click or drag asks for
    that frame (``frameRequested``)."""

    frameRequested = Signal(int)

    LANE_H = 62
    TITLE_H = 15
    PAD = 6

    def __init__(self):
        super().__init__()
        self._first = self._last = self._current = 0
        self._lanes = []  # (title, before, after, target, decimals)
        self._hint = ""
        self._dragging = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(260, 2 * self.LANE_H + self.PAD)

    def set_current(self, index: int) -> None:
        if index != self._current:
            self._current = index
            self.update()

    def set_lanes(self, first: int, lanes) -> None:
        """The lanes ``(title, original, normalized, reference level, decimals)``; the value
        arrays hold one entry per frame from global frame ``first`` on (NaN = not read yet)."""
        self._lanes = list(lanes)
        self._first = first
        self._last = first + (len(self._lanes[0][1]) - 1 if self._lanes else 0)
        self.update()

    def set_hint(self, text: str) -> None:
        """Text shown instead of the lanes (no region yet)."""
        self._hint = text
        self.update()

    # ---- geometry -------------------------------------------------------
    def _lane_rect(self, i: int) -> QRectF:
        top = i * (self.LANE_H + self.PAD)
        return QRectF(4, top + self.TITLE_H, self.width() - 8, self.LANE_H - self.TITLE_H - 2)

    def _x_of(self, index, rect: QRectF):
        span = self._last - self._first
        if span <= 0:
            return rect.center().x() + 0 * np.asarray(index, dtype=float)
        return rect.left() + (np.asarray(index, dtype=float) - self._first) / span * rect.width()

    def _frame_at(self, x: float) -> int:
        rect = self._lane_rect(0)
        span = self._last - self._first
        if span <= 0 or rect.width() <= 0:
            return self._first
        fraction = min(1.0, max(0.0, (x - rect.left()) / rect.width()))
        return self._first + int(round(fraction * span))

    # ---- input ----------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._lanes and not self._hint:
            self._dragging = True
            self.frameRequested.emit(self._frame_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if not self._lanes or self._hint:
            return
        frame = self._frame_at(event.position().x())
        if self._dragging:
            self.frameRequested.emit(frame)
            return
        parts = [f"Frame {frame}"]
        for title, before, after, _target, decimals in self._lanes:
            i = frame - self._first
            if 0 <= i < len(before) and np.isfinite(before[i]):
                parts.append(f"{title}: {before[i]:.{decimals}f} → {after[i]:.{decimals}f}")
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(parts), self)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False

    # ---- painting -------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        if self._hint or not self._lanes:
            painter.setPen(MUTED)
            painter.drawText(QRectF(self.rect()).adjusted(16, 8, -16, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._hint)
            return
        frames = np.arange(self._first, self._last + 1)
        for i, (title, before, after, target, decimals) in enumerate(self._lanes):
            rect = self._lane_rect(i)
            values = np.concatenate([before, after, [target]])
            values = values[np.isfinite(values)]
            low, high = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
            pad = (high - low) * 0.12 or max(1.0, abs(high) * 0.02)
            low, high = low - pad, high + pad

            def y_of(value):
                return rect.bottom() - (np.asarray(value, dtype=float) - low) / (high - low) * rect.height()

            painter.setPen(QPen(GRID, 1))
            baseline = rect.bottom() + 0.5
            painter.drawLine(QPointF(rect.left(), baseline), QPointF(rect.right(), baseline))
            if np.isfinite(target):
                painter.setPen(QPen(MUTED, 1, Qt.PenStyle.DotLine))
                y = float(y_of(target))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            x = self._x_of(frames, rect)
            for series, color, width in ((before, BEFORE_COLOR, 1.2), (after, AFTER_COLOR, 1.8)):
                self._draw_series(painter, x, y_of(series), np.isfinite(series), QPen(color, width))

            painter.setFont(_small_font(self))
            painter.setPen(INK)
            header = QRectF(rect.left(), rect.top() - self.TITLE_H, rect.width(), self.TITLE_H)
            painter.drawText(header, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            c = self._current - self._first
            if 0 <= c < len(before) and np.isfinite(before[c]):
                painter.setPen(MUTED)
                painter.drawText(header, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                                 f"this frame: {before[c]:.{decimals}f} → {after[c]:.{decimals}f}")
            if self._first <= self._current <= self._last:
                px = float(self._x_of(self._current, rect))
                painter.setPen(QPen(INK, 1))
                painter.drawLine(QPointF(px, rect.top()), QPointF(px, rect.bottom()))

    @staticmethod
    def _draw_series(painter: QPainter, x, y, known, pen: QPen) -> None:
        """Polylines through each run of known frames; a lone known frame is a dot."""
        painter.setPen(pen)
        indices = np.flatnonzero(known)
        if indices.size == 0:
            return
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if run.size == 1:
                painter.setBrush(pen.color())
                painter.drawEllipse(QPointF(float(x[run[0]]), float(y[run[0]])), 1.6, 1.6)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                painter.drawPolyline(QPolygonF([QPointF(float(x[j]), float(y[j])) for j in run]))


class RegionTool:
    """Canvas interaction (duck-typed, see ``CanvasView.set_interaction``) that draws, moves
    and resizes the dialog's region. The rectangle follows the mouse; the histograms are read
    again only when the button is released."""

    GRIP = 7.0  # screen px around an edge that grabs it
    CURSORS = {
        "move": Qt.CursorShape.SizeAllCursor,
        "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor,
        "t": Qt.CursorShape.SizeVerCursor, "b": Qt.CursorShape.SizeVerCursor,
        "tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
        "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor,
    }

    def __init__(self, dialog: "NormalizationDialog"):
        self.dialog = dialog
        self.canvas = dialog.canvas
        self._mode = None  # what the pressed drag does: "new", "move" or the grabbed edges
        self._start = None  # image point of the press
        self._origin = None  # the region's corners (x0, y0, x1, y1) at the press

    def _corners(self):
        region = self.dialog.region
        if region is None:
            return None
        x, y, w, h = region
        return float(x), float(y), float(x + w), float(y + h)

    def _hit(self, event) -> str:
        """Which part of the region is under the mouse ("" = outside: a new rectangle)."""
        corners = self._corners()
        if corners is None:
            return ""
        a = self.canvas.image_to_screen(corners[0], corners[1])
        b = self.canvas.image_to_screen(corners[2], corners[3])
        pos, grip = event.position(), self.GRIP
        if not (a.x() - grip <= pos.x() <= b.x() + grip and a.y() - grip <= pos.y() <= b.y() + grip):
            return ""
        edges = ""
        if abs(pos.y() - a.y()) <= grip:
            edges += "t"
        elif abs(pos.y() - b.y()) <= grip:
            edges += "b"
        if abs(pos.x() - a.x()) <= grip:
            edges += "l"
        elif abs(pos.x() - b.x()) <= grip:
            edges += "r"
        return edges or "move"

    def _dragged(self, image_pt):
        """The rectangle (x0, y0, x1, y1) the current drag describes."""
        x, y = image_pt.x(), image_pt.y()
        if self._mode == "new":
            return self._start[0], self._start[1], x, y
        x0, y0, x1, y1 = self._origin
        dx, dy = x - self._start[0], y - self._start[1]
        if self._mode == "move":
            height, width = self.dialog.image_size
            dx = min(max(dx, -x0), width - x1)
            dy = min(max(dy, -y0), height - y1)
            return x0 + dx, y0 + dy, x1 + dx, y1 + dy
        if "l" in self._mode:
            x0 += dx
        if "r" in self._mode:
            x1 += dx
        if "t" in self._mode:
            y0 += dy
        if "b" in self._mode:
            y1 += dy
        return x0, y0, x1, y1

    def on_press(self, image_pt, event) -> None:
        self._mode = self._hit(event) or "new"
        self._start = (image_pt.x(), image_pt.y())
        self._origin = self._corners()

    def on_move(self, image_pt, event) -> None:
        if self._mode is None:
            self.canvas.setCursor(self.CURSORS.get(self._hit(event), Qt.CursorShape.CrossCursor))
            return
        self.dialog.preview_region(self._dragged(image_pt))

    def on_release(self, image_pt, event) -> None:
        if self._mode is None:
            return
        rectangle = self._dragged(image_pt)
        self._mode = self._start = self._origin = None
        self.dialog.commit_drag(rectangle)

    def on_cancel(self) -> None:
        self._mode = self._start = self._origin = None
        self.canvas.unsetCursor()
        self.dialog.tool_released(self)


class NormalizationDialog(QDialog):
    """The Normalize Intensity window (see the module docstring)."""

    applyRequested = Signal(object)  # the draft Normalization
    removeRequested = Signal()
    frameRequested = Signal(int)

    CURVE_DELAY_MS = 60  # the range chart follows the controls after a short pause

    def __init__(self, window, *, background_scan: bool = True):
        super().__init__(window)
        self.setWindowTitle("Normalize Intensity")
        self.setModal(False)
        self._window = window
        self.state = window.state
        self.canvas = window.canvas
        self.region: Optional[tuple] = None  # (x, y, width, height), None until one is drawn
        self._drag_rect = None  # the rectangle being dragged (image coordinates), if any
        self._view = None  # NormalizedFrames of the draft
        self._tool: Optional[RegionTool] = None
        self._arming = False
        self._showing_original = False
        self._error = ""
        self._closed = False
        self._stats = {}  # frame index -> (mean, std) of the original region
        self._scan = HistogramScan(self, background=background_scan)
        self._scan.frameDone.connect(self._on_scan_frame)
        self._scan.failed.connect(self._on_scan_failed)
        self._scan.finished.connect(self._on_scan_finished)
        self._scanning = False
        self._curve_timer = QTimer(self)
        self._curve_timer.setSingleShot(True)
        self._curve_timer.setInterval(self.CURVE_DELAY_MS)
        self._curve_timer.timeout.connect(self._update_curves)

        intro = QLabel("Evens out brightness changes between frames. The images themselves are "
                       "never changed: tracking and the display read them through the "
                       "normalization, which you can adjust or remove at any time.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #5b6168;")

        # ---- region ----------------------------------------------------------
        self.region_label = QLabel()
        self.adjust_btn = QPushButton("Draw on image")
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.setToolTip(REGION_HINT)
        self.adjust_btn.toggled.connect(self._on_adjust_toggled)
        self.whole_btn = QPushButton("Whole image")
        self.whole_btn.setToolTip("Use the complete frame as the region")
        self.whole_btn.clicked.connect(self._use_whole_image)
        region_hint = QLabel(REGION_HINT)
        region_hint.setWordWrap(True)
        region_hint.setStyleSheet("color: #8a9099;")
        region_row = QHBoxLayout()
        region_row.addWidget(self.region_label, stretch=1)
        region_row.addWidget(self.adjust_btn)
        region_row.addWidget(self.whole_btn)
        region_box = QGroupBox("Region")
        region_layout = QVBoxLayout(region_box)
        region_layout.addLayout(region_row)
        region_layout.addWidget(region_hint)

        # ---- method ----------------------------------------------------------
        self.method_combo = QComboBox()
        for method in METHODS:
            self.method_combo.addItem(METHOD_LABELS[method], method)
        self.method_combo.setCurrentIndex(METHODS.index(DEFAULT_METHOD))
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self.method_help = QLabel()
        self.method_help.setWordWrap(True)
        self.method_help.setStyleSheet("color: #5b6168;")
        self.method_help.setMinimumHeight(34)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(100)
        self.strength_slider.setToolTip("0 % leaves the frames as they are, 100 % applies the "
                                        "full correction")
        self.strength_slider.valueChanged.connect(self._on_strength_changed)
        self.strength_label = QLabel("100 %")
        self.strength_label.setMinimumWidth(44)
        self.strength_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.low_box = QDoubleSpinBox()
        self.high_box = QDoubleSpinBox()
        for box, value in ((self.low_box, 1.0), (self.high_box, 99.0)):
            box.setDecimals(1)
            box.setSingleStep(0.5)
            box.setSuffix(" %")
            box.setKeyboardTracking(False)
            box.setValue(value)
        self.low_box.setRange(0.0, 49.0)
        self.high_box.setRange(51.0, 100.0)
        self.low_box.setValue(1.0)
        self.high_box.setValue(99.0)
        self.low_box.valueChanged.connect(self._on_draft_changed)
        self.high_box.valueChanged.connect(self._on_draft_changed)
        self.percentile_label = QLabel("Percentiles")
        self.percentile_row = QWidget()
        self.percentile_row.setObjectName("plainRow")
        percentiles = QHBoxLayout(self.percentile_row)
        percentiles.setContentsMargins(0, 0, 0, 0)
        percentiles.addWidget(QLabel("dark"))
        percentiles.addWidget(self.low_box)
        percentiles.addSpacing(10)
        percentiles.addWidget(QLabel("bright"))
        percentiles.addWidget(self.high_box)
        percentiles.addStretch(1)
        method_grid = QGridLayout()
        method_grid.setColumnStretch(1, 1)
        method_grid.addWidget(QLabel("Method"), 0, 0)
        method_grid.addWidget(self.method_combo, 0, 1, 1, 2)
        method_grid.addWidget(self.method_help, 1, 1, 1, 2)
        method_grid.addWidget(QLabel("Strength"), 2, 0)
        method_grid.addWidget(self.strength_slider, 2, 1)
        method_grid.addWidget(self.strength_label, 2, 2)
        # Only the percentile method has these: hidden otherwise, their space kept so the
        # window does not jump when the method changes.
        method_grid.addWidget(self.percentile_label, 3, 0)
        method_grid.addWidget(self.percentile_row, 3, 1, 1, 2)
        for widget in (self.percentile_label, self.percentile_row):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
        method_box = QGroupBox("Method")
        method_box.setLayout(method_grid)

        # ---- this frame ------------------------------------------------------
        self.histogram = HistogramPlot()
        self.frame_note = QLabel()
        self.frame_note.setStyleSheet("color: #5b6168;")
        frame_box = QGroupBox("Region histogram on this frame")
        frame_layout = QVBoxLayout(frame_box)
        frame_layout.addWidget(self._legend((REFERENCE_FILL, "reference frame (target)", True),
                                            (BEFORE_COLOR, "original", False),
                                            (AFTER_COLOR, "normalized", False)))
        frame_layout.addWidget(self.histogram)
        frame_layout.addWidget(self.frame_note)

        # ---- the range -------------------------------------------------------
        self.chart = FramesChart()
        self.chart.frameRequested.connect(self.frameRequested)
        self.range_note = QLabel()
        self.range_note.setWordWrap(True)
        range_box = QGroupBox("Region over the tracked range")
        range_layout = QVBoxLayout(range_box)
        range_layout.addWidget(self._legend((BEFORE_COLOR, "original", False),
                                            (AFTER_COLOR, "normalized", False),
                                            (MUTED, "reference level (dotted)", False)))
        range_layout.addWidget(self.chart)
        range_layout.addWidget(self.range_note)

        # ---- actions ---------------------------------------------------------
        self.stale_note = QLabel()
        self.stale_note.setWordWrap(True)
        self.stale_note.setStyleSheet("color: #92400e; background: #fef3c7; border-radius: 6px; "
                                      "padding: 6px 8px;")
        self.stale_note.hide()
        self.remove_btn = QPushButton("Remove normalization")
        self.remove_btn.setToolTip("Track and show the original images again, and close")
        self.remove_btn.clicked.connect(self.removeRequested)
        self.status_label = QLabel()
        self.original_btn = QPushButton("Show original")
        self.original_btn.setToolTip("Hold down to see the image without the normalization")
        self.original_btn.pressed.connect(lambda: self._show_original(True))
        self.original_btn.released.connect(lambda: self._show_original(False))
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("primaryButton")
        self.apply_btn.setToolTip("Use these settings for tracking and for the display")
        self.apply_btn.clicked.connect(self._on_apply)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        # No default button: Enter in a value box commits the value, it never applies.
        for button in (self.adjust_btn, self.whole_btn, self.remove_btn, self.original_btn,
                       self.apply_btn, close_btn):
            button.setAutoDefault(False)
            button.setDefault(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.status_label)
        buttons.addWidget(self.original_btn)
        buttons.addWidget(self.apply_btn)
        buttons.addWidget(close_btn)

        # Texts sit on the cards' white, not on strips of the window color.
        self.setStyleSheet("QGroupBox QLabel, QGroupBox QWidget#plainRow { background: transparent; }")
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(region_box)
        layout.addWidget(method_box)
        layout.addWidget(frame_box)
        layout.addWidget(range_box)
        layout.addWidget(self.stale_note)
        layout.addLayout(buttons)
        self.resize(560, self.sizeHint().height())

        self._after = {}  # frame index -> (mean, std) of the region through the draft
        self.canvas.add_overlay(self._paint_region)
        self._on_method_changed(rebuild=False)  # the method's help text, the percentile row
        if self.state.normalization is not None:
            self._load(self.state.normalization)
        self._rebuild()
        self.arm(force=True)

    @staticmethod
    def _legend(*entries) -> QWidget:
        row = QWidget()
        row.setObjectName("plainRow")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for color, text, filled in entries:
            swatch = QLabel()
            swatch.setFixedSize(14, 10 if filled else 3)
            swatch.setStyleSheet(f"background: {color.name()}; border-radius: 1px;")
            label = QLabel(text)
            label.setStyleSheet("color: #5b6168; font-size: 11px;")
            layout.addWidget(swatch)
            layout.addWidget(label)
            layout.addSpacing(10)
        layout.addStretch(1)
        return row

    # ================================================================== the draft
    @property
    def image_size(self):
        """``(height, width)`` of the frames."""
        return self.state.image_size()

    def draft(self) -> Optional[Normalization]:
        """The settings the controls describe; None until a region exists."""
        if self.region is None:
            return None
        return Normalization(self.region, self.method_combo.currentData(),
                             strength=self.strength_slider.value() / 100.0,
                             low=self.low_box.value(), high=self.high_box.value())

    def _load(self, normalization: Normalization) -> None:
        """Show ``normalization`` in the controls (without reacting to each of them)."""
        self.region = normalization.region
        widgets = (self.method_combo, self.strength_slider, self.low_box, self.high_box)
        for widget in widgets:
            widget.blockSignals(True)
        self.method_combo.setCurrentIndex(METHODS.index(normalization.method))
        self.strength_slider.setValue(int(round(normalization.strength * 100)))
        self.low_box.setValue(normalization.low)
        self.high_box.setValue(normalization.high)
        for widget in widgets:
            widget.blockSignals(False)
        self._on_method_changed(rebuild=False)
        self.strength_label.setText(f"{self.strength_slider.value()} %")

    def is_applied(self) -> bool:
        """Whether the controls show exactly the session's normalization."""
        draft = self.draft()
        return draft is not None and draft == self.state.normalization

    # ================================================================== controls
    def _on_method_changed(self, _index=None, rebuild: bool = True) -> None:
        method = self.method_combo.currentData()
        self.method_help.setText(METHOD_HELP[method])
        percentile = method == "percentile"
        self.percentile_label.setVisible(percentile)
        self.percentile_row.setVisible(percentile)
        if rebuild:
            self._on_draft_changed()

    def _on_strength_changed(self, value: int) -> None:
        self.strength_label.setText(f"{value} %")
        self._on_draft_changed()

    def _on_draft_changed(self, *_args) -> None:
        self._rebuild(rescan=False)

    def _use_whole_image(self) -> None:
        height, width = self.image_size
        self.set_region((0, 0, width, height))

    def _on_apply(self) -> None:
        draft = self.draft()
        if draft is not None:
            self.applyRequested.emit(draft)

    def _show_original(self, on: bool) -> None:
        self._showing_original = on
        self._show_frames()

    # ============================================================ the region tool
    def arm(self, force: bool = False) -> None:
        """Give the canvas' mouse to the region tool. Without ``force`` only when nothing else
        holds it (re-arming after a range change or after another tool finished); the user's
        own request (opening the window, "Draw on image") takes it from whatever has it."""
        if self._closed or self._tool is not None or self._arming:
            return
        if self.canvas._interaction is not None and not force:
            return
        self._arming = True  # the window re-arms us when one of its tools lets go: not twice
        try:
            self._window.release_canvas_tools()  # Pan would swallow the drag; other tools end
            self._tool = RegionTool(self)
            self.canvas.set_interaction(self._tool)
        finally:
            self._arming = False
        self._sync_adjust(True)

    def disarm(self) -> None:
        tool = self._tool
        if tool is not None and self.canvas._interaction is tool:
            self.canvas.clear_interaction()  # calls tool_released
        self._tool = None
        self._sync_adjust(False)

    def tool_released(self, tool: RegionTool) -> None:
        """The canvas dropped the region tool (another tool took over, or we let go)."""
        if tool is self._tool:
            self._tool = None
            self._drag_rect = None
            self._sync_adjust(False)
            self.canvas.update()

    def _sync_adjust(self, on: bool) -> None:
        self.adjust_btn.blockSignals(True)
        self.adjust_btn.setChecked(on)
        self.adjust_btn.blockSignals(False)

    def _on_adjust_toggled(self, checked: bool) -> None:
        if checked:
            self.arm(force=True)
        else:
            self.disarm()

    def preview_region(self, rectangle) -> None:
        """A drag in progress: show the rectangle (image coordinates), nothing else."""
        self._drag_rect = rectangle
        self.canvas.update()

    def commit_drag(self, rectangle) -> None:
        """A finished drag: the rectangle ``(x0, y0, x1, y1)`` in image coordinates becomes the
        region, cut to the image. A mere click, or a drag outside the image, changes nothing."""
        self._drag_rect = None
        region = clip_region(*rectangle, *self.image_size)
        if region is not None:
            self.set_region(region)
        self.canvas.update()

    def set_region(self, region) -> None:
        """Make ``(x, y, width, height)`` (whole pixels inside the image) the draft's region."""
        region = tuple(int(v) for v in region)
        if region != self.region:
            self.region = region
            self._rebuild()
        self.canvas.update()

    def _paint_region(self, painter: QPainter, canvas) -> None:
        """Canvas overlay: the region (or the rectangle being dragged), in screen space."""
        rectangle = self._drag_rect
        if rectangle is None and self.region is not None:
            x, y, w, h = self.region
            rectangle = (x, y, x + w, y + h)
        if rectangle is None:
            return
        a = canvas.image_to_screen(rectangle[0], rectangle[1])
        b = canvas.image_to_screen(rectangle[2], rectangle[3])
        box = QRectF(a, b).normalized()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 150), 3))  # a dark halo keeps it visible on white
        painter.drawRect(box)
        pen = QPen(REGION_COLOR, 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(box)
        if self._tool is not None:  # handles only while the mouse can grab them
            painter.setPen(QPen(QColor(0, 0, 0, 170), 1))
            painter.setBrush(REGION_COLOR)
            cx, cy = box.center().x(), box.center().y()
            for x in (box.left(), cx, box.right()):
                for y in (box.top(), cy, box.bottom()):
                    if (x, y) != (cx, cy):
                        painter.drawRect(QRectF(x - 3.5, y - 3.5, 7, 7))
        painter.setFont(_small_font(canvas, 11))
        text = "Normalization region"
        metrics = painter.fontMetrics()
        chip = QRectF(box.left(), box.top() - metrics.height() - 6,
                      metrics.horizontalAdvance(text) + 10, metrics.height() + 4)
        if chip.top() < 0:
            chip.moveTop(box.top() + 4)
            chip.moveLeft(box.left() + 4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 26, 190))
        painter.drawRoundedRect(chip, 3, 3)
        painter.setPen(REGION_COLOR)
        painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

    # ============================================================= preview + data
    def _guard(self, action):
        """Run ``action``; a frame that cannot be read becomes the dialog's error text."""
        try:
            return action()
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            self._error = str(exc)
            return None

    def _rebuild(self, rescan: bool = True) -> None:
        """The draft changed: a new view of the frames, the canvas preview, both plots.
        ``rescan`` (the region or the range changed) also reads the range's histograms."""
        self._error = ""
        draft = self.draft()
        self._view = None if draft is None else self.state.normalized_frames(draft)
        self._after = {}
        if rescan:
            self._start_scan()
        self._show_frames()
        self._update_frame()
        if self._view is None:
            self._update_curves()  # the hint, at once
        else:
            self._curve_timer.start()
        self._update_state()

    def _show_frames(self) -> None:
        """Point the canvas at what the dialog previews (the draft, or the original while
        "Show original" is held)."""
        if self._closed:
            return
        if self._showing_original:
            source = self.state.sequence
        else:
            source = self._view  # None before there is a region: the session's own frames
        try:
            self.canvas.set_frame_source(source)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            self._error = str(exc)  # the canvas keeps the image it had

    def _start_scan(self) -> None:
        s = self.state
        self._stats = {}
        self._scan.stop()
        self._scanning = False
        if self._view is None:
            return
        histograms = self._view.histograms
        frames = [s.reference_index] + [i for i in range(s.reference_index, s.last_index + 1)
                                        if i != s.reference_index]
        for index in frames:
            hist = histograms.known(index)
            if hist is not None:
                self._stats[index] = histogram_stats(hist)
        missing = [i for i in frames if i not in self._stats]
        if missing:
            self._scanning = True
            self._scan.start(s.sequence, self.region, missing)

    def _on_scan_frame(self, token: int, index: int, hist) -> None:
        if token != self._scan.token or self._view is None:
            return
        self._view.histograms.put(index, hist)
        self._stats[index] = histogram_stats(hist)
        if not self._curve_timer.isActive():
            self._curve_timer.start()

    def _on_scan_failed(self, token: int, message: str) -> None:
        if token == self._scan.token:
            self._scanning = False
            self._error = message
            self._update_curves()
            self._update_state()

    def _on_scan_finished(self, token: int) -> None:
        if token == self._scan.token:
            self._scanning = False
            self._update_curves()

    def scan_done(self) -> bool:
        """True once every frame of the range has been read (or reading failed)."""
        return not self._scanning

    def _update_frame(self) -> None:
        """The histogram plot and its note for the current frame."""
        s, view = self.state, self._view
        self.chart.set_current(s.current_index)
        if view is None:
            self.histogram.set_histograms(None, None, None)
            self.frame_note.setText("")
            return

        def read():
            hist = view.histograms.get(s.current_index)
            return view.target, hist, map_histogram(hist, view.lut(s.current_index))

        curves = self._guard(read)
        if curves is None:
            self.histogram.set_histograms(None, None, None)
            self.frame_note.setText("")
            self._update_state()
            return
        self.histogram.set_histograms(*curves)
        if s.current_index == s.reference_index:
            self.frame_note.setText("This is the reference frame: the target. It is never changed. "
                                    "Go to another frame to see the effect.")
        else:
            before, after = histogram_stats(curves[1])[0], histogram_stats(curves[2])[0]
            target = histogram_stats(curves[0])[0]
            self.frame_note.setText(f"Frame {s.current_index}: mean brightness {before:.1f} → "
                                    f"{after:.1f} (reference {target:.1f})")

    def _update_curves(self) -> None:
        """The range chart and its summary from the histograms read so far."""
        s, view = self.state, self._view
        if view is None:
            self.chart.set_hint(EMPTY_HINT)
            self.range_note.setText("")
            return
        self.chart.set_hint("")
        first, last = s.reference_index, s.last_index
        n = last - first + 1
        before = np.full((2, n), np.nan)
        after = np.full((2, n), np.nan)
        for index, stats in self._stats.items():
            if not first <= index <= last:
                continue
            hist = view.histograms.known(index)
            if hist is None:
                continue  # read for an earlier view of this region and dropped since
            before[:, index - first] = stats
            if index not in self._after:
                self._after[index] = histogram_stats(map_histogram(hist, view.lut(index)))
            after[:, index - first] = self._after[index]
        target = self._stats.get(first, (np.nan, np.nan))
        self.chart.set_lanes(first, [
            ("Mean brightness", before[0], after[0], target[0], 1),
            ("Contrast (standard deviation)", before[1], after[1], target[1], 1)])
        known = int(np.isfinite(before[0]).sum())
        if self._error:
            self.range_note.setStyleSheet("color: #b42318;")
            self.range_note.setText(self._error)
        elif self._scanning:
            self.range_note.setStyleSheet("color: #8a9099;")
            self.range_note.setText(f"Reading frames… {known} of {n}")
        elif n < 2 or not np.isfinite(target[0]) or target[0] <= 0:
            self.range_note.setText("")
        else:
            def deviation(values):
                return float(np.nanmax(np.abs(values - target[0])) / target[0] * 100.0)

            self.range_note.setStyleSheet("color: #2b2f33;")
            self.range_note.setText(
                f"Largest brightness difference to the reference frame: "
                f"<b>{deviation(before[0]):.1f} %</b> originally, "
                f"<b>{deviation(after[0]):.1f} %</b> normalized.")

    def _update_state(self) -> None:
        """Texts and enabled states that depend on the draft and on the session."""
        s = self.state
        draft = self.draft()
        if self.region is None:
            self.region_label.setText("No region yet")
        else:
            x, y, w, h = self.region
            self.region_label.setText(f"{w} × {h} px at ({x}, {y})")
        applied = self.is_applied()
        self.apply_btn.setEnabled(draft is not None and not applied)
        self.original_btn.setEnabled(draft is not None)
        self.remove_btn.setEnabled(s.normalization is not None)
        if draft is None:
            status, color = "", "#8a9099"
        elif applied:
            status, color = "Applied ✓", "#15803d"
        else:
            status, color = "Preview, not applied yet", "#92400e"
        self.status_label.setText(status)
        self.status_label.setStyleSheet(f"color: {color};")
        if s.normalization_stale:
            how = ("without a normalization" if s.tracked_normalization is None
                   else "with other normalization settings")
            self.stale_note.setText(f"The tracked points were computed {how}. Run the tracking "
                                    f"again to track with the applied settings.")
        self.stale_note.setVisible(s.normalization_stale)

    # ================================================================ the session
    def sync(self, kinds) -> None:
        """The session changed (called by the MainWindow before it repaints the canvas)."""
        if self._closed or not self.state.has_sequence:
            return
        if (NORMALIZATION in kinds and self.state.normalization is not None
                and self.draft() != self.state.normalization):
            self._load(self.state.normalization)  # changed elsewhere (a script, the console)
            self._rebuild()
        elif RANGE in kinds or (self._view is not None
                                and self._view.sequence is not self.state.sequence):
            # Another reference frame is the target and other frames are to be read (or an
            # image pair was re-aligned in its editor: the same pixels in a new sequence object).
            self._rebuild()
            self.arm()
        elif FRAME in kinds:
            self._update_frame()
        self._update_state()

    def shutdown(self) -> None:
        """Give the canvas back: the region tool, the overlay and the preview frames."""
        if self._closed:
            return
        self._closed = True
        self._scan.stop()
        self._curve_timer.stop()
        self.disarm()
        self.canvas.remove_overlay(self._paint_region)
        try:
            self.canvas.set_frame_source(None)
        except (OSError, ValueError, IndexError, cv2.error):
            pass  # the frame cannot be read any more; the next frame change reports it

    def done(self, result: int) -> None:
        self.shutdown()
        super().done(result)

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
