"""The Tracker Lab tool window: try tracker settings on a few points and see what happens.

A full tracking run takes minutes and replaces the result. Here a few dozen *probe* points
(seed points spread over the specimen, plus the ones the current result had most trouble with)
are tracked again after every change of the settings, by the same pipeline on the same frames
(:mod:`app.core.probe`), which takes a second or two. The window edits a *draft* of the tracker
settings; only Apply makes it the session's (one recorded ``session.set_tracking_method``).

What the user sees:

* the algorithm and its parameters (the Tracker dialog's form),
* the outcome of the probes with the applied settings and with the draft, side by side,
* per probe what happened and, where a point was lost, on which frame and why,
* for the selected probe its reference window next to the current frame resampled back into
  the reference shape (a correct track stands still there while you step through the frames)
  and their difference (:class:`PatchView`), and its match quality and forward-backward
  distance over the frames (:class:`QualityChart`; click it to go to a frame),
* the probes on the image, colored by what the draft does to them on the shown frame.

The probes are tracked on a background thread through the sequence's own reader
(:class:`ProbeRunner`); the decoded frames are kept (:class:`~app.core.probe.FrameStore`), so
only the first run reads them. The MainWindow owns the session: the dialog reports
``applyRequested`` / ``runRequested`` / ``frameRequested`` and is told about session changes
through :meth:`TrackerLabDialog.sync`.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core import probe, trackers
from app.core.image_sequence import ImageSequence
from app.core.normalization import NormalizedFrames
from app.gui.dialogs import TrackerForm
from app.gui.point_tools import nearest_point
from app.scripting.session import FRAME, NORMALIZATION, PARAMS, RANGE, SEEDS

# Outcome colors: a probe tracked throughout, found again after being lost, or lost.
TRACKED_COLOR = QColor("#15803d")
RECOVERED_COLOR = QColor("#d97706")
LOST_COLOR = QColor("#d03b3b")
DRAFT_COLOR = QColor("#2a78d6")  # curves of the draft settings
APPLIED_COLOR = QColor("#8a9099")  # curves of the applied settings
INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
GRID = QColor("#d6dade")

APPLIED, DRAFT = "applied", "draft"
# The columns of the outcome table, with what each one means.
SUMMARY_COLUMNS = {
    "Settings": "The applied tracker settings, and the draft shown on the left.",
    "Valid on last frame": "Probes that have a valid position on the last tracked frame.",
    "Complete": "Probes with a valid position on every frame of the tracked range.",
    "Recovered": "Probes that were lost and found again on at least one frame.",
    "Median FB (px)": "Median over the probes of the mean distance between the forward and "
                      "the backward pass. Smaller is more consistent.",
    "Time": "How long tracking the probes took with these settings.",
}
RUN_DELAY_MS = 350  # after the last edit, before the probes are tracked again
KEPT_RESULTS = 24  # tried settings whose probe results are kept (going back to one is instant)
MIN_PROBES, MAX_PROBES = 1, 200
NO_SEEDS_HINT = "Place seed points first (Corners, Grid or Add): the probes are chosen among them."
PICK_HINT = ("Click a probe on the image to select it. On the reference frame, click any "
             "seed point to make it a probe.")


def _small_font(widget: QWidget, pixels: int = 10) -> QFont:
    font = QFont(widget.font())
    font.setPixelSize(pixels)
    return font


def _key(method: str, params: dict) -> tuple:
    """Hashable identity of tracker settings."""
    return method, tuple(sorted(params.items()))


def outcome(result, column: int) -> tuple:
    """``(text, color)`` of what a run did to probe ``column`` in the forward pass."""
    valid = result.status_fw[:, column].astype(bool)
    recovered = int(result.recovered_fw[:, column].sum())
    if not valid[-1]:
        lost_at = int(result.lost_at()[column])
        frame = result.reference_index + max(lost_at, 0)
        text = f"lost at {frame}"
        if recovered:
            text += f", back on {recovered}"
        return text, LOST_COLOR
    if recovered:
        return f"recovered on {recovered}", RECOVERED_COLOR
    return "tracked", TRACKED_COLOR


class ProbeRunner(QObject):
    """Tracks the probes for a list of tracker settings without blocking the GUI.

    Each :meth:`start` and :meth:`stop` takes a new token; results of an earlier run, still
    queued, are dropped by the receiver. The frames come from a
    :class:`~app.core.probe.FrameStore`, which serializes its decoder, so a run that is being
    abandoned and its successor never decode at the same time. With ``background=False`` (tests,
    and sequences without their own reader) the run happens inside :meth:`start`."""

    progress = Signal(int, int, int)  # token, done, total (over all tasks)
    taskDone = Signal(int, object, object, float, float)  # token, key, result, seconds, decoding
    failed = Signal(int, str)
    finished = Signal(int)

    def __init__(self, parent=None, *, background: bool = True):
        super().__init__(parent)
        self.background = background
        self.token = 0
        self._cancel: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, store, reference_index: int, last_index: int, points, tasks,
              *, background: Optional[bool] = None) -> int:
        """Track ``points`` once per ``(key, method, params)`` of ``tasks``."""
        self.stop()  # takes the new token
        tasks = list(tasks)
        if not tasks:
            self.finished.emit(self.token)
            return self.token
        cancel = self._cancel = threading.Event()
        args = (self.token, cancel, store, reference_index, last_index,
                np.array(points, dtype=np.float32), tasks)
        if self.background if background is None else background:
            self._thread = threading.Thread(target=self._run, args=args, daemon=True,
                                            name="ecm-tracker-lab")
            self._thread.start()
        else:
            self._run(*args)
        return self.token

    def stop(self) -> None:
        """Abandon the running job (its thread ends at its next frame). Its results already
        queued carry the old token, so they are dropped even when no new run follows."""
        self.token += 1
        if self._cancel is not None:
            self._cancel.set()
        self._cancel = self._thread = None

    def wait(self, timeout: float = 60.0) -> None:
        """Block until the worker thread has ended (tests; the results are still queued)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, token, cancel, store, reference_index, last_index, points, tasks) -> None:
        try:
            steps = max(1, 2 * (last_index - reference_index))
            try:
                for number, (key, method, params) in enumerate(tasks):
                    if cancel.is_set():
                        return

                    def report(done, _total, number=number):
                        if cancel.is_set():
                            return True
                        self.progress.emit(token, number * steps + done, len(tasks) * steps)
                        return False

                    decoding = store.decode_seconds
                    start = time.perf_counter()
                    result = probe.run_probe(store, reference_index, last_index, points, method,
                                             dict(params), report)
                    if result is None or cancel.is_set():
                        return
                    self.taskDone.emit(token, key, result, time.perf_counter() - start,
                                       store.decode_seconds - decoding)
            except Exception as exc:  # whatever the tracker raises: report it, never hang
                if not cancel.is_set():
                    self.failed.emit(token, str(exc) or type(exc).__name__)
                return
            self.finished.emit(token)
        except RuntimeError:
            pass  # the dialog (and this object) was deleted while the probes were tracked


def _gray_image(array: np.ndarray) -> QImage:
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape
    return QImage(array.data, width, height, width, QImage.Format.Format_Grayscale8).copy()


def _difference_image(difference: np.ndarray) -> QImage:
    """A difference patch as white (identical) to red (two standard deviations apart)."""
    level = np.clip(difference / 2.0, 0.0, 1.0)
    rgb = np.empty(level.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = 255 - np.rint(level * 47).astype(np.uint8)
    rgb[..., 1] = 255 - np.rint(level * 196).astype(np.uint8)
    rgb[..., 2] = 255 - np.rint(level * 196).astype(np.uint8)
    height, width = level.shape
    return QImage(np.ascontiguousarray(rgb).data, width, height, 3 * width,
                  QImage.Format.Format_RGB888).copy()


class PatchView(QWidget):
    """Three square images side by side for one probe on one frame: its reference window, the
    current frame resampled into the reference shape, and their difference. A box marks the
    tracker's window, a cross the point."""

    TITLES = ("Reference frame", "This frame, stabilized", "Difference")
    TITLE_H = 16

    def __init__(self):
        super().__init__()
        self._images = None  # three QImages
        self._window = 0  # tracker window (px) drawn as a box
        self._half = 1
        self._note = ""
        self._color = TRACKED_COLOR
        self.setMinimumSize(360, 150)
        self.setToolTip("Left: the point's window on the reference frame. Middle: the shown "
                        "frame, resampled back into the reference shape around the tracked "
                        "position: when the track is right, it shows the same material and "
                        "stands still while you step through the frames. Right: where the two "
                        "differ (red). The box is the tracker's window.")

    def set_patches(self, patches, half: int, window: int, note: str, color: QColor) -> None:
        """``patches`` is the triple of :func:`app.core.probe.patches`, or None for no image."""
        if patches is None:
            self._images = None
        else:
            reference, current, difference = patches
            self._images = (_gray_image(reference), _gray_image(current),
                            _difference_image(difference))
        self._half, self._window, self._note, self._color = max(1, int(half)), int(window), note, color
        self.update()

    def set_message(self, text: str) -> None:
        self._images = None
        self._note = text
        self._color = MUTED
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setFont(_small_font(self))
        note_h = 16
        if self._images is None:
            painter.setPen(MUTED)
            painter.drawText(self.rect().adjusted(8, 8, -8, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._note)
            return
        gap = 8
        side = min((self.width() - 4 * gap) / 3.0, self.height() - self.TITLE_H - note_h - 2 * gap)
        side = max(side, 8.0)
        left = (self.width() - 3 * side - 2 * gap) / 2.0
        top = gap + self.TITLE_H
        size = 2 * self._half + 1
        scale = side / size
        for i, (image, title) in enumerate(zip(self._images, self.TITLES)):
            rect = QRectF(left + i * (side + gap), top, side, side)
            painter.setPen(MUTED)
            painter.drawText(QRectF(rect.left(), gap, rect.width(), self.TITLE_H),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                             | Qt.TextFlag.TextSingleLine, title)
            painter.drawImage(rect, image)
            painter.setPen(QPen(GRID, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            centre = QPointF(rect.left() + (self._half + 0.5) * scale,
                             rect.top() + (self._half + 0.5) * scale)
            painter.setPen(QPen(self._color, 1))
            if 0 < self._window < size:
                half = self._window / 2.0 * scale
                painter.drawRect(QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half))
            arm = max(4.0, 0.04 * side)
            painter.drawLine(QPointF(centre.x() - arm, centre.y()), QPointF(centre.x() + arm, centre.y()))
            painter.drawLine(QPointF(centre.x(), centre.y() - arm), QPointF(centre.x(), centre.y() + arm))
        painter.setPen(self._color)
        painter.drawText(QRectF(left, top + side + 2, 3 * side + 2 * gap, note_h),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                         | Qt.TextFlag.TextSingleLine, self._note)


class QualityChart(QWidget):
    """Two lanes over the frames of the tracked range for one probe, each on its own scale:
    the match quality the algorithm reports per frame, and the distance between the forward and
    the backward pass. Blue: the draft settings; gray: the applied ones. A red line marks the
    frame the draft lost the point on, amber ticks the frames it was found again. A click or
    drag asks for that frame (``frameRequested``)."""

    frameRequested = Signal(int)
    LABEL_W = 96
    LANE_GAP = 8

    def __init__(self):
        super().__init__()
        self._first = 0
        self._count = 0
        self._current = -1
        self._lanes = []  # (title, [(values, color)], limit or None)
        self._lost_at = -1
        self._recovered = np.zeros(0, dtype=bool)
        self._hint = ""
        self.setMinimumSize(360, 110)
        self.setMouseTracking(True)

    def set_series(self, first: int, lanes, lost_at: int, recovered) -> None:
        """``lanes``: ``(title, [(values per frame, color), ...], limit)``; NaN leaves a gap."""
        self._first = int(first)
        self._lanes = lanes
        self._count = len(lanes[0][1][0][0]) if lanes and lanes[0][1] else 0
        self._lost_at = int(lost_at)
        self._recovered = np.asarray(recovered, dtype=bool)
        self._hint = ""
        self.update()

    def set_hint(self, text: str) -> None:
        self._lanes, self._count, self._hint = [], 0, text
        self.update()

    def set_current(self, index: int) -> None:
        if index != self._current:
            self._current = index
            self.update()

    def _lane_rect(self, i: int) -> QRectF:
        count = max(1, len(self._lanes))
        height = (self.height() - 4 - (count - 1) * self.LANE_GAP - 12) / count
        return QRectF(self.LABEL_W, 2 + i * (height + self.LANE_GAP),
                      max(1.0, self.width() - self.LABEL_W - 6), max(1.0, height))

    def _x_of(self, offset, rect: QRectF):
        span = max(1, self._count - 1)
        return rect.left() + np.asarray(offset, dtype=np.float64) / span * rect.width()

    def _frame_at(self, x: float) -> int:
        rect = self._lane_rect(0)
        span = max(1, self._count - 1)
        offset = int(round((x - rect.left()) / max(1.0, rect.width()) * span))
        return self._first + min(max(offset, 0), max(0, self._count - 1))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._count:
            self.frameRequested.emit(self._frame_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton and self._count:
            self.frameRequested.emit(self._frame_at(event.position().x()))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setFont(_small_font(self))
        if not self._lanes or not self._count:
            painter.setPen(MUTED)
            painter.drawText(self.rect().adjusted(8, 8, -8, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._hint)
            return
        offsets = np.arange(self._count)
        for i, (title, series, limit) in enumerate(self._lanes):
            rect = self._lane_rect(i)
            finite = [values[np.isfinite(values)] for values, _ in series]
            tops = [float(v.max()) for v in finite if v.size]
            if limit is not None and np.isfinite(limit):
                tops.append(float(limit))
            top = max(tops) * 1.1 if tops and max(tops) > 0 else 1.0
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(rect.right(), rect.bottom() + 0.5))
            painter.setPen(INK)
            painter.drawText(QRectF(2, rect.top(), self.LABEL_W - 6, 13),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            painter.setPen(MUTED)
            painter.drawText(QRectF(2, rect.top() + 13, self.LABEL_W - 6, 13),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"0 – {top:.3g}")
            x = self._x_of(offsets, rect)
            if limit is not None and np.isfinite(limit):
                y = rect.bottom() - min(limit / top, 1.0) * rect.height()
                painter.setPen(QPen(LOST_COLOR, 1, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            for values, color in series:
                known = np.isfinite(values)
                y = rect.bottom() - np.minimum(np.where(known, values, 0.0) / top, 1.0) * rect.height()
                self._draw_series(painter, x, y, known, QPen(color, 1.5))
            if i == 0:
                # Frames the draft found the point again on: amber ticks along the baseline.
                painter.setPen(QPen(RECOVERED_COLOR, 2))
                for offset in np.flatnonzero(self._recovered[:self._count]):
                    cx = float(self._x_of(offset, rect))
                    painter.drawLine(QPointF(cx, rect.bottom() - 4), QPointF(cx, rect.bottom()))
            if self._lost_at >= 0:
                cx = float(self._x_of(self._lost_at, rect))
                painter.setPen(QPen(LOST_COLOR, 1))
                painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))
            if self._first <= self._current < self._first + self._count:
                cx = float(self._x_of(self._current - self._first, rect))
                painter.setPen(QPen(INK, 1))
                painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))
        painter.setPen(MUTED)
        rect = self._lane_rect(len(self._lanes) - 1)
        labels = QRectF(rect.left(), rect.bottom() + 1, rect.width(), 12)
        painter.drawText(labels, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(self._first))
        painter.drawText(labels, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                         str(self._first + self._count - 1))

    @staticmethod
    def _draw_series(painter: QPainter, x, y, known, pen: QPen) -> None:
        """A polyline through the known values; an isolated known value becomes a dot."""
        painter.setPen(pen)
        run = []
        for xi, yi, ok in zip(x, y, known):
            if ok:
                run.append(QPointF(float(xi), float(yi)))
                continue
            QualityChart._flush(painter, run)
            run = []
        QualityChart._flush(painter, run)

    @staticmethod
    def _flush(painter: QPainter, run) -> None:
        if len(run) == 1:
            painter.drawEllipse(run[0], 1.2, 1.2)
        elif run:
            painter.drawPolyline(QPolygonF(run))


class ProbePickTool:
    """Canvas interaction (duck-typed, see ``CanvasView.set_interaction``): a click selects the
    probe under the pointer or, on the reference frame, makes the seed point there a probe."""

    def __init__(self, dialog: "TrackerLabDialog"):
        self.dialog = dialog

    def on_press(self, image_pt, event) -> None:
        self.dialog.handle_canvas_click(image_pt)

    def on_cancel(self) -> None:
        self.dialog.tool_released(self)


class TrackerLabDialog(QDialog):
    """The Tracker Lab window (see the module docstring)."""

    applyRequested = Signal(str, object)  # method, its parameters
    runRequested = Signal()
    frameRequested = Signal(int)

    def __init__(self, window, *, background: bool = True):
        super().__init__(window)
        self.setWindowTitle("Tracker Lab")
        self.setModal(False)
        self._window = window
        self.state = window.state
        self.session = window.session
        self.canvas = window.canvas
        self._closed = False
        self._paused = False
        self._probes = np.zeros(0, dtype=np.intp)  # seed indices
        self._context = None  # what the cached results belong to (frames, range, probes)
        self._store = None  # FrameStore of the context's frames
        self._store_key = None
        self._results = {}  # settings key -> (TrackerResult, seconds, decode seconds)
        self._pending = set()  # settings keys of the run in progress
        self._error = ""
        self._selected = -1  # probe row
        self._was_applied = True  # before a session change: was the draft the applied settings?
        self._tool: Optional[ProbePickTool] = None
        self._arming = False
        self._runner = ProbeRunner(self, background=background)
        self._runner.progress.connect(self._on_progress)
        self._runner.taskDone.connect(self._on_task_done)
        self._runner.failed.connect(self._on_failed)
        self._runner.finished.connect(self._on_finished)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(RUN_DELAY_MS)
        self._timer.timeout.connect(self._start_run)

        intro = QLabel("Try tracker settings on a few points before a full run. The probes are "
                       "tracked again after every change, by the same tracker on the same frames. "
                       "Nothing changes until you click Apply.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #5b6168;")

        # ---- settings (the Tracker dialog's form) --------------------------------
        form_host = QWidget()
        form_layout = QFormLayout(form_host)
        self.form = TrackerForm(form_layout, self.state.tracking_method, self._applied_sets(),
                                on_change=self._on_draft_changed)
        self.reset_btn = QPushButton("Back to the applied settings")
        self.reset_btn.clicked.connect(self._reset_draft)
        form_layout.addRow(self.reset_btn)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(form_host)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        settings_box = QGroupBox("Settings to try")
        settings_layout = QVBoxLayout(settings_box)
        settings_layout.addWidget(scroll)

        # ---- probes -------------------------------------------------------------
        self.count_box = QSpinBox()
        self.count_box.setRange(MIN_PROBES, MAX_PROBES)
        self.count_box.setValue(probe.DEFAULT_PROBES)
        self.count_box.setToolTip("How many seed points are tracked as probes. More probes say "
                                  "more and take longer.")
        self.pick_btn = QPushButton("Choose again")
        self.pick_btn.setToolTip("Choose this many probes anew: spread over the seed points, "
                                 "plus the points the current result had most trouble with.")
        self.pick_btn.clicked.connect(self._choose_probes)
        self.image_btn = QPushButton("Pick on image")
        self.image_btn.setCheckable(True)
        self.image_btn.setToolTip(PICK_HINT)
        self.image_btn.toggled.connect(self._on_pick_toggled)
        self.remove_btn = QPushButton("Remove probe")
        self.remove_btn.setToolTip("Stop tracking the selected probe (the seed point stays)")
        self.remove_btn.clicked.connect(self._remove_selected)
        probe_row = QHBoxLayout()
        probe_row.addWidget(QLabel("Probes"))
        probe_row.addWidget(self.count_box)
        probe_row.addWidget(self.pick_btn)
        probe_row.addWidget(self.image_btn)
        probe_row.addWidget(self.remove_btn)
        probe_row.addStretch(1)

        # What the probes did: a row for the applied settings, one for the draft.
        self.summary = QTableWidget(2, len(SUMMARY_COLUMNS))
        self.summary.setHorizontalHeaderLabels(list(SUMMARY_COLUMNS))
        for column, tip in enumerate(SUMMARY_COLUMNS.values()):
            self.summary.horizontalHeaderItem(column).setToolTip(tip)
        self.summary.verticalHeader().setVisible(False)
        self.summary.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.summary.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.summary.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.summary.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.summary.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.summary.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.summary.setFixedHeight(self.summary.horizontalHeader().sizeHint().height()
                                    + 2 * self.summary.verticalHeader().defaultSectionSize() + 4)
        self.estimate_label = QLabel()
        self.estimate_label.setWordWrap(True)
        self.estimate_label.setStyleSheet("color: #5b6168;")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Probe", "Applied", "Draft", "FB mean (px)", "What happened (draft)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        for column in range(4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.setMinimumHeight(120)

        self.patch_view = PatchView()
        self.chart = QualityChart()
        self.chart.frameRequested.connect(self.frameRequested)
        detail_box = QGroupBox("Selected probe")
        detail_layout = QVBoxLayout(detail_box)
        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        detail_layout.addWidget(self.detail_label)
        detail_layout.addWidget(self.patch_view, stretch=4)
        detail_layout.addWidget(self.chart, stretch=3)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)

        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setToolTip("Make these the tracker settings (the next Run uses them)")
        self.apply_btn.clicked.connect(self._on_apply)
        self.run_btn = QPushButton("Apply && Run")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.setToolTip("Apply the settings and track all points with them")
        self.run_btn.clicked.connect(self._on_apply_and_run)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        for button in (self.reset_btn, self.pick_btn, self.image_btn, self.remove_btn,
                       self.apply_btn, self.run_btn, self.close_btn):
            button.setAutoDefault(False)  # Enter in a value box only commits the value
        buttons = QHBoxLayout()
        buttons.addWidget(self.status_label, stretch=1)
        buttons.addWidget(self.apply_btn)
        buttons.addWidget(self.run_btn)
        buttons.addWidget(self.close_btn)

        right = QVBoxLayout()
        right.addWidget(self.summary)
        right.addWidget(self.estimate_label)
        right.addLayout(probe_row)
        right.addWidget(self.table, stretch=3)
        right.addWidget(detail_box, stretch=5)
        columns = QHBoxLayout()
        columns.addWidget(settings_box)
        columns.addLayout(right, stretch=1)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(columns, stretch=1)
        layout.addWidget(self.progress_bar)
        layout.addLayout(buttons)
        self.resize(1120, 780)

        self.canvas.add_overlay(self._paint_probes)
        self._choose_probes(run=False)
        self._start_run()

    # ============================================================== settings
    def _applied_sets(self) -> dict:
        return {a.id: dict(self.state.tracking_params_for(a.id)) for a in trackers.available()}

    def applied(self) -> tuple:
        """``(method, params)`` the session tracks with."""
        return self.state.tracking_method, dict(self.state.tracking_params)

    def draft(self) -> tuple:
        """``(method, params)`` shown in the form. A value the form merely shows rounded is the
        session's exact one (see :meth:`TrackerForm.values_over`), so an untouched form is the
        applied settings and Apply never rounds a setting the user did not edit."""
        method = self.form.method.currentData()
        return method, self.form.values_over(method, self.state.tracking_params_for(method))

    def is_applied(self) -> bool:
        return _key(*self.draft()) == _key(*self.applied())

    def _on_draft_changed(self) -> None:
        self._schedule()
        self._update_summary()  # which column is "same as applied"
        self._update_state()

    def _reset_draft(self) -> None:
        self.form.set_values(self.state.tracking_method, self._applied_sets())
        self._on_draft_changed()

    def _on_apply(self) -> bool:
        method, params = self.draft()
        self.applyRequested.emit(method, params)
        return self.is_applied()  # False: the settings were refused (the window said why)

    def _on_apply_and_run(self) -> None:
        if self._on_apply():
            self.runRequested.emit()

    # ================================================================ probes
    def probes(self) -> np.ndarray:
        """The seed indices tracked as probes (a copy)."""
        return self._probes.copy()

    def _seeds(self) -> Optional[np.ndarray]:
        features = self.state.features
        return features if features is not None and len(features) else None

    def _choose_probes(self, _checked=False, run: bool = True) -> None:
        if self._seeds() is None:
            self._set_probes(np.zeros(0, dtype=np.intp), run=run)
            return
        self._set_probes(self.session.probe_points(self.count_box.value()), run=run)

    def set_probes(self, indices) -> None:
        """Track exactly the seed points ``indices`` as probes."""
        seeds = self._seeds()
        total = 0 if seeds is None else len(seeds)
        indices = np.unique(np.asarray(list(indices), dtype=np.intp))
        if indices.size and (indices[0] < 0 or indices[-1] >= total):
            raise IndexError(f"Probe indices must be in 0..{total - 1}")
        self._set_probes(indices)

    def _set_probes(self, indices, run: bool = True, select: Optional[int] = None) -> None:
        previous = self.selected_seed()
        self._probes = np.asarray(indices, dtype=np.intp)
        self._selected = -1
        wanted = previous if select is None else select
        rows = np.flatnonzero(self._probes == wanted) if wanted is not None else np.zeros(0)
        if rows.size:
            self._selected = int(rows[0])
        elif self._probes.size:
            self._selected = 0
        self._results.clear()  # other points: nothing computed so far applies
        self._context = None
        self._rebuild_table()
        self.canvas.update()
        if run:
            self._schedule(now=True)

    def selected_seed(self) -> Optional[int]:
        """The seed index of the selected probe, or None."""
        if 0 <= self._selected < len(self._probes):
            return int(self._probes[self._selected])
        return None

    def select_probe(self, row: int) -> None:
        if 0 <= row < len(self._probes) and row != self._selected:
            self.table.selectRow(row)  # -> _on_row_selected

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        row = rows[0].row() if rows else -1
        if row != self._selected:
            self._selected = row
            self._update_detail()
            self._update_state()
            self.canvas.update()

    def _remove_selected(self) -> None:
        if len(self._probes) > 1 and 0 <= self._selected < len(self._probes):
            self._set_probes(np.delete(self._probes, self._selected))

    # ---- picking on the image ------------------------------------------------
    def arm(self) -> None:
        """Give the canvas' mouse to the probe picker (the user asked for it)."""
        if self._closed or self._tool is not None or self._arming:
            return
        self._arming = True  # standing other tools down must not re-enter
        try:
            self._window.release_canvas_tools()
            self._tool = ProbePickTool(self)
            self.canvas.set_interaction(self._tool)
        finally:
            self._arming = False
        self._sync_pick(True)

    def disarm(self, restore: bool = True) -> None:
        """Let go of the canvas. With ``restore`` whatever waits for it gets it back (an open
        Point Manager selects by click again)."""
        tool = self._tool
        held = tool is not None and self.canvas._interaction is tool
        if held:
            self.canvas.clear_interaction()  # calls tool_released
        self._tool = None
        self._sync_pick(False)
        if held and restore:
            self._window._restore_point_manager_interaction()

    def tool_released(self, tool: ProbePickTool) -> None:
        """The canvas dropped the picker (another tool took over, or we let go)."""
        if tool is self._tool:
            self._tool = None
            self._sync_pick(False)

    def _sync_pick(self, on: bool) -> None:
        self.image_btn.blockSignals(True)
        self.image_btn.setChecked(on)
        self.image_btn.blockSignals(False)

    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            self.arm()
        else:
            self.disarm()

    def handle_canvas_click(self, image_pt) -> None:
        """Select the probe under a click; on the reference frame a seed point that is not a
        probe yet becomes one."""
        size = self.state.display_params["marker_size"]
        positions = self._shown_positions()
        if positions is not None:
            row = nearest_point(self.canvas, size, image_pt, positions, range(len(positions)))
            if row >= 0:
                self.select_probe(row)
                return
        seeds = self._seeds()
        if seeds is not None and self.state.on_reference_frame:
            index = nearest_point(self.canvas, size, image_pt, seeds, range(len(seeds)))
            if index >= 0 and index not in self._probes:
                self._set_probes(np.sort(np.append(self._probes, index)), select=int(index))

    # ============================================================== the runs
    def _frames_key(self) -> tuple:
        s = self.state
        return (id(s.sequence), s.normalization, s.reference_index if s.normalization is not None else None)

    def _frame_store(self):
        """The decoded frames the probes are tracked on (kept while the frames stay the same)."""
        s = self.state
        key = self._frames_key()
        if self._store is None or self._store_key != key:
            if type(s.sequence) is ImageSequence:
                frames = s.sequence.reader()
                if s.normalization is not None:
                    frames = NormalizedFrames.from_spec(frames, s.frames.spec())
            else:
                frames = s.frames  # an aligned pair: two frames, read where they are
            self._store, self._store_key = probe.FrameStore(frames), key
        return self._store

    def _probes_fit(self) -> bool:
        """Whether the probe indices are indices of the session's current seed points."""
        seeds = self._seeds()
        return (seeds is not None and self._probes.size > 0
                and int(self._probes.max()) < len(seeds))

    def _run_context(self) -> Optional[tuple]:
        """What probe results depend on besides the settings: the frames, the range and the
        probes' seed positions (None: there is nothing to track). The session can change
        between two of the window's updates (inside a command, while the window is paused), so
        every use of a result checks it against this (:meth:`_entry`)."""
        if not self.state.has_sequence or not self._probes_fit():
            return None
        s = self.state
        points = np.ascontiguousarray(np.asarray(self._seeds(), dtype=np.float64)[self._probes])
        return (self._frames_key(), s.reference_index, s.last_index, self._probes.tobytes(),
                points.tobytes())

    def _entry(self, method: str, params: dict):
        """``(result, seconds, decode seconds)`` of the probes with these settings, or None
        when it is not computed for the session as it is now."""
        if self._context is None or self._context != self._run_context():
            return None
        return self._results.get(_key(method, params))

    def _schedule(self, now: bool = False) -> None:
        if self._closed or self._paused:
            return  # resume() starts what a pause held back
        if now:
            self._timer.stop()
            self._start_run()
        else:
            self._timer.start()

    def _start_run(self) -> None:
        """Track the probes with the settings that have no result yet (applied, then draft)."""
        self._timer.stop()
        if self._closed or self._paused:
            return
        self._runner.stop()
        self._pending = set()
        self._error = ""
        seeds = self._seeds()
        if seeds is not None and self._probes.size and not self._probes_fit():
            # The seed points changed and the window was not told yet: choose among the new ones.
            self._probes = np.asarray(self.session.probe_points(self.count_box.value()), dtype=np.intp)
            self._selected = 0
        context = self._run_context()
        if context is None:
            self._results.clear()
            self._context = None
            self._refresh()
            return
        if context != self._context:
            self._results.clear()
            self._context = context
        tasks = []
        for method, params in (self.applied(), self.draft()):
            key = _key(method, params)
            if key not in self._results and key not in self._pending:
                tasks.append((key, method, params))
                self._pending.add(key)
        self._refresh()
        if not tasks:
            return
        s = self.state
        try:
            store = self._frame_store()
            self.progress_bar.setRange(0, 0)  # busy until the first frame reports
            self._runner.start(store, s.reference_index, s.last_index,
                               np.asarray(seeds, dtype=np.float32)[self._probes], tasks,
                               background=None if type(s.sequence) is ImageSequence else False)
        except (OSError, ValueError, IndexError, TypeError, cv2.error) as exc:
            self._on_failed(self._runner.token, str(exc))

    def _on_progress(self, token: int, done: int, total: int) -> None:
        if token == self._runner.token:
            self.progress_bar.setRange(0, max(1, total))
            self.progress_bar.setValue(done)

    def _on_task_done(self, token: int, key, result, seconds: float, decoding: float) -> None:
        if token != self._runner.token or self._closed:
            return
        self._results[key] = (result, seconds, decoding)
        self._pending.discard(key)
        keep = {_key(*self.applied()), _key(*self.draft())}
        for old in [k for k in self._results if k not in keep][:-KEPT_RESULTS]:
            del self._results[old]  # the oldest tries (a dict keeps insertion order)
        self._refresh()

    def _on_failed(self, token: int, message: str) -> None:
        if token != self._runner.token or self._closed:
            return
        self._pending = set()
        self._error = message
        self._refresh()

    def _on_finished(self, token: int) -> None:
        if token == self._runner.token and not self._closed:
            self._pending = set()
            self._refresh()

    def busy(self) -> bool:
        """True while probes are being tracked, or a run is about to start."""
        return bool(self._pending) or self._timer.isActive()

    def wait(self, timeout: float = 60.0) -> None:
        """Block until the running probe thread has ended (tests)."""
        self._runner.wait(timeout)

    def pause(self) -> None:
        """Stop tracking probes while the session itself is busy (a full run, a script)."""
        if not self._paused:
            self._paused = True
            self._timer.stop()
            self._runner.stop()
            self._pending = set()
            self._refresh()

    def resume(self) -> None:
        """Carry on after a pause. The probes are tracked a moment later, from the event loop:
        this is called while the command that paused the window may still be running, with the
        session between two states."""
        if self._paused:
            self._paused = False
            self._schedule()
            self._update_state()

    def result(self, which: str = DRAFT):
        """The probes' :class:`~app.core.result.TrackerResult` with the ``"draft"`` or the
        ``"applied"`` settings, or None while it is not computed (for the frames, range and
        seed points the session has now)."""
        entry = self._entry(*(self.draft() if which == DRAFT else self.applied()))
        return None if entry is None else entry[0]

    # ============================================================== the views
    def _refresh(self) -> None:
        self._update_summary()
        self._rebuild_table()
        self._update_detail()
        self._update_state()
        self.canvas.update()

    def _update_summary(self) -> None:
        rows = (("Applied", self.applied()), ("Draft", self.draft()))
        for row, (title, (method, params)) in enumerate(rows):
            entry = self._entry(method, params)
            name = f"{title}: {trackers.get(method).label or method}"
            if row and self.is_applied():
                name = "Draft: same as applied"
            pending = "…" if _key(method, params) in self._pending else "—"
            cells = [name] + [pending] * (len(SUMMARY_COLUMNS) - 1)
            if entry is not None:
                result, seconds, _ = entry
                summary = probe.summarize(result, seconds)
                cells = [name,
                         f"{summary.valid_last} of {summary.n_points}",
                         f"{summary.complete} of {summary.n_points}",
                         str(summary.recovered),
                         "—" if not np.isfinite(summary.fb_median) else f"{summary.fb_median:.3g}",
                         f"{seconds:.1f} s"]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.summary.setItem(row, column, item)
        method, params = self.draft()
        draft = self._entry(method, params)
        seeds = self._seeds()
        if draft is None or seeds is None:
            self.estimate_label.setText("")
            return
        result, seconds, decoding = draft
        estimate = probe.estimate_full_run(seconds, decoding, result.n_points, len(seeds), method,
                                           self.state.tracking_workers)
        text = (f"Tracking all {len(seeds)} points with the draft settings takes "
                f"{_duration(estimate)}, plus reading the images.")
        if params.get("recover") and result.n_points < len(seeds):
            # Recovery starts from a point's tracked neighbours, and here only the probes are
            # tracked: a full run has every point to start from.
            text += (" A full run usually recovers more than the probes show: there every "
                     "point has all its neighbours to be found from.")
        self.estimate_label.setText(text)

    def _rebuild_table(self) -> None:
        applied, draft = self.result(APPLIED), self.result(DRAFT)
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self._probes))
            for row, seed in enumerate(self._probes):
                cells = [(str(int(seed)), None)]
                for result in (applied, draft):
                    usable = result is not None and result.n_points == len(self._probes)
                    cells.append(outcome(result, row) if usable else ("…", None))
                usable = draft is not None and draft.n_points == len(self._probes)
                fb = float(draft.fb_mean_error[row]) if usable else float("nan")
                cells.append(("—" if not np.isfinite(fb) else f"{fb:.3g}", None))
                cells.append((probe.explain(draft, row, self.draft()[1]) if usable else "", None))
                for column, (text, color) in enumerate(cells):
                    item = QTableWidgetItem(text)
                    if color is not None:
                        item.setForeground(color)
                    self.table.setItem(row, column, item)
            if 0 <= self._selected < len(self._probes):
                self.table.selectRow(self._selected)
            else:
                self.table.clearSelection()
        finally:
            self.table.blockSignals(False)

    def _update_detail(self) -> None:
        """The selected probe on the shown frame: patches, quality curves, a sentence."""
        s = self.state
        self.chart.set_current(s.current_index)
        draft = self.result(DRAFT)
        row = self._selected
        if self._seeds() is None:
            self.detail_label.setText("")
            self.patch_view.set_message(NO_SEEDS_HINT)
            self.chart.set_hint("")
            return
        if draft is None or not 0 <= row < draft.n_points or draft.n_points != len(self._probes):
            text = self._error or ("Tracking the probes…" if self.busy() else "")
            self.detail_label.setText("")
            self.patch_view.set_message(text)
            self.chart.set_hint("")
            return
        params = self.draft()[1]
        sentence = probe.explain(draft, row, params)
        backward = probe.backward_note(draft, row)
        self.detail_label.setText(f"Probe {int(self._probes[row])}: {sentence}"
                                  + (f" {backward}" if backward else ""))
        self._update_chart(draft, row, params)
        if not s.current_in_range:
            self.patch_view.set_message("Go to a frame of the tracked range to see the probe there.")
            return
        cut = s.global_to_cut(s.current_index)
        valid = bool(draft.status_fw[cut, row])
        found_again = bool(draft.recovered_fw[cut, row])
        shape = None if draft.shape_fw is None else draft.shape_fw[cut, row]
        half = probe.patch_half(draft.win_size)
        shape = shape if valid else None
        start, now = draft.coords_fw[0, row].astype(np.float64), draft.coords_fw[cut, row].astype(np.float64)
        try:
            # Only the neighbourhood of the point is converted to gray, not the whole frames.
            reference, origin = probe.gray_around(s.frames, s.reference_index, start,
                                                  probe.patch_reach(half))
            current, offset = probe.gray_around(s.frames, s.current_index, now,
                                                probe.patch_reach(half, shape))
            images = probe.patches(reference, current, start - origin, now - offset, shape, half)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            self.patch_view.set_message(str(exc))
            return
        if not valid:
            note, color = "No valid position on this frame: shown where the point was last found.", LOST_COLOR
        elif found_again:
            note, color = "Found again on this frame (recovered).", RECOVERED_COLOR
        else:
            note, color = "Tracked on this frame.", TRACKED_COLOR
        if valid and (shape is None or not np.isfinite(shape).all()):
            note += " The window's deformation is not known: only its shift is undone."
        self.patch_view.set_patches(images, half, draft.win_size, note, color)

    def _update_chart(self, draft, row: int, params: dict) -> None:
        applied = self.result(APPLIED)
        if applied is draft or applied is None or applied.n_points != draft.n_points:
            applied = None

        def quality(result):
            return np.where(result.status_fw[:, row] == 1, result.err_fw[:, row], np.nan).astype(np.float64)

        def distance(result):
            both = (result.status_fw[:, row] == 1) & (result.status_bw[:, row] == 1)
            both[-1] = False  # the backward pass starts there: no information
            gap = np.linalg.norm(result.coords_fw[:, row] - result.coords_bw[:, row], axis=1)
            return np.where(both, gap, np.nan).astype(np.float64)

        title, limit = "Match error", None
        if draft.error_kind == "min_eigenvalue":
            title = "Min eigenvalue"
        elif draft.tracking_method in ("lk_affine", "dic"):
            title = "1 − correlation"
            needed = probe.score_limit(params)
            limit = None if needed is None else 1.0 - needed
        series = [[(quality(draft), DRAFT_COLOR)], [(distance(draft), DRAFT_COLOR)]]
        if applied is not None:
            # The applied settings' values only compare where they measure the same thing.
            if applied.error_kind == draft.error_kind and (
                    (applied.tracking_method in ("lk_affine", "dic"))
                    == (draft.tracking_method in ("lk_affine", "dic"))):
                series[0].insert(0, (quality(applied), APPLIED_COLOR))
            series[1].insert(0, (distance(applied), APPLIED_COLOR))
        self.chart.set_series(draft.reference_index,
                              [(title, series[0], limit), ("FB distance (px)", series[1], None)],
                              int(draft.lost_at()[row]), draft.recovered_fw[:, row])

    def _update_state(self) -> None:
        """Texts and enabled states that depend on the draft and on the session."""
        has_seeds = self._seeds() is not None
        applied = self.is_applied()
        busy = self.busy()
        self.apply_btn.setEnabled(not applied)
        self.run_btn.setEnabled(has_seeds)
        self.reset_btn.setEnabled(not applied)
        for widget in (self.count_box, self.pick_btn, self.image_btn):
            widget.setEnabled(has_seeds)
        self.remove_btn.setEnabled(len(self._probes) > 1 and self._selected >= 0)
        if not busy:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
        if self._error:
            status, color = self._error, "#b91c1c"
        elif not has_seeds:
            status, color = NO_SEEDS_HINT, "#8a9099"
        elif self._paused:
            status, color = "Paused while the tracking runs.", "#8a9099"
        elif busy:
            status, color = "Tracking the probes…", "#8a9099"
        elif applied:
            status, color = "These are the applied settings.", "#15803d"
        else:
            status, color = "Preview, not applied yet.", "#92400e"
        self.status_label.setText(status)
        self.status_label.setStyleSheet(f"color: {color};")

    # ---- the probes on the image ------------------------------------------------
    def _shown_positions(self) -> Optional[np.ndarray]:
        """(k, 2) where the probes are drawn on the shown frame, or None when they are not."""
        s = self.state
        if not self._probes_fit() or not s.current_in_range:
            return None
        result = self._shown_result()
        if result is not None:
            return np.asarray(result.coords_fw[s.global_to_cut(s.current_index)])
        if s.on_reference_frame:
            return np.asarray(self._seeds())[self._probes]
        return None

    def _shown_result(self):
        """The result the probes are drawn from (the draft's, else the applied settings'), or
        None when there is none for the session's current range and probes."""
        result = self.result(DRAFT) or self.result(APPLIED)
        if (result is None or result.n_points != len(self._probes)
                or result.n_frames != self.state.n_cut):
            return None
        return result

    def _paint_probes(self, painter: QPainter, canvas) -> None:
        """Canvas overlay: a ring around every probe, colored by what the draft does to it on
        the shown frame; a cross where it has no valid position; the selected one larger and
        numbered."""
        positions = self._shown_positions()
        if positions is None:
            return
        s = self.state
        result = self._shown_result()
        usable = result is not None
        cut = s.global_to_cut(s.current_index)
        radius = s.display_params["marker_size"] + 4
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setFont(_small_font(canvas, 11))
        for row, (x, y) in enumerate(positions):
            centre = canvas.image_to_screen(float(x), float(y))
            valid = bool(result.status_fw[cut, row]) if usable else True
            color = TRACKED_COLOR
            if usable and not valid:
                color = LOST_COLOR
            elif usable and result.recovered_fw[cut, row]:
                color = RECOVERED_COLOR
            selected = row == self._selected
            size = radius + (3 if selected else 0)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 3.5 if selected else 3))
            painter.drawEllipse(centre, size, size)
            painter.setPen(QPen(color, 2 if selected else 1.5))
            painter.drawEllipse(centre, size, size)
            if not valid:
                arm = size * 0.6
                painter.drawLine(QPointF(centre.x() - arm, centre.y() - arm), QPointF(centre.x() + arm, centre.y() + arm))
                painter.drawLine(QPointF(centre.x() - arm, centre.y() + arm), QPointF(centre.x() + arm, centre.y() - arm))
            if selected:
                label = str(int(self._probes[row]))
                where = QPointF(centre.x() + size + 3, centre.y() - size)
                painter.setPen(QColor(255, 255, 255, 230))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    painter.drawText(QPointF(where.x() + dx, where.y() + dy), label)
                painter.setPen(color)
                painter.drawText(where, label)

    # ================================================================ the session
    def sync(self, kinds) -> None:
        """The session changed (called by the MainWindow after it refreshed its own widgets)."""
        if self._closed or not self.state.has_sequence:
            return
        if PARAMS in kinds and self._was_applied and not self.is_applied():
            # Changed elsewhere (the Tracker dialog, a script): a draft that simply was the
            # applied settings follows them; one the user edited stays.
            self.form.set_values(self.state.tracking_method, self._applied_sets())
        if SEEDS in kinds:
            # Other seed points: the probe indices mean nothing any more.
            self._choose_probes()
        elif kinds & {RANGE, NORMALIZATION}:
            self._schedule(now=True)  # other frames to track: _start_run notices the context
        elif PARAMS in kinds:
            if _key(*self.applied()) not in self._results:
                self._schedule(now=True)
            else:
                self._refresh()
        elif FRAME in kinds:
            self._update_detail()
        self._update_state()

    def note_changing(self, kinds) -> None:
        """The session is about to change (the MainWindow's before-listener)."""
        if PARAMS in kinds and not self._closed:
            self._was_applied = self.is_applied()

    def shutdown(self) -> None:
        """Give the canvas back and stop tracking probes."""
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self._runner.stop()
        self.disarm()
        self.canvas.remove_overlay(self._paint_probes)
        self._store = None

    def done(self, result: int) -> None:
        self.shutdown()
        super().done(result)

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)


def _duration(seconds: float) -> str:
    """A rough duration in words ("less than a second", "about 8 s", "about 3 min")."""
    if seconds < 1:
        return "less than a second"
    if seconds < 90:
        return f"about {seconds:.0f} s"
    if seconds < 5400:
        return f"about {seconds / 60:.0f} min"
    return f"about {seconds / 3600:.1f} h"
