"""The Tracker Lab tool window: compare two tracker setups on a few points before a full run.

A full tracking run takes minutes and replaces the result. Here a few dozen *probe* points
(seed points spread over the specimen, plus the ones the current result had most trouble with)
are tracked after every change, by the same pipeline on the same frames
(:mod:`app.core.probe`), which takes a second or two.

The window holds two **setups**, A and B: each an algorithm with its parameters, both editable
(:class:`SetupCard`). A opens as the settings in use and B as it was left the last time (or the
same); "Use" makes either one the session's settings (one recorded
``session.set_tracking_method``). Nothing else the window does changes the session.

What the user sees, from the top:

* the two setups side by side, with the parameters that differ highlighted,
* a score card per setup (how many probes reach the last frame, tracked throughout, found again
  or lost, the forward-backward error, the time) and a sentence comparing them
  (:func:`app.core.probe.compare`),
* the probe map (:class:`ProbeGrid`): one row per probe, one lane per setup, one column per frame,
  colored by what the setup has there: tracked, found again, lost here, no position. A click
  selects the probe and goes to that frame,
* the selected probe (:class:`PatchGrid`, :class:`QualityChart`): its reference window next to
  the shown frame resampled back into the reference shape by each setup (a correct track stands
  still there) and their differences, what happened in words (frame numbers are links), and the
  match quality and forward-backward distance per frame,
* on the image every probe as a circle (A) and a square (B), colored by what each setup has on
  the shown frame.

The probes are tracked on a background thread through the sequence's own reader
(:class:`ProbeRunner`); the decoded frames are kept (:class:`~app.core.probe.FrameStore`), so
only the first run reads them, and results are kept per settings, so going back to settings
tried before is instant. The MainWindow owns the session: the dialog reports ``applyRequested``
/ ``runRequested`` / ``frameRequested`` and is told about session changes through
:meth:`TrackerLabDialog.sync`.
"""
from __future__ import annotations

import html
import re
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen,
                           QPolygonF)
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.core import probe, size_search, trackers
from app.core.image_sequence import ImageSequence
from app.core.normalization import NormalizedFrames
from app.core.trackers.base import LOSS_REASONS, TRACKED
from app.gui.dialogs import TrackerForm
from app.gui.icon_loader import load_icon
from app.gui.point_tools import nearest_point
from app.gui.theme import _ICON_DIR
from app.gui.window_size_dialog import WindowSizeDialog
from app.scripting.session import FRAME, NORMALIZATION, PARAMS, RANGE, SEEDS

# ---- the two setups --------------------------------------------------------------------
SETUP_A, SETUP_B = "a", "b"
SETUPS = (SETUP_A, SETUP_B)
NAMES = {SETUP_A: "A", SETUP_B: "B"}
SETUP_HEX = {SETUP_A: "#2563eb", SETUP_B: "#9333ea"}
SETUP_COLORS = {which: QColor(color) for which, color in SETUP_HEX.items()}

# ---- what a probe has: over the range (outcome) and on one frame (state) --------------
TRACKED_COLOR = QColor("#15803d")
RECOVERED_COLOR = QColor("#d97706")
LOST_COLOR = QColor("#d03b3b")
OUTCOME_HEX = {probe.TRACKED_THROUGHOUT: "#3a9d5d", probe.FOUND_AGAIN: "#f59e0b",
               probe.LOST_POINT: "#d03b3b"}
OUTCOME_WORDS = {probe.TRACKED_THROUGHOUT: "tracked throughout", probe.FOUND_AGAIN: "found again",
                 probe.LOST_POINT: "lost"}
STATE_HEX = {probe.ON_TRACK: "#b9e0c5", probe.RECOVERED_HERE: "#f5a524",
             probe.NO_POSITION: "#f4c7c7", probe.LOST_HERE: "#d03b3b"}
STATE_WORDS = {probe.ON_TRACK: "tracked", probe.RECOVERED_HERE: "found again",
               probe.LOST_HERE: "lost here", probe.NO_POSITION: "no position"}
PENDING_HEX = "#e8ebef"
_STATE_RGB = np.array([QColor(STATE_HEX[k]).getRgb()[:3] for k in sorted(STATE_HEX)], dtype=np.uint8)

INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
GRID = QColor("#d6dade")
FAINT = QColor("#eef0f3")

RUN_DELAY_MS = 350  # after the last edit, before the probes are tracked again
KEPT_RESULTS = 24  # tried settings whose probe results are kept (going back to one is instant)
MIN_PROBES, MAX_PROBES = 1, 200
ORDERS = (("Problems first", "problems"), ("Differences first", "differences"),
          ("Seed number", "seed"))
NO_SEEDS_HINT = "Place seed points first (Corners, Grid or Add): the probes are chosen among them."
PICK_HINT = ("Click a probe on the image to select it. On the reference frame, click any "
             "seed point to make it a probe.")
INTRO = ("Try two tracker setups on a few probe points and compare what they do. Your project "
         "changes only when you click Use.")

LAB_QSS = """
QFrame#setupCard, QFrame#scoreCard, QFrame#labPanel {
    background: #ffffff; border: 1px solid #d6dade; border-radius: 10px;
}
QWidget#cardBody, QFrame#setupCard QLabel, QFrame#scoreCard QLabel, QFrame#labPanel QLabel,
QFrame#setupCard QCheckBox, QWidget#outcomeBar { background: transparent; }
QLabel#setupBadge {
    color: #ffffff; font-weight: 700; font-size: 12px; border-radius: 11px;
    min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px;
}
QLabel#setupBadge[setup="a"] { background: #2563eb; }
QLabel#setupBadge[setup="b"] { background: #9333ea; }
QLabel#setupTitle { font-size: 14px; font-weight: 600; }
QLabel#labMuted, QLabel#algorithmDescription { color: #6b727a; font-size: 12px; }
QLabel#labIntro { color: #5b6168; }
QLabel#inUseChip {
    background: #e8f5ec; color: #15803d; border: 1px solid #b7dfc3; border-radius: 11px;
    padding: 2px 10px; font-size: 12px; font-weight: 600;
}
QToolButton#useButton {
    background: #ffffff; color: #1d4ed8; border: 1px solid #b9d2ff; border-radius: 6px;
    padding: 4px 24px 4px 10px; font-size: 12px; font-weight: 600;
}
QToolButton#useButton:hover { background: #eef4ff; border-color: #2563eb; }
QToolButton#useButton:disabled { color: #b3b9c0; border-color: #e3e6ea; }
QToolButton#useButton::menu-button { border-left: 1px solid #b9d2ff; width: 18px; }
QToolButton#useButton::menu-arrow { image: url(@ICON_DIR@/chevron-down.svg); width: 9px; height: 9px; }
QToolButton#cardMenu { padding: 2px 6px; font-size: 14px; font-weight: 700; color: #6b727a; }
QToolButton#cardMenu::menu-indicator { image: none; width: 0px; }
QLabel[differs="a"] { color: #2563eb; font-weight: 600; }
QLabel[differs="b"] { color: #9333ea; font-weight: 600; }
QLabel#scoreBig { font-size: 22px; font-weight: 700; color: #2b2f33; }
QLabel#scoreMessage { color: #6b727a; }
QLabel#scoreMessage[error="true"] { color: #b42318; }
QLabel#labVerdict {
    background: #f3f6fb; border: 1px solid #dfe6f1; border-radius: 8px; padding: 8px 12px;
}
QLabel#sectionTitle { font-size: 13px; font-weight: 600; }
QToolButton#labTool {
    padding: 3px 8px; border-radius: 6px; font-size: 12px; border: 1px solid #d6dade;
    background: #ffffff;
}
QToolButton#labTool:hover { background: #f0f2f5; }
QToolButton#labTool:checked { background: #e7efff; border-color: #b9d2ff; color: #1d4ed8; }
QToolButton#labTool:disabled { color: #b3b9c0; border-color: #e9ebee; }
QProgressBar#labProgress { border: none; background: #e6e9ee; border-radius: 3px; }
QProgressBar#labProgress::chunk { background: #2563eb; border-radius: 3px; }
QLabel#labStatus { color: #6b727a; }
QLabel#labStatus[tone="busy"] { color: #1d4ed8; }
QLabel#labStatus[tone="paused"] { color: #92400e; }
""".replace("@ICON_DIR@", _ICON_DIR)


def _small_font(widget: QWidget, pixels: int = 10, bold: bool = False) -> QFont:
    font = QFont(widget.font())
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font


def _key(method: str, params: dict) -> tuple:
    """Hashable identity of tracker settings."""
    return method, tuple(sorted(params.items()))


def _label_of(method: str) -> str:
    try:
        algorithm = trackers.get(method)
    except (KeyError, ValueError):
        return method
    return algorithm.label or method


def _restyle(widget: QWidget) -> None:
    """Re-apply the style sheet after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _badge(which: str) -> QLabel:
    badge = QLabel(NAMES[which])
    badge.setObjectName("setupBadge")
    badge.setProperty("setup", which)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return badge


def _muted(text: str = "", wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName("labMuted")
    label.setWordWrap(wrap)
    return label


class ProbeRunner(QObject):
    """Tracks the probes for a list of tracker settings without blocking the GUI.

    Each :meth:`start` and :meth:`stop` takes a new token; results of an earlier run, still
    queued, are dropped by the receiver. Settings the tracker refuses are reported for that
    task (``taskFailed``) and the others are still tracked. The frames come from a
    :class:`~app.core.probe.FrameStore`, which serializes its decoder, so a run that is being
    abandoned and its successor never decode at the same time. With ``background=False`` (tests,
    and sequences without their own reader) the run happens inside :meth:`start`."""

    progress = Signal(int, int, int)  # token, done, total (over all tasks)
    taskDone = Signal(int, object, object, float, float)  # token, key, result, seconds, decoding
    taskFailed = Signal(int, object, str)  # token, key, message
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
                try:
                    result = probe.run_probe(store, reference_index, last_index, points, method,
                                             dict(params), report)
                except Exception as exc:  # whatever the tracker raises: report it, never hang
                    if cancel.is_set():
                        return
                    self.taskFailed.emit(token, key, str(exc) or type(exc).__name__)
                    continue
                if result is None or cancel.is_set():
                    return
                self.taskDone.emit(token, key, result, time.perf_counter() - start,
                                   store.decode_seconds - decoding)
            self.finished.emit(token)
        except RuntimeError:
            pass  # the dialog (and this object) was deleted while the probes were tracked


# =========================================================================== setups
class SetupCard(QFrame):
    """One setup: a letter, whether it is in use (else a Use button), a menu, and the
    algorithm with its parameters (the Tracker dialog's form)."""

    useRequested = Signal(str, bool)  # which setup, then run the full tracking
    sizeRequested = Signal(str)  # search the window size of this setup

    def __init__(self, which: str, method: str, param_sets: dict, on_change):
        super().__init__()
        self.which = which
        self.setObjectName("setupCard")
        self.setProperty("setup", which)
        name = NAMES[which]

        self.title = QLabel(f"Setup {name}")
        self.title.setObjectName("setupTitle")
        self.subtitle = _muted()
        self.in_use = QLabel("✓ In use")
        self.in_use.setObjectName("inUseChip")
        self.in_use.setToolTip("These are the tracker settings of your project: the next "
                               "tracking run uses them.")
        self.use_btn = QToolButton()
        self.use_btn.setObjectName("useButton")
        self.use_btn.setText(f"Use {name}")
        self.use_btn.setToolTip(f"Make setup {name} the tracker settings of your project "
                                "(the next tracking run uses them)")
        self.use_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        use_menu = QMenu(self.use_btn)
        self.use_action = use_menu.addAction(f"Use {name}")
        self.use_and_run_action = use_menu.addAction(f"Use {name} and run tracking")
        self.use_action.triggered.connect(lambda: self.useRequested.emit(which, False))
        self.use_and_run_action.triggered.connect(lambda: self.useRequested.emit(which, True))
        self.use_btn.setMenu(use_menu)
        self.use_btn.clicked.connect(lambda: self.useRequested.emit(which, False))
        self.menu_btn = QToolButton()
        self.menu_btn.setObjectName("cardMenu")
        self.menu_btn.setText("⋯")
        self.menu_btn.setToolTip("Copy, swap or reset this setup")
        self.menu_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu = QMenu(self.menu_btn)
        self.menu_btn.setMenu(self.menu)

        header = QGridLayout()
        header.setHorizontalSpacing(8)
        header.setVerticalSpacing(2)
        header.addWidget(_badge(which), 0, 0)
        header.addWidget(self.title, 0, 1)
        header.setColumnStretch(1, 1)
        header.addWidget(self.in_use, 0, 2)
        header.addWidget(self.use_btn, 0, 3)
        header.addWidget(self.menu_btn, 0, 4)
        header.addWidget(self.subtitle, 1, 1, 1, 4)

        body = QWidget()
        body.setObjectName("cardBody")
        form_layout = QFormLayout(body)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form_layout.setVerticalSpacing(6)
        self.form = TrackerForm(form_layout, method, param_sets, on_change=lambda: on_change(which))
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setStyleSheet("color: #e3e7ec;")
        self.size_btn = _tool_button("Find the best window size…", "scan",
                                     "Try window sizes on the probes and recommend the smallest "
                                     "one that keeps about as many probes, about as precisely, "
                                     "as the best size")
        self.size_btn.clicked.connect(lambda: self.sizeRequested.emit(which))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.addLayout(header)
        layout.addWidget(rule)
        layout.addWidget(body)
        layout.addWidget(self.size_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.setMinimumWidth(290)
        self._descriptions = body.findChildren(QLabel, "algorithmDescription")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # A word-wrapped label in a QFormLayout gets the height of its first width: give the
        # algorithm description the height it needs at the width it has now.
        for label in self._descriptions:
            if label.isVisible() and label.width() > 0:
                height = label.heightForWidth(label.width())
                if height > 0 and height != label.minimumHeight():
                    label.setMinimumHeight(height)

    def set_in_use(self, in_use: bool) -> None:
        self.in_use.setVisible(in_use)
        self.use_btn.setVisible(not in_use)


# =========================================================================== scores
class OutcomeBar(QWidget):
    """A stacked bar of the probes' outcomes: tracked throughout, found again, lost."""

    def __init__(self):
        super().__init__()
        self.setObjectName("outcomeBar")
        self._counts = None
        self.setFixedHeight(10)
        self.setMinimumWidth(80)

    def set_counts(self, counts) -> None:
        self._counts = None if counts is None else tuple(int(c) for c in counts)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PENDING_HEX))
        painter.drawRoundedRect(rect, 4, 4)
        total = sum(self._counts) if self._counts else 0
        if not total:
            return
        outline = QPainterPath()
        outline.addRoundedRect(rect, 4, 4)
        painter.setClipPath(outline)
        x = rect.left()
        for code, count in zip((probe.TRACKED_THROUGHOUT, probe.FOUND_AGAIN, probe.LOST_POINT),
                               self._counts):
            width = rect.width() * count / total
            if width > 0:
                painter.setBrush(QColor(OUTCOME_HEX[code]))
                painter.drawRect(QRectF(x, rect.top(), width + 0.5, rect.height()))
            x += width


class ScoreCard(QFrame):
    """What one setup did to the probes, at a glance: how many reach the last frame, a bar of
    the outcomes, the forward-backward error and the time."""

    def __init__(self, which: str):
        super().__init__()
        self.which = which
        self.setObjectName("scoreCard")
        self.name = QLabel()
        self.name.setObjectName("sectionTitle")
        self.big = QLabel()
        self.big.setObjectName("scoreBig")
        self.of = _muted(wrap=False)
        self.of.setWordWrap(True)
        title = QHBoxLayout()
        title.setSpacing(8)
        title.addWidget(_badge(which))
        title.addWidget(self.name, stretch=1)
        headline = QHBoxLayout()
        headline.setSpacing(8)
        headline.addWidget(self.big, alignment=Qt.AlignmentFlag.AlignBottom)
        headline.addWidget(self.of, stretch=1, alignment=Qt.AlignmentFlag.AlignBottom)
        self.bar = OutcomeBar()
        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setWordWrap(True)
        self.details.setStyleSheet("font-size: 12px;")
        self.message = QLabel()
        self.message.setObjectName("scoreMessage")
        self.message.setWordWrap(True)
        self._parts = (self.big, self.of, self.bar, self.details)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)
        layout.addLayout(title)
        layout.addLayout(headline)
        layout.addWidget(self.bar)
        layout.addWidget(self.details)
        layout.addWidget(self.message)
        layout.addStretch(1)
        self.setMinimumWidth(200)
        self.show_message("", "")

    def show_summary(self, name: str, summary: probe.ProbeSummary, metrics: str) -> None:
        self.name.setText(name)
        self.big.setText(str(summary.valid_last))
        self.of.setText(f"of {summary.n_points} probes reach the last frame")
        self.bar.set_counts((summary.tracked, summary.found_again, summary.lost))
        parts = []
        for code, count in ((probe.TRACKED_THROUGHOUT, summary.tracked),
                            (probe.FOUND_AGAIN, summary.found_again),
                            (probe.LOST_POINT, summary.lost)):
            if count or code == probe.TRACKED_THROUGHOUT:
                parts.append(f'<span style="color:{OUTCOME_HEX[code]}">●</span>&nbsp;'
                             f'{count}&nbsp;{OUTCOME_WORDS[code]}')
        self.details.setText(" &nbsp; ".join(parts)
                             + f'<br><span style="color:#6b727a">{html.escape(metrics)}</span>')
        for widget in self._parts:
            widget.setVisible(True)
        self.message.setVisible(False)

    def show_message(self, name: str, text: str, *, error: bool = False) -> None:
        self.name.setText(name)
        for widget in self._parts:
            widget.setVisible(False)
        self.message.setText(text)
        self.message.setProperty("error", "true" if error else "false")
        _restyle(self.message)
        self.message.setVisible(bool(text))

    def summary_text(self) -> str:
        """What the card says, as plain text (tests)."""
        if not self.big.isVisibleTo(self):
            return self.message.text()
        return f"{self.big.text()} {self.of.text()}"


# =========================================================================== probe map
class _GridHeader(QWidget):
    def __init__(self, grid: "ProbeGrid"):
        super().__init__(grid)
        self._grid = grid
        self.setMouseTracking(True)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        self._grid._paint_header(painter, self.rect())

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._grid._request_frame_at(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._grid._request_frame_at(event.position().x())


class ProbeGrid(QAbstractScrollArea):
    """The probes over the frames: one row per probe, one lane per setup, one column per frame,
    colored by what the setup has there (``STATE_HEX``). A lane still being tracked is gray.

    A click selects the probe (``probeSelected(row)``) and asks for that frame
    (``frameRequested``); dragging scrubs. Up/Down select the previous/next probe in the shown
    order, Left/Right ask for the previous/next frame. ``describe(row, frame)`` gives the
    tooltip."""

    probeSelected = Signal(int)
    frameRequested = Signal(int)
    LABEL_W = 92
    RIGHT_PAD = 12
    HEADER_H = 24
    LANE_H = 8
    LANE_GAP = 3
    ROW_PAD = 4

    def __init__(self):
        super().__init__()
        self.setObjectName("probeGrid")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setViewportMargins(0, self.HEADER_H, 0, 0)
        self._header = _GridHeader(self)
        self.viewport().setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.verticalScrollBar().valueChanged.connect(lambda _v: self.viewport().update())
        self.describe = None
        self._first = 0
        self._count = 0
        self._current = -1
        self._labels = []
        self._lanes = []  # (name, QColor, (F, P) states or None)
        self._order = []
        self._selected = -1
        self._hover = -1
        self._hint = ""
        self._images = {}  # (lane, bins) -> QImage of every probe's lane
        self.setMinimumHeight(110)

    # ---- data
    def set_data(self, first: int, count: int, labels, lanes, order) -> None:
        self._first, self._count = int(first), int(count)
        self._labels, self._lanes, self._order = list(labels), list(lanes), [int(r) for r in order]
        self._images.clear()
        self._hint = ""
        self._update_scroll()
        self.viewport().update()
        self._header.update()

    def set_hint(self, text: str) -> None:
        self._labels, self._lanes, self._order, self._count = [], [], [], 0
        self._images.clear()
        self._hint = text
        self._update_scroll()
        self.viewport().update()
        self._header.update()

    def order(self) -> list:
        """The probe rows in the shown order."""
        return list(self._order)

    def set_selected(self, row: int) -> None:
        if row != self._selected:
            self._selected = row
            self.viewport().update()
        self.ensure_visible(row)

    def set_current(self, frame: int) -> None:
        if frame != self._current:
            self._current = frame
            self.viewport().update()
            self._header.update()

    def row_height(self) -> int:
        lanes = max(1, len(self._lanes))
        return 2 * self.ROW_PAD + lanes * self.LANE_H + (lanes - 1) * self.LANE_GAP

    def ensure_visible(self, row: int) -> None:
        if row not in self._order:
            return
        height = self.row_height()
        top = self._order.index(row) * height
        bar = self.verticalScrollBar()
        if top < bar.value():
            bar.setValue(top)
        elif top + height > bar.value() + self.viewport().height():
            bar.setValue(top + height - self.viewport().height())

    # ---- geometry
    def _lanes_span(self) -> tuple:
        left = float(self.LABEL_W)
        return left, max(1.0, self.viewport().width() - left - self.RIGHT_PAD)

    def _x_of(self, frame: int) -> float:
        left, width = self._lanes_span()
        return left + (frame - self._first + 0.5) / max(1, self._count) * width

    def _frame_at(self, x: float) -> Optional[int]:
        if not self._count or x < self.LABEL_W:
            return None
        left, width = self._lanes_span()
        offset = int((x - left) / width * self._count)
        return self._first + min(max(offset, 0), self._count - 1)

    def _row_at(self, y: float) -> int:
        index = int((y + self.verticalScrollBar().value()) // self.row_height())
        return self._order[index] if 0 <= index < len(self._order) else -1

    def _update_scroll(self) -> None:
        total = len(self._order) * self.row_height()
        bar = self.verticalScrollBar()
        bar.setRange(0, max(0, total - self.viewport().height()))
        bar.setPageStep(max(1, self.viewport().height()))
        bar.setSingleStep(self.row_height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        geometry = self.viewport().geometry()
        self._header.setGeometry(geometry.left(), geometry.top() - self.HEADER_H,
                                 geometry.width(), self.HEADER_H)
        self._images.clear()
        self._update_scroll()

    def _lane_image(self, lane: int, bins: int) -> Optional[QImage]:
        """Every probe's lane ``lane`` as one image row each, ``bins`` columns wide: a column
        that covers several frames shows the state that says most (``probe.frame_states``)."""
        states = self._lanes[lane][2]
        if states is None:
            return None
        image = self._images.get((lane, bins))
        if image is None:
            frames = states.shape[0]
            if bins < frames:
                edges = np.linspace(0, frames, bins + 1).astype(np.intp)[:-1]
                states = np.maximum.reduceat(states, edges, axis=0)
            rgb = np.ascontiguousarray(_STATE_RGB[states.T])  # (P, bins, 3)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
            self._images[(lane, bins)] = image
        return image

    # ---- painting
    def _paint_header(self, painter: QPainter, rect) -> None:
        painter.fillRect(rect, QColor("#ffffff"))
        painter.setPen(QPen(GRID, 1))
        painter.drawLine(QPointF(0, rect.height() - 0.5), QPointF(rect.width(), rect.height() - 0.5))
        painter.setFont(_small_font(self, 10, bold=True))
        painter.setPen(MUTED)
        painter.drawText(QRectF(10, 0, self.LABEL_W - 10, rect.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "PROBE")
        if not self._count:
            return
        left, width = self._lanes_span()
        painter.setFont(_small_font(self, 10))
        step = _nice_step(self._count, width / 64.0)
        start = -(-self._first // step) * step
        for frame in range(start, self._first + self._count, step):
            x = self._x_of(frame)
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(x, rect.height() - 5), QPointF(x, rect.height() - 1))
            painter.setPen(MUTED)
            painter.drawText(QRectF(x - 30, 0, 60, rect.height() - 5),
                             Qt.AlignmentFlag.AlignCenter, str(frame))
        if self._first <= self._current < self._first + self._count:
            x = self._x_of(self._current)
            label = str(self._current)
            box = QRectF(x - 15, 2, 30, rect.height() - 8)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(INK)
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.setFont(_small_font(self, 10, bold=True))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

    def paintEvent(self, event) -> None:
        painter = QPainter(self.viewport())
        area = self.viewport().rect()
        painter.fillRect(area, QColor("#ffffff"))
        if not self._order:
            painter.setPen(MUTED)
            painter.drawText(QRectF(area).adjusted(16, 8, -16, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._hint)
            return
        height = self.row_height()
        offset = self.verticalScrollBar().value()
        first = offset // height
        last = min(len(self._order), (offset + area.height()) // height + 1)
        left, width = self._lanes_span()
        bins = max(1, min(self._count, int(width)))
        images = [self._lane_image(i, bins) for i in range(len(self._lanes))]
        label_font = _small_font(self, 11)
        letter_font = _small_font(self, 8, bold=True)
        for index in range(first, last):
            row = self._order[index]
            y = index * height - offset
            band = QRectF(0, y, area.width(), height)
            if row == self._selected:
                painter.fillRect(band, QColor("#e7efff"))
                painter.fillRect(QRectF(0, y, 3, height), QColor("#2563eb"))
            elif row == self._hover:
                painter.fillRect(band, QColor("#f5f7fa"))
            painter.setFont(label_font)
            painter.setPen(INK)
            painter.drawText(QRectF(12, y, self.LABEL_W - 34, height),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                             self._labels[row] if row < len(self._labels) else "")
            for lane, (name, color, states) in enumerate(self._lanes):
                top = y + self.ROW_PAD + lane * (self.LANE_H + self.LANE_GAP)
                if len(self._lanes) > 1:
                    painter.setFont(letter_font)
                    painter.setPen(color)
                    painter.drawText(QRectF(self.LABEL_W - 20, top - 1, 14, self.LANE_H + 2),
                                     Qt.AlignmentFlag.AlignCenter, name)
                target = QRectF(left, top, width, self.LANE_H)
                image = images[lane]
                if image is None or row >= image.height():
                    painter.fillRect(target, QColor(PENDING_HEX))
                else:
                    painter.drawImage(target, image, QRectF(0, row, image.width(), 1))
            painter.setPen(QPen(FAINT, 1))
            painter.drawLine(QPointF(0, y + height - 0.5), QPointF(area.width(), y + height - 0.5))
        if self._first <= self._current < self._first + self._count:
            x = self._x_of(self._current)
            bottom = min(area.height(), len(self._order) * height - offset)
            painter.setPen(QPen(QColor(43, 47, 51, 170), 1.2))
            painter.drawLine(QPointF(x, 0), QPointF(x, bottom))

    # ---- interaction
    def _request_frame_at(self, x: float) -> None:
        frame = self._frame_at(x)
        if frame is not None:
            self.frameRequested.emit(frame)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        row = self._row_at(event.position().y())
        if row >= 0:
            self.probeSelected.emit(row)
        self._request_frame_at(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        row = self._row_at(event.position().y())
        if row != self._hover:
            self._hover = row
            self.viewport().update()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._request_frame_at(event.position().x())

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.viewport().update()
        super().leaveEvent(event)

    def viewportEvent(self, event) -> bool:
        if event.type() == event.Type.ToolTip:
            row = self._row_at(event.pos().y())
            frame = self._frame_at(event.pos().x())
            if row >= 0 and frame is not None and self.describe is not None:
                QToolTip.showText(event.globalPos(), self.describe(row, frame), self.viewport())
            else:
                QToolTip.hideText()
            return True
        return super().viewportEvent(event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._order:
            index = self._order.index(self._selected) if self._selected in self._order else -1
            index = index + (1 if key == Qt.Key.Key_Down else -1)
            self.probeSelected.emit(self._order[min(max(index, 0), len(self._order) - 1)])
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self._count:
            step = 1 if key == Qt.Key.Key_Right else -1
            current = self._current if self._current >= 0 else self._first
            frame = min(max(current + step, self._first), self._first + self._count - 1)
            self.frameRequested.emit(frame)
        else:
            super().keyPressEvent(event)


def _nice_step(count: int, slots: float) -> int:
    """A round step (1, 2, 5, 10, 20, ...) that puts at most ``slots`` labels on ``count``."""
    step = 1
    while count / step > max(1.0, slots):
        for factor in (2, 5 / 2, 2):  # 1 -> 2 -> 5 -> 10 -> 20 -> 50 ...
            step = int(round(step * factor))
            if count / step <= max(1.0, slots):
                break
    return step


# =========================================================================== the probe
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


class PatchGrid(QWidget):
    """One probe on one frame, as a strip of images: its window on the reference frame, then
    per setup the shown frame resampled back into the reference shape around the tracked
    position (the same material, standing still, when the track is right) and where it differs
    from the reference (white = same, red = differs). A box marks the tracker's window, a cross
    the point; a caption under each setup says what it has on this frame."""

    TITLE_H = 18
    CAPTION_H = 18
    PAIR_GAP = 6
    GROUP_GAP = 18
    MAX_SIDE = 190.0

    def __init__(self):
        super().__init__()
        self._reference = None  # QImage
        self._reference_title = ""
        self._panels = []  # (title, QColor, current QImage | None, difference QImage | None, caption, QColor, window)
        self._half = 1
        self._message = ""
        self.setMinimumSize(320, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip("Reference: the probe's window on the reference frame. For each setup: "
                        "the shown frame, resampled back into the reference shape around the "
                        "tracked position (when the track is right it shows the same material "
                        "and stands still while you step through the frames), and where it "
                        "differs from the reference after matching brightness (white = same, "
                        "red = differs). The box is the tracker's window.")

    def set_patches(self, reference, reference_title: str, panels, half: int) -> None:
        """``reference``: the reference window (uint8 array); ``panels``: per setup
        ``(title, color, current, difference, caption, caption color, window)`` with
        ``current`` / ``difference`` the arrays of :func:`app.core.probe.patches` (None: none)."""
        self._reference = _gray_image(reference)
        self._reference_title = reference_title
        self._panels = [(title, color,
                         None if current is None else _gray_image(current),
                         None if difference is None else _difference_image(difference),
                         caption, caption_color, int(window))
                        for title, color, current, difference, caption, caption_color, window
                        in panels]
        self._half = max(1, int(half))
        self._message = ""
        self.update()

    def set_message(self, text: str) -> None:
        self._reference, self._panels, self._message = None, [], text
        self.update()

    @property
    def message(self) -> str:
        return self._message

    def captions(self) -> list:
        """The caption under each setup's images (tests)."""
        return [panel[4] for panel in self._panels]

    def has_images(self) -> bool:
        return self._reference is not None

    def _side(self) -> float:
        images = 1 + 2 * len(self._panels)
        gaps = len(self._panels) * (self.GROUP_GAP + self.PAIR_GAP)
        side = min((self.width() - gaps - 4) / images,
                   self.height() - self.TITLE_H - self.CAPTION_H - 2, self.MAX_SIDE)
        return max(side, 12.0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if self._reference is None:
            painter.setFont(_small_font(self, 11))
            painter.setPen(MUTED)
            painter.drawText(QRectF(self.rect()).adjusted(8, 8, -8, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._message)
            return
        side = self._side()
        size = 2 * self._half + 1
        scale = side / size
        top = float(self.TITLE_H)

        def image_at(x, image, color, window):
            rect = QRectF(x, top, side, side)
            if image is None:
                painter.fillRect(rect, QColor(PENDING_HEX))
            else:
                painter.drawImage(rect, image)
            painter.setPen(QPen(GRID, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            if image is None:
                return
            centre = QPointF(rect.left() + (self._half + 0.5) * scale,
                             rect.top() + (self._half + 0.5) * scale)
            painter.setPen(QPen(color, 1))
            if 0 < window < size:
                half = window / 2.0 * scale
                painter.drawRect(QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half))
            arm = max(4.0, 0.04 * side)
            painter.drawLine(QPointF(centre.x() - arm, centre.y()), QPointF(centre.x() + arm, centre.y()))
            painter.drawLine(QPointF(centre.x(), centre.y() - arm), QPointF(centre.x(), centre.y() + arm))

        def text_at(x, width, y, height, text, color, bold=False):
            painter.setFont(_small_font(self, 11, bold=bold))
            painter.setPen(color)
            elided = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(width))
            painter.drawText(QRectF(x, y, width, height),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

        x = 2.0
        window = self._panels[0][6] if self._panels else 0
        text_at(x, side, 0, self.TITLE_H - 2, self._reference_title, MUTED)
        image_at(x, self._reference, QColor("#5b6168"), window)
        x += side
        for title, color, current, difference, caption, caption_color, window in self._panels:
            x += self.GROUP_GAP
            pair = 2 * side + self.PAIR_GAP
            text_at(x, side, 0, self.TITLE_H - 2, title, color, bold=True)
            text_at(x + side + self.PAIR_GAP, side, 0, self.TITLE_H - 2, "difference", MUTED)
            image_at(x, current, color, window)
            image_at(x + side + self.PAIR_GAP, difference, color, window)
            text_at(x, pair, top + side + 2, self.CAPTION_H, caption, caption_color)
            x += pair


class QualityChart(QWidget):
    """Two lanes over the frames of the tracked range for one probe, each on its own scale:
    the match quality the algorithm reports per frame, and the distance between the forward and
    the backward pass, one curve per setup (in its color), with a legend. A dashed line in a
    setup's color marks the frame it lost the point on, dots the frames it found it again; the
    dotted red line is the acceptance limit. Hovering shows the values; a click or drag asks for
    that frame (``frameRequested``)."""

    frameRequested = Signal(int)
    LABEL_W = ProbeGrid.LABEL_W
    RIGHT_PAD = ProbeGrid.RIGHT_PAD
    LEGEND_H = 18
    LANE_GAP = 10
    AXIS_H = 14

    def __init__(self):
        super().__init__()
        self._first = 0
        self._count = 0
        self._current = -1
        self._hover = -1
        self._lanes = []  # (title, [(values, color, name)], limit or None)
        self._markers = []  # (color, lost_at, recovered (F,) bool)
        self._hint = ""
        self.setMinimumSize(360, 130)
        self.setMouseTracking(True)

    def set_series(self, first: int, lanes, markers) -> None:
        """``lanes``: ``(title, [(values per frame, color, name), ...], limit)`` (NaN leaves a
        gap); ``markers``: ``(color, lost_at cut index or -1, recovered per frame)``."""
        self._first = int(first)
        self._lanes = lanes
        self._count = len(lanes[0][1][0][0]) if lanes and lanes[0][1] else 0
        self._markers = [(color, int(lost), np.asarray(found, dtype=bool))
                         for color, lost, found in markers]
        self._hint = ""
        self.update()

    def set_hint(self, text: str) -> None:
        self._lanes, self._markers, self._count, self._hint = [], [], 0, text
        self.update()

    def set_current(self, index: int) -> None:
        if index != self._current:
            self._current = index
            self.update()

    def lanes(self) -> list:
        return list(self._lanes)

    def markers(self) -> list:
        return list(self._markers)

    @property
    def frame_count(self) -> int:
        return self._count

    def _lane_rect(self, i: int) -> QRectF:
        count = max(1, len(self._lanes))
        top = self.LEGEND_H + 4
        height = (self.height() - top - (count - 1) * self.LANE_GAP - self.AXIS_H) / count
        return QRectF(self.LABEL_W, top + i * (height + self.LANE_GAP),
                      max(1.0, self.width() - self.LABEL_W - self.RIGHT_PAD), max(1.0, height))

    def _x_of(self, offset, rect: QRectF):
        return rect.left() + (np.asarray(offset, dtype=np.float64) + 0.5) / max(1, self._count) * rect.width()

    def _offset_at(self, x: float) -> int:
        rect = self._lane_rect(0)
        offset = int((x - rect.left()) / max(1.0, rect.width()) * self._count)
        return min(max(offset, 0), max(0, self._count - 1))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._count:
            self.frameRequested.emit(self._first + self._offset_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if not self._count:
            return
        offset = self._offset_at(event.position().x()) if event.position().x() >= self.LABEL_W else -1
        if offset != self._hover:
            self._hover = offset
            self.update()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.frameRequested.emit(self._first + self._offset_at(event.position().x()))

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setFont(_small_font(self, 10))
        if not self._lanes or not self._count:
            painter.setPen(MUTED)
            painter.drawText(QRectF(self.rect()).adjusted(8, 8, -8, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._hint)
            return
        self._paint_legend(painter)
        offsets = np.arange(self._count)
        for i, (title, series, limit) in enumerate(self._lanes):
            rect = self._lane_rect(i)
            finite = [values[np.isfinite(values)] for values, _, _ in series]
            tops = [float(v.max()) for v in finite if v.size]
            if limit is not None and np.isfinite(limit):
                tops.append(float(limit))
            top = max(tops) * 1.1 if tops and max(tops) > 0 else 1.0
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(rect.right(), rect.bottom() + 0.5))
            painter.setFont(_small_font(self, 11))
            painter.setPen(INK)
            used = painter.drawText(QRectF(4, rect.top(), self.LABEL_W - 8, 30),
                                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
                                    | Qt.TextFlag.TextWordWrap, title)
            painter.setFont(_small_font(self, 10))
            painter.setPen(MUTED)
            painter.drawText(QRectF(4, used.bottom(), self.LABEL_W - 8, 13),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"0 – {top:.3g}")
            x = self._x_of(offsets, rect)
            if limit is not None and np.isfinite(limit):
                y = rect.bottom() - min(limit / top, 1.0) * rect.height()
                painter.setPen(QPen(LOST_COLOR, 1, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            for values, color, _name in series:
                known = np.isfinite(values)
                y = rect.bottom() - np.minimum(np.where(known, values, 0.0) / top, 1.0) * rect.height()
                self._draw_series(painter, x, y, known, QPen(color, 1.6))
            for number, (color, lost_at, found) in enumerate(self._markers):
                if lost_at >= 0:
                    cx = float(self._x_of(lost_at, rect))
                    painter.setPen(QPen(color, 1.2, Qt.PenStyle.DashLine))
                    painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))
                if i == 0:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(color)
                    for offset in np.flatnonzero(found[:self._count]):
                        cx = float(self._x_of(offset, rect))
                        painter.drawEllipse(QPointF(cx, rect.bottom() - 3 - 5 * number), 2.2, 2.2)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
            if self._first <= self._current < self._first + self._count:
                cx = float(self._x_of(self._current - self._first, rect))
                painter.setPen(QPen(INK, 1))
                painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))
            if 0 <= self._hover < self._count:
                self._paint_hover(painter, rect, series)
        painter.setPen(MUTED)
        painter.setFont(_small_font(self, 10))
        rect = self._lane_rect(len(self._lanes) - 1)
        labels = QRectF(rect.left(), rect.bottom() + 1, rect.width(), self.AXIS_H - 1)
        painter.drawText(labels, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(self._first))
        painter.drawText(labels, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                         str(self._first + self._count - 1))

    def _paint_legend(self, painter: QPainter) -> None:
        items = []
        seen = set()
        for _title, series, limit in self._lanes:
            for _values, color, name in series:
                if name not in seen:
                    seen.add(name)
                    items.append(("line", color, name))
        if any(limit is not None and np.isfinite(limit) for _t, _s, limit in self._lanes):
            items.append(("dots", LOST_COLOR, "acceptance limit"))
        if any(lost >= 0 for _c, lost, _f in self._markers):
            items.append(("dash", MUTED, "lost"))
        if any(found.any() for _c, _l, found in self._markers):
            items.append(("dot", MUTED, "found again"))
        painter.setFont(_small_font(self, 10))
        metrics = painter.fontMetrics()
        x = float(self.LABEL_W)
        y = self.LEGEND_H / 2.0 + 1
        for kind, color, name in items:
            if kind == "dot":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(x + 7, y), 2.4, 2.4)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                style = {"line": Qt.PenStyle.SolidLine, "dots": Qt.PenStyle.DotLine,
                         "dash": Qt.PenStyle.DashLine}[kind]
                if kind == "dash":
                    painter.setPen(QPen(color, 1.2, style))
                    painter.drawLine(QPointF(x + 7, y - 6), QPointF(x + 7, y + 6))
                else:
                    painter.setPen(QPen(color, 2 if kind == "line" else 1.2, style))
                    painter.drawLine(QPointF(x, y), QPointF(x + 14, y))
            painter.setPen(INK if kind == "line" else MUTED)
            painter.drawText(QPointF(x + 18, y + metrics.ascent() / 2.0 - 1), name)
            x += 18 + metrics.horizontalAdvance(name) + 14

    def _paint_hover(self, painter: QPainter, rect: QRectF, series) -> None:
        cx = float(self._x_of(self._hover, rect))
        painter.setPen(QPen(QColor(43, 47, 51, 60), 1))
        painter.drawLine(QPointF(cx, rect.top()), QPointF(cx, rect.bottom()))
        parts = []
        for values, color, name in series:
            value = values[self._hover] if self._hover < len(values) else np.nan
            parts.append((color, f"{name} {value:.3g}" if np.isfinite(value) else f"{name} —"))
        text = f"frame {self._first + self._hover}"
        painter.setFont(_small_font(self, 10))
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + sum(metrics.horizontalAdvance(t) + 10 for _c, t in parts) + 12
        box = QRectF(rect.right() - width, rect.top() + 1, width, 15)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.drawRect(box)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        x = box.left() + 4
        baseline = box.top() + 11
        painter.setPen(MUTED)
        painter.drawText(QPointF(x, baseline), text)
        x += metrics.horizontalAdvance(text) + 10
        for color, part in parts:
            painter.setPen(color)
            painter.drawText(QPointF(x, baseline), part)
            x += metrics.horizontalAdvance(part) + 10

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
            painter.drawEllipse(run[0], 1.4, 1.4)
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


def _tool_button(text: str, icon: str, tip: str, checkable: bool = False) -> QToolButton:
    button = QToolButton()
    button.setObjectName("labTool")
    button.setText(text)
    button.setIcon(load_icon(icon, size=14))
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setToolTip(tip)
    button.setCheckable(checkable)
    return button


def _legend_html() -> str:
    swatches = " &nbsp; ".join(
        f'<span style="color:{STATE_HEX[state]}">■</span> {STATE_WORDS[state]}'
        for state in (probe.ON_TRACK, probe.RECOVERED_HERE, probe.LOST_HERE, probe.NO_POSITION))
    marks = (f'On the image: <span style="color:{SETUP_HEX[SETUP_A]}">○ A</span> '
             f'<span style="color:{SETUP_HEX[SETUP_B]}">□ B</span>')
    return f"{swatches} &nbsp;&nbsp;│&nbsp;&nbsp; {marks}"


# =========================================================================== the window
class TrackerLabDialog(QDialog):
    """The Tracker Lab window (see the module docstring)."""

    applyRequested = Signal(str, object)  # method, its parameters
    runRequested = Signal()
    frameRequested = Signal(int)

    def __init__(self, window, *, background: bool = True):
        super().__init__(window)
        self.setWindowTitle("Tracker Lab")
        self.setObjectName("trackerLab")
        self.setModal(False)
        self.setStyleSheet(LAB_QSS)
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
        self._errors = {}  # settings key -> why the tracker refused them
        self._pending = set()  # settings keys of the run in progress
        self._selected = -1  # probe row
        self._auto_select = True  # the selection follows the top of the map until one is chosen
        self._was_applied = {which: True for which in SETUPS}  # before a session change
        self._using = False  # Use is being applied: the other setup keeps its settings
        self._tool: Optional[ProbePickTool] = None
        self._arming = False
        self._size_dialog: Optional[WindowSizeDialog] = None
        self._progress = (0, 0)
        memory = getattr(window, "tracker_lab_memory", None)
        self._memory = memory if isinstance(memory, dict) else None
        self._runner = ProbeRunner(self, background=background)
        self._runner.progress.connect(self._on_progress)
        self._runner.taskDone.connect(self._on_task_done)
        self._runner.taskFailed.connect(self._on_task_failed)
        self._runner.finished.connect(self._on_finished)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(RUN_DELAY_MS)
        self._timer.timeout.connect(self._start_run)

        # ---- header: what this is, and what it is doing --------------------------
        intro = QLabel(INTRO)
        intro.setObjectName("labIntro")
        intro.setWordWrap(True)
        self.status_label = QLabel()
        self.status_label.setObjectName("labStatus")
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("labProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedSize(110, 6)
        header = QHBoxLayout()
        header.addWidget(intro, stretch=1)
        header.addSpacing(16)
        header.addWidget(self.progress_bar, alignment=Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.status_label, alignment=Qt.AlignmentFlag.AlignVCenter)

        # ---- the two setups ---------------------------------------------------
        applied_sets = self._applied_sets()
        self.cards = {}
        for which in SETUPS:
            card = SetupCard(which, self.state.tracking_method, applied_sets, self._on_setup_changed)
            card.useRequested.connect(self.use)
            card.sizeRequested.connect(self.open_size_search)
            self.cards[which] = card
        for which in SETUPS:
            other = SETUP_B if which == SETUP_A else SETUP_A
            menu = self.cards[which].menu
            menu.addAction(f"Copy {NAMES[other]} into {NAMES[which]}",
                           lambda w=which, o=other: self.copy_setup(o, w))
            menu.addAction("Swap A and B", self.swap_setups)
            menu.addSeparator()
            menu.addAction("Reset to the settings in use", lambda w=which: self.reset_setup(w))
        self._restore_memory()
        # ---- the scores and the verdict ---------------------------------------
        self.score_cards = {which: ScoreCard(which) for which in SETUPS}
        self.verdict_label = QLabel()
        self.verdict_label.setObjectName("labVerdict")
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setTextFormat(Qt.TextFormat.RichText)
        self.verdict_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        # Column A: its settings over its score; column B the same; the verdict under both.
        setups = QWidget()
        setups.setObjectName("cardBody")
        setups_layout = QGridLayout(setups)
        setups_layout.setContentsMargins(0, 0, 4, 0)
        setups_layout.setHorizontalSpacing(10)
        setups_layout.setVerticalSpacing(10)
        for column, which in enumerate(SETUPS):
            setups_layout.addWidget(self.cards[which], 0, column)
            setups_layout.addWidget(self.score_cards[which], 1, column)
            setups_layout.setColumnStretch(column, 1)
        self.footnote = _muted()
        setups_layout.addWidget(self.verdict_label, 2, 0, 1, 2)
        setups_layout.addWidget(self.footnote, 3, 0, 1, 2)
        setups_layout.setRowStretch(4, 1)
        self._setups = setups
        setups_scroll = QScrollArea()
        setups_scroll.setWidgetResizable(True)
        setups_scroll.setFrameShape(QFrame.Shape.NoFrame)
        setups_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        setups_scroll.setWidget(setups)
        self._setups_scroll = setups_scroll

        # ---- the probes ---------------------------------------------------------
        probes_title = QLabel("Probes")
        probes_title.setObjectName("sectionTitle")
        self.count_box = QSpinBox()
        self.count_box.setRange(MIN_PROBES, MAX_PROBES)
        self.count_box.setValue(probe.DEFAULT_PROBES)
        self.count_box.setKeyboardTracking(False)
        self.count_box.setToolTip("How many seed points are tracked as probes. More probes say "
                                  "more and take longer.")
        if self._memory and isinstance(self._memory.get("count"), int):
            self.count_box.setValue(min(max(self._memory["count"], MIN_PROBES), MAX_PROBES))
        self.count_box.valueChanged.connect(lambda _v: self._choose_probes())
        self.choose_btn = _tool_button("Choose again", "repeat",
                                       "Choose the probes anew: spread over the seed points, "
                                       "plus the points the current result had most trouble with.")
        self.choose_btn.clicked.connect(lambda: self._choose_probes())
        self.pick_btn = _tool_button("Pick", "circle-plus", PICK_HINT, checkable=True)
        self.pick_btn.toggled.connect(self._on_pick_toggled)
        self.remove_btn = _tool_button("Remove", "circle-minus",
                                       "Stop tracking the selected probe (the seed point stays)")
        self.remove_btn.clicked.connect(self._remove_selected)
        self.order_box = QComboBox()
        for label, value in ORDERS:
            self.order_box.addItem(label, value)
        if self._memory and self._memory.get("order"):
            self.order_box.setCurrentIndex(max(0, self.order_box.findData(self._memory["order"])))
        self.order_box.setToolTip("The order of the probes in the map")
        self.order_box.currentIndexChanged.connect(lambda _i: self._update_grid())
        probe_bar = QHBoxLayout()
        probe_bar.setSpacing(6)
        probe_bar.addWidget(probes_title)
        probe_bar.addSpacing(4)
        probe_bar.addWidget(self.count_box)
        probe_bar.addWidget(self.choose_btn)
        probe_bar.addWidget(self.pick_btn)
        probe_bar.addWidget(self.remove_btn)
        probe_bar.addStretch(1)
        probe_bar.addWidget(_muted("Order", wrap=False))
        probe_bar.addWidget(self.order_box)
        legend = QLabel(_legend_html())
        legend.setTextFormat(Qt.TextFormat.RichText)
        legend.setObjectName("labMuted")
        self.grid = ProbeGrid()
        self.grid.describe = self._describe_cell
        self.grid.probeSelected.connect(self.select_probe)
        self.grid.frameRequested.connect(self.frameRequested)
        probes_panel = QFrame()
        probes_panel.setObjectName("labPanel")
        probes_layout = QVBoxLayout(probes_panel)
        probes_layout.setContentsMargins(12, 10, 12, 10)
        probes_layout.setSpacing(6)
        probes_layout.addLayout(probe_bar)
        probes_layout.addWidget(legend)
        probes_layout.addWidget(self.grid, stretch=1)

        # ---- the selected probe ---------------------------------------------------
        self.probe_title = QLabel()
        self.probe_title.setObjectName("sectionTitle")
        self.probe_where = _muted(wrap=False)
        self.prev_btn = _tool_button("", "chevron-left", "The previous probe in the map (Up)")
        self.next_btn = _tool_button("", "chevron-right", "The next probe in the map (Down)")
        self.prev_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.next_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.prev_btn.clicked.connect(lambda: self._step_probe(-1))
        self.next_btn.clicked.connect(lambda: self._step_probe(1))
        title_row = QHBoxLayout()
        title_row.addWidget(self.probe_title)
        title_row.addWidget(self.probe_where, stretch=1)
        title_row.addWidget(self.prev_btn)
        title_row.addWidget(self.next_btn)
        self.sentences = {}
        sentences = QVBoxLayout()
        sentences.setSpacing(4)
        for which in SETUPS:
            label = QLabel()
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                          | Qt.TextInteractionFlag.TextSelectableByMouse)
            label.linkActivated.connect(self._on_link)
            label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            self.sentences[which] = label
            sentences.addWidget(label)
        self.patches = PatchGrid()
        self.patches.setMaximumHeight(int(PatchGrid.MAX_SIDE + PatchGrid.TITLE_H
                                          + PatchGrid.CAPTION_H + 4))
        self.chart = QualityChart()
        self.chart.frameRequested.connect(self.frameRequested)
        inspector = QFrame()
        inspector.setObjectName("labPanel")
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(12, 10, 12, 10)
        inspector_layout.setSpacing(8)
        inspector_layout.addLayout(title_row)
        inspector_layout.addWidget(self.patches, stretch=3)
        inspector_layout.addLayout(sentences)
        inspector_layout.addWidget(self.chart, stretch=2)

        results = QSplitter(Qt.Orientation.Vertical)
        results.setChildrenCollapsible(False)
        results.addWidget(probes_panel)
        results.addWidget(inspector)
        results.setStretchFactor(0, 4)
        results.setStretchFactor(1, 5)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(setups_scroll)
        split.addWidget(results)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)

        # ---- the bottom bar -----------------------------------------------------------
        self.run_btn = QPushButton("Run tracking")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.clicked.connect(self.runRequested)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        for button in (self.run_btn, self.close_btn):
            button.setAutoDefault(False)  # Enter in a value box only commits the value
        keys = _muted("In the probe map: ↑ ↓ choose a probe, ← → step through the frames. "
                      "A click on a frame number in the text goes to that frame.")
        buttons = QHBoxLayout()
        buttons.addWidget(keys, stretch=1)
        buttons.addWidget(self.run_btn)
        buttons.addWidget(self.close_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(split, stretch=1)
        layout.addLayout(buttons)
        self._fit_to_screen(split)

        self.canvas.add_overlay(self._paint_probes)
        self._update_differences()
        self._choose_probes(run=False)
        self._start_run()

    def _fit_to_screen(self, split: QSplitter) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        width, height = 1460, 940
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, int(available.width() * 0.94))
            height = min(height, int(available.height() * 0.92))
        self._split = split
        self._fit_setups()
        self.resize(width, height)
        left = self._setups_scroll.minimumWidth()
        split.setSizes([left, max(400, width - left)])

    def _fit_setups(self) -> None:
        """Make the setups pane as wide as its two columns need (no horizontal scrolling)."""
        self._setups.adjustSize()
        needed = (self._setups.minimumSizeHint().width()
                  + self._setups_scroll.verticalScrollBar().sizeHint().width() + 6)
        if needed != self._setups_scroll.minimumWidth():
            self._setups_scroll.setMinimumWidth(needed)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit_setups()
        sizes = self._split.sizes()
        left = self._setups_scroll.minimumWidth()
        if sizes and sizes[0] < left:
            self._split.setSizes([left, max(400, sum(sizes) - left)])

    # ============================================================== the setups
    def _applied_sets(self) -> dict:
        return {a.id: dict(self.state.tracking_params_for(a.id)) for a in trackers.available()}

    def applied(self) -> tuple:
        """``(method, params)`` the session tracks with."""
        return self.state.tracking_method, dict(self.state.tracking_params)

    def setup(self, which: str) -> tuple:
        """``(method, params)`` shown in setup ``which`` (``"a"`` / ``"b"``). A value the form
        merely shows rounded is the session's exact one (see :meth:`TrackerForm.values_over`),
        so an untouched setup is the settings in use and Use never rounds a setting the user
        did not edit."""
        form = self.cards[which].form
        method = form.method.currentData()
        return method, form.values_over(method, self.state.tracking_params_for(method))

    def _param_sets(self, which: str) -> dict:
        """Every algorithm's parameters as setup ``which`` shows them (exact where unedited)."""
        form = self.cards[which].form
        return {a.id: form.values_over(a.id, self.state.tracking_params_for(a.id))
                for a in trackers.available()}

    def in_use(self, which: str) -> bool:
        """Whether setup ``which`` is the session's tracker settings."""
        return _key(*self.setup(which)) == _key(*self.applied())

    def same_setups(self) -> bool:
        return _key(*self.setup(SETUP_A)) == _key(*self.setup(SETUP_B))

    def _lanes(self) -> list:
        """``(which, method, params)`` of the setups to track and show: both, or only A when B
        has the same settings."""
        lanes = [(SETUP_A, *self.setup(SETUP_A))]
        if not self.same_setups():
            lanes.append((SETUP_B, *self.setup(SETUP_B)))
        return lanes

    def _on_setup_changed(self, _which: str = None) -> None:
        if self._needs_run():
            self._schedule()
        else:
            self._timer.stop()  # settings tried before: their results show at once
        self._update_differences()
        self._refresh()

    def _needs_run(self) -> bool:
        """Whether a shown setup has neither a result nor an error for the session as it is."""
        if self._context is None or self._context != self._run_context():
            return True
        return any(_key(m, p) not in self._results and _key(m, p) not in self._errors
                   for _w, m, p in self._lanes())

    def copy_setup(self, source: str, target: str) -> None:
        """Make setup ``target`` show the settings of setup ``source``."""
        method = self.setup(source)[0]
        self.cards[target].form.set_values(method, self._param_sets(source))
        self._on_setup_changed(target)

    def swap_setups(self) -> None:
        a, b = (self.setup(SETUP_A)[0], self._param_sets(SETUP_A)), (self.setup(SETUP_B)[0], self._param_sets(SETUP_B))
        self.cards[SETUP_A].form.set_values(*b)
        self.cards[SETUP_B].form.set_values(*a)
        self._on_setup_changed()

    def reset_setup(self, which: str) -> None:
        """Make setup ``which`` the settings in use again."""
        self.cards[which].form.set_values(self.state.tracking_method, self._applied_sets())
        self._on_setup_changed(which)

    def use(self, which: str, run: bool = False) -> bool:
        """Make setup ``which`` the session's tracker settings (one recorded command), and with
        ``run`` track all points with them. False when the settings were refused (the main
        window said why). The other setup keeps what it shows."""
        method, params = self.setup(which)
        self._using = True
        try:
            self.applyRequested.emit(method, params)
        finally:
            self._using = False
        applied = self.in_use(which)
        self._update_state()
        if applied and run:
            self.runRequested.emit()
        return applied

    def _restore_memory(self) -> None:
        """B as it was left when the window was last closed (A always opens as the settings in
        use)."""
        saved = (self._memory or {}).get("b")
        if not saved:
            return
        method, param_sets = saved
        if method in {a.id for a in trackers.available()}:
            self.cards[SETUP_B].form.set_values(method, param_sets)
            self._was_applied[SETUP_B] = self.in_use(SETUP_B)

    def _remember(self) -> None:
        if self._memory is None:
            return
        self._memory.update(b=(self.setup(SETUP_B)[0], self._param_sets(SETUP_B)),
                            count=self.count_box.value(), order=self.order_box.currentData())

    def _update_differences(self) -> None:
        """Highlight, in each setup, the parameters whose value the other setup does not share,
        and say in the card's subtitle how the two relate."""
        (method_a, params_a), (method_b, params_b) = self.setup(SETUP_A), self.setup(SETUP_B)
        same_method = method_a == method_b
        differing = set()
        if same_method:
            differing = {name for name in params_a if params_a.get(name) != params_b.get(name)}
        for which, method, params, other_params in ((SETUP_A, method_a, params_a, params_b),
                                                    (SETUP_B, method_b, params_b, params_a)):
            card = self.cards[which]
            other = NAMES[SETUP_B if which == SETUP_A else SETUP_A]
            for algorithm in trackers.available():
                for param in algorithm.params:
                    label = card.form.label(param.name, algorithm.id)
                    if label is None:
                        continue
                    flag = which if (algorithm.id == method and param.name in differing) else ""
                    if label.property("differs") != flag:
                        label.setProperty("differs", flag)
                        _restyle(label)
                    if flag:
                        label.setToolTip(f"{other} uses {other_params.get(param.name)!r}")
                    elif label.toolTip():
                        label.setToolTip("")
            method_label = card.form._form.labelForField(card.form.method)
            flag = "" if same_method else which
            if method_label is not None and method_label.property("differs") != flag:
                method_label.setProperty("differs", flag)
                _restyle(method_label)
            if not same_method:
                text = f"Another algorithm than {other}"
            elif differing:
                count = len(differing)
                text = (f"1 setting differs from {other}" if count == 1
                        else f"{count} settings differ from {other}")
            else:
                text = f"The same settings as {other}"
            card.subtitle.setText(text)
            card.size_btn.setVisible(size_search.size_param(method) is not None)

    # ======================================================== the window-size search
    def open_size_search(self, which: str) -> Optional[WindowSizeDialog]:
        """Open the window-size search of setup ``which`` (window-modal: the Lab waits)."""
        if self._closed or self._seeds() is None or not self._probes_fit():
            return None
        if size_search.size_param(self.setup(which)[0]) is None:
            return None
        self._timer.stop()
        dialog = WindowSizeDialog(self, which, background=self._runner.background)
        dialog.finished.connect(self._size_search_closed)
        self._size_dialog = dialog
        dialog.open()
        return dialog

    def _size_search_closed(self, _result=None) -> None:
        dialog, self._size_dialog = self._size_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        if not self._closed:
            if self._needs_run():
                self._schedule()
            else:
                self._refresh()

    def setup_name(self, which: str) -> str:
        return NAMES[which]

    def run_context(self) -> Optional[tuple]:
        """What probe results depend on besides the settings (see :meth:`_run_context`)."""
        return self._run_context()

    def probe_positions(self) -> Optional[np.ndarray]:
        """(k, 2) float32 seed positions of the probes, or None when they do not fit the seeds."""
        if not self._probes_fit():
            return None
        return np.asarray(self._seeds(), dtype=np.float32)[self._probes]

    def frame_store(self):
        """The decoded frames the probes are tracked on (shared with the window-size search)."""
        return self._frame_store()

    def tracks_in_background(self) -> bool:
        return self._runner.background and type(self.state.sequence) is ImageSequence

    def known_runs(self, method: str, params: dict, name: str, values) -> dict:
        """``{value: (result, seconds without decoding)}`` of the probe runs already made with
        ``params`` and parameter ``name`` = value, for the session as it is now."""
        if self._context is None or self._context != self._run_context():
            return {}
        known = {}
        for value in values:
            entry = self._results.get(_key(method, dict(params, **{name: int(value)})))
            if entry is not None and entry[0].n_points == len(self._probes):
                result, seconds, decoding = entry
                known[int(value)] = (result, max(0.0, seconds - decoding))
        return known

    def adopt_run(self, method: str, params: dict, result, seconds: float, decoding: float,
                  *, context) -> None:
        """Keep a probe run made elsewhere (the window-size search) as if the Lab had made it,
        when it belongs to the session as it is now (``context``)."""
        if self._closed or context is None or context != self._run_context():
            return
        if self._context != context:
            self._results.clear()
            self._errors.clear()
            self._context = context
        self._results[_key(method, params)] = (result, seconds, decoding)

    def set_setup_value(self, which: str, name: str, value) -> None:
        """Show ``value`` for parameter ``name`` in setup ``which`` (as if typed there)."""
        self.cards[which].form.field(name).setValue(value)

    # ================================================================ probes
    def probes(self) -> np.ndarray:
        """The seed indices tracked as probes (a copy)."""
        return self._probes.copy()

    def _seeds(self) -> Optional[np.ndarray]:
        features = self.state.features
        return features if features is not None and len(features) else None

    def _choose_probes(self, run: bool = True) -> None:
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
        self._results.clear()  # other points: nothing computed so far applies
        self._errors.clear()
        self._context = None
        self._auto_select = self._selected < 0  # then: the top of the map, as it gets known
        self._refresh()
        if run:
            self._schedule(now=True)

    def selected_seed(self) -> Optional[int]:
        """The seed index of the selected probe, or None."""
        if 0 <= self._selected < len(self._probes):
            return int(self._probes[self._selected])
        return None

    def select_probe(self, row: int) -> None:
        """Select probe ``row`` (a position in :meth:`probes`)."""
        if 0 <= row < len(self._probes):
            self._auto_select = False
        if 0 <= row < len(self._probes) and row != self._selected:
            self._selected = row
            self.grid.set_selected(row)
            self._update_inspector()
            self._update_state()
            self.canvas.update()

    def _step_probe(self, step: int) -> None:
        order = self.grid.order()
        if not order:
            return
        index = order.index(self._selected) if self._selected in order else -1
        self.select_probe(order[min(max(index + step, 0), len(order) - 1)])

    def _remove_selected(self) -> None:
        if len(self._probes) > 1 and 0 <= self._selected < len(self._probes):
            order = self.grid.order()
            index = order.index(self._selected) if self._selected in order else 0
            following = [r for r in order[index + 1:] + order[:index][::-1] if r != self._selected]
            seed = int(self._probes[following[0]]) if following else None
            self._set_probes(np.delete(self._probes, self._selected), select=seed)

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
        self.pick_btn.blockSignals(True)
        self.pick_btn.setChecked(on)
        self.pick_btn.blockSignals(False)

    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            self.arm()
        else:
            self.disarm()

    def handle_canvas_click(self, image_pt) -> None:
        """Select the probe under a click; on the reference frame a seed point that is not a
        probe yet becomes one."""
        size = self.state.display_params["marker_size"]
        markers = self._shown_markers()
        if markers:
            positions = np.array([[m[2], m[3]] for m in markers], dtype=np.float64)
            hit = nearest_point(self.canvas, size, image_pt, positions, range(len(positions)))
            if hit >= 0:
                self.select_probe(markers[hit][0])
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
        entry = self._results.get(_key(method, params))
        if entry is not None and entry[0].n_points != len(self._probes):
            return None
        return entry

    def _error(self, method: str, params: dict) -> str:
        if self._context is None or self._context != self._run_context():
            return ""
        return self._errors.get(_key(method, params), "")

    def _schedule(self, now: bool = False) -> None:
        if self._closed or self._paused:
            return  # resume() starts what a pause held back
        if now:
            self._timer.stop()
            self._start_run()
        else:
            self._timer.start()

    def _start_run(self) -> None:
        """Track the probes with the setups that have no result yet (A, then B)."""
        self._timer.stop()
        if self._closed or self._paused:
            return
        self._runner.stop()
        self._pending = set()
        seeds = self._seeds()
        if seeds is not None and self._probes.size and not self._probes_fit():
            # The seed points changed and the window was not told yet: choose among the new ones.
            self._probes = np.asarray(self.session.probe_points(self.count_box.value()), dtype=np.intp)
            self._selected, self._auto_select = -1, True
        context = self._run_context()
        if context is None:
            self._results.clear()
            self._errors.clear()
            self._context = None
            self._refresh()
            return
        if context != self._context:
            self._results.clear()
            self._errors.clear()
            self._context = context
        tasks = []
        for _which, method, params in self._lanes():
            key = _key(method, params)
            if key not in self._results and key not in self._pending and key not in self._errors:
                tasks.append((key, method, params))
                self._pending.add(key)
        self._progress = (0, 0)
        self._refresh()
        if not tasks:
            return
        s = self.state
        try:
            store = self._frame_store()
            self._runner.start(store, s.reference_index, s.last_index,
                               np.asarray(seeds, dtype=np.float32)[self._probes], tasks,
                               background=None if type(s.sequence) is ImageSequence else False)
        except (OSError, ValueError, IndexError, TypeError, cv2.error) as exc:
            for key, _method, _params in tasks:
                self._on_task_failed(self._runner.token, key, str(exc))

    def _on_progress(self, token: int, done: int, total: int) -> None:
        if token == self._runner.token:
            self._progress = (done, total)
            self._update_progress()

    def _on_task_done(self, token: int, key, result, seconds: float, decoding: float) -> None:
        if token != self._runner.token or self._closed:
            return
        self._results[key] = (result, seconds, decoding)
        self._pending.discard(key)
        keep = {_key(method, params) for _w, method, params in self._lanes()}
        for old in [k for k in self._results if k not in keep][:-KEPT_RESULTS]:
            del self._results[old]  # the oldest tries (a dict keeps insertion order)
        self._refresh()

    def _on_task_failed(self, token: int, key, message: str) -> None:
        if token != self._runner.token or self._closed:
            return
        self._pending.discard(key)
        self._errors[key] = message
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

    def result(self, which: str = SETUP_B):
        """The probes' :class:`~app.core.result.TrackerResult` with setup ``"a"`` or ``"b"``,
        or None while it is not computed (for the frames, range and seed points the session
        has now)."""
        entry = self._entry(*self.setup(which))
        return None if entry is None else entry[0]

    # ============================================================== the views
    def _refresh(self) -> None:
        self._update_scores()
        self._update_grid()
        self._update_inspector()
        self._update_state()
        self.canvas.update()

    def _update_scores(self) -> None:
        seeds = self._seeds()
        same = self.same_setups()
        entries = {}
        for which in SETUPS:
            card = self.score_cards[which]
            method, params = self.setup(which)
            name = _label_of(method)
            if seeds is None or not self._probes.size:
                card.show_message(name, "No probes yet.")
                continue
            if which == SETUP_B and same:
                card.show_message(name, "The same settings as A. Change something in B, or "
                                        "choose another algorithm, to compare.")
                continue
            error = self._error(method, params)
            entry = self._entry(method, params)
            if error:
                card.show_message(name, f"These settings cannot be tracked: {error}", error=True)
            elif entry is None:
                card.show_message(name, "Paused." if self._paused else "Tracking the probes…")
            else:
                result, seconds, decoding = entry
                entries[which] = entry
                estimate = probe.estimate_full_run(seconds, decoding, result.n_points, len(seeds),
                                                   method, self.state.tracking_workers)
                fb = probe.summarize(result).fb_median
                metrics = " · ".join([
                    "median FB error " + ("—" if not np.isfinite(fb) else probe._px(fb)),
                    f"probes {seconds:.1f} s" if seconds >= 0.05 else "probes < 0.1 s",
                    f"all {len(seeds)} points {_duration(estimate)}"])
                card.show_summary(name, probe.summarize(result, seconds), metrics)
        self._update_verdict(entries, same)

    def _update_verdict(self, entries: dict, same: bool) -> None:
        seeds = self._seeds()
        text = ""
        if seeds is None or not self._probes.size:
            text = ""
        elif same:
            text = ("A and B are the same settings. Change B on the left (or pick another "
                    "algorithm there) and its probes are tracked right away, next to A's.")
        elif len(entries) == 2:
            (ra, sa, da), (rb, sb, db) = entries[SETUP_A], entries[SETUP_B]
            text = html.escape(probe.compare(ra, rb, max(0.0, sa - da), max(0.0, sb - db)))
            text = re.sub(r"\b([AB])\b", lambda m: (f'<b style="color:{SETUP_HEX[m.group(1).lower()]}">'
                                                  f'{m.group(1)}</b>'), text)
        self.verdict_label.setText(text)
        self.verdict_label.setVisible(bool(text))
        notes = []
        recovering = [NAMES[w] for w, method, params in self._lanes() if params.get("recover")]
        if recovering and seeds is not None and len(self._probes) < len(seeds):
            # Recovery starts from a point's tracked neighbours, and here only the probes are
            # tracked: a full run has every point to start from.
            who = " and ".join(recovering)
            verb = "recovers" if len(recovering) == 1 else "recover"
            notes.append(f"{who} {verb} lost points: a full run usually recovers more than the "
                         "probes show, since there every point has all its neighbours to be "
                         "found from.")
        self.footnote.setText(" ".join(notes))
        self.footnote.setVisible(bool(notes))

    def _order(self, results) -> list:
        """The probe rows in the order the map shows them."""
        rows = np.arange(len(self._probes))
        mode = self.order_box.currentData()
        usable = [r for r in results if r is not None]
        if mode == "seed" or not usable:
            return rows.tolist()
        never = np.iinfo(np.int64).max
        codes = np.array([probe.outcomes(r) for r in usable], dtype=np.int64)
        lost = np.array([np.where(r.lost_at() >= 0, r.lost_at(), never) for r in usable])
        worst = codes.max(axis=0)
        first_loss = lost.min(axis=0)
        differ = ((codes != codes[0]).any(axis=0) | (lost != lost[0]).any(axis=0)
                  if len(usable) > 1 else np.zeros(len(rows), dtype=bool))
        if mode == "differences":
            order = np.lexsort((rows, first_loss, -worst, ~differ))
        else:
            order = np.lexsort((rows, first_loss, -worst))
        return order.tolist()

    def _lane_results(self) -> list:
        """``(which, method, params, result or None)`` of the shown setups."""
        lanes = []
        for which, method, params in self._lanes():
            entry = self._entry(method, params)
            lanes.append((which, method, params, None if entry is None else entry[0]))
        return lanes

    def _update_grid(self) -> None:
        s = self.state
        if self._seeds() is None:
            self.grid.set_hint(NO_SEEDS_HINT)
            return
        if not self._probes.size:
            self.grid.set_hint("No probes.")
            return
        lanes = self._lane_results()
        order = self._order([result for *_rest, result in lanes])
        if self._auto_select or not 0 <= self._selected < len(self._probes):
            self._selected = order[0] if order else -1
        self.grid.set_data(
            s.reference_index, s.n_cut, [f"#{int(seed)}" for seed in self._probes],
            [(NAMES[which], SETUP_COLORS[which],
              None if result is None or result.n_frames != s.n_cut else probe.frame_states(result))
             for which, _m, _p, result in lanes],
            order)
        self.grid.set_selected(self._selected)
        self.grid.set_current(s.current_index)

    def _describe_cell(self, row: int, frame: int) -> str:
        """The map's tooltip: what each setup has for probe ``row`` on ``frame``."""
        if not 0 <= row < len(self._probes):
            return ""
        lines = [f"Probe #{int(self._probes[row])} · frame {frame}"]
        for which, _method, _params, result in self._lane_results():
            if result is None:
                lines.append(f"{NAMES[which]}: being tracked…")
                continue
            cut = frame - result.reference_index
            if not 0 <= cut < result.n_frames:
                continue
            state = probe.frame_states(result)[cut, row]
            text = STATE_WORDS[int(state)]
            if state == probe.LOST_HERE:
                reason = int(result.loss_reason_fw[row])
                text += f": {LOSS_REASONS.get(reason, LOSS_REASONS[1]) if reason != TRACKED else LOSS_REASONS[1]}"
            lines.append(f"{NAMES[which]}: {text}")
        return "\n".join(lines)

    def _sentence(self, which: str, method: str, params: dict, result, row: int, label: str) -> str:
        chip = f'<b style="color:{SETUP_HEX[which]}">{label}</b>'
        if result is None:
            error = self._error(method, params)
            body = html.escape(f"These settings cannot be tracked: {error}" if error
                               else ("Paused." if self._paused else "Being tracked…"))
            return f"{chip}&nbsp; <span style='color:#6b727a'>{body}</span>"
        text = probe.explain(result, row, params)
        backward = probe.backward_note(result, row)
        body = html.escape(text + (f" {backward}" if backward else ""))
        body = re.sub(r"frame (\d+)", r'<a href="frame:\1">frame \1</a>', body)
        return f"{chip}&nbsp; {body}"

    def _on_link(self, link: str) -> None:
        if link.startswith("frame:"):
            self.frameRequested.emit(int(link.split(":", 1)[1]))

    def _update_inspector(self) -> None:
        """The selected probe on the shown frame: patches, sentences, quality curves."""
        s = self.state
        self.chart.set_current(s.current_index)
        row = self._selected
        if self._seeds() is None or not 0 <= row < len(self._probes):
            self.probe_title.setText("No probe selected")
            self.probe_where.setText("")
            for label in self.sentences.values():
                label.setText("")
            self.patches.set_message(NO_SEEDS_HINT if self._seeds() is None else "")
            self.chart.set_hint("")
            return
        seed = int(self._probes[row])
        x, y = (float(v) for v in np.asarray(self._seeds())[seed])
        self.probe_title.setText(f"Probe #{seed}")
        self.probe_where.setText(f"  seed point at ({x:.1f}, {y:.1f})")
        lanes = self._lane_results()
        same = len(lanes) == 1
        for which in SETUPS:
            self.sentences[which].setVisible(not (same and which == SETUP_B))
        for which, method, params, result in lanes:
            label = "A = B" if same else NAMES[which]
            self.sentences[which].setText(self._sentence(which, method, params, result, row, label))
        results = [(which, result) for which, _m, _p, result in lanes if result is not None]
        if not results:
            self.patches.set_message(self._error(*self.setup(SETUP_A)) or
                                     ("Paused." if self._paused else "Tracking the probes…"))
            self.chart.set_hint("")
            return
        self._update_chart(lanes, row)
        if not s.current_in_range:
            self.patches.set_message("Go to a frame of the tracked range to see the probe there.")
            return
        cut = s.global_to_cut(s.current_index)
        first = results[0][1]
        half = probe.patch_half(max(r.win_size for _w, r in results))
        start = first.coords_fw[0, row].astype(np.float64)
        try:
            # Only the neighbourhood of the point is converted to gray, not the whole frames.
            reference, origin = probe.gray_around(s.frames, s.reference_index, start,
                                                  probe.patch_reach(half))
            panels, reference_patch = [], None
            for which, _method, _params, result in lanes:
                title = f"{'A = B' if same else NAMES[which]} · frame {s.current_index}"
                if result is None:
                    panels.append((title, SETUP_COLORS[which], None, None, "being tracked…", MUTED, 0))
                    continue
                valid = bool(result.status_fw[cut, row])
                shape = None if result.shape_fw is None or not valid else result.shape_fw[cut, row]
                now = result.coords_fw[cut, row].astype(np.float64)
                current, offset = probe.gray_around(s.frames, s.current_index, now,
                                                    probe.patch_reach(half, shape))
                images = probe.patches(reference, current, start - origin, now - offset, shape, half)
                reference_patch = images[0]  # the same for every setup: the seed's window
                if not valid:
                    caption, color = "no position: shown where it was last found", LOST_COLOR
                elif result.recovered_fw[cut, row]:
                    caption, color = "found again on this frame", RECOVERED_COLOR
                else:
                    caption, color = "tracked on this frame", TRACKED_COLOR
                if valid and (shape is None or not np.isfinite(shape).all()):
                    caption += " (only the shift is undone)"
                panels.append((title, SETUP_COLORS[which], images[1], images[2], caption, color,
                               result.win_size))
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            self.patches.set_message(str(exc))
            return
        self.patches.set_patches(reference_patch, f"Reference ({s.reference_index})", panels, half)

    def _update_chart(self, lanes, row: int) -> None:
        def quality(result):
            return np.where(result.status_fw[:, row] == 1, result.err_fw[:, row], np.nan).astype(np.float64)

        def distance(result):
            both = (result.status_fw[:, row] == 1) & (result.status_bw[:, row] == 1)
            both[-1] = False  # the backward pass starts there: no information
            gap = np.linalg.norm(result.coords_fw[:, row] - result.coords_bw[:, row], axis=1)
            return np.where(both, gap, np.nan).astype(np.float64)

        def measure(result, params):
            """What the algorithm's per-frame quality is, and the limit it accepts."""
            if result.error_kind == "min_eigenvalue":
                return "Min eigenvalue", None
            if result.tracking_method in ("lk_affine", "dic"):
                needed = probe.score_limit(params)
                return "1 − correlation", None if needed is None else 1.0 - needed
            return "Match error", None

        usable = [(which, params, result) for which, _m, params, result in lanes if result is not None]
        same = len(lanes) == 1
        # Qualities share a lane only where they measure the same thing with the same limit;
        # otherwise every setup gets its own lane (an LK error and a correlation have no
        # common scale).
        groups = {}
        distance_series, markers = [], []
        for which, params, result in usable:
            name = "A = B" if same else NAMES[which]
            color = SETUP_COLORS[which]
            groups.setdefault(measure(result, params), []).append((quality(result), color, name))
            distance_series.append((distance(result), color, name))
            markers.append((color, int(result.lost_at()[row]), result.recovered_fw[:, row]))
        quality_lanes = []
        for (title, limit), series in groups.items():
            if len(groups) > 1:
                title = f"{series[0][2]}: {title}"
            quality_lanes.append((title, series, limit))
        self.chart.set_series(usable[0][2].reference_index,
                              quality_lanes + [("FB distance (px)", distance_series, None)],
                              markers)

    def _update_progress(self) -> None:
        busy = self.busy() and not self._paused
        self.progress_bar.setVisible(busy)
        done, total = self._progress
        if busy:
            if total:
                self.progress_bar.setRange(0, total)
                self.progress_bar.setValue(done)
            else:
                self.progress_bar.setRange(0, 0)  # busy until the first frame reports

    def _update_state(self) -> None:
        """Texts and enabled states that depend on the setups and on the session."""
        has_seeds = self._seeds() is not None
        busy = self.busy()
        in_use = {which: self.in_use(which) for which in SETUPS}
        for which, card in self.cards.items():
            card.set_in_use(in_use[which])
        self.run_btn.setEnabled(has_seeds)
        users = [NAMES[w] for w in SETUPS if in_use[w]]
        if len(users) == 2:
            self.run_btn.setText("Run tracking with A = B")
        elif users:
            self.run_btn.setText(f"Run tracking with {users[0]}")
        else:
            self.run_btn.setText("Run tracking")
        self.run_btn.setToolTip(
            "Track all points with the settings in use"
            + ("" if users else " (neither A nor B: click Use on one of them first)"))
        for widget in (self.count_box, self.choose_btn, self.pick_btn, self.order_box):
            widget.setEnabled(has_seeds)
        for card in self.cards.values():
            card.size_btn.setEnabled(has_seeds and not self._paused and self._probes_fit())
        self.remove_btn.setEnabled(len(self._probes) > 1 and self._selected >= 0)
        self.prev_btn.setEnabled(len(self._probes) > 1)
        self.next_btn.setEnabled(len(self._probes) > 1)
        if not has_seeds:
            status, tone = "No seed points", ""
        elif self._paused:
            status, tone = "Paused while the tracking runs", "paused"
        elif busy:
            status, tone = "Tracking the probes…", "busy"
        else:
            status, tone = "Up to date", ""
        self.status_label.setText(status)
        if self.status_label.property("tone") != tone:
            self.status_label.setProperty("tone", tone)
            _restyle(self.status_label)
        self._update_progress()

    # ---- the probes on the image ------------------------------------------------
    def _shown_markers(self) -> list:
        """``(row, which or None, x, y, valid, recovered)`` of every mark drawn on the shown
        frame: one per probe and shown setup, or the seed positions on the reference frame
        before anything is tracked."""
        s = self.state
        if not self._probes_fit() or not s.current_in_range:
            return []
        cut = s.global_to_cut(s.current_index)
        markers = []
        for which, _method, _params, result in self._lane_results():
            if result is None or result.n_frames != s.n_cut:
                continue
            for row in range(len(self._probes)):
                x, y = result.coords_fw[cut, row]
                markers.append((row, which, float(x), float(y), bool(result.status_fw[cut, row]),
                                bool(result.recovered_fw[cut, row])))
        if not markers and s.on_reference_frame:
            seeds = np.asarray(self._seeds())
            markers = [(row, None, float(seeds[seed][0]), float(seeds[seed][1]), True, False)
                       for row, seed in enumerate(self._probes)]
        return markers

    def _paint_probes(self, painter: QPainter, canvas) -> None:
        """Canvas overlay: every probe as a circle (A) and a smaller square (B), colored by what
        each setup has on the shown frame (green tracked, amber found again). Where a setup has
        no position, a small red cross marks where it was last found. A thin line joins the two
        marks of a probe where the setups put it in different places. The selected probe is
        larger and numbered."""
        markers = self._shown_markers()
        if not markers:
            return
        radius = self.state.display_params["marker_size"] + 4
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        by_row = {}
        for marker in markers:
            by_row.setdefault(marker[0], []).append(marker)
        halo = QColor(255, 255, 255, 220)
        for row, marks in by_row.items():
            valid = [m for m in marks if m[4]]
            if len(valid) == 2:
                a = canvas.image_to_screen(valid[0][2], valid[0][3])
                b = canvas.image_to_screen(valid[1][2], valid[1][3])
                if (a.x() - b.x()) ** 2 + (a.y() - b.y()) ** 2 > 9:
                    painter.setPen(QPen(halo, 3))
                    painter.drawLine(a, b)
                    painter.setPen(QPen(QColor(43, 47, 51, 200), 1))
                    painter.drawLine(a, b)
        painter.setFont(_small_font(canvas, 11, bold=True))
        for row, which, x, y, valid, recovered in markers:
            centre = canvas.image_to_screen(x, y)
            selected = row == self._selected
            size = radius + (3 if selected else 0)
            if not valid:
                arm = 0.45 * size
                for pen in (QPen(halo, 3.5), QPen(LOST_COLOR, 1.8 if selected else 1.4)):
                    painter.setPen(pen)
                    painter.drawLine(QPointF(centre.x() - arm, centre.y() - arm), QPointF(centre.x() + arm, centre.y() + arm))
                    painter.drawLine(QPointF(centre.x() - arm, centre.y() + arm), QPointF(centre.x() + arm, centre.y() - arm))
            else:
                color = RECOVERED_COLOR if recovered else TRACKED_COLOR
                for pen in (QPen(halo, 3.5 if selected else 3), QPen(color, 2 if selected else 1.5)):
                    painter.setPen(pen)
                    if which == SETUP_B:
                        half = 0.55 * size
                        painter.drawRect(QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half))
                    else:
                        painter.drawEllipse(centre, size, size)
            if selected and which != SETUP_B:
                label = f"#{int(self._probes[row])}"
                where = QPointF(centre.x() + size + 4, centre.y() - size)
                painter.setPen(QColor(255, 255, 255, 230))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    painter.drawText(QPointF(where.x() + dx, where.y() + dy), label)
                painter.setPen(INK)
                painter.drawText(where, label)

    # ================================================================ the session
    def sync(self, kinds) -> None:
        """The session changed (called by the MainWindow after it refreshed its own widgets)."""
        if self._closed or not self.state.has_sequence:
            return
        if PARAMS in kinds:
            for which in SETUPS:
                if self._was_applied.get(which) and not self.in_use(which):
                    # Changed elsewhere (the Tracker dialog, a script): a setup that simply was
                    # the settings in use follows them; one the user edited stays.
                    self.cards[which].form.set_values(self.state.tracking_method, self._applied_sets())
            self._update_differences()
        if SEEDS in kinds:
            # Other seed points: the probe indices mean nothing any more.
            self._choose_probes()
        elif kinds & {RANGE, NORMALIZATION}:
            self._schedule(now=True)  # other frames to track: _start_run notices the context
        elif PARAMS in kinds:
            if any(_key(m, p) not in self._results for _w, m, p in self._lanes()):
                self._schedule(now=True)
            else:
                self._refresh()
        elif FRAME in kinds:
            self.grid.set_current(self.state.current_index)
            self._update_inspector()
        self._update_state()

    def note_changing(self, kinds) -> None:
        """The session is about to change (the MainWindow's before-listener)."""
        if PARAMS in kinds and not self._closed:
            # Use applies one setup: the other keeps its settings rather than follow.
            self._was_applied = {which: not self._using and self.in_use(which) for which in SETUPS}

    def shutdown(self) -> None:
        """Give the canvas back and stop tracking probes."""
        if self._closed:
            return
        self._remember()
        if self._size_dialog is not None:
            self._size_dialog.close()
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
