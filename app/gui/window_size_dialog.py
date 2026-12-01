"""The Tracker Lab's window-size search: try sizes on the probes, recommend the smallest good one.

Opened from a setup card of the Tracker Lab (:class:`WindowSizeDialog`). It tracks the Lab's
probes with sizes between two limits on a background thread (:class:`SizeSearchRunner`, the
search itself is :func:`app.core.size_search.search`), draws survival and forward-backward error
over the size as the runs come in (:class:`SizeChart`), and says which size it recommends and
why. "Use" only puts the size into that setup; every run is handed to the Lab's cache, so the
setup shows its result at once. Nothing here changes the session.
"""
from __future__ import annotations

import html
import threading
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.core import probe, size_search, trackers

INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
GRID = QColor("#d6dade")
ACCENT = QColor("#2563eb")
GOOD = QColor("#3a9d5d")
REJECTED = QColor("#b3b9c0")
LIMIT = QColor("#d03b3b")


def _font(widget: QWidget, pixels: int, bold: bool = False) -> QFont:
    font = QFont(widget.font())
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font


class SizeSearchRunner(QObject):
    """Runs :func:`app.core.size_search.search` on the Lab's frames without blocking the GUI.
    Every :meth:`start` / :meth:`stop` takes a new token; signals of an older search are
    dropped by the receiver."""

    trialStarted = Signal(int, int, int, int)  # token, number, estimate, value
    progress = Signal(int, int, int)  # token, done, total (of the running trial)
    trialDone = Signal(int, int, object, float, float)  # token, value, result, seconds, decoding
    finished = Signal(int, object)  # token, SizeSearch (None: cancelled)
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.token = 0
        self._cancel: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, store, reference_index, last_index, points, method, params, low, high,
              survival_tolerance, error_tolerance, known, *, background: bool = True) -> int:
        self.stop()
        cancel = self._cancel = threading.Event()
        args = (self.token, cancel, store, reference_index, last_index,
                np.array(points, dtype=np.float32), method, dict(params), int(low), int(high),
                float(survival_tolerance), float(error_tolerance), dict(known))
        if background:
            self._thread = threading.Thread(target=self._run, args=args, daemon=True,
                                            name="ecm-size-search")
            self._thread.start()
        else:
            self._run(*args)
        return self.token

    def stop(self) -> None:
        self.token += 1
        if self._cancel is not None:
            self._cancel.set()
        self._cancel = self._thread = None

    def wait(self, timeout: float = 60.0) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, token, cancel, store, reference_index, last_index, points, method, params,
             low, high, survival_tolerance, error_tolerance, known) -> None:
        name = size_search.size_param(method).name
        try:
            def evaluate(value):
                if cancel.is_set():
                    return None

                def report(done, total):
                    if cancel.is_set():
                        return True
                    self.progress.emit(token, done, total)
                    return False

                decoding = store.decode_seconds
                start = time.perf_counter()
                result = probe.run_probe(store, reference_index, last_index, points, method,
                                         dict(params, **{name: value}), report)
                if result is None or cancel.is_set():
                    return None
                seconds = time.perf_counter() - start
                decoded = store.decode_seconds - decoding
                self.trialDone.emit(token, int(value), result, seconds, decoded)
                return result, max(0.0, seconds - decoded)

            def started(number, estimate, value):
                if not cancel.is_set():
                    self.trialStarted.emit(token, number, estimate, value)

            try:
                found = size_search.search(evaluate, method, params, low, high,
                                           survival_tolerance=survival_tolerance,
                                           error_tolerance=error_tolerance, known=known,
                                           started=started)
            except Exception as exc:  # the tracker refused a size, or anything else: say so
                if not cancel.is_set():
                    self.failed.emit(token, str(exc) or type(exc).__name__)
                return
            if not cancel.is_set():
                self.finished.emit(token, found)
        except RuntimeError:
            pass  # the dialog was deleted while the search ran


class SizeChart(QWidget):
    """Survival (share of probe positions kept) and median forward-backward error over the
    window size, one dot per size tried: green where acceptable, gray where not; the gray line
    is the trend the sizes are judged by (see :func:`app.core.size_search.decide`), the dotted
    lines are the acceptance limits. The accent line is the chosen size, the dashed gray line
    the setup's current one, a dashed accent line the size being tried. A click on a dot
    chooses that size (``valueChosen``)."""

    valueChosen = Signal(int)
    LABEL_W = 112
    RIGHT_PAD = 16
    TOP = 22
    AXIS_H = 18
    GAP = 14

    def __init__(self):
        super().__init__()
        self._search: Optional[size_search.SizeSearch] = None
        self._low, self._high = 1, 2
        self._current: Optional[int] = None
        self._chosen: Optional[int] = None
        self._pending: Optional[int] = None
        self._hint = ""
        self.setMinimumSize(520, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_data(self, search, low: int, high: int, current, chosen, pending=None) -> None:
        self._search, self._low, self._high = search, int(low), max(int(high), int(low) + 1)
        self._current, self._chosen, self._pending = current, chosen, pending
        self._hint = ""
        self.update()

    def set_hint(self, text: str) -> None:
        self._search, self._hint = None, text
        self.update()

    def _lanes(self):
        height = (self.height() - self.TOP - self.AXIS_H - self.GAP) / 2.0
        width = max(1.0, self.width() - self.LABEL_W - self.RIGHT_PAD)
        return [QRectF(self.LABEL_W, self.TOP + i * (height + self.GAP), width, max(1.0, height))
                for i in range(2)]

    def _x(self, value: float, rect: QRectF) -> float:
        return rect.left() + (value - self._low) / (self._high - self._low) * rect.width()

    def _trial_at(self, pos) -> Optional[size_search.SizeTrial]:
        if self._search is None:
            return None
        rect = self._lanes()[0]
        best, distance = None, 14.0
        for trial in self._search.trials:
            gap = abs(self._x(trial.value, rect) - pos.x())
            if gap <= distance:
                best, distance = trial, gap
        return best

    def mousePressEvent(self, event) -> None:
        trial = self._trial_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and trial is not None:
            self.valueChosen.emit(trial.value)

    def mouseMoveEvent(self, event) -> None:
        trial = self._trial_at(event.position())
        if trial is None:
            QToolTip.hideText()
            return
        error = "—" if not np.isfinite(trial.error) else f"{trial.error:.3g} px"
        verdict = "acceptable" if trial.acceptable else "not acceptable"
        QToolTip.showText(event.globalPosition().toPoint(),
                          f"{self._search.label} {trial.value} ({trial.window} px window): {verdict}\n"
                          f"probe positions kept: {trial.survival:.1%}\n"
                          f"reach the last frame: {trial.reach_last} of {trial.n_points}\n"
                          f"median FB error: {error}\n"
                          f"probes tracked in {trial.seconds:.1f} s\n"
                          "Click to choose this size.", self)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        search = self._search
        if search is None:
            painter.setPen(MUTED)
            painter.setFont(_font(self, 12))
            painter.drawText(QRectF(self.rect()).adjusted(16, 8, -16, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._hint)
            return
        trials = search.trials
        survival_rect, error_rect = self._lanes()
        values = np.array([t.value for t in trials], dtype=np.float64)
        survival = np.array([t.survival for t in trials])
        errors = np.array([t.error for t in trials])
        s_low = max(0.0, min(float(survival.min()), search.survival_limit) - 0.03)
        s_low = float(np.floor(s_low * 20) / 20)
        finite = errors[np.isfinite(errors)]
        e_top = max([float(finite.max())] if finite.size else [1.0]
                    + ([search.error_limit] if np.isfinite(search.error_limit) else [])) * 1.15
        e_top = max(e_top, 1e-6)

        def y_survival(value):
            return survival_rect.bottom() - (value - s_low) / max(1e-9, 1.0 - s_low) * survival_rect.height()

        def y_error(value):
            return error_rect.bottom() - min(value / e_top, 1.0) * error_rect.height()

        self._paint_legend(painter)
        for rect, title, scale, limit, y_of in (
                (survival_rect, "Positions kept", f"{s_low:.0%} – 100 %",
                 search.survival_limit, y_survival),
                (error_rect, "Median FB error", f"0 – {e_top:.2g} px", search.error_limit, y_error)):
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(rect.right(), rect.bottom() + 0.5))
            painter.drawLine(QPointF(rect.left() - 0.5, rect.top()), QPointF(rect.left() - 0.5, rect.bottom()))
            painter.setFont(_font(self, 12))
            painter.setPen(INK)
            painter.drawText(QRectF(4, rect.top(), self.LABEL_W - 10, 16),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            painter.setFont(_font(self, 10))
            painter.setPen(MUTED)
            painter.drawText(QRectF(4, rect.top() + 16, self.LABEL_W - 10, 14),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, scale)
            if np.isfinite(limit):
                y = y_of(limit)
                painter.setPen(QPen(LIMIT, 1, Qt.PenStyle.DotLine))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        # Markers across both lanes: the setup's size now, the size being tried, the chosen one.
        top, bottom = survival_rect.top(), error_rect.bottom()
        painter.setFont(_font(self, 10, bold=True))
        for value, pen, label, y in (
                (self._current, QPen(MUTED, 1, Qt.PenStyle.DashLine), "now", error_rect.top()),
                (self._pending, QPen(ACCENT, 1, Qt.PenStyle.DashLine), "trying…", error_rect.top() + 14),
                (self._chosen, QPen(ACCENT, 1.6), None, top - 16)):
            if value is None or not self._low <= value <= self._high:
                continue
            x = self._x(value, survival_rect)
            painter.setPen(pen)
            painter.drawLine(QPointF(x, top), QPointF(x, bottom))
            painter.setPen(pen.color())
            if label is None:  # the chosen size: centred over the chart
                text = f"{search.label.split(' (')[0]} {value}"
                painter.drawText(QRectF(x - 80, y, 160, 14), Qt.AlignmentFlag.AlignCenter, text)
            else:  # beside its line, inside the lower lane, so it never meets the chosen label
                painter.drawText(QRectF(x + 4, y, 80, 14),
                                 Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
        survival_trend = np.array([t.survival_trend for t in trials])
        error_trend = np.array([t.error_trend for t in trials])
        for rect, data, trend, y_of in ((survival_rect, survival, survival_trend, y_survival),
                                        (error_rect, errors, error_trend, y_error)):
            # The trend (what is judged) as a line, every size's own measurement as a dot.
            points = [QPointF(self._x(v, rect), y_of(d)) for v, d in zip(values, trend) if np.isfinite(d)]
            painter.setPen(QPen(QColor("#9aa1aa"), 1.6))
            if len(points) > 1:
                painter.drawPolyline(QPolygonF(points))
            for trial, value in zip(trials, data):
                if not np.isfinite(value):
                    continue
                centre = QPointF(self._x(trial.value, rect), y_of(value))
                if trial.acceptable:
                    painter.setPen(QPen(QColor("#ffffff"), 1.5))
                    painter.setBrush(GOOD)
                else:
                    painter.setPen(QPen(REJECTED, 1.6))
                    painter.setBrush(QColor("#ffffff"))
                radius = 5.0 if trial.value == self._chosen else 4.0
                painter.drawEllipse(centre, radius, radius)
                painter.setBrush(Qt.BrushStyle.NoBrush)
        # The axis: the limits and the sizes tried.
        painter.setFont(_font(self, 10))
        painter.setPen(MUTED)
        axis = QRectF(error_rect.left(), error_rect.bottom() + 2, error_rect.width(), self.AXIS_H - 2)
        shown = sorted({self._low, self._high} | {t.value for t in trials})
        last_x = -1e9
        for value in shown:
            x = self._x(value, error_rect)
            if x - last_x < 22 and value not in (self._low, self._high):
                continue
            painter.drawText(QRectF(x - 20, axis.top(), 40, axis.height()), Qt.AlignmentFlag.AlignCenter, str(value))
            last_x = x

    def _paint_legend(self, painter: QPainter) -> None:
        painter.setFont(_font(self, 10))
        metrics = painter.fontMetrics()
        x = float(self.width() - self.RIGHT_PAD)
        y = 9.0
        items = [("dot", GOOD, "acceptable"), ("ring", REJECTED, "not acceptable"),
                 ("line", QColor("#9aa1aa"), "trend"), ("dots", LIMIT, "acceptance limit")]
        widths = [18 + metrics.horizontalAdvance(text) + 12 for _k, _c, text in items]
        x -= sum(widths)
        for (kind, color, text), width in zip(items, widths):
            if kind == "dot":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(x + 6, y), 4, 4)
            elif kind == "ring":
                painter.setPen(QPen(color, 1.6))
                painter.setBrush(QColor("#ffffff"))
                painter.drawEllipse(QPointF(x + 6, y), 4, 4)
            else:
                style = Qt.PenStyle.SolidLine if kind == "line" else Qt.PenStyle.DotLine
                painter.setPen(QPen(color, 1.6 if kind == "line" else 1, style))
                painter.drawLine(QPointF(x, y), QPointF(x + 13, y))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(MUTED)
            painter.drawText(QPointF(x + 17, y + metrics.ascent() / 2.0 - 1), text)
            x += width


class WindowSizeDialog(QDialog):
    """Search the window size of one setup of the Tracker Lab (see the module docstring)."""

    def __init__(self, lab, which: str, *, background: bool = True):
        super().__init__(lab)
        self.lab = lab
        self.which = which
        self.background = background
        self.method, self.params = lab.setup(which)
        self.param = size_search.size_param(self.method)
        if self.param is None:
            raise ValueError(f"{trackers.get(self.method).label} has no window size to search")
        self.current = int(self.params[self.param.name])
        self.search: Optional[size_search.SizeSearch] = None
        self.chosen: Optional[int] = None
        self._results = {}  # value -> (result, seconds without decoding)
        self._pending_value: Optional[int] = None
        self._user_chose = False
        self._context = lab.run_context()
        name = lab.setup_name(which)
        self.setWindowTitle("Find the best window size")
        self.setModal(True)
        self.setWindowModality(Qt.WindowModality.WindowModal)

        algorithm = trackers.get(self.method)
        title = QLabel(f"Window size for setup {name} · {algorithm.label or algorithm.id}")
        title.setObjectName("sectionTitle")
        intro = QLabel(
            "Tracks the probes with sizes between the limits and recommends the smallest "
            "window that is close to the best sizes on both counts: as many probe positions "
            "kept, and as precise (forward–backward error). Smaller windows resolve local "
            "deformation better and are faster; larger ones hold on to weak texture.")
        intro.setObjectName("labMuted")
        intro.setWordWrap(True)

        low, high = size_search.default_range(self.param, self.current)
        self.low_box, self.high_box = QSpinBox(), QSpinBox()
        for box, value in ((self.low_box, low), (self.high_box, high)):
            box.setRange(int(self.param.low), int(self.param.high))
            box.setSingleStep(int(self.param.step or 1))
            box.setValue(value)
            box.setKeyboardTracking(False)
        self.low_box.setToolTip("The smallest size to try")
        self.high_box.setToolTip("The largest size to try")
        limits = QHBoxLayout()
        limits.addWidget(QLabel(f"{self.param.label or self.param.name} from"))
        limits.addWidget(self.low_box)
        limits.addWidget(QLabel("to"))
        limits.addWidget(self.high_box)
        limits.addStretch(1)

        self.survival_box = QDoubleSpinBox()
        self.survival_box.setRange(0.0, 50.0)
        self.survival_box.setDecimals(1)
        self.survival_box.setSuffix(" %")
        self.survival_box.setValue(100 * size_search.DEFAULT_SURVIVAL_TOLERANCE)
        self.survival_box.setToolTip("How many fewer probe positions than the best size an "
                                     "acceptable size may keep (at least one probe's worth)")
        self.error_box = QDoubleSpinBox()
        self.error_box.setRange(0.0, 100.0)
        self.error_box.setDecimals(0)
        self.error_box.setSuffix(" %")
        self.error_box.setValue(100 * size_search.DEFAULT_ERROR_TOLERANCE)
        self.error_box.setToolTip("How much larger than the best its median forward–backward "
                                  "error may be")
        criteria = QHBoxLayout()
        criteria.addWidget(QLabel("Accept up to"))
        criteria.addWidget(self.survival_box)
        criteria.addWidget(QLabel("fewer probe positions and"))
        criteria.addWidget(self.error_box)
        criteria.addWidget(QLabel("more FB error than the best sizes"))
        criteria.addStretch(1)
        for box in (self.survival_box, self.error_box):
            box.valueChanged.connect(self._criteria_changed)

        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.clicked.connect(self._start_or_stop)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("labProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.status_label = QLabel()
        self.status_label.setObjectName("labMuted")
        run_row = QHBoxLayout()
        run_row.addWidget(self.start_btn)
        run_row.addWidget(self.progress_bar, stretch=1)
        run_row.addWidget(self.status_label, stretch=2)

        self.chart = SizeChart()
        self.chart.valueChosen.connect(self._choose)
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setTextFormat(Qt.TextFormat.RichText)
        self.result_label.setObjectName("labVerdict")
        self.use_btn = QPushButton()
        self.use_btn.setObjectName("primaryButton")
        self.use_btn.clicked.connect(self._use)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        for button in (self.start_btn, self.use_btn, self.close_btn):
            button.setAutoDefault(False)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(self.use_btn)
        footer.addWidget(self.close_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(intro)
        layout.addLayout(limits)
        layout.addLayout(criteria)
        layout.addLayout(run_row)
        layout.addWidget(self.chart, stretch=1)
        layout.addWidget(self.result_label)
        layout.addLayout(footer)
        self.resize(820, 640)

        self.runner = SizeSearchRunner(self)
        self.runner.trialStarted.connect(self._on_trial_started)
        self.runner.progress.connect(self._on_progress)
        self.runner.trialDone.connect(self._on_trial_done)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.low_box.valueChanged.connect(self._limits_changed)
        self.high_box.valueChanged.connect(self._limits_changed)
        self._finished = False
        self._error = ""
        self._update()

    # ---- the search
    def limits(self) -> tuple:
        return self.low_box.value(), self.high_box.value()

    def tolerances(self) -> tuple:
        return self.survival_box.value() / 100.0, self.error_box.value() / 100.0

    def running(self) -> bool:
        return self.runner.running or self._pending_value is not None

    def start(self) -> None:
        """Search between the limits (runs already made are reused)."""
        low, high = self.limits()
        try:
            size_search.check_limits(self.param, low, high)
        except size_search.SizeSearchError as exc:
            self._error = str(exc)
            self._update()
            return
        if self.lab.run_context() != self._context or self.lab.probe_positions() is None:
            self._error = "The probes or the frames changed: close this window and open it again."
            self._update()
            return
        self._error = ""
        self._finished = False
        known = self.lab.known_runs(self.method, self.params, self.param.name,
                                    size_search.allowed_values(self.param, low, high))
        known.update({v: r for v, r in self._results.items() if low <= v <= high})
        self._results.update(known)  # runs the Lab made count as this search's runs
        s = self.lab.state
        survival, error = self.tolerances()
        self.progress_bar.setRange(0, 0)
        self._pending_value = -1
        self._update()
        self.runner.start(self.lab.frame_store(), s.reference_index, s.last_index,
                          self.lab.probe_positions(), self.method, self.params, low, high,
                          survival, error, known,
                          background=self.background and self.lab.tracks_in_background())

    def stop(self) -> None:
        self.runner.stop()
        self._pending_value = None
        self._update()

    def wait(self, timeout: float = 60.0) -> None:
        self.runner.wait(timeout)

    def _start_or_stop(self) -> None:
        if self.running():
            self.stop()
        else:
            self.start()

    def _on_trial_started(self, token, number, estimate, value) -> None:
        if token != self.runner.token:
            return
        self._pending_value = value
        self.status_label.setText(f"Trying {self.param.name} {value} (run {number + 1} of about {estimate})…")
        self._update(status=False)

    def _on_progress(self, token, done, total) -> None:
        if token == self.runner.token:
            self.progress_bar.setRange(0, max(1, total))
            self.progress_bar.setValue(done)

    def _on_trial_done(self, token, value, result, seconds, decoding) -> None:
        if token != self.runner.token:
            return
        self._results[value] = (result, max(0.0, seconds - decoding))
        self.lab.adopt_run(self.method, dict(self.params, **{self.param.name: value}),
                           result, seconds, decoding, context=self._context)
        self._summarize()
        self._update()

    def _on_finished(self, token, found) -> None:
        if token != self.runner.token:
            return
        self._pending_value = None
        if found is not None:
            self._finished = True
            self.search = found
            if not self._user_chose:
                self.chosen = found.best
        self._update()

    def _on_failed(self, token, message) -> None:
        if token != self.runner.token:
            return
        self._pending_value = None
        self._error = message
        self._update()

    def _summarize(self) -> None:
        """The sizes tried so far, judged with the current criteria."""
        low, high = self.limits()
        runs = {v: r for v, r in self._results.items() if low <= v <= high}
        if not runs:
            self.search = None
            return
        survival, error = self.tolerances()
        self.search = size_search.summarize(self.method, self.params, runs,
                                            survival_tolerance=survival, error_tolerance=error,
                                            low=low, high=high)
        if not self._user_chose or self.chosen not in runs:
            self.chosen = self.search.best
            self._user_chose = False

    def _criteria_changed(self, *_args) -> None:
        if self.running():
            return  # the search uses the criteria it started with; they apply when it ends
        self._summarize()
        self._update()

    def _limits_changed(self, *_args) -> None:
        if not self.running():
            self._finished = False
            self._summarize()
            self._update()

    def _choose(self, value: int) -> None:
        self.chosen = int(value)
        self._user_chose = self.search is None or value != self.search.best
        self._update()

    def _use(self) -> None:
        if self.chosen is not None:
            self.lab.set_setup_value(self.which, self.param.name, self.chosen)
            self.accept()

    # ---- the view
    def _update(self, status: bool = True) -> None:
        running = self.running()
        self.start_btn.setText("Stop" if running else ("Search again" if self.search else "Start"))
        for box in (self.low_box, self.high_box, self.survival_box, self.error_box):
            box.setEnabled(not running)
        self.progress_bar.setVisible(running)
        name = self.param.label.split(" (")[0] if self.param.label else self.param.name
        if self.chosen is not None and not running:
            self.use_btn.setText(f"Use {name} {self.chosen} in {self.lab.setup_name(self.which)}")
            self.use_btn.setVisible(True)
        else:
            self.use_btn.setVisible(False)
        if status:
            if self._error:
                self.status_label.setText(self._error)
            elif running:
                pass
            elif self._finished:
                self.status_label.setText(f"Done: {len(self.search.trials)} sizes tried.")
            elif self.search is not None:
                self.status_label.setText("Stopped: the recommendation covers the sizes tried so far.")
            else:
                self.status_label.setText("Each size tracks the probes once; about ten sizes are tried.")
        low, high = self.limits()
        if self.search is None:
            self.chart.set_hint("Start the search: every size tried appears here as it is tracked.")
            self.result_label.setVisible(False)
            return
        self.chart.set_data(self.search, low, high, self.current, self.chosen,
                            None if self._pending_value in (None, -1) else self._pending_value)
        text = html.escape(self.search.explanation)
        if running:
            text = "<b>So far:</b> " + text
        if self.chosen is not None and self.chosen != self.search.best:
            trial = self.search.trial(self.chosen)
            if trial is not None:
                text += (f"<br><b>Chosen instead:</b> {self.chosen}, which keeps "
                         f"{trial.survival:.0%} of the probe positions with a median FB error of "
                         f"{'—' if not np.isfinite(trial.error) else f'{trial.error:.3g} px'}"
                         f"{'' if trial.acceptable else ' (not acceptable by the criteria)'}.")
        for note in self.search.notes:
            text += f"<br><span style='color:#92400e'>{html.escape(note)}</span>"
        self.result_label.setText(text)
        self.result_label.setVisible(True)

    def done(self, result: int) -> None:
        self.runner.stop()
        super().done(result)

    def closeEvent(self, event) -> None:
        self.runner.stop()
        super().closeEvent(event)
