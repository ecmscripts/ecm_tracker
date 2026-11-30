import math
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.core import settings
from app.core.cleanup import (
    BAND_CAP,
    BAND_METRICS,
    COMPLETE_TRACK_FILTERS,
    COUNT_BANDS,
    BandFilter,
    Metrics,
    Thresholds,
    build_mask,
    thresholds_from_filters,
    thresholds_to_dict,
)
from app.core.quality import robust_cutoff

# Human-readable labels for each band filter.
BAND_LABELS = {
    "fw_failures": "Frames lost, forward",
    "bw_failures": "Frames lost, backward",
    "opencv_error": "Max photometric error",
    "mean_error": "Mean photometric error",
    "fb_mean": "FB mean error (px)",
    "fb_max": "FB max error (px)",
    "distance": "Max single step (px)",
    "min_eigenvalue": "Min LK eigenvalue (keep ≥)",
    "recovered": "Frames recovered",
}
BAND_TIPS = {
    "fw_failures": (
        "Frames of the tracked range the point is missing from in the forward pass\n"
        "(reference → last). A lost point stays lost, so this counts the frames from\n"
        "where it was lost to the end; with \"recover lost points\" it counts only the\n"
        "frames the point could not be found on. 0 = valid on every frame."
    ),
    "bw_failures": (
        "The same for the backward pass (last → reference), which starts where the\n"
        "forward pass ended. A point that is not valid on the last frame is not tracked\n"
        "back and counts every frame. 0 = valid on every frame."
    ),
    "recovered": (
        "Frames of the forward pass on which the point was found again after it had\n"
        "been lost (tracking with \"recover lost points\"). Such a position is matched\n"
        "against the point's own window like any other; 0 keeps only points that were\n"
        "never lost."
    ),
}
# The bands "Suggest" sets: the forward-backward errors are the primary quality signal.
SUGGESTED_BANDS = ("fb_mean", "fb_max")
FLOAT_DECIMALS = 6

# Chart colors: kept points take the first categorical hue, points a filter would remove the
# reserved "critical" status red (always paired with the row's "removes N" text).
KEPT_COLOR = QColor("#2a78d6")
REMOVED_COLOR = QColor("#d03b3b")
IDLE_COLOR = QColor("#c3c8cf")  # filter disabled: the distribution only
INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
GRID = QColor("#d6dade")


def _ceil(value: float, decimals: int = FLOAT_DECIMALS) -> float:
    """Round up at ``decimals`` so a threshold shown in a spin box still keeps ``value``."""
    scale = 10 ** decimals
    return math.ceil(float(value) * scale - 1e-9) / scale


def _axis_max(values: np.ndarray) -> float:
    """Histogram scale: the finite maximum, unless a few far outliers would squash everything
    else into the first bins; then the 99th percentile (outliers go to the overflow bar)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    top = float(finite.max())
    robust = float(np.percentile(finite, 99)) * 1.25
    axis = top if top <= robust else robust
    return axis if axis > 0 else (top if top > 0 else 1.0)


def _fmt(value: float) -> str:
    return f"{value:.4g}"


class MetricHistogram(QWidget):
    """Distribution of one metric over the active points, with a draggable threshold.

    Bars on the removed side of the threshold are red. Values beyond the axis (far outliers and
    points that never tracked, +inf) share an overflow bar at the right edge. Pressing or
    dragging in the plot emits ``thresholdPicked`` with the value under the mouse."""

    thresholdPicked = Signal(float)

    LABEL_H = 13  # bottom strip for the axis labels
    OVERFLOW_W = 10  # overflow bar width (plus a gap)

    def __init__(self, *, integer: bool, lower_bound: bool, axis_max: Optional[float] = None):
        super().__init__()
        self._integer = integer
        self._lower_bound = lower_bound  # keep >= threshold (eigenvalue) instead of <=
        self._fixed_axis = axis_max
        self._values = np.zeros(0)
        self._axis = axis_max or 1.0
        self._threshold = 0.0
        self._enabled = False
        self._keep_all = 0.0  # the value meaning "keep every finite point" (drag past the axis)
        self._dragging = False
        self.setMinimumSize(180, 46)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    # ---- data -----------------------------------------------------------
    def set_values(self, values: np.ndarray) -> None:
        self._values = np.asarray(values, dtype=float)
        self._axis = self._fixed_axis or _axis_max(self._values)
        finite = self._values[np.isfinite(self._values)]
        self._keep_all = float(finite.max()) if finite.size else 0.0
        self.update()

    def set_threshold(self, value: float, enabled: bool) -> None:
        self._threshold, self._enabled = float(value), bool(enabled)
        self.update()

    def axis_max(self) -> float:
        return self._axis

    def removed(self, values: np.ndarray) -> np.ndarray:
        """Which ``values`` this threshold would remove (the band's own rule)."""
        if self._lower_bound:
            return values < self._threshold
        return ~(values <= self._threshold)  # +inf / NaN are removed by an enabled upper band

    # ---- geometry -------------------------------------------------------
    def _overflow(self) -> np.ndarray:
        return self._values[~(self._values <= self._axis)]  # beyond the axis, inf and NaN too

    def _plot_rect(self) -> QRectF:
        right = self.OVERFLOW_W + 4 if self._overflow().size else 0
        return QRectF(1, 2, max(1.0, self.width() - 2 - right), self.height() - self.LABEL_H - 3)

    def _bins(self, width: float):
        if self._integer:
            top = int(math.ceil(self._axis))
            step = max(1, int(math.ceil((top + 1) / max(1.0, width / 4))))
            edges = np.arange(0, top + step + 1, step, dtype=float) - 0.5
        else:
            count = int(max(4, min(80, width // 5)))
            edges = np.linspace(0.0, self._axis, count + 1)
        inside = self._values[self._values <= self._axis]
        counts, edges = np.histogram(inside, bins=edges)
        return counts, edges

    def _x_of(self, value: float, rect: QRectF, lo: float, hi: float) -> float:
        return rect.left() + (value - lo) / (hi - lo) * rect.width() if hi > lo else rect.left()

    def _value_at(self, x: float) -> float:
        rect = self._plot_rect()
        if x > rect.right():  # in the overflow area: past the axis
            return self._axis if self._lower_bound else _ceil(self._keep_all)
        counts, edges = self._bins(rect.width())
        lo, hi = edges[0], edges[-1]
        value = lo + (max(rect.left(), x) - rect.left()) / rect.width() * (hi - lo)
        value = max(0.0, value)
        return float(round(value)) if self._integer else value

    # ---- input ----------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.thresholdPicked.emit(self._value_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self.thresholdPicked.emit(self._value_at(event.position().x()))
            return
        rect = self._plot_rect()
        x = event.position().x()
        if x > rect.right():
            overflow = self._overflow()
            never = int(np.isinf(overflow).sum() + np.isnan(overflow).sum())
            text = f"> {_fmt(self._axis)}: {overflow.size} points"
            if never:
                text += f" ({never} without a valid value)"
        else:
            counts, edges = self._bins(rect.width())
            i = int(np.clip(np.searchsorted(edges, self._value_at(x), side="right") - 1, 0, len(counts) - 1))
            if self._integer:
                lo, hi = int(math.ceil(edges[i])), int(math.floor(edges[i + 1]))
                span = f"{lo}" if lo == hi else f"{lo}–{hi}"
            else:
                span = f"{_fmt(edges[i])}–{_fmt(edges[i + 1])}"
            text = f"{span}: {int(counts[i])} points"
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False

    # ---- painting -------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        rect = self._plot_rect()
        counts, edges = self._bins(rect.width())
        overflow = self._overflow()
        tallest = max(int(counts.max()) if counts.size else 0, overflow.size, 1)
        lo, hi = edges[0], edges[-1]

        def bar_color(left_value, right_value):
            if not self._enabled:
                return IDLE_COLOR
            middle = (left_value + right_value) / 2
            gone = middle < self._threshold if self._lower_bound else middle > self._threshold
            return REMOVED_COLOR if gone else KEPT_COLOR

        def draw_bar(x0, x1, count, color):
            if count <= 0:
                return
            height = max(2.0, count / tallest * rect.height())  # a lone outlier stays visible
            gap = 1.0 if x1 - x0 >= 3 else 0.0
            painter.fillRect(QRectF(x0, rect.bottom() - height, max(1.0, x1 - x0 - gap), height), color)

        painter.setPen(Qt.PenStyle.NoPen)
        for i, count in enumerate(counts):
            x0 = self._x_of(edges[i], rect, lo, hi)
            x1 = self._x_of(edges[i + 1], rect, lo, hi)
            draw_bar(x0, x1, int(count), bar_color(edges[i], edges[i + 1]))
        if overflow.size:
            x0 = rect.right() + 4
            if not self._enabled:
                color = IDLE_COLOR
            else:
                color = REMOVED_COLOR if self.removed(overflow).any() else KEPT_COLOR
            draw_bar(x0, x0 + self.OVERFLOW_W, overflow.size, color)

        painter.setPen(QPen(GRID, 1))
        painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(self.width() - 1, rect.bottom() + 0.5))

        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(MUTED)
        label_rect = QRectF(rect.left(), rect.bottom() + 1, rect.width(), self.LABEL_H)
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "0")
        right_label = str(int(round(self._axis))) if self._integer else _fmt(self._axis)
        if overflow.size:
            right_label += "  +"
        painter.drawText(QRectF(0, label_rect.top(), self.width() - 1, self.LABEL_H),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right_label)

        if self._enabled:
            beyond = self._threshold > hi
            x = rect.right() + 2 if beyond else self._x_of(min(max(self._threshold, lo), hi), rect, lo, hi)
            painter.setPen(QPen(INK, 2))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(INK)
            painter.drawPolygon(QPolygonF([QPointF(x - 4, rect.top()), QPointF(x + 4, rect.top()),
                                           QPointF(x, rect.top() + 5)]))


class _BandRow(QObject):
    """One band filter's controls (laid out by the dialog's grid): enable checkbox, histogram
    with a draggable threshold, an exact-value box and the number of points this filter alone
    would remove.

    ``self._hi`` is the source of truth for the applied threshold: dragging in the histogram or
    editing the box sets it, the box shows it rounded to its decimals."""

    changed = Signal()

    def __init__(self, label: str, values: np.ndarray, *, integer: bool, lower_bound: bool,
                 axis_max: Optional[float] = None, parent=None):
        super().__init__(parent)
        self._integer = integer
        self._values = np.asarray(values, dtype=float)
        self.active_values = self._values  # the active points' values (what is plotted)
        self.enable = QCheckBox(label)
        self.histogram = MetricHistogram(integer=integer, lower_bound=lower_bound, axis_max=axis_max)
        self.histogram.set_values(self._values)
        if integer:
            self.value_box = QSpinBox()
            self.value_box.setRange(0, max(1, int(axis_max or BAND_CAP)))
        else:
            self.value_box = QDoubleSpinBox()
            self.value_box.setRange(0.0, BAND_CAP)
            self.value_box.setDecimals(FLOAT_DECIMALS)
            self.value_box.setSingleStep(0.1)
        self.value_box.setKeyboardTracking(False)  # commit on Enter / focus-out, not per keystroke
        self.value_box.setFixedWidth(118)
        self.removes_label = QLabel()
        self.removes_label.setMinimumWidth(92)
        self.removes_label.setToolTip("Points this filter alone would remove")
        self._hi = 0.0

        self.enable.toggled.connect(self._on_enable)
        self.histogram.thresholdPicked.connect(self._on_picked)
        self.value_box.valueChanged.connect(self._on_box)

    # ---- signal handlers ------------------------------------------------
    def _on_enable(self, checked: bool) -> None:
        self._refresh()
        self.changed.emit()

    def _on_picked(self, value: float) -> None:
        if not self.enable.isEnabled():
            return
        self._hi = value
        if not self.enable.isChecked():
            self.enable.setChecked(True)  # a click in the plot turns the filter on (emits changed)
            return
        self._refresh()
        self.changed.emit()

    def _on_box(self, value) -> None:
        self._hi = float(value)
        self._refresh(update_box=False)
        self.changed.emit()

    def _refresh(self, update_box: bool = True) -> None:
        on = self.enable.isChecked()
        if update_box:
            self.value_box.blockSignals(True)
            self.value_box.setValue(int(round(self._hi)) if self._integer else self._hi)
            self.value_box.blockSignals(False)
        self.value_box.setEnabled(on)
        self.histogram.set_threshold(self._hi, on)

    # ---- threshold state ------------------------------------------------
    def band(self) -> BandFilter:
        # cap: the plotted scale, kept so persisted settings stay readable by older versions.
        return BandFilter(self.enable.isChecked(), self._hi, self.histogram.axis_max())

    def set_band(self, band: BandFilter) -> None:
        self.enable.blockSignals(True)
        self.enable.setChecked(band.enabled)
        self.enable.blockSignals(False)
        self._hi = float(band.hi)
        self._refresh()

    def set_active(self, active: np.ndarray) -> None:
        self.active_values = self._values[active]
        self.histogram.set_values(self.active_values)

    def set_removed(self, count: Optional[int]) -> None:
        if count is None:
            self.removes_label.setText("")
        else:
            self.removes_label.setText(f"removes {count}")
            self.removes_label.setStyleSheet("color: #b42318;" if count else "color: #8a9099;")


class CleanupDialog(QDialog):
    """Threshold filters with a histogram per metric, a live green/red canvas preview, per-filter
    removal counts, suggested thresholds and apply/undo/reset/save-as-defaults actions.

    The dialog reports threshold state and emits action requests; the MainWindow owns the
    active mask and undo stack and performs the actual mutations (feeding back through
    :meth:`update_preview`).
    """

    thresholdsChanged = Signal()
    applyRequested = Signal()
    undoRequested = Signal()
    removeIncompleteRequested = Signal()

    def __init__(self, metrics: Metrics, defaults: Optional[Thresholds] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cleanup")
        self.setModal(False)
        self._metrics = metrics
        self._complete = build_mask(metrics, thresholds_from_filters(**COMPLETE_TRACK_FILTERS))

        applicable = {
            name: ((name not in {"opencv_error", "mean_error"} or metrics.error_kind == "photometric")
                   and (name != "min_eigenvalue" or (metrics.error_kind == "min_eigenvalue"
                                                     and metrics.min_eigenvalue is not None))
                   # Only a result with recovered entries has something to filter by them.
                   and (name != "recovered" or (metrics.recovered_count is not None
                                                and bool(metrics.recovered_count.any()))))
            for name in BAND_METRICS
        }
        # Data-driven baseline: every band disabled at "keep everything" (an upper band at the
        # finite maximum, rounded up so the spin box keeps it; the eigenvalue band at 0). The
        # Reset target, and the dialog's start when no defaults are saved.
        baseline = Thresholds()
        for name in BAND_METRICS:
            if name == "min_eigenvalue":
                hi = 0.0
            else:
                values = getattr(metrics, BAND_METRICS[name])
                if values is None:
                    values = np.zeros(metrics.n_points)
                finite = values[np.isfinite(values)]
                top = float(finite.max()) if finite.size else 0.0
                hi = float(int(top)) if name in COUNT_BANDS else _ceil(top)
            setattr(baseline, name, BandFilter(False, hi, BAND_CAP))
        if defaults is not None:
            merged = Thresholds(drop_left_image=defaults.drop_left_image, drop_left_roi=defaults.drop_left_roi)
            for name in BAND_METRICS:
                saved = getattr(defaults, name)
                setattr(merged, name, BandFilter(saved.enabled, saved.hi, saved.cap))
            self._defaults = merged
        else:
            self._defaults = baseline
        for name in BAND_METRICS:
            if not applicable[name]:
                getattr(self._defaults, name).enabled = False

        intro = QLabel("Each plot shows the active points. Drag in a plot or type a value to set "
                       "the filter's threshold; red bars and red points on the image would be "
                       "removed.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #5b6168;")

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self._rows = {}
        row_index = 0
        for name in BAND_METRICS:
            integer = name in COUNT_BANDS
            values = getattr(metrics, BAND_METRICS[name])
            if values is None:
                values = np.zeros(metrics.n_points)
            row = _BandRow(BAND_LABELS[name], values, integer=integer,
                           lower_bound=name == "min_eigenvalue",
                           axis_max=float(metrics.n_frames) if integer else None, parent=self)
            row.changed.connect(self.thresholdsChanged)
            if name in BAND_TIPS:
                row.enable.setToolTip(BAND_TIPS[name])
            setattr(self, name, row)
            self._rows[name] = row
            if not applicable[name]:
                # e.g. photometric errors of an eigenvalue-quality result: kept (disabled) for
                # thresholds(), never laid out.
                row.enable.setEnabled(False)
                continue
            grid.addWidget(row.enable, row_index, 0)
            grid.addWidget(row.histogram, row_index, 1)
            grid.addWidget(row.value_box, row_index, 2)
            grid.addWidget(row.removes_label, row_index, 3)
            row_index += 1

        self.drop_left_image = QCheckBox("Drop points that leave the image")
        self.drop_left_roi = QCheckBox("Drop points that leave the ROI")
        self._bool_labels = {}
        for box in (self.drop_left_image, self.drop_left_roi):
            box.toggled.connect(self.thresholdsChanged)
            label = QLabel()
            label.setMinimumWidth(92)
            self._bool_labels[box] = label
            grid.addWidget(box, row_index, 0, 1, 3)
            grid.addWidget(label, row_index, 3)
            row_index += 1

        filters_box = QGroupBox("Filters")
        box_layout = QVBoxLayout(filters_box)
        box_layout.addWidget(intro)
        box_layout.addLayout(grid)

        self.count_label = QLabel()
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.count_label.font()
        font.setBold(True)
        self.count_label.setFont(font)

        suggest_btn = QPushButton("Suggest")
        suggest_btn.setToolTip(
            "Turn on the FB error filters at a robust outlier cutoff of the active points:\n"
            "median + 3 × 1.4826 × MAD (median absolute deviation)."
        )
        reset_btn = QPushButton("Reset")
        reset_btn.setToolTip("Return to the saved defaults (or keep-everything thresholds)")
        self._save_btn = QPushButton("Save as defaults")
        self.incomplete_btn = QPushButton()
        self.incomplete_btn.setToolTip(
            "Remove every point that was lost on any frame of the tracked range, forward or\n"
            "backward, so only points tracked through every frame in both directions remain.\n"
            "Applies at once, independent of the filters above; Undo last cleanup reverts it."
        )
        self.undo_btn = QPushButton("Undo last cleanup")
        self.apply_btn = QPushButton("Apply cleanup")
        self.apply_btn.setObjectName("primaryButton")
        close_btn = QPushButton("Close")
        # No default button: Enter in a value box only commits the value, never applies/resets.
        for button in (suggest_btn, reset_btn, self._save_btn, self.incomplete_btn, self.undo_btn,
                       self.apply_btn, close_btn):
            button.setAutoDefault(False)
            button.setDefault(False)
        suggest_btn.clicked.connect(self._on_suggest)
        reset_btn.clicked.connect(self._on_reset)
        self._save_btn.clicked.connect(self._on_save)
        self.incomplete_btn.clicked.connect(self.removeIncompleteRequested)
        self.apply_btn.clicked.connect(self.applyRequested)
        self.undo_btn.clicked.connect(self.undoRequested)
        close_btn.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        for b in (suggest_btn, reset_btn, self._save_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.incomplete_btn, self.undo_btn, self.apply_btn, close_btn):
            buttons.addWidget(b)

        layout = QVBoxLayout(self)
        layout.addWidget(filters_box)
        layout.addWidget(self.count_label)
        layout.addLayout(buttons)
        self._set_incomplete(int((~self._complete).sum()))
        self.resize(880, self.sizeHint().height())

        self._apply_thresholds(self._defaults)

    def thresholds(self) -> Thresholds:
        thr = Thresholds(
            drop_left_image=self.drop_left_image.isChecked(),
            drop_left_roi=self.drop_left_roi.isChecked(),
        )
        for name, row in self._rows.items():
            setattr(thr, name, row.band())
        return thr

    def _apply_thresholds(self, thr: Thresholds) -> None:
        for name, row in self._rows.items():
            row.set_band(getattr(thr, name))
        for box, value in (
            (self.drop_left_image, thr.drop_left_image),
            (self.drop_left_roi, thr.drop_left_roi),
        ):
            box.blockSignals(True)
            box.setChecked(value)
            box.blockSignals(False)
        self.thresholdsChanged.emit()

    def update_preview(self, active: np.ndarray, keep: np.ndarray, can_undo: bool) -> None:
        """Show the current state: histograms of the ``active`` points, what each enabled filter
        alone removes from them, the overall count for ``keep`` and whether Undo is possible."""
        active = np.asarray(active, dtype=bool)
        thr = self.thresholds()
        for name, row in self._rows.items():
            row.set_active(active)
            band = getattr(thr, name)
            alone = Thresholds(**{name: band}) if band.enabled else None
            row.set_removed(None if alone is None else int((active & ~build_mask(self._metrics, alone)).sum()))
        for box, flag in ((self.drop_left_image, "drop_left_image"), (self.drop_left_roi, "drop_left_roi")):
            label = self._bool_labels[box]
            if box.isChecked():
                removed = int((active & ~build_mask(self._metrics, Thresholds(**{flag: True}))).sum())
                label.setText(f"removes {removed}")
                label.setStyleSheet("color: #b42318;" if removed else "color: #8a9099;")
            else:
                label.setText("")
        self.set_counts(int((active & keep).sum()), int(active.sum()))
        self._set_incomplete(int((active & ~self._complete).sum()))
        self.undo_btn.setEnabled(can_undo)

    def set_counts(self, kept: int, total: int) -> None:
        self.count_label.setText(f"Keeping {kept} / {total} points")

    def _set_incomplete(self, count: int) -> None:
        """Show how many active points are incomplete tracks (what the button removes)."""
        self.incomplete_btn.setText(f"Remove incomplete tracks ({count})")
        self.incomplete_btn.setEnabled(count > 0)

    def _on_suggest(self) -> None:
        changed = False
        for name in SUGGESTED_BANDS:
            row = self._rows[name]
            cutoff = robust_cutoff(row.active_values)
            if cutoff is None:
                continue
            row.set_band(BandFilter(True, _ceil(cutoff), row.band().cap))
            changed = True
        if changed:
            self.thresholdsChanged.emit()

    def _on_reset(self) -> None:
        self._apply_thresholds(self._defaults)

    def _on_save(self) -> None:
        try:
            settings.update_section("cleanup", thresholds_to_dict(self.thresholds()))
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self._defaults = self.thresholds()
        self._save_btn.setText("Saved ✓")
        # Context-object form: the timer is dropped if the dialog is deleted first.
        QTimer.singleShot(1500, self._save_btn, lambda: self._save_btn.setText("Save as defaults"))
