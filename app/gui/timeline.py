"""The frame timeline under the canvas: scrub frames, edit the tracked range, play the sequence,
and see per-frame tracking quality.

``TimelineBar`` is the painted strip: frame-number ticks, a rail with the tracked range between
two brackets, the current-frame playhead, and (once a result exists) two quality lanes, the
share of active points still validly tracked and the median forward-backward error, each on its
own scale. ``TimelinePanel`` adds the play controls and exact-value boxes. Both only report what
the user asked for (frame, range, play); the main window decides and the session changes state.
"""
import math
from typing import Optional

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.core.quality import FrameQuality
from app.gui.icon_loader import load_icon

INK = QColor("#2b2f33")
MUTED = QColor("#8a9099")
RAIL = QColor("#e3e7ec")
GRID = QColor("#d6dade")
SURFACE = QColor("#ffffff")
ACCENT = QColor("#2563eb")
RANGE_FILL = QColor("#c9dafc")
VALID_COLOR = QColor("#2a78d6")  # lane 1: first categorical hue
FB_COLOR = QColor("#eb6834")  # lane 2: second categorical hue
PLAY_RATES = (2, 5, 10, 15, 25, 30)  # frames per second offered for playback


class TimelineBar(QWidget):
    """Painted frame timeline (see the module docstring).

    Mouse: drag a range bracket to move that bound (the frame under it is shown while dragging;
    the new range is reported on release through ``rangeEdited``, Esc cancels); click or drag
    anywhere else to scrub the current frame; the wheel steps one frame."""

    frameRequested = Signal(int)
    rangeEdited = Signal(int, int)

    GUTTER = 92  # left column for the row captions
    MARGIN = 10  # right padding
    TICKS_H = 15
    RAIL_Y, RAIL_H = 17, 14
    LANE_H = 24
    LANE_GAP = 5
    GRAB = 6  # px around a bracket that grab it

    def __init__(self, parent=None):
        super().__init__(parent)
        self._total = 0
        self._reference = self._last = self._current = 0
        self._quality: Optional[FrameQuality] = None
        self._drag = None  # None, "scrub", "reference" or "last"
        self._pending = None  # (reference, last) while a bracket is dragged
        self._grab_offset = 0.0  # pointer x minus the dragged bracket's x at the press
        self._hover = None  # hovered frame (crosshair)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumHeight(self._lanes_top() + 2 * self.LANE_H + self.LANE_GAP + 4)

    # ---- state ----------------------------------------------------------
    def set_frames(self, total: int, reference: int, last: int, current: int) -> None:
        if (total, reference, last) != (self._total, self._reference, self._last) \
                and self._drag in ("reference", "last"):
            self._cancel_drag()  # the range changed elsewhere (a script): the drag is stale
        self._total, self._reference, self._last, self._current = total, reference, last, current
        self.update()

    def set_quality(self, quality: Optional[FrameQuality]) -> None:
        """Per-frame quality of the tracked range (``None``: no result)."""
        self._quality = quality
        self.update()

    def shown_range(self):
        """The range as drawn: the pending one while a bracket is dragged."""
        return self._pending or (self._reference, self._last)

    # ---- geometry -------------------------------------------------------
    def _lanes_top(self) -> int:
        return self.RAIL_Y + self.RAIL_H + 6

    def _plot_left(self) -> float:
        return float(self.GUTTER)

    def _plot_width(self) -> float:
        return max(1.0, self.width() - self.GUTTER - self.MARGIN)

    def _x_left(self, frame: float) -> float:
        """Left edge of ``frame``'s cell."""
        return self._plot_left() + frame / max(1, self._total) * self._plot_width()

    def _x_center(self, frame: float) -> float:
        return self._x_left(frame + 0.5)

    def frame_at(self, x: float) -> int:
        if self._total <= 0:
            return 0
        frame = math.floor((x - self._plot_left()) / self._plot_width() * self._total)
        return int(min(max(frame, 0), self._total - 1))

    def _lane_rect(self, lane: int) -> QRectF:
        top = self._lanes_top() + lane * (self.LANE_H + self.LANE_GAP)
        return QRectF(self._plot_left(), top, self._plot_width(), self.LANE_H)

    # ---- input ----------------------------------------------------------
    def _bracket_at(self, pos: QPointF):
        if pos.y() > self.RAIL_Y + self.RAIL_H + 4:
            return None
        reference, last = self.shown_range()
        to_ref = abs(pos.x() - self._x_left(reference))
        to_last = abs(pos.x() - self._x_left(last + 1))
        if min(to_ref, to_last) > self.GRAB:
            return None
        if to_ref == to_last:  # both brackets in one spot: left of it moves the reference
            return "reference" if pos.x() <= self._x_left(reference) else "last"
        return "reference" if to_ref < to_last else "last"

    def mousePressEvent(self, event) -> None:
        if self._total <= 0 or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        bracket = self._bracket_at(pos)
        if bracket is not None:
            self._drag = bracket
            self._pending = (self._reference, self._last)
            # Brackets sit on cell edges: remember where it was grabbed, so a click moves nothing.
            edge = self._reference if bracket == "reference" else self._last + 1
            self._grab_offset = pos.x() - self._x_left(edge)
        else:
            self._drag = "scrub"
            self.frameRequested.emit(self.frame_at(pos.x()))

    def _edge_at(self, x: float) -> int:
        """The frame-cell edge (0 .. total) nearest to ``x``."""
        edge = round((x - self._plot_left()) / self._plot_width() * self._total)
        return int(min(max(edge, 0), self._total))

    def _move_bracket(self, x: float) -> None:
        edge = self._edge_at(x - self._grab_offset)
        reference, last = self._pending
        if self._drag == "reference":
            reference = min(edge, last)
            shown = reference
        else:
            last = max(edge - 1, reference)
            shown = last
        if (reference, last) == self._pending:
            return
        self._pending = (reference, last)
        self.update()
        if shown != self._current:
            self.frameRequested.emit(shown)  # show the frame the bracket is on

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag is not None and not event.buttons() & Qt.MouseButton.LeftButton:
            # The release never arrived (e.g. an error box took it mid-drag): end the drag.
            self._cancel_drag()
        if self._drag == "scrub":
            self.frameRequested.emit(self.frame_at(pos.x()))
        elif self._drag in ("reference", "last"):
            self._move_bracket(pos.x())
        if self._total > 0:
            hovering = self._bracket_at(pos) if self._drag is None else self._drag
            self.setCursor(Qt.CursorShape.SizeHorCursor if hovering in ("reference", "last")
                           else Qt.CursorShape.ArrowCursor)
            self._hover = self.frame_at(pos.x())
            QToolTip.showText(event.globalPosition().toPoint(), self._tooltip(self._hover), self)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        drag, pending = self._drag, self._pending
        self._drag = self._pending = None
        self.update()
        if drag in ("reference", "last") and pending != (self._reference, self._last):
            self.rangeEdited.emit(*pending)

    def _cancel_drag(self) -> None:
        self._drag = self._pending = None
        self.update()

    def event(self, event) -> bool:
        # While a bracket is dragged, Esc cancels the drag; claim it before the window's Esc
        # shortcut (which cancels an ROI definition) takes it.
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape
                and self._drag in ("reference", "last")):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self._drag in ("reference", "last"):
            self._cancel_drag()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        if self._total <= 0 or self._drag is not None:
            return
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            step = -1 if delta > 0 else 1
            self.frameRequested.emit(int(min(max(self._current + step, 0), self._total - 1)))

    def _tooltip(self, frame: int) -> str:
        reference, last = self.shown_range()
        if not reference <= frame <= last:
            return f"Frame {frame} (outside the tracked range)"
        text = f"Frame {frame} (cut {frame - reference})"
        quality = self._quality
        if quality is not None and len(quality.n_valid) == last - reference + 1:
            cut = frame - reference
            valid = int(quality.n_valid[cut])
            share = valid / quality.n_active * 100 if quality.n_active else 0.0
            text += f"\nValid points: {valid} / {quality.n_active} ({share:.0f}%)"
            recovered = 0 if quality.n_recovered is None else int(quality.n_recovered[cut])
            if recovered:
                text += f", {recovered} of them recovered"
            fb = quality.fb_median[cut]
            text += ("\nMedian FB error: no information (last frame)" if cut == len(quality.n_valid) - 1
                     else "\nMedian FB error: —" if not np.isfinite(fb)
                     else f"\nMedian FB error: {fb:.3g} px")
        return text

    # ---- painting -------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), SURFACE)
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        self._paint_captions(painter)
        if self._total <= 0:
            painter.setPen(MUTED)
            painter.drawText(QRectF(self._plot_left(), self.RAIL_Y, self._plot_width(), self.RAIL_H),
                             Qt.AlignmentFlag.AlignCenter, "No images loaded")
            return
        self._paint_ticks(painter)
        self._paint_rail(painter)
        self._paint_lanes(painter)
        self._paint_playhead(painter)

    def _paint_captions(self, painter: QPainter) -> None:
        painter.setPen(MUTED)
        left = QRectF(6, self.RAIL_Y, self.GUTTER - 10, self.RAIL_H)
        painter.drawText(left, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Frames")
        quality = self._quality
        captions = (("Valid points", "of {}".format(quality.n_active) if quality else ""),
                    ("Median FB error", self._fb_scale_label()))
        for lane, (title, detail) in enumerate(captions):
            rect = self._lane_rect(lane)
            box = QRectF(6, rect.top() - 1, self.GUTTER - 10, rect.height() / 2 + 1)
            painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            if detail:
                box.translate(0, rect.height() / 2)
                painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, detail)

    def _fb_scale_label(self) -> str:
        top = self._fb_top()
        return f"max {top:.3g} px" if top is not None else ""

    def _fb_top(self):
        if self._quality is None:
            return None
        finite = self._quality.fb_median[np.isfinite(self._quality.fb_median)]
        return float(finite.max()) if finite.size and finite.max() > 0 else None

    def _paint_ticks(self, painter: QPainter) -> None:
        """Frame-number ticks at a "nice" step leaving room for each label."""
        label_room = painter.fontMetrics().horizontalAdvance(str(max(0, self._total - 1))) + 14
        per_frame = self._plot_width() / self._total
        steps = [b * 10 ** p for p in range(0, 9) for b in (1, 2, 5)]
        step = next((s for s in steps if s * per_frame >= label_room), steps[-1])
        painter.setPen(QPen(GRID, 1))
        for frame in range(0, self._total, step):
            x = self._x_center(frame)
            painter.drawLine(QPointF(x, self.TICKS_H - 3), QPointF(x, self.TICKS_H))
        painter.setPen(MUTED)
        for frame in range(0, self._total, step):
            x = self._x_center(frame)
            painter.drawText(QRectF(x - label_room / 2, 0, label_room, self.TICKS_H - 3),
                             Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, str(frame))

    def _paint_rail(self, painter: QPainter) -> None:
        reference, last = self.shown_range()
        rail = QRectF(self._plot_left(), self.RAIL_Y, self._plot_width(), self.RAIL_H)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(RAIL)
        painter.drawRoundedRect(rail, 3, 3)
        x0, x1 = self._x_left(reference), self._x_left(last + 1)
        painter.setBrush(RANGE_FILL)
        painter.drawRect(QRectF(x0, rail.top(), max(1.0, x1 - x0), rail.height()))
        # Brackets: "[" at the reference frame's left edge, "]" at the last frame's right edge.
        pen = QPen(ACCENT, 3)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        top, bottom = rail.top() - 3, rail.bottom() + 3
        for x, inward in ((x0, 5), (x1, -5)):
            painter.drawPolyline(QPolygonF([QPointF(x + inward, top), QPointF(x, top),
                                            QPointF(x, bottom), QPointF(x + inward, bottom)]))

    def _paint_lanes(self, painter: QPainter) -> None:
        reference, last = self.shown_range()
        lanes = [self._lane_rect(0), self._lane_rect(1)]
        painter.setPen(Qt.PenStyle.NoPen)
        quality = self._quality
        usable = (quality is not None and self._pending is None
                  and len(quality.n_valid) == self._last - self._reference + 1)
        for rect in lanes:
            painter.fillRect(rect, QColor("#f7f8fa"))
            painter.setPen(QPen(GRID, 1))
            painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(rect.right(), rect.bottom() + 0.5))
            painter.setPen(Qt.PenStyle.NoPen)
        if not usable:
            painter.setPen(MUTED)
            text = ("Per-frame tracking quality appears here after tracking." if quality is None
                    else "Release to set the range.")
            span = QRectF(lanes[0].left(), lanes[0].top(), lanes[0].width(), lanes[1].bottom() - lanes[0].top())
            painter.drawText(span, Qt.AlignmentFlag.AlignCenter, text)
            return
        frames = np.arange(reference, last + 1)
        lefts = self._plot_left() + frames / self._total * self._plot_width()
        rights = lefts + self._plot_width() / self._total

        # Lane 1: share of the active points still validly tracked (a step area, 0..100 %).
        rect = lanes[0]
        share = quality.valid_fraction
        top_y = rect.bottom() - share * (rect.height() - 2)
        outline = []
        for x0, x1, y in zip(lefts, rights, top_y):
            outline += [QPointF(x0, y), QPointF(x1, y)]
        area = QPolygonF([QPointF(lefts[0], rect.bottom()), *outline, QPointF(rights[-1], rect.bottom())])
        fill = QColor(VALID_COLOR)
        fill.setAlpha(70)
        painter.setBrush(fill)
        painter.drawPolygon(area)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(VALID_COLOR, 1.5))
        painter.drawPolyline(QPolygonF(outline))
        if quality.n_recovered is not None and quality.n_recovered.any() and quality.n_active:
            # Dashed: the share that was tracked without being lost. The band between it and
            # the outline is what recovery found again.
            own = (quality.n_valid - quality.n_recovered) / quality.n_active
            own_y = rect.bottom() - own * (rect.height() - 2)
            dashed = []
            for x0, x1, y in zip(lefts, rights, own_y):
                dashed += [QPointF(x0, y), QPointF(x1, y)]
            pen = QPen(VALID_COLOR, 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF(dashed))

        # Lane 2: median forward-backward error, its own 0..max scale; gaps where it is unknown.
        rect = lanes[1]
        top = self._fb_top()
        if top is not None:
            path = QPainterPath()
            pen_down = False
            for frame, value in zip(frames, quality.fb_median):
                if not np.isfinite(value):
                    pen_down = False
                    continue
                point = QPointF(self._x_center(frame), rect.bottom() - value / top * (rect.height() - 3))
                if pen_down:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    path.lineTo(point)
                    pen_down = True
            pen = QPen(FB_COLOR, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)

    def _paint_playhead(self, painter: QPainter) -> None:
        bottom = self._lane_rect(1).bottom()
        if self._hover is not None and self._hover != self._current:
            x = self._x_center(self._hover)
            painter.setPen(QPen(QColor(43, 47, 51, 70), 1))
            painter.drawLine(QPointF(x, self.RAIL_Y), QPointF(x, bottom))
        x = self._x_center(self._current)
        painter.setPen(QPen(INK, 2))
        painter.drawLine(QPointF(x, self.RAIL_Y - 2), QPointF(x, bottom))
        painter.setPen(QPen(SURFACE, 1.5))
        painter.setBrush(INK)
        painter.drawEllipse(QPointF(x, self.RAIL_Y + self.RAIL_H / 2), 5, 5)


class TimelinePanel(QWidget):
    """The timeline with its controls: play/pause, playback rate, loop, and exact Current /
    Reference / Last boxes. Reports requests; never changes state itself."""

    frameRequested = Signal(int)
    rangeEdited = Signal(int, int)
    playToggled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("timelinePanel")
        self.bar = TimelineBar()
        self.bar.frameRequested.connect(self.frameRequested)
        self.bar.rangeEdited.connect(self.rangeEdited)

        self.play_button = QToolButton()
        self.play_button.setAutoRaise(True)
        self.play_button.clicked.connect(self.playToggled)
        self.rate = QComboBox()
        for fps in PLAY_RATES:
            self.rate.addItem(f"{fps} fps", fps)
        self.rate.setCurrentIndex(PLAY_RATES.index(10))
        self.rate.setToolTip("Playback speed (at most; large images may play slower)")
        self.loop_button = QToolButton()
        self.loop_button.setIcon(load_icon("repeat"))
        self.loop_button.setCheckable(True)
        self.loop_button.setChecked(True)
        self.loop_button.setAutoRaise(True)
        self.loop_button.setToolTip("Loop playback")
        self.set_playing(False)

        self.current = self._spin("Current frame (global index)")
        self.reference = self._spin("Reference: first frame of the tracked range")
        self.last = self._spin("Last frame of the tracked range")
        self.current.valueChanged.connect(self.frameRequested)
        self.reference.valueChanged.connect(lambda v: self.rangeEdited.emit(v, self.last.value()))
        self.last.valueChanged.connect(lambda v: self.rangeEdited.emit(self.reference.value(), v))
        self.range_label = QLabel()
        self.range_label.setObjectName("timelineInfo")

        # Everything that acts on frames; set_frames_enabled switches them as one (tools added
        # with add_tool stay usable without a sequence).
        self._frame_widgets = [self.bar, self.play_button, self.rate, self.loop_button,
                               self.range_label]
        self._controls = controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(6)
        controls.addWidget(self.play_button)
        controls.addWidget(self.rate)
        controls.addWidget(self.loop_button)
        controls.addSpacing(12)
        controls.addWidget(self.range_label)
        controls.addStretch(1)
        for caption, box in (("Current", self.current), ("Reference", self.reference), ("Last", self.last)):
            label = QLabel(caption)
            label.setBuddy(box)
            controls.addWidget(label)
            controls.addWidget(box)
            controls.addSpacing(6)
            self._frame_widgets += [label, box]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(4)
        layout.addLayout(controls)
        layout.addWidget(self.bar)
        self.set_frames(0, 0, 0, 0)

    @staticmethod
    def _spin(tooltip: str) -> QSpinBox:
        box = QSpinBox()
        box.setKeyboardTracking(False)  # act on Enter / arrows / focus-out, not on every digit
        box.setToolTip(tooltip)
        box.setMinimumWidth(70)
        return box

    def set_frames(self, total: int, reference: int, last: int, current: int) -> None:
        """Show the session's frames (programmatic: emits nothing)."""
        self.bar.set_frames(total, reference, last, current)
        top = max(0, total - 1)
        for box, low, high, value in ((self.current, 0, top, current), (self.reference, 0, last, reference),
                                      (self.last, reference, top, last)):
            box.blockSignals(True)
            box.setRange(low, high)
            box.setValue(value)
            box.blockSignals(False)
        self.range_label.setText(f"{last - reference + 1} of {total} frames in range" if total else "")

    def set_quality(self, quality: Optional[FrameQuality]) -> None:
        self.bar.set_quality(quality)

    def add_tool(self, widget: QWidget) -> None:
        """Put ``widget`` right after the play controls (the quick-script buttons). Unlike the
        frame controls it is not switched by :meth:`set_frames_enabled`."""
        index = self._controls.indexOf(self.loop_button) + 1
        self._controls.insertSpacing(index, 10)
        self._controls.insertWidget(index + 1, widget)

    def set_frames_enabled(self, enabled: bool) -> None:
        """Enable the timeline and every control that acts on frames (not the added tools)."""
        for widget in self._frame_widgets:
            widget.setEnabled(enabled)

    def frames_enabled(self) -> bool:
        return self.bar.isEnabled()

    def set_playing(self, playing: bool) -> None:
        self.play_button.setIcon(load_icon("pause" if playing else "play"))
        self.play_button.setToolTip("Pause (P)" if playing else "Play (P)")

    def frames_per_second(self) -> int:
        return int(self.rate.currentData())

    def loops(self) -> bool:
        return self.loop_button.isChecked()
