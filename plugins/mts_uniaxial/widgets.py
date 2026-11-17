"""Small self-contained widgets of the MTS Uniaxial window.

None of them knows about the plugin's state: the window wires them to the engine.

- :class:`RangeSlider` — one track, two handles (an interval). Drag a handle, drag the band
  between them to shift the whole interval, or click the track to move the nearer handle.
  ``valuesMoved`` follows the drag live; ``valuesChanged`` fires once when the user commits
  (mouse release, or a short pause after keyboard steps), so an expensive command runs once.
- :class:`SegmentedControl` — a row of exclusive choices with a ``QComboBox``-like API
  (``addItem``/``findData``/``setCurrentIndex``/``currentData``/``currentIndexChanged``).
- :class:`StepNav` — the sidebar's vertical stepper (number, title, live status line).
- :class:`Card`, :class:`Banner`, :class:`StatusGlyph`, :class:`ElidedLabel`, :func:`pill`,
  :func:`info_tip` — layout and status pieces styled by :mod:`.style`.
"""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import style


def repolish(widget: QWidget) -> None:
    """Re-apply the stylesheet after a dynamic property used by a selector changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


# ============================================================================ RangeSlider
class RangeSlider(QWidget):
    """A horizontal slider with two handles selecting the integer interval ``lo .. hi``."""

    valuesMoved = Signal(int, int)    # live: every drag/keyboard step
    valuesChanged = Signal(int, int)  # committed: release, track click, keyboard pause

    _RADIUS = 8.0
    _GROOVE = 4.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._min = self._max = 0
        self._lo = self._hi = 0
        self._committed = (0, 0)
        self._drag: Optional[str] = None      # "lo" | "hi" | "both" | "pair" (handles overlap)
        self._drag_origin = (0.0, 0, 0)        # (x, lo, hi) at press
        self._hover: Optional[str] = None
        self._active = "lo"                    # the handle the keyboard moves
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._key_timer = QTimer(self)
        self._key_timer.setSingleShot(True)
        self._key_timer.setInterval(450)
        self._key_timer.timeout.connect(self._commit)

    # ---- API
    def sizeHint(self) -> QSize:
        return QSize(240, 26)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, 26)

    def minimum(self) -> int:
        return self._min

    def maximum(self) -> int:
        return self._max

    def values(self):
        return self._lo, self._hi

    def setRange(self, minimum: int, maximum: int) -> None:
        """Set the selectable bounds (the values are clamped, silently)."""
        self._min, self._max = int(minimum), max(int(minimum), int(maximum))
        self._lo, self._hi = self._clamped(self._lo, self._hi)
        self._committed = (self._lo, self._hi)
        self.update()

    def setValues(self, lo: int, hi: int) -> None:
        """Show ``lo .. hi`` without emitting anything (the state's value)."""
        self._key_timer.stop()
        self._lo, self._hi = self._clamped(lo, hi)
        self._committed = (self._lo, self._hi)
        self.update()

    def preview(self, lo: int, hi: int) -> None:
        """Show ``lo .. hi`` while something else (a plot drag) edits it: nothing is emitted and
        the committed value stays, so a later :meth:`applyValues` commits the change."""
        self._lo, self._hi = self._clamped(lo, hi)
        self.update()

    def applyValues(self, lo: int, hi: int) -> None:
        """Select ``lo .. hi`` as the user would: emits ``valuesMoved`` and ``valuesChanged``."""
        self._move_to(*self._clamped(lo, hi))
        self._commit()

    # ---- geometry
    def _clamped(self, lo, hi):
        lo = max(self._min, min(int(lo), self._max))
        hi = max(self._min, min(int(hi), self._max))
        return (lo, hi) if lo <= hi else (hi, lo)

    def _span(self):
        r = self._RADIUS + 1.0
        return r, max(r, self.width() - r)

    def _pos(self, value: int) -> float:
        x0, x1 = self._span()
        if self._max == self._min:
            return x0
        return x0 + (value - self._min) / (self._max - self._min) * (x1 - x0)

    def _value_at(self, x: float) -> int:
        x0, x1 = self._span()
        if x1 <= x0 or self._max == self._min:
            return self._min
        frac = (x - x0) / (x1 - x0)
        return int(round(self._min + max(0.0, min(1.0, frac)) * (self._max - self._min)))

    def _value_per_pixel(self) -> float:
        x0, x1 = self._span()
        return (self._max - self._min) / max(1.0, x1 - x0)

    def _hit(self, x: float) -> Optional[str]:
        lo_x, hi_x = self._pos(self._lo), self._pos(self._hi)
        grab = self._RADIUS + 3
        d_lo, d_hi = abs(x - lo_x), abs(x - hi_x)
        if min(d_lo, d_hi) <= grab:
            if abs(lo_x - hi_x) < 1.0:
                return "pair"
            return "lo" if d_lo <= d_hi else "hi"
        if lo_x < x < hi_x:
            return "both"
        return None

    # ---- events
    def _move_to(self, lo: int, hi: int) -> None:
        if (lo, hi) != (self._lo, self._hi):
            self._lo, self._hi = lo, hi
            self.update()
            self.valuesMoved.emit(lo, hi)

    def _commit(self) -> None:
        self._key_timer.stop()
        if (self._lo, self._hi) != self._committed:
            self._committed = (self._lo, self._hi)
            self.valuesChanged.emit(self._lo, self._hi)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            return super().mousePressEvent(event)
        x = event.position().x()
        hit = self._hit(x)
        if hit is None:  # on the track outside the interval: the nearer handle jumps there
            value = self._value_at(x)
            hit = "lo" if value < self._lo else "hi"
            lo, hi = (value, self._hi) if hit == "lo" else (self._lo, value)
            self._move_to(lo, hi)
        self._drag = hit
        if hit in ("lo", "hi"):
            self._active = hit
        self._drag_origin = (x, self._lo, self._hi)
        if hit == "both":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._drag is None:
            hover = self._hit(x)
            if hover != self._hover:
                self._hover = hover
                self.setCursor(Qt.CursorShape.OpenHandCursor if hover == "both"
                               else Qt.CursorShape.PointingHandCursor if hover
                               else Qt.CursorShape.ArrowCursor)
                self.update()
            return
        x_origin, lo0, hi0 = self._drag_origin
        if self._drag == "pair":  # two handles on top of each other: the drag direction decides
            if abs(x - x_origin) < 2:
                return
            self._drag = self._active = "hi" if x > x_origin else "lo"
        value = self._value_at(x)
        if self._drag == "lo":
            self._move_to(min(value, self._hi), self._hi)
        elif self._drag == "hi":
            self._move_to(self._lo, max(value, self._lo))
        else:  # shift the whole interval, keeping its width
            delta = int(round((x - x_origin) * self._value_per_pixel()))
            delta = max(self._min - lo0, min(delta, self._max - hi0))
            self._move_to(lo0 + delta, hi0 + delta)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self._commit()
            self.update()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        event.ignore()  # a scrolling panel passes over the slider; never change the interval

    def keyPressEvent(self, event) -> None:
        key = event.key()
        page = max(1, (self._max - self._min) // 20)
        steps = {Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1,
                 Qt.Key.Key_PageDown: -page, Qt.Key.Key_PageUp: page}
        lo, hi = self._lo, self._hi
        if key == Qt.Key.Key_Space:  # switch the handle the arrow keys move
            self._active = "hi" if self._active == "lo" else "lo"
            self.update()
            return
        if key in steps:
            delta = steps[key]
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:  # move the interval
                delta = max(self._min - lo, min(delta, self._max - hi))
                lo, hi = lo + delta, hi + delta
            elif self._active == "lo":
                lo = max(self._min, min(lo + delta, hi))
            else:
                hi = min(self._max, max(hi + delta, lo))
        elif key == Qt.Key.Key_Home:
            lo, hi = (self._min, hi) if self._active == "lo" else (lo, lo)
        elif key == Qt.Key.Key_End:
            lo, hi = (hi, hi) if self._active == "lo" else (lo, self._max)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._commit()
            return
        else:
            return super().keyPressEvent(event)
        self._move_to(lo, hi)
        self._key_timer.start()

    def focusOutEvent(self, event) -> None:
        self._commit()
        super().focusOutEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        enabled = self.isEnabled()
        cy = self.height() / 2.0
        x0, x1 = self._span()
        groove = QRectF(x0, cy - self._GROOVE / 2, x1 - x0, self._GROOVE)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#e3e7ec" if enabled else "#eef0f2"))
        p.drawRoundedRect(groove, 2, 2)
        lo_x, hi_x = self._pos(self._lo), self._pos(self._hi)
        accent = QColor(style.ACCENT if enabled else "#c7cdd4")
        p.setBrush(accent)
        p.drawRoundedRect(QRectF(lo_x, cy - self._GROOVE / 2 - 0.5, max(1.0, hi_x - lo_x),
                                 self._GROOVE + 1), 2, 2)
        for name, x in (("lo", lo_x), ("hi", hi_x)):
            hot = self._drag in (name, "both", "pair") or self._hover in (name, "both", "pair")
            if self.hasFocus() and self._active == name and enabled:
                p.setBrush(QColor(37, 99, 235, 45))
                p.drawEllipse(QPointF(x, cy), self._RADIUS + 4, self._RADIUS + 4)
            p.setBrush(QColor(0, 0, 0, 28))
            p.drawEllipse(QPointF(x, cy + 1), self._RADIUS, self._RADIUS)
            p.setBrush(QColor("#eef4ff" if hot and enabled else "#ffffff"))
            p.setPen(QPen(accent, 2.0 if hot else 1.5))
            p.drawEllipse(QPointF(x, cy), self._RADIUS - 0.5, self._RADIUS - 0.5)
            p.setPen(Qt.PenStyle.NoPen)


# ============================================================================ SegmentedControl
class SegmentedControl(QFrame):
    """Exclusive choices shown side by side, with the parts of the QComboBox API the window uses."""

    currentIndexChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("segmented")
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self.setCurrentIndex)
        self._buttons: List[QPushButton] = []
        self._data: list = []
        self._current = -1
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def addItem(self, text: str, data=None, tooltip: str = "") -> None:
        button = QPushButton(text)
        button.setObjectName("segment")
        button.setCheckable(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if tooltip:
            button.setToolTip(tooltip)
        self._group.addButton(button, len(self._buttons))
        self._layout.addWidget(button)
        self._buttons.append(button)
        self._data.append(data)
        if self._current < 0:
            self._current = 0
            button.setChecked(True)

    def clear(self) -> None:
        for button in self._buttons:
            self._group.removeButton(button)
            self._layout.removeWidget(button)
            button.hide()
            button.setParent(None)
            button.deleteLater()
        self._buttons, self._data, self._current = [], [], -1

    def count(self) -> int:
        return len(self._buttons)

    def itemData(self, index: int):
        return self._data[index]

    def setItemText(self, index: int, text: str) -> None:
        self._buttons[index].setText(text)

    def setItemToolTip(self, index: int, text: str) -> None:
        self._buttons[index].setToolTip(text)

    def setItemEnabled(self, index: int, enabled: bool) -> None:
        self._buttons[index].setEnabled(enabled)

    def findData(self, data) -> int:
        try:
            return self._data.index(data)
        except ValueError:
            return -1

    def currentIndex(self) -> int:
        return self._current

    def currentData(self):
        return self._data[self._current] if 0 <= self._current < len(self._data) else None

    def setCurrentIndex(self, index: int) -> None:
        if not 0 <= index < len(self._buttons):
            return
        self._buttons[index].setChecked(True)
        if index != self._current:
            self._current = index
            self.currentIndexChanged.emit(index)


# ============================================================================ StepNav
class _StepItem(QWidget):
    clicked = Signal(int)

    HEIGHT = 58

    def __init__(self, index: int, title: str, parent=None):
        super().__init__(parent)
        self.index, self.title = index, title
        self.subtitle = ""
        self.state = "locked"   # "locked" | "open" | "done"
        self.current = False
        self.first = self.last = False
        self._hover = False
        self.setFixedHeight(self.HEIGHT)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self) -> QSize:
        return QSize(150, self.HEIGHT)

    def set_status(self, state: str, subtitle: str, hint: str = "") -> None:
        if (state, subtitle) != (self.state, self.subtitle):
            self.state, self.subtitle = state, subtitle
            self.setCursor(Qt.CursorShape.ArrowCursor if state == "locked"
                           else Qt.CursorShape.PointingHandCursor)
            self.update()
        self.setToolTip(hint if state == "locked" else "")

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.state != "locked":
            self.clicked.emit(self.index)
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        locked = self.state == "locked"
        if self.current:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(style.ACCENT_SOFT))
            p.drawRoundedRect(QRectF(8, 3, self.width() - 16, self.height() - 6), 8, 8)
        elif self._hover and not locked:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#f3f5f8"))
            p.drawRoundedRect(QRectF(8, 3, self.width() - 16, self.height() - 6), 8, 8)

        cx, cy, r = 34.0, self.height() / 2.0, 12.0
        line = QPen(QColor(style.SUCCESS if self.state == "done" else "#e1e5ea"), 2)
        p.setPen(line)
        if not self.first:
            p.drawLine(QPointF(cx, 0), QPointF(cx, cy - r - 3))
        if not self.last:
            p.drawLine(QPointF(cx, cy + r + 3), QPointF(cx, self.height()))

        if self.state == "done":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(style.SUCCESS))
            p.drawEllipse(QPointF(cx, cy), r, r)
            check = QPainterPath(QPointF(cx - 5, cy + 0.5))
            check.lineTo(cx - 1.5, cy + 4)
            check.lineTo(cx + 5.5, cy - 4)
            pen = QPen(QColor("#ffffff"), 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(check)
        else:
            if self.current:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(style.ACCENT))
                number = QColor("#ffffff")
            elif locked:
                p.setPen(QPen(QColor("#e1e5ea"), 1.5))
                p.setBrush(QColor("#f5f6f8"))
                number = QColor("#b3b9c0")
            else:
                p.setPen(QPen(QColor("#9aa1aa"), 1.5))
                p.setBrush(QColor("#ffffff"))
                number = QColor(style.TEXT_SOFT)
            p.drawEllipse(QPointF(cx, cy), r, r)
            font = QFont(self.font())
            font.setPixelSize(12)
            font.setBold(True)
            p.setFont(font)
            p.setPen(number)
            p.drawText(QRectF(cx - r, cy - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter,
                       str(self.index + 1))
        if self.current and self.state == "done":  # ring: this done step is the open page
            p.setPen(QPen(QColor(style.ACCENT), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r + 3, r + 3)

        left = cx + r + 12
        width = self.width() - left - 12
        title_font = QFont(self.font())
        title_font.setPixelSize(13)
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor("#a7adb5" if locked else style.ACCENT_DARK if self.current else style.TEXT))
        p.drawText(QRectF(left, cy - 18, width, 18),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.title)
        sub_font = QFont(self.font())
        sub_font.setPixelSize(11)
        p.setFont(sub_font)
        p.setPen(QColor("#b9bec5" if locked else style.MUTED))
        text = p.fontMetrics().elidedText(self.subtitle, Qt.TextElideMode.ElideRight, int(width))
        p.drawText(QRectF(left, cy + 1, width, 16),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class StepNav(QWidget):
    """The vertical list of workflow steps; ``stepSelected(index)`` when an unlocked one is clicked."""

    stepSelected = Signal(int)

    def __init__(self, titles, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.items: List[_StepItem] = []
        for index, title in enumerate(titles):
            item = _StepItem(index, title)
            item.first, item.last = index == 0, index == len(titles) - 1
            item.clicked.connect(self.stepSelected)
            layout.addWidget(item)
            self.items.append(item)

    def set_current(self, index: int) -> None:
        for item in self.items:
            if item.current != (item.index == index):
                item.current = item.index == index
                item.update()

    def set_status(self, index: int, state: str, subtitle: str, hint: str = "") -> None:
        self.items[index].set_status(state, subtitle, hint)

    def state(self, index: int) -> str:
        return self.items[index].state


# ============================================================================ cards & status
class Card(QFrame):
    """A white rounded panel with a title row (title, optional hint, header widgets) and a body."""

    def __init__(self, title: str, hint: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 16)
        outer.setSpacing(10)
        self._head = QHBoxLayout()
        self._head.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        self._head.addWidget(self.title_label)
        self._head.addStretch(1)
        outer.addLayout(self._head)
        self.hint_label = None
        if hint:
            self.hint_label = QLabel(hint)
            self.hint_label.setObjectName("cardHint")
            self.hint_label.setWordWrap(True)
            outer.addWidget(self.hint_label)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        outer.addLayout(self.body)

    def add_header_widget(self, widget: QWidget) -> None:
        self._head.addWidget(widget)


class Banner(QFrame):
    """A tinted one-message strip: ``info`` / ``warn`` / ``success`` / ``error``."""

    _GLYPHS = {"info": "i", "warn": "!", "success": "✓", "error": "×"}

    def __init__(self, kind: str = "info", text: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("banner")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(10)
        self.icon = QLabel()
        self.icon.setObjectName("bannerIcon")
        self.icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)
        self._actions = QHBoxLayout()
        self._actions.setSpacing(6)
        layout.addLayout(self._actions)
        self.set_message(text, kind)

    def add_action(self, button: QPushButton) -> None:
        self._actions.addWidget(button)

    def set_message(self, text: str, kind: Optional[str] = None) -> None:
        if kind is not None and kind != self.property("kind"):
            self.setProperty("kind", kind)
            self.icon.setText(self._GLYPHS.get(kind, "i"))
            repolish(self)
            for child in self.findChildren(QLabel):
                repolish(child)
        self.label.setText(text)


class StatusGlyph(QWidget):
    """A 20 px checklist mark: ``done`` (green check), ``active`` (accent ring), ``todo`` (grey)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = "todo"
        self.setFixedSize(20, 20)

    def set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = QPointF(10, 10)
        if self._state == "done":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(style.SUCCESS))
            p.drawEllipse(c, 9, 9)
            path = QPainterPath(QPointF(5.5, 10.5))
            path.lineTo(8.7, 13.5)
            path.lineTo(14.5, 6.8)
            pen = QPen(QColor("#ffffff"), 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        elif self._state == "active":
            p.setPen(QPen(QColor(style.ACCENT), 2))
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(c, 8, 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(style.ACCENT))
            p.drawEllipse(c, 3.5, 3.5)
        else:
            p.setPen(QPen(QColor("#c4c9cf"), 1.5))
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(c, 8, 8)


class ElidedLabel(QLabel):
    """A one-line label that elides its text (in the middle, for paths) instead of widening its
    parent; the full text is the tooltip."""

    def __init__(self, text: str = "", mode=Qt.TextElideMode.ElideMiddle, parent=None):
        super().__init__(parent)
        self._full = ""
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt name)
        self._full = text or ""
        self.setToolTip(self._full)
        self._elide()

    def fullText(self) -> str:  # noqa: N802 (Qt-style name)
        return self._full

    def text(self) -> str:  # noqa: D401 — the full text, as for a plain QLabel
        return self._full

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(40, hint.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        shown = self.fontMetrics().elidedText(self._full, self._mode, max(10, self.width() - 2))
        super().setText(shown)


def pill(text: str = "", tone: str = "") -> QLabel:
    """A small rounded status tag (tones: ``ok``, ``accent``, ``warn``, or neutral)."""
    label = QLabel(text)
    label.setObjectName("pill")
    set_tone(label, tone)
    return label


def set_tone(label: QLabel, tone: str) -> None:
    if label.property("tone") != tone:
        label.setProperty("tone", tone)
        repolish(label)


def info_tip(text: str) -> QLabel:
    """A small circled "i" that shows ``text`` as its tooltip."""
    label = QLabel("i")
    label.setObjectName("infoTip")
    label.setToolTip(text)
    label.setCursor(Qt.CursorShape.WhatsThisCursor)
    return label


def muted(text: str = "", *, wrap: bool = True, name: str = "muted") -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    line.setFrameShape(QFrame.Shape.NoFrame)
    return line


def clear_widget() -> QWidget:
    """A plain container whose background stays transparent inside cards."""
    widget = QWidget()
    widget.setObjectName("clear")
    return widget
