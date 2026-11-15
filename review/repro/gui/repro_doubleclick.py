"""Double-clicking the canvas with the Delete (or Add) point tool active deletes/adds more than
one point: CanvasView.mouseDoubleClickEvent resets the view and then calls
QWidget.mouseDoubleClickEvent, whose default implementation calls mousePressEvent again."""
from common import APP, close, make_window

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

window, folder = make_window()
s = window.session
s.set_roi_rectangle(100, 80, 140, 120)
s.set_grid_params(spacing_x=3, spacing_y=3)
s.detect_grid(spacing_x=3, spacing_y=3)
APP.processEvents()


class Spy(QObject):
    def __init__(self):
        super().__init__()
        self.events = []

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                         QEvent.Type.MouseButtonDblClick):
            self.events.append(ev.type().name)
        return False


canvas = window.canvas
canvas.repaint()
spy = Spy()
canvas.installEventFilter(spy)
target = s.seeds[len(s.seeds) // 2]
pos = canvas.image_to_screen(float(target[0]), float(target[1])).toPoint()

# --- Delete tool: one double-click
window.delete_points_action.setChecked(True)
before = s.n_seeds
QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
APP.processEvents()
print("QTest.mouseDClick delivered:", spy.events)
print(f"Delete tool, one double-click: seeds {before} -> {s.n_seeds} (removed {before - s.n_seeds})")

# --- The OS-level sequence of a real double click (press, release, press/dblclick, release)
spy.events.clear()
before = s.n_seeds
pos = canvas.image_to_screen(float(s.seeds[len(s.seeds) // 2][0]), float(s.seeds[len(s.seeds) // 2][1])).toPoint()
QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
APP.processEvents()
print("click + dclick delivered:", spy.events)
print(f"Delete tool, click+double-click: seeds {before} -> {s.n_seeds} (removed {before - s.n_seeds})")

# --- Add tool: a double-click
window.add_points_action.setChecked(True)
spy.events.clear()
before = s.n_seeds
pos = QPoint(canvas.width() // 2, canvas.height() // 2)
QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
APP.processEvents()
print("Add tool, click + dclick delivered:", spy.events)
print(f"Add tool: seeds {before} -> {s.n_seeds}; last two seeds: {s.seeds[-2:].tolist()}")
close(window)
