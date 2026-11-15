"""Same as repro_doubleclick.py, but the double click goes through the platform layer
(QTest on the QWindow), so Qt itself synthesizes the double-click event as for a real mouse."""
from common import APP, close, make_window

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtTest import QTest

window, folder = make_window()
s = window.session
s.set_roi_rectangle(100, 80, 140, 120)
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
handle = window.windowHandle()


def window_pos(x, y):
    return canvas.mapTo(window, canvas.image_to_screen(x, y).toPoint())


window.delete_points_action.setChecked(True)
target = s.seeds[len(s.seeds) // 2]
before = s.n_seeds
QTest.mouseDClick(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                  window_pos(float(target[0]), float(target[1])))
APP.processEvents()
print("platform double click delivered to the canvas:", spy.events)
print(f"Delete tool, ONE double-click: seeds {before} -> {s.n_seeds} (removed {before - s.n_seeds})")

window.add_points_action.setChecked(True)
spy.events.clear()
before = s.n_seeds
QTest.mouseDClick(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                  window_pos(200.0, 60.0))
APP.processEvents()
print("platform double click delivered to the canvas:", spy.events)
print(f"Add tool, ONE double-click: seeds {before} -> {s.n_seeds}; new: {s.seeds[before:].tolist()}")
close(window)
