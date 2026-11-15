"""A frame number typed into the timeline's Last box (no Enter) is not committed by a toolbar
click (toolbar buttons do not take focus). Clicking Run then commits it only when the tracking
progress dialog takes the focus, i.e. in the middle of tracking: a nested set_frame_range runs
inside session.track() and the finished run is thrown away as stale."""
from common import APP, close, make_window

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QToolButton

window, folder = make_window(n_frames=8)
s = window.session
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=40)
APP.processEvents()
print("range before:", s.reference_index, s.last_index)

calls = []
orig_set_range = s.set_frame_range
orig_track = s.track


def spy_set_range(*a, **k):
    calls.append(("set_frame_range", a, "session busy" if s.busy else "idle"))
    return orig_set_range(*a, **k)


def spy_track(*a, **k):
    calls.append(("track start",))
    try:
        return orig_track(*a, **k)
    finally:
        calls.append(("track end",))


s.set_frame_range = spy_set_range
s.track = spy_track


def button(action):
    return next(b for b in window._toolbar.findChildren(QToolButton) if b.defaultAction() is action)


box = window.timeline.last
box.setFocus()
APP.processEvents()
box.lineEdit().selectAll()
QTest.keyClicks(box.lineEdit(), "3")  # the user types 3 (no Enter)
APP.processEvents()

QTest.mouseClick(button(window.reset_view_action), Qt.MouseButton.LeftButton)  # "Fit": no dialog
APP.processEvents()
print("after clicking Fit: box shows", repr(box.text()), "but session range =",
      (s.reference_index, s.last_index))

QTest.mouseClick(button(window.run_tracking_action), Qt.MouseButton.LeftButton)
APP.processEvents()
print("calls:", calls)
print("after clicking Run: session range =", (s.reference_index, s.last_index),
      "| result =", s.result, "| status bar:", repr(window.statusBar().currentMessage()))
close(window)
