"""Once frame 0 changes on disk (re-export, sync client touching the file), several GUI actions
fail without any message: the error escapes the Qt slot (printed to stderr, which is None under
pythonw.exe, the launcher's interpreter) or is swallowed by the canvas interaction dispatcher."""
import io
import logging
import os
import sys
import time
import traceback

from common import APP, close, make_window

from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

window, folder = make_window()
s = window.session
print("step: window", flush=True)
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=30)
s.track()
APP.processEvents()
s.set_current_frame(2)  # the user looks at frame 2 (frame 0 not in the canvas any more)
APP.processEvents()

print("step: tracked", flush=True)
# frame 0 is touched on disk (same pixels, new mtime) -> the sequence refuses to read it
path = os.path.join(folder, "img_0.png")
st = os.stat(path)
os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
s.state.sequence._cache.clear()

boxes = []
QMessageBox.critical = lambda *a, **k: boxes.append(a[2] if len(a) > 2 else a)
QMessageBox.warning = lambda *a, **k: boxes.append(a[2] if len(a) > 2 else a)

stderr = io.StringIO()
old = sys.stderr
sys.stderr = stderr
sys.excepthook = lambda *exc: stderr.write("UNCAUGHT: " + "".join(traceback.format_exception_only(*exc[:2])))
logging.getLogger().addHandler(logging.StreamHandler(stderr))
try:
    print("step: trigger", file=old, flush=True)
    # 1) Cleanup button
    window.cleanup_action.trigger()
    APP.processEvents()
    print("Cleanup dialog opened:", window._cleanup_dialog is not None, "| message boxes:", boxes)
    # 2) Point Manager button
    window.point_manager_action.trigger()
    APP.processEvents()
    pm = window._point_manager
    print("Point Manager rows:", None if pm is None else pm.table.rowCount(), "| message boxes:", boxes)
finally:
    sys.stderr = old
print("stderr captured (what pythonw would drop):\n  " + stderr.getvalue().strip().replace("\n", "\n  ")[:600])
# The file is restored (mtime back): the Manage button should work again.
os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
s.state.sequence._cache.clear()
window.point_manager_action.trigger()
APP.processEvents()
pm2 = window._point_manager
print("after restoring the file, Manage again: same stale dialog:", pm2 is pm,
      "| visible:", pm2.isVisible(), "| rows:", pm2.table.rowCount())
print("canvas interaction left installed:", type(window.canvas._interaction).__name__)
window.set_frame_range(1, s.last_index)  # a range change tears down the session UI
APP.processEvents()
print("after a range change, window._point_manager still set:", window._point_manager is not None)
close(window)
