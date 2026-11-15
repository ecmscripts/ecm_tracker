"""Probe: dismissing the 'Resume project?' question with Esc (or the window close button)
answers No = 'start fresh (overwrite)', which wipes the saved reference and trackers.npz."""
import common  # noqa: F401  (sys.path + env)
import os
import tempfile

from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from tests.test_mts_uniaxial import _app, _main_window, make_mts_experiment
from tests.windows import close_discarding
from app.plugins import PluginContext
from plugins.mts_uniaxial import project_io
from plugins.mts_uniaxial.reference_algorithms import PREFORCE

app = _app()
w = _main_window()
mts = w.session.plugin("mts_uniaxial")
exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_esc_"), n_frames=10)
mts.load_experiment(exp["root"], resume=False)
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
w.session.set_roi_rectangle(60, 50, 240, 180)
w.session.detect_corners(maxCorners=100)
w.session.track()
pdir = project_io.project_dir(exp["root"])
print("before: completed_through =", mts.state.completed_through,
      "| trackers.npz exists:", os.path.isfile(os.path.join(pdir, "trackers.npz")),
      "| reference.json exists:", os.path.isfile(os.path.join(pdir, "reference.json")))
w.session.save_project(w.session.default_project_path())  # nothing unsaved -> no confirm box

from plugins.mts_uniaxial.window import MtsUniaxialWindow
win = MtsUniaxialWindow(PluginContext(w, "mts_uniaxial"), mts)
win.show()
win._set_root_candidate(exp["root"])

seen = []


def press_escape():
    box = QApplication.activeModalWidget()
    if isinstance(box, QMessageBox):
        seen.append(box.text().splitlines()[0])
        QTest.keyClick(box, Qt.Key.Key_Escape)
    else:
        QTimer.singleShot(20, press_escape)


QTimer.singleShot(50, press_escape)
win._on_load()  # the user dismisses the question with Esc, intending to cancel
print("dialog seen:", seen)
print("after: completed_through =", mts.state.completed_through,
      "| trackers.npz exists:", os.path.isfile(os.path.join(pdir, "trackers.npz")),
      "| reference.json exists:", os.path.isfile(os.path.join(pdir, "reference.json")),
      "| core has_result:", w.session.has_result)
win.dispose()
win.close()
close_discarding(w)
