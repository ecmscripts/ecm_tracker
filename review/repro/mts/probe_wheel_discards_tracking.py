"""Probe: one mouse-wheel notch over the 'Reference frame (override)' spin box (e.g. while
scrolling the long, scrollable MTS window) calls set_reference immediately: the core's tracking
result, ROI and seeds are discarded and trackers.npz is deleted, with no confirmation.
The same happens over the force-channel combo box and the crop sliders (reference + saved
tracking wiped)."""
import common  # noqa: F401
import os
import tempfile

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from tests.test_mts_uniaxial import _app, _main_window, make_mts_experiment
from tests.windows import close_discarding
from app.plugins import PluginContext
from plugins.mts_uniaxial import project_io
from plugins.mts_uniaxial.reference_algorithms import PREFORCE
from plugins.mts_uniaxial.window import MtsUniaxialWindow

app = _app()
w = _main_window()
mts = w.session.plugin("mts_uniaxial")
exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_wheel_"), n_frames=10)
mts.load_experiment(exp["root"], resume=False)
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
w.session.set_roi_rectangle(60, 50, 240, 180)
w.session.detect_corners(maxCorners=100)
w.session.track()
win = MtsUniaxialWindow(PluginContext(w, "mts_uniaxial"), mts)
win.show()
trackers = os.path.join(project_io.project_dir(exp["root"]), "trackers.npz")


def report(tag):
    print(f"{tag:<34} ref={mts.state.ref_image_global} done={mts.state.completed_through} "
          f"core_range={(w.session.reference_index, w.session.last_index)} "
          f"has_result={w.session.has_result} trackers.npz={os.path.isfile(trackers)} "
          f"unsaved={w.session.has_unsaved_changes}")


def wheel(widget, notches=-1):
    pos = QPointF(widget.width() / 2, widget.height() / 2)
    ev = QWheelEvent(pos, QPointF(widget.mapToGlobal(pos.toPoint())), QPoint(0, 0),
                     QPoint(0, 120 * notches), Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, ev)
    app.processEvents()


report("tracked:")
wheel(win.ref_spin, +1)  # one notch while scrolling the panel
report("after 1 wheel notch on ref_spin:")

# Restore a tracked state, then one wheel notch over the force-channel combo and a crop slider.
mts.set_reference(2)
w.session.set_roi_rectangle(60, 50, 240, 180)
w.session.detect_corners(maxCorners=100)
w.session.track()
report("re-tracked:")
wheel(win.force_box, -1)
report("after 1 wheel notch on force_box:")
print("   force channel now:", mts.state.force_channel)
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)  # same range: tracking kept
report("re-detected (same range):")
wheel(win.crop_hi, -1)
report("after 1 wheel notch on crop_hi:")
print("   crop now:", (mts.state.crop_start, mts.state.crop_end))
win.dispose(); win.close(); close_discarding(w)
