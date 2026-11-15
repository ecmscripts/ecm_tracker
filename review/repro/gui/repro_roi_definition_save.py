"""While an ROI is being (re)defined, the GUI keeps a temporary, incomplete ROI in the live state.
Console/editor code (or a plugin engine) that saves the project then writes the project WITHOUT
the real ROI and marks it saved; cancelling the definition restores the ROI in memory only."""
import os

from common import APP, close, make_window, tmpdir

from app.core import project_io

window, folder = make_window()
s = window.session
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=30)
APP.processEvents()
print("ROI before:", s.roi_corners[:2], "...")

window._begin_roi_definition("ngon")  # the user pressed n, then switched to the console
path = os.path.join(tmpdir("out"), "during_ngon.ecmproj")
outcome = window.scripting.execute_source(f"session.save_project(r'{path}')", "<console>")
print("script ok:", outcome.ok, outcome.error if not outcome.ok else "")
window._cancel_roi_definition()  # Esc
APP.processEvents()
print("live ROI after Esc:", s.roi_corners[:2], "... | unsaved changes:", s.has_unsaved_changes)
print("ROI stored in the saved project:", project_io.read_manifest(path)["roi"])
close(window)
