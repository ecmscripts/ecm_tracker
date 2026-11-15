"""Coalesced set_frame_range recording drops a destructive intermediate reference move.

GUI flow: the user moves the reference bracket away (ROI + seeds are cleared), moves it back,
then clicks seed points.  The recorder collapses both range edits into the last one, which is a
no-op on replay, so the old seeds survive on replay and the tracked/exported points differ.
"""
import os
import sys
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session
from app.scripting.runner import run_script

tmp = tempfile.mkdtemp(prefix="coalesce-")
folder = os.path.join(tmp, "seq")
make_sequence(folder, n_frames=6)

s = Session()
s.open_directory(folder)
last = s.n_images - 1
rec = s.start_recording()
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_grid(spacing_x=20, spacing_y=20)
print("seeds after grid:", s.n_seeds)
# GUI: bracket released at reference=2, then released back at 0 (MainWindow passes both bounds)
s.set_frame_range(2, last)
print("after moving reference away: seeds =", s.n_seeds, "roi =", s.roi_corners != [])
s.set_frame_range(0, last)
# GUI: Add Points tool clicks
s.add_seed(100.0, 100.0)
s.add_seed(150.0, 120.0)
print("GUI seeds before tracking:", s.n_seeds)
s.track()
gui_points = s.n_points
s.stop_recording()
script = rec.script()
print("---- recorded macro ----")
print(rec.body())
print("------------------------")
path = os.path.join(tmp, "macro.py")
with open(path, "w", encoding="utf-8") as fh:
    fh.write(script)
replay = Session()
replay.open_directory(folder)
run_script(path, session=replay)
print("GUI tracked points   :", gui_points)
print("Replay tracked points:", replay.n_points)
print("DIVERGED" if gui_points != replay.n_points else "same")
