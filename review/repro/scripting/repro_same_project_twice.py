"""Two analyses can end up bound to one project file (Save As onto another open analysis's
project, or a script's open_project of a project that is already open). The workspace then
shows one analysis's data under the other's label/folder, and either save overwrites the other."""
import os
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session

tmp = tempfile.mkdtemp(prefix="twice-")
a = os.path.join(tmp, "exp_A"); make_sequence(a, n_frames=5, seed=1)
b = os.path.join(tmp, "exp_B"); make_sequence(b, n_frames=4, seed=2)

s = Session()
# --- Case 1: Save As the active analysis onto another open analysis's project ---------------
s.open_analysis(b)
s.set_roi_rectangle(60, 50, 240, 180); s.detect_corners(maxCorners=20); s.track()
pb = s.save_project(os.path.join(b, "exp_B.ecmproj"))
s.open_analysis(a)                      # B parked in its own project file
s.set_roi_rectangle(60, 50, 240, 180); s.detect_corners(maxCorners=50); s.track()
s.save_project(pb)                       # GUI Save As -> user picks B's project (confirms replace)
for info in s.analyses:
    print("listed:", info.label, "| project:", os.path.basename(info.project_path or "-"),
          "| frames:", info.n_frames)
s.switch_analysis(0)                     # back to "exp_B"
print("analysis labelled", s.analyses[s.active_analysis].label, "now holds",
      s.n_images, "frames from", os.path.basename(s.source_dir), "and", s.n_points, "points")
print("find by B's folder ->", s.analyses[s.find_analysis(b)].label)

# --- Case 2: a script opens a project that is already open as another analysis -------------
s2 = Session()
s2.open_analysis(b)                      # opens exp_B with its project
s2.open_analysis(a)
s2.open_project(pb)                      # replaces the active analysis's content (script API)
paths = [i.project_path for i in s2.analyses]
print("case 2 project paths:", [os.path.basename(p) if p else None for p in paths])
