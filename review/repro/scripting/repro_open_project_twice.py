"""A script's open_project() of a project that is already open as another analysis: both entries
are bound to the same file; saving the one overwrites the other's unsaved/parked work."""
import os
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session

tmp = tempfile.mkdtemp(prefix="twice2-")
a = os.path.join(tmp, "exp_A"); make_sequence(a, n_frames=5, seed=1)
b = os.path.join(tmp, "exp_B"); make_sequence(b, n_frames=4, seed=2)

setup = Session()
setup.open_directory(b)
setup.set_roi_rectangle(60, 50, 240, 180); setup.detect_corners(maxCorners=20); setup.track()
pb = setup.save_project(os.path.join(b, "exp_B.ecmproj"))

s = Session()
s.open_analysis(b)                 # exp_B with its project
s.remove_points([0, 1, 2])         # unsaved cleanup in exp_B
s.open_analysis(a)                 # exp_B parked (scratch, unsaved)
s.open_project(pb)                 # script: replaces the active analysis's content
for info in s.analyses:
    print("entry:", info.label, "| project:", os.path.basename(info.project_path or "-"),
          "| unsaved:", info.unsaved, "| active points:", info.n_active)
s.save_all_projects()              # both are saved to the same file; last writer wins
print("file now holds active =", __import__("app.core.project_io", fromlist=["x"]).read_manifest(pb)["summary"])
