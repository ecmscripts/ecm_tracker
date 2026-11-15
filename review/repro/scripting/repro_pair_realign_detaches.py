"""Re-aligning an image pair that was opened from its project detaches the analysis from that
project: project_path becomes None, its key/origin is dropped, and Save (default path) writes a
new '-2' file next to the old project, which keeps the old alignment."""
import os
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session

tmp = tempfile.mkdtemp(prefix="pair-")
paths = make_sequence(os.path.join(tmp, "imgs"), n_frames=2)

s = Session()
s.open_image_pair(paths[0], paths[1], translation=(2, 1))
project = s.save_project(s.default_project_path())
print("saved pair project      :", os.path.basename(project))

s2 = Session()
s2.open_analysis(project)
print("opened, project_path    :", os.path.basename(s2.project_path), "| key:", os.path.basename(s2.analyses[0].key))
s2.set_pair_alignment(translation=(3, 1))      # GUI: Adjust Pair Alignment -> geometry change
print("after realign, project  :", s2.project_path, "| key:", s2.analyses[0].key,
      "| unsaved:", s2.has_unsaved_changes)
print("Ctrl+S would write to   :", os.path.basename(s2.default_project_path()))
print("find_analysis(project)  :", s2.find_analysis(project))
