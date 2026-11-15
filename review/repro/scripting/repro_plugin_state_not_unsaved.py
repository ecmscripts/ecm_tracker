"""Plugin project state made before any seed point exists never counts as unsaved work: no
quit/close prompt, no crash-recovery copy (checkpoint() drops it)."""
import os
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session

tmp = tempfile.mkdtemp(prefix="plugstate-")
folder = os.path.join(tmp, "seq"); make_sequence(folder, n_frames=5)
storage = os.path.join(tmp, "recovery"); os.makedirs(storage)

s = Session()
s.storage_dir = lambda: storage
s.open_analysis(folder)
zones = s.plugin("affine_zones")
zones.add_zone([(50, 50), (200, 50), (200, 150)])
zones.add_zone([(60, 160), (220, 160), (150, 220)])
print("zones:", len(zones.zones), "| content changed:", s.state.content_changed,
      "| has_unsaved_changes:", s.has_unsaved_changes,
      "| AnalysisInfo.unsaved:", s.analyses[s.active_analysis].unsaved)
s.checkpoint()
print("recovery copies:", os.listdir(storage))
