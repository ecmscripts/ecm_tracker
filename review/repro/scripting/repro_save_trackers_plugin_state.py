"""save_trackers() on an untitled analysis marks everything saved -- including plugin project
state (affine zones) that a tracker .npz does not hold -- and deletes the crash-recovery copy.
Afterwards the session reports no unsaved changes, so the GUI closes/quits without asking and
the zones are gone."""
import os
import tempfile

os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg-")

from app.plugins.testing import make_sequence
from app.scripting.session import Session

tmp = tempfile.mkdtemp(prefix="savetrk-")
folder = os.path.join(tmp, "seq")
make_sequence(folder, n_frames=5)

s = Session()
s.storage_dir = lambda: os.path.join(tmp, "recovery")
os.makedirs(os.path.join(tmp, "recovery"))
s.open_directory(folder)
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=40)
s.track()
zones = s.plugin("affine_zones")
zones.add_all_points_zone()
print("zones defined                :", len(zones.zones))
s.checkpoint()
print("recovery copies before save  :", os.listdir(os.path.join(tmp, "recovery")))
print("unsaved before save_trackers :", s.has_unsaved_changes)

s.save_trackers(os.path.join(tmp, "trackers.npz"))
print("unsaved after save_trackers  :", s.has_unsaved_changes)
s.checkpoint()
print("recovery copies after save   :", os.listdir(os.path.join(tmp, "recovery")))

# What the tracker file can give back: load it into a fresh session.
fresh = Session()
fresh.open_directory(folder)
fresh.load_trackers(os.path.join(tmp, "trackers.npz"))
print("zones after reopening the saved trackers:", len(fresh.plugin("affine_zones").zones))
