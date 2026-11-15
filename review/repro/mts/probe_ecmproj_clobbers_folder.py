"""Probe: opening an older .ecmproj and changing only a specimen parameter overwrites the
experiment folder's (newer) MTS project manifest with the old experiment; the folder's newer
reference/crop is lost and its trackers.npz is orphaned (no longer resumable)."""
import common  # noqa: F401
import os
import tempfile

from app.scripting import Session
from tests.test_mts_uniaxial import make_mts_experiment
from plugins.mts_uniaxial import project_io
from plugins.mts_uniaxial.reference_algorithms import PREFORCE

exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_clobber_"), n_frames=10)
root = exp["root"]

a = Session()
ma = a.plugin("mts_uniaxial")
ma.load_experiment(root, resume=False)
ma.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
a.set_roi_rectangle(60, 50, 240, 180); a.detect_corners(maxCorners=80); a.track()
proj = a.save_project(a.default_project_path())
print("A (saved to .ecmproj): crop", (ma.state.crop_start, ma.state.crop_end), "ref", ma.state.ref_image_global)

b = Session()
mb = b.plugin("mts_uniaxial")
mb.load_experiment(root, resume=True)
mb.set_crop(30, mb.state.sensor.n_samples - 40)
mb.set_reference(4)
b.set_roi_rectangle(60, 50, 240, 180); b.detect_corners(maxCorners=80); b.track()
f = project_io.load_project(root)
print("B (newer folder work): crop", (f.crop_start, f.crop_end), "ref", f.ref_image_global,
      "completed", f.completed_through)

c = Session()
c.open_project(proj)
mc = c.plugin("mts_uniaxial")
mc.set_specimen(11.0, 0.5)  # only a material parameter
f = project_io.load_project(root)
print("C opened old .ecmproj, changed width only -> folder now: crop", (f.crop_start, f.crop_end),
      "ref", f.ref_image_global, "completed", f.completed_through,
      "| trackers.npz still on disk:", os.path.isfile(os.path.join(project_io.project_dir(root), "trackers.npz")))
c.detect_corners(maxCorners=60)  # re-seeding in session C clears C's (old) result ...
print("C re-seeds -> folder trackers.npz (session B's newer tracking) still on disk:",
      os.path.isfile(os.path.join(project_io.project_dir(root), "trackers.npz")))
