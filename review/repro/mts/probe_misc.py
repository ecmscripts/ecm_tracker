"""Misc probes: stale export generations, elastic-energy silent fallback, persist-failure gating."""
import common  # noqa: F401
import glob
import os
import tempfile

from app.scripting import Session, SessionError
from tests.test_mts_uniaxial import make_mts_experiment
from plugins.mts_uniaxial import project_io
from plugins.mts_uniaxial.reference_algorithms import ELASTIC_ENERGY, PREFORCE

exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_misc_"), n_frames=10)
root = exp["root"]
s = Session()
s.plugins.set_handlers(status=lambda m, t=0: print("   [status]", m.splitlines()[0]),
                       warning=lambda pid, m: print("   [warning]", m.splitlines()[0]))
mts = s.plugin("mts_uniaxial")
mts.load_experiment(root, resume=False)
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
s.set_roi_rectangle(60, 50, 240, 180); s.detect_corners(maxCorners=80); s.track()
paths = mts.export_aligned()
s.remove_points([int(s.point_ids()[0])])  # cleanup: invalidates the export
pdir = project_io.project_dir(root)
print("1) after cleanup: manifest export_generation =", mts.state.export_generation,
      "| export folders on disk:", [os.path.basename(p) for p in glob.glob(os.path.join(pdir, "export-*"))],
      "| stale aligned_data.csv still present:", os.path.isfile(paths[2]))

# 2) Elastic-energy on a short window: returns index 0 -> reference = search start, no error.
lo, hi = 100, 110
ref = mts.detect_reference(ELASTIC_ENERGY, search=(lo, hi))
print("2) elastic energy on an 11-sample window: ref_sensor_index =", mts.state.ref_sensor_index,
      "(== search start", lo, ") ref frame", ref, "| no error raised")

# 3) trackers.npz cannot be written (a folder of that name): engine silently degrades to REFERENCE
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
s.set_roi_rectangle(60, 50, 240, 180); s.detect_corners(maxCorners=80)
tp = os.path.join(pdir, "trackers.npz")
if os.path.isfile(tp):
    os.remove(tp)
os.makedirs(tp)
s.track()
print("3) has_result:", s.has_result, "| ready (plots work):", mts.ready,
      "| completed_through:", mts.state.completed_through)
try:
    mts.export_aligned()
except SessionError as exc:
    print("   export_aligned ->", exc)
