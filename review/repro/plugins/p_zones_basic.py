"""Probe affine zones engine edge cases on a synthetic session."""
import os, tempfile, traceback
import numpy as np
from app.plugins.testing import synthetic_session, attach_engine
from app.plugins import loader; loader.ensure_package()
from plugins.affine_zones.engine import AffineZonesEngine

s = synthetic_session(n_frames=6)
z = attach_engine(AffineZonesEngine, s, "affine_zones")
z.add_zone([(60, 50), (240, 50), (240, 180), (60, 180)])
print("n_active", s.state.active_mask.sum(), "frames", s.state.result.n_frames)
st = z.stretches(s.last_index)
print("stretch at last:", st[0].lambda_1, st[0].lambda_2, st[0].n_points)
# 1) export with every point removed
s.remove_points(list(range(s.state.result.n_points)))
out = os.path.join(tempfile.mkdtemp(), "z.csv")
try:
    z.export_csv(out)
    print("export with 0 active points ->", open(out).read().splitlines())
except Exception as exc:
    print("export with 0 active points raised", type(exc).__name__, exc)
try:
    print("series with 0 active:", z.series())
except Exception as exc:
    traceback.print_exc()
