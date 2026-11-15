"""Affine zone with 6 points, RANSAC with the dialog/engine default sample_size=6: one real outlier
(point 4) plus a GOOD point (1) are removed."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import session_with_result
from app.plugins.testing import attach_engine
from plugins.affine_zones.engine import AffineZonesEngine

src = np.array([[100, 100], [140, 100], [100, 140], [140, 140], [120, 120], [110, 130]], float)
N = 3
coords = np.stack([src * [1 + 0.05 * t, 1.0] for t in range(N)])
coords[1:, 4] += [12.0, -12.0]
s = session_with_result(coords, np.ones((N, 6), bool), reference=2)
eng = attach_engine(AffineZonesEngine, s, "affine_zones")
z = eng.add_zone([(90, 90), (150, 90), (150, 150), (90, 150)])
print("dropped:", eng.apply_ransac(z), "removed point ids:", np.flatnonzero(~s.state.active_mask).tolist(),
      "(true outlier: [4])")
