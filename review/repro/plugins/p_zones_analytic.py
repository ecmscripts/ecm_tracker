import os, sys, tempfile, csv
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import session_with_result, grid
from app.plugins.testing import attach_engine
from plugins.affine_zones.engine import AffineZonesEngine

ref = grid()
P = len(ref)
N = 5
F_true = [np.array([[1 + 0.05 * t, 0.0], [0.0, 1 - 0.02 * t]]) for t in range(N)]
coords = np.stack([ref @ F.T + [3 * t, 1 * t] for t, F in enumerate(F_true)])
valid = np.ones((N, P), bool)
outliers = [5, 17, 30]
for o in outliers:
    coords[2:, o] += [15.0, -12.0]
lost = 40
valid[3:, lost] = False
coords[3:, lost] = coords[2, lost]
s = session_with_result(coords, valid, reference=2)
eng = attach_engine(AffineZonesEngine, s, "affine_zones")
# remove a few points first so A != P
s.remove_points([0, 1, 2])
z = eng.add_zone([(40, 30), (200, 30), (200, 150), (40, 150)])
st = eng.stretches(6)[0]
print("lambda at global 6:", st.lambda_1, st.lambda_2, "expected", 1.2, 0.92, "n", st.n_points)
prev = eng.ransac_preview(z, frame=6, sample_size=3, reproj=1.0)
ids = s.state.active_mask.nonzero()[0]
print("preview outlier ids:", ids[prev[0][~prev[1]]])
dropped = eng.apply_ransac(z, frame=6, sample_size=3, reproj=1.0)
print("dropped", dropped, "now inactive:", np.flatnonzero(~s.state.active_mask))
st = eng.stretches(6)[0]
print("after ransac lambda:", round(st.lambda_1, 6), round(st.lambda_2, 6))
ser = eng.series()
print("series frames", ser.frame_indices, "l1", np.round(ser.lambda_1[0], 4))
out = os.path.join(tempfile.mkdtemp(), "z.csv")
eng.export_csv(out)
rows = list(csv.reader(open(out)))
print(rows[0]); [print(r) for r in rows[1:]]
