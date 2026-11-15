import os, sys, tempfile, datetime, csv, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import session_with_result, grid
from app.plugins.testing import attach_engine
from plugins.pressure_strain.engine import PressureStrainEngine

t0 = datetime.datetime(2026, 1, 15, 10, 0).timestamp()
n_total = 8
names = [f"Image_{int((t0 + 10 * k) * 1000)}.png" for k in range(n_total)]
folder = tempfile.mkdtemp()
csv_path = os.path.join(folder, "pressure.csv")
with open(csv_path, "w", newline="") as f:
    f.write("Timestamp, Arduino_ms, Raw_mbar\n")
    start = datetime.datetime(2026, 1, 15, 9, 59, 50)
    for i in range(0, 120):   # 1 s rows, pressure = seconds since 10:00:00
        t = start + datetime.timedelta(seconds=i)
        f.write(f"{t:%Y-%m-%d %H:%M:%S}.000, {5000 + i * 1000}, {i - 10}\n")
ref = grid(); P = len(ref); N = 5; R = 2
coords = np.stack([ref @ np.diag([1 + 0.02 * t, 1 - 0.01 * t]).T for t in range(N)])
valid = np.ones((N, P), bool); valid[4, :P - 2] = False   # last frame: only 2 valid points -> NaN strain
s = session_with_result(coords, valid, reference=R, n_total=n_total, names=names)
eng = attach_engine(PressureStrainEngine, s, "pressure_strain")
print("covered frames:", eng.load_pressure(csv_path))
out = os.path.join(folder, "out.csv")
for mode in ("epsilon_1", "epsilon_2", "mean"):
    eng.export_csv(out, strain_mode=mode, zero_pressure=True)
    rows = list(csv.DictReader(open(out)))
    print(mode, [(r["frame_global"], r["pressure_mbar"], r["strain"], r["n_valid_points"]) for r in rows])
print("expected eps1 per cut: ", [0.02 * t for t in range(N)], "pressure(frame k) = 10*k, zeroed at k=2 -> 0,10,20,30,40")
