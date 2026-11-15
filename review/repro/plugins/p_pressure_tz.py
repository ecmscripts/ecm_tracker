"""Same images (epoch-ms names) + same logger CSV give different per-frame pressures depending on
the time zone of the computer that opens them; no error is raised."""
import os, sys, tempfile, datetime
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import session_with_result, grid
from app.plugins.testing import attach_engine
from plugins.pressure_strain.engine import PressureStrainEngine

print("TZ =", os.environ.get("TZ"))
# Acquisition in Central Europe (UTC+1 in January): frame k captured at 09:00 UTC + 30 min * k.
t0_utc = datetime.datetime(2026, 1, 15, 9, 0, tzinfo=datetime.timezone.utc).timestamp()
n_total = 8
names = [f"Image_{int((t0_utc + 1800 * k) * 1000)}.png" for k in range(n_total)]
# Logger CSV written on the same lab PC: Timestamp = LOCAL wall clock (CET = UTC+1),
# one row per minute from 09:30 to 14:30 local, pressure = minutes since 09:00 local.
folder = tempfile.mkdtemp()
csv_path = os.path.join(folder, "pressure.csv")
with open(csv_path, "w", newline="") as f:
    f.write("Timestamp,Arduino_ms,Raw_mbar\n")
    start_local = datetime.datetime(2026, 1, 15, 9, 30)
    for i in range(0, 301):
        t = start_local + datetime.timedelta(minutes=i)
        f.write(f"{t:%Y-%m-%d %H:%M:%S}.000,{i * 60000},{30 + i}\n")

ref = grid(); P = len(ref); N = 5
coords = np.stack([ref * [1 + 0.01 * t, 1] for t in range(N)])
s = session_with_result(coords, np.ones((N, P), bool), reference=2, n_total=n_total, names=names)
eng = attach_engine(PressureStrainEngine, s, "pressure_strain")
eng.load_pressure(csv_path)
series = eng.plot_series()
print("frames", series.global_indices.tolist())
print("pressure_mbar", series.pressure_mbar.tolist())
print("(correct, acquisition-zone values: frame k -> 60 + 30*k minutes -> [120, 150, 180, 210, 240])")
