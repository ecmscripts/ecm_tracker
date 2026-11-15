"""The pressure plugin's project state stores only the CSV path: a changed CSV is silently re-read
when the project is opened again (no hash check, no warning)."""
import os, sys, tempfile, datetime, logging
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from harness import session_with_result, grid
from app.plugins.testing import attach_engine
from app.scripting import Session
from plugins.pressure_strain.engine import PressureStrainEngine

warnings = []
t0 = datetime.datetime(2026, 1, 15, 10, 0).timestamp()  # local
n_total = 8
names = [f"Image_{int((t0 + 60 * k) * 1000)}.png" for k in range(n_total)]
folder = tempfile.mkdtemp()
csv_path = os.path.join(folder, "pressure.csv")

def write_csv(scale):
    with open(csv_path, "w", newline="") as f:
        f.write("Timestamp,Arduino_ms,Raw_mbar\n")
        start = datetime.datetime(2026, 1, 15, 9, 55)
        for i in range(0, 20):
            t = start + datetime.timedelta(minutes=i)
            f.write(f"{t:%Y-%m-%d %H:%M:%S}.000,{i * 60000},{scale * (1000 + i)}\n")

write_csv(1)
ref = grid(); P = len(ref); N = 5
coords = np.stack([ref * [1 + 0.01 * t, 1] for t in range(N)])
s = session_with_result(coords, np.ones((N, P), bool), reference=2, n_total=n_total, names=names)
eng = attach_engine(PressureStrainEngine, s, "pressure_strain")
eng.load_pressure(csv_path)
print("saved state:", eng.project_state())
print("before:", eng.plot_series().pressure_mbar.tolist(), eng.pressure.source_sha256[:12])
proj = s.save_project(os.path.join(folder, "p.ecmproj"))
write_csv(2)   # the CSV is replaced/edited after the project was saved
fresh = Session()
fresh.plugins.set_handlers(warning=lambda pid, msg: warnings.append(msg))
eng2 = attach_engine(PressureStrainEngine, fresh, "pressure_strain")
fresh.open_project(proj)
print("after reopen:", eng2.plot_series().pressure_mbar.tolist(), eng2.pressure.source_sha256[:12])
print("warnings:", warnings, "unsaved:", fresh.has_unsaved_changes)
