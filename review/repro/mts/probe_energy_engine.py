"""Probe (end to end): detect_reference with the elastic-energy method on an experiment whose
crop starts with a displacement hold. The fit's initial guess is non-finite (np.gradient over
repeated displacement values), the routine returns 0, and the engine silently sets the reference
at the first sample of the search window (no error, no warning)."""
import common  # noqa: F401
import tempfile
import warnings

import numpy as np

from app.scripting import Session
from tests.test_mts_uniaxial import _write_sensor, make_mts_experiment
from plugins.mts_uniaxial import sync
from plugins.mts_uniaxial.reference_algorithms import ELASTIC_ENERGY

exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_energy_"), n_frames=10)
hold, k = 120, 520
ts = np.linspace(0.0, 0.9, k)
u_ramp = np.linspace(0.0, 2.0, k - hold)
u = np.concatenate([np.zeros(hold), u_ramp])           # clamp A + clamp B (B = 0)
f = np.concatenate([np.zeros(hold), np.maximum(0.0, 3.0 * (u_ramp - 0.5))])
_write_sensor(exp["sensor_file"], [ts, u, f, np.zeros(k), f],
              ["Time", "Achse-2 Weg", "Achse-2 Kraft Filter", "Achse-4 Weg", "Achse-4 Kraft Filter"],
              ["Sec", "mm", "N", "mm", "N"])

s = Session()
msgs = []
s.plugins.set_handlers(status=lambda m, t=0: msgs.append(m), warning=lambda p, m: msgs.append("WARN " + m))
mts = s.plugin("mts_uniaxial")
mts.load_experiment(exp["root"], resume=False)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ref = mts.detect_reference(ELASTIC_ENERGY)  # default search window = whole crop
st = mts.state
disp = sync.composite_displacement(st.sensor)
print("detected ref_sensor_index:", st.ref_sensor_index, "| displacement there:", disp[st.ref_sensor_index],
      "| frame", ref, "| expected onset near sensor index", hold + int(np.argmin(abs(u_ramp - 0.5))))
print("messages:", msgs[-1:])
