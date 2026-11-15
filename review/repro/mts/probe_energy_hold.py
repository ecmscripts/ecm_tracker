"""Probe: the elastic-energy reference on a curve that starts with a displacement hold (identical
displacement readings, common before the ramp) vs the same curve without the hold."""
import common  # noqa: F401
import warnings

import numpy as np

from plugins.mts_uniaxial.reference_algorithms import _elastic_energy_index, elastic_energy_minimum

rng = np.random.default_rng(0)
u_ramp = np.linspace(0.0, 2.0, 400)
f_ramp = np.where(u_ramp < 0.5, 0.02 * u_ramp, 0.01 + 3.0 * (u_ramp - 0.5)) + rng.normal(0, 0.005, 400)
print("ramp only        :", elastic_energy_minimum(u_ramp, f_ramp), "of", u_ramp.size)

hold = 120
u = np.concatenate([np.zeros(hold), u_ramp])
f = np.concatenate([rng.normal(0, 0.005, hold), f_ramp])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    idx = elastic_energy_minimum(u, f)
print("hold + ramp      :", idx, "of", u.size, "| numpy warnings:", sorted({str(w.message)[:40] for w in caught}))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _elastic_energy_index(u, f)
except Exception as exc:
    print("internal failure :", type(exc).__name__, str(exc)[:90])

print("--- clean slack-then-linear (AUDIT M4 'works' case)")
f2 = np.maximum(0.0, 3.0 * (u_ramp - 0.5))
print("ramp only        :", elastic_energy_minimum(u_ramp, f2), "of", u_ramp.size, "(u = 0.5 at index ~100)")
u3 = np.concatenate([np.zeros(hold), u_ramp]); f3 = np.concatenate([np.zeros(hold), f2])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print("hold + ramp      :", elastic_energy_minimum(u3, f3), "of", u3.size, "(u = 0.5 at index ~220)")
    try:
        _elastic_energy_index(u3, f3)
    except Exception as exc:
        print("internal failure :", type(exc).__name__, str(exc)[:90])
# quantized displacement readings (e.g. 1 um resolution) without any hold
uq = np.round(u_ramp, 2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    print("quantized 0.01 mm:", elastic_energy_minimum(uq, f2), "of", uq.size)
