"""Probe: load_experiment(root, sensor=<another file>, resume=True) parses and validates the
selected file, then silently resumes with the project's OLD sensor file; the exported force is
the old data. A required-but-missing default path also blocks a resume that would succeed."""
import common  # noqa: F401
import os
import shutil
import tempfile

import numpy as np

from app.scripting import Session, SessionError
from tests.test_mts_uniaxial import make_mts_experiment
from plugins.mts_uniaxial.reference_algorithms import PREFORCE

exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_resume_sel_"), n_frames=10)
s = Session()
mts = s.plugin("mts_uniaxial")
mts.load_experiment(exp["root"], resume=False)
mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)

# The user fixes the sensor data in a new file (forces doubled) and selects it.
corrected = os.path.join(exp["root"], "mts", "specimen_corrected.dat")
with open(exp["sensor_file"]) as f:
    lines = f.read().splitlines()
out = lines[:5]
for line in lines[5:]:
    c = line.split("\t")
    c[2] = f"{float(c[2]) * 2:.6g}"
    c[4] = f"{float(c[4]) * 2:.6g}"
    out.append("\t".join(c))
with open(corrected, "w") as f:
    f.write("\n".join(out) + "\n")

s2 = Session()
m2 = s2.plugin("mts_uniaxial")
resumed = m2.load_experiment(exp["root"], sensor="mts/specimen_corrected.dat", resume=True)
print("resumed:", resumed)
print("selected sensor : mts/specimen_corrected.dat")
print("used sensor file:", os.path.relpath(m2.state.sensor_file, exp["root"]))
print("max force used  :", float(m2.state.sensor.force_a.max()), "(corrected file max:",
      float(np.loadtxt(corrected, skiprows=5)[:, 2].max()), ")")

# The opposite: the project used a non-default sensor; the default path does not exist.
exp2 = make_mts_experiment(tempfile.mkdtemp(prefix="mts_resume_sel2_"), n_frames=10)
alt = os.path.join(exp2["root"], "mts", "run1.dat")
shutil.move(exp2["sensor_file"], alt)
s3 = Session()
s3.plugin("mts_uniaxial").load_experiment(exp2["root"], sensor="mts/run1.dat", resume=False)
s4 = Session()
try:
    s4.plugin("mts_uniaxial").load_experiment(exp2["root"], resume=True)  # window default path
    print("resume with default sensor path: OK")
except SessionError as exc:
    print("resume with default sensor path FAILED:", str(exc).replace("\n", " "))
