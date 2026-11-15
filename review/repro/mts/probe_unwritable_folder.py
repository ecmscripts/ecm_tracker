"""Probe: an experiment root where mts_uniaxial_project/ cannot be created (simulated read-only
data: a FILE occupies the folder name). The load succeeds 'in memory' with a warning, but every
reference command then fails, so the workflow can never get past step 4."""
import common  # noqa: F401
import os
import tempfile

from app.scripting import Session
from tests.test_mts_uniaxial import make_mts_experiment
from plugins.mts_uniaxial import project_io
from plugins.mts_uniaxial.reference_algorithms import PREFORCE

exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_ro_"), n_frames=10)
with open(project_io.project_dir(exp["root"]), "w") as f:
    f.write("not a folder")

s = Session()
warnings = []
s.plugins.set_handlers(warning=lambda pid, msg: warnings.append(msg.splitlines()[0]),
                       status=lambda msg, t=0: None)
mts = s.plugin("mts_uniaxial")
mts.load_experiment(exp["root"], resume=False)
print("load: completed_through =", mts.state.completed_through, "| warnings:", warnings)
for name, call in (("detect_reference", lambda: mts.detect_reference(PREFORCE, preforce=0.2)),
                   ("set_reference", lambda: mts.set_reference(3))):
    try:
        call()
        print(name, "OK")
    except Exception as exc:
        print(name, "->", type(exc).__name__, str(exc).replace("\n", " ")[:120])
print("after: completed_through =", mts.state.completed_through,
      "| core range:", (s.reference_index, s.last_index))
