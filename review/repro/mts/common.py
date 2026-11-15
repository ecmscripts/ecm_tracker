"""Shared setup for the MTS review probes (run from the repo root with uv run python <probe>)."""
import os
import sys
import tempfile

REPO = r"C:\Users\raulh\software\ecm_tracker"
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="mts_probe_cfg_")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SCRATCH = os.path.dirname(os.path.abspath(__file__))


def tmpdir(prefix):
    return tempfile.mkdtemp(prefix=prefix)
