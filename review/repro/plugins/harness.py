"""Shared probe harness: a headless session with an injected analytic TrackerResult."""
import os, sys, tempfile
import numpy as np
from app.plugins import loader
loader.ensure_package()
from app.core.result import TrackerResult
from app.plugins.testing import make_sequence
from app.scripting import Session


def session_with_result(coords, valid, reference=2, n_total=8, names=None):
    """coords (N, P, 2), valid (N, P) bool; frames reference..reference+N-1 of an n_total sequence."""
    folder = tempfile.mkdtemp(prefix="probe_seq_")
    paths = make_sequence(folder, n_frames=n_total)
    if names is not None:
        new = []
        for p, n in zip(paths, names):
            q = os.path.join(folder, n)
            os.replace(p, q)
            new.append(q)
        paths = new
    s = Session()
    s.load_sequence(paths, folder)
    N, P = coords.shape[:2]
    s.set_frame_range(reference, reference + N - 1)
    s.set_roi_rectangle(1, 1, 300, 230)
    s.detect_corners(maxCorners=10)   # some seeds, so the state has work; replaced below
    status = valid.astype(np.uint8)
    r = TrackerResult(reference, reference + N - 1, coords.astype(np.float32), status,
                      np.zeros((N, P), np.float32), coords.astype(np.float32), status,
                      np.zeros((N, P), np.float32), np.zeros(P, np.float32), np.zeros(P, np.float32))
    st = s.state
    st.features = coords[0].astype(np.float32)
    st.result = r
    st.active_mask = np.ones(P, bool)
    st.undo_stack = []
    st.touch()
    return s


def grid(nx=8, ny=6, x0=50, y0=40, step=20):
    xs, ys = np.meshgrid(np.arange(nx) * step + x0, np.arange(ny) * step + y0)
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
