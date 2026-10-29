"""SDK-only fixtures for plugin tests (Qt-free; no MainWindow knowledge required).

* :func:`sample_tracks` / :class:`FakeContext` — pure calculation tests on a tiny snapshot.
* :func:`synthetic_session` — a headless :class:`~app.scripting.Session` with a synthetic speckle
  sequence (known per-frame translation), seeded and tracked: the real host, minus the GUI.
* :func:`attach_engine` — your plugin's engine bound to such a session (what
  ``session.plugin(<id>)`` returns in the app), to test its commands headless.
* :func:`replay` — run a recorded macro on a fresh session, to prove the recording reproduces
  the result (the headless analogue of replaying a GUI macro with ``tracker --run``).
"""
import os
import tempfile

import numpy as np

from app.plugins.base import TrackingSnapshot


def sample_tracks():
    """Three frames/four points: identity, 20% x stretch, then one failed track."""
    ref = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=np.float32)
    coords = np.stack([ref, ref * [1.2, 1], ref * [1.3, 1]])
    valid = np.ones((3, 4), dtype=bool)
    valid[2, 3] = False
    coords[2, 3] = coords[1, 3]
    arrays = [np.arange(5, 8), np.arange(4), coords, valid, np.zeros((3, 4))]
    for value in arrays:
        value.setflags(write=False)
    return TrackingSnapshot(1, *arrays, "photometric", 5, 7)


class FakeContext:
    """Read-only fixture for calculation tests, NOT a replacement Qt lifecycle emulator."""
    def __init__(self, snapshot=None):
        self.snapshot = snapshot

    def tracks(self, active_only=True):
        return self.snapshot

    @property
    def revision(self):
        return self.snapshot.revision if self.snapshot is not None else 0


def make_sequence(out_dir, n_frames=12, w=320, h=240, dx=2.0, dy=1.0, seed=0):
    """Write ``n_frames`` PNGs of a random speckle pattern translated by ``(dx, dy)`` px per frame
    (a feature at ``(x, y)`` in frame 0 is at ``(x + t*dx, y + t*dy)`` in frame ``t``). Returns
    the paths in frame order."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    margin = int(max(abs(dx), abs(dy)) * n_frames) + 20
    bw, bh = w + 2 * margin, h + 2 * margin
    base = np.full((bh, bw, 3), 40, np.uint8)
    for _ in range(600):
        x = int(rng.integers(0, bw))
        y = int(rng.integers(0, bh))
        sz = int(rng.integers(4, 20))
        color = int(rng.integers(60, 255))
        cv2.rectangle(base, (x, y), (x + sz, y + sz), (color, color, color), -1)
    paths = []
    for t in range(n_frames):
        m = np.float32([[1, 0, margin + dx * t], [0, 1, margin + dy * t]])
        frame = cv2.warpAffine(base, m, (w, h))
        path = os.path.join(out_dir, f"img_{t}.png")
        cv2.imwrite(path, frame)
        paths.append(path)
    return paths


def synthetic_session(n_frames: int = 6, *, dx: float = 2.0, dy: float = 1.0, folder=None,
                      track: bool = True, max_corners: int = 150):
    """A headless session on a synthetic sequence (see :func:`make_sequence`): loaded, with a
    rectangular ROI, Shi-Tomasi seeds and — unless ``track=False`` — a tracking result."""
    from app.scripting import Session

    folder = tempfile.mkdtemp(prefix="ecm_plugin_test_") if folder is None else folder
    make_sequence(folder, n_frames=n_frames, dx=dx, dy=dy)
    session = Session()
    session.open_directory(folder)
    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=max_corners)
    if track:
        session.track()
    return session


def attach_engine(engine_cls, session=None, plugin_id: str = "plugin"):
    """Your engine bound to ``session`` (default: a new headless one) under ``plugin_id`` — the
    object ``session.plugin(plugin_id)`` then returns, exactly as in the app. Its commands are
    recorded as ``session.plugin('<plugin_id>').<command>(...)``."""
    if session is None:
        from app.scripting import Session

        session = Session()
    return session.plugins._attach(plugin_id, engine_cls)


def replay(script: str, session):
    """Run ``script`` (``recorder.script()`` of a recorded macro) against ``session``, as
    ``tracker --run`` would. Attach the engines the macro uses first (:func:`attach_engine`) when
    they are not in the plugins folder. Returns the script's globals."""
    from app.scripting import run_script

    fd, path = tempfile.mkstemp(prefix="ecm_macro_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(script)
        return run_script(path, session=session)
    finally:
        os.remove(path)


__all__ = ["FakeContext", "attach_engine", "make_sequence", "replay", "sample_tracks",
           "synthetic_session"]
