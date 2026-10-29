"""Checks for hot-swappable tracking algorithms (app.core.trackers).

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_trackers
The registry, pipeline and Session checks are Qt-free; the dialog check builds a real MainWindow.
"""
import os
import tempfile
from contextlib import contextmanager
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import cv2
import numpy as np

from app.core import settings, trackers
from app.core.image_sequence import ImageSequence, discover
from app.core.trackers import Param, TrackingAlgorithm
from app.core.tracking import DEFAULT_LK, track
from app.scripting import Session
from tests.synthetic import make_sequence

_APP = None


class Drift(TrackingAlgorithm):
    """Test algorithm: every point moves +0.5 px in x and y per step; point ``drop`` fails."""

    id = "test_drift"
    label = "Drift (test)"
    description = "Moves every point by half a pixel per frame."
    params = (Param("drop", -1, "drop point", -1, 1000),)

    def __init__(self):
        self.passes = []  # per pass: the `alive` mask each step received

    def start_pass(self, params):
        drop = int(params["drop"])
        seen = []
        self.passes.append(seen)

        def step(prev_gray, cur_gray, prev_pts, alive):
            seen.append(alive)
            status = np.ones(len(prev_pts), dtype=np.uint8)
            if drop >= 0:
                status[drop] = 0
            return prev_pts + 0.5, status, np.zeros(len(prev_pts), dtype=np.float32)

        return step


@contextmanager
def registered(algorithm=None):
    algorithm = algorithm or Drift()
    trackers.register(algorithm)
    try:
        yield algorithm
    finally:
        trackers.unregister(algorithm.id)


def _sequence_dir(n=6):
    d = tempfile.mkdtemp(prefix="seq_")
    make_sequence(d, n_frames=n, dx=2.0, dy=1.0)
    return d


def _seeds():
    return np.array([[100.0, 100.0], [150.0, 120.0], [180.0, 90.0]], dtype=np.float32)


def _session(folder):
    s = Session()
    s.open_directory(folder)
    s.set_seeds(_seeds())
    return s


# ---------------------------------------------------------------------- registry
def test_lk_is_the_registered_default():
    assert trackers.DEFAULT_METHOD == "lk"
    assert [a.id for a in trackers.available()][0] == "lk"
    lk = trackers.get("lk")
    assert lk.defaults == DEFAULT_LK and lk.settings_section == "lk"
    # Lenient validation: bad values fall back, unknown keys drop, numbers are coerced.
    assert lk.validate({"win_size": 31, "flags": 4, "epsilon": float("nan"), "bogus": 1}) == dict(
        DEFAULT_LK, win_size=31
    )
    assert lk.validate({"flags": 8.0, "max_iter": 3.5})["flags"] == 8
    assert lk.validate({"max_iter": 3.5})["max_iter"] == DEFAULT_LK["max_iter"]
    # Incremental stays the default (old settings, trackers and macros track as before); LK has
    # no "update when the match degrades" mode.
    assert DEFAULT_LK["reference"] == trackers.INCREMENTAL
    assert lk.validate({"reference": trackers.FIXED})["reference"] == trackers.FIXED
    assert lk.validate({"reference": trackers.AUTO})["reference"] == trackers.INCREMENTAL
    assert lk.error_kind(DEFAULT_LK) == "photometric"
    assert lk.error_kind(dict(DEFAULT_LK, flags=8)) == "min_eigenvalue"


def test_registry_rejects_bad_algorithms():
    def rejected(algorithm, error=ValueError):
        try:
            trackers.register(algorithm)
        except error:
            return True
        trackers.unregister(algorithm.id)
        return False

    assert rejected(object(), TypeError)

    class BadId(Drift):
        id = "not an id"

    class Reserved(Drift):
        id = "test_reserved"
        params = (Param("method", 1),)

    class Duplicate(Drift):
        id = "test_duplicate"
        params = (Param("a", 1), Param("a", 2))

    class BadDefault(Drift):
        id = "test_bad_default"
        params = (Param("a", 5, low=0, high=3),)

    for cls in (BadId, Reserved, Duplicate, BadDefault):
        assert rejected(cls()), cls.__name__
    assert rejected(trackers.get("lk").__class__())  # already registered; replace=True swaps
    for call in (lambda: trackers.get("nope"), lambda: trackers.unregister("lk")):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    with registered() as algorithm:
        replacement = Drift()
        trackers.register(replacement, replace=True)
        assert trackers.get(algorithm.id) is replacement
    assert not trackers.is_registered("test_drift")


# ---------------------------------------------------------------------- pipeline
def test_registered_algorithm_runs_through_the_pipeline():
    seq = ImageSequence(discover(_sequence_dir()))
    seeds = _seeds()
    with registered() as algorithm:
        result = track(seq, 1, 4, seeds, {"drop": 1}, method="test_drift")
    assert result.tracking_method == "test_drift"
    assert dict(result.tracking_params) == {"drop": 1}
    assert result.error_kind == "unknown" and result.win_size == 0
    # One fresh step per pass (forward, backward), each called once per transition.
    assert [len(seen) for seen in algorithm.passes] == [3, 3]
    forward = algorithm.passes[0]
    assert forward[0].all() and not forward[1][1] and forward[1][[0, 2]].all()
    # The pipeline keeps validity cumulative and freezes the dropped point.
    assert result.status_fw[:, 1].tolist() == [1, 0, 0, 0]
    assert np.all(result.coords_fw[:, 1] == seeds[1])
    assert np.allclose(result.coords_fw[3, 0], seeds[0] + 1.5)
    assert np.isinf(result.fb_mean_error[1]) and np.isfinite(result.fb_mean_error[0])


def test_lk_output_is_unchanged_by_the_registry():
    seq = ImageSequence(discover(_sequence_dir(8)))
    seeds = _seeds()
    a = track(seq, 0, 7, seeds, DEFAULT_LK)
    b = track(seq, 0, 7, seeds, DEFAULT_LK, method="lk")
    assert a.tracking_method == "lk" and a.win_size == DEFAULT_LK["win_size"]
    for name in ("coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
                 "fb_mean_error", "fb_max_error"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    # Ground truth: the synthetic sequence moves by (2, 1) px per frame.
    assert np.allclose(a.coords_fw[7] - seeds, (14.0, 7.0), atol=0.1)


# ---------------------------------------------------------------------- DIC
class _Frames(list):
    """An in-memory grayscale sequence (all `track` needs)."""

    def load_gray(self, index):
        return self[index]


def _speckle_spectrum(h=150, w=200, sigma=2.0, seed=1):
    """Spectrum of a band-limited random speckle: Fourier shifts of it are exact."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    return np.fft.fft2(rng.normal(size=(h, w))) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))


def _to_uint8(image, reference):
    lo, hi = reference.min(), reference.max()
    return np.clip((image - lo) / (hi - lo) * 220 + 20, 0, 255).astype(np.uint8)


def _translated_frames(steps):
    spectrum = _speckle_spectrum()
    h, w = spectrum.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    base = np.real(np.fft.ifft2(spectrum))
    return _Frames(
        _to_uint8(np.real(np.fft.ifft2(spectrum * np.exp(-2j * np.pi * (fx * dx + fy * dy)))), base)
        for dx, dy in steps
    )


def _dic_seeds():
    ys, xs = np.mgrid[40:111:14, 40:161:20]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)


def test_dic_measures_subpixel_translation():
    steps = [(0.37 * t, -0.23 * t) for t in range(5)]
    seeds = _dic_seeds()
    truth = np.array([seeds + np.float32(step) for step in steps])
    dic = trackers.get("dic")
    result = track(_translated_frames(steps), 0, 4, seeds, dic.defaults, method="dic")
    assert result.tracking_method == "dic" and result.error_kind == "photometric"
    assert result.win_size == 2 * dic.defaults["subset_radius"] + 1
    assert result.status_fw.all() and result.status_bw.all()
    error = np.linalg.norm(result.coords_fw - truth, axis=2)
    # B-spline interpolation; cubic convolution (Catmull-Rom) would be ~4x worse and fail this.
    assert error.mean() < 0.004 and error.max() < 0.015, (error.mean(), error.max())
    assert np.all(result.err_fw[1:] < 0.01)  # 1 - ZNCC of a near-perfect match
    assert np.all(result.fb_max_error < 0.05)


def test_dic_first_order_shape_follows_stretch():
    spectrum = _speckle_spectrum()
    base = np.real(np.fft.ifft2(spectrum))
    h, w = base.shape
    centre = np.array([w / 2, h / 2])
    seeds = _dic_seeds()
    frames, truth = _Frames(), []
    for t in range(6):
        a = np.array([[1 + 0.025 * t, 0.004 * t], [0.0, 1 - 0.01 * t]])  # up to 12.5 % stretch
        m = np.hstack([a, (centre - a @ centre)[:, None]])
        frames.append(_to_uint8(cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_CUBIC,
                                               borderMode=cv2.BORDER_REFLECT), base))
        truth.append(seeds @ a.T + (centre - a @ centre))
    truth = np.array(truth)
    params = trackers.get("dic").defaults

    def error(**overrides):
        result = track(frames, 0, 5, seeds, dict(params, **overrides), method="dic")
        assert result.status_fw.all()
        return np.linalg.norm(result.coords_fw - truth, axis=2)

    first_order = error()
    assert first_order.mean() < 0.03 and first_order.max() < 0.1, (first_order.mean(), first_order.max())
    assert error(shape=0).mean() > 4 * first_order.mean()  # rigid subsets cannot follow strain
    # Updating every frame drifts a little, but stays accurate; "update when ZNCC < 1" is the same.
    incremental = error(reference=2)
    assert incremental.mean() < 0.05
    assert np.allclose(error(reference=1, update_zncc=1.0), incremental)


def test_dic_loses_points_it_cannot_match():
    steps = [(1.4 * t, 0.6 * t) for t in range(4)]
    frames = _translated_frames(steps)
    for frame in frames:
        frame[60:110, 20:70] = 128  # textureless patch
    seeds = np.array([[100.3, 70.2],    # trackable
                      [45.0, 85.0],     # inside the flat patch
                      [8.0, 70.0],      # subset does not fit in the reference frame
                      [184.0, 40.0]],   # subset leaves the image at frame 3 (x + 10 > 197)
                     dtype=np.float32)
    params = dict(trackers.get("dic").defaults, subset_radius=10)
    result = track(frames, 0, 3, seeds, params, method="dic")
    assert result.status_fw[:, 0].all()
    assert result.status_fw[1:, 1:3].sum() == 0
    assert result.status_fw[-1, 3] == 0 and result.status_fw[1, 3] == 1
    for bad in ({}, dict(params, subset_radius=2), dict(params, shape=3), dict(params, min_zncc="x")):
        try:
            track(frames, 0, 3, seeds, bad, method="dic")
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


def test_lk_fixed_reference_does_not_drift():
    # Out and back: the last frame is the reference frame again, noise included.
    out = [(0.37 * t, -0.23 * t) for t in range(10)]
    steps = out + out[-2::-1]
    clean = _translated_frames(steps)
    rng = np.random.default_rng(1)
    noise = [rng.normal(0, 4, clean[0].shape) for _ in steps]
    noise[-1] = noise[0]
    frames = _Frames(np.clip(f + e, 0, 255).astype(np.uint8) for f, e in zip(clean, noise))
    seeds = _dic_seeds()
    last = len(steps) - 1

    def run(reference):
        result = track(frames, 0, last, seeds, dict(DEFAULT_LK, reference=reference))
        assert result.status_fw.all() and result.status_bw.all()
        return result

    incremental, fixed = run(trackers.INCREMENTAL), run(trackers.FIXED)
    assert np.array_equal(incremental.coords_fw, track(frames, 0, last, seeds, DEFAULT_LK).coords_fw)
    assert np.array_equal(fixed.coords_fw[1], incremental.coords_fw[1])  # same first transition
    assert dict(fixed.tracking_params)["reference"] == trackers.FIXED
    home = np.linalg.norm(fixed.coords_fw[-1] - seeds, axis=1)
    drift = np.linalg.norm(incremental.coords_fw[-1] - seeds, axis=1)
    # Incremental accumulates per-frame noise; the fixed reference finds the identical frame.
    assert home.max() < 0.002 and drift.mean() > 0.005, (home.max(), drift.mean())
    for bad in (trackers.AUTO, 5, "fixed"):
        try:
            track(frames, 0, 2, seeds, dict(DEFAULT_LK, reference=bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted reference={bad!r}")


# ---------------------------------------------------------------------- session
def test_session_selects_validates_and_records_the_method():
    folder = _sequence_dir()
    with registered():
        s = _session(folder)
        assert s.tracking_method == "lk" and "test_drift" in s.tracking_methods
        events = []
        s.add_listener(lambda kinds: events.append(set(kinds)))
        rec = s.start_recording()
        assert s.set_tracking_method("test_drift", drop=0) == {"drop": 0}
        assert s.tracking_method == "test_drift" and s.tracking_params == {"drop": 0}
        assert s.lk_params == DEFAULT_LK  # each algorithm keeps its own parameters
        s.set_tracking_method("test_drift", drop=0)  # no change -> no event
        assert events == [{"params"}]
        for bad, error in (({"drop": "x"}, ValueError), ({"drop": 0.5}, ValueError),
                           ({"win_size": 21}, TypeError)):
            try:
                s.set_tracking_params(**bad)
            except error:
                pass
            else:
                raise AssertionError(f"accepted {bad}")
        try:
            s.set_tracking_method("nope")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an unknown method")
        result = s.track()
        assert result.tracking_method == "test_drift" and s.n_points == 3
        s.track(method="lk", win_size=15)
        assert s.tracking_method == "lk" and s.result.tracking_method == "lk"
        assert s.result.win_size == 15 and s.tracking_params["win_size"] == 15
        s.set_lk_params(win_size=19)
        script = rec.script()
        s.stop_recording()
        assert "session.set_tracking_method('test_drift', drop=0)" in script, script
        assert "session.track()" in script
        assert "session.track(method='lk', win_size=15)" in script
        assert "session.set_lk_params(win_size=19)" in script

        replay = _session(folder)
        exec(compile(script.split("session = get_session()", 1)[1], "<macro>", "exec"), {"session": replay})
        assert replay.tracking_method == "lk" and replay.lk_params["win_size"] == 19
        assert np.array_equal(replay.result.coords_fw, s.result.coords_fw)


def test_saved_trackers_keep_method_and_parameter_sets():
    folder = _sequence_dir()
    out = tempfile.mkdtemp(prefix="trk_")
    with registered():
        s = _session(folder)
        s.set_lk_params(win_size=25)
        s.track(method="test_drift", drop=2)
        path = s.save_trackers(os.path.join(out, "drift.npz"))

        loaded = Session()
        loaded.open_directory(folder)
        loaded.load_trackers(path)
        assert loaded.tracking_method == "test_drift" and loaded.tracking_params == {"drop": 2}
        assert loaded.lk_params["win_size"] == 25
        assert loaded.result.tracking_method == "test_drift"
        assert dict(loaded.result.tracking_params) == {"drop": 2}
        assert np.array_equal(loaded.result.coords_fw, s.result.coords_fw)

    # Without the algorithm the result still loads; the selection falls back to the default.
    orphan = Session()
    orphan.open_directory(folder)
    orphan.load_trackers(path)
    assert orphan.result.tracking_method == "test_drift"
    assert orphan.tracking_method == "lk" and orphan.lk_params["win_size"] == 25


def test_settings_remember_the_selected_method():
    from app.models.project_state import ProjectState

    d = tempfile.mkdtemp(prefix="cfg_")
    previous = os.environ.get("TRACKER_CONFIG_DIR")
    os.environ["TRACKER_CONFIG_DIR"] = d
    try:
        with registered():
            settings.update_section("tracking", {"method": "test_drift"})
            settings.update_section("tracker_test_drift", {"drop": 2})
            state = ProjectState()
            assert state.tracking_method == "test_drift" and state.tracking_params == {"drop": 2}
            assert ProjectState(use_saved_defaults=False).tracking_method == "lk"
        assert ProjectState().tracking_method == "lk"  # a removed algorithm falls back
    finally:
        if previous is None:
            os.environ.pop("TRACKER_CONFIG_DIR", None)
        else:
            os.environ["TRACKER_CONFIG_DIR"] = previous


# ---------------------------------------------------------------------- GUI
def test_tracker_dialog_switches_algorithms():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.dialogs import TrackerDialog
    from app.gui.main_window import MainWindow

    with registered():
        w = MainWindow()
        events = []
        w.session.add_listener(lambda kinds: events.append(set(kinds)))
        rec = w.session.start_recording()

        def exec_(dialog):
            assert dialog.method.count() == len(trackers.available())
            assert dialog.field("win_size").value() == DEFAULT_LK["win_size"]
            assert dialog.field("reference").currentData() == trackers.INCREMENTAL
            dialog.method.setCurrentIndex(dialog.method.findData("test_drift"))
            assert not dialog.field("win_size", "lk").isVisibleTo(dialog)
            assert dialog.field("drop").isVisibleTo(dialog)
            dialog.field("drop").setValue(3)
            assert dialog.values() == ("test_drift", {"drop": 3})
            return 1

        with patch.object(TrackerDialog, "exec", new=exec_):
            w._open_tracker_dialog()
        assert w.state.tracking_method == "test_drift" and w.state.tracking_params == {"drop": 3}
        assert events == [{"params"}]
        assert "session.set_tracking_method('test_drift', drop=3)" in w.session.stop_recording().script()
        w.close()


def test_gui_dic_run_replays_headless():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.dialogs import TrackerDialog
    from app.gui.main_window import MainWindow

    folder = _sequence_dir()
    w = MainWindow()
    rec = w.session.start_recording()
    w.session.open_directory(folder)
    w.session.set_roi_rectangle(60, 50, 240, 180)
    w.session.detect_corners(maxCorners=40)

    def exec_(dialog):
        dialog.method.setCurrentIndex(dialog.method.findData("dic"))
        dialog.field("subset_radius").setValue(12)
        return 1

    with patch.object(TrackerDialog, "exec", new=exec_):
        w._open_tracker_dialog()
    w._run_tracking()
    result = w.state.result
    assert result.tracking_method == "dic" and result.win_size == 25
    assert result.status_fw[-1].mean() > 0.9
    script = rec.script()
    w.session.stop_recording()
    w.close()
    assert "session.track(\n    method='dic'," in script, script

    replay = Session()
    exec(compile(script.split("session = get_session()", 1)[1], "<macro>", "exec"), {"session": replay})
    assert replay.tracking_method == "dic"
    assert np.array_equal(replay.result.coords_fw, result.coords_fw)
    assert np.array_equal(replay.result.status_fw, result.status_fw)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
