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
from tests.windows import close_discarding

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


def _affine_frames(matrix, n, gain=lambda t: (1.0, 0.0)):
    """Speckle frames warped by ``matrix(t)`` about the centre, with brightness ``gain(t)``
    (factor, offset), and the true positions of the DIC seeds."""
    base = np.real(np.fft.ifft2(_speckle_spectrum()))
    h, w = base.shape
    centre = np.array([w / 2, h / 2])
    seeds = _dic_seeds()
    frames, truth = _Frames(), []
    for t in range(n):
        a = matrix(t)
        m = np.hstack([a, (centre - a @ centre)[:, None]])
        image = _to_uint8(cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REFLECT), base).astype(np.float64)
        factor, offset = gain(t)
        frames.append(np.clip(image * factor + offset, 0, 255).astype(np.uint8))
        truth.append(seeds @ a.T + (centre - a @ centre))
    return frames, seeds, np.array(truth)


def test_affine_lk_follows_rotation_stretch_and_brightness():
    def matrix(t):  # up to 14 degrees, 10.5 % stretch
        c, s = np.cos(np.deg2rad(2.0 * t)), np.sin(np.deg2rad(2.0 * t))
        return np.array([[c, -s], [s, c]]) @ np.diag([1 + 0.015 * t, 1 - 0.006 * t])

    frames, seeds, truth = _affine_frames(matrix, 8, gain=lambda t: (1 - 0.05 * t, 4.0 * t))
    params = trackers.get("lk_affine").defaults
    assert params["reference"] == trackers.FIXED

    def error(method="lk_affine", **overrides):
        result = track(frames, 0, 7, seeds, dict(trackers.get(method).defaults, **overrides), method=method)
        assert result.status_fw.all(), method
        return result, np.linalg.norm(result.coords_fw - truth, axis=2)

    result, affine = error()
    assert result.tracking_method == "lk_affine" and result.error_kind == "photometric"
    assert result.win_size == params["win_size"]
    assert affine.mean() < 0.01 and affine.max() < 0.05, (affine.mean(), affine.max())
    assert np.all(result.err_fw[1:] < 0.05)  # 1 - ZNCC, insensitive to the brightness drift
    for reference in (trackers.INCREMENTAL, trackers.FIXED):  # rigid windows cannot follow
        assert error("lk", reference=reference)[1].mean() > 20 * affine.mean()
    assert error(normalize=False)[1].mean() > 5 * affine.mean()  # plain SSD: brightness biases
    assert error(interpolation=0)[1].mean() < 0.01  # bilinear: faster, still accurate here


def test_affine_lk_measures_subpixel_translation_and_large_motion():
    steps = [(0.37 * t, -0.23 * t) for t in range(5)]
    seeds = _dic_seeds()
    truth = np.array([seeds + np.float32(step) for step in steps])
    frames = _translated_frames(steps)
    defaults = trackers.get("lk_affine").defaults

    def error(**overrides):
        result = track(frames, 0, 4, seeds, dict(defaults, **overrides), method="lk_affine")
        assert result.status_fw.all() and result.status_bw.all()
        return result, np.linalg.norm(result.coords_fw - truth, axis=2)

    result, spline = error()
    assert spline.mean() < 0.003 and spline.max() < 0.01, (spline.mean(), spline.max())
    assert np.all(result.fb_max_error < 0.05)
    bilinear = error(interpolation=0)[1]
    assert 2 * spline.mean() < bilinear.mean() < 0.01  # the B-spline's lower sub-pixel bias
    assert error(reference=trackers.INCREMENTAL)[1].mean() < 0.005

    # 6.6 px per frame: the pyramidal LK prediction finds it; windows that leave the image are lost.
    steps = [(6.3 * t, -2.1 * t) for t in range(5)]
    truth = np.array([seeds + np.float32(step) for step in steps])
    result = track(_translated_frames(steps), 0, 4, seeds, defaults, method="lk_affine")
    inside = seeds[:, 0] + 6.3 * 4 + defaults["win_size"] // 2 < 197
    assert result.status_fw[-1, inside].all() and not result.status_fw[-1, ~inside].any()
    assert np.linalg.norm(result.coords_fw[-1, inside] - truth[-1, inside], axis=1).max() < 0.01


def test_affine_lk_loses_points_it_cannot_match():
    steps = [(1.4 * t, 0.6 * t) for t in range(4)]
    frames = _translated_frames(steps)
    for t, frame in enumerate(frames):
        frame[60:110, 20:70] = 128  # textureless patch
        if t >= 2:  # the texture around one point is replaced: nothing correlates any more
            frame[95:130, 120:160] = np.random.default_rng(t).integers(20, 240, (35, 40))
    seeds = np.array([[100.3, 70.2],    # trackable
                      [45.0, 85.0],     # inside the flat patch
                      [8.0, 70.0],      # window does not fit in the reference frame
                      [184.0, 40.0],    # window leaves the image at frame 3 (x + 10 > 197)
                      [139.6, 111.3]],  # its texture is replaced at frame 2
                     dtype=np.float32)
    params = dict(trackers.get("lk_affine").defaults, win_size=21)
    result = track(frames, 0, 3, seeds, params, method="lk_affine")
    assert result.status_fw[:, 0].all()
    assert result.status_fw[1:, 1:3].sum() == 0
    assert result.status_fw[-1, 3] == 0 and result.status_fw[1, 3] == 1
    assert result.status_fw[1, 4] == 1 and result.status_fw[2, 4] == 0
    for bad in ({}, dict(params, win_size=3), dict(params, interpolation=2), dict(params, normalize=1),
                dict(params, reference=trackers.AUTO), dict(params, min_correlation="x")):
        try:
            track(frames, 0, 3, seeds, bad, method="lk_affine")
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


# ---------------------------------------------------------------------- worker processes
_RESULT_ARRAYS = ("coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
                  "fb_mean_error", "fb_max_error")
_WORKER_STEPS = [(0.37 * t, -0.23 * t) for t in range(4)]


def _same_result(a, b) -> bool:
    return all(np.array_equal(getattr(a, name), getattr(b, name)) for name in _RESULT_ARRAYS)


def _speckle_sequence(cls=ImageSequence):
    """Speckle frames on disk (worker processes decode the files themselves)."""
    d = tempfile.mkdtemp(prefix="speckle_")
    for i, frame in enumerate(_translated_frames(_WORKER_STEPS)):
        cv2.imwrite(os.path.join(d, f"img_{i:02d}.png"), frame)
    return cls(discover(d))


def _grid_seeds():
    ys, xs = np.mgrid[30:121:5, 30:171:5]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)


@contextmanager
def _counting_workers(min_work=0):
    """Start worker processes for any job size and yield the list of started processes."""
    from app.core import track_workers, tracking

    started = []
    start = track_workers._start_worker

    def counting(job):
        started.append(start(job))
        return started[-1]

    with patch.object(tracking, "MIN_PARALLEL_WORK", min_work), \
            patch.object(track_workers, "_start_worker", counting):
        yield started


def test_worker_processes_give_the_single_process_result():
    from app.core import tracking

    seq, seeds = _speckle_sequence(), _grid_seeds()
    assert len(seeds) > 3 * tracking.CHUNK_POINTS
    truth = np.array([seeds + np.float32(step) for step in _WORKER_STEPS])
    with _counting_workers() as started:
        for method, overrides in (("lk_affine", {"win_size": 15}), ("dic", {"subset_radius": 7})):
            assert trackers.get(method).parallel
            params = dict(trackers.get(method).defaults, **overrides)
            del started[:]
            single = track(seq, 0, 3, seeds, params, method=method)
            assert not started  # workers=1 (the default) tracks in this process
            assert single.status_fw.all() and single.status_bw.all()
            assert np.linalg.norm(single.coords_fw - truth, axis=2).mean() < 0.02
            for workers in (2, 3):
                del started[:]
                progress = []
                result = track(seq, 0, 3, seeds, params, lambda done, total: progress.append((done, total)),
                               method=method, workers=workers)
                assert len(started) == workers
                assert all(process.poll() is not None for process, _ in started)  # none left over
                assert _same_result(result, single), (method, workers)
                assert progress[-1] == (6, 6) and progress == sorted(progress)
        # Plain LK tracks all points in one OpenCV call: it never starts workers.
        del started[:]
        assert not trackers.get("lk").parallel
        track(seq, 0, 3, seeds, DEFAULT_LK, workers=4)
        assert not started
    with _counting_workers(min_work=tracking.MIN_PARALLEL_WORK) as started:
        assert _same_result(track(seq, 0, 3, seeds, params, method="dic", workers=4), single)
        assert not started  # a small job is not worth starting processes for
    for bad in (-1, 1.5, True):
        try:
            track(seq, 0, 3, seeds, params, method="dic", workers=bad)
        except ValueError:
            continue
        raise AssertionError(f"workers={bad!r} must be rejected")


def test_chunks_share_the_prediction_and_workers_run_single_threaded():
    """What made chunked tracking slow: an OpenCV pyramid per chunk instead of per frame (large
    frames), and a threaded BLAS in every worker process (ten times slower than one process on
    macOS, where numpy's OpenBLAS starts one thread per core)."""
    from app.core import track_workers, tracking
    from app.core.trackers import icgn, lk_affine

    seq, seeds = _speckle_sequence(), _grid_seeds()
    params = dict(trackers.get("lk_affine").defaults, win_size=15)
    n_chunks = -(-len(seeds) // tracking.CHUNK_POINTS)
    calls = []
    predict = lk_affine.predict

    def counting(prev_gray, cur_gray, points, predictor):
        calls.append(len(points))
        return predict(prev_gray, cur_gray, points, predictor)

    with patch.object(lk_affine, "predict", counting):
        shared = track(seq, 0, 3, seeds, params, method="lk_affine")
        assert calls == [len(seeds)] * 6  # one call per frame transition (3 forward, 3 back)
        del calls[:]
        # A step that was not prepared predicts its own chunk, with the same result.
        with patch.object(lk_affine.AffineLucasKanade, "prepare_steps", lambda self, *args: None):
            separate = track(seq, 0, 3, seeds, params, method="lk_affine")
        assert len(calls) == 6 * n_chunks and sum(calls) == 6 * len(seeds)
    assert _same_result(shared, separate)

    # The window sums are numpy loops, not BLAS calls (which wake a thread pool each time).
    rng = np.random.default_rng(0)
    rx, ry = rng.random((2, 5, 49), dtype=np.float32)
    dx, dy = rng.random((2, 49), dtype=np.float32)
    expected = np.stack([rx.sum(axis=1), rx @ dx, rx @ dy, ry.sum(axis=1), ry @ dx, ry @ dy], axis=1)
    with patch.object(np, "matmul", side_effect=AssertionError("BLAS product")), \
            patch.object(np, "dot", side_effect=AssertionError("BLAS product")):
        assert np.allclose(icgn.gradient(rx, ry, dx, dy, True), expected, rtol=1e-5)

    # Every worker is started with the numeric libraries limited to one thread.
    environment = {}

    def popen(*args, **kwargs):
        environment.update(kwargs["env"])
        raise OSError("not started")

    with patch.object(track_workers.subprocess, "Popen", popen):
        try:
            track_workers._start_worker({})
        except track_workers.WorkersUnavailable:
            pass
        else:
            raise AssertionError("the patched start must fail")
    assert "OPENBLAS_NUM_THREADS" in track_workers._THREAD_VARIABLES
    assert all(environment[name] == "1" for name in track_workers._THREAD_VARIABLES)


def test_cancelling_stops_the_worker_processes():
    seq, seeds = _speckle_sequence(), _grid_seeds()
    params = dict(trackers.get("lk_affine").defaults, win_size=15)
    calls = []

    def cancel(done, total):
        calls.append(done)
        return len(calls) >= 3

    with _counting_workers() as started:
        assert track(seq, 0, 3, seeds, params, cancel, method="lk_affine", workers=2) is None
        assert len(started) == 2 and len(calls) == 3
        assert all(process.poll() is not None for process, _ in started)


def test_worker_errors_and_fallbacks():
    import warnings

    from app.core import track_workers

    class Custom(ImageSequence):
        """Stands in for a sequence that produces frames its own way (e.g. an aligned pair)."""

    seq, seeds = _speckle_sequence(), _grid_seeds()
    params = dict(trackers.get("dic").defaults, subset_radius=7)
    single = track(seq, 0, 3, seeds, params, method="dic")
    with _counting_workers() as started, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Frames only this process can produce: tracked here, quietly.
        own = track(_speckle_sequence(Custom), 0, 3, seeds, params, method="dic", workers=2)
        assert _same_result(own, single) and not started and not caught
        # An error of the tracking itself comes back as that error.
        try:
            track(seq, 0, 3, seeds, {"subset_radius": 7}, method="dic", workers=2)
        except ValueError as exc:
            assert "Missing" in str(exc), exc
        else:
            raise AssertionError("invalid parameters must fail in the workers too")
        assert all(process.poll() is not None for process, _ in started) and not caught
        # Workers that cannot run at all: the same result from this process, with a warning.
        with patch.object(track_workers, "_python_executable", lambda: os.path.join(seq.paths[0], "no-python")):
            fallback = track(seq, 0, 3, seeds, params, method="dic", workers=2)
        assert _same_result(fallback, single)
        assert len(caught) == 1 and "without worker processes" in str(caught[0].message)


def test_session_worker_preference():
    from app.models.project_state import ProjectState

    s = _session(_sequence_dir())
    rec = s.start_recording()
    assert s.tracking_workers == 0  # automatic
    assert s.set_tracking_workers(3) == 3 and s.tracking_workers == 3
    for bad in (-1, 65, 1.5, True, "2"):
        try:
            s.set_tracking_workers(bad)
        except ValueError:
            continue
        raise AssertionError(f"workers={bad!r} must be rejected")
    seen = {}

    def fake_track(*args, **kwargs):
        seen.update(kwargs)
        return track(*args, **kwargs)

    with patch("app.scripting.session.track", fake_track):
        s.track()
    assert seen["workers"] == 3
    assert "workers" not in s.stop_recording().script()  # a preference of the machine

    d = tempfile.mkdtemp(prefix="cfg_")
    previous = os.environ.get("TRACKER_CONFIG_DIR")
    os.environ["TRACKER_CONFIG_DIR"] = d
    try:
        settings.update_section("tracking", {"method": "dic", "workers": 4})
        assert ProjectState().tracking_workers == 4
        assert ProjectState(use_saved_defaults=False).tracking_workers == 0
        settings.update_section("tracking", {"method": "dic", "workers": "many"})
        assert ProjectState().tracking_workers == 0
    finally:
        if previous is None:
            os.environ.pop("TRACKER_CONFIG_DIR", None)
        else:
            os.environ["TRACKER_CONFIG_DIR"] = previous


# ---------------------------------------------------------------------- GUI
def test_tracker_dialog_sets_the_worker_preference():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.dialogs import TrackerDialog
    from app.gui.main_window import MainWindow

    w = MainWindow()
    rec = w.session.start_recording()

    def exec_(dialog):
        assert dialog.method.currentData() == "lk"
        assert not dialog.workers.isVisibleTo(dialog)  # LK cannot share its work
        dialog.method.setCurrentIndex(dialog.method.findData("dic"))
        assert dialog.workers.isVisibleTo(dialog) and dialog.workers.value() == 0
        assert dialog.workers.text().startswith("Automatic")
        dialog.workers.setValue(3)
        dialog._save_defaults()
        assert settings.get_section("tracking") == {"method": "dic", "workers": 3}
        return 1

    try:
        with patch.object(TrackerDialog, "exec", new=exec_):
            w._open_tracker_dialog()
        assert w.state.tracking_method == "dic" and w.session.tracking_workers == 3
        assert "workers" not in w.session.stop_recording().script()
    finally:
        settings.update_section("tracking", {})  # later checks start from the built-in default
        w.close()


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


def _gui_run_replays_headless(method, configure):
    """Track in the GUI with ``method`` (dialog fields set by ``configure``), replay the recorded
    macro headless and check the replay matches bit for bit. Returns the result and the macro."""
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
        dialog.method.setCurrentIndex(dialog.method.findData(method))
        configure(dialog)
        return 1

    with patch.object(TrackerDialog, "exec", new=exec_):
        w._open_tracker_dialog()
    w._run_tracking()
    result = w.state.result
    assert result.tracking_method == method
    assert result.status_fw[-1].mean() > 0.9
    script = rec.script()
    w.session.stop_recording()
    close_discarding(w)
    assert f"session.track(\n    method='{method}'," in script, script

    replay = Session()
    exec(compile(script.split("session = get_session()", 1)[1], "<macro>", "exec"), {"session": replay})
    assert replay.tracking_method == method
    assert np.array_equal(replay.result.coords_fw, result.coords_fw)
    assert np.array_equal(replay.result.status_fw, result.status_fw)
    return result, script


def test_gui_dic_run_replays_headless():
    result, _ = _gui_run_replays_headless("dic", lambda dialog: dialog.field("subset_radius").setValue(12))
    assert result.win_size == 25


def test_gui_affine_lk_run_replays_headless():
    def configure(dialog):
        dialog.field("win_size", "lk_affine").setValue(21)
        dialog.field("normalize").setChecked(False)

    result, script = _gui_run_replays_headless("lk_affine", configure)
    assert result.win_size == 21 and "normalize=False" in script, script


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
