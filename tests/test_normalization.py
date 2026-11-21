"""Intensity normalization (app.core.normalization): the lookup tables, the frame view, the
Session commands, projects, worker processes, macro replay and the Normalize Intensity window.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_normalization
The core, Session and project checks are Qt-free; the window checks build a real MainWindow.
"""
import json
import os
import tempfile
import time
import zipfile
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import cv2
import numpy as np

from app.core import normalization as norm
from app.core.image_sequence import ImageSequence, discover
from app.core.normalization import (
    IDENTITY,
    METHODS,
    NormalizedFrames,
    Normalization,
    RegionHistograms,
    build_lut,
    clip_region,
    histogram_percentile,
    histogram_stats,
    map_histogram,
    region_histogram,
)
from app.scripting import Session, SessionError, run_script
from tests.synthetic import make_sequence
from tests.windows import close_discarding

_APP = None
REGION = (20, 20, 280, 200)
#: Per-frame (gain, offset) of the flickering test sequence; frame 0, the reference, is clean.
FLICKER = [(1.0, 0), (0.8, 10), (1.15, -8), (0.9, 5), (1.2, -12), (0.75, 14), (1.1, 0), (0.85, 6)]


def _raises(error, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"{getattr(call, '__name__', call)}{args} must raise {error.__name__}")


def _flicker_dir(n_frames=8):
    """A translating speckle sequence (2, 1 px per frame) whose lighting flickers."""
    root = tempfile.mkdtemp(prefix="flicker_")
    folder = os.path.join(root, "frames")
    os.makedirs(folder)
    for i, path in enumerate(make_sequence(os.path.join(root, "clean"), n_frames=n_frames)):
        gain, offset = FLICKER[i]
        image = cv2.imread(path).astype(np.float64) * gain + offset
        cv2.imwrite(os.path.join(folder, os.path.basename(path)),
                    np.clip(image, 0, 255).astype(np.uint8))
    return folder


class _Frames:
    """Frames held in memory, with the reading interface of an ImageSequence."""

    def __init__(self, grays):
        self.frames = [cv2.cvtColor(np.asarray(g, dtype=np.uint8), cv2.COLOR_GRAY2BGR) for g in grays]
        self.loads = 0

    def __len__(self):
        return len(self.frames)

    def load_bgr(self, index):
        self.loads += 1
        return self.frames[index]


def _without_normalization(trackers):
    """A copy of tracker file ``trackers`` as written before tracker files held the normalization."""
    with np.load(trackers) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["meta"]))
    del meta["normalization"], meta["tracked_normalization"]
    arrays["meta"] = np.array(json.dumps(meta))
    path = trackers[:-len(".npz")] + "-old.npz"
    np.savez(path, **arrays)
    return path


def _texture(seed=0, low=40, high=180, shape=(60, 80)):
    return np.random.default_rng(seed).integers(low, high, shape).astype(np.float64)


def _tracking_error(session):
    start = session.coords()[0][None]
    truth = start + np.arange(session.n_range_frames)[:, None, None] * np.array([2.0, 1.0])
    return float(np.linalg.norm(session.coords() - truth, axis=2)[session.valid()].mean())


# ------------------------------------------------------------------------------- the core
def test_settings_are_validated():
    n = Normalization([4, 5, 30, 20], "gain", strength=0.5)
    assert n.region == (4, 5, 30, 20) and isinstance(n.region, tuple)
    assert Normalization.from_dict(n.to_dict()) == n
    assert json.loads(json.dumps(n.to_dict()))["region"] == [4, 5, 30, 20]
    assert Normalization(np.array([0, 0, 8, 8]), strength=np.float32(1.0)).region == (0, 0, 8, 8)
    for bad in ((0, 0, 3, 10), (-1, 0, 10, 10), (0, 0, 10), (0.5, 0, 10, 10), "abcd", None,
                (0, 0, True, 10)):
        _raises(ValueError, Normalization, bad)
    _raises(ValueError, Normalization, (0, 0, 10, 10), "magic")
    _raises(ValueError, Normalization, (0, 0, 10, 10), strength=1.5)
    _raises(ValueError, Normalization, (0, 0, 10, 10), strength=float("nan"))
    _raises(ValueError, Normalization, (0, 0, 10, 10), low=60.0, high=40.0)
    _raises(ValueError, Normalization.from_dict, {"region": [0, 0, 10, 10], "gamma": 2})
    _raises(ValueError, Normalization.from_dict, {"method": "gain"})
    n.check_fits(25, 34)
    _raises(ValueError, n.check_fits, 24, 34)
    # A drag in any direction, cut to the image; too small a drag is no region.
    assert clip_region(50.4, 40.6, 9.5, 10.2, 100, 200) == (10, 10, 40, 31)
    assert clip_region(-30, -5, 500, 60, 100, 200) == (0, 0, 200, 60)
    assert clip_region(10, 10, 12, 80, 100, 200) is None
    assert clip_region(300, 10, 400, 80, 100, 200) is None


def test_histogram_helpers():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, (70, 90)).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    region = (7, 9, 50, 40)
    hist = region_histogram(bgr, region)
    inside = gray[9:49, 7:57]
    assert hist.dtype == np.int64 and hist.sum() == inside.size
    assert np.array_equal(hist, np.bincount(inside.ravel(), minlength=256))
    with patch.object(norm, "_HISTOGRAM_BLOCK", 128):  # counted in several blocks: the same
        assert np.array_equal(region_histogram(bgr, region), hist)
    _raises(ValueError, region_histogram, bgr, (60, 9, 50, 40))
    mean, std = histogram_stats(hist)
    assert abs(mean - inside.mean()) < 1e-9 and abs(std - inside.std()) < 1e-9
    assert histogram_stats(np.zeros(256)) == (0.0, 0.0)
    # Percentiles move smoothly with the data instead of jumping by whole gray levels.
    flat = np.zeros(256)
    flat[100:200] = 10
    assert abs(histogram_percentile(flat, 50) - 149.5) < 1e-9
    assert abs(histogram_percentile(flat, 0) - 99.5) < 1e-9
    assert abs(histogram_percentile(flat, 100) - 199.5) < 1e-9
    assert histogram_percentile(flat, 25) < histogram_percentile(flat, 25.1)
    # A histogram pushed through a table is the histogram of the mapped pixels.
    lut = np.clip(np.arange(256) * 1.3 + 4, 0, 255).astype(np.uint8)
    assert np.array_equal(map_histogram(hist, lut), np.bincount(lut[inside].ravel(), minlength=256))


def test_lookup_tables_undo_known_lighting_changes():
    reference = _texture()
    region = (0, 0, 80, 60)

    def table(frame, method, **settings):
        frames = _Frames([reference, frame])
        hist = RegionHistograms(frames, region)
        return build_lut(hist.get(1), hist.get(0), Normalization(region, method, **settings))

    def restored(frame, method, **settings):
        frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
        return table(frame, method, **settings)[frame].astype(np.float64)

    # Each method removes the change it models (to within the rounding of 8-bit gray levels).
    assert np.abs(restored(reference * 0.8, "gain") - reference).max() <= 1.0
    assert np.abs(restored(reference + 23, "offset") - reference).max() <= 1.0
    assert np.abs(restored(reference * 1.3 - 20, "linear") - reference).max() <= 1.0
    assert np.abs(restored(reference * 0.7 + 30, "percentile") - reference).max() <= 2.0
    assert np.abs(restored(reference * 0.7 + 30, "histogram") - reference).max() <= 2.0
    # Only the histogram method follows a change that is not a straight line.
    gamma = 255.0 * (reference / 255.0) ** 0.6
    assert np.abs(restored(gamma, "histogram") - reference).max() <= 2.0
    assert np.abs(restored(gamma, "linear") - reference).max() > 3.0

    dimmed = np.clip(np.rint(reference * 0.8), 0, 255).astype(np.uint8)
    for method in METHODS:
        lut = table(dimmed, method)
        assert lut.dtype == np.uint8 and lut.shape == (256,)
        assert (np.diff(lut.astype(int)) >= 0).all(), method  # never reorders gray values
        # Equal histograms need no correction; strength 0 applies none.
        assert np.array_equal(table(reference.astype(np.uint8), method), IDENTITY), method
        assert np.array_equal(table(dimmed, method, strength=0.0), IDENTITY), method
        # Gray levels outside the region's own range continue the mapping (no saturation).
        assert lut[10] < lut[39] and lut[200] > lut[143], (method, lut[[10, 39, 143, 200]])
    half, full = table(dimmed, "gain", strength=0.5), table(dimmed, "gain")
    assert abs(float(half[100]) - (100 + float(full[100])) / 2) <= 1.0
    # A flat region has no contrast to match: the brightness is still moved, nothing blows up.
    flat = np.full((60, 80), 90.0)
    for method in ("linear", "percentile"):
        lut = table(flat.astype(np.uint8), method)
        assert abs(float(lut[90]) - reference.mean()) <= 1.0 and lut[91] - lut[90] <= 1
    assert np.array_equal(table(np.zeros((60, 80), np.uint8), "gain"), IDENTITY)


def test_normalized_frames_never_touch_the_sequence():
    folder = _flicker_dir()
    sequence = ImageSequence(discover(folder))
    assert sequence.validate_all()
    fingerprint = sequence.fingerprint
    originals = [sequence.load_bgr(i).copy() for i in range(len(sequence))]
    view = NormalizedFrames(sequence, Normalization(REGION, "linear"), reference_index=0)
    assert len(view) == len(sequence)
    assert view.load_bgr(0) is sequence.load_bgr(0)  # the reference frame is the target
    assert np.array_equal(view.lut(0), IDENTITY)
    target = histogram_stats(view.target)
    for i in range(1, len(sequence)):
        frame = view.load_bgr(i)
        assert frame.shape == originals[i].shape and frame.dtype == np.uint8
        assert not frame.flags.writeable
        assert not np.array_equal(frame, originals[i])
        assert np.array_equal(view.load_gray(i), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        before = histogram_stats(region_histogram(originals[i], REGION))
        after = histogram_stats(region_histogram(frame, REGION))
        # Brightness and contrast of the region are the reference's again.
        assert abs(after[0] - target[0]) < 1.5 and abs(after[1] - target[1]) < 1.5, (i, after, target)
        assert abs(before[0] - target[0]) + abs(before[1] - target[1]) > 5.0, (i, before, target)
    # The sequence, its frames and its fingerprint are exactly what they were.
    for i, original in enumerate(originals):
        assert np.array_equal(sequence.load_bgr(i), original)
    assert sequence.fingerprint == fingerprint and sequence.validate_all()
    assert sequence.fingerprint == fingerprint
    # Another process rebuilds the same tables from the settings and the reference histogram.
    spec = view.spec()
    assert json.dumps(spec["normalization"])
    twin = NormalizedFrames.from_spec(sequence.reader(), spec)
    for i in range(len(sequence)):
        assert np.array_equal(twin.lut(i), view.lut(i))
        assert np.array_equal(twin.load_gray(i), view.load_gray(i))
    # Histograms are per region, not per method: another method decodes nothing again.
    counted = _Frames([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in originals])
    shared = RegionHistograms(counted, REGION)
    first = NormalizedFrames(counted, Normalization(REGION, "gain"), 0, shared)
    luts = [first.lut(i) for i in range(len(counted))]
    loads = counted.loads
    second = NormalizedFrames(counted, Normalization(REGION, "histogram"), 0, shared)
    assert any(not np.array_equal(second.lut(i), luts[i]) for i in range(1, len(counted)))
    assert counted.loads == loads
    other = NormalizedFrames(counted, Normalization((0, 0, 50, 50), "gain"), 0, shared)
    assert other.histograms is not shared  # a different region: its own histograms


# ---------------------------------------------------------------------------- the session
def test_session_normalization_improves_tracking_and_keeps_results():
    folder = _flicker_dir()
    s = Session()
    _raises(SessionError, s.set_normalization, REGION)
    s.open_directory(folder)
    assert s.normalization is None and s.normalization_lut(3) is None
    s.set_roi_rectangle(60, 50, 240, 180)
    seeds = s.detect_corners(maxCorners=150)
    raw_result = s.track()
    raw_error = _tracking_error(s)
    assert not s.normalization_stale
    events = []
    s.add_listener(events.append)

    settings = s.set_normalization(REGION, "linear")
    assert settings == {"region": [20, 20, 280, 200], "method": "linear", "strength": 1.0,
                        "low": 1.0, "high": 99.0}
    assert s.normalization == settings and events[-1] == frozenset({"normalization"})
    assert s.has_unsaved_changes
    # Nothing was discarded: the result stays, and says that it predates the normalization.
    assert s.result is raw_result and s.n_seeds == seeds and s.normalization_stale
    assert "normalize: linear" in s.summary() and "predates" in s.summary()
    # The tracker's frames are normalized, the originals are still there.
    assert np.array_equal(s.frame(0), s.frame(0, raw=True))
    assert not np.array_equal(s.frame(3), s.frame(3, raw=True))
    assert np.array_equal(s.frame_gray(3), cv2.cvtColor(s.frame(3), cv2.COLOR_BGR2GRAY))
    assert np.array_equal(s.frame(3), s.normalization_lut(3)[s.frame(3, raw=True)])
    assert np.array_equal(s.normalization_lut(0), IDENTITY)
    _raises(IndexError, s.normalization_lut, 99)

    count = len(events)
    s.set_normalization(REGION, "linear")  # unchanged: no event
    assert len(events) == count
    for method in METHODS:
        s.set_normalization(REGION, method)
        s.track()
        assert not s.normalization_stale
        error = _tracking_error(s)
        assert error < raw_error * 0.7, (method, error, raw_error)
    s.set_normalization(REGION, "linear")
    s.track()
    assert _tracking_error(s) < raw_error * 0.4
    # Seeds are detected on the reference frame, which a normalization never changes.
    assert s.detect_corners(maxCorners=150) == seeds

    # Moving the reference keeps the settings; the new reference frame is the target.
    s.set_frame_range(reference=2)
    assert s.normalization is not None
    assert np.array_equal(s.frame(2), s.frame(2, raw=True))
    assert not np.array_equal(s.frame(0), s.frame(0, raw=True))
    s.set_frame_range(reference=0)

    s.set_roi_rectangle(60, 50, 240, 180)
    s.detect_corners(maxCorners=150)
    s.track()
    s.clear_normalization()
    assert s.normalization is None and s.normalization_stale and s.result is not None
    assert np.array_equal(s.frame(3), s.frame(3, raw=True))
    s.clear_normalization()  # nothing to remove: fine
    s.track()
    assert not s.normalization_stale and abs(_tracking_error(s) - raw_error) < 1e-9

    # Strict validation, like every scripted command.
    _raises(ValueError, s.set_normalization, (0, 0, 400, 100))  # wider than the image
    _raises(ValueError, s.set_normalization, REGION, "magic")
    _raises(ValueError, s.set_normalization, REGION, strength=2)
    _raises(TypeError, s.set_normalization, REGION, gamma=2)
    assert s.normalization is None
    # A new sequence starts without one.
    s.set_normalization(REGION)
    s.open_directory(folder)
    assert s.normalization is None and not s.normalization_stale


def test_projects_keep_the_normalization():
    folder = _flicker_dir()
    out = tempfile.mkdtemp(prefix="norm_proj_")
    s = Session()
    s.open_directory(folder)
    s.set_roi_rectangle(60, 50, 240, 180)
    s.detect_corners(maxCorners=80)
    s.set_normalization(REGION, "percentile", strength=0.75, low=2.0, high=98.0)
    s.track()
    path = s.save_project(os.path.join(out, "tracked"))
    assert not s.has_unsaved_changes
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("project.json"))
        assert set(archive.namelist()) == {"project.json", "trackers.npz"}  # settings, no pixels
    assert manifest["normalization"] == s.normalization == manifest["tracked_normalization"]

    reopened = Session()
    reopened.open_project(path)
    assert reopened.normalization == s.normalization and not reopened.normalization_stale
    assert not reopened.has_unsaved_changes
    assert np.array_equal(reopened.frame(4), s.frame(4))
    assert np.array_equal(reopened.result.coords_fw, s.result.coords_fw)

    # A change after tracking is an unsaved change, and the saved result knows what it used.
    s.set_normalization(REGION, "gain")
    assert s.has_unsaved_changes and s.normalization_stale
    stale = s.save_project(os.path.join(out, "stale"))
    reopened.open_project(stale)
    assert reopened.normalization["method"] == "gain" and reopened.normalization_stale
    s.clear_normalization()
    cleared = s.save_project(os.path.join(out, "cleared"))
    reopened.open_project(cleared)
    assert reopened.normalization is None and reopened.normalization_stale
    reopened.track()
    assert not reopened.normalization_stale
    # A tracker file keeps the normalization and what its result was tracked with.
    trackers = s.save_trackers(os.path.join(out, "trackers.npz"))
    s.set_normalization(REGION)
    s.load_trackers(trackers)
    assert s.normalization is None and s.normalization_stale
    # One written before tracker files stored it does not say: no claim either way, also after
    # the project was saved and opened again.
    s.set_normalization(REGION)
    s.load_trackers(_without_normalization(trackers))
    assert s.normalization is not None and not s.normalization_stale
    unknown = s.save_project(os.path.join(out, "unknown"))
    reopened.open_project(unknown)
    assert reopened.normalization is not None and not reopened.normalization_stale
    # A project from before normalization existed was tracked on the original images.
    old = os.path.join(out, "old.ecmproj")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(old, "w") as target:
        target.writestr("project.json", json.dumps(
            {k: v for k, v in manifest.items() if "normalization" not in k}))
        target.writestr("trackers.npz", source.read("trackers.npz"))
    reopened.open_project(old)
    assert reopened.normalization is None and not reopened.normalization_stale
    reopened.set_normalization(REGION)
    assert reopened.normalization_stale

    # Switching analyses parks and restores it; an untracked project keeps it too.
    work = Session()
    work.open_analysis(folder, without_project=True)
    work.set_normalization(REGION, "histogram")
    other = _flicker_dir(4)
    work.open_analysis(other)
    assert work.normalization is None
    work.set_normalization((0, 0, 100, 100), "offset")
    work.switch_analysis(folder)
    assert work.normalization["method"] == "histogram"
    work.switch_analysis(other)
    assert work.normalization == {"region": [0, 0, 100, 100], "method": "offset",
                                  "strength": 1.0, "low": 1.0, "high": 99.0}

    # A project whose normalization cannot be used is refused before anything changes.
    for broken in ({"region": [0, 0, 5000, 10]}, {"region": [0, 0, 50, 50], "method": "magic"}):
        bad = os.path.join(out, "bad.ecmproj")
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(bad, "w") as target:
            target.writestr("project.json", json.dumps({**manifest, "normalization": broken}))
            target.writestr("trackers.npz", source.read("trackers.npz"))
        before = reopened.normalization
        _raises(ValueError, reopened.open_project, bad)
        assert reopened.normalization == before


def test_recorded_macro_replays_identically():
    folder = _flicker_dir()
    out = tempfile.mkdtemp(prefix="norm_macro_")
    s = Session()
    recorder = s.start_recording()
    s.open_directory(folder)
    s.set_roi_rectangle(60, 50, 240, 180)
    s.detect_corners(maxCorners=100)
    s.set_normalization(REGION, "gain")
    s.set_normalization(REGION, "percentile", strength=0.9, low=2.0, high=97.5)  # the last counts
    s.track()
    s.export_npy(os.path.join(out, "first.npy"))
    s.clear_normalization()
    s.track()
    s.export_npy(os.path.join(out, "raw.npy"))
    s.stop_recording()
    entries = [entry for entry in recorder.entries if "normalization" in entry]
    assert entries == ["session.set_normalization((20, 20, 280, 200), 'percentile', strength=0.9, "
                       "low=2.0, high=97.5)", "session.clear_normalization()"], entries

    script = recorder.script().replace("first.npy", "first_replay.npy").replace("raw.npy", "raw_replay.npy")
    path = os.path.join(out, "macro.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(script)
    run_script(path, session=Session())
    first, raw = (np.load(os.path.join(out, name)) for name in ("first.npy", "raw.npy"))
    assert np.array_equal(np.load(os.path.join(out, "first_replay.npy")), first)
    assert np.array_equal(np.load(os.path.join(out, "raw_replay.npy")), raw)
    assert not np.array_equal(first, raw)  # the normalization did reach the tracker


def test_worker_processes_track_the_same_normalized_frames():
    from app.core import track_workers, tracking

    folder = _flicker_dir(4)
    ys, xs = np.mgrid[40:200:10, 40:280:10]
    seeds = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)
    assert len(seeds) > 2 * tracking.CHUNK_POINTS
    started = []
    start = track_workers._start_worker

    def counting(job):
        started.append(job)
        return start(job)

    def run(workers, normalized=True):
        s = Session()
        s.open_directory(folder)
        s.set_seeds(seeds)
        if normalized:
            s.set_normalization(REGION, "histogram")
        s.set_tracking_workers(workers)
        del started[:]
        return s.track(method="lk_affine", win_size=15)

    with patch.object(tracking, "MIN_PARALLEL_WORK", 0), \
            patch.object(track_workers, "_start_worker", counting):
        single = run(1)
        assert not started
        shared = run(2)
        assert len(started) == 2 and all(job["normalization"] is not None for job in started)
        plain = run(2, normalized=False)
        assert len(started) == 2 and all(job["normalization"] is None for job in started)
    for name in ("coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
                 "fb_mean_error", "fb_max_error"):
        assert np.array_equal(getattr(shared, name), getattr(single, name)), name
    assert not np.array_equal(plain.coords_fw, single.coords_fw)  # the workers did normalize


def test_plugins_read_the_normalized_frames():
    from app.plugins import PluginEngine
    from app.plugins.base import Change
    from app.plugins.testing import attach_engine

    seen = []

    class Probe(PluginEngine):
        def on_session_changed(self, kinds):
            seen.append(set(kinds))

    s = Session()
    s.open_directory(_flicker_dir(4))
    engine = attach_engine(Probe, s, "probe")
    s.set_normalization(REGION, "gain")
    assert seen[-1] == {Change.NORMALIZATION}
    ctx = engine.ctx
    assert np.array_equal(ctx.frame_bgr(2), s.frame(2))
    assert np.array_equal(ctx.frame_bgr(2, raw=True), s.frame(2, raw=True))
    assert np.array_equal(ctx.frame_gray(2), s.frame_gray(2))
    assert np.array_equal(ctx.frame_rgb(2), cv2.cvtColor(s.frame(2), cv2.COLOR_BGR2RGB))
    assert not np.array_equal(ctx.frame_gray(2), ctx.frame_gray(2, raw=True))


# ----------------------------------------------------------------------------- the window
def _window(n_frames=8, track=True):
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    w.session.open_directory(_flicker_dir(n_frames))
    w.session.set_roi_rectangle(60, 50, 240, 180)
    w.session.detect_corners(maxCorners=60)
    if track:
        w.session.track()
    _APP.processEvents()
    return w


def _settle(dialog, timeout=30.0):
    """Wait until the dialog has read the range's histograms and redrawn its chart."""
    from PySide6.QtTest import QTest

    deadline = time.time() + timeout
    while not dialog.scan_done():
        assert time.time() < deadline, "the histogram scan did not finish"
        dialog._scan.wait(0.05)
        _APP.processEvents()
    QTest.qWait(dialog.CURVE_DELAY_MS + 60)
    _APP.processEvents()


def _drag(canvas, start, end):
    """A left-button drag between two image points, with real mouse events."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    a = canvas.image_to_screen(*start).toPoint()
    b = canvas.image_to_screen(*end).toPoint()
    none = Qt.KeyboardModifier.NoModifier
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, none, a)
    QTest.mouseMove(canvas, QPoint((a.x() + b.x()) // 2, (a.y() + b.y()) // 2))
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, none, b)


def _shown(canvas):
    """The image on the canvas as an array."""
    from PySide6.QtGui import QImage

    image = canvas._qimage.convertToFormat(QImage.Format.Format_RGB888)
    data = np.frombuffer(image.constBits(), np.uint8, image.sizeInBytes())
    return data.reshape(image.height(), image.bytesPerLine())[:, :image.width() * 3].copy()


def test_window_draws_a_region_previews_and_applies():
    from app.gui.normalization_dialog import EMPTY_HINT, RegionTool

    w = _window()
    canvas, session = w.canvas, w.session
    assert w.normalize_action.isEnabled() and not w.normalize_action.isChecked()
    w._go_to_frame(3)
    raw = _shown(canvas)
    w.normalize_action.trigger()
    dialog = w._normalization_dialog
    assert dialog is not None and dialog.isVisible()
    assert not w.normalize_action.isChecked()  # the button shows the applied state only
    w.normalize_action.trigger()
    assert w._normalization_dialog is dialog  # opening again brings the same window forward
    # Nothing yet: a hint, no preview, and the mouse draws on the image.
    assert dialog.region is None and dialog.draft() is None
    assert dialog.chart._hint == EMPTY_HINT and not dialog.apply_btn.isEnabled()
    assert not dialog.remove_btn.isEnabled() and not dialog.original_btn.isEnabled()
    assert isinstance(canvas._interaction, RegionTool) and dialog.adjust_btn.isChecked()
    assert np.array_equal(_shown(canvas), raw)

    # A click is not a region; a drag is. It previews at once, without changing the session.
    _drag(canvas, (100, 100), (101, 101))
    assert dialog.region is None
    _drag(canvas, (300, 220), (20, 20))  # from the lower right to the upper left
    assert dialog.region == (20, 20, 280, 200)
    assert session.normalization is None
    preview = _shown(canvas)
    assert not np.array_equal(preview, raw)
    expected = dialog._view.load_bgr(3)
    assert np.array_equal(preview, cv2.cvtColor(expected, cv2.COLOR_BGR2RGB).reshape(preview.shape))
    assert dialog.apply_btn.isEnabled() and "not applied" in dialog.status_label.text()
    assert "280 × 200 px at (20, 20)" == dialog.region_label.text()
    _settle(dialog)
    assert len(dialog._stats) == 8 and dialog.chart._hint == ""
    title, before, after, target, _ = dialog.chart._lanes[0]
    assert title == "Mean brightness" and np.isfinite(before).all() and np.isfinite(after).all()
    assert np.ptp(after) < 0.1 * np.ptp(before)  # the flicker is gone from the chart
    assert abs(after[0] - target) < 1e-9
    assert "Largest brightness difference" in dialog.range_note.text()
    assert "Frame 3: mean brightness" in dialog.frame_note.text()
    # The plot shows the frame's distribution moved onto the reference's.
    reference, original, normalized = (float((curve * np.arange(256)).sum() / curve.sum())
                                       for curve in dialog.histogram._curves)
    assert abs(normalized - reference) < 1.0 < abs(original - reference), (reference, original, normalized)
    assert all(abs(curve.sum() - 1.0) < 1e-9 for curve in dialog.histogram._curves)

    # Holding "Show original" flips to the untouched frame and back.
    dialog.original_btn.pressed.emit()
    assert np.array_equal(_shown(canvas), raw)
    dialog.original_btn.released.emit()
    assert np.array_equal(_shown(canvas), preview)
    # The controls preview live; the chart can be clicked to go to a frame.
    dialog.method_combo.setCurrentIndex(dialog.method_combo.findData("histogram"))
    dialog.strength_slider.setValue(50)
    assert dialog.draft() == norm.Normalization((20, 20, 280, 200), "histogram", strength=0.5)
    assert not np.array_equal(_shown(canvas), preview) and session.normalization is None
    assert not dialog.percentile_row.isVisible()  # the percentiles belong to one method
    dialog.method_combo.setCurrentIndex(dialog.method_combo.findData("percentile"))
    assert dialog.percentile_row.isVisible()
    dialog.low_box.setValue(2.5)
    dialog.chart.frameRequested.emit(5)
    assert session.current_index == 5 and dialog.chart._current == 5
    w._go_to_frame(0)
    assert "reference frame" in dialog.frame_note.text()
    w._go_to_frame(3)

    # Apply: one recorded command; the result is kept and flagged as older.
    recorder = session.start_recording()
    tracked = session.result
    dialog.apply_btn.click()
    assert session.normalization == {"region": [20, 20, 280, 200], "method": "percentile",
                                     "strength": 0.5, "low": 2.5, "high": 99.0}
    assert recorder.entries == ["session.set_normalization((20, 20, 280, 200), 'percentile', "
                                "strength=0.5, low=2.5)"]
    assert session.result is tracked and session.normalization_stale
    assert dialog.is_applied() and not dialog.apply_btn.isEnabled()
    assert "Applied" in dialog.status_label.text() and not dialog.stale_note.isHidden()
    assert w.normalize_action.isChecked() and "normalized: percentile range" in w._status_label.text()
    assert dialog.remove_btn.isEnabled() and session.has_unsaved_changes
    w._run_tracking()
    assert not session.normalization_stale and dialog.stale_note.isHidden()
    session.export_npy(os.path.join(tempfile.mkdtemp(prefix="norm_gui_"), "gui.npy"))
    session.stop_recording()

    # The recorded macro gives the same coordinates headless (the GUI passes every setting).
    headless = Session()
    headless.open_directory(session.source_dir)
    headless.set_roi_rectangle(60, 50, 240, 180)
    headless.detect_corners(maxCorners=60)
    path = os.path.join(tempfile.mkdtemp(prefix="norm_gui_"), "macro.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(recorder.script())
    run_script(path, session=headless)
    assert np.array_equal(headless.result.coords_fw, session.result.coords_fw)

    # Closing keeps what was applied and gives the canvas back.
    applied = _shown(canvas)
    dialog.strength_slider.setValue(100)  # an unapplied change is only a preview
    assert not np.array_equal(_shown(canvas), applied)
    dialog.close()
    _APP.processEvents()
    assert w._normalization_dialog is None and canvas._interaction is None
    assert canvas._frame_source is None and dialog._paint_region not in canvas._overlays
    assert np.array_equal(_shown(canvas), applied) and session.normalization["strength"] == 0.5

    # Reopened, it shows the applied settings; Remove returns to the original images.
    w._open_normalization()
    dialog = w._normalization_dialog
    assert dialog.is_applied() and dialog.region == (20, 20, 280, 200)
    assert dialog.method_combo.currentData() == "percentile" and dialog.low_box.value() == 2.5
    dialog.remove_btn.click()
    _APP.processEvents()
    assert session.normalization is None and w._normalization_dialog is None
    assert np.array_equal(_shown(canvas), raw) and not w.normalize_action.isChecked()
    assert session.result is not None and session.normalization_stale
    close_discarding(w)


def test_region_tool_moves_resizes_and_shares_the_canvas():
    from PySide6.QtCore import Qt

    from app.gui.normalization_dialog import RegionTool
    from app.gui.point_tools import DeletePointsTool

    w = _window(n_frames=4)
    canvas = w.canvas
    w.pan_tool_action.setChecked(True)
    w._open_normalization()
    dialog = w._normalization_dialog
    assert not w.pan_tool_action.isChecked()  # Pan would swallow the drag
    dialog.whole_btn.click()
    assert dialog.region == (0, 0, 320, 240)
    _drag(canvas, (40, 30), (200, 150))  # starting inside the whole-image region moves it: it
    assert dialog.region == (0, 0, 320, 240)  # cannot leave the image, so nothing changes
    dialog.set_region((40, 30, 160, 120))
    _drag(canvas, (120, 90), (150, 110))  # inside: move
    assert dialog.region == (70, 50, 160, 120)
    _drag(canvas, (230, 110), (260, 110))  # right edge: resize
    assert dialog.region == (70, 50, 190, 120)
    _drag(canvas, (70, 50), (50, 40))  # top-left corner
    assert dialog.region == (50, 40, 210, 130)
    _drag(canvas, (165, 170), (165, 400))  # bottom edge, dragged out of the image: cut to it
    assert dialog.region == (50, 40, 210, 200)
    _drag(canvas, (10, 10), (40, 35))  # outside: a new rectangle
    assert dialog.region == (10, 10, 30, 25)
    # The cursor says what a drag would do.
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    QTest.mouseMove(canvas, canvas.image_to_screen(25, 22).toPoint())
    assert canvas.cursor().shape() == Qt.CursorShape.SizeAllCursor
    QTest.mouseMove(canvas, canvas.image_to_screen(40, 22).toPoint())
    assert canvas.cursor().shape() == Qt.CursorShape.SizeHorCursor
    QTest.mouseMove(canvas, canvas.image_to_screen(200, 200).toPoint() + QPoint(0, 0))
    assert canvas.cursor().shape() == Qt.CursorShape.CrossCursor

    # Another canvas tool takes the mouse; the region tool gets it back when that tool ends.
    w._go_to_frame(0)
    w.delete_points_action.setChecked(True)
    assert isinstance(canvas._interaction, DeletePointsTool) and not dialog.adjust_btn.isChecked()
    w.delete_points_action.setChecked(False)
    assert isinstance(canvas._interaction, RegionTool) and dialog.adjust_btn.isChecked()
    dialog.adjust_btn.click()  # let go on request, take it back on request
    assert canvas._interaction is None and not dialog.adjust_btn.isChecked()
    dialog.adjust_btn.click()
    assert isinstance(canvas._interaction, RegionTool)
    # While a script runs the window is locked like the other tool windows.
    w.set_scripts_running(True)
    assert not dialog.isEnabled()
    w.set_scripts_running(False)
    assert dialog.isEnabled()
    dialog.close()
    close_discarding(w)


def test_window_follows_the_session():
    w = _window(n_frames=8, track=False)
    session, canvas = w.session, w.canvas
    w._open_normalization()
    dialog = w._normalization_dialog
    # A normalization set elsewhere (the console, a script) shows up in the open window.
    session.set_normalization(REGION, "gain", strength=0.8)
    assert dialog.draft() == norm.Normalization(REGION, "gain", strength=0.8) and dialog.is_applied()
    _settle(dialog)
    assert len(dialog._stats) == 8
    # A range change keeps the window: the new reference frame is the target.
    w.set_frame_range(2, 6)
    _APP.processEvents()
    assert w._normalization_dialog is dialog and dialog._view.reference_index == 2
    _settle(dialog)
    assert dialog.chart._first == 2 and dialog.chart._last == 6
    assert len(dialog.chart._lanes[0][1]) == 5 and np.isfinite(dialog.chart._lanes[0][2]).all()
    w._go_to_frame(2)
    assert "reference frame" in dialog.frame_note.text()
    # Clearing it elsewhere leaves the draft as a preview to apply again.
    session.clear_normalization()
    assert dialog.draft() is not None and not dialog.is_applied() and dialog.apply_btn.isEnabled()
    # A frame the window cannot read is reported in the window, not raised.
    w._go_to_frame(4)
    with patch.object(type(dialog._view.histograms), "get", side_effect=OSError("gone")):
        dialog._update_frame()
    assert dialog._error == "gone"
    # Another sequence closes the window: its region belongs to the old images.
    session.open_directory(_flicker_dir(4))
    _APP.processEvents()
    assert w._normalization_dialog is None and canvas._frame_source is None
    assert canvas._interaction is None
    close_discarding(w)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
