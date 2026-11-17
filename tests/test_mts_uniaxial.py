"""Headless checks for the MTS Uniaxial plugin.

Run with:  QT_QPA_PLATFORM=offscreen .venv/bin/python -m tests.test_mts_uniaxial

The parsing / sync / state / project-io checks are Qt-free; the loader, reference and export
checks build a real MainWindow (offscreen). A module-level QApplication is kept referenced so
constructing widgets doesn't abort.
"""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import csv
import shutil

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from app.core.image_sequence import discover
from app.plugins import PluginContext
from tests.synthetic import make_sequence
from tests.windows import close_discarding

import json

from plugins.mts_uniaxial import kinematics, parsers, project_io, sync
from plugins.mts_uniaxial.reference_algorithms import (
    ELASTIC_ENERGY,
    PREFORCE,
    REGISTRY,
    elastic_energy_minimum,
    fd_knee,
    force_onset,
    preforce_reference,
)
from plugins.mts_uniaxial.state import STEP_ARTIFACTS, MtsProjectState, Step

_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _main_window():
    _app()
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w.resize(900, 600)
    w.show()
    return w


# --------------------------------------------------------------------------- fixtures


_SENSOR_HEADER = (
    "MTS793|MPT|ENU|1|2|.|/|:|1|0|0|A\n"
    "\n"
    "Data Acquisition\t\t\t\t\t\tTime:\t10.0\tSec\t3/29/2016 1:54:32 PM\n"
)


def _write_sensor(path, cols, names, units):
    """Write a sensor .dat with the given (name, unit, values) columns."""
    with open(path, "w") as f:
        f.write(_SENSOR_HEADER)
        f.write("\t".join(names) + "\n")
        f.write("\t".join(units) + "\n")
        k = len(cols[0])
        for i in range(k):
            f.write("\t".join(f"{c[i]:.6g}" for c in cols) + "\n")


def make_mts_experiment(root, n_frames=10, reverse_log=False):
    """Build a synthetic experiment root matching the plugin defaults: veddac/ + mts/specimen.dat."""
    images_dir = os.path.join(root, "veddac")
    sensor_dir = os.path.join(root, "mts")
    os.makedirs(sensor_dir, exist_ok=True)
    paths = make_sequence(images_dir, n_frames=n_frames, dx=2.0, dy=1.0)
    names = [os.path.basename(p) for p in paths]  # motion / natural order
    log_names = list(reversed(names)) if reverse_log else names
    times = [i * 100 for i in range(len(log_names))]  # ms, 100 ms apart

    log_path = os.path.join(images_dir, "VDCCam.log")
    with open(log_path, "w") as f:
        f.write("Start\t2016-03-29\t14:02:51\t203\n")
        f.write("\tAbsolute\t\tSequence\n")
        f.write("File\tDate\tTime\tTime [hh:mm:ss]\tTime [ms]\n")
        for nm, t in zip(log_names, times):
            f.write(f"{nm}\t2016-03-29\t14:02:51\t00:00:00\t{t}\n")

    k = 200
    t_ms = times[-1]
    ts = np.linspace(0.0, t_ms / 1000.0, k)
    disp_a = np.linspace(0.0, 1.0, k)
    disp_b = np.linspace(0.0, 0.8, k)
    flat = max(1, k // 5)
    force_a = np.concatenate([np.full(flat, 0.01), np.linspace(0.01, 5.0, k - flat)])
    force_b = force_a * 0.9
    sensor_file = os.path.join(sensor_dir, "specimen.dat")
    _write_sensor(
        sensor_file,
        [ts, disp_a, force_a, disp_b, force_b],
        ["Time", "Achse-2 Weg", "Achse-2 Kraft Filter", "Achse-4 Weg", "Achse-4 Kraft Filter"],
        ["Sec", "mm", "N", "mm", "N"],
    )
    return dict(root=root, images_dir=images_dir, sensor_file=sensor_file,
                log_path=log_path, names=log_names)


def _plugin_window(w):
    from plugins.mts_uniaxial.window import MtsUniaxialWindow

    win = MtsUniaxialWindow(PluginContext(w, "mts_uniaxial"), w.session.plugin("mts_uniaxial"))
    win.show()  # showEvent connects the signal handlers
    return win


# --------------------------------------------------------------------------- parsers


def test_parse_real_assets():
    """The bundled mts_assets parse with the expected shapes, labels and units."""
    root = os.path.join(os.path.dirname(__file__), os.pardir, "mts_assets")
    log = parsers.parse_image_log(os.path.join(root, "images", "VDCCam.log"))
    assert log.n_images == 12
    assert log.time_ms[0] == 15.0 and log.time_ms[-1] == 5609.0

    sen = parsers.parse_sensor(os.path.join(root, "sensor", "specimen.dat"))
    assert sen.n_samples == 6
    assert sen.clamp_labels == ("Achse-2", "Achse-4")
    assert {k: sen.units[k] for k in ("time", "disp", "force")} == {"time": "Sec", "disp": "mm", "force": "N"}
    assert sen.n_skipped == 0 and sen.warnings == []


def test_parser_reordered_columns():
    """Clamp A is always the lowest Achse number, regardless of column order."""
    d = tempfile.mkdtemp(prefix="mts_")
    path = os.path.join(d, "specimen.dat")
    ts = np.linspace(0, 1, 5)
    # Achse-4 columns come first; force-A (Achse-2) values are the distinctive 7.x.
    _write_sensor(
        path,
        [ts, np.full(5, 9.0), np.full(5, 4.0), np.full(5, 2.0), np.full(5, 7.0)],
        ["Time", "Achse-4 Weg", "Achse-4 Kraft Filter", "Achse-2 Weg", "Achse-2 Kraft Filter"],
        ["Sec", "mm", "N", "mm", "N"],
    )
    sen = parsers.parse_sensor(path)
    assert sen.clamp_labels == ("Achse-2", "Achse-4")
    assert np.allclose(sen.force_a, 7.0)  # clamp A == Achse-2 column, not the first column
    assert np.allclose(sen.disp_a, 2.0)
    assert np.allclose(sen.force_b, 4.0)


def test_parser_positional_fallback():
    """A header with no recognisable 'Time' row falls back to fixed positions, with a warning."""
    d = tempfile.mkdtemp(prefix="mts_")
    path = os.path.join(d, "weird.dat")
    with open(path, "w") as f:
        f.write("garbage header line\n")
        for i in range(4):
            f.write(f"{i*0.1:.3f}\t{i}\t{i*2}\t{i*3}\t{i*4}\n")
    sen = parsers.parse_sensor(path)
    assert sen.n_samples == 4
    assert any("by position" in w for w in sen.warnings)
    assert np.allclose(sen.force_a, [0, 2, 4, 6])


def test_missing_image_raises():
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=4)
    log = parsers.parse_image_log(exp["log_path"])
    os.remove(os.path.join(exp["images_dir"], log.filenames[1]))
    try:
        parsers.resolve_image_paths(log, exp["images_dir"])
        assert False, "expected a missing-image error"
    except ValueError as e:
        assert "missing" in str(e)


# --------------------------------------------------------------------------- sync math


def test_offset_sign_and_in_range():
    sensor_t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ramp = sensor_t.copy()
    img_t = np.array([2.0])
    base, inr = sync.interp_to_images(img_t, sensor_t, ramp, 0.0)
    pos, _ = sync.interp_to_images(img_t, sensor_t, ramp, 1.0)  # +offset => earlier sensor sample
    assert base[0] == 2.0 and pos[0] == 1.0 and inr[0]
    # outside coverage clamps and flags
    vals, inr2 = sync.interp_to_images(np.array([-1.0, 5.0]), sensor_t, ramp, 0.0)
    assert list(vals) == [0.0, 4.0] and not inr2.any()


def test_composite_and_zero():
    class S:
        disp_a = np.array([1.0, 2.0, 3.0])
        disp_b = np.array([0.5, 0.5, 0.5])
        force_a = np.array([10.0, 20.0, 30.0])
        force_b = np.array([2.0, 4.0, 6.0])

    s = S()
    assert np.allclose(sync.composite_displacement(s), [1.5, 2.5, 3.5])
    assert np.allclose(sync.composite_force(s, "A"), [10, 20, 30])
    assert np.allclose(sync.composite_force(s, "average"), [6, 12, 18])


def test_sensor_index_to_image():
    sensor_t = np.linspace(0, 1000, 101)  # dense
    img_t = np.array([0.0, 100.0, 200.0, 300.0])  # coarse
    # sensor sample at 220 ms -> nearest image is index 2 (200 ms)
    idx = np.argmin(np.abs(sensor_t - 220))
    assert sync.sensor_index_to_image_index(idx, sensor_t, img_t, 0.0) == 2


# --------------------------------------------------------------------------- reference algos


def test_reference_algorithms():
    assert set(REGISTRY) and force_onset.__name__ and fd_knee.__name__
    force = np.concatenate([np.zeros(20), np.linspace(0.1, 5.0, 30)])  # flat, then a clear jump
    disp = np.linspace(0, 1, 50)
    assert force_onset(disp, force) == 20
    assert 0 < fd_knee(disp, force) < 49
    # guards
    assert force_onset(np.array([]), np.array([])) == 0
    assert fd_knee(np.array([0.0]), np.array([0.0])) == 0

    # "Set preforce": registered, and returns the first sample strictly above the threshold.
    assert PREFORCE in REGISTRY
    assert preforce_reference(disp, force, 0.05) == 20
    assert preforce_reference(disp, force, 100.0) == 0  # nothing exceeds -> 0
    assert preforce_reference(np.array([]), np.array([]), 0.0) == 0


def test_elastic_energy_reference_algorithm():
    # registered and discoverable via the standard 2-arg path
    assert ELASTIC_ENERGY in REGISTRY
    assert REGISTRY[ELASTIC_ENERGY] is elastic_energy_minimum

    # smooth toe -> linear tensile branch; assert the contract, not the model's exact frame
    n = 200
    u = np.linspace(0.0, 2.0, n)
    toe = 0.4
    f = np.where(u < toe, 0.5 * (u / toe) ** 2, 0.5 + 4.0 * (u - toe))
    idx = elastic_energy_minimum(u, f)
    assert isinstance(idx, int) and 0 <= idx < n  # in range, no exception

    # defensive contract: too-short input -> 0; degenerate (constant force) window doesn't raise
    assert elastic_energy_minimum(u[:10], f[:10]) == 0
    j = elastic_energy_minimum(u, np.zeros(n))
    assert isinstance(j, int) and 0 <= j < n


# --------------------------------------------------------------------------- state machine


def test_invalidate_from_wipes_downstream():
    st = MtsProjectState()
    st.force_channel = "A"
    st.crop_start, st.crop_end = 2, 90
    st.ref_image_global, st.last_image_global = 3, 9
    st.zero_disp, st.zero_force = 1.0, 2.0
    st.completed_through = int(Step.EXPORT)

    files = st.invalidate_from(Step.REFERENCE)
    # reference + track + export artifacts wiped; channel + crop kept
    assert set(files) == (
        set(STEP_ARTIFACTS[Step.REFERENCE])
        | set(STEP_ARTIFACTS[Step.TRACK])
        | set(STEP_ARTIFACTS[Step.EXPORT])
    )
    assert st.ref_image_global is None and st.zero_disp is None
    assert st.force_channel == "A" and st.crop_start == 2
    assert st.completed_through == int(Step.CROP)

    files2 = st.invalidate_from(Step.CROP)
    assert "crop.json" in files2 and st.crop_start is None
    assert st.completed_through == int(Step.CHANNEL)

    st.invalidate_from(Step.LOAD)
    assert st.root is None and st.completed_through == -1


# --------------------------------------------------------------------------- project io


def test_project_io_round_trip():
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=6)
    log = parsers.parse_image_log(exp["log_path"])
    sen = parsers.parse_sensor(exp["sensor_file"])
    ordered = parsers.resolve_image_paths(log, exp["images_dir"])

    st = MtsProjectState()
    st.root, st.images_dir, st.sensor_file, st.log_path = (
        exp["root"], exp["images_dir"], exp["sensor_file"], exp["log_path"])
    st.image_log, st.sensor, st.ordered_paths = log, sen, ordered
    st.force_channel, st.offset_ms = "A", 12.5
    st.crop_start, st.crop_end = 5, sen.n_samples - 1
    st.ref_image_global, st.last_image_global = 2, 5
    st.ref_sensor_index, st.ref_algorithm = 7, "manual override"
    st.zero_disp, st.zero_force = 0.5, 1.5
    st.completed_through = int(Step.REFERENCE)
    project_io.save_load(st)
    project_io.save_channel(st)
    project_io.save_crop(st)
    project_io.save_reference(st)

    loaded = project_io.load_project(exp["root"])
    assert loaded is not None
    assert loaded.force_channel == "A" and loaded.offset_ms == 12.5
    assert loaded.crop_start == 5 and loaded.crop_end == sen.n_samples - 1
    assert loaded.ref_image_global == 2 and loaded.last_image_global == 5
    assert loaded.completed_through == int(Step.REFERENCE)
    assert loaded.ordered_paths == ordered  # re-parsed in log order

    # Per-step files are inspection snapshots; the committed manifest is authoritative.
    os.remove(os.path.join(project_io.project_dir(exp["root"]), "reference.json"))
    capped = project_io.load_project(exp["root"])
    assert capped.completed_through == int(Step.REFERENCE)


# --------------------------------------------------------------------------- API + GUI wiring


def test_load_sequence_api_preserves_order():
    w = _main_window()
    ctx = PluginContext(w, "t")
    d = tempfile.mkdtemp(prefix="seq_")
    paths = make_sequence(d, n_frames=5)
    custom = list(reversed(paths))  # deliberately not natural-sorted
    seen = []
    w.signals.sequence_changed.connect(lambda: seen.append(1))
    ctx.load_sequence(custom, d)
    assert w.state.sequence.paths == custom
    assert custom != discover(d)  # proves order is preserved, not re-sorted
    assert seen


def test_loads_in_log_order():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=8, reverse_log=True)
    win._set_root_candidate(exp["root"])
    win._on_load()
    expected = [os.path.join(exp["images_dir"], n) for n in exp["names"]]
    assert w.state.sequence.paths == expected
    assert expected != discover(exp["images_dir"])  # log order differs from filename sort
    win.close()


def test_sets_reference_and_last():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    assert win.engine.state.done(Step.CROP)  # channel + crop defaulted on load

    win._on_detect_reference()
    st = win.engine.state
    assert st.done(Step.REFERENCE)
    assert w.state.reference_index == st.ref_image_global
    assert w.state.last_index == st.last_image_global
    assert 0 <= w.state.reference_index <= w.state.last_index < w.state.total_images
    assert w.state.roi is None  # set_reference_frame clears the ROI

    # Narrowing the reference search sub-window keeps the detected reference inside it
    # (guards the local -> absolute sub-window transform).
    win.search_range.applyValues(30, 60)
    win._on_detect_reference()
    assert win.engine.state.ref_sensor_index is not None
    assert 30 <= win.engine.state.ref_sensor_index <= 60
    win.close()


def test_export_after_tracking():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()

    # Track in the core app over the plugin-set range.
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    ngon.on_right_press(QPointF(60, 180), None)
    w._detect_shi_tomasi()
    w._run_tracking()
    assert w.state.result is not None
    assert win.engine.state.done(Step.TRACK)  # result_changed bumped progress

    win._on_export()
    assert win.engine.state.completed_through == int(Step.EXPORT)
    pdir = project_io.project_dir(exp["root"])
    pdir = os.path.dirname(project_io.export_paths(win.engine.state)[0])
    for name in ("tracked_coords.npy", "point_indices.npy", "aligned_data.csv"):
        assert os.path.isfile(os.path.join(pdir, name)), name

    with open(os.path.join(pdir, "aligned_data.csv")) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["frame_global", "image_time_ms", "displacement", "force", "in_range"]
    assert len(rows) - 1 == win.ctx.frame_count
    for r in rows[1:]:
        assert np.isfinite(float(r[2])) and np.isfinite(float(r[3]))
    # the reference frame (first tracked row) is the zero-stress state
    assert int(rows[1][0]) == w.state.reference_index
    assert abs(float(rows[1][2])) < 1e-9 and abs(float(rows[1][3])) < 1e-9

    coords = np.load(os.path.join(pdir, "tracked_coords.npy"))
    assert coords.shape == (win.ctx.frame_count, win.ctx.n_active, 2)
    win.close()


def test_resume_restores_trackers():
    """Tracking persists trackers.npz; resuming a project reinstalls the in-app result."""
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    _track_in_app(w)
    assert w.state.result is not None
    assert win.engine.state.done(Step.TRACK)
    pdir = project_io.project_dir(exp["root"])
    assert os.path.isfile(os.path.join(pdir, "trackers.npz"))  # persisted on track

    exp_coords = w.state.result.coords_fw.copy()
    exp_ref, exp_last = w.state.reference_index, w.state.last_index
    n_pts = w.state.result.n_points
    win.close()

    # load_project now reports TRACK as resumable because trackers.npz is present.
    loaded = project_io.load_project(exp["root"])
    assert loaded is not None and loaded.done(Step.TRACK)

    # A fresh window + plugin adopts the saved project and restores the in-app tracking result.
    w2 = _main_window()
    win2 = _plugin_window(w2)
    assert win2.engine.load_experiment(exp["root"], resume=True)  # True: resumed
    assert w2.state.result is not None
    assert w2.state.result.n_points == n_pts
    assert (w2.state.reference_index, w2.state.last_index) == (exp_ref, exp_last)
    assert np.allclose(w2.state.result.coords_fw, exp_coords)
    assert win2.ctx.has_result and win2.engine.state.done(Step.TRACK)

    # Export works immediately — no re-tracking needed — and the prior export wasn't wiped.
    win2._on_export()
    assert win2.engine.state.completed_through == int(Step.EXPORT)
    assert os.path.isfile(os.path.join(pdir, "trackers.npz"))  # still present after export
    win2.close()


def test_channel_change_invalidates_reference():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    assert win.engine.state.done(Step.REFERENCE)
    pdir = project_io.project_dir(exp["root"])
    assert os.path.isfile(os.path.join(pdir, "reference.json"))

    # Changing the force channel must wipe the reference (downstream) but keep the crop.
    idx = win.force_box.findData("A")
    win.force_box.setCurrentIndex(idx)
    assert win.engine.state.ref_image_global is None
    assert win.engine.state.completed_through == int(Step.CROP)
    assert not os.path.isfile(os.path.join(pdir, "reference.json"))
    win.close()


def test_signal_plot_draws_decimated_lines_and_edits_its_span():
    """The window's QPainter chart: a long signal becomes a per-pixel envelope, NaNs break the
    line, and dragging the span reports live and once on release (in data units)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from plugins.mts_uniaxial.signal_plot import SignalPlot, format_tick, nice_ticks

    _app()
    plot = SignalPlot(x_label="time (s)", y_label="force (N)")
    plot.resize(400, 240)
    assert not plot.has_data()
    plot.grab()  # the empty state paints its placeholder
    t = np.linspace(0.0, 10.0, 200_000)
    force = np.sin(t)
    force[100_000:100_010] = np.nan
    plot.set_series("all", t, force, color="#888888")
    plot.set_series("dots", t[::20000], force[::20000], color="red", kind="scatter", label="frames")
    plot.set_marker("ref", 2.0, np.sin(2.0), color="green", label="ref")
    plot.set_vline("ref", 2.0, color="green")
    plot.set_span(1.0, 4.0, editable=True, limits=(0.0, 10.0))
    plot.set_hover("all", lambda x, y: f"{x:.2f} {y:.2f}")
    plot.grab()
    polys = plot._series["all"].polys + plot._series["all"].bands
    assert len(polys) == 2  # the NaN run splits the line in two
    assert sum(len(p) for p in polys) < 4 * plot.width()  # envelope, not 200 000 vertices

    moved, edited = [], []
    plot.spanMoved.connect(lambda a, b: moved.append((a, b)))
    plot.spanEdited.connect(lambda a, b: edited.append((a, b)))
    xs, _ = plot._to_screen(np.array([4.0]), np.array([0.0]))
    y = int(plot._plot_rect.center().y())
    start, end = QPoint(int(round(xs[0])), y), QPoint(int(round(xs[0])) + 40, y)
    QTest.mousePress(plot, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(plot, end)
    QTest.mouseRelease(plot, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    assert moved and len(edited) == 1
    lo, hi = edited[0]
    assert lo == 1.0 and 4.5 < hi <= 10.0  # the right edge moved right, the left one stayed

    ticks, step = nice_ticks(0.0, 0.93, 5)
    assert step == 0.2 and ticks[0] == 0.0 and ticks[-1] <= 0.93
    assert format_tick(-0.5, 0.25) == "\u22120.50" and format_tick(1e-12, 0.5) == "0.0"


def test_range_slider_commits_once_per_drag():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from plugins.mts_uniaxial.widgets import RangeSlider

    _app()
    slider = RangeSlider()
    slider.resize(300, 26)
    slider.setRange(0, 100)
    slider.setValues(10, 90)
    moved, changed = [], []
    slider.valuesMoved.connect(lambda lo, hi: moved.append((lo, hi)))
    slider.valuesChanged.connect(lambda lo, hi: changed.append((lo, hi)))
    y = slider.height() // 2
    grab = QPoint(int(slider._pos(10)), y)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, grab)
    for x in (60, 80, 120):
        QTest.mouseMove(slider, QPoint(x, y))
    assert len(moved) >= 2 and not changed  # live while dragging, nothing committed yet
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(120, y))
    assert len(changed) == 1 and changed[0][1] == 90 and changed[0][0] > 10
    lo, hi = slider.values()
    # Dragging the band between the handles shifts the interval, keeping its width.
    middle = QPoint(int((slider._pos(lo) + slider._pos(hi)) / 2), y)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, middle)
    QTest.mouseMove(slider, middle + QPoint(-400, 0))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, middle + QPoint(-400, 0))
    assert slider.values() == (0, hi - lo) and changed[-1] == (0, hi - lo)
    slider.setValues(5, 6)  # the state's value: silent
    slider.preview(7, 8)    # a plot drag shows its value: silent too, nothing committed
    assert slider.values() == (7, 8) and changed[-1] == (0, hi - lo)
    slider.applyValues(7, 8)
    assert changed[-1] == (7, 8)


# --------------------------------------------------------------------------- kinematics math


def _grid(n=5, span=4.0):
    xs, ys = np.meshgrid(np.linspace(0, span, n), np.linspace(0, span, n))
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


def test_kinematics_known_F():
    """A known homogeneous F is recovered exactly: stretches, strains and tensile direction."""
    ref = _grid()
    F = np.diag([1.20, 0.90])
    cur = ref @ F.T + np.array([3.0, -2.0])  # x' = F x + t
    coords = np.stack([ref, cur])
    s = kinematics.compute_series(coords, np.array([0.0, 100.0]))
    assert abs(s.lambda_1[1] - 1.20) < 1e-6 and abs(s.lambda_2[1] - 0.90) < 1e-6
    assert abs(s.eps_1[1] - 0.20) < 1e-6 and abs(s.eps_2[1] + 0.10) < 1e-6
    assert abs(abs(s.v1[1][0]) - 1.0) < 1e-6 and abs(s.v1[1][1]) < 1e-6  # v1 ≈ ±x
    assert abs(s.time_s[1] - 0.1) < 1e-12  # ms → s, zeroed at the reference
    assert s.lambda_1[0] == 1.0 and s.eps_1[0] == 0.0  # reference frame is identity


def test_kinematics_rotation_invariance():
    """Stretches are rotation-invariant; the current-config tensile direction rotates with F."""
    theta = np.deg2rad(30.0)
    c, sn = np.cos(theta), np.sin(theta)
    R = np.array([[c, -sn], [sn, c]])
    F = R @ np.diag([1.25, 0.85])
    ref = _grid(4, 3.0)
    coords = np.stack([ref, ref @ F.T])
    s = kinematics.compute_series(coords, np.array([0.0, 1.0]))
    assert abs(s.lambda_1[1] - 1.25) < 1e-6 and abs(s.lambda_2[1] - 0.85) < 1e-6
    ang = np.arctan2(s.v1[1][1], s.v1[1][0])  # eigenvector sign is arbitrary → compare modulo π
    d = (ang - theta) % np.pi
    assert min(d, np.pi - d) < 1e-6

    # Pure rigid rotation has equal stretches, so no principal-strain direction exists.
    rigid = np.stack([ref, ref @ R.T])
    rigid_series = kinematics.compute_series(rigid, np.array([0.0, 1.0]))
    assert np.isnan(rigid_series.angle_deg[1])
    assert np.isnan(rigid_series.v1[1]).all()


def test_eps_2_incompressible_formula():
    out = kinematics.eps_2_incompressible(np.array([0.0, 0.21, -0.5, -1.0, -2.0]))
    assert abs(out[0]) < 1e-12
    assert abs(out[1] - (1.21 ** -0.5 - 1.0)) < 1e-12
    assert abs(out[2] - (0.5 ** -0.5 - 1.0)) < 1e-12
    assert np.isnan(out[3]) and np.isnan(out[4])  # 1 + eps_1 <= 0 is undefined


def test_kinematics_degenerate_frame():
    """A frame with < 3 valid points yields a NaN row; the reference is still identity."""
    ref = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 2]], float)
    coords = np.stack([ref, ref * 1.1])
    status = np.ones((2, 5), dtype=np.uint8)
    status[1, 2:] = 0  # only points 0,1 valid at frame 1
    s = kinematics.compute_series(coords, np.array([0.0, 1.0]), status)
    assert s.lambda_1[0] == 1.0 and s.lambda_2[0] == 1.0
    assert np.isnan(s.lambda_1[1]) and np.isnan(s.eps_1[1]) and np.isnan(s.angle_deg[1])
    assert s.n_points[1] == 2


def test_affine_fit_rejects_collinear_points():
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    cur = ref * np.array([1.2, 0.8]) + np.array([2.0, 1.0])
    assert kinematics.fit_deformation_gradient(ref, cur) is None
    M, inliers = kinematics.ransac_affine(ref, cur, sample_size=3)
    assert M is None and not inliers.any()


def test_ransac_drops_planted_outlier():
    rng = np.random.default_rng(1)
    ref = rng.uniform(0, 100, size=(40, 2))
    F = np.array([[1.10, 0.02], [0.0, 0.95]])
    dst = ref @ F.T + np.array([5.0, -3.0])
    dst[7] += np.array([40.0, -35.0])  # gross outlier
    M, inliers = kinematics.ransac_affine(ref, dst, sample_size=6, reproj=2.0,
                                          max_iters=2000, confidence=0.999)
    assert M is not None
    assert not inliers[7] and inliers.sum() >= 38


# --------------------------------------------------------------------------- material params


def test_material_params_survive_invalidate():
    """Width/thickness/incompressible are parameters, not a Step — invalidate_from leaves them be."""
    st = MtsProjectState()
    st.material_width, st.material_thickness, st.incompressible = 7.0, 0.3, False
    st.ref_image_global, st.zero_force = 4, 9.0
    st.completed_through = int(Step.EXPORT)
    st.invalidate_from(Step.REFERENCE)
    assert st.material_width == 7.0 and st.material_thickness == 0.3 and st.incompressible is False
    assert st.ref_image_global is None and st.zero_force is None  # reference fields did reset
    assert abs(st.reference_area_mm2 - 2.1) < 1e-12


def test_project_io_persists_material():
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=6)
    log = parsers.parse_image_log(exp["log_path"])
    sen = parsers.parse_sensor(exp["sensor_file"])
    ordered = parsers.resolve_image_paths(log, exp["images_dir"])
    st = MtsProjectState()
    st.root, st.images_dir, st.sensor_file, st.log_path = (
        exp["root"], exp["images_dir"], exp["sensor_file"], exp["log_path"])
    st.image_log, st.sensor, st.ordered_paths = log, sen, ordered
    st.crop_start, st.crop_end = 0, sen.n_samples - 1
    st.material_width, st.material_thickness, st.incompressible = 8.0, 0.25, False
    st.completed_through = int(Step.CROP)
    project_io.save_load(st)
    project_io.save_channel(st)
    project_io.save_crop(st)

    loaded = project_io.load_project(exp["root"])
    assert loaded.material_width == 8.0 and loaded.material_thickness == 0.25
    assert loaded.incompressible is False

    # A manifest predating the material keys falls back to the defaults (10 / 0.5 / True).
    mpath = os.path.join(project_io.project_dir(exp["root"]), project_io.MANIFEST)
    with open(mpath) as f:
        man = json.load(f)
    for k in ("material_width", "material_thickness", "incompressible"):
        man.pop(k, None)
    with open(mpath, "w") as f:
        json.dump(man, f)
    loaded2 = project_io.load_project(exp["root"])
    assert loaded2.material_width == 10.0 and loaded2.material_thickness == 0.5
    assert loaded2.incompressible is True


def test_resume_rejects_out_of_range_reference():
    # A stale/hand-edited reference.json whose ref_image_global lies past the re-parsed image log
    # must not be adopted: the resume caps at CROP instead of raising IndexError downstream.
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=6)
    log = parsers.parse_image_log(exp["log_path"])
    sen = parsers.parse_sensor(exp["sensor_file"])
    ordered = parsers.resolve_image_paths(log, exp["images_dir"])
    st = MtsProjectState()
    st.root, st.images_dir, st.sensor_file, st.log_path = (
        exp["root"], exp["images_dir"], exp["sensor_file"], exp["log_path"])
    st.image_log, st.sensor, st.ordered_paths = log, sen, ordered
    st.crop_start, st.crop_end = 0, sen.n_samples - 1
    st.ref_image_global, st.last_image_global = 2, 5
    st.completed_through = int(Step.REFERENCE)
    project_io.save_load(st)
    project_io.save_channel(st)
    project_io.save_crop(st)
    project_io.save_reference(st)

    # Corrupt the saved reference to point past the end of the (re-parsed) image log.
    rpath = os.path.join(project_io.project_dir(exp["root"]), project_io.MANIFEST)
    with open(rpath) as f:
        ref = json.load(f)
    ref["ref_image_global"] = log.n_images + 3
    with open(rpath, "w") as f:
        json.dump(ref, f)

    capped = project_io.load_project(exp["root"])  # must not raise IndexError
    assert capped is not None
    assert capped.completed_through == int(Step.CROP)


def test_resume_rejects_null_material_param():
    # A manifest with an explicit null material field is malformed: resume degrades to "start
    # fresh" (None) rather than crashing on float(None).
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=6)
    log = parsers.parse_image_log(exp["log_path"])
    sen = parsers.parse_sensor(exp["sensor_file"])
    ordered = parsers.resolve_image_paths(log, exp["images_dir"])
    st = MtsProjectState()
    st.root, st.images_dir, st.sensor_file, st.log_path = (
        exp["root"], exp["images_dir"], exp["sensor_file"], exp["log_path"])
    st.image_log, st.sensor, st.ordered_paths = log, sen, ordered
    st.crop_start, st.crop_end = 0, sen.n_samples - 1
    st.completed_through = int(Step.CROP)
    project_io.save_load(st)
    project_io.save_channel(st)
    project_io.save_crop(st)

    mpath = os.path.join(project_io.project_dir(exp["root"]), project_io.MANIFEST)
    with open(mpath) as f:
        man = json.load(f)
    man["material_width"] = None
    with open(mpath, "w") as f:
        json.dump(man, f)

    assert project_io.load_project(exp["root"]) is None  # must not raise TypeError


# --------------------------------------------------------------------------- kinematics GUI wiring


def _track_in_app(w):
    """Define a 4-corner ROI, seed Shi-Tomasi points and run tracking (mirrors the export test)."""
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    ngon.on_right_press(QPointF(60, 180), None)
    w._detect_shi_tomasi()
    w._run_tracking()


def test_measures_export():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    _track_in_app(w)
    assert w.state.result is not None

    series = win.engine.kinematics()
    assert series is not None and series.lambda_1[0] == 1.0

    win._on_export_measures()
    mpath = os.path.join(project_io.project_dir(exp["root"]), "measures.csv")
    assert os.path.isfile(mpath)
    with open(mpath) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header[0] == "frame_global" and "time_s" in header
    assert len(rows) - 1 == win.ctx.frame_count
    ti = header.index("time_s")
    assert abs(float(rows[1][ti])) < 1e-9  # reference row is t = 0
    if "force_N" in header:
        assert abs(float(rows[1][header.index("force_N")])) < 1e-9  # and zero force
    if "pk_stress_MPa" in header:
        assert np.isfinite(float(rows[1][header.index("pk_stress_MPa")]))
    assert "measures.csv" in STEP_ARTIFACTS[Step.EXPORT]  # wiped with the aligned data
    # A focus change re-emits editingFinished with the same text: nothing changed, keep the file.
    win._on_material_param_changed()
    assert os.path.isfile(mpath)
    win.width_edit.setText("12.5")
    win._on_material_param_changed()
    assert not os.path.exists(mpath)  # stress table used the old cross-section and is now stale
    assert not win.axis_angle.keyboardTracking()  # typing "45" must not fire for "4" first
    win.close()


def test_failed_resume_never_wipes_saved_tracking():
    """Resume on a project whose raw sensor file changed: the user must consent again before a
    fresh load deletes reference.json / trackers.npz."""
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox

    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    _track_in_app(w)
    pdir = project_io.project_dir(exp["root"])
    assert os.path.isfile(os.path.join(pdir, "trackers.npz"))
    win.close()

    with open(exp["sensor_file"], "a") as f:  # the camera/MTS software appended a sample
        f.write("1000\t9\t9\t9\t9\n")
    assert project_io.load_project(exp["root"]) is None  # fingerprint mismatch: not resumable

    w2 = _main_window()
    win2 = _plugin_window(w2)
    win2._set_root_candidate(exp["root"])
    yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
    with patch("plugins.mts_uniaxial.window.QMessageBox.question", side_effect=[yes, no]) as asked:
        win2._on_load()  # Resume -> cannot -> decline the overwrite
    assert asked.call_count == 2
    assert os.path.isfile(os.path.join(pdir, "trackers.npz"))
    assert os.path.isfile(os.path.join(pdir, "reference.json"))
    assert not win2.engine.state.done(Step.LOAD)
    with patch("plugins.mts_uniaxial.window.QMessageBox.question", side_effect=[yes, yes]):
        win2._on_load()  # explicit consent: now the fresh load may overwrite
    assert win2.engine.state.done(Step.LOAD)
    assert not os.path.exists(os.path.join(pdir, "trackers.npz"))
    win2.close()


def test_resume_tears_down_previous_experiment_views():
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp_a = make_mts_experiment(os.path.join(d, "a"), n_frames=10)
    exp_b = make_mts_experiment(os.path.join(d, "b"), n_frames=10)
    win._set_root_candidate(exp_b["root"])  # B: a reference-only resumable project
    win._on_load()
    win._on_detect_reference()
    win._set_root_candidate(exp_a["root"])  # A: tracked, with kinematics and a plot window open
    # B's experiment setup is unsaved work of the analysis (its folder keeps it for resuming).
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard) as asked:
        win._on_load()
    assert asked.call_count == 1
    win._on_detect_reference()
    _track_in_app(w)
    assert win.engine.kinematics() is not None
    win._open_kinematics_plot()
    assert win._kin_plot is not None
    win._outlier_mask = np.zeros(3, dtype=bool)
    loaded_b = project_io.load_project(exp_b["root"])
    assert loaded_b is not None and not loaded_b.done(Step.TRACK)
    assert win.engine.load_experiment(exp_b["root"], resume=True)
    assert win._kin_plot is None and win.engine._kin_cache is None and win._outlier_mask is None
    assert win.engine.kinematics() is None  # B has no result; nothing of A's survives
    win.close()


def test_crop_sliders_commit_on_release():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    lo, hi = win.crop_range.values()
    win.crop_range.valuesMoved.emit(7, hi)  # dragging only updates the chart and read-out ...
    assert "samples 7" in win.crop_label.text()
    assert win.crop_plot._series["window"].x.size == hi - 7 + 1
    assert win.engine.state.crop_start == 0
    win.crop_range.applyValues(7, hi)  # ... the release commits the crop
    assert win.engine.state.crop_start == 7
    # The same through the chart: dragging its span previews, releasing commits.
    t = win._signals().t
    win.crop_plot.spanMoved.emit(float(t[12]), float(t[hi]))
    assert win.crop_range.values() == (12, hi) and win.engine.state.crop_start == 7
    win.crop_plot.spanEdited.emit(float(t[12]), float(t[hi]))
    assert win.engine.state.crop_start == 12
    win.close()


def test_panels_gate_and_refresh():
    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    assert not win.sec_ransac.isEnabled() and not win.sec_plot.isEnabled()  # no result yet
    win._on_detect_reference()
    _track_in_app(w)
    assert win.sec_ransac.isEnabled() and win.sec_plot.isEnabled()
    assert win.measures_btn.isEnabled()
    series = win.engine.kinematics()
    assert series is not None and win.engine.kinematics() is series  # cached

    # A mask change (here a trivial keep) must invalidate the cache via the mask_changed wiring.
    keep = np.ones(win.ctx.n_active, dtype=bool)
    if keep.size > kinematics.MIN_FIT_POINTS:
        keep[0] = False
        win.ctx.apply_keep_mask(keep)
        assert win.engine.kinematics() is not series  # recomputed for the new active set

    # Exercise the gauge (no matplotlib needed) and, if available, the plot windows.
    from plugins.mts_uniaxial.plots import matplotlib_available
    from plugins.mts_uniaxial import gauge
    g = gauge.DirectionGaugeWindow(win)
    g.slider.setValue(min(2, win.ctx.frame_count - 1))
    g.close()
    if matplotlib_available():
        from plugins.mts_uniaxial import plots
        for win_ctor in (lambda: plots.KinematicsPlotWindow(win),
                         lambda: plots.StressPlotWindow(win, "pk"),
                         lambda: plots.StressPlotWindow(win, "cauchy")):
            pw = win_ctor()
            pw.replot()
            pw.close()
    win.close()


def test_mask_changes_persist_and_invalidate_export_while_plugin_is_closed():
    from app.core.tracker_io import load_trackers

    w = _main_window()
    win = _plugin_window(w)
    d = tempfile.mkdtemp(prefix="mts_mask_")
    exp = make_mts_experiment(d, n_frames=10)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    _track_in_app(w)
    win._on_export()
    pdir = project_io.project_dir(exp["root"])
    export_path = project_io.export_paths(win.engine.state)[0]
    assert os.path.isfile(export_path)

    # Closing hides the UI but the cached plugin instance must continue protecting its project.
    win.close()
    keep = np.ones(win.ctx.n_active, dtype=bool)
    keep[0] = False
    win.ctx.apply_keep_mask(keep)
    saved = load_trackers(os.path.join(pdir, "trackers.npz"))
    assert np.array_equal(saved["active_mask"], w.state.active_mask)
    assert win.engine.state.export_generation is None  # Old generation remains recoverable but uncommitted.
    assert win.engine.state.completed_through == int(Step.TRACK)

    # An external sequence change while hidden must detach the old MTS state immediately.
    other = tempfile.mkdtemp(prefix="other_sequence_")
    make_sequence(other, n_frames=3)
    w._load_paths(discover(other), other)
    assert not win.engine.state.done(Step.LOAD)


# --------------------------------------------------------------------------- scripting engine


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc_type.__name__}")


def test_engine_full_workflow_headless():
    """The whole MTS workflow as a script: no window, no Qt."""
    from app.scripting import Session, SessionError
    from plugins.mts_uniaxial.engine import ProjectExistsError

    exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_engine_"), n_frames=10)
    session = Session()
    mts = session.plugin("mts_uniaxial")
    events = []
    mts.add_listener(events.append)
    _raises(SessionError, mts.set_crop, 0, 10)  # nothing loaded yet
    mts.set_specimen(12.0, 0.4)  # specimen parameters may precede the load and carry into it

    assert mts.load_experiment(exp["root"]) is False  # no project yet: a fresh load
    assert events[-1] == frozenset({mts.PROJECT})
    st = mts.state
    assert st.done(Step.CROP) and st.material_width == 12.0
    assert session.frame_paths == tuple(os.path.join(exp["images_dir"], n) for n in exp["names"])
    _raises(ProjectExistsError, mts.load_experiment, exp["root"])  # must choose resume or overwrite

    _raises(IndexError, mts.set_crop, 5, 4)
    mts.set_crop(10, st.sensor.n_samples - 1)
    assert events[-1] == frozenset({mts.CROP, mts.REFERENCE})
    _raises(ValueError, mts.detect_reference, "No such algorithm")
    ref = mts.detect_reference(mts.ALGORITHMS[0], search=(20, 120))
    assert (session.reference_index, session.last_index) == (ref, st.last_image_global)
    assert st.reference_parameters["search_start"] == 20 and 20 <= st.ref_sensor_index <= 120
    _raises(SessionError, mts.export_aligned)  # tracking comes first

    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=150)
    session.track()
    assert st.done(Step.TRACK)  # the engine persisted the session's new result itself
    assert os.path.isfile(os.path.join(project_io.project_dir(exp["root"]), "trackers.npz"))
    assert mts.ready and mts.kinematics() is not None

    dropped = mts.apply_ransac(reproj=0.05)
    assert dropped == session.n_points - session.n_active
    paths = mts.export_aligned()
    assert st.completed_through == int(Step.EXPORT) and all(os.path.isfile(p) for p in paths)
    measures = mts.export_measures(["eps_1", "pk_stress_MPa"])
    with open(measures) as f:
        header = next(csv.reader(f))
    assert header[:5] == ["frame_global", "time_s", "eps_1", "pk_stress_MPa", "in_range"], header
    _raises(ValueError, mts.export_measures, ["nope"])
    mts.set_incompressible(False)
    _raises(SessionError, mts.export_measures, ["cauchy_stress_MPa"])
    assert not os.path.exists(measures)  # stale stresses are removed with the parameter change

    # A cleanup in the core (not by the engine) re-persists tracking and voids the export.
    session.remove_points([int(session.point_ids()[0])])
    assert st.export_generation is None and st.completed_through == int(Step.TRACK)
    # Moving the range in the core invalidates the reference (and tracking with it).
    session.set_frame_range(st.ref_image_global, st.last_image_global - 1)
    assert not st.done(Step.REFERENCE) and mts.kinematics() is None

    # Resume restores the reference and the persisted tracking in a brand-new session.
    mts.set_reference(ref)
    session.track()
    resumed = Session()
    assert resumed.plugin("mts_uniaxial").load_experiment(exp["root"], resume=True) is True
    assert resumed.has_result and resumed.plugin("mts_uniaxial").state.done(Step.TRACK)
    assert (resumed.reference_index, resumed.last_index) == (session.reference_index, session.last_index)

    # Another sequence opened in the core detaches the experiment (specimen parameters stay).
    other = tempfile.mkdtemp(prefix="other_sequence_")
    make_sequence(other, n_frames=3)
    session.open_directory(other)
    assert not mts.state.done(Step.LOAD) and mts.state.material_width == 12.0
    assert events[-1] == frozenset({mts.PROJECT})


def _tracked_experiment(session, root):
    """An experiment loaded, cropped, referenced and tracked through ``session``'s engine."""
    exp = make_mts_experiment(root, n_frames=10)
    mts = session.plugin("mts_uniaxial")
    mts.load_experiment(exp["root"], resume=False)
    mts.set_specimen(12.0, 0.4)
    mts.set_loading_axis(15.0)
    mts.set_offset(25.0)
    mts.set_crop(10, mts.state.sensor.n_samples - 1)
    mts.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=150)
    session.track()
    return exp, mts


_SAVED_FIELDS = ("force_channel", "offset_ms", "crop_start", "crop_end", "ref_algorithm",
                 "ref_sensor_index", "ref_image_global", "last_image_global", "zero_disp",
                 "zero_force", "reference_parameters", "material_width", "material_thickness",
                 "incompressible", "force_basis", "loading_axis_deg")


def test_experiment_is_saved_with_the_project():
    """The ECM project keeps the whole experiment; opening it (also moved, also as one analysis
    of several) restores it with its tracking, without touching the experiment folder."""
    from app.core import project_io as core_project_io
    from app.scripting import Session

    session = Session()
    exp, mts = _tracked_experiment(session, tempfile.mkdtemp(prefix="mts_ecmproj_"))
    st = mts.state
    assert st.done(Step.TRACK)
    path = session.save_project(session.default_project_path())
    assert os.path.dirname(path) == exp["root"]  # the experiment folder is the image folder
    record = core_project_io.read_manifest(path)["plugins"]["mts_uniaxial"]
    assert record["completed_through"] == int(Step.TRACK) and record["export_generation"] is None
    mts.export_aligned()
    assert not session.has_unsaved_changes  # exports are output files, not settings
    mts.set_specimen(11.0, 0.4)
    assert session.has_unsaved_changes  # the specimen is part of the analysis
    session.save_project(path)

    reopened = Session()
    reopened.open_project(path)
    restored = reopened.plugin("mts_uniaxial")
    assert not reopened.has_unsaved_changes
    for name in _SAVED_FIELDS:
        assert getattr(restored.state, name) == getattr(st, name), name
    assert st.done(Step.EXPORT) and restored.state.completed_through == int(Step.TRACK)
    assert restored.state.root == exp["root"] and restored.ready
    assert np.allclose(restored.kinematics().lambda_1, mts.kinematics().lambda_1, equal_nan=True)

    # The folder's trackers.npz is not known to be this tracking: its manifest then advertises
    # no more than the reference, until the restored tracking is persisted again.
    restored.set_force_basis("absolute")
    assert project_io.load_project(exp["root"]).completed_through == int(Step.REFERENCE)
    reopened.remove_points([int(reopened.point_ids()[0])])  # a cleanup re-persists the tracking
    assert project_io.load_project(exp["root"]).completed_through == int(Step.TRACK)

    # The experiment moved together with its project: found next to the images.
    moved = os.path.join(tempfile.mkdtemp(prefix="mts_moved_"), "specimen")
    shutil.copytree(exp["root"], moved)
    elsewhere = Session()
    elsewhere.open_project(os.path.join(moved, os.path.basename(path)))
    state = elsewhere.plugin("mts_uniaxial").state
    assert state.root == moved and state.sensor_file.startswith(moved) and state.done(Step.TRACK)

    # One analysis among several: switching away detaches, switching back restores.
    other = tempfile.mkdtemp(prefix="mts_other_")
    make_sequence(other, n_frames=3)
    elsewhere.open_analysis(other)
    assert not elsewhere.plugin("mts_uniaxial").state.done(Step.LOAD)
    elsewhere.switch_analysis(0)
    assert elsewhere.plugin("mts_uniaxial").state.done(Step.TRACK) and not elsewhere.has_unsaved_changes

    # Changed raw data is never combined with the saved state: the user is warned, the state
    # stays in the project for when the data is back.
    with open(os.path.join(moved, "mts", "specimen.dat"), "a") as handle:
        handle.write("\n")
    warnings = []
    changed = Session()
    changed.plugins.set_handlers(warning=lambda plugin_id, message: warnings.append(message))
    changed.open_project(os.path.join(moved, os.path.basename(path)))
    assert not changed.plugin("mts_uniaxial").state.done(Step.LOAD)
    assert warnings and "could not be restored" in warnings[0]
    copy = changed.save_project(os.path.join(moved, "copy.ecmproj"))
    assert core_project_io.read_manifest(copy)["plugins"]["mts_uniaxial"]["crop_start"] == 10


def test_window_shows_the_restored_experiment():
    from app.scripting import Session

    session = Session()
    exp, mts = _tracked_experiment(session, tempfile.mkdtemp(prefix="mts_window_"))
    path = session.save_project(session.default_project_path())
    w = _main_window()
    w.session.open_project(path)
    win = _plugin_window(w)
    assert win.root_edit.text() == exp["root"]
    assert win.crop_range.values() == (10, mts.state.crop_end)
    assert win.offset_spin.value() == 25.0 and win.width_edit.text() == "12"
    assert win.ref_spin.value() == mts.state.ref_image_global and not w.isWindowModified()
    win.close()
    close_discarding(w)


def test_material_widgets_apply_every_pending_change():
    """Two material widgets changed before one handler call (a width typed, then the checkbox
    ticked without the line edit losing focus): the first command's re-sync of the widgets must
    not drop the second change."""
    w = _main_window()
    win = _plugin_window(w)
    assert win.engine.state.incompressible
    win.width_edit.setText("11")
    win.incompressible_chk.blockSignals(True)  # its toggle arrives in the same handler call
    win.incompressible_chk.setChecked(False)
    win.incompressible_chk.blockSignals(False)
    win._on_material_param_changed()
    st = win.engine.state
    assert st.material_width == 11.0 and st.incompressible is False
    assert not win.incompressible_chk.isChecked() and win.width_edit.text() == "11"
    win.close()


def test_engine_imports_without_qt():
    import subprocess
    import sys

    code = "\n".join([
        "import sys",
        "from ecm_tracker import Session",
        "s = Session()",
        "assert set(s.plugins.ids()) >= {'mts_uniaxial', 'affine_zones', 'pressure_strain'}, s.plugins.ids()",
        "s.plugin('mts_uniaxial')",
        "assert 'PySide6' not in sys.modules, 'a plugin engine imported Qt'",
    ])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr


def test_batch_example_script_runs_headless():
    import subprocess
    import sys

    base = tempfile.mkdtemp(prefix="mts_batch_")
    for name in ("specimen_a", "specimen_b"):
        make_mts_experiment(os.path.join(base, name), n_frames=8)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "examples", "scripts", "mts_batch.py")
    proc = subprocess.run([sys.executable, "-m", "app.main", "--run", script, base], cwd=root,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "skip" not in proc.stdout, proc.stdout
    for name in ("specimen_a", "specimen_b"):
        state = project_io.load_project(os.path.join(base, name))
        assert state is not None and state.completed_through == int(Step.EXPORT), name
        assert os.path.isfile(os.path.join(project_io.project_dir(os.path.join(base, name)), "measures.csv"))


def test_gui_workflow_records_a_macro_that_replays_headless():
    """Every MTS window action is recorded as an engine command; the macro reproduces the
    project's exports bit for bit on a copy of the experiment."""
    import shutil
    import subprocess
    import sys

    base = tempfile.mkdtemp(prefix="mts_macro_")
    exp = make_mts_experiment(os.path.join(base, "gui"), n_frames=10)
    w = _main_window()
    win = _plugin_window(w)
    w.session.start_recording()
    win.width_edit.setText("12.5")
    win._on_material_param_changed()
    win._set_root_candidate(exp["root"])
    win._on_load()
    lo, hi = win.crop_range.values()
    win.crop_range.applyValues(lo, hi - 5)  # slider release commits the crop
    win.search_range.applyValues(20, 150)
    win._on_detect_reference()
    _track_in_app(w)
    win.ransac_reproj.setValue(0.5)
    win._on_apply_ransac()
    win._on_export()
    win.measure_checks["angle_deg"].setChecked(False)
    win._on_export_measures()
    script = w.session.stop_recording().script()

    import re

    calls = re.compile(r"(session(?:\.plugin\('\w+'\))?\.\w+)\(")
    lines = [calls.match(line).group(1) for line in script.splitlines() if line.startswith("session.")]
    target = "session.plugin('mts_uniaxial')"
    assert lines == [
        f"{target}.set_specimen", f"{target}.load_experiment", f"{target}.set_crop",
        f"{target}.detect_reference", "session.set_roi", "session.detect_corners", "session.track",
        f"{target}.apply_ransac", f"{target}.export_aligned", f"{target}.export_measures",
    ], script
    assert "resume=False" in script and "search=(20, 150)" in script and "reproj=0.5" in script, script
    assert "app.launch_plugin" not in script

    replay_root = os.path.join(base, "replay")
    shutil.copytree(exp["root"], replay_root, ignore=shutil.ignore_patterns(project_io.PROJECT_DIRNAME))
    gui_paths = project_io.export_paths(win.engine.state)
    gui_measures = os.path.join(project_io.project_dir(exp["root"]), "measures.csv")
    images_dir = os.path.join(exp["root"], "veddac")
    replay_images = os.path.join(replay_root, "veddac")
    macro = os.path.join(base, "macro.py")
    with open(macro, "w", encoding="utf-8") as handle:
        # set_roi etc. are root-independent; the load command and the frame paths move to the copy.
        handle.write(script.replace(images_dir, replay_images).replace(exp["root"], replay_root))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run([sys.executable, "-m", "app.main", "--run", macro], cwd=root,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr

    replayed = project_io.load_project(replay_root)
    assert replayed is not None and replayed.completed_through == int(Step.EXPORT)
    for gui_file, replay_file in zip(gui_paths, project_io.export_paths(replayed)):
        if gui_file.endswith(".npy"):
            assert np.array_equal(np.load(gui_file), np.load(replay_file)), gui_file
        else:
            with open(gui_file) as a, open(replay_file) as b:
                assert a.read() == b.read(), gui_file
    with open(gui_measures) as a, open(os.path.join(project_io.project_dir(replay_root), "measures.csv")) as b:
        assert a.read() == b.read()
    win.close()
    w.close()


def test_engine_checks_inputs_and_reads_saved_progress():
    """The reads behind the window's Experiment step: where the inputs resolve (nothing parsed)
    and what a saved project holds (from its manifest)."""
    from app.scripting import Session

    exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_inputs_"), n_frames=10)
    mts = Session().plugin("mts_uniaxial")
    found = mts.check_inputs(exp["root"], "veddac", "mts")  # a folder holding the .dat is fine
    assert found["images"][1].endswith("VDCCam.log") and found["sensor"].endswith("specimen.dat")
    assert found["images_error"] is None and found["sensor_error"] is None
    missing = mts.check_inputs(exp["root"], "nope", "mts/nope.dat")
    assert missing["images"] is None and "Images folder not found" in missing["images_error"]
    assert missing["sensor"] is None and "Sensor file not found" in missing["sensor_error"]

    assert project_io.saved_progress(exp["root"]) is None
    mts.load_experiment(exp["root"], resume=False)
    assert project_io.saved_progress(exp["root"])["step"] == int(Step.CROP)
    mts.detect_reference(PREFORCE, preforce=0.2)
    progress = project_io.saved_progress(exp["root"])
    assert progress["step"] == int(Step.REFERENCE) and progress["n_images"] == 10
    assert progress["reference"] == (mts.state.ref_image_global, mts.state.last_image_global)


def test_window_steps_unlock_with_the_workflow():
    """The stepper: later steps stay locked until the engine reaches them, a load opens the next
    step, the Track checklist follows the main window, and an upstream change (here from the
    console) locks the steps it invalidated again."""
    from plugins.mts_uniaxial import window as mts_window

    w = _main_window()
    win = _plugin_window(w)
    win._set_root_candidate("")  # whatever an earlier test left as the last folder
    assert win._page == mts_window.EXPERIMENT and win.drop_zone.isVisible()
    assert all(win.nav.state(i) == "locked" for i in range(1, 6))
    win._go_to_step(mts_window.REFERENCE)  # locked: nothing happens
    assert win._page == mts_window.EXPERIMENT and not win.next_btn.isEnabled()

    exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_steps_"), n_frames=10)
    win._set_root_candidate(exp["root"])
    assert not win.drop_zone.isVisible() and win.load_btn.isVisible() and not win.resume_btn.isVisible()
    assert "lists 10 frames" in win.images_status.text()
    win.sensor_edit.setText("mts/missing.dat")
    win._validate_inputs()
    assert not win.load_btn.isEnabled() and "not found" in win.sensor_status.text()
    win.sensor_edit.setText("mts/specimen.dat")
    win._validate_inputs()
    assert win.load_btn.isEnabled()

    win._on_load()
    assert win._page == mts_window.SYNC_CROP and win.nav.state(mts_window.EXPERIMENT) == "done"
    assert win.nav.state(mts_window.TRACK) == "locked"
    assert win._settings["recent"][0] == exp["root"] and win._settings["last_root"] == exp["root"]
    win._go_next()
    assert win._page == mts_window.REFERENCE
    win._on_detect_reference()
    assert win.ref_tiles.isVisible() and win.tile_ref.value.text() == f"Frame {win.engine.state.ref_image_global}"
    assert win.nav.state(mts_window.TRACK) == "open" and win.next_btn.isEnabled()

    win._go_next()
    assert win._page == mts_window.TRACK
    assert win.row_range.glyph._state == "done" and win.row_roi.glyph._state == "active"
    assert not win.track_banner.isVisible() and win.nav.state(mts_window.ANALYZE) == "locked"
    _track_in_app(w)
    assert win.row_roi.glyph._state == "done" and win.row_track.glyph._state == "done"
    assert win.track_banner.isVisible()

    win._go_to_step(mts_window.ANALYZE)
    assert win._page == mts_window.ANALYZE
    for i in range(win.results_tabs.count()):
        win.results_tabs.setCurrentIndex(i)
        assert win.results_plot.has_data(), win.results_tabs.itemData(i)
    assert win.tile_points.value.text() == f"{win.ctx.n_active:,}"
    win.engine.set_incompressible(False)  # true stress needs the flag: its view steps aside
    assert win.results_tabs.currentData() == "pk" and win.results_plot.has_data()

    win.engine.set_force_channel("A")  # from the console: the reference and all after it go
    assert win.nav.state(mts_window.TRACK) == "locked" and win.nav.state(mts_window.ANALYZE) == "locked"
    assert win._page == mts_window.SYNC_CROP and win.force_box.currentData() == "A"
    win.close()
    close_discarding(w)


def test_window_resume_and_start_fresh_buttons():
    """A folder with a saved project offers Resume (no question: the button says it) and Start
    fresh (which asks before deleting the saved work)."""
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox
    from plugins.mts_uniaxial import window as mts_window

    exp = make_mts_experiment(tempfile.mkdtemp(prefix="mts_buttons_"), n_frames=10)
    w = _main_window()
    win = _plugin_window(w)
    win._set_root_candidate(exp["root"])
    win._on_load()
    win._on_detect_reference()
    win.close()

    w2 = _main_window()
    win2 = _plugin_window(w2)
    win2._set_root_candidate(exp["root"])
    assert win2.resume_btn.isVisible() and win2.fresh_btn.isVisible() and not win2.load_btn.isVisible()
    assert "reference set" in win2.project_banner.label.text()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as asked:
        win2.fresh_btn.click()
    assert asked.call_count == 1 and not win2.engine.state.done(Step.LOAD)  # cancelled: untouched
    assert os.path.isfile(os.path.join(project_io.project_dir(exp["root"]), "reference.json"))
    win2.resume_btn.click()
    assert win2.engine.state.done(Step.REFERENCE) and win2._page == mts_window.TRACK
    win2._go_to_step(mts_window.EXPERIMENT)
    assert win2.loaded_banner.isVisible() and not win2.resume_btn.isVisible()
    assert win2.fresh_btn.text() == "Start over…"
    win2.close()
    close_discarding(w)
    close_discarding(w2)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
