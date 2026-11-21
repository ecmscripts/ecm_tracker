"""Headless regression checks for the tracker core pipeline.

Run with:  QT_QPA_PLATFORM=offscreen .venv/bin/python -m tests.test_pipeline
(QT platform only needed for the GUI flow check at the end.)
"""
import os
import sys
import tempfile

import numpy as np

from app.core import settings
from app.core.cleanup import (
    BandFilter,
    Metrics,
    Thresholds,
    build_mask,
    compute_metrics,
    default_thresholds,
    thresholds_from_dict,
    thresholds_to_dict,
)
from app.core.export import export, export_csv
from app.core.feature_detection import DEFAULT_SHI_TOMASI, regular_grid, shi_tomasi
from app.core.image_sequence import ImageSequence, discover, natural_sort_key
from app.core.roi import ROI
from app.core.tracker_io import load_trackers, save_trackers
from app.core.tracking import DEFAULT_LK, track
from tests.synthetic import make_sequence


def test_natural_sort():
    names = ["img_10.png", "img_2.png", "img_1.png", "img_100.png"]
    assert sorted(names, key=natural_sort_key) == [
        "img_1.png",
        "img_2.png",
        "img_10.png",
        "img_100.png",
    ]


def _sequence(n=12, dx=2.0, dy=1.0):
    d = tempfile.mkdtemp(prefix="trk_")
    make_sequence(d, n_frames=n, dx=dx, dy=dy)
    return d, ImageSequence(discover(d))


def test_detection_inside_roi():
    _, seq = _sequence()
    gray = seq.load_gray(0)
    roi = ROI([(60, 50), (240, 50), (240, 180), (60, 180)])
    pts = shi_tomasi(gray, roi.mask(*gray.shape[:2]), DEFAULT_SHI_TOMASI)
    assert len(pts) > 20 and all(roi.contains(x, y) for x, y in pts)
    grid = regular_grid(roi, 20, 20)
    assert len(grid) > 0 and all(roi.contains(x, y) for x, y in grid)


def test_roi_general():
    # Empty ROI: not complete, empty mask, contains nothing.
    roi = ROI()
    assert not roi.is_complete
    assert roi.mask(50, 50).sum() == 0
    assert not roi.contains(10, 10)

    # N-Gon flow: add an arbitrary polyline, finalize with close() (any N >= 3).
    for p in [(10, 10), (40, 10), (25, 40)]:
        roi.add_corner(*p)
    assert not roi.is_complete  # not closed yet
    roi.close()
    assert roi.is_complete and len(roi.corners) == 3
    assert roi.mask(50, 50).sum() > 0 and roi.contains(25, 20)  # inside the triangle

    # Constructing with corners yields an already-closed ROI (the drag-tool/test path).
    rect = ROI([(10, 10), (40, 10), (40, 30), (10, 30)])
    assert rect.is_complete and rect.contains(25, 20) and not rect.contains(100, 100)
    # contains_many mirrors contains over many points at once.
    inside = rect.contains_many([(25, 20), (100, 100), (11, 11)])
    assert list(inside) == [True, False, True]

    # A degenerate 1–2 corner polygon is NOT complete (guards against a fillable empty region).
    assert not ROI([(10, 10)]).is_complete
    degenerate = ROI([(10, 10), (40, 10)])
    assert not degenerate.is_complete
    assert degenerate.mask(50, 50).sum() == 0 and not degenerate.contains(20, 10)

    # A many-vertex circle polygon behaves like any other polygon.
    cx, cy, r = 50.0, 50.0, 20.0
    circle = ROI(
        [
            (cx + r * np.cos(a), cy + r * np.sin(a))
            for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ]
    )
    assert circle.is_complete and len(circle.corners) == 32
    assert circle.contains(cx, cy) and not circle.contains(cx + r + 10, cy)


def test_tracking_recovers_motion_and_fb():
    _, seq = _sequence(dx=2.0, dy=1.0)
    gray = seq.load_gray(0)
    roi = ROI([(60, 50), (240, 50), (240, 180), (60, 180)])
    seeds = shi_tomasi(gray, roi.mask(*gray.shape[:2]), DEFAULT_SHI_TOMASI)
    res = track(seq, 0, 11, seeds, DEFAULT_LK)
    assert res.coords_fw.shape == (12, res.n_points, 2)
    assert res.win_size == DEFAULT_LK["win_size"]  # recorded for the window-size overlay
    assert np.allclose(res.coords_bw[-1], res.coords_fw[-1])  # bw seeded from fw last frame
    ok = res.status_fw[1] == 1
    med = np.median(res.coords_fw[1][ok] - res.coords_fw[0][ok], axis=0)
    assert abs(med[0] - 2.0) < 0.4 and abs(med[1] - 1.0) < 0.4
    finite = np.isfinite(res.fb_mean_error)
    assert finite.sum() > 0.7 * res.n_points
    assert np.median(res.fb_mean_error[finite]) < 1.0
    try:
        res.coords_fw[0, 0, 0] = 0.0
    except ValueError:
        pass
    else:
        raise AssertionError("TrackerResult arrays must be read-only")
    assert track(seq, 0, 11, seeds, DEFAULT_LK, progress_cb=lambda a, b: True) is None


def test_tracking_failure_is_terminal():
    """A failed point stays invalid and frozen even if a later step reports success."""
    from app.core.tracking import _Lane, _track_pass

    seed = np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32)
    responses = [
        (
            np.array([[[999.0, 999.0]], [[21.0, 20.0]]], dtype=np.float32),
            np.array([[0], [1]], dtype=np.uint8),
            np.array([[1.0], [1.0]], dtype=np.float32),
        ),
        (
            np.array([[[500.0, 500.0]], [[22.0, 20.0]]], dtype=np.float32),
            np.ones((2, 1), dtype=np.uint8),
            np.ones((2, 1), dtype=np.float32),
        ),
    ]
    steps = iter(responses)  # OpenCV-shaped (P, 1, 2) / (P, 1) outputs are accepted
    lane = _Lane(3, seed, lambda prev_gray, cur_gray, prev_pts, alive: next(steps))
    done = _track_pass(lambda _i: np.zeros((20, 20), dtype=np.uint8), [0, 1, 2], [lane], None, 4, 0)
    assert done == 2
    coords, status, errors = lane.coords, lane.status, lane.err
    assert status[:, 0].tolist() == [1, 0, 0]
    assert np.all(coords[:, 0] == seed[0])
    assert np.isinf(errors[1:, 0]).all()
    assert status[:, 1].tolist() == [1, 1, 1]


def test_single_frame_distance_is_zero():
    _, seq = _sequence(n=1)
    seeds = np.array([[100.0, 100.0], [150.0, 120.0]], dtype=np.float32)
    result = track(seq, 0, 0, seeds, DEFAULT_LK)
    metrics = compute_metrics(result, None, seq.load_bgr(0).shape[:2])
    assert np.array_equal(metrics.max_step, np.zeros(result.n_points, dtype=np.float32))

    # Construction takes ownership of copied buffers; mutating a caller's source array cannot
    # change a frozen result behind its back.
    from app.models.tracker_result import TrackerResult

    source = result.coords_fw.copy()
    clone = TrackerResult(
        reference_index=0,
        last_index=0,
        coords_fw=source,
        status_fw=result.status_fw,
        err_fw=result.err_fw,
        coords_bw=result.coords_bw,
        status_bw=result.status_bw,
        err_bw=result.err_bw,
        fb_mean_error=result.fb_mean_error,
        fb_max_error=result.fb_max_error,
        win_size=result.win_size,
    )
    source.fill(-1)
    assert not np.array_equal(clone.coords_fw, source)


def _metrics():
    return Metrics(
        n_frames=10,
        n_points=4,
        fail_count_fw=np.array([0, 0, 5, 0]),
        fail_count_bw=np.array([0, 0, 0, 9]),
        max_err_fw=np.array([1.0, 2.0, np.inf, 3.0]),
        mean_err_fw=np.array([0.5, 1.0, np.inf, 1.5]),
        fb_mean=np.array([0.1, 5.0, np.inf, 0.2]),
        fb_max=np.array([0.2, 8.0, np.inf, 0.3]),
        max_step=np.array([2.0, 2.0, np.inf, 50.0]),
        left_image=np.array([False, False, True, True]),
        left_roi=np.array([False, True, False, False]),
    )


def test_build_mask_bands():
    m = _metrics()
    # factory defaults: every filter disabled -> keep all (including the inf point)
    assert build_mask(m, default_thresholds()).all()
    # enable an fb_mean max threshold of 1.0
    thr = Thresholds()
    thr.fb_mean = BandFilter(True, 1.0)
    assert list(build_mask(m, thr)) == [True, False, False, True]
    # add drop-left-image bool
    thr.drop_left_image = True
    assert list(build_mask(m, thr)) == [True, False, False, False]
    # distance max threshold drops the fast + inf points
    thr2 = Thresholds()
    thr2.distance = BandFilter(True, 10.0)
    assert list(build_mask(m, thr2)) == [True, True, False, False]
    # count band keeps points with <= 3 failures
    thr3 = Thresholds()
    thr3.fw_failures = BandFilter(True, 3)
    assert list(build_mask(m, thr3)) == [True, True, False, True]


def test_thresholds_serialization():
    m = _metrics()
    thr = Thresholds(drop_left_roi=True)
    thr.fb_max = BandFilter(True, 7.0, 8.0)
    rebuilt = thresholds_from_dict(thresholds_to_dict(thr))
    assert list(build_mask(m, rebuilt)) == list(build_mask(m, thr))
    assert build_mask(m, thresholds_from_dict({})).all()  # tolerant of empty/partial


def test_settings_persistence():
    d = tempfile.mkdtemp(prefix="cfg_")
    os.environ["TRACKER_CONFIG_DIR"] = d
    try:
        assert settings.get_section("lk") is None
        settings.update_section("lk", {"win_size": 31, "max_level": 2})
        settings.update_section("grid", {"spacing_x": 15})
        assert settings.get_section("lk") == {"win_size": 31, "max_level": 2}
        assert settings.load_settings()["grid"]["spacing_x"] == 15
        settings.update_section("display", {"marker_size": None, "marker_opacity": 999})
        settings.update_section(
            "lk", {"win_size": -1, "epsilon": "not-a-number", "flags": 3}
        )
        from app.models.project_state import DEFAULT_DISPLAY, ProjectState

        state = ProjectState()
        assert state.display_params["marker_size"] == DEFAULT_DISPLAY["marker_size"]
        assert state.display_params["marker_opacity"] == DEFAULT_DISPLAY["marker_opacity"]
        assert state.lk_params == DEFAULT_LK
        assert not any(name.startswith(".settings-") for name in os.listdir(d))

        # Python's JSON parser accepts NaN by default; the settings boundary deliberately does not.
        with open(os.path.join(d, "settings.json"), "w", encoding="utf-8") as f:
            f.write('{"lk": {"epsilon": NaN}}')
        assert settings.load_settings() == {}
    finally:
        os.environ.pop("TRACKER_CONFIG_DIR", None)


def test_export(tmp=None):
    cf = np.arange(3 * 5 * 2, dtype=np.float32).reshape(3, 5, 2)
    mask = np.array([True, False, True, False, True])
    d = tempfile.mkdtemp(prefix="exp_")
    cpath, spath, shape = export(cf, mask, 12, 14, d, "coords")
    assert shape == (3, 3, 2)
    assert np.array_equal(np.load(cpath), cf[:, mask, :])
    assert open(spath).read().strip() == "12 14"


def test_export_csv(tmp=None):
    cf = np.arange(3 * 5 * 2, dtype=np.float32).reshape(3, 5, 2)
    mask = np.array([True, False, True, False, True])
    names = ["a.png", "b.png", "c.png"]
    d = tempfile.mkdtemp(prefix="expcsv_")
    cpath, shape = export_csv(cf, mask, names, d, "coords")
    assert shape == (3, 3, 2)
    assert cpath.endswith("coords.csv")

    lines = open(cpath).read().splitlines()
    assert lines[0] == "filename,p1x,p1y,p2x,p2y,p3x,p3y"
    assert len(lines) == 4  # header + 3 frames

    expected = cf[:, mask, :].reshape(3, 6)
    for i, name in enumerate(names):
        cells = lines[i + 1].split(",")
        assert cells[0] == name
        assert np.allclose(np.array(cells[1:], dtype=np.float32), expected[i])


def test_gui_pipeline():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication, QFileDialog

    app = QApplication.instance() or QApplication(sys.argv)
    src, _ = _sequence()
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    ngon.on_right_press(QPointF(60, 180), None)  # right-click closes the polygon
    w._detect_shi_tomasi()
    w.state.lk_params["flags"] = 0  # This test exercises photometric upper thresholds.
    w._run_tracking()
    assert w.state.result is not None
    w._open_cleanup()
    # enable the OpenCV-error filter at the median so roughly half the points drop
    finite = w._cleanup_metrics.max_err_fw[np.isfinite(w._cleanup_metrics.max_err_fw)]
    thresh = round(float(np.median(finite)), 3)
    row = w._cleanup_dialog.opencv_error
    row.enable.setChecked(True)
    row.set_band(BandFilter(True, thresh, row.band().cap))
    applied = row.band().hi
    w._cleanup_apply()
    kept = int(w.state.active_mask.sum())
    assert 0 < kept < w.state.result.n_points, (kept, w.state.result.n_points, applied)
    w._cleanup_undo()
    assert int(w.state.active_mask.sum()) == w.state.result.n_points
    # Save parameters -> persists cleanup section; reopening loads it as defaults
    w._cleanup_dialog._on_save()
    saved = settings.get_section("cleanup")["opencv_error"]
    assert saved["enabled"] is True and "cap" in saved and "lo" not in saved
    w._cleanup_dialog.reject()
    app.processEvents()
    w._open_cleanup()
    assert w._cleanup_dialog.opencv_error.enable.isChecked()
    assert abs(w._cleanup_dialog.opencv_error.band().hi - applied) < 1e-6
    w._cleanup_dialog.reject()
    app.processEvents()

    out = os.path.join(tempfile.mkdtemp(prefix="out_"), "coords.npy")
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (out, ""))
    w._export()
    assert os.path.exists(out) and os.path.exists(
        os.path.join(os.path.dirname(out), "sequence.txt")
    )

    out_csv = os.path.join(tempfile.mkdtemp(prefix="outcsv_"), "coords.csv")
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (out_csv, ""))
    w._export_csv()
    assert os.path.exists(out_csv)
    assert open(out_csv).readline().startswith("filename,p1x,p1y")


def test_roi_shape_tools():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    src, _ = _sequence()
    from app.gui.main_window import MainWindow
    from app.gui.roi_tools import CIRCLE_SEGMENTS

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)

    # Rectangle: full menu -> begin -> drag -> commit path.
    w._begin_roi_definition("rectangle")
    assert w.define_roi_action.isChecked()
    rect = w.canvas._interaction
    rect.on_press(QPointF(60, 50), None)
    rect.on_move(QPointF(240, 180), None)
    assert w.state.roi is not None and w.state.roi.is_complete  # live preview
    rect.on_release(QPointF(240, 180), None)
    assert w.state.roi.is_complete and len(w.state.roi.corners) == 4
    assert not w.define_roi_action.isChecked()

    # Circle: press center, drag out a radius -> a CIRCLE_SEGMENTS-gon.
    w._begin_roi_definition("circle")
    circ = w.canvas._interaction
    circ.on_press(QPointF(150, 110), None)
    circ.on_release(QPointF(150, 160), None)  # radius 50
    assert w.state.roi.is_complete and len(w.state.roi.corners) == CIRCLE_SEGMENTS
    assert w.state.roi.contains(150, 110)  # center inside

    # A degenerate (no-drag) gesture cancels the in-progress definition and keeps the previous ROI.
    previous = w.state.roi
    w._begin_roi_definition("rectangle")
    tool = w.canvas._interaction
    tool.on_press(QPointF(10, 10), None)
    tool.on_release(QPointF(11, 11), None)
    assert w.state.roi is previous and not w.define_roi_action.isChecked()

    # N-Gon: left-click arbitrary points (no preset count); right-click closes it.
    w._begin_roi_definition("ngon")
    assert w.define_roi_action.isChecked()
    ngon = w.canvas._interaction
    ngon.on_press(QPointF(60, 50), None)
    ngon.on_right_press(QPointF(60, 50), None)  # <3 points: must not close
    assert not w.state.roi.is_complete and w.define_roi_action.isChecked()
    for c in [(240, 50), (240, 180), (150, 220), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    assert not w.state.roi.is_complete  # left-clicks never auto-close
    assert w.define_roi_action.isChecked() and len(w.state.roi.corners) == 5
    ngon.on_right_press(QPointF(60, 180), None)  # right-click closes
    assert w.state.roi.is_complete and len(w.state.roi.corners) == 5
    assert not w.define_roi_action.isChecked()


def test_partial_ngon_discarded_on_frame_navigation():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    src, _ = _sequence()
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)

    # Start an N-Gon and place only 2 corners without closing (definition still in progress).
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50)]:
        ngon.on_press(QPointF(*c), None)
    assert w.define_roi_action.isChecked() and not w.state.roi.is_complete

    # Navigating off the reference frame must discard the partial ROI, not orphan it.
    w._on_current_changed(1)
    assert w.state.roi is None
    assert not w.define_roi_action.isChecked()


def test_display_settings():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    src, _ = _sequence()
    from app.gui.main_window import MainWindow
    from app.models.project_state import DEFAULT_DISPLAY, ProjectState

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    # defaults merged onto fresh state
    assert set(w.state.display_params) == set(DEFAULT_DISPLAY)

    w._load_paths(discover(src), src)
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    ngon.on_right_press(QPointF(60, 180), None)  # right-click closes the polygon
    w._detect_shi_tomasi()
    w._run_tracking()
    assert w.state.result is not None

    # Each display config must paint without raising (render into an off-screen pixmap).
    def _paint():
        w.canvas.render(QPixmap(w.canvas.size()))

    w._go_to_frame(w.state.last_index)  # trails and arrows need frames after the reference
    for cfg in (
        dict(show_markers=True, marker_size=10, marker_opacity=50, show_window_box=True, show_roi=True),
        dict(show_markers=False, marker_size=1, marker_opacity=0, show_window_box=False, show_roi=False),
        dict(show_markers=True, marker_size=3, marker_opacity=100, show_window_box=True, show_roi=True),
        dict(color_by="fb_error", trail="full", show_vectors=True, vector_scale=4.0),
        dict(color_by="displacement", trail="none", show_vectors=True),
        dict(color_by="uniform", trail="previous", show_vectors=False),
    ):
        w.state.display_params = dict(DEFAULT_DISPLAY, **cfg)
        _paint()
    # The cleanup preview's kept/dropped colors take precedence over a color scale.
    w.state.display_params = dict(DEFAULT_DISPLAY, color_by="fb_error", trail="full")
    keep = np.ones(w.state.result.n_points, dtype=bool)
    keep[::2] = False
    w.canvas.set_preview_mask(keep)
    groups = w.canvas._point_groups(np.arange(w.state.result.n_points), w.state.n_cut - 1)
    assert [len(points) for _, points, _ in groups] == [int(keep.sum()), int((~keep).sum())]
    _paint()
    w.canvas.set_preview_mask(None)

    # Live callback applies; cancel restores the pre-dialog snapshot.
    w.state.display_params = dict(DEFAULT_DISPLAY)
    from app.gui.dialogs import DisplayDialog

    seen = {}
    dlg = DisplayDialog(w.state.display_params, lambda v: seen.update(v), w)
    dlg.marker_size.setValue(12)
    assert seen["marker_size"] == 12
    assert dlg.values()["marker_size"] == 12
    dlg.reject()

    # The opened-dialog path saves on accept and restores on reject.
    w.state.display_params = dict(DEFAULT_DISPLAY, marker_size=7)
    settings.update_section("display", {"marker_opacity": 33})
    assert ProjectState().display_params["marker_opacity"] == 33


def test_app_icon():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # keep referenced (GC guard)
    assert app is not None
    from app.gui.icon_loader import load_app_icon

    icon = load_app_icon()
    assert not icon.isNull()
    assert icon.availableSizes()  # several sizes registered for window/taskbar use


def test_navigation_buttons():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # keep referenced (GC guard)
    assert app is not None
    src, _ = _sequence(n=12)
    from app.gui.icon_loader import _ICON_DIR
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w._load_paths(discover(src), src)
    total = w.state.total_images
    assert total == 12

    # A reference..last range distinct from the sequence ends.
    w._on_range_edited(2, 11)  # timeline edits; nothing to discard yet, so no question
    w._on_range_edited(2, 8)
    assert w.state.reference_index == 2 and w.state.last_index == 8

    # Reference / Last buttons jump Current to those frames.
    w.go_reference_action.trigger()
    assert w.state.current_index == 2
    w.go_last_action.trigger()
    assert w.state.current_index == 8

    # Prev / Next step Current by one.
    w.next_frame_action.trigger()
    assert w.state.current_index == 9
    w.prev_frame_action.trigger()
    assert w.state.current_index == 8

    # Boundaries: Prev disabled at frame 0, Next disabled at the last frame.
    w._go_to_frame(0)
    assert w.state.current_index == 0
    assert not w.prev_frame_action.isEnabled() and w.next_frame_action.isEnabled()
    w._go_to_frame(total - 1)
    assert w.state.current_index == total - 1
    assert not w.next_frame_action.isEnabled() and w.prev_frame_action.isEnabled()

    # Each nav action is backed by a real SVG (QSvgRenderer fails silently otherwise).
    for action, name in [
        (w.go_reference_action, "skip-back"),
        (w.prev_frame_action, "chevron-left"),
        (w.next_frame_action, "chevron-right"),
        (w.go_last_action, "skip-forward"),
    ]:
        assert not action.icon().isNull()
        assert os.path.exists(os.path.join(_ICON_DIR, f"{name}.svg"))

    # ←/→ are bound to the canvas (WidgetWithChildrenShortcut), NOT window-global: a
    # window-wide shortcut on these navigation keys conflicts with sliders/tables/plugin
    # windows and crashes plugin launch. Keep them canvas-scoped.
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence

    assert w._prev_frame_shortcut.key() == QKeySequence(Qt.Key.Key_Left)
    assert w._next_frame_shortcut.key() == QKeySequence(Qt.Key.Key_Right)
    for sc in (w._prev_frame_shortcut, w._next_frame_shortcut):
        assert sc.parent() is w.canvas
        assert sc.context() == Qt.ShortcutContext.WidgetWithChildrenShortcut

    # The jumps live in the View menu (the timeline replaced the ribbon's NAVIGATE group).
    view_menu = next(a.menu() for a in w.menuBar().actions() if a.text() == "&View")
    for action in (w.go_reference_action, w.prev_frame_action, w.next_frame_action, w.go_last_action):
        assert action in view_menu.actions()
    assert "NAVIGATE" not in [group.title for group in w.ribbon.groups]


def test_ribbon_adapts_to_width():
    """Every ribbon tool stays reachable at any width: labels, then icons only, then the groups
    that do not fit move into the More menu (QToolBar's own overflow never takes over)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMenu, QToolButton

    app = QApplication.instance() or QApplication(sys.argv)  # keep referenced (GC guard)
    from app.gui.main_window import MainWindow
    from tests.windows import close_discarding

    w = MainWindow()
    try:
        ribbon = w.ribbon
        # The ribbon never asks the toolbar for more than its More button, so the toolbar's
        # own (glyph-less) overflow button can never hide a group.
        assert ribbon.minimumSizeHint().width() == ribbon.sizeHint().width() < 120

        widths = ribbon._measure()
        separators = 21 * (len(ribbon.groups) - 1)
        full, compact = sum(widths[False]) + separators, sum(widths[True]) + separators
        assert compact < full

        ribbon.resize(full + 10, 80)
        ribbon._fit()
        assert not ribbon.is_compact() and not ribbon.hidden_groups() and ribbon.more_group.isHidden()
        assert all(b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextUnderIcon
                   for g in ribbon.groups for b in g.buttons)

        ribbon.resize(compact + 10, 80)
        ribbon._fit()
        assert ribbon.is_compact() and not ribbon.hidden_groups() and ribbon.more_group.isHidden()
        assert all(b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
                   for g in ribbon.groups for b in g.buttons)

        for width in (compact - 10, 400, 0):
            ribbon.resize(width, 80)
            ribbon._fit()
            hidden = ribbon.hidden_groups()
            assert hidden and not ribbon.more_group.isHidden()
            shown = ribbon.groups[:len(ribbon.groups) - len(hidden)]
            assert all(not g.isHidden() for g in shown) and all(g.isHidden() for g in hidden)
            assert "VIEW" in [g.title for g in hidden] or width > 400
            # Every hidden action is in the More menu: directly, as a proxy (the accent Run
            # button's white glyph), or as a submenu for the dropdown buttons.
            ribbon._fill_more_menu()
            entries = ribbon.more_menu.actions()
            texts = [a.text() for a in entries]
            for group in hidden:
                for action in group.tool_actions:
                    if action in group.menus:
                        submenu = next(a.menu() for a in entries if isinstance(a.menu(), QMenu)
                                       and a.text() == action.iconText())
                        assert submenu.actions() == group.menus[action].actions()
                    else:
                        assert action in entries or action.text() in texts
            ribbon._fill_more_menu()  # rebuilding replaces the entries, nothing piles up
            assert len(ribbon.more_menu.actions()) == len(entries)

        # The menu's Run proxy follows the real action's enabled state and triggers it.
        ribbon.resize(0, 80)
        ribbon._fit()
        ribbon._fill_more_menu()
        run = next(a for a in ribbon.more_menu.actions() if a.text() == w.run_tracking_action.text())
        assert run is not w.run_tracking_action and run.isEnabled() == w.run_tracking_action.isEnabled()

        # Widening again restores everything.
        ribbon.resize(full + 10, 80)
        ribbon._fit()
        assert not ribbon.is_compact() and not ribbon.hidden_groups() and ribbon.more_group.isHidden()
        assert not [b for b in w._toolbar.findChildren(QToolButton)
                    if b.objectName() == "qt_toolbar_ext_button" and b.isVisible()]
    finally:
        close_discarding(w)


def test_point_tools():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # keep referenced (GC guard)
    assert app is not None
    src, _ = _sequence()
    from app.gui.main_window import MainWindow
    from app.gui.point_tools import AddPointsTool, DeletePointsTool

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)

    # On the reference frame, before tracking: both tools available.
    assert w.add_points_action.isEnabled() and w.delete_points_action.isEnabled()
    assert not w.run_tracking_action.isEnabled()  # no seed points yet

    # Add: each click appends one seed point (anywhere — no ROI required).
    add = AddPointsTool(w)
    for p in [(80, 60), (120, 90), (200, 150)]:
        add.on_press(QPointF(*p), None)
    assert w.state.features is not None and len(w.state.features) == 3
    assert tuple(w.state.features[-1]) == (200.0, 150.0)
    assert w.run_tracking_action.isEnabled()  # the first add enabled Run

    # Delete (seed mode): removes the nearest point; a click far from any point is a no-op.
    dele = DeletePointsTool(w)
    dele.on_press(QPointF(120, 90), None)
    assert len(w.state.features) == 2
    assert all(tuple(pt) != (120.0, 90.0) for pt in w.state.features)
    dele.on_press(QPointF(5, 5), None)
    assert len(w.state.features) == 2

    # Mutual exclusivity via the real activation path (the QActions).
    w.add_points_action.setChecked(True)
    assert isinstance(w.canvas._interaction, AddPointsTool)
    w.delete_points_action.setChecked(True)
    assert not w.add_points_action.isChecked()
    assert isinstance(w.canvas._interaction, DeletePointsTool)

    # Beginning an ROI definition deactivates the point tools (and drops their interaction).
    w._begin_roi_definition("ngon")
    assert not w.add_points_action.isChecked() and not w.delete_points_action.isChecked()
    assert not isinstance(w.canvas._interaction, (AddPointsTool, DeletePointsTool))
    w._cancel_roi_definition()

    # A tracking result disables AND deactivates Add, but Delete stays live for tracked points.
    w.add_points_action.setChecked(True)
    w._run_tracking()
    assert w.state.result is not None
    assert not w.add_points_action.isEnabled() and not w.add_points_action.isChecked()
    assert w.delete_points_action.isEnabled()  # current frame is in the tracked range

    # Delete (tracked mode): clicking a tracked point drops it via the undoable mask path.
    before = int(w.state.active_mask.sum())
    undo_before = len(w.state.undo_stack)
    DeletePointsTool(w).on_press(QPointF(80, 60), None)  # cut 0 coords == the seed positions
    assert int(w.state.active_mask.sum()) == before - 1
    assert len(w.state.undo_stack) == undo_before + 1


def test_point_manager():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # keep referenced (GC guard)
    assert app is not None
    src, _ = _sequence()
    from app.gui.main_window import MainWindow
    from app.gui.point_tools import AddPointsTool
    from app.gui.point_manager import PointSelectInteraction

    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)

    # --- pre-track: seed points, single "i / N" column, no error metrics ----
    add = AddPointsTool(w)
    for p in [(80, 60), (120, 90), (200, 150)]:
        add.on_press(QPointF(*p), None)
    assert w.point_manager_action.isEnabled()

    w._open_point_manager()
    dlg = w._point_manager
    assert dlg is not None
    assert dlg.table.rowCount() == 3
    assert dlg.table.columnCount() == 1  # no error columns before tracking
    assert isinstance(w.canvas._interaction, PointSelectInteraction)  # owns the slot

    # canvas -> list: clicking the middle seed selects its row (and only its row).
    dlg.handle_canvas_click(QPointF(120, 90), Qt.KeyboardModifier.NoModifier)
    assert dlg.selected_point_indices() == [1]

    # list -> delete: select two rows, delete removes those seeds directly (not undoable).
    dlg._select_rows([0, 2])
    assert set(dlg.selected_point_indices()) == {0, 2}
    w._point_manager_delete()
    assert len(w.state.features) == 1
    assert tuple(w.state.features[0]) == (120.0, 90.0)  # the unselected seed survived
    assert dlg.table.rowCount() == 1  # rebuilt

    w._point_manager.reject()
    app.processEvents()
    assert w._point_manager is None
    assert not isinstance(w.canvas._interaction, PointSelectInteraction)  # slot released

    # --- post-track: tracked points, three columns, undoable delete ---------
    w.state.features = None
    for p in [(80, 60), (120, 90), (200, 150)]:
        add.on_press(QPointF(*p), None)
    w._run_tracking()
    assert w.state.result is not None

    w._open_point_manager()
    dlg = w._point_manager
    assert dlg.table.columnCount() == 3  # Point, FB mean, OpenCV mean
    assert dlg.table.rowCount() == int(w.state.active_mask.sum())

    # canvas -> list selects a tracked point (cut 0 coords == seed positions)...
    dlg.handle_canvas_click(QPointF(80, 60), Qt.KeyboardModifier.NoModifier)
    assert len(dlg.selected_point_indices()) == 1
    # ...and Delete drops it via the undoable mask path; mask_changed rebuilds the table.
    before = int(w.state.active_mask.sum())
    undo_before = len(w.state.undo_stack)
    w._point_manager_delete()
    assert int(w.state.active_mask.sum()) == before - 1
    assert len(w.state.undo_stack) == undo_before + 1
    assert dlg.table.rowCount() == before - 1

    # Ctrl-click on the canvas extends the selection (no signal loop / crash).
    dlg.handle_canvas_click(QPointF(120, 90), Qt.KeyboardModifier.NoModifier)
    dlg.handle_canvas_click(QPointF(200, 150), Qt.KeyboardModifier.ControlModifier)
    assert len(dlg.selected_point_indices()) == 2

    w._point_manager.reject()
    app.processEvents()
    assert w._point_manager is None


def test_reference_change_clears_manual_seeds_and_failed_load_is_transactional():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication(sys.argv)
    assert app is not None
    src, _ = _sequence(n=4)
    from app.gui.main_window import MainWindow

    w = MainWindow()
    w._load_paths(discover(src), src)
    w.state.features = np.array([[10.0, 20.0]], dtype=np.float32)
    w.state.roi = None
    w.set_frame_range(1, w.state.last_index)
    assert w.state.features is None

    # A missing/corrupt candidate must not replace or reset the active project.
    w.state.features = np.array([[30.0, 40.0]], dtype=np.float32)
    sequence = w.state.sequence
    original_critical = QMessageBox.critical
    QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    try:
        assert not w._load_paths([os.path.join(src, "missing.png")], src)
    finally:
        QMessageBox.critical = original_critical
    assert w.state.sequence is sequence
    assert np.array_equal(w.state.features, np.array([[30.0, 40.0]], dtype=np.float32))


def test_tracker_fingerprint_rejects_same_length_wrong_sequence():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    assert app is not None
    from app.gui.main_window import MainWindow

    src_a, _ = _sequence(n=4, dx=1.0, dy=0.0)
    src_b, _ = _sequence(n=4, dx=4.0, dy=2.0)
    w1 = MainWindow()
    w1._load_paths(discover(src_a), src_a)
    w1.state.features = np.array([[100.0, 100.0]], dtype=np.float32)
    path = os.path.join(tempfile.mkdtemp(prefix="trkfp_"), "trackers.npz")
    w1.save_trackers_to(path)

    w2 = MainWindow()
    w2._load_paths(discover(src_b), src_b)
    try:
        w2.load_trackers_from(path)
    except ValueError as exc:
        assert "different image sequence" in str(exc)
    else:
        raise AssertionError("same-length but different image content should be rejected")


_RESULT_KEYS = (
    "coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
    "fb_mean_error", "fb_max_error",
)


def test_tracker_io_roundtrip():
    _, seq = _sequence(dx=2.0, dy=1.0)
    gray = seq.load_gray(0)
    roi = ROI([(60, 50), (240, 50), (240, 180), (60, 180)])
    seeds = shi_tomasi(gray, roi.mask(*gray.shape[:2]), DEFAULT_SHI_TOMASI)
    res = track(seq, 0, 11, seeds, DEFAULT_LK)
    mask = np.ones(res.n_points, dtype=bool)
    mask[::3] = False  # make the active mask non-trivial
    result_arrays = {k: getattr(res, k) for k in _RESULT_KEYS}

    d = tempfile.mkdtemp(prefix="trkio_")
    path = save_trackers(
        os.path.join(d, "t.npz"),
        total_images=12, reference_index=0, last_index=11, current_index=3,
        features=seeds, roi_corners=roi.corners, active_mask=mask,
        result_arrays=result_arrays, win_size=res.win_size,
        lk_params=DEFAULT_LK, shi_tomasi_params=DEFAULT_SHI_TOMASI, grid_params={"spacing_x": 5},
        sequence_fingerprint="a" * 64,
    )
    b = load_trackers(path)
    assert b["has_result"] and b["total_images"] == 12
    assert (b["reference_index"], b["last_index"], b["current_index"]) == (0, 11, 3)
    assert np.allclose(b["features"], seeds.astype(np.float32))
    assert np.array_equal(b["active_mask"], mask)
    for k in _RESULT_KEYS:
        a, got = np.asarray(result_arrays[k]), b["result_arrays"][k]
        if np.issubdtype(a.dtype, np.floating):
            assert np.allclose(got, a.astype(np.float32), equal_nan=True)  # inf compares equal
        else:
            assert np.array_equal(got, a)
    assert np.allclose(np.array(b["roi_corners"]), np.array(roi.corners))
    assert b["win_size"] == res.win_size
    assert b["lk_params"]["win_size"] == DEFAULT_LK["win_size"]
    assert b["grid_params"]["spacing_x"] == 5

    # Reference-only (no tracking): conditional arrays omitted entirely.
    path2 = save_trackers(
        os.path.join(d, "ref.npz"),
        total_images=12, reference_index=0, last_index=11, current_index=0,
        features=seeds, roi_corners=None, active_mask=None, result_arrays=None,
        win_size=DEFAULT_LK["win_size"], lk_params=DEFAULT_LK,
        shi_tomasi_params=DEFAULT_SHI_TOMASI, grid_params={},
        sequence_fingerprint="a" * 64,
    )
    b2 = load_trackers(path2)
    assert not b2["has_result"]
    assert b2["result_arrays"] is None and b2["active_mask"] is None and b2["roi_corners"] is None
    assert np.allclose(b2["features"], seeds.astype(np.float32))


def test_tracker_io_rejects_bad_files():
    import json

    d = tempfile.mkdtemp(prefix="trkbad_")

    def _expect_valueerror(path):
        try:
            load_trackers(path)
        except ValueError:
            return
        raise AssertionError(f"{path} should have raised ValueError")

    # Wrong format string.
    p = os.path.join(d, "fmt.npz")
    np.savez(p, features=np.zeros((3, 2), np.float32),
             meta=np.array(json.dumps({"format": "nope", "version": 1})))
    _expect_valueerror(p)

    # Unsupported version.
    p = os.path.join(d, "ver.npz")
    np.savez(p, features=np.zeros((3, 2), np.float32), meta=np.array(json.dumps(
        {"format": "ecmtracker-trackers", "version": 999, "total_images": 3,
         "reference_index": 0, "last_index": 2, "has_result": False})))
    _expect_valueerror(p)

    # Claims a result but the tracked arrays are the wrong shape.
    p = os.path.join(d, "shape.npz")
    np.savez(
        p, features=np.zeros((3, 2), np.float32),
        coords_fw=np.zeros((5, 9, 2), np.float32), status_fw=np.zeros((5, 9), np.uint8),
        err_fw=np.zeros((5, 9), np.float32), coords_bw=np.zeros((5, 9, 2), np.float32),
        status_bw=np.zeros((5, 9), np.uint8), err_bw=np.zeros((5, 9), np.float32),
        fb_mean_error=np.zeros(9, np.float32), fb_max_error=np.zeros(9, np.float32),
        active_mask=np.ones(9, bool),
        meta=np.array(json.dumps(
            {"format": "ecmtracker-trackers", "version": 1, "total_images": 3,
             "reference_index": 0, "last_index": 2, "has_result": True})),
    )
    _expect_valueerror(p)

    # A plain .npy is not a tracker bundle.
    p = os.path.join(d, "plain.npy")
    np.save(p, np.zeros((3, 2), np.float32))
    _expect_valueerror(p)

    # Required frame metadata must produce a controlled ValueError, never an escaping KeyError.
    p = os.path.join(d, "missing_meta.npz")
    np.savez(
        p,
        features=np.zeros((3, 2), np.float32),
        meta=np.array(json.dumps({"format": "ecmtracker-trackers", "version": 1})),
    )
    _expect_valueerror(p)

    # Every result array is shape-validated, not only coords_fw.
    p = os.path.join(d, "bad_status.npz")
    n, points = 3, 2
    arrays = {
        "coords_fw": np.zeros((n, points, 2), np.float32),
        "status_fw": np.ones((1, points), np.uint8),  # deliberately wrong frame axis
        "err_fw": np.zeros((n, points), np.float32),
        "coords_bw": np.zeros((n, points, 2), np.float32),
        "status_bw": np.ones((n, points), np.uint8),
        "err_bw": np.zeros((n, points), np.float32),
        "fb_mean_error": np.zeros(points, np.float32),
        "fb_max_error": np.zeros(points, np.float32),
        "active_mask": np.ones(points, bool),
    }
    np.savez(
        p,
        features=np.zeros((points, 2), np.float32),
        meta=np.array(json.dumps({
            "format": "ecmtracker-trackers", "version": 1, "total_images": n,
            "reference_index": 0, "last_index": n - 1, "has_result": True,
        })),
        **arrays,
    )
    _expect_valueerror(p)


def test_tracker_v1_migrates_revived_tracks():
    import json

    d = tempfile.mkdtemp(prefix="trkv1_")
    p = os.path.join(d, "legacy.npz")
    coords = np.array([[[1.0, 1.0]], [[999.0, 999.0]], [[5.0, 5.0]]], np.float32)
    status = np.array([[1], [0], [1]], np.uint8)
    error = np.zeros((3, 1), np.float32)
    np.savez(
        p,
        features=np.array([[1.0, 1.0]], np.float32),
        coords_fw=coords,
        status_fw=status,
        err_fw=error,
        coords_bw=coords.copy(),
        status_bw=np.ones((3, 1), np.uint8),
        err_bw=error.copy(),
        fb_mean_error=np.zeros(1, np.float32),
        fb_max_error=np.zeros(1, np.float32),
        active_mask=np.ones(1, bool),
        meta=np.array(json.dumps({
            "format": "ecmtracker-trackers", "version": 1, "total_images": 3,
            "reference_index": 0, "last_index": 2, "has_result": True,
        })),
    )
    bundle = load_trackers(p)
    arrays = bundle["result_arrays"]
    assert arrays["status_fw"][:, 0].tolist() == [1, 0, 0]
    assert np.all(arrays["coords_fw"][:, 0] == np.array([1.0, 1.0]))


def test_save_load_trackers_gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp(prefix="cfg_")
    from unittest.mock import patch
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    app = QApplication.instance() or QApplication(sys.argv)
    src, _ = _sequence(n=12)
    from app.gui.main_window import MainWindow

    # Don't let modal dialogs block the headless run.
    QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)

    # --- session A: a non-default range, ROI, seeds, track, partial cleanup, save ---
    w = MainWindow()
    w.resize(1000, 700)
    w.show()
    w._load_paths(discover(src), src)
    w._on_range_edited(1, 9)
    w._go_to_frame(1)  # ROI may only be defined on the reference frame
    w._begin_roi_definition("ngon")
    ngon = w.canvas._interaction
    for c in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        ngon.on_press(QPointF(*c), None)
    ngon.on_right_press(QPointF(60, 180), None)
    w._detect_shi_tomasi()
    w._run_tracking()
    assert w.state.result is not None
    keep = np.ones(w.state.result.n_points, dtype=bool)
    keep[0] = False
    w.apply_keep_mask(keep)  # drop one point so the mask isn't all-True

    exp_features = w.state.features.copy()
    exp_coords = w.state.result.coords_fw.copy()
    exp_mask = w.state.active_mask.copy()
    exp_roi = np.array(w.state.roi.corners)
    exp_ref, exp_last = w.state.reference_index, w.state.last_index

    out = os.path.join(tempfile.mkdtemp(prefix="trk_"), "session.npz")
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (out, ""))
    w._save_trackers()
    assert os.path.exists(out)

    # --- session B: fresh window + same sequence, load overlays it all back ---
    w2 = MainWindow()
    w2.resize(1000, 700)
    w2.show()
    w2._load_paths(discover(src), src)
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (out, ""))
    w2._load_trackers()
    assert w2.state.result is not None
    assert (w2.state.reference_index, w2.state.last_index) == (exp_ref, exp_last)
    assert np.array_equal(w2.state.features, exp_features)
    assert np.allclose(w2.state.result.coords_fw, exp_coords)
    assert np.array_equal(w2.state.active_mask, exp_mask)
    assert w2.state.roi is not None and np.allclose(np.array(w2.state.roi.corners), exp_roi)
    # A loaded result enables export, just like a fresh track. The range stays editable, but
    # the timeline asks before a change discards the result.
    assert w2.timeline.frames_enabled()
    assert w2.export_action.isEnabled() and not w2.define_roi_action.isChecked()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as ask:
        w2._on_range_edited(exp_ref, exp_last - 1)
    assert ask.called and w2.state.result is not None
    assert w2.timeline.last.value() == exp_last  # the declined edit is undone on the timeline

    # --- mismatch: loading onto a different-length sequence is refused ---
    src8, _ = _sequence(n=8)
    w3 = MainWindow()
    w3._load_paths(discover(src8), src8)
    w3._load_trackers()  # getOpenFileName still returns the 12-frame file
    assert w3.state.result is None and w3.state.features is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
