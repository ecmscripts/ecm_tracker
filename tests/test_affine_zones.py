"""Checks for the Affine Zone Tool's scripting engine and its GUI → macro → headless replay.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_affine_zones
The engine checks are Qt-free; the GUI check builds a real MainWindow (offscreen).
"""
import csv
import os
import subprocess
import sys
import tempfile
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import cv2
import numpy as np

from app.core.image_sequence import discover
from app.scripting import Session, SessionError
from tests.synthetic import make_sequence
from tests.windows import close_discarding

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZONE = [(60, 50), (240, 50), (240, 180), (60, 180)]
_APP = None


def _app():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    return _APP


def _rogue_sequence(n_frames=8):
    """A translating sequence (+2, +1 px/frame) whose block at x 115..175, y 95..155 shows texture
    moving differently (+3, -2 px/frame): points tracked there are RANSAC outliers of the zone."""
    directory = tempfile.mkdtemp(prefix="zones_seq_")
    paths = make_sequence(directory, n_frames=n_frames, dx=2.0, dy=1.0)
    rng = np.random.default_rng(7)
    texture = np.full((200, 200, 3), 30, np.uint8)
    for _ in range(120):
        x, y = int(rng.integers(0, 200)), int(rng.integers(0, 200))
        size, shade = int(rng.integers(3, 10)), int(rng.integers(80, 255))
        cv2.rectangle(texture, (x, y), (x + size, y + size), (shade, shade, shade), -1)
    for t, path in enumerate(paths):
        image = cv2.imread(path)
        ox, oy = 60 - 3 * t, 60 + 2 * t
        image[95:155, 115:175] = texture[oy:oy + 60, ox:ox + 60]
        cv2.imwrite(path, image)
    return directory


def _tracked_session(directory=None):
    session = Session()
    session.open_directory(directory or _rogue_sequence())
    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=200)
    session.track()
    return session


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"{fn.__name__} did not raise {exc_type.__name__}")


# ---------------------------------------------------------------------- headless engine
def test_engine_errors_without_data():
    session = Session()
    zones = session.plugin("affine_zones")
    assert session.plugin("affine_zones") is zones  # one engine per session
    _raises(SessionError, zones.add_zone, ZONE)  # no sequence yet
    session.open_directory(_rogue_sequence(4))
    _raises(ValueError, zones.add_zone, ZONE[:2])  # too few vertices
    _raises(ValueError, zones.add_zone, [(0, 0), (1, float("nan")), (2, 2)])
    _raises(ValueError, zones.add_zone, ZONE, "red")  # colors are '#rrggbb'
    _raises(SessionError, zones.add_all_points_zone)  # no tracking result
    z = zones.add_zone(ZONE)
    assert z == 0 and zones.zones[0].polygon[0] == (60.0, 50.0)
    _raises(SessionError, zones.apply_ransac, 0)
    _raises(SessionError, zones.export_csv, os.path.join(tempfile.mkdtemp(), "z.csv"))
    _raises(IndexError, zones.remove_zone, 3)
    _raises(ValueError, zones.remove_zone, 0.5)
    assert zones.stretches() == [None] and zones.series() is None
    assert zones.ransac_preview(0) is None


def test_engine_workflow_headless():
    session = _tracked_session()
    zones = session.plugin("affine_zones")
    events = []
    zones.add_listener(events.append)
    recorder = session.start_recording()

    z = zones.add_zone(ZONE)
    hull = zones.add_all_points_zone()
    assert (z, hull) == (0, 1) and len(zones.zones) == 2
    assert zones.zones[0].color == "#2563eb" and zones.zones[1].color == "#16a34a"
    assert events == [frozenset({zones.ZONES})] * 2

    last = session.last_index
    stretches = zones.stretches(last)
    assert all(s is not None and s.n_points >= 3 for s in stretches)
    assert stretches[0].point_ids.max() < session.n_points and stretches[0].lambda_1 >= stretches[0].lambda_2
    assert abs(zones.stretches(session.reference_index)[0].lambda_1 - 1.0) < 1e-9  # F = I on the reference
    series = zones.series()
    assert series.lambda_1.shape == (2, session.n_range_frames)
    assert list(series.frame_indices) == list(range(session.reference_index, last + 1))

    _raises(ValueError, zones.apply_ransac, 0, frame=last + 1)
    _raises(ValueError, zones.apply_ransac, 0, sample_size=2)
    _raises(ValueError, zones.apply_ransac, 0, confidence=1.0)
    local_idx, inliers = zones.ransac_preview(0, reproj=1.0)
    outliers = int((~inliers).sum())
    assert outliers > 0, "the rogue block must produce RANSAC outliers"
    before = session.n_active
    assert zones.apply_ransac(0, reproj=1.0) == outliers  # default frame: the last tracked frame
    assert session.n_active == before - outliers and session.can_undo_cleanup
    assert zones.apply_ransac(0, reproj=1.0) == 0  # nothing left to drop: no mask change
    assert session.n_active == before - outliers

    zones.set_zone_color(1, "#FF0000")
    assert zones.zones[1].color == "#ff0000"
    out = os.path.join(tempfile.mkdtemp(prefix="zones_out_"), "zones.csv")
    assert zones.export_csv(out) == out
    with open(out, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["zone", "frame_global", "n_points", "lambda1", "lambda2", "v1x", "v1y", "v2x", "v2y",
                       "quality_flag"]
    assert {row[0] for row in rows[1:]} == {"1", "2"}
    assert {row[-1] for row in rows[1:]} == {"0"}  # no flag
    for flag, code in (("green", "1"), ("yellow", "2"), ("red", "3"), (None, "0")):
        session.set_analysis_flag(None, flag)
        zones.export_csv(out)
        with open(out, newline="", encoding="utf-8") as handle:
            flagged = list(csv.reader(handle))
        assert {row[-1] for row in flagged[1:]} == {code}, flag
        assert [row[:-1] for row in flagged] == [row[:-1] for row in rows]  # only the flag changed

    body = recorder.body()
    assert "session.plugin('affine_zones').add_zone([(60, 50), (240, 50), (240, 180), (60, 180)])" in body
    assert "session.plugin('affine_zones').add_all_points_zone()" in body
    assert "session.plugin('affine_zones').apply_ransac(0, reproj=1.0)" in body
    assert "set_zone_color" not in body and "remove_points" not in body  # cosmetic / nested
    assert "export_csv(" in body
    session.stop_recording()

    zones.remove_zone(0)
    assert len(zones.zones) == 1 and zones.zones[0].color == "#ff0000"
    zones.clear_zones()
    assert zones.zones == () and events[-1] == frozenset({zones.ZONES})
    count = len(events)
    zones.clear_zones()  # nothing to clear: no event
    assert len(events) == count


def test_engine_zone_editing_commands():
    session = _tracked_session()
    zones = session.plugin("affine_zones")
    events = []
    zones.add_listener(events.append)
    recorder = session.start_recording()
    for polygon in (ZONE, [(100, 80), (200, 80), (200, 160)], [(70, 60), (120, 60), (95, 110)]):
        zones.add_zone(polygon)
    assert [z.color for z in zones.zones] == ["#2563eb", "#16a34a", "#f59e0b"]
    zones.remove_zone(1)
    assert zones.add_zone([(150, 60), (230, 60), (230, 170)]) == 2
    assert zones.zones[2].color == "#16a34a"  # a deleted zone's color is free again
    assert zones.add_zone([(80, 70), (130, 70), (105, 120)], "#123456", index=0) == 0
    assert zones.zones[0].color == "#123456" and len(zones.zones) == 4
    _raises(IndexError, zones.add_zone, ZONE, index=5)

    zones.set_zone_polygon(1, [(60, 40), (250, 40), (250, 190), (60, 190)])
    assert zones.zones[1].polygon[0] == (60.0, 40.0) and zones.zones[1].color == "#2563eb"
    count = len(events)
    zones.set_zone_polygon(1, zones.zones[1].polygon)  # unchanged: no event
    assert len(events) == count
    _raises(ValueError, zones.set_zone_polygon, 1, [(0, 0), (1, 1)])
    _raises(IndexError, zones.set_zone_polygon, 9, ZONE)
    assert zones.zones[1].polygon[0] == (60.0, 40.0)  # a rejected edit changes nothing

    _raises(IndexError, zones.remove_zones, [0, 9])
    assert len(zones.zones) == 4  # validated before anything is removed
    zones.remove_zones([])  # nothing to remove: no event
    assert len(events) == count
    zones.remove_zones([2, 0])
    assert [z.color for z in zones.zones] == ["#2563eb", "#16a34a"]
    body = recorder.body()
    session.stop_recording()
    assert "add_zone([(80, 70), (130, 70), (105, 120)], '#123456', index=0)" in body, body
    assert "set_zone_polygon(1, [(60, 40), (250, 40), (250, 190), (60, 190)])" in body, body
    assert "remove_zones([2, 0])" in body, body


def test_engine_colors_keep_cycling_past_the_palette():
    from plugins.affine_zones.engine import PALETTE

    session = Session()
    session.open_directory(_rogue_sequence(4))
    zones = session.plugin("affine_zones")
    for _ in range(len(PALETTE) + 3):
        zones.add_zone(ZONE)
    colors = [zone.color for zone in zones.zones]
    assert colors == PALETTE + PALETTE[:3]  # zones 11, 12, 13 don't all fall back to blue
    zones.remove_zone(4)
    zones.add_zone(ZONE)
    assert zones.zones[-1].color == PALETTE[4]  # the only color left used once


def test_engine_bulk_ransac_judges_one_snapshot():
    """Overlapping zones: the bulk command removes exactly the union of every zone's outliers on
    the same active points, in one step and independent of the zone order."""
    results = []
    for order in ([0, 1], [1, 0]):
        session = _tracked_session()
        zones = session.plugin("affine_zones")
        zones.add_zone(ZONE)
        zones.add_zone([(100, 80), (200, 80), (200, 175), (100, 175)])  # overlaps the rogue block too
        ids = session.plugin("affine_zones").ctx.point_indices()
        previews, outliers = zones.ransac_outliers(order, reproj=1.0)
        union = np.unique(np.concatenate([idx[~inl] for idx, inl in previews.values()]))
        np.testing.assert_array_equal(outliers, union)
        shared = np.intersect1d(*[idx[~inl] for idx, inl in previews.values()])
        assert shared.size > 0, "the test needs an outlier the two zones share"
        expected = set(ids[outliers].tolist())
        recorder = session.start_recording()
        assert zones.apply_ransac_zones(order, reproj=1.0) == len(expected)
        body = recorder.body()
        session.stop_recording()
        assert f"apply_ransac_zones({order}, reproj=1.0)" in body, body
        assert "apply_ransac(" not in body.replace("apply_ransac_zones(", "")
        removed = set(range(session.n_points)) - set(session.plugin("affine_zones").ctx.point_indices().tolist())
        assert removed == expected  # exactly the previewed points
        results.append(removed)
    assert results[0] == results[1]
    _raises(ValueError, zones.remove_zones, None)  # None never means "all" for a removal
    _raises(IndexError, zones.apply_ransac_zones, [7])


def test_engine_mask_cache_does_not_keep_old_coordinates():
    import gc

    session = _tracked_session()
    zones = session.plugin("affine_zones")
    zones.add_zone(ZONE)
    zones.fits(session.last_index)
    held = zones._membership_cache[0]
    assert held() is not None
    session.set_frame_range(session.reference_index, session.last_index - 1)  # discards the result
    zones.fits()
    zones.memberships()
    gc.collect()
    assert held() is None and zones._membership_cache is None


def test_engine_outlines_follow_the_material():
    session = _tracked_session()
    zones = session.plugin("affine_zones")
    z = zones.add_zone(ZONE)
    zones.apply_ransac(z, reproj=1.0)  # without the rogue block the zone translates by (2, 1)/frame
    reference = zones.outlines(session.reference_index)[z]
    np.testing.assert_array_equal(reference, np.asarray(ZONE, dtype=float))
    t = session.last_index - session.reference_index
    moved = zones.outlines(session.last_index)[z]
    np.testing.assert_allclose(moved, np.asarray(ZONE) + [2.0 * t, 1.0 * t], atol=0.3)
    first = zones.memberships()
    assert zones.memberships()[0] is first[0]  # cached until the points change
    session.remove_points([int(zones.stretches(session.last_index)[z].point_ids[0])])
    assert zones.memberships()[0] is not first[0]
    assert zones.memberships()[0].sum() == first[0].sum() - 1


def test_host_changes_clear_zones():
    session = _tracked_session()
    zones = session.plugin("affine_zones")
    zones.add_zone(ZONE)
    session.set_frame_range(session.reference_index, session.last_index - 1)  # last only: kept
    assert len(zones.zones) == 1
    session.set_frame_range(session.reference_index + 1, session.last_index)  # reference moved
    assert zones.zones == ()
    zones.add_zone(ZONE)
    session.open_directory(_rogue_sequence(4))  # a new sequence
    assert zones.zones == ()


def test_zones_are_saved_with_the_project():
    directory = _rogue_sequence()
    session = _tracked_session(directory)
    zones = session.plugin("affine_zones")
    zones.add_zone([(60.25, 50.5), (240, 50), (240, 180), (60, 180)])
    zones.add_all_points_zone("#123abc")
    zones.apply_ransac(0, reproj=1.0)
    path = session.save_project(os.path.join(directory, "zones.ecmproj"))
    saved = zones.zones
    out = tempfile.mkdtemp(prefix="zones_project_")
    zones.export_csv(os.path.join(out, "saved.csv"))
    zones.remove_zone(1)
    assert session.has_unsaved_changes  # zones are part of the analysis

    reopened = Session()
    reopened.open_project(path)
    restored = reopened.plugin("affine_zones")  # created after the open: takes the saved zones
    assert restored.zones == saved and restored.zones[1].color == "#123abc"
    assert not reopened.has_unsaved_changes
    restored.export_csv(os.path.join(out, "restored.csv"))
    with open(os.path.join(out, "saved.csv"), encoding="utf-8") as a:
        with open(os.path.join(out, "restored.csv"), encoding="utf-8") as b:
            assert a.read() == b.read()  # same zones, same active points: the same stretches

    # Zones belong to the reference frame they were drawn on.
    state = restored.project_state()
    _raises(SessionError, restored.restore_project_state, dict(state, reference=state["reference"] + 1))
    _raises(ValueError, restored.restore_project_state, dict(state, version=99))
    _raises(ValueError, restored.restore_project_state, dict(state, zones=[{"polygon": [[0, 0]], "color": "#000000"}]))
    assert restored.zones == saved  # a rejected state changes nothing


def test_window_shows_the_zones_of_each_analysis():
    from app.gui.main_window import MainWindow

    _app()
    first, second = _rogue_sequence(), _rogue_sequence(5)
    main = MainWindow()
    main.show()
    session = main.session
    session.open_analysis(first)
    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=60)
    session.track()
    main.plugin_manager.launch("affine_zones")
    window = main.plugin_manager._records["affine_zones"].window
    window.engine.add_zone(ZONE)
    project = session.save_project(os.path.join(first, "first.ecmproj"))
    session.open_analysis(second)
    assert window.table.rowCount() == 0
    session.switch_analysis(project)
    assert window.table.rowCount() == 1 and not main.isWindowModified()
    window.engine.add_zone([(100, 80), (200, 80), (200, 160)])
    assert window.table.rowCount() == 2 and main.isWindowModified()  # the "*" of unsaved work
    close_discarding(main)


def test_draw_and_edit_bring_the_main_window_forward_and_export_starts_in_the_project():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog

    from app.gui.main_window import MainWindow

    _app()
    first, second = _rogue_sequence(), _rogue_sequence(5)
    main = MainWindow()
    main.show()
    session = main.session
    session.open_analysis(first)
    session.set_roi_rectangle(60, 50, 240, 180)
    session.detect_corners(maxCorners=60)
    session.track()
    main.plugin_manager.launch("affine_zones")
    window = main.plugin_manager._records["affine_zones"].window
    # An owned window stays above its owner on Windows: it could never go behind the canvas.
    assert window.parent() is None and window.isWindow()

    for start in (window._start_zone, window._start_edit):
        window.engine.add_zone(ZONE)
        window._end_mode()
        with patch.object(main, "raise_") as raised, patch.object(main, "activateWindow") as activated:
            start()
        assert window._tool is not None and raised.called and activated.called
    # Leaving the mode from the keyboard brings this window back; Esc first drops a shape.
    window._start_zone()
    window._drawing().vertices.append((80.0, 80.0))
    with patch.object(window, "raise_") as raised:
        window._handle_key(Qt.Key.Key_Escape)
        assert window._drawing() is not None and not raised.called  # only the shape is dropped
        window._handle_key(Qt.Key.Key_Escape)
        assert window._tool is None and raised.called
    window._start_edit()
    with patch.object(window, "raise_") as raised:
        window._handle_key(Qt.Key.Key_Return)
        assert window._tool is None and raised.called

    # Untitled: the image folder. Saved: the project's folder, even after an export elsewhere.
    elsewhere = tempfile.mkdtemp(prefix="zones_elsewhere_")
    exported = []

    def save_dialog(_parent, _title, default_path, _filter):
        exported.append(default_path)
        return os.path.join(elsewhere, "zones.csv"), ""

    with patch.object(QFileDialog, "getSaveFileName", side_effect=save_dialog):
        window._export()
        assert os.path.dirname(exported[-1]) == first
        project_dir = tempfile.mkdtemp(prefix="zones_project_dir_")
        session.save_project(os.path.join(project_dir, "saved.ecmproj"))
        window._export()
        assert os.path.dirname(exported[-1]) == project_dir
    session.open_analysis(second)  # another analysis: its own folder, not the last export's
    assert window.export_folder() == second
    assert os.path.isfile(os.path.join(elsewhere, "zones.csv"))
    close_discarding(main)
    assert not window.isVisible()  # closing the main window closes the unowned plugin window


def test_window_refreshes_on_a_new_sequence_without_zones():
    """A new sequence emits only sequence_changed and the engine reports nothing when it had no
    zones; the window must still drop the buttons that need the old result."""
    from app.gui.main_window import MainWindow
    from app.plugins import PluginContext
    from plugins.affine_zones.zones import AffineZonesWindow

    _app()
    main = MainWindow()
    main.show()
    main.session.open_directory(_rogue_sequence())
    main.session.set_roi_rectangle(60, 50, 240, 180)
    main.session.detect_corners(maxCorners=60)
    main.session.track()
    window = AffineZonesWindow(PluginContext(main, "affine_zones"), main.session.plugin("affine_zones"))
    window.show()
    assert window.all_points_btn.isEnabled() and not window.engine.zones
    main.session.open_directory(_rogue_sequence(4))
    assert not window.all_points_btn.isEnabled()
    assert window.hint.text().startswith("No tracking result")
    window.dispose()
    window.close()
    main.close()


def test_engine_imports_without_qt():
    code = "\n".join([
        "import sys",
        "from ecm_tracker import Session",
        "s = Session()",
        "assert 'affine_zones' in s.plugins.ids(), s.plugins.ids()",
        "s.plugin('affine_zones')",
        "assert 'PySide6' not in sys.modules, 'the engine imported Qt'",
    ])
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------- GUI → macro → replay
def test_gui_actions_record_a_macro_that_replays_headless():
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QColorDialog, QFileDialog

    from app.gui.main_window import MainWindow

    _app()
    directory = _rogue_sequence()
    out = tempfile.mkdtemp(prefix="zones_macro_")
    main = MainWindow()
    main.resize(900, 600)
    main.show()
    main.session.start_recording()
    main._load_paths(discover(directory), directory)
    main._begin_roi_definition("ngon")
    tool = main.canvas._interaction
    for corner in [(60, 50), (240, 50), (240, 180), (60, 180)]:
        tool.on_press(QPointF(*corner), None)
    tool.on_right_press(QPointF(60, 180), None)
    main._detect_shi_tomasi()
    main._run_tracking()

    main.plugin_manager.launch("affine_zones")
    window = main.plugin_manager._records["affine_zones"].window
    engine = main.session.plugin("affine_zones")
    assert window.engine is engine
    window._start_zone()
    draw = main.canvas._interaction
    for vertex in [(60.123, 50.456), (240.004, 50.0), (240.0, 180.789), (60.0, 180.0)]:
        draw.on_press(QPointF(*vertex), None)
    window._finish_zone()
    assert engine.zones[0].polygon == ((60.12, 50.46), (240.0, 50.0), (240.0, 180.79), (60.0, 180.0))
    assert window.table.rowCount() == 1
    window._add_all_points_zone()
    assert window.table.rowCount() == 2
    with patch.object(QColorDialog, "getColor", return_value=QColor("#ff0000")):
        window._pick_color(1)
    assert engine.zones[1].color == "#ff0000"

    window.table.selectRow(0)
    window._open_ransac()
    dialog = window._ransac_dialog
    assert main.state.current_index == main.state.last_index
    dialog.reproj.setValue(1.0)
    active = main.session.n_active
    assert dialog.apply_btn.isEnabled()
    dialog._apply()
    assert main.session.n_active < active
    with patch.object(QFileDialog, "getSaveFileName", return_value=(os.path.join(out, "gui.csv"), "")):
        window._export()
    assert os.path.isfile(os.path.join(out, "gui.csv"))

    script = main.session.stop_recording().script()
    assert "app.launch_plugin" not in script  # opening the window is a view action
    assert "session.plugin('affine_zones').add_zone(" in script, script
    assert "[(60.12, 50.46), (240.0, 50.0), (240.0, 180.79), (60.0, 180.0)]" in script, script  # snapped
    assert "session.plugin('affine_zones').add_all_points_zone()" in script
    assert f"session.plugin('affine_zones').apply_ransac(0, frame={main.state.last_index}, reproj=1.0)" in script, script
    assert "session.plugin('affine_zones').export_csv(" in script and "set_zone_color" not in script

    macro = os.path.join(out, "macro.py")
    with open(macro, "w", encoding="utf-8") as handle:
        handle.write(script.replace("gui.csv", "headless.csv"))
    proc = subprocess.run([sys.executable, "-m", "app.main", "--run", macro], cwd=ROOT,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    with open(os.path.join(out, "gui.csv"), encoding="utf-8") as a:
        with open(os.path.join(out, "headless.csv"), encoding="utf-8") as b:
            assert a.read() == b.read()

    # A command typed in the console drives the same engine and updates the open window.
    engine.clear_zones()
    assert window.table.rowCount() == 0 and window._ransac_dialog is None
    assert not window.export_btn.isEnabled()
    close_discarding(main)


def test_gui_draw_edit_delete_undo_and_replay():
    from types import SimpleNamespace

    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QFileDialog

    from app.gui.main_window import MainWindow
    from plugins.affine_zones.zones import ZoneDrawTool, ZoneEditTool

    _app()
    directory = _rogue_sequence()
    out = tempfile.mkdtemp(prefix="zones_edit_")
    held = SimpleNamespace(buttons=lambda: Qt.MouseButton.LeftButton)
    main = MainWindow()
    main.resize(900, 600)
    main.show()
    session = main.session
    session.open_directory(directory)
    session.set_roi_rectangle(30, 30, 290, 210)
    session.detect_corners(maxCorners=150)
    session.track()
    session.start_recording()
    main.plugin_manager.launch("affine_zones")
    window = main.plugin_manager._records["affine_zones"].window
    engine = window.engine

    # Draw: a dragged rectangle, then a polygon closed by clicking its first vertex.
    window.new_btn.setChecked(True)
    draw = main.canvas._interaction
    assert isinstance(draw, ZoneDrawTool) and window.banner.isVisibleTo(window)
    draw.on_press(QPointF(40.004, 40), None)
    draw.on_move(QPointF(160, 200), held)
    draw.on_release(QPointF(160, 200), held)
    assert engine.zones[0].polygon == ((40.0, 40.0), (160.0, 40.0), (160.0, 200.0), (40.0, 200.0))
    for vertex in [(180, 60), (280, 60), (280, 200), (180, 200)]:
        draw.on_press(QPointF(*vertex), None)
    draw.on_press(QPointF(180.5, 60.5), None)  # on the first vertex: closes the shape
    assert len(engine.zones) == 2 and len(engine.zones[1].polygon) == 4
    assert window._tool is draw and not draw.vertices  # still drawing, ready for the next zone
    draw.on_press(QPointF(200, 100), None)
    draw.on_press(QPointF(240, 100), None)
    window._handle_key(Qt.Key.Key_Backspace)
    assert draw.vertices == [(200, 100)]
    window._handle_key(Qt.Key.Key_Escape)  # drops the shape...
    assert draw.vertices == [] and window._tool is draw
    window._handle_key(Qt.Key.Key_Escape)  # ...and then stops drawing
    assert window._tool is None and not window.new_btn.isChecked()

    # Delete the selected zone; undo restores it at its index with its color; redo deletes again.
    window.select_zone(0)
    first = engine.zones[0]
    window._delete_selected()
    assert len(engine.zones) == 1 and window.table.rowCount() == 1
    window.undo()
    assert engine.zones[0] == first and len(engine.zones) == 2
    window.redo()
    assert len(engine.zones) == 1
    window.undo()
    assert engine.zones[0] == first and window.redo_btn.isEnabled()

    # Edit: drag a vertex, the whole zone, an edge handle (new vertex); right-click removes it.
    window.select_zone(0)
    window.edit_btn.setChecked(True)
    edit = main.canvas._interaction
    assert isinstance(edit, ZoneEditTool)
    edit.on_press(QPointF(40, 40), None)
    edit.on_move(QPointF(50.123, 45), held)
    edit.on_release(QPointF(50.123, 45), held)
    assert engine.zones[0].polygon[0] == (50.12, 45.0)
    edit.on_press(QPointF(100, 120), None)  # inside zone 1's body
    edit.on_move(QPointF(105, 120), held)
    edit.on_release(QPointF(105, 120), held)
    assert engine.zones[0].polygon[1:] == ((165.0, 40.0), (165.0, 200.0), (45.0, 200.0))
    a, b = engine.zones[0].polygon[1], engine.zones[0].polygon[2]
    edit.on_press(QPointF((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), None)  # the edge handle
    edit.on_move(QPointF(175, 120), held)
    edit.on_release(QPointF(175, 120), held)
    assert len(engine.zones[0].polygon) == 5 and engine.zones[0].polygon[2] == (175.0, 120.0)
    edit.on_right_press(QPointF(175, 120), None)
    assert len(engine.zones[0].polygon) == 4
    for _ in range(4):
        window.undo()
    assert engine.zones[0] == first
    window.redo()
    assert engine.zones[0].polygon[0] == (50.12, 45.0)

    # Esc on the canvas (the key filter claims it from the main window) leaves edit mode.
    QApplication.sendEvent(main.canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                                                  Qt.KeyboardModifier.NoModifier))
    assert window._tool is None and main.canvas._interaction is None

    # Several zones at once; then a change made elsewhere (console) ends the undo history.
    window._add_all_points_zone()
    model = window.table.selectionModel()
    window.select_zone(0)
    window.table.selectRow(2)
    model.select(window.table.model().index(0, 0), model.SelectionFlag.Select | model.SelectionFlag.Rows)
    assert window.selected_rows() == [0, 2]
    window._handle_key(Qt.Key.Key_Delete)
    assert len(engine.zones) == 1 and window.undo_btn.isEnabled()
    window.undo()
    assert len(engine.zones) == 3
    engine.add_zone([(60, 60), (90, 60), (75, 90)])
    assert not window.undo_btn.isEnabled() and not window.redo_btn.isEnabled()

    # RANSAC on every zone at once (one recorded apply_ransac per zone with outliers).
    window.select_zone(0)
    window._open_ransac()
    dialog = window._ransac_dialog
    dialog.reproj.setValue(1.0)
    dialog.all_zones.setChecked(True)
    assert window._ransac_preview[0] is None and dialog.apply_btn.isEnabled()
    active = session.n_active
    dialog._apply()
    assert session.n_active < active and not dialog.apply_btn.isEnabled()
    dialog.close()
    assert window._ransac_preview is None

    with patch.object(QFileDialog, "getSaveFileName", return_value=(os.path.join(out, "gui.csv"), "")):
        window._export()
    script = session.stop_recording().script()
    assert "remove_zones([0, 2])" in script and "set_zone_polygon(" in script, script
    assert "index=0" in script, script  # undoing a deletion re-inserts the zone in place
    assert f"apply_ransac_zones(frame={session.last_index}, reproj=1.0)" in script, script
    macro = os.path.join(out, "macro.py")
    with open(macro, "w", encoding="utf-8") as handle:
        handle.write(f"session.open_directory({directory!r})\n"
                     "session.set_roi_rectangle(30, 30, 290, 210)\n"
                     "session.detect_corners(maxCorners=150)\nsession.track()\n")
        handle.write(script.replace("gui.csv", "headless.csv"))
    proc = subprocess.run([sys.executable, "-m", "app.main", "--run", macro], cwd=ROOT,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    with open(os.path.join(out, "gui.csv"), encoding="utf-8") as a:
        with open(os.path.join(out, "headless.csv"), encoding="utf-8") as b:
            assert a.read() == b.read()
    close_discarding(main)


def test_gui_review_regressions():
    from types import SimpleNamespace

    from PySide6.QtCore import QPointF, Qt

    from app.gui.main_window import MainWindow

    _app()
    held = SimpleNamespace(buttons=lambda: Qt.MouseButton.LeftButton)
    main = MainWindow()
    main.resize(900, 600)
    main.show()
    session = main.session
    session.open_directory(_rogue_sequence())
    session.set_roi_rectangle(30, 30, 290, 210)
    session.detect_corners(maxCorners=150)
    session.track()
    main.plugin_manager.launch("affine_zones")
    window = main.plugin_manager._records["affine_zones"].window
    engine = window.engine

    # The release position decides a rectangle, even without (or beyond) the last move.
    window._start_zone()
    draw = main.canvas._interaction
    draw.on_press(QPointF(40, 40), None)
    draw.on_release(QPointF(120, 150), held)  # no move event in between
    assert engine.zones[0].polygon == ((40.0, 40.0), (120.0, 40.0), (120.0, 150.0), (40.0, 150.0))
    draw.on_press(QPointF(180, 60), None)
    draw.on_release(QPointF(180.5, 60.5), held)  # a click: stays a vertex
    assert draw.vertices == [(180, 60)] and len(engine.zones) == 1
    window._handle_key(Qt.Key.Key_Escape)
    window._handle_key(Qt.Key.Key_Escape)

    # A drag commits at the release point, not at the last move.
    window.select_zone(0)
    window.edit_btn.setChecked(True)
    edit = main.canvas._interaction
    edit.on_press(QPointF(40, 40), None)
    edit.on_move(QPointF(45, 45), held)
    edit.on_release(QPointF(52.3456, 58), held)
    assert engine.zones[0].polygon[0] == (52.35, 58.0)

    # Only the dragged vertex is snapped: the others (e.g. an All points hull's sub-pixel track
    # positions) stay exact, so no boundary point drops out of the zone.
    z = window._edit(engine.add_zone, [(190.123456, 70.987654), (270.55555, 72.4444), (230.3333, 190.7777)])
    hull = engine.zones[z].polygon
    window.select_zone(z)
    edit.on_press(QPointF(*hull[0]), None)
    edit.on_release(QPointF(hull[0][0] - 3.3333, hull[0][1]), held)
    moved = engine.zones[z].polygon
    assert moved[1:] == hull[1:] and moved[0] == (round(hull[0][0] - 3.3333, 2), round(hull[0][1], 2))
    window.undo()

    # Deleting the zone under a held drag cancels the drag: the other zone keeps its shape.
    window._edit(engine.add_zone, [(180, 60), (280, 60), (280, 200), (180, 200)])
    window.select_zone(0)
    survivor = engine.zones[1]
    edit.on_press(QPointF(52.35, 58), None)
    window._delete_selected()
    edit.on_move(QPointF(70, 70), held)
    edit.on_release(QPointF(70, 70), held)
    assert engine.zones[0] == survivor

    # The window's key shortcuts keep their key (triggered's checked flag must not replace it).
    window._end_mode()
    window.table.setFocus()
    window.select_zone(0)
    count = len(engine.zones)
    window.key_actions[Qt.Key.Key_Delete].trigger()
    assert len(engine.zones) == count - 1

    # A frame without a fit clears the direction tooltip of an earlier frame.
    main._go_to_frame(session.last_index)
    item = window.table.item(0, 5)
    assert item.toolTip().startswith("v1 =")
    with patch.object(engine, "fits", return_value=[None] * len(engine.zones)):
        window._refresh(data_changed=False)
    assert item.text() == "—" and "v1" not in item.toolTip()
    close_discarding(main)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
