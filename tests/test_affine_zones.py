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
    assert rows[0] == ["zone", "frame_global", "n_points", "lambda1", "lambda2", "v1x", "v1y", "v2x", "v2y"]
    assert {row[0] for row in rows[1:]} == {"1", "2"}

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


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
