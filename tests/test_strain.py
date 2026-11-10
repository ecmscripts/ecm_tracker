"""Full-field strain (app.core.strain): the fit, the Session API and export, the display modes.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_strain
The fit, Session and export checks are Qt-free; the display checks build a real MainWindow.
"""
import os
import subprocess
import sys
import tempfile
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import numpy as np

from app.core import strain
from app.core.strain import MIN_POINTS, StrainWindow, strain_field
from app.models.project_state import DEFAULT_DISPLAY, STRAIN_COLOR_MODES, validate_display
from app.scripting import Session, SessionError
from tests.synthetic import make_sequence
from tests.windows import close_discarding

_APP = None


def _grid(nx=12, ny=9, spacing=10.0, jitter=0.0, seed=0):
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    points = np.column_stack([xs.ravel(), ys.ravel()]) + 50.0
    if jitter:
        points = points + np.random.default_rng(seed).normal(0.0, jitter, points.shape)
    return points


def _raises(error, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"{call.__name__}{args} must raise {error.__name__}")


# ---------------------------------------------------------------------- the fit
def test_homogeneous_deformation_is_recovered():
    points = _grid(jitter=1.5)
    angle = np.deg2rad(20.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    stretch = np.array([[1.2, 0.05], [0.05, 0.9]])
    F = rotation @ stretch
    frames = np.stack([points, points @ rotation.T + [5.0, -3.0], points @ F.T + [40.0, 7.0]])
    field = strain_field(frames, radius=25.0)
    assert field.radius == 25.0 and field.F.shape == (3, len(points), 2, 2)
    assert field.defined.all() and (field.n_points >= MIN_POINTS).all()
    assert np.array_equal(field.F[0], np.broadcast_to(np.eye(2), field.F[0].shape))  # exactly
    assert np.abs(field.F[1] - rotation).max() < 1e-10 and np.abs(field.F[2] - F).max() < 1e-10
    # A rigid rotation is no strain, whatever the translation.
    for name in ("exx", "eyy", "exy", "e1", "e2", "max_shear", "area_change"):
        assert np.abs(field.component(name)[:2]).max() < 1e-10, name
    assert np.allclose(field.rotation_deg[1:], 20.0)
    C = F.T @ F
    lambdas = np.sqrt(np.linalg.eigvalsh(C))[::-1]
    assert np.allclose(field.lambda1[2], lambdas[0]) and np.allclose(field.lambda2[2], lambdas[1])
    assert np.allclose(field.e1[2], lambdas[0] - 1) and np.allclose(field.e2[2], lambdas[1] - 1)
    assert np.allclose(field.exx[2], (C[0, 0] - 1) / 2) and np.allclose(field.eyy[2], (C[1, 1] - 1) / 2)
    assert np.allclose(field.exy[2], C[0, 1] / 2)
    assert np.allclose(field.max_shear[2], (lambdas[0] - lambdas[1]) / 2)
    assert np.allclose(field.area_change[2], np.linalg.det(F) - 1)
    assert not field.F.flags.writeable
    # float32 tracks (what the tracker stores) keep ~1e-5 strain resolution.
    single = strain_field(frames.astype(np.float32), radius=25.0)
    assert np.abs(single.F[2] - F).max() < 2e-5


def test_strain_gradient_is_resolved_point_by_point():
    points = _grid(nx=21, ny=9)
    x = points[:, 0]
    a = 2e-4  # stretch 1 + a * (x - x0): from 1.0 to 1.04 across the grid
    deformed = points.copy()
    deformed[:, 0] = x + 0.5 * a * (x - x.min()) ** 2
    window = StrainWindow(points)  # automatic: 2.5 x the 10 px spacing
    assert window.radius == 25.0 and window.window_sizes.max() == 21
    F, n = window.deformation_gradients(deformed)
    assert F.shape == (len(points), 2, 2) and n.shape == (len(points),)
    interior = (x > x.min() + 25) & (x < x.max() - 25)
    # A symmetric window fits a quadratic field's gradient at its centre exactly.
    assert np.abs(F[interior, 0, 0] - (1 + a * (x[interior] - x.min()))).max() < 1e-10
    y = points[:, 1]
    inside = interior & (y > y.min() + 25) & (y < y.max() - 25)  # a full disc of neighbours
    assert inside.any() and np.abs(F[inside, 0, 1]).max() < 1e-10
    assert np.abs(F[..., 1, 1] - 1).max() < 1e-10 and np.abs(F[..., 1, 0]).max() < 1e-10  # no y motion
    assert strain.component(F, "exx")[interior].min() < 0.007 < 0.03 < strain.component(F, "exx")[interior].max()


def test_points_without_enough_valid_neighbours_have_no_strain():
    points = np.vstack([_grid(), [[500.0, 500.0]]])  # the last point is far from all others
    F = np.array([[1.1, 0.0], [0.0, 0.95]])
    frames = np.stack([points, points @ F.T, points @ F.T])
    valid = np.ones(frames.shape[:2], dtype=bool)
    lost = 40  # an interior grid point, lost on the last frame
    valid[2, lost] = False
    frames[2, lost] = 1e6  # where a lost track is "frozen" must not matter
    field = strain_field(frames, valid, radius=25.0)
    isolated = len(points) - 1
    assert not field.defined[:, isolated].any() and (field.n_points[:, isolated] == 1).all()
    assert np.isnan(field.exx[:, isolated]).all()
    assert field.defined[1, lost] and not field.defined[2, lost] and field.n_points[2, lost] == 0
    neighbour = lost + 1
    assert field.n_points[2, neighbour] == field.n_points[1, neighbour] - 1
    others = np.arange(len(points) - 1) != lost
    assert np.abs(field.F[2, :-1][others] - F).max() < 1e-10  # fitted without the lost point
    # A point not valid on the reference frame never has a strain and never counts.
    valid[0, lost] = False
    assert not strain_field(frames, valid, radius=25.0).defined[:, lost].any()
    # Points on one line do not define a plane deformation.
    line = np.column_stack([np.arange(12) * 10.0, np.zeros(12)])
    assert not strain_field(np.stack([line, line * 1.1]), radius=100.0).defined.any()
    # Too few points in the window: no fit.
    sparse = strain_field(np.stack([points, points @ F.T]), radius=10.5)  # the 4 nearest + itself
    assert not sparse.defined.any() and sparse.n_points.max() == 5 < MIN_POINTS
    # A fit that turns the material inside out is not a deformation.
    mirrored = points * [-1.0, 1.0]
    assert not strain_field(np.stack([points, mirrored]), radius=25.0).defined[1].any()


def test_radius_and_argument_checks():
    points = _grid(spacing=8.0)
    assert strain.auto_radius(points) == 2.5 * 8.0
    assert StrainWindow(points, 0).radius == 20.0 and StrainWindow(points, 13).radius == 13.0
    frames = np.stack([points, points])
    for bad in (-1.0, float("nan"), float("inf"), "20", True):
        _raises(ValueError, strain_field, frames, None, bad)
    _raises(ValueError, strain_field, points)  # not (frames, points, 2)
    _raises(ValueError, strain_field, frames, np.ones((2, 3), dtype=bool))
    _raises(ValueError, strain.auto_radius, points[:1])
    _raises(ValueError, strain.auto_radius, np.zeros((5, 2)))
    _raises(ValueError, strain.component, np.eye(2), "ezz")
    _raises(ValueError, StrainWindow(points).deformation_gradients, points[:-1])
    assert set(STRAIN_COLOR_MODES) <= set(strain.COMPONENTS)


def test_core_stays_qt_free():
    code = ("import sys; import app.core.strain, app.core.track_workers, ecm_tracker; "
            "assert 'PySide6' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


# ---------------------------------------------------------------------- Session
def _tracked_session(folder=None):
    folder = folder or tempfile.mkdtemp(prefix="seq_")
    if not os.listdir(folder):
        make_sequence(folder, n_frames=5, dx=2.0, dy=1.0)
    session = Session()
    session.open_directory(folder)
    session.set_roi_rectangle(60, 50, 260, 190)
    session.detect_corners(maxCorners=120, qualityLevel=0.01, minDistance=8)
    session.track()
    session.cleanup(fw_failures=0, fb_max=0.5)
    return session


def test_session_strain_follows_the_active_points():
    session = _tracked_session()
    assert session.n_active > 30
    field = session.strain()
    assert field is session.strain()  # cached
    assert field.F.shape == session.coords().shape[:2] + (2, 2)
    assert field.radius == strain.auto_radius(session.coords()[0])
    defined = field.defined
    assert defined[0].mean() > 0.5 and np.all(field.exx[0][defined[0]] == 0)
    # The synthetic sequence only translates: no strain beyond the tracking noise.
    for name in ("exx", "eyy", "exy", "e1", "e2"):
        assert np.nanmax(np.abs(field.component(name))) < 0.02, name
    wide = session.strain(radius=80)
    assert wide is not field and wide.radius == 80.0 and wide.defined.sum() >= defined.sum()
    session.remove_points([int(session.point_ids()[0])])
    assert session.strain().F.shape[1] == session.n_active  # a new active set, a new field
    everything = session.strain(active_only=False)
    assert everything.F.shape[1] == session.n_points > session.n_active
    assert session.undo_cleanup() and session.strain().F.shape == field.F.shape
    session.clear_tracking()
    _raises(SessionError, session.strain)


def test_export_strain_is_recorded_and_replays():
    folder = tempfile.mkdtemp(prefix="seq_")
    out = tempfile.mkdtemp(prefix="out_")
    make_sequence(folder, n_frames=5, dx=2.0, dy=1.0)
    session = Session()
    recorder = session.start_recording()
    session.open_directory(folder)
    session.set_roi_rectangle(60, 50, 260, 190)
    session.detect_corners(maxCorners=120, qualityLevel=0.01, minDistance=8)
    session.track()
    session.cleanup(fw_failures=0, fb_max=0.5)
    first = session.export_strain(os.path.join(out, "strain"))
    second = session.export_strain(os.path.join(out, "wide.npz"), radius=60)
    script = session.stop_recording().script()
    assert first.endswith("strain.npz") and os.path.isfile(first) and os.path.isfile(second)
    assert "session.export_strain(" in script and "radius=60" in script, script
    assert script.count("radius=") == 1, script  # the automatic radius is the default

    field = session.strain()
    with np.load(first) as data:
        assert set(data.files) == {"frame_indices", "point_ids", "reference_coords", "coords", "valid",
                                   "F", "exx", "eyy", "exy", "e1", "e2", "n_points", "radius"}
        assert np.array_equal(data["point_ids"], session.point_ids())
        assert np.array_equal(data["frame_indices"], session.frame_indices())
        assert np.array_equal(data["coords"], session.coords())
        assert np.array_equal(data["reference_coords"], session.coords()[0])
        assert np.array_equal(data["valid"], session.valid())
        assert np.array_equal(data["F"], field.F, equal_nan=True)
        assert np.array_equal(data["exx"], field.exx, equal_nan=True)
        assert np.array_equal(data["n_points"], field.n_points)
        assert float(data["radius"]) == field.radius
        exported = {name: data[name] for name in data.files}
    with np.load(second) as data:
        assert float(data["radius"]) == 60.0

    # The recorded macro reproduces the files bit for bit on a fresh session.
    os.remove(first)
    os.remove(second)
    replay = Session()
    exec(compile(script.split("session = get_session()", 1)[1], "<macro>", "exec"), {"session": replay})
    with np.load(first) as data:
        assert all(np.array_equal(data[name], exported[name], equal_nan=True) for name in exported)
    assert os.path.isfile(second)


def test_plugin_context_reads_strain():
    from app.plugins import PluginEngine
    from app.plugins.testing import attach_engine

    class Reader(PluginEngine):
        """Reads the host's strain field."""

    session = _tracked_session()
    ctx = attach_engine(Reader, session, "strain_reader").ctx
    assert ctx.strain() is session.strain()
    assert ctx.strain(radius=50, active_only=False).F.shape[1] == session.n_points
    session.clear_tracking()
    assert ctx.strain() is None


# ---------------------------------------------------------------------- display
def test_display_parameters_for_strain():
    merged = validate_display({"color_by": "exx", "strain_radius": 40, "strain_map": True})
    assert (merged["color_by"], merged["strain_radius"], merged["strain_map"]) == ("exx", 40.0, True)
    bad = validate_display({"color_by": "ezz", "strain_radius": -5, "strain_map": "yes"})
    assert {k: bad[k] for k in ("color_by", "strain_radius", "strain_map")} == {
        k: DEFAULT_DISPLAY[k] for k in ("color_by", "strain_radius", "strain_map")}
    session = Session()
    for mode in STRAIN_COLOR_MODES:
        assert session.set_display_params(color_by=mode)["color_by"] == mode
    _raises(ValueError, session.set_display_params, strain_radius=-1.0)


def _window():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.main_window import MainWindow

    folder = tempfile.mkdtemp(prefix="seq_")
    make_sequence(folder, n_frames=5, dx=2.0, dy=1.0)
    w = MainWindow()
    w.resize(1100, 800)
    w.show()
    session = w.session
    session.open_directory(folder)
    session.set_roi_rectangle(60, 50, 260, 190)
    session.detect_corners(maxCorners=120, qualityLevel=0.01, minDistance=8)
    session.track()
    session.cleanup(fw_failures=0, fb_max=0.5)
    _APP.processEvents()
    return w, folder


def test_display_dialog_offers_the_strain_modes():
    from app.gui.dialogs import DisplayDialog

    w, _ = _window()
    try:
        seen = {}
        dialog = DisplayDialog(dict(DEFAULT_DISPLAY), seen.update, w)
        assert not dialog.strain_radius.isEnabled() and not dialog.strain_map.isEnabled()
        assert dialog.strain_radius.text() == "Automatic"
        for mode in STRAIN_COLOR_MODES:
            assert dialog.color_by.findData(mode) >= 0, mode
        dialog.color_by.setCurrentIndex(dialog.color_by.findData("e1"))
        assert dialog.strain_radius.isEnabled() and dialog.strain_map.isEnabled()
        dialog.strain_radius.setValue(35.0)
        dialog.strain_map.setChecked(True)
        assert {k: seen[k] for k in ("color_by", "strain_radius", "strain_map")} == {
            "color_by": "e1", "strain_radius": 35.0, "strain_map": True}
        w.session.set_display_params(**dialog.values())  # what the window applies on OK
        assert w.state.display_params["strain_radius"] == 35.0
        dialog.color_by.setCurrentIndex(dialog.color_by.findData("uniform"))
        assert not dialog.strain_radius.isEnabled()
        dialog.deleteLater()
    finally:
        close_discarding(w)


def test_canvas_paints_strain_colors_and_the_filled_map():
    from app.gui.overlay_render import DIVERGING, DIVERGING_BINS, NO_VALUE_RGB, diverging_bins

    bins = diverging_bins(np.array([-9.0, -0.5, 0.0, 0.5, 9.0, np.nan, np.inf]), 0.5)
    assert bins.tolist() == [0, 0, DIVERGING_BINS // 2, DIVERGING_BINS - 1, DIVERGING_BINS - 1, -1, -1]
    assert len(DIVERGING) == DIVERGING_BINS and DIVERGING[DIVERGING_BINS // 2] == (240, 239, 236)

    w, _ = _window()
    try:
        canvas, state, session = w.canvas, w.state, w.session
        last = state.n_cut - 1
        w._go_to_frame(state.last_index)
        points = np.flatnonzero(state.active_mask)
        field = session.strain()
        for mode in STRAIN_COLOR_MODES:
            session.set_display_params(color_by=mode, strain_map=False, trail="none")
            values, scale = canvas._color_values(mode, last)
            assert values.shape == (state.result.n_points,) and scale > 0
            assert np.array_equal(values[points], field.component(mode)[last], equal_nan=True), mode
            assert np.isnan(values[~state.active_mask]).all()
            assert canvas._color_values(mode, 1)[1] == scale  # one scale for the whole range
            groups = canvas._point_groups(points, last)
            assert sum(len(p) for _, p, _ in groups) == len(points)
            undefined = [p for rgb, p, _ in groups if rgb == NO_VALUE_RGB]
            assert sum(len(p) for p in undefined) == int(np.isnan(values[points]).sum())
            assert not canvas.grab().isNull()

        # The filled map draws between the points, also with the markers hidden.
        session.set_display_params(color_by="exx", show_markers=False, strain_map=False)
        plain = canvas.grab().toImage()
        session.set_display_params(strain_map=True)
        filled = canvas.grab().toImage()
        assert filled != plain
        triangles = canvas._strain_triangles(canvas._strain_windows())
        assert len(triangles) > 10 and set(triangles.ravel()) <= set(points)

        # A wider window is a new fit; a changed active set rebuilds windows and mesh.
        radius = canvas._strain_windows()["window"].radius
        session.set_display_params(strain_radius=radius * 2, show_markers=True)
        assert canvas._strain_windows()["window"].radius == radius * 2
        assert not canvas.grab().isNull()
        session.remove_points([int(points[0])])
        cache = canvas._strain_windows()
        assert len(cache["ids"]) == len(points) - 1 and not canvas.grab().isNull()
        # The cleanup preview's green / red overrides the strain colors and hides the map.
        canvas.set_preview_mask(np.ones(state.result.n_points, dtype=bool))
        assert len(canvas._point_groups(cache["ids"], last)) == 2 and not canvas.grab().isNull()
        canvas.set_preview_mask(None)
        session.set_display_params(color_by="uniform", strain_map=True)  # the map needs a strain mode
        assert not canvas.grab().isNull()
    finally:
        close_discarding(w)


def test_window_exports_the_strain_field():
    from PySide6.QtWidgets import QFileDialog

    w, folder = _window()
    try:
        assert w.export_strain_action.isEnabled()
        recorder = w.session.start_recording()
        path = os.path.join(folder, "field.npz")
        with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
            w._export_strain()
            w.session.set_display_params(strain_radius=45.0)
            w._export_strain()
        script = w.session.stop_recording().script()
        assert script.count("session.export_strain(") == 2 and script.count("radius=45.0") == 1, script
        with np.load(path) as data:
            assert float(data["radius"]) == 45.0 and data["F"].shape[1] == w.session.n_active
        w.session.clear_tracking()
        _APP.processEvents()
        assert not w.export_strain_action.isEnabled()
    finally:
        close_discarding(w)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
