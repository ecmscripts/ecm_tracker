"""Capture real Qt widgets for the offline manual using disposable demonstration data.

Run from the repository: uv run python scripts/capture_help_screenshots.py [--only mts|lab]
All experiment files and settings stay in a temporary directory. Only the manual's
PNG assets are written into the repository. No personal plugins are loaded.
``--only mts`` captures just the MTS Uniaxial figures (``mts-*.png``), ``--only lab`` just the
Tracker Lab (``tracker-lab.png``, ``window-size.png``).
"""
from datetime import datetime
from pathlib import Path
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "app" / "gui" / "help-assets"


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if only not in (None, "mts", "lab"):
        raise SystemExit("--only takes: mts or lab")
    with tempfile.TemporaryDirectory(prefix="ecm-manual-") as temporary:
        scratch = Path(temporary)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_SCALE_FACTOR"] = "2"
        os.environ["TRACKER_CONFIG_DIR"] = str(scratch / "config")
        os.environ["MPLCONFIGDIR"] = str(scratch / "matplotlib")
        os.environ["XDG_CACHE_HOME"] = str(scratch / "cache")
        if sys.platform == "win32":  # the offscreen platform finds no fonts by itself there
            fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
            os.environ.setdefault("QT_QPA_FONTDIR", fonts)
        if only == "mts":
            _app, shot, settle = _qt()
            capture_mts(scratch, shot, settle)
        elif only == "lab":
            _app, shot, settle = _qt()
            capture_lab(scratch, shot, settle)
        else:
            capture(scratch)


def _qt():
    """The themed QApplication plus the ``shot(widget, name)`` and ``settle()`` helpers."""
    from PySide6.QtWidgets import QApplication
    from app.gui.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ECM Tracker")
    if sys.platform == "win32":  # what a real Windows session uses; offscreen picks another
        from PySide6.QtGui import QFont
        app.setFont(QFont("Segoe UI"))
    apply_theme(app)
    ASSETS.mkdir(exist_ok=True)

    def settle():
        for _ in range(5):
            app.processEvents()

    def shot(widget, name, rect=None):
        settle()
        pixmap = widget.grab(rect) if rect is not None else widget.grab()
        assert pixmap.save(str(ASSETS / name)), name
        print(f"Captured {name}: {pixmap.width()} × {pixmap.height()} px", flush=True)

    return app, shot, settle


def write_speckle_frames(image_dir, names):
    """A reproducible speckle specimen with gentle extension and a locally slipping patch.
    Returns the undeformed frame."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(2026)
    base = np.full((420, 640, 3), 207, dtype=np.uint8)
    for _ in range(2500):
        x, y = rng.integers([0, 0], [640, 420])
        value = int(rng.integers(35, 165))
        cv2.circle(base, (int(x), int(y)), int(rng.integers(1, 4)), (value,) * 3, -1, cv2.LINE_AA)
    base = cv2.GaussianBlur(base, (3, 3), .5)
    for t, name in enumerate(names):
        matrix = np.float32([[1 + .007 * t, 0, -.007 * t * 320], [0, 1 - .002 * t, .002 * t * 210]])
        frame = cv2.warpAffine(base, matrix, (640, 420), borderMode=cv2.BORDER_REFLECT)
        if t:
            shifted = cv2.warpAffine(frame, np.float32([[1, 0, 1.1*t], [0, 1, .3*t]]), (640, 420))
            frame[120:220, 410:540] = shifted[120:220, 410:540]
        path = Path(image_dir) / name
        assert cv2.imwrite(str(path), frame)
        os.utime(path, (1700000000 + t*.1, 1700000000 + t*.1))
    return base


def write_demo_sensor(path, duration_s):
    """A tensile test as the MTS records it: slack with noise, a toe region, then a linear ramp."""
    import numpy as np
    from tests.test_mts_uniaxial import _write_sensor

    rng = np.random.default_rng(7)
    t = np.linspace(0.0, duration_s, 2400)
    onset, toe = 0.18 * duration_s, 0.14 * duration_s
    load = np.clip((t - onset) / toe, 0, None)
    force = np.where(load < 1, 0.9 * load ** 2, 0.9 + 1.8 * (load - 1)) * 1.6
    force_a = force + 0.025 * rng.standard_normal(t.size) + 0.02
    force_b = 0.96 * force + 0.025 * rng.standard_normal(t.size) + 0.01
    disp = 0.6 * t / duration_s
    _write_sensor(str(path), [t, disp, force_a, 0.8 * disp, force_b],
                  ["Time", "Achse-2 Weg", "Achse-2 Kraft Filter", "Achse-4 Weg", "Achse-4 Kraft Filter"],
                  ["Sec", "mm", "N", "mm", "N"])


def capture_mts(scratch, shot, settle):
    """The MTS Uniaxial window on a demonstration test: Sync & crop, Reference and Analyze."""
    from PySide6.QtWidgets import QMessageBox
    from unittest.mock import patch
    from app.gui.main_window import MainWindow
    from app.plugins.api import PluginContext
    from plugins.mts_uniaxial import window as mts_window
    from plugins.mts_uniaxial.reference_algorithms import PREFORCE
    from tests.test_mts_uniaxial import make_mts_experiment

    experiment = make_mts_experiment(str(scratch / "mts-demonstration" / "specimen-3"), n_frames=12)
    write_speckle_frames(experiment["images_dir"], experiment["names"])
    write_demo_sensor(experiment["sensor_file"], duration_s=1.2)

    host = MainWindow()
    host.resize(1400, 850)
    host.show()
    mts = mts_window.MtsUniaxialWindow(PluginContext(host, "mts_uniaxial"),
                                       host.session.plugin("mts_uniaxial"))
    mts.resize(1040, 760)
    mts.show()
    mts._set_root_candidate(experiment["root"])
    mts._on_load()
    assert mts._page == mts_window.SYNC_CROP
    n = mts.engine.state.sensor.n_samples
    mts.crop_range.applyValues(int(n * .06), int(n * .93))
    shot(mts, "mts-crop.png")

    mts._go_to_step(mts_window.REFERENCE)
    lo, hi = mts.search_range.values()
    mts.search_range.applyValues(lo, lo + int((hi - lo) * .45))
    mts.algo_box.setCurrentText(PREFORCE)
    mts.preforce_spin.setValue(0.2)
    mts._on_detect_reference()
    assert mts.engine.state.ref_image_global is not None
    mts.resize(1040, 1100)  # tall enough for the method, the result and the search window
    shot(mts, "mts-reference.png")
    mts.resize(1040, 760)

    host.session.set_roi_rectangle(65, 55, 575, 365)
    host.session.detect_corners(maxCorners=160, minDistance=18)
    host.session.track()
    mts._go_to_step(mts_window.ANALYZE)
    assert mts.engine.kinematics() is not None
    mts.show_outliers_chk.setChecked(True)
    shot(mts, "mts-analyze.png")
    mts._on_apply_ransac()
    mts._on_export()
    mts._on_export_measures()
    assert (Path(experiment["root"]) / "mts_uniaxial_project" / "measures.csv").is_file()
    mts.close()
    # The demonstration session is never saved: discard it when the window asks.
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
        host.close()
    print("MTS checks passed: load, crop, reference, tracking, RANSAC, both exports.")


def capture_lab(scratch, shot, settle):
    """The Tracker Lab on a sequence with a reflection passing over part of the specimen: setup
    A (the settings in use) loses the points under it, setup B (recover lost points) finds them
    again."""
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QMessageBox
    from unittest.mock import patch
    from app.gui import main_window
    from app.gui.main_window import MainWindow
    from app.gui.tracker_lab import TrackerLabDialog

    folder = scratch / "reflection"
    folder.mkdir()
    names = [f"frame_{t:02d}.png" for t in range(12)]
    write_speckle_frames(folder, names)
    yy, xx = np.mgrid[0:420, 0:640]
    for t in (5, 6, 7):  # a soft highlight drifting over the left half
        path = str(folder / names[t])
        frame = cv2.imread(path).astype(np.float32)
        glow = 260.0 * np.exp(-((xx - (190 + 22 * (t - 5))) ** 2 + (yy - 200) ** 2) / (2 * 62.0 ** 2))
        assert cv2.imwrite(path, np.clip(frame + glow[..., None], 0, 255).astype(np.uint8))

    host = MainWindow()
    host.menuBar().setNativeMenuBar(False)
    host.resize(1400, 850)
    host.show()
    host.session.open_directory(str(folder))
    host.session.set_roi_rectangle(65, 55, 575, 365)
    host.session.detect_grid(spacing_x=22, spacing_y=22)
    host.session.set_tracking_method("lk_affine")
    with patch.object(main_window, "TrackerLabDialog",
                      lambda window: TrackerLabDialog(window, background=False)):
        host._open_tracker_lab()
    lab = host._tracker_lab
    lab.resize(1460, 940)
    settle()
    first = lab.result("a")
    lost = np.flatnonzero(first.status_fw[-1] == 0)
    assert lost.size, "the demonstration needs points setup A loses"
    lab.cards["b"].form.field("recover").setChecked(True)
    lab._schedule(now=True)
    settle()
    second = lab.result("b")
    assert second is not None and second.has_recovered
    found = [int(k) for k in lost if second.status_fw[-1, k]]
    assert found, "the demonstration needs a point that recovery finds again"
    lab.select_probe(found[0])
    host.session.set_current_frame(9)
    settle()
    shot(lab, "tracker-lab.png")
    # The window-size search, for setup B switched to DIC.
    form = lab.cards["b"].form
    form.method.setCurrentIndex(form.method.findData("dic"))
    lab._schedule(now=True)
    settle()
    sizes = lab.open_size_search("b")
    sizes.resize(820, 640)
    sizes.start()
    settle()
    assert sizes.search is not None and sizes._finished, "the window-size search did not finish"
    print(f"Window-size search: {sizes.search.param} {sizes.search.best} of "
          f"{sizes.search.low}..{sizes.search.high}", flush=True)
    shot(sizes, "window-size.png")
    sizes.close()
    lab.close()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
        host.close()
    print("Tracker Lab checks passed: probes lost by setup A, recovered by setup B.")


def capture_normalization(host, scratch, base, shot, settle):
    """The Normalize Intensity window on a flickering sequence, opened as another analysis."""
    import time
    import cv2
    import numpy as np
    from PySide6.QtTest import QTest

    folder = scratch / "flicker"
    folder.mkdir()
    gains = (1.0, .82, 1.12, .9, .7, 1.05, .86, 1.15)
    for t, gain in enumerate(gains):
        frame = np.clip(base.astype(np.float32) * gain + 6 * np.sin(t), 0, 255).astype(np.uint8)
        assert cv2.imwrite(str(folder / f"frame_{t:02d}.png"), frame)
    host.session.open_directory(folder, new_analysis=True)
    host._go_to_frame(4)
    host._open_normalization()
    dialog = host._normalization_dialog
    dialog.resize(560, 900)
    dialog.set_region((40, 30, 560, 360))
    dialog.method_combo.setCurrentIndex(dialog.method_combo.findData("linear"))
    deadline = time.time() + 60
    while not dialog.scan_done():  # the range chart reads its histograms on a thread
        assert time.time() < deadline, "the histogram scan did not finish"
        dialog._scan.wait(0.05)
        settle()
    QTest.qWait(dialog.CURVE_DELAY_MS + 60)
    shot(dialog, "normalize.png")
    dialog.close()
    settle()


def capture(scratch):
    import cv2
    import numpy as np
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from unittest.mock import patch
    from app.core.cleanup import BandFilter
    from app.core.image_pair import AlignedImagePairSequence, save_pair_setup, load_pair_setup
    from app.core.pair_transform import PairAlignment
    from app.core.roi import ROI
    from app.core.export import export, export_csv
    from app.gui.main_window import MainWindow
    from app.gui.pair_alignment import PairAlignmentDialog
    from app.plugins.api import PluginContext
    from plugins.affine_zones.zones import AffineZonesWindow
    from plugins.pressure_strain.window import PressureStrainWindow
    from plugins.pressure_strain.analysis import export_plot_csv
    from tests.test_mts_uniaxial import make_mts_experiment

    app, shot, settle = _qt()

    experiment = make_mts_experiment(str(scratch / "demonstration"), n_frames=12)
    image_dir = Path(experiment["images_dir"])
    base = write_speckle_frames(image_dir, experiment["names"])

    host = MainWindow()
    host.menuBar().setNativeMenuBar(False)
    host.resize(1600, 850)
    host.show()
    host.activateWindow()
    settle()
    with patch("app.gui.main_window.QDesktopServices.openUrl", return_value=True) as open_url:
        QTest.keyClick(host, Qt.Key.Key_F1)
        settle()
        open_url.assert_called_once()
        assert Path(open_url.call_args.args[0].toLocalFile()) == ROOT / "app" / "gui" / "help.html"
    paths = [str(image_dir / name) for name in experiment["names"]]
    assert host.load_sequence_from_paths(paths, str(image_dir))
    host.state.roi = ROI([(65, 55), (575, 55), (575, 365), (65, 365)])
    host.state.shi_tomasi_params.update(maxCorners=160, minDistance=18)
    host._detect_shi_tomasi()
    host._run_tracking()
    assert host.state.result is not None
    host._go_to_frame(11)
    # Two more experiments in the Analyses list: one only listed, one with a saved project.
    from app.scripting import Session
    extra = []
    for number in (2, 3):
        folder = scratch / f"specimen_{number:02d}"
        folder.mkdir()
        for t in range(12):
            assert cv2.imwrite(str(folder / f"frame_{t:02d}.png"), base)
        extra.append(folder)
    seeded = Session()
    seeded.open_directory(extra[1])
    seeded.set_roi_rectangle(65, 55, 575, 365)
    seeded.detect_grid(spacing_x=40, spacing_y=40)
    seeded.save_project(extra[1] / "specimen_03.ecmproj")
    host.session.add_analyses(extra)
    # Quality flags on two of them (the third stays unflagged: its faint ring shows).
    host.session.set_analysis_flag(None, "green")
    host.session.set_analysis_flag(str(extra[1]), "yellow")
    host.statusBar().clearMessage()
    shot(host, "workspace.png")

    host._open_cleanup()
    cleanup = host._cleanup_dialog
    cleanup.distance.set_band(BandFilter(True, 2.5, 5.0))
    host._cleanup_preview()
    shot(cleanup, "cleanup-controls.png")
    # A real canvas crop makes the two rejected points visible beside the dialog.
    dropped = host.state.result.coords_fw[-1, ~host._preview_keep]
    center = np.mean(dropped, axis=0)
    center = host.canvas.image_to_screen(float(center[0]), float(center[1]))
    crop = QRect(max(0, min(int(center.x()) - 150, host.canvas.width() - 300)),
                 max(0, min(int(center.y()) - 249, host.canvas.height() - 498)), 300, 498)
    shot(host.canvas, "cleanup-preview.png", crop)
    original_mask = host.state.active_mask.copy()
    host._cleanup_apply()
    assert host.state.active_mask.sum() < original_mask.sum()
    host._cleanup_undo()
    np.testing.assert_array_equal(host.state.active_mask, original_mask)
    cleanup.close()

    snapshot = scratch / "trackers.npz"
    host.save_trackers_to(snapshot)
    host.load_trackers_from(snapshot)
    mask = host._exportable_mask()
    export(host.state.result.coords_fw, mask, 0, 11, str(scratch))
    export_csv(host.state.result.coords_fw, mask, experiment["names"], str(scratch))

    zones = AffineZonesWindow(PluginContext(host, "affine_zones"),
                              host.session.plugin("affine_zones"))
    zones.resize(760, 360)
    zones.show()
    # Two zones, as Draw adds them (through the engine command, so they are undoable).
    zones._edit(zones.engine.add_zone, [(65, 55), (345, 55), (345, 365), (65, 365)])
    zones._edit(zones.engine.add_zone, [(365, 55), (575, 55), (575, 365), (365, 365)])
    host._go_to_frame(11)
    zones.select_zone(0)
    shot(zones, "zones-controls.png")
    zones._open_gauge()
    zones._gauge_window.resize(820, 620)
    zones._gauge_window.slider.setValue(11)
    shot(zones._gauge_window, "zones-gauge.png")
    zones.close()

    pressure_path = scratch / "pressure.csv"
    pressure_path.write_text(
        "Timestamp,Arduino_ms,Raw_mbar\n"
        "2026-01-01 12:00:00.000,0,0\n2026-01-01 12:00:00.400,400,30\n"
        "2026-01-01 12:00:00.800,800,75\n2026-01-01 12:00:01.200,1200,100\n",
        encoding="utf-8",
    )
    pressure = PressureStrainWindow(PluginContext(host, "pressure_strain"),
                                    host.session.plugin("pressure_strain"))
    # The MTS demo frames carry no capture time in their names; give them 0.1 s spacing.
    demo_start = datetime(2026, 1, 1, 12, 0, 0).timestamp()
    with patch("plugins.pressure_strain.analysis.image_capture_times",
               return_value=demo_start + 0.1 * np.arange(len(paths))):
        assert pressure.load_pressure_file(str(pressure_path))
    series = pressure.current_plot_series()
    assert series is not None and len(series.strain) == 12
    export_plot_csv(str(scratch / "pressure-strain.csv"), series, paths)
    pressure.close()

    capture_normalization(host, scratch, base, shot, settle)

    pair = AlignedImagePairSequence([paths[0], paths[-1]], alignment=PairAlignment(
        mode="affine", affine_stretch=((.96, .012), (.012, 1.02)),
        translation=(8, -3), rotation_enabled=True, angle_degrees=1.5, pivot=(320, 210)))
    assert pair.validate_all()
    setup_path = save_pair_setup(scratch / "demo", pair)
    assert load_pair_setup(setup_path).fingerprint == pair.fingerprint
    alignment = PairAlignmentDialog(pair)
    alignment.resize(1120, 760)
    alignment.show()
    shot(alignment, "alignment.png")
    alignment.close()

    capture_mts(scratch, shot, settle)
    capture_lab(scratch, shot, settle)
    # The demonstration session is never saved: discard it when the window asks.
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
        host.close()
    print("Workflow checks passed: tracking, cleanup/undo, snapshot, exports, pair setup, all three plugins.")


if __name__ == "__main__":
    main()
