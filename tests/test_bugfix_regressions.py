"""Desired-behavior regressions for the 2026-09-26 bug-fix pass."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtWidgets import QApplication, QWidget
from app.core.cleanup import BAND_CAP, Thresholds, build_mask, compute_metrics, thresholds_from_dict, thresholds_to_dict
from app.core.image_sequence import discover
from app.core.result import TrackerResult
from app.core.roi import ROI
from app.core.tracking import track
from app.plugins import PluginContext, TrackerPlugin
from app.plugins.manager import PluginRecord
from tests.synthetic import make_sequence
from tests.windows import close_discarding


def flush_deletes():
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class BugfixRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ecm-bugfix-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def host(self, n_frames=4):
        from app.gui.main_window import MainWindow
        host = MainWindow()
        self.addCleanup(close_discarding, host)
        self.addCleanup(host.deleteLater)
        folder = self.root / "images"
        folder.mkdir(exist_ok=True)
        make_sequence(str(folder), n_frames=n_frames)
        self.assertTrue(host._load_paths(discover(str(folder)), str(folder)))
        return host

    def tracked_host(self):
        host = self.host()
        host.state.roi = ROI([(40, 40), (280, 40), (280, 200), (40, 200)])
        host._detect_grid()
        host._run_tracking()
        self.assertIsNotNone(host.state.result)
        return host

    # ---- core window ----------------------------------------------------------------------
    def test_grid_from_oversized_roi_stays_inside_image(self):
        host = self.host()
        h, w = host.state.image_size()
        host.state.roi = ROI([(-30, -30), (w + 30, -30), (w + 30, h + 30), (-30, h + 30)])
        host._detect_grid()
        f = host.state.features
        self.assertGreater(len(f), 0)
        self.assertTrue(((f[:, 0] >= 0) & (f[:, 1] >= 0) & (f[:, 0] < w) & (f[:, 1] < h)).all())
        self.assertIsNotNone(track(host.state.sequence, 0, 3, f, host.state.lk_params))

    def test_cancelled_roi_redefinition_keeps_previous_roi(self):
        host = self.host()
        original = ROI([(10, 10), (100, 10), (100, 100), (10, 100)])
        host.state.roi = original
        host._begin_roi_definition("rectangle")
        host._cancel_roi_definition()
        self.assertIs(host.state.roi, original)
        # Leaving the reference frame mid-definition also restores it.
        host._begin_roi_definition("ngon")
        host.canvas._interaction.on_press(QPointF(5, 5), None)
        host._go_to_frame(1)
        self.assertIs(host.state.roi, original)
        self.assertFalse(host.define_roi_action.isChecked())
        self.assertTrue(host.clear_roi_action.isEnabled())

    def test_export_status_names_range_sidecar(self):
        host = self.tracked_host()
        out = self.root / "out" / "run1.npy"
        out.parent.mkdir()
        with patch("app.gui.main_window.QFileDialog.getSaveFileName", return_value=(str(out), "")):
            host._export()
        self.assertTrue((out.parent / "run1.sequence.txt").is_file())
        self.assertIn("run1.sequence.txt", host.statusBar().currentMessage())

    # ---- cleanup --------------------------------------------------------------------------
    def test_enabled_band_at_default_keeps_every_point(self):
        from app.gui.cleanup_dialog import CleanupDialog
        ref = np.array([[10, 10], [40, 10], [10, 40], [40, 40]], np.float32)
        xy = np.stack([ref, ref + 1, ref + 2])
        status = np.ones((3, 4), np.uint8)
        err = np.array([[0, 0, 0, 0], [.1, .2, .3, 1.2345674], [.1, .2, .3, 1.2345674]], np.float32)
        result = TrackerResult(0, 2, xy, status, err, xy, status, err, np.zeros(4), np.zeros(4))
        metrics = compute_metrics(result, None, (100, 100))
        dialog = CleanupDialog(metrics, None)
        self.addCleanup(dialog.deleteLater)
        dialog.opencv_error.enable.setChecked(True)
        self.assertTrue(build_mask(metrics, dialog.thresholds()).all())

    def test_legacy_saved_thresholds_default_min_eigenvalue_to_keep_all(self):
        data = thresholds_to_dict(Thresholds())
        data.pop("min_eigenvalue")
        restored = thresholds_from_dict(data)
        self.assertEqual(restored.min_eigenvalue.hi, 0.0)
        self.assertEqual(restored.fb_max.hi, BAND_CAP)

    def test_cleanup_counts_follow_external_mask_changes(self):
        host = self.tracked_host()
        host._open_cleanup()
        n = host.state.result.n_points
        keep = np.ones(n, dtype=bool)
        keep[0] = False
        host.apply_keep_mask(keep)  # e.g. the Delete tool or a plugin, not the dialog
        self.assertEqual(host._cleanup_dialog.count_label.text(), f"Keeping {n - 1} / {n - 1} points")

    def test_closed_dialogs_are_released(self):
        from app.gui.cleanup_dialog import CleanupDialog
        from PySide6.QtWidgets import QProgressDialog
        host = self.tracked_host()
        for _ in range(3):
            host._open_cleanup()
            host._cleanup_dialog._on_save()  # starts the "Saved" timer on a soon-deleted button
            host._cleanup_dialog.reject()
            flush_deletes()
        self.assertEqual(host.findChildren(CleanupDialog), [])
        self.assertEqual(host.findChildren(QProgressDialog), [])

    # ---- plugins --------------------------------------------------------------------------
    def test_relaunch_after_close_keeps_plugin_state(self):
        host = self.host()
        manager = host.plugin_manager
        self.addCleanup(manager.shutdown)
        manager.launch("affine_zones")
        first = manager._records["affine_zones"].window
        first.engine.add_zone([(0, 0), (10, 0), (10, 10)], "#2563eb")
        first.close()
        manager.launch("affine_zones")
        again = manager._records["affine_zones"].window
        self.assertIs(again, first)
        self.assertEqual(len(again.zones), 1)
        self.assertTrue(again.isVisible())

    def test_relaunch_with_new_widget_releases_closed_one(self):
        host = self.host()
        manager = host.plugin_manager

        class Plugin(TrackerPlugin):
            def launch(self):
                window = QWidget()
                window.show()
                return window

        rec = PluginRecord("temp", "temp", cls=Plugin)
        manager._records["temp"] = rec
        self.addCleanup(manager.shutdown)
        manager.launch("temp")
        old = rec.window
        instance = rec.instance
        old.close()
        manager.launch("temp")
        flush_deletes()
        self.assertIs(rec.instance, instance)
        self.assertFalse(shiboken6.isValid(old))
        self.assertTrue(rec.window.isVisible())

    def test_ransac_escape_tears_down_preview(self):
        from plugins.affine_zones.zones import AffineZonesWindow
        host = self.tracked_host()
        ctx = PluginContext(host, "affine_zones")
        self.addCleanup(ctx.dispose)
        window = AffineZonesWindow(ctx, host.session.plugin("affine_zones"))
        self.addCleanup(window.close)
        window.show()
        window.engine.add_zone([(30, 30), (290, 30), (290, 210), (30, 210)], "#2563eb")
        window.table.selectRow(0)
        window._open_ransac()
        self.assertIsNotNone(window._ransac_preview)
        window._ransac_dialog.reject()  # what Esc does
        self.assertIsNone(window._ransac_preview)
        self.assertIsNone(window._ransac_dialog)

    def test_zone_drawing_cancelled_by_foreign_interaction(self):
        from plugins.affine_zones.zones import AffineZonesWindow
        host = self.host()
        ctx = PluginContext(host, "affine_zones")
        self.addCleanup(ctx.dispose)
        window = AffineZonesWindow(ctx, host.session.plugin("affine_zones"))
        self.addCleanup(window.close)
        window.show()
        window._start_zone()
        host.canvas._interaction.on_press(QPointF(5, 5), None)
        host.canvas.clear_interaction()  # e.g. a range change or another canvas tool
        self.assertIsNone(window._tool)
        self.assertFalse(window.finish_btn.isEnabled())
        self.assertTrue(window.new_btn.isEnabled())

    def test_mts_spin_boxes_apply_on_commit_not_per_keystroke(self):
        from plugins.mts_uniaxial.window import MtsUniaxialWindow
        host = self.host()
        ctx = PluginContext(host, "mts_uniaxial")
        self.addCleanup(ctx.dispose)
        window = MtsUniaxialWindow(ctx, host.session.plugin("mts_uniaxial"))
        self.addCleanup(window.dispose)
        self.assertFalse(window.ref_spin.keyboardTracking())
        self.assertFalse(window.offset_spin.keyboardTracking())

    def test_mts_manifest_tolerates_paths_without_relative_form(self):
        from plugins.mts_uniaxial import project_io
        from plugins.mts_uniaxial.state import MtsProjectState
        state = MtsProjectState()
        state.root = str(self.root / "experiment")
        state.sensor_file = "D:/elsewhere/specimen.dat"
        state.log_path = str(self.root / "experiment" / "images" / "VDCCam.log")
        real = os.path.relpath

        def relpath(path, start=None):
            if str(path).startswith("D:"):
                raise ValueError("path is on mount 'D:', start on mount 'C:'")
            return real(path, start)

        with patch("os.path.relpath", side_effect=relpath):
            project_io.save_manifest(state)
        manifest = json.loads((Path(project_io.project_dir(state.root)) / project_io.MANIFEST).read_text())
        self.assertEqual(set(manifest["relative_paths"]), {"log_path"})
        manifest["relative_paths"] = ["not", "a", "mapping"]
        (Path(project_io.project_dir(state.root)) / project_io.MANIFEST).write_text(json.dumps(manifest))
        self.assertIsNone(project_io.load_project(state.root))

    def test_plugin_metrics_cache_follows_result_identity(self):
        host = self.host(n_frames=3)
        ctx = PluginContext(host, "metrics")
        self.addCleanup(ctx.dispose)

        def make(points):
            ref = (np.arange(points * 2, dtype=np.float32).reshape(points, 2) % 50) + 10
            xy = np.stack([ref, ref + 1, ref + 2])
            status = np.ones((3, points), np.uint8)
            err = np.zeros((3, points), np.float32)
            return TrackerResult(0, 2, xy, status, err, xy, status, err, np.zeros(points), np.zeros(points))

        host.state.result, host.state.active_mask = make(4), np.ones(4, bool)
        self.assertEqual(ctx.metrics().n_points, 4)
        # Simulate a freed result whose id() is reused: the cache must not match on id alone.
        stale_id = id(host.state.result)
        host.state.result, host.state.active_mask = make(7), np.ones(7, bool)
        with patch("builtins.id", return_value=stale_id):
            self.assertEqual(ctx.metrics().n_points, 7)

    # ---- 2026-10-20 review pass -----------------------------------------------------------
    def test_space_pan_releases_when_canvas_loses_focus(self):
        from PySide6.QtGui import QFocusEvent, QKeyEvent
        host = self.host()
        canvas = host.canvas
        canvas.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(canvas._space_pan)
        canvas.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))  # the key-release never arrives
        self.assertFalse(canvas._space_pan)
        self.assertFalse(canvas._panning)

    def test_second_load_during_validation_is_reported_not_raised(self):
        host = self.host()
        host.session._validating = True  # a load is still decoding frames (progress dialog pumping events)
        try:
            with patch("app.gui.main_window.QMessageBox.critical", return_value=None) as box:
                ok = host._load_paths(discover(str(self.root / "images")), str(self.root / "images"))
        finally:
            host.session._validating = False
        self.assertFalse(ok)
        self.assertTrue(box.called)

    def test_point_manager_metrics_follow_result_replacement(self):
        host = self.tracked_host()
        host._open_point_manager()
        dialog = host._point_manager
        stale_id = id(host.state.result)
        host.session.clear_tracking()
        host.session.detect_grid(spacing_x=40, spacing_y=40)
        host.session.track()  # a different, smaller point set
        with patch("builtins.id", return_value=stale_id):
            dialog.rebuild()
        self.assertIs(dialog._metrics, host.session.metrics())
        self.assertEqual(dialog._metrics.n_points, host.state.result.n_points)
        self.assertEqual(dialog.table.rowCount(), host.state.result.n_points)

    def test_parameter_dialogs_commit_through_session(self):
        from app.scripting.session import PARAMS
        from app.gui.dialogs import CornerDetectionDialog, GridDialog, TrackerDialog
        host = self.host()
        seen = []
        host.session.add_listener(lambda kinds: seen.append(set(kinds)))
        recorder = host.session.start_recording()
        for opener, cls, field, value in (
            (host._open_tracker_dialog, TrackerDialog, lambda d: d.field("win_size"), 31),
            (host._open_corner_dialog, CornerDetectionDialog, lambda d: d.max_corners, 123),
            (host._open_grid_dialog, GridDialog, lambda d: d.spacing_x, 33),
        ):
            def exec_(dialog, field=field, value=value):
                field(dialog).setValue(value)
                return 1
            with patch.object(cls, "exec", new=exec_):  # a plain function binds `dialog` as self
                opener()
        self.assertEqual(host.state.lk_params["win_size"], 31)
        self.assertEqual(host.state.shi_tomasi_params["maxCorners"], 123)
        self.assertEqual(host.state.grid_params["spacing_x"], 33)
        self.assertEqual([k for k in seen if PARAMS in k], [{PARAMS}] * 3)
        script = host.session.stop_recording().script()
        self.assertIn("session.set_tracking_method(\n    'lk',", script)
        self.assertIn("win_size=31", script)
        self.assertIsNot(recorder, None)

    def test_point_manager_regains_canvas_after_roi_definition(self):
        from app.gui.point_manager import PointSelectInteraction
        host = self.host()
        host.state.roi = ROI([(40, 40), (280, 40), (280, 200), (40, 200)])
        host._detect_grid()
        host._open_point_manager()
        self.assertIsInstance(host.canvas._interaction, PointSelectInteraction)
        host._begin_roi_definition("rectangle")
        tool = host.canvas._interaction
        tool.on_press(QPointF(10, 10), None)
        tool.on_move(QPointF(120, 120), None)
        tool.on_release(QPointF(120, 120), None)
        self.assertIsInstance(host.canvas._interaction, PointSelectInteraction)
        host._begin_roi_definition("ngon")
        host._cancel_roi_definition()
        self.assertIsInstance(host.canvas._interaction, PointSelectInteraction)
        host.add_points_action.setChecked(True)
        host.add_points_action.setChecked(False)
        self.assertIsInstance(host.canvas._interaction, PointSelectInteraction)
        host._point_manager.reject()
        self.assertIsNone(host.canvas._interaction)

    def _zones_window(self, host):
        from plugins.affine_zones.zones import AffineZonesWindow
        ctx = PluginContext(host, "affine_zones")
        self.addCleanup(ctx.dispose)
        window = AffineZonesWindow(ctx, host.session.plugin("affine_zones"))
        self.addCleanup(window.close)
        window.show()
        window.engine.add_zone([(30, 30), (290, 30), (290, 210), (30, 210)], "#2563eb")
        window.engine.add_zone([(60, 60), (200, 60), (200, 180), (60, 180)], "#16a34a")
        return window

    def test_frame_scrub_does_not_replot_or_refresh_gauge(self):
        host = self.tracked_host()
        window = self._zones_window(host)
        window._open_plot()
        window._open_gauge()
        engine = window.engine
        with patch.object(window, "_refresh_plot") as replot, \
                patch.object(window._gauge_window, "refresh") as gauge, \
                patch.object(engine, "fit_zone", wraps=engine.fit_zone) as fits:
            host._go_to_frame(2)
        self.assertFalse(replot.called)
        self.assertFalse(gauge.called)
        self.assertEqual(fits.call_count, len(window.zones))  # current-frame fits only
        with patch.object(window, "_refresh_plot") as replot:
            window._refresh()  # a data change (result/mask/zones) still replots
        self.assertTrue(replot.called)

    def test_ransac_dialog_closes_when_result_is_discarded(self):
        host = self.tracked_host()
        window = self._zones_window(host)
        window.table.selectRow(0)
        window._open_ransac()
        self.assertIsNotNone(window._ransac_dialog)
        host.set_frame_range(0, 2)  # discards the result the dialog was previewing
        self.assertIsNone(window._ransac_dialog)
        self.assertIsNone(window._ransac_preview)

    def test_finish_zone_button_keeps_too_few_vertices(self):
        host = self.host()
        window = self._zones_window(host)
        n = len(window.zones)
        window._start_zone()
        tool = window._tool
        tool.on_press(QPointF(5, 5), None)
        tool.on_press(QPointF(50, 5), None)
        window._finish_zone()  # the button
        self.assertIs(window._tool, tool)
        self.assertEqual(len(tool.vertices), 2)
        self.assertIn("at least 3", host.statusBar().currentMessage())
        tool.on_press(QPointF(50, 50), None)
        window._finish_zone()
        self.assertIsNone(window._tool)
        self.assertEqual(len(window.zones), n + 1)
        # With no vertices the button just leaves drawing mode.
        window._start_zone()
        window._finish_zone()
        self.assertIsNone(window._tool)
        self.assertEqual(len(window.zones), n + 1)

    def test_zone_vertices_ignored_off_reference_frame(self):
        host = self.host()
        window = self._zones_window(host)
        window._start_zone()
        host._go_to_frame(2)
        window._tool.on_press(QPointF(5, 5), None)
        self.assertEqual(window._tool.vertices, [])
        self.assertIn("reference frame", host.statusBar().currentMessage())
        host._go_to_frame(0)
        window._tool.on_press(QPointF(5, 5), None)
        self.assertEqual(len(window._tool.vertices), 1)

    def test_stretch_plot_without_data_has_no_legend_warning(self):
        import warnings
        host = self.host()
        window = self._zones_window(host)  # zones but no result
        window.ctx._state.result = None
        from plugins.affine_zones.zones import StretchPlotWindow, _load_matplotlib
        plot = StretchPlotWindow(window, _load_matplotlib())
        self.addCleanup(plot.close)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            plot.replot()
        self.assertIsNone(plot.ax.get_legend())

    def test_pressure_csv_header_tolerates_padding(self):
        from plugins.pressure_strain.analysis import parse_pressure_csv
        path = self.root / "pressure.csv"
        path.write_text(
            "Timestamp, Arduino_ms, Raw_mbar\n"
            "2026-01-01 10:00:00.000, 1000, 1013.2\n"
            "2026-01-01 10:00:01.000, 2000, 1013.4\n"
            "2026-01-01 10:00:02.000, 3000, 1013.9\n",
            encoding="utf-8",
        )
        data = parse_pressure_csv(str(path))
        self.assertEqual(len(data.pressure_mbar), 3)

    def test_pressure_plot_failure_leaves_no_orphan_widget(self):
        from plugins.pressure_strain.window import PressureStrainWindow
        host = self.host()
        ctx = PluginContext(host, "pressure_strain")
        self.addCleanup(ctx.dispose)
        window = PressureStrainWindow(ctx, host.session.plugin("pressure_strain"))
        self.addCleanup(window.close)
        before = len(window.findChildren(QWidget))
        with patch("plugins.pressure_strain.plot._load_matplotlib", side_effect=ImportError("no backend")), \
                patch.object(window, "plot_series_or_reason", return_value=(object(), None)), \
                patch("plugins.pressure_strain.window.QMessageBox.critical", return_value=None):
            window._open_plot()
        self.assertIsNone(window._plot_window)
        self.assertEqual(len(window.findChildren(QWidget)), before)

    # ---- discovery ------------------------------------------------------------------------
    def test_directory_scan_skips_hidden_files(self):
        folder = self.root / "scan"
        folder.mkdir()
        for name in ("img_1.png", "._img_1.png", ".hidden.png"):
            (folder / name).write_bytes(b"")
        self.assertEqual([os.path.basename(p) for p in discover(str(folder))], ["img_1.png"])
        explicit = [str(folder / "._img_1.png"), str(folder / "img_1.png")]
        self.assertEqual(len(discover(explicit)), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
