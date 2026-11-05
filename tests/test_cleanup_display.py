"""Display modes (point colors, trails, arrows) and the histogram-based Cleanup dialog."""
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QTransform
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from app.core.cleanup import (
    COMPLETE_TRACK_FILTERS,
    BandFilter,
    Thresholds,
    build_mask,
    compute_metrics,
    thresholds_from_filters,
)
from app.core.quality import color_scale, robust_cutoff
from app.core.result import TrackerResult
from app.models.project_state import DEFAULT_DISPLAY, validate_display
from app.scripting import Session
from tests.synthetic import make_sequence
from tests.windows import close_discarding


class QualityHelpers(unittest.TestCase):
    def test_robust_cutoff(self):
        rng = np.random.default_rng(1)
        values = np.concatenate([rng.normal(1.0, 0.1, 500), [9.0, 12.0, np.inf, np.nan]])
        cutoff = robust_cutoff(values)
        self.assertTrue(1.2 < cutoff < 1.45)  # median + 3 sigma, untouched by the outliers
        self.assertIsNone(robust_cutoff(np.array([np.inf, np.nan])))
        self.assertEqual(robust_cutoff(np.full(5, 0.25)), 0.25)  # nothing finite is an outlier
        # More than half identical: MAD is 0, the standard deviation takes over.
        self.assertGreater(robust_cutoff(np.array([0, 0, 0, 0, 1.0])), 0)

    def test_color_scale(self):
        self.assertEqual(color_scale(np.array([np.inf, np.nan])), 1.0)
        self.assertEqual(color_scale(np.zeros(4)), 1.0)
        self.assertAlmostEqual(color_scale(np.arange(101.0), 95), 95.0)


class DisplayModes(unittest.TestCase):
    def test_validation_of_choices(self):
        merged = validate_display({"color_by": "rainbow", "trail": "full", "vector_scale": 500.0})
        self.assertEqual((merged["color_by"], merged["trail"], merged["vector_scale"]),
                         ("uniform", "full", DEFAULT_DISPLAY["vector_scale"]))
        session = Session()
        with self.assertRaises(ValueError):
            session.set_display_params(color_by="rainbow")
        with self.assertRaises(ValueError):
            session.set_display_params(trail=True)
        self.assertEqual(session.set_display_params(color_by="displacement", vector_scale=5)["vector_scale"], 5)

    def test_ramp_and_arrows(self):
        from app.gui.overlay_render import RAMP, RAMP_BINS, arrow_polylines, ramp_bins, to_screen
        self.assertEqual(len(RAMP), RAMP_BINS)
        self.assertGreater(sum(RAMP[0]), sum(RAMP[-1]))  # light (small) to dark (large)
        np.testing.assert_array_equal(ramp_bins(np.array([0, 0.5, 1, 7, np.inf, np.nan]), 1.0),
                                      [0, 16, 31, 31, 31, 31])
        shafts, heads = arrow_polylines(np.array([[0, 0], [5, 5.0]]), np.array([[10, 0], [5.2, 5.0]]))
        self.assertEqual((shafts.shape, heads.shape), ((1, 2, 2), (1, 3, 2)))  # sub-pixel arrow dropped
        head_length = np.hypot(*(heads[0, 0] - heads[0, 1]))
        self.assertLessEqual(head_length, 7.0 + 1e-9)
        transform = QTransform().translate(3, 4).scale(2, 2)
        np.testing.assert_allclose(to_screen(transform, np.array([[1.0, 1.0]])), [[5, 6]])

    def test_line_layer_draws_where_asked(self):
        from app.gui.overlay_render import LineLayer
        layer = LineLayer(40, 30, 1.0)
        self.assertIsNone(layer.image())  # nothing drawn: nothing to paint
        layer.polylines(np.array([[[5.0, 10.0], [35.0, 10.0]]]), (255, 0, 0))
        image = layer.image()
        self.assertEqual((image.width(), image.height()), (40, 30))
        self.assertGreater(image.pixelColor(20, 10).alpha(), 200)
        self.assertEqual(image.pixelColor(20, 25).alpha(), 0)


class _Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-cleanup-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(root / "config")})
        env.start()
        self.addCleanup(env.stop)
        make_sequence(str(root / "images"), n_frames=10)
        from app.gui.main_window import MainWindow
        self.w = MainWindow()
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(close_discarding, self.w)
        self.w.resize(1300, 850)
        self.w.show()
        session = self.w.session
        session.open_directory(root / "images")
        session.set_roi_rectangle(40, 30, 280, 210)
        session.detect_corners(maxCorners=80, qualityLevel=0.01, minDistance=6)
        session.track()
        self.app.processEvents()


class DisplayDialogAndCanvas(_Window):
    def test_dialog_edits_the_new_modes_live(self):
        from app.gui.dialogs import DisplayDialog
        seen = {}
        dialog = DisplayDialog(dict(DEFAULT_DISPLAY), seen.update, self.w)
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.vector_scale.isEnabled())
        dialog.color_by.setCurrentIndex(dialog.color_by.findData("fb_error"))
        dialog.trail.setCurrentIndex(dialog.trail.findData("full"))
        dialog.show_vectors.setChecked(True)
        self.assertTrue(dialog.vector_scale.isEnabled())
        dialog.vector_scale.setValue(8.5)
        self.assertEqual({k: seen[k] for k in ("color_by", "trail", "show_vectors", "vector_scale")},
                         {"color_by": "fb_error", "trail": "full", "show_vectors": True, "vector_scale": 8.5})
        self.w.session.set_display_params(**dialog.values())  # what the window applies on OK

    def test_color_groups_and_fixed_scale(self):
        canvas = self.w.canvas
        result = self.w.state.result
        points = np.arange(result.n_points)
        self.w.session.set_display_params(color_by="displacement")
        last = self.w.state.n_cut - 1
        groups = canvas._point_groups(points, last)
        self.assertEqual(sum(len(p) for _, p, _ in groups), result.n_points)
        self.assertTrue(all(ramp for _, _, ramp in groups))
        _, scale_last = canvas._color_values("displacement", last)
        _, scale_first = canvas._color_values("displacement", 1)
        self.assertEqual(scale_first, scale_last)  # one scale for the whole range
        self.w.session.remove_points([0])  # a new active set re-derives the scale
        canvas._color_values("displacement", last)
        self.assertEqual(canvas._scale_cache[0], (id(result), self.w.state.revision))
        self.w.session.set_display_params(color_by="uniform")
        self.assertEqual(len(canvas._point_groups(points, last)), 1)

    def test_every_mode_paints(self):
        self.w._go_to_frame(self.w.state.last_index)
        for params in (dict(color_by="fb_error", trail="full", show_vectors=True, vector_scale=10.0),
                       dict(color_by="displacement", trail="previous", show_window_box=True),
                       dict(color_by="uniform", trail="none", show_vectors=True)):
            self.w.session.set_display_params(**params)
            self.assertFalse(self.w.canvas.grab().isNull())
        self.w._go_to_frame(0)  # at the reference: no trails or arrows, markers only
        self.assertFalse(self.w.canvas.grab().isNull())


class CleanupDialog(_Window):
    def open(self):
        self.w._open_cleanup()
        dialog = self.w._cleanup_dialog
        self.assertIsNotNone(dialog)
        self.app.processEvents()
        return dialog

    def test_no_default_button_and_enter_only_commits(self):
        dialog = self.open()
        buttons = dialog.findChildren(QPushButton)
        self.assertEqual([b.text() for b in buttons if b.isDefault() or b.autoDefault()], [])
        self.assertEqual(dialog.apply_btn.objectName(), "primaryButton")
        row = dialog.fb_mean
        row.enable.setChecked(True)
        before = self.w.state.active_mask.copy()
        row.value_box.setFocus()
        row.value_box.lineEdit().selectAll()
        QTest.keyClicks(row.value_box, "0.000001")
        QTest.keyClick(row.value_box, Qt.Key.Key_Return)
        self.assertAlmostEqual(row.band().hi, 0.000001)
        self.assertTrue(row.enable.isChecked())  # not reset
        np.testing.assert_array_equal(self.w.state.active_mask, before)  # not applied

    def test_clicking_a_histogram_enables_its_filter_at_that_value(self):
        dialog = self.open()
        row = dialog.distance
        self.assertFalse(row.enable.isChecked())
        histogram = row.histogram
        rect = histogram._plot_rect()
        x = rect.left() + rect.width() / 2
        QTest.mouseClick(histogram, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(round(x), round(rect.center().y())))
        self.assertTrue(row.enable.isChecked())
        self.assertAlmostEqual(row.band().hi, histogram._value_at(round(x)), places=6)
        self.assertTrue(row.value_box.isEnabled())

        # Its own count: what this filter alone removes from the active points.
        metrics = self.w._cleanup_metrics
        alone = Thresholds(distance=row.band())
        expected = int((self.w.state.active_mask & ~build_mask(metrics, alone)).sum())
        self.assertEqual(row.removes_label.text(), f"removes {expected}")
        self.assertEqual(dialog.fb_max.removes_label.text(), "")  # disabled: no count

    def test_integer_bands_snap_to_whole_frames(self):
        dialog = self.open()
        histogram = dialog.fw_failures.histogram
        rect = histogram._plot_rect()
        value = histogram._value_at(rect.left() + rect.width() * 0.37)
        self.assertEqual(value, round(value))

    def test_suggest_sets_robust_fb_cutoffs(self):
        dialog = self.open()
        suggest = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Suggest")
        suggest.click()
        active = self.w.state.active_mask
        for name, values in (("fb_mean", self.w.state.result.fb_mean_error),
                             ("fb_max", self.w.state.result.fb_max_error)):
            band = getattr(dialog, name).band()
            self.assertTrue(band.enabled)
            expected = math.ceil(robust_cutoff(values[active]) * 1e6 - 1e-9) / 1e6
            self.assertAlmostEqual(band.hi, expected, places=9)
        self.assertTrue(dialog.count_label.text().startswith("Keeping "))

    def test_undo_button_follows_the_undo_stack(self):
        dialog = self.open()
        self.assertFalse(dialog.undo_btn.isEnabled())
        dialog.fb_mean.set_band(type(dialog.fb_mean.band())(True, 0.0, 1.0))
        self.w._cleanup_apply()
        self.assertTrue(dialog.undo_btn.isEnabled())
        self.w._cleanup_undo()
        self.assertFalse(dialog.undo_btn.isEnabled())

    def test_remove_incomplete_tracks_keeps_only_complete_ones(self):
        session = self.w.session
        session.add_seeds([(300, 100), (305, 120), (310, 140), (314, 160)])  # drift out of the image
        session.track()
        dialog = self.open()
        metrics = self.w._cleanup_metrics
        complete = (metrics.fail_count_fw == 0) & (metrics.fail_count_bw == 0)
        incomplete = int((~complete).sum())
        self.assertGreater(incomplete, 0)
        self.assertEqual(dialog.incomplete_btn.text(), f"Remove incomplete tracks ({incomplete})")
        dialog.fb_mean.set_band(BandFilter(True, 0.0, 1.0))  # the dialog's filters are not applied
        recorder = session.start_recording()
        dialog.incomplete_btn.click()
        session.stop_recording()
        np.testing.assert_array_equal(self.w.state.active_mask, complete)
        self.assertIn("session.cleanup(fw_failures=0, bw_failures=0)", recorder.script())
        self.assertEqual(dialog.incomplete_btn.text(), "Remove incomplete tracks (0)")
        self.assertFalse(dialog.incomplete_btn.isEnabled())
        dialog.undo_btn.click()
        self.assertTrue(self.w.state.active_mask.all())
        self.assertTrue(dialog.incomplete_btn.isEnabled())

    def test_histograms_show_only_active_points(self):
        dialog = self.open()
        n = self.w.state.result.n_points
        self.assertEqual(len(dialog.fb_mean.active_values), n)
        self.w.session.remove_points([0, 1, 2])
        self.assertEqual(len(dialog.fb_mean.active_values), n - 3)
        self.assertFalse(dialog.grab().isNull())


class Applicability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_rows_of_another_quality_kind_are_not_shown(self):
        from app.gui.cleanup_dialog import CleanupDialog
        ref = np.array([[10, 10], [40, 10], [10, 40]], np.float32)
        xy = np.stack([ref, ref + 1])
        status = np.ones((2, 3), np.uint8)
        eigen = np.array([[0, 0, 0], [0.5, 0.01, 0.2]], np.float32)
        result = TrackerResult(0, 1, xy, status, eigen, xy, status, eigen, np.zeros(3), np.zeros(3),
                               error_kind="min_eigenvalue")
        dialog = CleanupDialog(compute_metrics(result, None, (100, 100)), None)
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        self.assertFalse(dialog.opencv_error.enable.isVisible())
        self.assertFalse(dialog.opencv_error.enable.isEnabled())
        self.assertTrue(dialog.min_eigenvalue.enable.isVisible())
        histogram = dialog.min_eigenvalue.histogram
        histogram.set_threshold(0.1, True)
        np.testing.assert_array_equal(histogram.removed(np.array([0.5, 0.01, 0.2])), [False, True, False])


class IncompleteTracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_a_track_lost_in_either_pass_is_incomplete(self):
        from app.gui.cleanup_dialog import CleanupDialog
        xy = np.tile(np.array([[10, 10], [40, 10], [10, 40]], np.float32), (4, 1, 1))
        # Complete; lost forward at frame 2 (so never tracked back); lost on the last step back.
        status_fw = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 1], [1, 0, 1]], np.uint8)
        status_bw = np.array([[1, 0, 0], [1, 0, 1], [1, 0, 1], [1, 0, 1]], np.uint8)
        err = np.zeros((4, 3), np.float32)
        result = TrackerResult(0, 3, xy, status_fw, err, xy, status_bw, err, np.zeros(3), np.zeros(3))
        metrics = compute_metrics(result, None, (100, 100))
        np.testing.assert_array_equal(metrics.fail_count_fw, [0, 2, 0])
        np.testing.assert_array_equal(metrics.fail_count_bw, [0, 4, 1])
        complete = build_mask(metrics, thresholds_from_filters(**COMPLETE_TRACK_FILTERS))
        np.testing.assert_array_equal(complete, [True, False, False])

        dialog = CleanupDialog(metrics, None)
        self.addCleanup(dialog.deleteLater)
        requests = []
        dialog.removeIncompleteRequested.connect(lambda: requests.append(True))
        self.assertEqual(dialog.incomplete_btn.text(), "Remove incomplete tracks (2)")
        dialog.incomplete_btn.click()
        self.assertEqual(requests, [True])
        dialog.update_preview(np.array([True, False, True]), np.ones(3, bool), False)
        self.assertEqual(dialog.incomplete_btn.text(), "Remove incomplete tracks (1)")  # active only
        self.assertIn("lost", dialog.fw_failures.enable.toolTip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
