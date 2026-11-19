"""The frame timeline: scrubbing, range brackets, confirmation, playback and quality lanes."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.quality import frame_quality
from app.core.result import TrackerResult
from tests.synthetic import make_sequence
from tests.windows import close_discarding

Yes, No = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


class FrameQuality(unittest.TestCase):
    def test_counts_valid_active_points_and_medians(self):
        n, p = 4, 3
        fw = np.zeros((n, p, 2), np.float32)
        bw = fw.copy()
        bw[:, 0, 0] = [0.5, 0.25, 1.0, 0.0]  # point 0: distances 0.5, 0.25, 1.0 (last: seed)
        bw[:, 1, 0] = [1.5, 0.75, 3.0, 0.0]
        status_fw = np.ones((n, p), np.uint8)
        status_fw[2:, 1] = 0  # point 1 fails at cut 2
        status_bw = np.ones((n, p), np.uint8)
        err = np.zeros((n, p), np.float32)
        result = TrackerResult(0, n - 1, fw, status_fw, err, bw, status_bw, err, np.zeros(p), np.zeros(p))
        quality = frame_quality(result, np.array([True, True, False]))
        self.assertEqual(quality.n_active, 2)
        np.testing.assert_array_equal(quality.n_valid, [2, 2, 1, 1])
        np.testing.assert_allclose(quality.valid_fraction, [1, 1, 0.5, 0.5])
        np.testing.assert_allclose(quality.fb_median[:3], [1.0, 0.5, 1.0])
        self.assertTrue(np.isnan(quality.fb_median[-1]))  # the backward seed carries no information


class Timeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-timeline-")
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
        self.w.session.open_directory(root / "images")
        self.app.processEvents()
        self.bar = self.w.timeline.bar

    def track(self):
        session = self.w.session
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=30)
        session.track()

    def rail_point(self, x: float) -> QPoint:
        return QPoint(round(x), self.bar.RAIL_Y + self.bar.RAIL_H // 2)

    def drag(self, start: QPoint, end: QPoint) -> None:
        QTest.mousePress(self.bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
        QTest.mouseMove(self.bar, end)
        QTest.mouseRelease(self.bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)

    def test_shows_the_session_frames(self):
        panel = self.w.timeline
        self.assertTrue(panel.isEnabled())
        self.assertEqual((panel.current.value(), panel.reference.value(), panel.last.value()), (0, 0, 9))
        self.assertEqual(panel.reference.maximum(), 9)
        self.w.session.set_frame_range(2, 6)
        self.assertEqual((panel.reference.maximum(), panel.last.minimum()), (6, 2))
        self.assertEqual(panel.range_label.text(), "5 of 10 frames in range")

    def test_click_and_drag_scrub_the_current_frame(self):
        bar = self.bar
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(round(bar._x_center(6)), bar.height() - 5))
        self.assertEqual(self.w.state.current_index, 6)
        self.drag(QPoint(round(bar._x_center(6)), bar.height() - 5), QPoint(round(bar._x_center(3)), bar.height() - 5))
        self.assertEqual(self.w.state.current_index, 3)
        self.assertEqual(self.w.timeline.current.value(), 3)
        self.assertEqual(bar.frame_at(-50), 0)
        self.assertEqual(bar.frame_at(10 ** 6), 9)

    def test_dragging_a_bracket_sets_the_range_on_release(self):
        bar = self.bar
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         self.rail_point(bar._x_left(0)))
        QTest.mouseMove(bar, self.rail_point(bar._x_left(3)))
        self.assertEqual(bar.shown_range(), (3, 9))
        self.assertEqual((self.w.state.reference_index, self.w.state.current_index), (0, 3))  # shows it
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                           self.rail_point(bar._x_left(3)))
        self.assertEqual((self.w.state.reference_index, self.w.state.last_index), (3, 9))
        # The last bracket cannot pass the reference.
        self.drag(self.rail_point(bar._x_left(10)), self.rail_point(bar._x_center(1)))
        self.assertEqual((self.w.state.reference_index, self.w.state.last_index), (3, 3))

    def test_a_click_on_a_bracket_does_not_move_it(self):
        bar = self.bar
        self.w.session.set_frame_range(4, 7)
        for x in (bar._x_left(4) - 4, bar._x_left(4) + 4, bar._x_left(8) - 4, bar._x_left(8) + 4):
            QTest.mouseClick(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                             self.rail_point(x))
            self.assertEqual((self.w.state.reference_index, self.w.state.last_index), (4, 7))
            self.assertIsNone(bar._pending)

    def test_a_lost_release_ends_the_drag(self):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        bar = self.bar
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         self.rail_point(bar._x_left(10)))
        point = QPointF(self.rail_point(bar._x_left(5)))
        hover = QMouseEvent(QEvent.Type.MouseMove, point, bar.mapToGlobal(point), Qt.MouseButton.NoButton,
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(bar, hover)  # the button is up: the release went elsewhere
        self.assertIsNone(bar._drag)
        self.assertEqual(bar.shown_range(), (0, 9))

    def test_escape_cancels_a_bracket_drag(self):
        bar = self.bar
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         self.rail_point(bar._x_left(10)))
        QTest.mouseMove(bar, self.rail_point(bar._x_center(5)))
        QTest.keyClick(bar, Qt.Key.Key_Escape)
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                           self.rail_point(bar._x_center(5)))
        self.assertEqual(self.w.state.last_index, 9)

    def test_range_changes_that_discard_work_ask_first(self):
        self.track()
        with patch.object(QMessageBox, "question", return_value=No) as ask:
            self.drag(self.rail_point(self.bar._x_left(10)), self.rail_point(self.bar._x_center(6)))
        self.assertIn("tracking result", ask.call_args.args[2])
        self.assertIsNotNone(self.w.state.result)
        self.assertEqual((self.w.state.last_index, self.w.timeline.last.value()), (9, 9))
        with patch.object(QMessageBox, "question", return_value=Yes):
            self.w.timeline.last.setValue(6)
        self.assertIsNone(self.w.state.result)
        self.assertEqual(self.w.state.last_index, 6)

        # Without a result, only a moving reference asks (it would drop the ROI and seeds).
        self.w.session.detect_corners(maxCorners=10)
        with patch.object(QMessageBox, "question", return_value=Yes) as ask:
            self.w.timeline.last.setValue(8)
        ask.assert_not_called()
        with patch.object(QMessageBox, "question", return_value=No) as ask:
            self.w.timeline.reference.setValue(1)
        self.assertIn("the ROI and 10 seed points", ask.call_args.args[2])
        self.assertEqual(self.w.state.reference_index, 0)
        self.assertEqual(self.w.session.n_seeds, 10)

    def test_playback_steps_loops_and_stops(self):
        w = self.w
        w.session.set_frame_range(2, 5)
        w._go_to_frame(3)
        w._toggle_playback()
        self.assertTrue(w._play_timer.isActive())
        self.assertEqual(w.timeline.play_button.toolTip(), "Pause (P)")
        for expected in (4, 5, 2, 3):  # loops inside the tracked range
            w._play_step()
            self.assertEqual(w.state.current_index, expected)
        w.timeline.loop_button.setChecked(False)
        w._go_to_frame(5)
        w._play_step()
        self.assertFalse(w._play_timer.isActive())
        self.assertEqual(w.state.current_index, 5)

        w._play_shortcut.activated.emit()  # P: from the end, playback starts over
        self.assertTrue(w._play_timer.isActive())
        self.assertEqual(w.state.current_index, 2)
        w.timeline.frameRequested.emit(4)  # scrubbing pauses
        self.assertFalse(w._play_timer.isActive())
        self.assertEqual(w.state.current_index, 4)

        w._go_to_frame(8)  # outside the range: the whole sequence plays
        self.assertEqual(w._playback_bounds(), (0, 9))
        w._toggle_playback()
        w.set_scripts_running(True)
        self.assertFalse(w._play_timer.isActive())
        self.assertFalse(w.timeline.frames_enabled())
        w.session.set_current_frame(1)  # a script's own changes keep the timeline locked
        self.assertFalse(w.timeline.frames_enabled())
        w.set_scripts_running(False)
        self.assertTrue(w.timeline.frames_enabled())

    def test_starting_a_canvas_tool_pauses_playback(self):
        w = self.w
        w._toggle_playback()
        w._begin_roi_on_reference("rectangle")  # the r shortcut
        self.assertFalse(w._play_timer.isActive())
        self.assertTrue(w.define_roi_action.isChecked())
        w._cancel_roi_definition()
        w._toggle_playback()
        w._go_to_frame(0)
        w.add_points_action.setChecked(True)
        self.assertFalse(w._play_timer.isActive())
        self.assertTrue(w.add_points_action.isChecked())

    def test_quality_lanes_follow_the_result_and_mask(self):
        self.assertIsNone(self.bar._quality)
        self.track()
        quality = self.bar._quality
        self.assertEqual(len(quality.n_valid), self.w.state.n_cut)
        self.assertEqual(quality.n_active, self.w.state.result.n_points)
        self.w.session.remove_points([0, 1])
        self.assertEqual(self.bar._quality.n_active, self.w.state.result.n_points - 2)
        self.assertIn("Valid points:", self.bar._tooltip(4))
        self.assertIn("no information", self.bar._tooltip(9))
        self.bar._hover = 5
        self.assertFalse(self.bar.grab().isNull())  # paints ticks, rail, lanes and crosshair
        self.w.session.clear_tracking()
        self.assertIsNone(self.bar._quality)
        self.w.session.set_frame_range(0, 6)
        self.assertIn("outside the tracked range", self.bar._tooltip(9))

    def test_wheel_steps_frames(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QWheelEvent
        position = QPointF(self.bar._x_center(0), 20)
        event = QWheelEvent(position, self.bar.mapToGlobal(position), QPoint(0, 0), QPoint(0, -120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(self.bar, event)
        self.assertEqual(self.w.state.current_index, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
