"""Regressions for the Critical findings of the November 2026 review (review/PLAN.md, CR-1..CR-9).

Every test uses synthetic data in a temporary folder and a temporary settings directory.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from app.scripting import Session
from tests.synthetic import make_sequence


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-critical-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)

    def folder(self, name="images", n_frames=4, seed=0):
        images = self.root / name
        if not images.exists():
            make_sequence(str(images), n_frames=n_frames, seed=seed)
        return images

    def session(self, name="images", tracked=False, storage=True):
        session = Session()
        if storage:
            directory = self.root / "recovery"
            directory.mkdir(exist_ok=True)
            session.storage_dir = lambda: str(directory)
        session.open_directory(self.folder(name))
        session.set_roi_rectangle(60, 60, 220, 170)
        session.detect_corners(maxCorners=20)
        if tracked:
            session.track()
        return session

    def recovery_copies(self):
        directory = self.root / "recovery"
        return [n for n in os.listdir(directory) if n.endswith(".ecmproj")] if directory.exists() else []


class PluginWorkIsUnsavedWork(TemporaryCase):
    """CR-1: plugin project state is part of the document's unsaved work."""

    def test_saving_trackers_keeps_plugin_state_unsaved_and_recoverable(self):
        s = self.session(tracked=True)
        zones = s.plugin("affine_zones")
        zones.add_all_points_zone()
        s.save_trackers(self.root / "trackers.npz")  # a tracker file cannot hold the zones
        self.assertTrue(s.has_unsaved_changes)
        s.checkpoint()
        self.assertTrue(self.recovery_copies(), "the recovery copy holding the zones was deleted")
        s.load_trackers(self.root / "trackers.npz")  # same range: the zones stay
        self.assertEqual(len(zones.zones), 1)
        self.assertTrue(s.has_unsaved_changes)

    def test_saving_trackers_without_plugin_state_still_marks_saved(self):
        s = self.session(tracked=True)
        s.save_trackers(self.root / "trackers.npz")
        self.assertFalse(s.has_unsaved_changes)

    def test_plugin_state_before_any_seed_is_unsaved_work(self):
        s = Session()
        directory = self.root / "recovery"
        directory.mkdir()
        s.storage_dir = lambda: str(directory)
        s.open_analysis(self.folder())
        s.plugin("affine_zones").add_zone([(50, 50), (200, 50), (200, 150)])
        self.assertTrue(s.has_unsaved_changes)
        self.assertTrue(s.analyses[s.active_analysis].unsaved)
        s.checkpoint()
        self.assertTrue(self.recovery_copies())


class OneProjectFilePerAnalysis(TemporaryCase):
    """CR-2: two open analyses are never bound to the same project file."""

    def two_analyses(self):
        s = Session()
        s.open_analysis(self.folder("exp_B", seed=2))
        s.set_roi_rectangle(60, 50, 240, 180)
        s.detect_corners(maxCorners=20)
        s.track()
        project_b = s.save_project(self.root / "exp_B" / "exp_B.ecmproj")
        s.open_analysis(self.folder("exp_A", n_frames=5, seed=1))
        s.set_roi_rectangle(60, 50, 240, 180)
        s.detect_corners(maxCorners=50)
        return s, project_b

    def test_save_as_onto_another_analysis_project_is_refused(self):
        from app.core import project_io
        from app.scripting.session import SessionError

        s, project_b = self.two_analyses()
        before = project_io.read_manifest(project_b)
        with self.assertRaises(SessionError):
            s.save_project(project_b)  # GUI Save As onto B's project (the OS already asked "replace?")
        self.assertEqual(project_io.read_manifest(project_b), before, "B's project was overwritten")
        self.assertIsNone(s.project_path)
        labels = {info.label: info.project_path for info in s.analyses}
        self.assertEqual(labels["exp_B"], project_b)
        self.assertIsNone(labels["exp_A"])
        with self.assertRaises(SessionError):
            s.save_analysis(None, project_b)  # the active analysis, saved by path
        s.switch_analysis(str(self.root / "exp_B"))
        self.assertEqual(s.n_images, 4)  # B still holds its own images
        a_project = s.default_project_path(str(self.root / "exp_A"))
        with self.assertRaises(SessionError):  # a parked analysis cannot take B's file either
            s.save_analysis(str(self.root / "exp_A"), project_b)
        self.assertNotEqual(a_project, project_b)

    def test_opening_a_project_that_is_already_open_is_refused(self):
        from app.scripting.session import SessionError

        s, project_b = self.two_analyses()
        for new_analysis in (False, True):
            with self.assertRaises(SessionError):
                s.open_project(project_b, new_analysis=new_analysis)
        self.assertEqual(sorted(i.label for i in s.analyses), ["exp_A", "exp_B"])
        self.assertEqual(s.n_images, 5)  # A, unchanged
        paths = [i.project_path for i in s.analyses if i.project_path]
        self.assertEqual(paths, [project_b])
        s.open_analysis(project_b)  # the documented way: switches to the open analysis
        self.assertEqual(s.n_images, 4)


_APP = None


def _app():
    """The headless QApplication, kept referenced (an unreferenced one is garbage collected)."""
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    return _APP


class GuiCase(TemporaryCase):
    def window(self, name="images"):
        from app.gui.main_window import MainWindow
        from tests.windows import close_discarding

        app = _app()
        window = MainWindow()
        self.addCleanup(close_discarding, window)
        window.resize(1000, 700)
        window.show()
        app.processEvents()
        window.session.open_directory(self.folder(name), new_analysis=True)
        app.processEvents()
        return window


class CanvasDoubleClick(GuiCase):
    """CR-3: one double-click applies the active point tool once."""

    def double_click(self, window, x, y):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        canvas = window.canvas
        canvas.repaint()
        position = canvas.mapTo(window, canvas.image_to_screen(x, y).toPoint())
        # Through the platform layer, so Qt synthesizes the double-click as for a real mouse.
        QTest.mouseDClick(window.windowHandle(), Qt.MouseButton.LeftButton,
                          Qt.KeyboardModifier.NoModifier, position)
        _app().processEvents()

    def test_add_and_delete_tools_act_once_per_double_click(self):
        window = self.window()
        s = window.session
        s.set_roi_rectangle(100, 80, 140, 120)
        s.detect_grid(spacing_x=3, spacing_y=3)
        _app().processEvents()
        window.add_points_action.setChecked(True)
        before = s.n_seeds
        self.double_click(window, 200.0, 60.0)
        self.assertEqual(s.n_seeds, before + 1, "one double-click added duplicate seeds")
        window.delete_points_action.setChecked(True)
        target = s.seeds[len(s.seeds) // 2]
        before = s.n_seeds
        self.double_click(window, float(target[0]), float(target[1]))
        self.assertEqual(s.n_seeds, before - 1, "one double-click deleted a neighbouring seed too")


if __name__ == "__main__":
    unittest.main()
