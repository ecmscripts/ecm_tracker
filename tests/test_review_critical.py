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


if __name__ == "__main__":
    unittest.main()
