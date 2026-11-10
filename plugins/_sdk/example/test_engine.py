"""Run: python -m unittest discover -s plugins/_sdk/example -p test_*.py

Headless, Qt-free tests — the three kinds every plugin should have:
1. the pure calculation on a tiny fixture,
2. the engine's commands on a real (synthetic) session,
3. record → replay: a recorded macro reproduces the result.
"""
import os
import tempfile
import unittest

from app.plugins import SessionError
from app.plugins.testing import (
    FakeContext,
    attach_engine,
    make_sequence,
    replay,
    sample_tracks,
    synthetic_session,
)
from engine import StrainSummaryEngine, mean_major_strain

PLUGIN_ID = "strain_summary"


class CalculationTest(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(mean_major_strain(FakeContext().tracks()))

    def test_strain(self):
        self.assertAlmostEqual(mean_major_strain(sample_tracks()), (0 + .2 + .3) / 3)


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.session = synthetic_session(n_frames=5)
        self.engine = attach_engine(StrainSummaryEngine, self.session, PLUGIN_ID)

    def test_commands_and_events(self):
        events = []
        self.engine.add_listener(events.append)
        value = self.engine.remember("first")
        self.assertEqual(self.engine.snapshots, (("first", value),))
        self.assertEqual(events, [frozenset({StrainSummaryEngine.SNAPSHOTS})])
        path = self.engine.export_csv(os.path.join(tempfile.mkdtemp(), "summary.csv"))
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(handle.read().splitlines()[0], "label,mean_major_strain")

    def test_errors_and_host_changes(self):
        untracked = attach_engine(StrainSummaryEngine, synthetic_session(n_frames=3, track=False), PLUGIN_ID)
        with self.assertRaises(SessionError):
            untracked.remember("too early")
        with self.assertRaises(SessionError):
            self.engine.export_csv("nothing-to-export.csv")
        self.engine.remember("first")
        folder = tempfile.mkdtemp()
        make_sequence(folder, n_frames=3)
        self.session.open_directory(folder)  # another sequence: the snapshots are dropped
        self.assertEqual(self.engine.snapshots, ())

    def test_saved_with_the_project(self):
        self.engine.remember("first")
        path = self.session.save_project(os.path.join(tempfile.mkdtemp(), "p.ecmproj"))
        restored = attach_engine(StrainSummaryEngine, plugin_id=PLUGIN_ID)  # a new headless session
        restored.ctx.session.open_project(path)  # the engine takes its saved state back
        self.assertEqual(restored.snapshots, self.engine.snapshots)
        self.assertFalse(restored.ctx.session.has_unsaved_changes)

    def test_recorded_macro_replays(self):
        self.session.start_recording()
        self.engine.remember("first")
        script = self.session.stop_recording().script()
        self.assertIn(f"session.plugin({PLUGIN_ID!r}).remember('first')", script)
        fresh = synthetic_session(n_frames=5)  # same synthetic data -> same tracking
        replayed = attach_engine(StrainSummaryEngine, fresh, PLUGIN_ID)
        replay(script, fresh)
        self.assertEqual(replayed.snapshots, self.engine.snapshots)


if __name__ == "__main__":
    unittest.main()
