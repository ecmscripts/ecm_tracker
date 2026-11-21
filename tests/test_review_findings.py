"""Regressions for the 21 Nov 2026 whole-codebase review: tracker files keep the intensity
normalization, plugin windows are locked during a command, stale histogram scans are dropped,
meta project references are stable, no close mid-command, zip member drives, DIC memory."""
import os
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import PropertyMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from app.core import meta_project, project_io
from app.scripting import Session
from tests.synthetic import make_sequence
from tests.test_normalization import REGION, _flicker_dir, _without_normalization
from tests.test_workspace import _Experiments
from tests.windows import close_discarding

_APP = None


def _app():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    return _APP


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-review-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)


# ------------------------------------------------------- 1: tracker files keep the normalization
class TrackerFileNormalization(TemporaryCase):
    def tracked(self):
        s = Session()
        s.open_directory(_flicker_dir())
        s.set_roi_rectangle(60, 50, 240, 180)
        s.detect_corners(maxCorners=40)
        s.set_normalization(REGION, "percentile", strength=0.75, low=2.0, high=98.0)
        s.track()
        return s

    def test_save_and_load_trackers_keep_it(self):
        s = self.tracked()
        path = s.save_trackers(self.root / "t.npz")
        self.assertFalse(s.has_unsaved_changes)  # the file holds everything, normalization too
        reopened = Session()
        reopened.open_directory(s.state.source_dir)
        reopened.load_trackers(path)
        self.assertEqual(reopened.normalization, s.normalization)
        self.assertEqual(reopened.state.tracked_normalization, s.state.normalization)
        self.assertFalse(reopened.normalization_stale)
        self.assertFalse(reopened.has_unsaved_changes)
        # Changing it afterwards makes the result stale, as with a project.
        reopened.set_normalization(REGION, "gain")
        self.assertTrue(reopened.normalization_stale)

    def test_a_result_tracked_without_it_is_stale_after_loading(self):
        s = Session()
        s.open_directory(_flicker_dir())
        s.set_roi_rectangle(60, 50, 240, 180)
        s.detect_corners(maxCorners=40)
        s.track()
        s.set_normalization(REGION)
        path = s.save_trackers(self.root / "t.npz")
        reopened = Session()
        reopened.open_directory(s.state.source_dir)
        reopened.load_trackers(path)
        self.assertEqual(reopened.normalization, s.normalization)
        self.assertIsNone(reopened.state.tracked_normalization)
        self.assertTrue(reopened.normalization_stale)

    def test_older_files_never_hide_a_current_normalization(self):
        s = self.tracked()
        old = _without_normalization(s.save_trackers(self.root / "t.npz"))
        reopened = Session()
        reopened.open_directory(s.state.source_dir)
        reopened.set_normalization(REGION)
        reopened.load_trackers(old)
        self.assertEqual(reopened.normalization["method"], "linear")  # kept, the file says nothing
        self.assertEqual(reopened.state.tracked_normalization, "unknown")
        self.assertTrue(reopened.has_unsaved_changes)  # the file cannot hold it

    def test_projects_still_restore_their_own(self):
        s = self.tracked()
        path = s.save_project(self.root / "p.ecmproj")
        reopened = Session()
        reopened.open_project(path)
        self.assertEqual(reopened.normalization, s.normalization)
        self.assertFalse(reopened.normalization_stale)


# --------------------------------------------- 2 and 5: plugin windows and closing mid-command
class CommandsInTheGui(TemporaryCase):
    def window(self):
        _app()
        from app.gui.main_window import MainWindow

        w = MainWindow()
        self.addCleanup(close_discarding, w)
        w.show()
        make_sequence(str(self.root / "images"), n_frames=5)
        w.session.open_directory(self.root / "images")
        w.session.set_roi_rectangle(60, 50, 240, 180)
        w.session.detect_corners(maxCorners=30)
        return w

    def test_plugin_windows_are_locked_while_a_command_runs(self):
        w = self.window()
        w.plugin_manager.launch("affine_zones")
        zones = w.plugin_manager._records["affine_zones"].window
        self.assertIsNone(zones.parent())  # outside the progress dialog's window modality
        handler, seen = w.session.progress_handler, []

        @contextmanager
        def spy(label, total, delay_ms):
            with handler(label, total, delay_ms) as progress:
                def report(done, total_):
                    seen.append(zones.isEnabled())
                    return progress(done, total_)
                yield report

        w.session.progress_handler = spy
        w.session.track()
        self.assertTrue(seen)
        self.assertFalse(any(seen))
        self.assertTrue(zones.isEnabled())
        # A script locks them too, and the end of a command does not unlock them under it.
        w.set_scripts_running(True)
        with handler("x", 1, 0):
            pass
        self.assertFalse(zones.isEnabled())
        w.set_scripts_running(False)
        self.assertTrue(zones.isEnabled())

    def test_the_window_does_not_close_while_a_command_runs(self):
        w = self.window()
        with patch.object(type(w.session), "busy", new_callable=PropertyMock, return_value=True):
            self.assertFalse(w.close())
        self.assertTrue(w.isVisible())


# ------------------------------------------------------ 3: abandoned histogram scans are dropped
class HistogramScans(TemporaryCase):
    def test_results_of_a_stopped_scan_are_dropped(self):
        _app()
        from app.core.image_sequence import ImageSequence
        from app.gui.normalization_dialog import HistogramScan

        sequence = ImageSequence(make_sequence(str(self.root / "images"), n_frames=4))
        scan, accepted = HistogramScan(), []
        scan.frameDone.connect(lambda token, index, _: token == scan.token and accepted.append(index))
        scan.start(sequence, (10, 10, 50, 50), range(4))
        scan.wait()
        scan.stop()  # e.g. the region went back to one that is read already: no new scan
        _APP.processEvents()  # the abandoned scan's results arrive only now
        self.assertEqual(accepted, [])
        scan.start(sequence, (10, 10, 50, 50), range(4))
        scan.wait()
        _APP.processEvents()
        self.assertEqual(sorted(accepted), [0, 1, 2, 3])


# -------------------------------------------------------- 4: stable meta project references
class MetaProjectReferences(_Experiments):
    def two_projects(self):
        """Two projects of exp_1: ``older`` and ``newer`` (by modification time)."""
        folder = self.folders[0]
        paths = []
        for name in ("exp_1.ecmproj", "exp_1-2.ecmproj"):
            s = Session()
            s.open_directory(folder)
            self.track(s)
            paths.append(s.save_project(folder / name))
        stamp = os.path.getmtime(paths[1])
        os.utime(paths[0], (stamp - 100, stamp - 100))
        return paths

    def test_one_of_several_projects_is_listed_by_its_file(self):
        older, newer = self.two_projects()
        s = Session()
        s.open_project(older)
        meta = self.parent / "all.ecmmeta"
        s.save_meta_project(meta)
        self.assertEqual(meta_project.read_meta_project(meta).paths, (older,))
        s.save_project(older)  # now the newest of the folder
        self.assertEqual(project_io.find_project(self.folders[0]), older)
        self.assertFalse(s.meta_project_changed)  # same analyses, nothing was added or closed

    def test_both_projects_of_a_folder_open_again(self):
        older, newer = self.two_projects()
        s = Session()
        s.open_project(older)
        s.open_project(newer, new_analysis=True)
        meta = s.save_meta_project(self.parent / "all.ecmmeta")
        s.switch_analysis(older)
        s.save_project(older)  # becomes the newest; the list must still mean both
        fresh = Session()
        fresh.open_meta_project(meta)
        projects = sorted(os.path.normcase(info.project_path) for info in fresh.analyses)
        self.assertEqual(projects, sorted(os.path.normcase(p) for p in (older, newer)))

    def test_the_only_project_of_a_folder_is_listed_by_the_folder(self):
        s = Session()
        s.open_directory(self.folders[0])
        self.track(s)
        s.save_project(s.default_project_path())
        meta = s.save_meta_project(self.parent / "all.ecmmeta")
        self.assertEqual(meta_project.read_meta_project(meta).paths, (str(self.folders[0]),))


# --------------------------------------------------------------- 6: zip members with a drive
class ZipMembers(unittest.TestCase):
    def test_colons_are_refused_anywhere_in_a_member_path(self):
        from app.plugins.packages import PluginPackageError, _member_path

        for name in ("myplugin/D:evil.py", "myplugin/sub/C:x/y.py", "myplugin/x.py:stream",
                     "D:evil.py"):
            with self.assertRaises(PluginPackageError, msg=name):
                _member_path(zipfile.ZipInfo(name))
        self.assertEqual(_member_path(zipfile.ZipInfo("myplugin/__init__.py")), "myplugin/__init__.py")


# ------------------------------------------- 7: DIC keeps at most two whole frames per pass
class DicReferenceFrames(unittest.TestCase):
    def test_updated_references_do_not_keep_a_frame_each(self):
        from app.core.trackers import dic
        from app.core.trackers.base import AUTO

        root = tempfile.mkdtemp(prefix="ecm-dic-")
        dx, dy = 1.37, 0.61
        rng = np.random.default_rng(1)
        grays = [np.clip(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY) + rng.normal(0, 6, (240, 320)),
                         0, 255).astype(np.uint8)
                 for p in make_sequence(root, n_frames=14, dx=dx, dy=dy, seed=3)]
        ys, xs = np.mgrid[40:200:12, 40:280:12]
        start = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
        params = dic.DigitalImageCorrelation().validate({"reference": AUTO, "update_zncc": 0.98})
        step = dic._DicPass(params)
        pts, alive, kept_own = start, np.ones(len(start), bool), 0
        for t in range(1, len(grays)):
            pts, status, _ = step(grays[t - 1], grays[t], pts, alive)
            alive &= status == 1
            self.assertLessEqual(len(step._frames), 2)
            kept_own = max(kept_own, int((step.ref_frame == dic._OWN).sum()))
        self.assertGreater(kept_own, 0)  # points updated at different frames: subsets copied out
        truth = start + (len(grays) - 1) * np.array([dx, dy])
        error = np.linalg.norm(pts - truth, axis=1)[alive]
        self.assertGreater(alive.sum(), 0.8 * len(start))
        self.assertLess(float(np.median(error)), 0.2)


if __name__ == "__main__":
    unittest.main()
