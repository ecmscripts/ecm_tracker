"""Project files, unsaved-work protection, recent files, drag-and-drop and crash recovery."""
import ast
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.core import project_io, settings
from app.core.image_pair import AlignedImagePairSequence
from app.core.pair_transform import PairAlignment
from app.scripting import Session
from app.scripting.session import SessionError
from tests.synthetic import make_sequence
from tests.windows import close_discarding

Yes, No = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
Save, Discard, Cancel = (QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard,
                         QMessageBox.StandardButton.Cancel)


class _TempDirs(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-projects-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)
        self.images = self.root / "images"
        make_sequence(str(self.images), n_frames=8)

    def tracked_session(self) -> Session:
        session = Session()
        session.open_directory(self.images)
        session.set_frame_range(1, 6)
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=40)
        session.track()
        session.cleanup(fb_mean=0.05)
        return session


class ProjectFiles(_TempDirs):
    def test_round_trip_restores_everything(self):
        a = self.tracked_session()
        a.set_current_frame(4)
        path = a.save_project(self.root / "work" / "experiment")
        self.assertTrue(path.endswith(project_io.SUFFIX) and os.path.isfile(path))
        self.assertEqual(a.project_path, path)
        self.assertFalse(a.has_unsaved_changes)

        b = Session()
        self.assertEqual(b.open_project(path), 8)
        self.assertEqual((b.reference_index, b.last_index, b.current_index), (1, 6, 4))
        self.assertEqual(b.roi_corners, a.roi_corners)
        np.testing.assert_array_equal(b.seeds, a.seeds)
        np.testing.assert_array_equal(b.state.result.coords_fw, a.state.result.coords_fw)
        np.testing.assert_array_equal(b.active_mask, a.active_mask)
        self.assertEqual(b.state.tracking_method, a.state.tracking_method)
        self.assertEqual(b.project_path, path)
        self.assertFalse(b.has_unsaved_changes)

    def test_paths_are_relative_and_portable(self):
        path = self.tracked_session().save_project(self.root / "work" / "p.ecmproj")
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read(project_io.MANIFEST))
        images = manifest["sequence"]["images"]
        self.assertEqual(images["relative"][0], "../images/img_0.png")
        self.assertTrue(all("\\" not in p for p in images["relative"] + images["absolute"]))

        # Moved with its images: the relative paths are used.
        moved = self.root / "moved"
        shutil.copytree(self.images, moved / "images")
        os.makedirs(moved / "work")
        shutil.copy(path, moved / "work" / "p.ecmproj")
        shutil.rmtree(self.images)
        session = Session()
        session.open_project(moved / "work" / "p.ecmproj")
        self.assertTrue(session.frame_paths[0].startswith(str(moved)))
        self.assertEqual(session.source_dir, os.path.normpath(str(moved / "images")))

    def test_moved_without_images_falls_back_to_absolute_paths(self):
        path = self.tracked_session().save_project(self.root / "work" / "p.ecmproj")
        elsewhere = self.root / "elsewhere" / "deeper"
        os.makedirs(elsewhere)
        copy = shutil.copy(path, elsewhere / "p.ecmproj")
        session = Session()
        session.open_project(copy)
        self.assertEqual(Path(session.frame_paths[0]), self.images / "img_0.png")

    def test_a_copy_beside_other_images_of_the_same_names_opens_its_own(self):
        path = self.tracked_session().save_project(self.root / "work" / "p.ecmproj")
        decoy = self.root / "decoy"
        make_sequence(str(decoy / "images"), n_frames=8, seed=7)  # img_0.png ... different pixels
        os.makedirs(decoy / "work")
        copy = shutil.copy(path, decoy / "work" / "p.ecmproj")
        session = Session()
        session.open_project(copy)  # ../images exists there, but the fingerprint picks the originals
        self.assertEqual(Path(session.frame_paths[0]), self.images / "img_0.png")

    def test_missing_or_changed_images_leave_the_session_untouched(self):
        path = self.tracked_session().save_project(self.root / "p.ecmproj")
        other = self.root / "other"
        make_sequence(str(other), n_frames=3)
        session = Session()
        session.open_directory(other)
        before = session.revision

        frame = self.images / "img_2.png"
        image = cv2.imread(str(frame))
        image[0, 0] = (1, 2, 3)
        cv2.imwrite(str(frame), image)
        with self.assertRaisesRegex(SessionError, "changed since it was saved"):
            session.open_project(path)
        os.remove(frame)
        with self.assertRaisesRegex(ValueError, "were not found"):
            session.open_project(path)
        self.assertEqual(session.revision, before)
        self.assertEqual(session.n_images, 3)

    def test_project_without_seeds_keeps_range_roi_and_parameters(self):
        session = Session()
        session.open_directory(self.images)
        session.set_frame_range(2, 5)
        session.set_roi_rectangle(10, 10, 100, 80)
        session.set_corner_params(maxCorners=77)
        path = session.save_project(self.root / "setup.ecmproj")
        with zipfile.ZipFile(path) as archive:
            self.assertNotIn(project_io.TRACKERS, archive.namelist())
        restored = Session()
        restored.open_project(path)
        self.assertEqual((restored.reference_index, restored.last_index), (2, 5))
        self.assertEqual(restored.roi_corners, session.roi_corners)
        self.assertEqual(restored.corner_params["maxCorners"], 77)
        self.assertIsNone(restored.seeds)

    def test_image_pair_project(self):
        paths = [str(self.images / "img_0.png"), str(self.images / "img_3.png")]
        session = Session()
        session.open_image_pair(*paths, translation=(-2, 1))
        session.set_roi_rectangle(20, 20, 200, 150)
        path = session.save_project(self.root / "pair.ecmproj")
        restored = Session()
        restored.open_project(path)
        self.assertIsInstance(restored.state.sequence, AlignedImagePairSequence)
        self.assertEqual(restored.state.sequence.alignment, PairAlignment(translation=(-2, 1)))
        self.assertEqual(restored.state.sequence.fingerprint, session.state.sequence.fingerprint)

    def test_rejects_foreign_corrupt_and_future_files(self):
        not_zip = self.root / "x.ecmproj"
        not_zip.write_text("hello")
        with self.assertRaisesRegex(ValueError, "Could not read the project"):
            project_io.read_project(not_zip)
        path = self.tracked_session().save_project(self.root / "p.ecmproj")
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read(project_io.MANIFEST))
        future = self.root / "future.ecmproj"
        with zipfile.ZipFile(future, "w") as archive:
            archive.writestr(project_io.MANIFEST, json.dumps(dict(manifest, version=99)))
        with self.assertRaisesRegex(ValueError, "newer version"):
            project_io.read_project(future)
        broken = self.root / "broken.ecmproj"
        with zipfile.ZipFile(broken, "w") as archive:
            archive.writestr(project_io.MANIFEST, json.dumps(dict(manifest, frames={"total": 8})))
        with self.assertRaisesRegex(ValueError, "frame range"):
            project_io.read_project(broken)

    def test_unsaved_changes_follow_saves_and_loads(self):
        session = Session()
        session.open_directory(self.images)
        session.set_roi_rectangle(60, 50, 240, 180)
        self.assertFalse(session.has_unsaved_changes)  # an ROI alone is not worth asking about
        session.detect_corners(maxCorners=20)
        self.assertTrue(session.has_unsaved_changes)
        trackers = session.save_trackers(self.root / "t.npz")
        self.assertFalse(session.has_unsaved_changes)  # untitled: a tracker file saves the work
        session.track()
        self.assertTrue(session.has_unsaved_changes)
        session.save_project(self.root / "p.ecmproj")
        session.remove_points([0])
        self.assertTrue(session.has_unsaved_changes)
        session.save_trackers(self.root / "t2.npz")
        self.assertTrue(session.has_unsaved_changes)  # with a project open, only it saves the work
        session.load_trackers(trackers)
        self.assertTrue(session.has_unsaved_changes)

        copy = session.save_project_copy(self.root / "copy.ecmproj")
        self.assertTrue(session.has_unsaved_changes)
        self.assertEqual(session.project_path, os.path.abspath(self.root / "p.ecmproj"))
        restored = Session()
        restored.open_project(copy, as_new=True)
        self.assertIsNone(restored.project_path)
        self.assertTrue(restored.has_unsaved_changes)

    def test_project_commands_are_recorded(self):
        session = self.tracked_session()
        recorder = session.start_recording()
        path = session.save_project(str(self.root / "rec.ecmproj"))
        session.open_project(path)
        session.save_project_copy(self.root / "copy.ecmproj")  # not a command
        calls = [node for node in ast.walk(ast.parse(recorder.script())) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.value.id == "session"]
        recorded = [(c.func.attr, [ast.literal_eval(a) for a in c.args]) for c in calls
                    if c.func.attr != "get_session"]
        self.assertEqual(recorded, [("save_project", [str(self.root / "rec.ecmproj")]),
                                    ("open_project", [path])])


class WindowProjects(_TempDirs):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from app.gui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(close_discarding, window)
        return window

    def tracked_window(self):
        window = self.window()
        session = window.session
        session.open_directory(self.images)
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=30)
        session.track()
        return window

    def test_title_marks_unsaved_work_and_save_clears_it(self):
        window = self.tracked_window()
        self.assertTrue(window.isWindowModified())
        self.assertIn("[*]", window.windowTitle())
        with patch.object(QFileDialog, "getSaveFileName") as ask:
            self.assertTrue(window._save_project())  # untitled: saved next to its images
        ask.assert_not_called()
        target = self.images / "images.ecmproj"
        self.assertTrue(target.is_file())
        self.assertEqual(window.state.project_path, str(target))
        self.assertFalse(window.isWindowModified())
        self.assertIn("images.ecmproj", window.windowTitle())
        window.session.cleanup(fb_mean=0.001)
        self.assertTrue(window.isWindowModified())
        with patch.object(QFileDialog, "getSaveFileName") as ask:
            self.assertTrue(window._save_project())  # titled: saves in place
        ask.assert_not_called()
        self.assertFalse(window.isWindowModified())

    def test_untitled_save_falls_back_to_save_as_when_the_folder_refuses(self):
        window = self.tracked_window()
        real, calls = window.session.save_project, []

        def save(path):
            calls.append(path)
            if len(calls) == 1:
                raise PermissionError("read-only folder")
            return real(path)

        target = str(self.root / "elsewhere.ecmproj")
        with patch.object(window.session, "save_project", side_effect=save), \
                patch.object(QMessageBox, "critical") as report, \
                patch.object(QFileDialog, "getSaveFileName", return_value=(target, "")):
            self.assertTrue(window._save_project())
        self.assertTrue(report.called)
        self.assertEqual(calls, [str(self.images / "images.ecmproj"), target])
        self.assertEqual(window.state.project_path, target)

    def test_saving_during_an_roi_redefinition_keeps_the_real_roi(self):
        window = self.window()
        window.session.open_directory(self.images)
        window.session.set_roi_rectangle(60, 50, 240, 180)
        window.session.detect_corners(maxCorners=20)  # seeds, no result: redefining asks nothing
        roi = window.session.roi_corners
        window._begin_roi_definition("rectangle")  # the half-drawn ROI replaces the real one
        self.assertTrue(window.define_roi_action.isChecked())
        self.assertFalse(window._can_autosave())
        target = str(self.images / "images.ecmproj")
        self.assertTrue(window._save_project())
        self.assertFalse(window.define_roi_action.isChecked())
        self.assertEqual(window.session.roi_corners, roi)
        reopened = Session()
        reopened.open_project(target)
        self.assertEqual(reopened.roi_corners, roi)

    def test_plugin_loads_ask_about_unsaved_work(self):
        from app.plugins.api import PluginContext
        window = self.tracked_window()
        other = sorted(str(p) for p in self.images.glob("*.png"))[:3]
        with patch.object(QMessageBox, "question", return_value=Cancel):
            self.assertFalse(window.load_sequence_from_paths(other, str(self.images)))
            self.assertFalse(PluginContext(window, "probe").confirm_unsaved())
        self.assertEqual(window.state.total_images, 8)
        with patch.object(QMessageBox, "question", return_value=Discard):
            self.assertTrue(window.load_sequence_from_paths(other, str(self.images)))
        self.assertEqual(window.state.total_images, 3)
        self.assertTrue(PluginContext(window, "probe").confirm_unsaved())  # nothing to lose now

    def test_close_asks_and_cancel_keeps_the_window(self):
        window = self.tracked_window()
        window.show()
        with patch.object(QMessageBox, "question", return_value=Cancel) as ask:
            self.assertFalse(window.close())
        self.assertTrue(ask.called and window.isVisible())
        with patch.object(QMessageBox, "question", return_value=Save):
            self.assertTrue(window.close())
        self.assertTrue((self.images / "images.ecmproj").is_file())  # saved next to its images

    def test_opening_other_images_keeps_the_current_analysis(self):
        window = self.tracked_window()
        other = self.root / "other"
        make_sequence(str(other), n_frames=3)
        with patch.object(QMessageBox, "question") as ask, \
                patch.object(QFileDialog, "getExistingDirectory", return_value=str(other)):
            window._open_directory()
        ask.assert_not_called()  # nothing is replaced, so there is nothing to ask about
        self.assertEqual(window.state.total_images, 3)
        self.assertFalse(window.session.has_unsaved_changes)
        first, second = window.session.analyses
        self.assertEqual((first.label, second.label), ("images", "other"))
        self.assertTrue(first.unsaved and first.n_points == 30 and second.active)
        self.assertTrue(window._switch_analysis(0))
        self.assertEqual(window.state.total_images, 8)
        self.assertTrue(window.session.has_result and window.session.has_unsaved_changes)

    def test_recent_files_menu(self):
        window = self.window()
        window._open_directory_path(str(self.images))
        target = str(self.root / "recent.ecmproj")
        with patch.object(QFileDialog, "getSaveFileName", return_value=(target, "")):
            window._save_project_as()
        window._rebuild_recent_menu()
        texts = [a.text() for a in window._recent_menu.actions() if a.text()]
        self.assertEqual(texts[:2], ["&1  recent.ecmproj", "&2  Folder: images"])
        self.assertEqual(texts[-1], "Clear Recent")

        window._open_recent("project", target)  # reopening works from the menu
        self.assertEqual(window.state.project_path, os.path.abspath(target))
        missing = str(self.root / "gone")
        window._remember_recent("folder", missing)
        with patch.object(QMessageBox, "warning") as warn:
            window._open_recent("folder", missing)
        self.assertTrue(warn.called)
        self.assertNotIn(missing, [e["path"] for e in window._recent()])
        window._clear_recent()
        self.assertEqual(window._recent(), [])

    def test_drop_targets(self):
        from app.gui.main_window import classify_drop
        project = self.tracked_session().save_project(self.root / "d.ecmproj")
        trackers = self.root / "t.npz"
        images = sorted(str(p) for p in self.images.glob("*.png"))
        text = self.root / "notes.txt"
        text.write_text("x")
        self.assertEqual(classify_drop([str(self.images)]), ("folder", str(self.images)))
        self.assertEqual(classify_drop([project]), ("project", project))
        self.assertEqual(classify_drop([str(trackers)]), ("trackers", str(trackers)))
        self.assertEqual(classify_drop(images[:3])[0], "files")
        self.assertIsNone(classify_drop([images[0], str(text)]))
        self.assertIsNone(classify_drop([images[0], str(self.images)]))
        self.assertEqual(classify_drop([str(self.images), project]),
                         ("analyses", [str(self.images), project]))

        window = self.window()
        window._open_path("project", project)
        self.assertEqual(window.state.project_path, project)
        window._open_path("files", images[:3])
        self.assertEqual(window.state.total_images, 3)


class Recovery(_TempDirs):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from app.gui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(close_discarding, window)
        return window

    @staticmethod
    def copies(window):
        """The project copies in the window's recovery folder."""
        return sorted(Path(window.autosave.directory).glob("*" + project_io.SUFFIX))

    def test_autosave_writes_only_unsaved_work_and_cleans_up(self):
        from app.gui import autosave
        window = self.window()
        window.session.open_directory(self.images)
        window.autosave.tick()
        self.assertEqual(self.copies(window), [])  # nothing worth protecting
        window.session.set_roi_rectangle(60, 50, 240, 180)
        window.session.detect_corners(maxCorners=20)
        window.autosave.tick()
        [copy] = self.copies(window)
        self.assertTrue(project_io.read_manifest(copy)["unsaved"])
        self.assertEqual(autosave.find_orphans(), [])  # locked by this running window
        with patch.object(window.session, "_write_project") as write:
            window.autosave.tick()  # unchanged since the last copy
        write.assert_not_called()
        window._save_project()
        self.assertEqual(self.copies(window), [])  # saved: the copy is gone

    def test_autosave_waits_while_busy_and_reports_errors(self):
        window = self.window()
        window.session.open_directory(self.images)
        window.session.add_seeds([(50, 50), (100, 80)])
        with patch.object(type(window.session), "busy", new=True):
            window.autosave.tick()
        self.assertFalse(os.path.exists(window.autosave.directory))
        messages = []
        window.autosave.failed.connect(messages.append)
        with patch.object(window.session, "_write_project", side_effect=OSError("disk full")):
            window.autosave.tick()
            window.autosave.tick()
        self.assertEqual(messages, ["Autosave failed: disk full"])  # reported once

    def test_crashed_instance_work_is_offered_and_restored(self):
        from app.gui import autosave
        other = self.root / "other"
        make_sequence(str(other), n_frames=3)
        crashed = self.window()
        crashed.session.open_directory(self.images)
        crashed.session.add_seeds([(50, 50), (100, 80), (150, 60)])
        crashed.session.open_analysis(other)  # the first analysis waits on disk, unsaved
        crashed.session.add_seeds([(20, 20)])
        crashed.autosave.tick()
        folder = crashed.autosave.directory
        crashed.autosave._lock.unlock()  # what a crash leaves: the folder, but no live lock
        crashed.autosave._lock = None
        [orphan] = autosave.find_orphans()
        self.assertEqual(len(orphan.files), 2)

        fresh = self.window()
        with patch.object(fresh, "_ask_recovery", return_value="later") as ask:
            fresh.offer_recovery()
        self.assertTrue(ask.called and os.path.isdir(folder))
        with patch.object(fresh, "_ask_recovery", return_value="restore"):
            fresh.offer_recovery()
        self.assertFalse(os.path.exists(folder))  # copied into the fresh window's own folder
        self.assertEqual(len(self.copies(fresh)), 2)
        infos = {info.label: info for info in fresh.session.analyses}
        self.assertEqual(set(infos), {"images", "other"})
        self.assertTrue(all(info.recovered and info.unsaved for info in infos.values()))
        self.assertEqual((infos["images"].n_seeds, infos["other"].n_seeds), (3, 1))
        self.assertIsNotNone(fresh.session.active_analysis)
        self.assertIsNone(fresh.state.project_path)
        self.assertTrue(fresh.session.has_unsaved_changes)  # restored work still needs a save
        self.assertTrue(fresh._save_all())
        self.assertTrue((self.images / "images.ecmproj").is_file())
        self.assertTrue((other / "other.ecmproj").is_file())
        self.assertEqual(self.copies(fresh), [])
        self.assertFalse(any(info.unsaved or info.recovered for info in fresh.session.analyses))

    def test_discarding_or_unreadable_orphans_removes_them(self):
        from app.gui import autosave
        directory = autosave.recovery_dir()
        os.makedirs(directory)
        junk = os.path.join(directory, "autosave-junk.ecmproj")  # the earlier one-file layout
        Path(junk).write_text("not a project")
        window = self.window()
        with patch.object(window, "_ask_recovery") as ask:
            window.offer_recovery()
        ask.assert_not_called()
        self.assertFalse(os.path.exists(junk))

        session = Session()
        session.open_directory(self.images)
        session.add_seeds([(50, 50)])
        legacy = session.save_project_copy(os.path.join(directory, "autosave-x.ecmproj"))
        folder = os.path.join(directory, "0123abcd")
        session.save_project_copy(os.path.join(folder, "a.ecmproj"))
        with patch.object(window, "_ask_recovery", return_value="discard") as ask:
            window.offer_recovery()
        self.assertIn("images", ask.call_args.args[0])
        self.assertFalse(os.path.exists(legacy) or os.path.exists(folder))

    def test_saved_work_is_not_offered(self):
        from app.gui import autosave
        session = Session()
        session.open_directory(self.images)
        session.add_seeds([(50, 50)])
        session.save_project(self.root / "p.ecmproj")
        folder = os.path.join(autosave.recovery_dir(), "feed")
        session.save_project_copy(os.path.join(folder, "a.ecmproj"))  # "unsaved": false
        window = self.window()
        with patch.object(window, "_ask_recovery") as ask:
            window.offer_recovery()
        ask.assert_not_called()
        self.assertFalse(os.path.exists(folder))

    def test_normal_close_removes_the_recovery_folder(self):
        window = self.window()
        window.session.open_directory(self.images)
        window.session.add_seeds([(50, 50)])
        window.autosave.tick()
        folder = window.autosave.directory
        self.assertTrue(os.path.isdir(folder))
        close_discarding(window)
        self.assertFalse(os.path.exists(folder) or os.path.exists(folder + ".lock"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
