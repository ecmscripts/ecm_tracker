"""The workspace: several analyses (experiments) open in one session and one window."""
import ast
import gc
import os
import shutil
import tempfile
import time
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from app.core import folder_scan, project_io
from app.core.image_pair import AlignedImagePairSequence
from app.core.image_sequence import ImageSequence
from app.scripting import Session
from app.scripting.recorder import format_value
from app.scripting.runner import run_script
from app.scripting.session import SEQUENCE, WORKSPACE, OperationCancelled, SessionError
from tests.synthetic import make_sequence
from tests.windows import close_discarding

Save, Discard, Cancel = (QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard,
                         QMessageBox.StandardButton.Cancel)


class _Experiments(unittest.TestCase):
    """Three experiment folders (6, 5 and 4 frames) under ``self.parent``."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-workspace-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)
        self.parent = self.root / "experiments"
        self.folders = []
        for number, frames in enumerate((6, 5, 4), start=1):
            folder = self.parent / f"exp_{number}"
            make_sequence(str(folder), n_frames=frames, seed=number)
            self.folders.append(folder)

    @staticmethod
    def track(session, corners=30):
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=corners)
        session.track()

    @staticmethod
    def count_validations():
        """Patch that counts how often image sequences are decoded and fingerprinted."""
        return patch.object(ImageSequence, "validate_all", autospec=True,
                            side_effect=ImageSequence.validate_all)


class FolderHelpers(_Experiments):
    def test_find_project_prefers_the_newest_and_ignores_hidden_files(self):
        folder = self.folders[0]
        self.assertIsNone(project_io.find_project(folder))
        session = Session()
        session.open_directory(folder)
        old = session.save_project(folder / "a.ecmproj")
        new = session.save_project(folder / "b.ecmproj")
        stamp = time.time()
        os.utime(old, (stamp - 100, stamp - 100))
        os.utime(new, (stamp, stamp))
        shutil.copy(old, folder / ".hidden.ecmproj")
        self.assertEqual(project_io.find_project(folder), new)

    def test_free_project_path_never_names_an_existing_or_reserved_file(self):
        folder = self.folders[0]
        first = project_io.free_project_path(folder, "exp_1")
        self.assertEqual(first, str(folder / "exp_1.ecmproj"))
        Path(first).write_text("x")
        self.assertEqual(project_io.free_project_path(folder, "exp_1"), str(folder / "exp_1-2.ecmproj"))
        self.assertEqual(project_io.free_project_path(folder, "exp_1", [folder / "exp_1-2.ecmproj"]),
                         str(folder / "exp_1-3.ecmproj"))

    def test_scan_finds_image_folders_below_a_root(self):
        nested = self.parent / "batch" / "day 2" / "run_10"
        make_sequence(str(nested), n_frames=2)
        make_sequence(str(self.parent / ".hidden"), n_frames=2)
        make_sequence(str(self.parent / "a" / "b" / "c" / "too_deep"), n_frames=2)
        session = Session()
        session.open_directory(self.folders[1])
        session.save_project(self.folders[1] / "kept.ecmproj")
        found, truncated = folder_scan.scan(self.parent)
        self.assertFalse(truncated)
        self.assertEqual([os.path.relpath(f.path, self.parent) for f in found],
                         ["batch\\day 2\\run_10".replace("\\", os.sep), "exp_1", "exp_2", "exp_3"])
        self.assertEqual([f.n_images for f in found], [2, 6, 5, 4])
        self.assertEqual(found[2].project, str(self.folders[1] / "kept.ecmproj"))
        self.assertIsNone(folder_scan.describe(self.parent))  # no images of its own
        with patch.object(folder_scan, "MAX_FOLDERS", 2):
            self.assertEqual(len(folder_scan.scan(self.parent)[0]), 2)
            self.assertTrue(folder_scan.scan(self.parent)[1])

    def test_rebase_recomputes_relative_paths_and_drops_recovery_entries(self):
        session = Session()
        session.open_directory(self.folders[0])
        copy = session.save_project_copy(self.root / "elsewhere" / "copy.ecmproj")
        manifest = project_io.read_manifest(copy)
        self.assertIn("copy_of", manifest)
        rebased = project_io.rebase_manifest(manifest, str(self.folders[0]))
        self.assertNotIn("copy_of", rebased)
        self.assertNotIn("unsaved", rebased)
        self.assertEqual(rebased["sequence"]["images"]["relative"][0], "img_0.png")
        self.assertEqual(rebased["sequence"]["source_dir"]["relative"], ["."])
        self.assertEqual(manifest["sequence"]["images"]["relative"][0], "../experiments/exp_1/img_0.png")


class SessionWorkspace(_Experiments):
    def test_adding_folders_lists_them_without_decoding_anything(self):
        session = Session()
        with self.count_validations() as validate:
            indices = session.add_analyses(self.folders)
        validate.assert_not_called()
        self.assertEqual(indices, [0, 1, 2])
        self.assertIsNone(session.active_analysis)
        self.assertFalse(session.has_sequence)
        infos = session.analyses
        self.assertEqual([i.label for i in infos], ["exp_1", "exp_2", "exp_3"])
        self.assertEqual([i.n_frames for i in infos], [6, 5, 4])
        self.assertFalse(any(i.opened or i.active or i.unsaved for i in infos))
        self.assertEqual(session.add_analyses([self.folders[1], self.folders[0]]), [1, 0])  # no duplicates
        with self.assertRaisesRegex(SessionError, "No supported images"):
            session.add_analyses([self.folders[0], self.parent])
        self.assertEqual(len(session.analyses), 3)  # nothing of a refused call was added

    def test_switching_parks_and_restores_an_analysis_exactly(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        self.track(session)
        session.remove_points([0, 1])
        session.set_corner_params(maxCorners=77)
        session.set_current_frame(3)
        coords, mask = session.coords(), session.active_mask
        result = weakref.ref(session.result)
        frames = session.state.sequence

        with self.count_validations() as validate:
            session.switch_analysis(1)
        self.assertEqual(validate.call_count, 1)  # only the newly opened folder
        self.assertEqual(session.active_analysis, 1)
        gc.collect()
        self.assertIsNone(result())  # the parked result is on disk, not in memory
        self.assertEqual(frames._cache, {})  # and no decoded frames are kept
        parked = session.analyses[0]
        self.assertTrue(parked.opened and parked.unsaved and not parked.active)
        self.assertEqual((parked.n_points, parked.n_active), (30, 28))

        with self.count_validations() as validate:
            session.switch_analysis(0)
        validate.assert_not_called()  # its images were verified once; not decoded again
        np.testing.assert_array_equal(session.coords(), coords)
        np.testing.assert_array_equal(session.active_mask, mask)
        self.assertEqual(session.current_index, 3)
        self.assertEqual(session.corner_params["maxCorners"], 77)
        self.assertTrue(session.can_undo_cleanup and session.has_unsaved_changes)
        self.assertTrue(session.undo_cleanup())
        self.assertEqual(session.n_active, 30)

    def test_an_unchanged_analysis_is_not_written_again(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session)
        session.switch_analysis(1)
        session.switch_analysis(0)
        with patch.object(session, "_write_project", wraps=session._write_project) as write:
            session.switch_analysis(1)  # its copy on disk is still current
            write.assert_not_called()
            session.switch_analysis(0)
            session.remove_points([3])
            session.switch_analysis(1)
        self.assertEqual(write.call_count, 1)

    def test_a_saved_analysis_waits_in_its_own_project(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session)
        project = session.save_project(self.folders[0] / "mine.ecmproj")
        storage = Path(session._storage())
        session.switch_analysis(1)
        self.assertEqual(list(storage.glob("*.ecmproj")), [])  # no scratch copy needed
        session.switch_analysis(0)
        self.assertEqual(session.project_path, project)
        self.assertFalse(session.has_unsaved_changes)

    def test_a_project_changed_on_disk_while_parked_is_reloaded(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session)
        session.remove_points([0])
        project = session.save_project(self.folders[0] / "p.ecmproj")
        session.switch_analysis(1)
        other = Session()  # someone else saves the project with fewer points
        other.open_project(project)
        other.remove_points([5, 6, 7])
        other.save_project(project)
        session.switch_analysis(0)
        self.assertEqual(session.n_active, 26)
        self.assertFalse(session.can_undo_cleanup)  # the undo history was for the old file
        self.assertFalse(session.has_unsaved_changes)

    def test_images_changed_while_parked_are_checked_again(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(50, 50)])
        session.switch_analysis(1)
        frame = self.folders[0] / "img_2.png"
        image = cv2.imread(str(frame))
        image[0, 0] = (1, 2, 3)
        cv2.imwrite(str(frame), image)
        with self.assertRaisesRegex(SessionError, "changed since it was saved"):
            session.switch_analysis(0)
        self.assertEqual(session.active_analysis, 1)  # the active analysis is untouched
        self.assertIn("changed since it was saved", session.analyses[0].error)

    def test_a_failed_or_cancelled_open_changes_nothing(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        session.add_seeds([(50, 50)])
        revision = session.revision
        with self.assertRaises(OperationCancelled):
            session.switch_analysis(1, progress=lambda done, total: True)
        self.assertEqual((session.active_analysis, session.revision), (0, revision))
        self.assertIsNone(session.analyses[1].error)  # cancelling is not an error
        shutil.rmtree(self.folders[2])
        with self.assertRaises(OSError):
            session.switch_analysis(2)
        self.assertEqual((session.active_analysis, session.revision), (0, revision))
        self.assertTrue(session.analyses[2].error)  # listed with the reason
        with self.assertRaisesRegex(SessionError, "Not an image folder"):
            session.open_analysis(self.folders[2])
        self.assertEqual(len(session.analyses), 3)
        other = self.root / "other"
        make_sequence(str(other), n_frames=3)
        with self.assertRaises(OperationCancelled):
            session.open_analysis(other, progress=lambda done, total: True)
        self.assertEqual(len(session.analyses), 3)  # a failed open leaves nothing behind
        self.assertEqual(session.active_analysis, 0)

    def test_a_storage_failure_keeps_the_active_analysis(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(50, 50)])
        with patch.object(session, "_write_project", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                session.switch_analysis(1)
        self.assertEqual(session.active_analysis, 0)
        self.assertEqual(session.n_seeds, 1)
        self.assertFalse(session.analyses[1].opened)

    def test_a_folder_opens_with_the_project_kept_in_it(self):
        first = Session()
        first.open_directory(self.folders[0])
        self.track(first)
        first.set_frame_range(1, 5)
        first.set_roi_rectangle(60, 50, 240, 180)
        first.detect_grid(spacing_x=40, spacing_y=40)
        first.track()
        first.save_project(self.folders[0] / "analysis.ecmproj")

        session = Session()
        session.add_analyses(self.folders)
        info = session.analyses[0]
        self.assertEqual(info.project_path, str(self.folders[0] / "analysis.ecmproj"))
        self.assertEqual(info.n_points, first.n_points)  # read from the project's summary
        session.switch_analysis(0)
        np.testing.assert_array_equal(session.coords(), first.coords())
        self.assertEqual((session.reference_index, session.last_index), (1, 5))
        self.assertEqual(session.project_path, info.project_path)
        self.assertFalse(session.has_unsaved_changes)
        # Opening the same project file later finds the open analysis.
        self.assertEqual(session.open_analysis(info.project_path), 0)
        self.assertEqual(len(session.analyses), 3)

    def test_a_broken_project_can_be_bypassed(self):
        broken = self.folders[0] / "exp_1.ecmproj"
        broken.write_text("not a project")
        session = Session()
        with self.assertRaisesRegex(ValueError, "Could not read the project"):
            session.open_analysis(self.folders[0])
        self.assertEqual(session.analyses, [])  # the failed open left nothing behind
        session.open_analysis(self.folders[0], without_project=True)
        self.assertEqual(session.n_images, 6)
        self.assertIsNone(session.project_path)
        session.add_seeds([(10, 10)])
        self.assertEqual(session.default_project_path(), str(self.folders[0] / "exp_1-2.ecmproj"))
        session.save_all_projects()
        self.assertEqual(broken.read_text(), "not a project")  # never overwritten

    def test_save_all_saves_every_analysis_next_to_its_images(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        self.track(session)
        session.switch_analysis(1)
        session.add_seeds([(30, 30), (60, 60)])
        session.switch_analysis(2)  # opened, nothing worth saving
        with patch.object(session, "_install_analysis", wraps=session._install_analysis) as switch:
            written = session.save_all_projects()
        switch.assert_not_called()  # parked analyses are saved without switching to them
        self.assertEqual(written, [str(self.folders[0] / "exp_1.ecmproj"),
                                   str(self.folders[1] / "exp_2.ecmproj")])
        self.assertFalse(any(info.unsaved for info in session.analyses))
        self.assertEqual(list(self.folders[2].glob("*.ecmproj")), [])
        storage = Path(session._storage())
        self.assertEqual(list(storage.glob("*.ecmproj")), [])  # saved copies replace the scratch ones

        fresh = Session()
        fresh.open_project(written[0])
        self.assertEqual(fresh.n_points, 30)
        fresh.open_project(written[1])
        self.assertEqual(fresh.n_seeds, 2)
        session.switch_analysis(0)  # a saved parked analysis comes back from its project
        self.assertEqual(session.project_path, written[0])
        self.assertFalse(session.has_unsaved_changes)

    def test_save_all_reports_failures_and_saves_the_rest(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(30, 30)])
        session.switch_analysis(1)
        session.add_seeds([(40, 40)])
        real = project_io.write_project

        def refuse_first(path, *args, **kwargs):
            if "exp_1" in str(path):
                raise PermissionError("read-only")
            return real(path, *args, **kwargs)

        with patch.object(project_io, "write_project", side_effect=refuse_first):
            with self.assertRaisesRegex(SessionError, "exp_1: read-only"):
                session.save_all_projects()
        self.assertEqual([i.unsaved for i in session.analyses], [True, False])
        self.assertTrue((self.folders[1] / "exp_2.ecmproj").is_file())

    def test_save_a_parked_analysis_elsewhere(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session)
        session.switch_analysis(1)
        target = session.save_analysis(0, self.root / "archive" / "one")
        self.assertTrue(target.endswith(os.path.join("archive", "one.ecmproj")))
        self.assertEqual(session.analyses[0].project_path, target)
        reopened = Session()
        reopened.open_project(target)
        self.assertEqual(Path(reopened.frame_paths[0]), self.folders[0] / "img_0.png")
        [listed] = session.add_analyses([self.folders[2]])
        with self.assertRaisesRegex(SessionError, "has not been opened"):
            session.save_analysis(listed)

    def test_closing_analyses(self):
        session = Session()
        session.add_analyses(self.folders)
        for index in (0, 1):
            session.switch_analysis(index)
            session.add_seeds([(20 + index, 20)])
        storage = Path(session._storage())
        self.assertEqual(len(list(storage.glob("*.ecmproj"))), 1)  # analysis 0 waits on disk
        session.close_analysis(0)  # not active: just removed, with its data
        self.assertEqual(list(storage.glob("*.ecmproj")), [])
        self.assertEqual([i.label for i in session.analyses], ["exp_2", "exp_3"])
        self.assertEqual(session.active_analysis, 0)
        session.switch_analysis(1)
        session.switch_analysis(0)
        kinds = []
        session.add_listener(kinds.append)
        session.close_analysis()  # the active one: the nearest opened analysis takes over
        self.assertEqual(session.active_analysis, 0)
        self.assertEqual(session.analyses[0].label, "exp_3")
        self.assertIn(SEQUENCE, kinds[-1])
        session.close_analysis()
        self.assertFalse(session.has_sequence)
        self.assertEqual(session.analyses, [])
        self.assertIsNone(session.active_analysis)
        with self.assertRaisesRegex(SessionError, "No analysis"):
            session.close_analysis()

    def test_closing_the_active_one_skips_unopened_neighbours(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(1)
        session.close_analysis()
        self.assertFalse(session.has_sequence)  # the others were never opened: nothing decoded
        self.assertEqual([i.label for i in session.analyses], ["exp_1", "exp_3"])

    def test_open_commands_replace_the_active_analysis_or_add_one(self):
        session = Session()
        session.open_directory(self.folders[0])
        session.add_seeds([(10, 10)])
        session.open_directory(self.folders[1])  # replaces (scripts keep their old behaviour)
        self.assertEqual([i.label for i in session.analyses], ["exp_2"])
        files = sorted(str(p) for p in self.folders[2].glob("*.png"))[:3]
        session.open_files(files, new_analysis=True)
        self.assertEqual([i.label for i in session.analyses], ["exp_2", "exp_3"])
        self.assertEqual(session.n_images, 3)
        session.open_image_pair(files[0], files[2], new_analysis=True, translation=(1, 0))
        self.assertEqual(session.analyses[2].label, "img_0.png ↔ img_2.png")
        self.assertEqual(session.default_project_path(), str(self.folders[2] / "img_0-img_2.ecmproj"))
        session.set_roi_rectangle(20, 20, 200, 150)
        session.switch_analysis(0)
        session.switch_analysis(2)
        self.assertIsInstance(session.state.sequence, AlignedImagePairSequence)
        self.assertEqual(session.pair_alignment["translation"], (1, 0))
        self.assertEqual(len(session.roi_corners), 4)

    def test_a_session_given_a_loaded_state_lists_it(self):
        first = Session()
        first.open_directory(self.folders[0])
        session = Session(first.state)
        self.assertEqual([i.label for i in session.analyses], ["exp_1"])
        self.assertEqual(session.active_analysis, 0)

    def test_recovered_copies_open_with_their_unsaved_work(self):
        crashed = Session()
        crashed.open_directory(self.folders[0])
        crashed.add_seeds([(50, 50), (60, 60)])
        project = crashed.save_project(self.folders[0] / "exp_1.ecmproj")
        crashed.add_seeds([(70, 70)])
        copy = crashed.save_project_copy(self.root / "crash" / "copy.ecmproj")
        session = Session()
        [index] = session.recover_analyses([copy])
        os.remove(copy)  # the session keeps its own copy
        info = session.analyses[index]
        self.assertTrue(info.recovered and info.unsaved and not info.opened)
        self.assertEqual(info.n_seeds, 3)
        session.switch_analysis(index)
        self.assertEqual(session.n_seeds, 3)
        self.assertIsNone(session.project_path)
        self.assertTrue(session.has_unsaved_changes)
        # Saved next to the project it was a copy of, never over it.
        self.assertEqual(session.default_project_path(), str(self.folders[0] / "exp_1-2.ecmproj"))
        saved = session.save_analysis()
        self.assertEqual(project_io.read_manifest(project)["summary"]["seeds"], 2)
        self.assertFalse(session.analyses[index].recovered)
        self.assertEqual(saved, session.project_path)

    def test_quality_flags_are_kept_in_the_image_folder(self):
        from app.core import analysis_flags
        from app.core.image_sequence import discover
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(1)
        self.track(session)
        session.save_all_projects()
        self.assertEqual([i.flag for i in session.analyses], [None, None, None])
        kinds = []
        session.add_listener(kinds.append)
        session.set_analysis_flag(str(self.folders[0]), "green")  # listed, never opened
        session.set_analysis_flag(None, "RED")  # the active one; case is ignored
        session.set_analysis_flag(2, "yellow")
        self.assertEqual(kinds, [frozenset({WORKSPACE})] * 3)
        self.assertEqual([i.flag for i in session.analyses], ["green", "red", "yellow"])
        self.assertFalse(session.has_unsaved_changes)  # a note, not part of the analysis
        self.assertFalse(any(i.unsaved for i in session.analyses))
        self.assertEqual(analysis_flags.read_flags(self.folders[1]), {".": "red"})
        session.switch_analysis(0)  # parking and opening keep the flags
        self.assertEqual([i.flag for i in session.analyses], ["green", "red", "yellow"])
        fresh = Session()
        fresh.add_analyses(self.folders)
        self.assertEqual([i.flag for i in fresh.analyses], ["green", "red", "yellow"])
        session.set_analysis_flag(str(self.folders[2]), None)
        self.assertEqual(analysis_flags.read_flags(self.folders[2]), {})
        self.assertIsNone(session.analyses[2].flag)
        with self.assertRaises(ValueError):
            session.set_analysis_flag(0, "blue")
        with self.assertRaises(SessionError):
            session.set_analysis_flag(str(self.root), "green")  # not an open analysis
        # The flag file is not an image, and keys it does not know are kept.
        (self.folders[0] / analysis_flags.FILE_NAME).write_text(
            '{"flags": {".": "green", "a ↔ b": "red"}, "other": 1}', encoding="utf-8")
        analysis_flags.write_flag(self.folders[0], ".", "yellow")
        self.assertEqual(analysis_flags.read_flags(self.folders[0]), {".": "yellow", "a ↔ b": "red"})
        self.assertIn('"other": 1', (self.folders[0] / analysis_flags.FILE_NAME).read_text("utf-8"))
        self.assertEqual(len(discover(str(self.folders[0]))), 6)
        # Removing a flag that was never set writes nothing.
        analysis_flags.write_flag(self.folders[2], ".", None)
        os.remove(self.folders[2] / analysis_flags.FILE_NAME)
        analysis_flags.write_flag(self.folders[2], ".", None)
        self.assertFalse((self.folders[2] / analysis_flags.FILE_NAME).exists())

    def test_a_flag_command_is_recorded_and_replays(self):
        session = Session()
        recorder = session.start_recording()
        session.add_analyses(self.folders)
        session.set_analysis_flag(str(self.folders[1]), "red")
        script = recorder.script()
        self.assertIn("set_analysis_flag(", script)
        session.set_analysis_flag(str(self.folders[1]), None)
        macro = self.root / "flags.py"
        macro.write_text(script, encoding="utf-8")
        replay = Session()
        run_script(str(macro), session=replay)
        self.assertEqual([i.flag for i in replay.analyses], [None, "red", None])

    def test_events_and_recording(self):
        session = Session()
        kinds = []
        session.add_listener(kinds.append)
        recorder = session.start_recording()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(1)
        session.add_seeds([(20, 20)])
        session.save_all_projects()
        session.close_analysis(0)
        session.open_analysis(self.folders[2])
        self.assertEqual(kinds[0], frozenset({WORKSPACE}))
        self.assertIn(SEQUENCE, kinds[1])
        calls = [node for node in ast.walk(ast.parse(recorder.script())) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == "session"]
        self.assertEqual([c.func.attr for c in calls],
                         ["add_analyses", "switch_analysis", "add_seeds", "save_all_projects",
                          "close_analysis", "open_analysis"])

    def test_a_recorded_workspace_macro_replays_headless(self):
        copies = self.root / "replay"
        shutil.copytree(self.parent, copies)
        session = Session()
        recorder = session.start_recording()
        session.add_analyses(self.folders[:2])
        for index in (0, 1):
            session.switch_analysis(index)
            session.set_roi_rectangle(60, 50, 240, 180)
            session.detect_corners(maxCorners=25)
            session.track()
        session.switch_analysis(0)
        session.export_npy(self.root / "out_a" / "coords.npy")
        script = recorder.script().replace(str(self.parent), str(copies))
        script = script.replace(str(self.root / "out_a"), str(self.root / "out_b"))
        macro = self.root / "macro.py"
        macro.write_text(script, encoding="utf-8")
        run_script(str(macro), session=Session())
        np.testing.assert_array_equal(np.load(self.root / "out_a" / "coords.npy"),
                                      np.load(self.root / "out_b" / "coords.npy"))

    def test_plugin_engines_see_a_switch_as_a_new_sequence(self):
        from app.plugins.testing import attach_engine
        from plugins.affine_zones.engine import AffineZonesEngine

        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session)
        engine = attach_engine(AffineZonesEngine, session, "affine_zones")
        engine.add_zone([(60, 50), (200, 50), (200, 170), (60, 170)])
        self.assertEqual(len(engine.zones), 1)
        session.switch_analysis(1)
        self.assertEqual(engine.zones, ())  # the zones belonged to the other images


    def test_parameter_changes_survive_switching(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        self.track(session, corners=20)
        session.save_project(self.folders[0] / "exp_1.ecmproj")
        session.set_tracking_method("dic")
        session.set_corner_params(maxCorners=77)  # saved project unchanged, settings changed
        session.switch_analysis(1)
        session.switch_analysis(0)
        self.assertEqual((session.tracking_method, session.corner_params["maxCorners"]), ("dic", 77))
        session.set_grid_params(spacing_x=33)  # after a restore from the scratch copy
        session.switch_analysis(1)
        session.switch_analysis(0)
        self.assertEqual(session.grid_params["spacing_x"], 33)
        session.add_seeds([(5, 5)])
        session.checkpoint()  # the crash-recovery copy is current ...
        session.set_lk_params(win_size=41)  # ... until a parameter changes
        session.switch_analysis(1)
        session.switch_analysis(0)
        self.assertEqual(session.lk_params["win_size"], 41)

    def test_a_folder_does_not_open_a_pair_or_foreign_project_kept_in_it(self):
        folder = self.folders[0]
        pair = Session()
        pair.open_image_pair(folder / "img_0.png", folder / "img_3.png")
        pair_project = pair.save_project(pair.default_project_path())
        self.assertEqual(pair_project, str(folder / "img_0-img_3.ecmproj"))
        foreign = Session()
        foreign.open_directory(self.folders[1])
        foreign.save_project(folder / "other.ecmproj")  # exp_2's images, kept in exp_1
        self.assertIsNone(project_io.find_project(folder))

        session = Session()
        session.open_analysis(pair_project)
        self.assertIsNone(session.find_analysis(folder))  # the pair is not the folder
        index = session.open_analysis(folder)
        self.assertEqual((index, session.n_images), (1, 6))
        self.assertIsNone(session.project_path)
        self.assertEqual(session.find_analysis(folder), 1)

    def test_a_failed_install_leaves_no_half_switched_analysis(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(10, 10), (20, 20)])
        with patch.object(session, "_apply_loaded", side_effect=RuntimeError("broken listener")):
            with self.assertRaisesRegex(RuntimeError, "broken listener"):
                session.switch_analysis(1)
        self.assertFalse(session.has_sequence)  # nothing half installed
        self.assertIsNone(session.active_analysis)
        first, second = session.analyses
        self.assertTrue(first.opened and first.unsaved and first.label == "exp_1")
        self.assertEqual(second.error, "broken listener")
        session.switch_analysis(0)  # the parked work is intact
        self.assertEqual(session.n_seeds, 2)
        self.assertEqual(len(session.analyses), 2)

    def test_listeners_reading_the_list_mid_switch_add_no_rows(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        session.switch_analysis(1)
        rows = []
        session.add_listener(before=lambda kinds: rows.append(len(session.analyses)))
        session.switch_analysis(2)
        session.close_analysis()
        self.assertEqual(len(session.analyses), 2)
        self.assertTrue(all(count <= 3 for count in rows), rows)

    def test_macros_name_analyses_by_folder(self):
        session = Session()
        session.add_analyses(self.folders)  # open before recording started
        recorder = session.start_recording()
        session.switch_analysis(str(self.folders[2]))
        session.add_seeds([(30, 30)])
        session.save_analysis(str(self.folders[2]))
        session.switch_analysis(str(self.folders[0]))
        session.close_analysis(str(self.folders[2]))
        script = recorder.script()
        self.assertIn(format_value(str(self.folders[2])), script)  # by path, not by list position
        os.remove(self.folders[2] / "exp_3.ecmproj")
        fresh = Session()  # nothing open: the paths open what the macro means
        macro = self.root / "by_path.py"
        macro.write_text(script, encoding="utf-8")
        run_script(str(macro), session=fresh)
        self.assertEqual([i.label for i in fresh.analyses], ["exp_1"])
        self.assertTrue((self.folders[2] / "exp_3.ecmproj").is_file())
        with self.assertRaisesRegex(SessionError, "No open analysis"):
            fresh.close_analysis(str(self.folders[1]))

    def test_a_relative_storage_folder_still_finds_scratch_copies(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        session = Session()
        session.storage_dir = lambda: os.path.join("config", "..", "store")
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(10, 10)])
        session.switch_analysis(1)
        session.switch_analysis(0)
        self.assertIsNone(session.project_path)
        self.assertTrue(session.has_unsaved_changes)

    def test_saving_trackers_retires_the_recovery_copy(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.add_seeds([(10, 10)])
        session.checkpoint()
        storage = Path(session._storage())
        self.assertEqual(len(list(storage.glob("*.ecmproj"))), 1)
        session.save_trackers(self.root / "t.npz")  # untitled: this saves the work
        self.assertEqual(list(storage.glob("*.ecmproj")), [])
        session.switch_analysis(1)
        [copy] = storage.glob("*.ecmproj")
        self.assertFalse(project_io.read_manifest(copy)["unsaved"])  # never offered after a crash


class WindowWorkspace(_Experiments):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from app.gui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(close_discarding, window)
        return window

    def choose_all_folders(self):
        from app.gui.folders_dialog import OpenFoldersDialog
        return patch.object(OpenFoldersDialog, "exec", return_value=QDialog.DialogCode.Accepted)

    def test_open_multiple_folders(self):
        window = self.window()
        self.assertTrue(window.analyses_panel.empty.isVisibleTo(window))
        with self.choose_all_folders(), \
                patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.parent)):
            window._open_folders()
        panel = window.analyses_panel
        self.assertEqual(panel.list.count(), 3)
        self.assertEqual(window.session.active_analysis, 0)  # the first one is opened
        self.assertEqual(window.state.total_images, 6)
        self.assertFalse(panel.empty.isVisibleTo(window))
        self.assertEqual(panel.list.item(1).text(), "exp_2")
        self.assertEqual(window._recent()[0], {"kind": "folder", "path": str(self.parent)})
        # The recent entry (a folder without images of its own) offers its folders again.
        from app.gui.folders_dialog import OpenFoldersDialog
        with patch.object(OpenFoldersDialog, "exec", return_value=QDialog.DialogCode.Rejected) as chooser:
            window._open_recent("folder", str(self.parent))
        self.assertTrue(chooser.called)

    def test_folders_dialog_marks_open_folders_and_filters(self):
        from app.gui.folders_dialog import OpenFoldersDialog
        found, truncated = folder_scan.scan(self.parent)
        dialog = OpenFoldersDialog(str(self.parent), found, [str(self.folders[1])], truncated)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.selected(), [str(self.folders[0]), str(self.folders[2])])
        self.assertEqual(dialog.open_button.text(), "Open 2 Folders")
        dialog.filter.setText("exp_3")
        self.assertEqual(dialog.selected(), [str(self.folders[2])])
        dialog.filter.setText("")
        dialog._check_all(False)
        self.assertFalse(dialog.open_button.isEnabled())
        open_item = dialog.tree.topLevelItem(1)
        self.assertEqual(open_item.text(2), "Already open")
        self.assertFalse(open_item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def test_panel_switches_saves_and_closes(self):
        window = self.window()
        window._add_analyses(self.folders)
        session = window.session
        self.track(session)
        panel = window.analyses_panel
        panel.list.itemClicked.emit(panel.list.item(2))
        self.assertEqual(session.active_analysis, 2)
        rows = [panel.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(3)]
        self.assertTrue(rows[0].unsaved and rows[2].active and not rows[1].opened)
        from app.gui.analyses_panel import status_text
        self.assertEqual(status_text(rows[0]), "6 frames · 30 tracked")
        self.assertEqual(status_text(rows[1]), "Not opened · 5 images")
        self.assertTrue(panel.save_all_button.isEnabled())
        self.assertTrue(window.save_all_action.isEnabled())

        with patch.object(QMessageBox, "question", return_value=Cancel):
            self.assertFalse(window._close_analysis(0))
        self.assertEqual(len(session.analyses), 3)
        with patch.object(QMessageBox, "question", return_value=Save):
            self.assertTrue(window._close_analysis(0))  # saved without switching, then closed
        self.assertTrue((self.folders[0] / "exp_1.ecmproj").is_file())
        self.assertEqual([i.label for i in session.analyses], ["exp_2", "exp_3"])
        window._step_analysis(-1)
        self.assertEqual(session.active_analysis, 0)
        self.assertTrue(window._close_analysis())  # nothing unsaved: no question
        self.assertTrue(window._close_analysis())
        self.assertFalse(session.has_sequence)
        from app.gui.canvas_view import EMPTY_HINT
        self.assertEqual(window.canvas._empty_hint, EMPTY_HINT)

    def test_selecting_a_listed_analysis_hint(self):
        window = self.window()
        window._add_analyses(self.folders[:2])
        window._close_analysis()
        self.assertFalse(window.session.has_sequence)
        from app.gui.main_window import SELECT_HINT
        self.assertEqual(window.canvas._empty_hint, SELECT_HINT)

    def test_drop_several_folders(self):
        window = self.window()
        window._open_path("analyses", [str(self.folders[0]), str(self.folders[2]), str(self.parent)])
        self.assertEqual([i.label for i in window.session.analyses], ["exp_1", "exp_3"])
        self.assertEqual(window.session.active_analysis, 0)

    def test_quit_saves_every_unsaved_analysis(self):
        window = self.window()
        window._add_analyses(self.folders[:2])
        window.session.add_seeds([(20, 20)])
        window._switch_analysis(1)
        window.session.add_seeds([(30, 30)])
        window.show()
        with patch.object(QMessageBox, "question", return_value=Cancel) as ask:
            self.assertFalse(window.close())
        text = ask.call_args.args[2]
        self.assertIn("2 analyses have unsaved changes", text)
        self.assertIn("exp_1", text)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.SaveAll):
            self.assertTrue(window.close())
        self.assertTrue((self.folders[0] / "exp_1.ecmproj").is_file())
        self.assertTrue((self.folders[1] / "exp_2.ecmproj").is_file())

    def test_a_broken_project_offers_the_images(self):
        broken = self.folders[0] / "exp_1.ecmproj"
        broken.write_text("not a project")
        window = self.window()
        with patch.object(window, "_ask_open_images", return_value=False) as ask:
            self.assertFalse(window._open_analysis(str(self.folders[0])))
        self.assertTrue(ask.called)
        self.assertEqual(window.session.analyses, [])
        with patch.object(window, "_ask_open_images", return_value=True):
            self.assertTrue(window._open_analysis(str(self.folders[0])))
        self.assertEqual(window.state.total_images, 6)
        self.assertIsNone(window.state.project_path)
        # Listed first, then opened from the panel: the same offer.
        (self.folders[1] / "exp_2.ecmproj").write_text("broken too")
        window.session.add_analyses([self.folders[1]])
        with patch.object(window, "_ask_open_images", return_value=True) as ask:
            self.assertTrue(window._switch_analysis(1))
        self.assertTrue(ask.called)
        self.assertEqual(window.state.total_images, 5)

    def test_untitled_save_goes_next_to_the_images(self):
        window = self.window()
        window._add_analyses([self.folders[0]])
        window.session.add_seeds([(20, 20)])
        with patch.object(QFileDialog, "getSaveFileName") as ask:
            self.assertTrue(window._save_project())
        ask.assert_not_called()
        self.assertEqual(window.state.project_path, str(self.folders[0] / "exp_1.ecmproj"))

    def test_panel_actions_record_the_folder_not_the_row(self):
        window = self.window()
        window.session.add_analyses(self.folders)
        recorder = window.session.start_recording()
        window._switch_analysis(2)
        with patch.object(QMessageBox, "question", return_value=Discard):
            window._close_analysis(0)
        script = recorder.script()
        self.assertIn(f"switch_analysis(\n    {format_value(str(self.folders[2]))}", script)
        self.assertIn(f"close_analysis(\n    {format_value(str(self.folders[0]))}", script)

    def test_flags_from_the_panel(self):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QKeyEvent, QMouseEvent
        window = self.window()
        window._add_analyses(self.folders)
        session, panel = window.session, window.analyses_panel
        panel.list.setCurrentRow(1)
        QApplication.sendEvent(panel.list, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_3,
                                                     Qt.KeyboardModifier.NoModifier, "3"))
        self.assertEqual(session.analyses[1].flag, "red")
        self.assertEqual(session.active_analysis, 0)  # flagging does not switch
        # A click on a row's flag opens the flag menu instead of switching to the row.
        rect = panel.list.visualItemRect(panel.list.item(2))
        press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(rect.left() + 10, rect.center().y()),
                            QPointF(), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        with patch.object(panel, "_show_flag_menu") as menu:
            QApplication.sendEvent(panel.list.viewport(), press)
        self.assertEqual(menu.call_args.args[0], 2)
        flag_menu = panel._flag_menu(2, panel)
        self.addCleanup(flag_menu.deleteLater)
        self.assertEqual([a.isChecked() for a in flag_menu.actions() if not a.isSeparator()],
                         [False, False, False, True])
        self.assertEqual(session.active_analysis, 0)
        recorder = session.start_recording()
        panel._request_flag(2, "green")
        self.assertIn("set_analysis_flag(", recorder.script())
        self.assertIn(str(self.folders[2]), recorder.script())
        self.assertEqual([i.flag for i in session.analyses], [None, "red", "green"])

    def test_panel_sorts_and_filters_without_changing_the_session(self):
        from app.core import settings
        from app.gui.analyses_panel import SETTINGS_SECTION, AnalysesPanel, ListView, NameFilter
        window = self.window()
        window._add_analyses(self.folders)
        session, panel = window.session, window.analyses_panel
        session.set_analysis_flag(str(self.folders[0]), "yellow")
        session.set_analysis_flag(str(self.folders[2]), "green")
        panel._set_sort("flag", False)
        self.assertEqual(panel.visible_indices(), [2, 0, 1])  # green, yellow, then unflagged
        panel.list.itemClicked.emit(panel.list.item(0))  # the first row shows analysis 2
        self.assertEqual(session.active_analysis, 2)
        self.assertEqual([i.label for i in session.analyses], ["exp_1", "exp_2", "exp_3"])
        window._step_analysis(1)  # the next row as shown: exp_1
        self.assertEqual(session.active_analysis, 0)
        panel._set_sort("name", True)
        self.assertEqual(panel.visible_indices(), [2, 1, 0])

        panel.set_view(ListView(sort="order", flags=frozenset({"green", "none"})))
        self.assertEqual(panel.visible_indices(), [1, 2])
        self.assertTrue(panel.summary.isVisibleTo(window))
        self.assertIn("Showing 2 of 3", panel.summary.text())
        self.assertEqual(settings.get_section(SETTINGS_SECTION)["flags"], ["green", "none"])
        window._step_analysis(1)  # exp_1 (active) is filtered out: start at the first shown
        self.assertEqual(session.active_analysis, 1)
        panel.set_view(ListView(name_filters=[NameFilter("exp_2"), NameFilter("_3"), NameFilter("1", False)]))
        self.assertEqual(panel.visible_indices(), [1, 2])
        panel.set_view(ListView(name_filters=[NameFilter("exp_*3"), NameFilter("EXP_1")], match_all=False))
        self.assertEqual(panel.visible_indices(), [0, 2])
        panel.set_view(ListView(name_filters=[NameFilter("!_2")]))
        self.assertEqual(panel.visible_indices(), [0, 2])
        panel.clear_filters()
        self.assertEqual(panel.visible_indices(), [0, 1, 2])
        self.assertFalse(panel.summary.isVisibleTo(window))
        self.assertEqual(panel.view.name_filters, [NameFilter("!_2", False)])  # kept, turned off
        # A new panel (the next start) shows the remembered view.
        panel.set_view(ListView(sort="name", descending=True, progress="untracked"))
        other = AnalysesPanel()
        self.addCleanup(other.deleteLater)
        self.assertEqual(other.view, panel.view)

    def test_the_filter_popup_edits_the_view(self):
        window = self.window()
        window._add_analyses(self.folders)
        panel = window.analyses_panel
        panel.show_filter_popup()
        popup = panel._popup
        self.addCleanup(popup.hide)
        popup.new_name.setText("exp_1")
        popup._add_name()
        popup.new_name.setText("exp_3")
        popup._add_name()
        self.assertEqual(panel.visible_indices(), [0, 2])
        popup.match.setCurrentIndex(1)  # all words: no name has both
        self.assertEqual(panel.visible_indices(), [])
        self.assertIn("No analysis matches", panel.summary.text())
        popup.match.setCurrentIndex(0)
        popup.names.item(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(panel.visible_indices(), [2])
        popup.flag_boxes["none"].setChecked(False)
        self.assertEqual(panel.visible_indices(), [])
        popup._reset()
        self.assertEqual(panel.visible_indices(), [0, 1, 2])
        self.assertTrue(popup.flag_boxes["none"].isChecked())
        popup.names.setCurrentRow(0)
        popup._remove_name()
        self.assertEqual([f.text for f in panel.view.name_filters], ["exp_3"])

    def test_scripts_lock_the_panel(self):
        window = self.window()
        window._add_analyses(self.folders[:2])
        window.set_scripts_running(True)
        self.assertFalse(window.analyses_panel.isEnabled())
        window.set_scripts_running(False)
        self.assertTrue(window.analyses_panel.isEnabled())


if __name__ == "__main__":
    unittest.main(verbosity=2)
