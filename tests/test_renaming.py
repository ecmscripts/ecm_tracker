"""Renaming analysis folders: the batch-rename rules, the name checks, the session command (with
everything that follows a folder: project files, recovery copies, parked and active analyses,
flags, macros) and the Analyses list / batch dialog."""
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit, QMessageBox

from app.core import analysis_flags, project_io
from app.core.image_sequence import ImageSequence
from app.core.renaming import (
    Mover,
    PathMap,
    RenameRule,
    check_renames,
    name_error,
    project_renames,
    renamed_project_name,
)
from app.scripting import Session
from app.scripting.recorder import format_value
from app.scripting.runner import run_script
from app.scripting.session import SessionError
from tests.synthetic import make_sequence
from tests.windows import close_discarding


# ---- rules and checks (no session) -----------------------------------------------------
class Rules(unittest.TestCase):
    def test_find_and_replace(self):
        names = ["Exp_1_0deg", "exp_2_0DEG", "exp_3_45deg"]
        self.assertEqual(RenameRule(find="0deg", replace="zero").apply_all(names),
                         ["Exp_1_zero", "exp_2_zero", "exp_3_45deg"])
        self.assertEqual(RenameRule(find="0deg", replace="zero", match_case=True).apply_all(names),
                         ["Exp_1_zero", "exp_2_0DEG", "exp_3_45deg"])
        self.assertEqual(RenameRule(find="_", replace="-").apply("a_b_c"), "a-b-c")  # every one
        self.assertEqual(RenameRule(find="exp", replace="").apply("exp_exp"), "_")
        # Plain replacements are literal text, also with backslashes and group syntax.
        self.assertEqual(RenameRule(find="a", replace=r"\1").apply("xa"), r"x\1")

    def test_regular_expressions(self):
        rule = RenameRule(find=r"exp_(\d+)_(\w+)", replace=r"\2-\1", regex=True)
        self.assertEqual(rule.apply("exp_7_left"), "left-7")
        self.assertEqual(RenameRule(find=r"^", replace="S1_", regex=True).apply("a"), "S1_a")
        with self.assertRaisesRegex(ValueError, "Invalid regular expression"):
            RenameRule(find="(", regex=True).apply_all(["a"])
        with self.assertRaisesRegex(ValueError, "Invalid replacement"):
            RenameRule(find="a", replace=r"\3", regex=True).apply("a")

    def test_prefix_suffix_case_and_numbers(self):
        rule = RenameRule(prefix="S{n}_", suffix="_v2", case="upper", start=9, digits=2)
        self.assertTrue(rule.uses_numbers)
        self.assertEqual(rule.apply_all(["a", "b"]), ["S09_A_v2", "S10_B_v2"])
        self.assertEqual(RenameRule(find="x", replace="{n}", start=0).apply_all(["x", "x"]), ["0", "1"])
        self.assertEqual(RenameRule(case="capitalize").apply("cell line_two-three.four"),
                         "Cell Line_Two-Three.Four")
        self.assertEqual(RenameRule(case="lower").apply("ABC"), "abc")
        self.assertFalse(RenameRule().uses_numbers)
        self.assertEqual(RenameRule().apply("same"), "same")
        with self.assertRaises(ValueError):
            RenameRule(case="title").apply("a")

    def test_folder_names_that_work_on_windows_and_macos(self):
        self.assertIsNone(name_error("exp 1 (repeat) µm"))
        for bad in ("", "  ", "a/b", "a\\b", "a:b", 'a"b', "a?", "a*", "a<b", "a|b", "tab\tx",
                    " lead", "trail ", "dot.", ".hidden", "CON", "con.txt", "LPT1", "x" * 256, None):
            self.assertIsNotNone(name_error(bad), bad)

    def test_project_file_names_follow_their_folder(self):
        self.assertEqual(renamed_project_name("exp_1.ecmproj", "exp_1", "A"), "A.ecmproj")
        self.assertEqual(renamed_project_name("EXP_1-3.ecmproj", "exp_1", "A"), "A-3.ecmproj")
        self.assertIsNone(renamed_project_name("exp_1-old.ecmproj", "exp_1", "A"))
        self.assertIsNone(renamed_project_name("other.ecmproj", "exp_1", "A"))
        self.assertIsNone(renamed_project_name("exp_1.ecmproj.bak", "exp_1", "A"))


class Paths(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-rename-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("a", "b", "c", "a/inner"):
            (self.root / name).mkdir()

    def test_checks(self):
        r = self.root
        folders = [str(r / "a"), str(r / "b"), str(r / "c")]
        self.assertEqual(check_renames(folders, ["a", "b", "c"]), [None] * 3)  # unchanged
        self.assertEqual(check_renames(folders, ["b", "a", "c"]), [None] * 3)  # a swap
        self.assertEqual(check_renames(folders, ["A", "b", "c"]), [None] * 3)  # only the case
        problems = check_renames(folders, ["b", "x", "x"])
        self.assertIsNone(problems[0])  # b is renamed away
        self.assertIsNone(problems[1])
        self.assertIn("also the new name", problems[2])
        self.assertIn("already exists", check_renames(folders[:1], ["c"])[0])
        # A folder that cannot be renamed does not free its name for another one.
        problems = check_renames(folders, ["b", "bad/name", "c"])
        self.assertIn("already exists", problems[0])
        self.assertIn("cannot contain", problems[1])
        nested = check_renames([str(r / "a"), str(r / "a" / "inner")], ["a2", "inner2"])
        self.assertIsNone(nested[0])
        self.assertIn("inside a", nested[1])
        self.assertIn("no longer exists", check_renames([str(r / "gone")], ["x"])[0])

    def test_mover_swaps_and_rolls_back(self):
        r = self.root
        (r / "a" / "marker").write_text("a")
        mover = Mover()
        mover.move_folders([(str(r / "a"), str(r / "b")), (str(r / "b"), str(r / "a"))])
        self.assertEqual((r / "b" / "marker").read_text(), "a")
        self.assertEqual(sorted(p.name for p in r.iterdir()), ["a", "b", "c"])  # no temporaries
        self.assertEqual(mover.rollback(), [])
        self.assertEqual((r / "a" / "marker").read_text(), "a")
        with self.assertRaises(FileExistsError):
            Mover().rename(str(r / "a"), str(r / "c"))

    def test_path_map(self):
        r = str(self.root)
        files = [(os.path.join(r, "z", "a.ecmproj"), os.path.join(r, "z", "z.ecmproj"))]
        paths = PathMap([(os.path.join(r, "a"), os.path.join(r, "z"))], files)
        self.assertEqual(paths(os.path.join(r, "a", "inner", "x.png")), os.path.join(r, "z", "inner", "x.png"))
        self.assertEqual(paths(os.path.join(r, "a")), os.path.join(r, "z"))
        self.assertEqual(paths(os.path.join(r, "a", "a.ecmproj")), os.path.join(r, "z", "z.ecmproj"))
        same = os.path.join(r, "ab", "x.png")  # a name that only starts like the folder
        self.assertIs(paths(same), same)
        self.assertEqual(paths("relative/a"), "relative/a")
        self.assertIsNone(paths(None))
        if os.sep == "\\":  # stored paths keep their separators
            self.assertEqual(paths(os.path.join(r, "a", "x.png").replace("\\", "/")),
                             os.path.join(r, "z", "x.png").replace("\\", "/"))
        back = paths.inverse()
        self.assertEqual(back(os.path.join(r, "z", "z.ecmproj")), os.path.join(r, "a", "a.ecmproj"))
        self.assertEqual(back(os.path.join(r, "z", "inner")), os.path.join(r, "a", "inner"))

    def test_project_renames_skip_taken_names(self):
        folder = self.root / "c"
        for name in ("c.ecmproj", "c-2.ecmproj", "notes.ecmproj", "new-2.ecmproj"):
            (folder / name).write_text("x")
        renames = project_renames(str(folder), "c", "new")
        self.assertEqual([(Path(a).name, Path(b).name) for a, b in renames], [("c.ecmproj", "new.ecmproj")])


# ---- the session -------------------------------------------------------------------------
class _Experiments(unittest.TestCase):
    """Three experiment folders (6, 5 and 4 frames) under ``self.parent``."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-rename-")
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

    def names(self):
        return sorted(p.name for p in self.parent.iterdir())


class SessionRename(_Experiments):
    def test_everything_follows_the_folders(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        self.track(session)  # exp_1: saved, then parked from its own project
        saved = session.save_project(self.folders[0] / "exp_1.ecmproj")
        session.set_analysis_flag(0, "green")
        session.switch_analysis(1)
        session.set_roi_rectangle(60, 50, 240, 180)
        session.detect_corners(maxCorners=12)  # exp_2: unsaved work, parked in a scratch copy
        session.switch_analysis(2)
        session.set_roi_rectangle(60, 50, 240, 180)
        session.set_current_frame(2)  # exp_3: active
        stamp = os.stat(saved).st_mtime_ns
        with patch.object(ImageSequence, "validate_all", autospec=True,
                          side_effect=ImageSequence.validate_all) as decoded:
            new = session.rename_analyses({str(self.folders[0]): "A", str(self.folders[1]): "B",
                                           str(self.folders[2]): "C"})
        self.assertEqual(decoded.call_count, 0)  # nothing decoded again
        self.assertEqual(new, [str(self.parent / n) for n in "ABC"])
        self.assertEqual(self.names(), ["A", "B", "C"])
        self.assertEqual([i.label for i in session.analyses], ["A", "B", "C"])
        self.assertEqual([i.key for i in session.analyses], new)
        # The project named after its folder follows it, with the new paths and its old time.
        project = self.parent / "A" / "A.ecmproj"
        self.assertFalse((self.parent / "A" / "exp_1.ecmproj").exists())
        self.assertEqual(session.analyses[0].project_path, str(project))
        self.assertEqual(os.stat(project).st_mtime_ns, stamp)
        manifest = project_io.read_manifest(project)
        self.assertTrue(all("/A/" in p for p in manifest["sequence"]["images"]["absolute"]))
        self.assertEqual(manifest["sequence"]["images"]["relative"][0], "img_0.png")
        self.assertEqual(project_io.find_project(self.parent / "A"), str(project))
        # The flag stayed with its folder; nothing is unsaved that was not before.
        self.assertEqual([i.flag for i in session.analyses], ["green", None, None])
        self.assertEqual([i.unsaved for i in session.analyses], [False, True, False])
        # The active analysis is as it was.
        self.assertEqual(session.active_analysis, 2)
        self.assertEqual(session.current_index, 2)
        self.assertEqual(session.source_dir, str(self.parent / "C"))
        self.assertTrue(session.frame_paths[0].startswith(str(self.parent / "C")))
        session.frame(1)  # its images are read from the new place
        # The parked ones come back exactly, from their own project or scratch copy.
        session.switch_analysis(str(self.parent / "A"))
        self.assertEqual((session.n_points, session.has_unsaved_changes), (30, False))
        self.assertEqual(session.project_path, str(project))
        session.switch_analysis(1)
        self.assertEqual((session.n_seeds, session.has_unsaved_changes), (12, True))
        self.assertEqual(session.frame_paths[0], str(self.parent / "B" / "img_0.png"))
        written = session.save_analysis()
        self.assertEqual(written, str(self.parent / "B" / "B.ecmproj"))

    def test_the_active_analysis_keeps_its_work_and_history(self):
        session = Session()
        session.open_analysis(self.folders[0])
        self.track(session)
        session.save_project(session.default_project_path())
        session.remove_points([0, 1])
        session.set_current_frame(3)
        undo = len(session.state.undo_stack)
        session.rename_analysis(None, "renamed")
        self.assertEqual(session.analyses[0].label, "renamed")
        self.assertEqual((session.n_active, session.current_index), (28, 3))
        self.assertTrue(session.has_unsaved_changes)
        self.assertEqual(len(session.state.undo_stack), undo)
        self.assertTrue(session.undo_cleanup())
        self.assertEqual(session.project_path, str(self.parent / "renamed" / "renamed.ecmproj"))
        session.save_project(session.project_path)
        reopened = Session()
        reopened.open_project(self.parent / "renamed" / "renamed.ecmproj")
        self.assertEqual(reopened.n_points, 30)

    def test_a_saved_active_analysis_stays_saved(self):
        session = Session()
        session.open_analysis(self.folders[0])
        self.track(session)
        session.save_project(session.default_project_path())
        session.rename_analysis(0, "renamed", rename_projects=False)
        self.assertFalse(session.has_unsaved_changes)
        self.assertEqual(session.project_path, str(self.parent / "renamed" / "exp_1.ecmproj"))

    def test_swapping_names(self):
        session = Session()
        session.add_analyses(self.folders[:2])
        session.switch_analysis(0)
        session.rename_analyses([(0, "exp_2"), (1, "exp_1")])
        self.assertEqual(self.names(), ["exp_1", "exp_2", "exp_3"])
        self.assertEqual([i.label for i in session.analyses], ["exp_2", "exp_1"])
        self.assertEqual(session.n_images, 6)  # the 6-frame experiment, now called exp_2
        self.assertEqual(session.source_dir, str(self.parent / "exp_2"))

    def test_only_the_case_changes(self):
        session = Session()
        session.open_analysis(self.folders[0])
        session.rename_analysis(0, "EXP_1")
        self.assertIn("EXP_1", self.names())
        self.assertEqual(session.analyses[0].label, "EXP_1")
        self.assertEqual(session.source_dir, str(self.parent / "EXP_1"))

    def test_problems_are_refused_before_anything_changes(self):
        session = Session()
        session.add_analyses(self.folders)
        self.assertEqual(session.check_rename({0: "exp_2", 1: "ok", 2: "x/y"}),
                         [None, None, "A folder name cannot contain /."])
        with self.assertRaisesRegex(SessionError, "Cannot rename 2 folders") as raised:
            session.rename_analyses({0: "exp_2", 1: "exp_3 ", 2: "fine"})
        self.assertIn("exp_1: exp_2 already exists here.", str(raised.exception))
        self.assertIn("exp_2: The name starts or ends with a space.", str(raised.exception))
        self.assertEqual(self.names(), ["exp_1", "exp_2", "exp_3"])
        problems = session.check_rename([(0, "a"), (str(self.folders[0]), "b"), (7, "c")])
        self.assertIn("also renamed to a", problems[1])
        self.assertIn("outside", problems[2])
        with self.assertRaises(TypeError):
            session.rename_analyses("exp_1")
        self.assertEqual(session.rename_analyses({0: "exp_1"}), [str(self.folders[0])])  # unchanged

    def test_image_pairs(self):
        session = Session()
        session.open_image_pair(self.folders[0] / "img_0.png", self.folders[0] / "img_1.png")
        session.add_analyses([self.folders[0], self.folders[1]])
        self.assertTrue(session.analyses[0].pair)
        self.assertIn("image pair has no folder", session.check_rename({0: "x"})[0])
        self.assertIn("Close it first", session.check_rename({1: "x"})[0])
        self.assertIsNone(session.check_rename({2: "x"})[0])

    def test_an_analysis_inside_a_renamed_folder_follows(self):
        inner = self.folders[0] / "inner"
        make_sequence(str(inner), n_frames=3, seed=9)
        session = Session()
        session.open_analysis(inner)
        self.track(session, corners=10)
        session.open_analysis(self.folders[1])  # the inner one is parked (unsaved)
        session.add_analyses([self.folders[0]])
        session.rename_analysis(str(self.folders[0]), "outer")
        self.assertEqual(session.analyses[0].folder, str(self.parent / "outer" / "inner"))
        session.switch_analysis(0)
        self.assertEqual(session.n_points, 10)
        self.assertEqual(session.source_dir, str(self.parent / "outer" / "inner"))

    def test_a_project_saved_elsewhere_is_updated(self):
        session = Session()
        session.open_directory(self.folders[0])
        self.track(session, corners=10)
        elsewhere = session.save_project(self.root / "analysis.ecmproj")
        session.rename_analysis(None, "moved")
        manifest = project_io.read_manifest(elsewhere)
        self.assertEqual(manifest["sequence"]["images"]["relative"][0], "experiments/moved/img_0.png")
        other = Session()
        other.open_project(elsewhere)
        self.assertEqual(other.n_points, 10)

    def test_relative_paths_survive_a_project_from_another_computer(self):
        """A project synced from another computer has stale absolute paths: its relative ones
        are what makes it open, and they must stay right."""
        session = Session()
        session.open_directory(self.folders[0])
        written = session.save_project(self.folders[0] / "exp_1.ecmproj")
        project = project_io.read_project(written)
        manifest = project.manifest
        for entry in (manifest["sequence"]["images"], manifest["sequence"]["source_dir"]):
            entry["absolute"] = ["/Users/someone/data/" + Path(p).name for p in entry["absolute"]]
        project_io.write_project(written, manifest, tracker_bytes=project.trackers)
        paths = PathMap([(str(self.folders[0]), str(self.parent / "moved"))])
        os.rename(self.folders[0], self.parent / "moved")
        moved = self.parent / "moved" / "exp_1.ecmproj"
        self.assertFalse(project_io.relocate_project(moved, paths, written))  # nothing to change
        Session().open_project(moved)

    def test_a_failure_on_disk_undoes_everything(self):
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(0)
        self.track(session)
        session.save_project(self.folders[0] / "exp_1.ecmproj")
        session.switch_analysis(1)
        before = [(i.label, i.folder, i.project_path, i.unsaved) for i in session.analyses]
        real = os.rename

        def failing(old, new):
            if os.path.basename(new) == "C":
                raise PermissionError(13, "Access is denied")
            real(old, new)

        with patch("os.rename", side_effect=failing):
            with self.assertRaisesRegex(SessionError, "Access is denied.*\n\nNothing was renamed") as raised:
                session.rename_analyses({0: "A", 1: "B", 2: "C"})
        self.assertTrue(str(raised.exception).startswith("Could not rename "), str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, PermissionError)  # the window's hint
        self.assertEqual(self.names(), ["exp_1", "exp_2", "exp_3"])
        self.assertTrue((self.folders[0] / "exp_1.ecmproj").is_file())
        self.assertEqual([(i.label, i.folder, i.project_path, i.unsaved) for i in session.analyses], before)
        self.assertEqual(session.active_analysis, 1)
        # A failure while rewriting the project files is undone as well.
        written = project_io.write_project
        calls = []

        def write_once(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 2:
                raise OSError(28, "No space left on device")
            return written(*args, **kwargs)

        session.switch_analysis(0)
        session.remove_points([0])  # unsaved: parked in a scratch copy below
        session.switch_analysis(1)
        with patch("app.core.project_io.write_project", side_effect=write_once):
            with self.assertRaisesRegex(SessionError, "No space left"):
                session.rename_analyses({0: "A", 1: "B"})
        self.assertEqual(self.names(), ["exp_1", "exp_2", "exp_3"])
        manifest = project_io.read_manifest(self.folders[0] / "exp_1.ecmproj")
        self.assertTrue(all("/exp_1/" in p for p in manifest["sequence"]["images"]["absolute"]))
        session.switch_analysis(0)
        self.assertEqual((session.n_active, session.has_unsaved_changes), (29, True))

    def test_recorded_and_replayed(self):
        session = Session()
        session.add_analyses(self.folders)
        recorder = session.start_recording()
        session.rename_analysis(str(self.folders[0]), "first")
        session.rename_analyses({str(self.folders[1]): "second"}, rename_projects=False)
        script = recorder.script()
        self.assertIn(f"session.rename_analysis(\n    {format_value(str(self.folders[0]))},\n    'first',\n)", script)
        self.assertIn("rename_projects=False", script)
        # Replayed on a fresh copy of the experiments.
        shutil.rmtree(self.parent)
        for number, frames in enumerate((6, 5, 4), start=1):
            make_sequence(str(self.parent / f"exp_{number}"), n_frames=frames, seed=number)
        path = self.root / "macro.py"
        path.write_text(f"session.add_analyses({[str(f) for f in self.folders]!r})\n" + script,
                        encoding="utf-8")
        replay = Session()
        run_script(path, session=replay)
        self.assertEqual(self.names(), ["exp_3", "first", "second"])
        self.assertEqual([i.label for i in replay.analyses], ["first", "second", "exp_3"])

    def test_flags_and_pair_flag_files_move_with_the_folder(self):
        session = Session()
        session.add_analyses(self.folders[:1])
        session.set_analysis_flag(0, "red")
        session.rename_analysis(0, "flagged")
        self.assertEqual(analysis_flags.read_flag(self.parent / "flagged"), "red")
        self.assertEqual(session.analyses[0].flag, "red")


# ---- the window ------------------------------------------------------------------------
def settle():
    """Let queued work run (the in-place editor commits on the next turn of the event loop)."""
    for _ in range(5):
        QApplication.processEvents()
        time.sleep(0.01)


class WindowRename(_Experiments):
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
    def click(panel, row, modifiers=Qt.KeyboardModifier.NoModifier):
        rect = panel.list.visualItemRect(panel.list.item(row))
        QTest.mouseClick(panel.list.viewport(), Qt.MouseButton.LeftButton, modifiers, rect.center())
        QApplication.processEvents()

    def test_rename_in_place(self):
        window = self.window()
        window._add_analyses(self.folders)
        session, panel = window.session, window.analyses_panel
        recorder = session.start_recording()
        panel.list.item(2).setSelected(True)
        self.assertTrue(panel.start_rename(1))
        self.assertEqual(panel.selected_indices(), [1])
        editor = panel.list.findChild(QLineEdit, "analysisRenameEditor")
        self.assertEqual((editor.text(), editor.selectedText()), ("exp_2", "exp_2"))
        editor.setText("second")
        QApplication.sendEvent(editor, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return,
                                                 Qt.KeyboardModifier.NoModifier))
        settle()
        self.assertEqual(self.names(), ["exp_1", "exp_3", "second"])
        self.assertEqual(session.analyses[1].label, "second")
        self.assertEqual(session.active_analysis, 0)  # renaming does not switch
        self.assertIn("rename_analysis(", recorder.script())
        self.assertIn(str(self.folders[1]), recorder.script())
        self.assertIn("Renamed exp_2 to second", window.statusBar().currentMessage())
        # A name that is taken: the problem is shown and the editor opens again with it.
        with patch.object(QMessageBox, "warning") as warning:
            self.assertFalse(window._rename_analysis(1, "exp_3"))
        self.assertIn("already exists", warning.call_args.args[2])
        settle()
        editor = panel.list.findChild(QLineEdit, "analysisRenameEditor")
        self.assertEqual(editor.text(), "exp_3")

    def test_the_active_analysis_and_the_recent_list_follow(self):
        window = self.window()
        window._open_analysis(str(self.folders[0]))
        self.track(window.session)
        window._remember_recent("folder", str(self.folders[0]))
        window._save_project()
        self.assertTrue(window._rename_analysis(0, "renamed"))
        self.assertEqual(window.state.source_dir, str(self.parent / "renamed"))
        self.assertEqual(window.session.n_points, 30)
        recent = [e["path"] for e in window._recent()]
        self.assertIn(str(self.parent / "renamed"), recent)
        self.assertIn(str(self.parent / "renamed" / "renamed.ecmproj"), recent)
        self.assertFalse(any("exp_1" in p for p in recent))

    def test_multiple_selection(self):
        window = self.window()
        window._add_analyses(self.folders)
        session, panel = window.session, window.analyses_panel
        self.click(panel, 2, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(session.active_analysis, 0)  # a Ctrl-click only selects
        self.assertEqual(panel.selected_indices(), [0, 2])
        QApplication.sendEvent(panel.list, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_2,
                                                     Qt.KeyboardModifier.NoModifier, "2"))
        self.assertEqual([i.flag for i in session.analyses], ["yellow", None, "yellow"])
        self.assertEqual(panel.selected_indices(), [0, 2])  # kept across the refreshes
        with patch.object(window, "_batch_rename") as batch:
            window.rename_analyses_action.trigger()
        batch.assert_called_once_with([0, 2])
        self.click(panel, 1)  # a plain click opens the row
        self.assertEqual(session.active_analysis, 1)
        self.assertEqual(panel.selected_indices(), [1])
        self.click(panel, 0, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual((panel.selected_indices(), session.active_analysis), ([0, 1], 1))
        window._step_analysis(1)  # another switch: the selection follows the active analysis
        self.assertEqual(panel.selected_indices(), [2])

    def test_batch_dialog(self):
        from app.gui.rename_dialog import RenameFoldersDialog, RenameItem
        window = self.window()
        window._add_analyses(self.folders)
        session = window.session
        items = [RenameItem(str(f), f.name, str(f)) for f in self.folders]
        dialog = RenameFoldersDialog(items, session.check_rename, window)
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.rename_button.isEnabled())
        dialog.find.setText("exp_")
        dialog.replace.setText("sample-{n}-")
        self.assertTrue(dialog.digits.isEnabled())
        self.assertEqual(dialog.renames(), [(str(f), f"sample-0{n}-{n}") for n, f in enumerate(self.folders, 1)])
        self.assertEqual(dialog.rename_button.text(), "Rename 3 Folders")
        # A clash is shown on its row and blocks the rename until the row is left out.
        dialog.find.setText("exp_1")
        dialog.replace.setText("exp_2")
        self.assertIn("already exists", dialog.preview.topLevelItem(0).text(2))
        self.assertFalse(dialog.rename_button.isEnabled())
        dialog.preview.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
        self.assertEqual(dialog.renames(), [])
        dialog.preview.topLevelItem(0).setCheckState(0, Qt.CheckState.Checked)
        dialog.regex.setChecked(True)
        dialog.find.setText("(")
        self.assertTrue(dialog.rule_error.isVisibleTo(dialog))
        self.assertFalse(dialog.rename_button.isEnabled())
        dialog.find.setText(r"exp_(\d)")
        dialog.replace.setText(r"run\1")
        dialog.prefix.setText("2026_")
        self.assertEqual([n for _, n in dialog.renames()], ["2026_run1", "2026_run2", "2026_run3"])
        dialog.preview.topLevelItem(1).setCheckState(0, Qt.CheckState.Unchecked)
        self.assertEqual(dialog.rename_button.text(), "Rename 2 Folders")

    def test_batch_rename_from_the_window(self):
        from app.gui import rename_dialog
        window = self.window()
        window._add_analyses(self.folders)
        session = window.session
        self.track(session)
        session.open_image_pair(self.folders[2] / "img_0.png", self.folders[2] / "img_1.png",
                                new_analysis=True)
        session.switch_analysis(0)

        def accept(dialog):
            self.assertTrue(dialog.preview.topLevelItem(3).isDisabled())  # the image pair
            dialog.prefix.setText("S_")
            dialog.preview.topLevelItem(2).setCheckState(0, Qt.CheckState.Unchecked)
            dialog.projects_box.setChecked(False)
            dialog.accept()
            return QDialog.DialogCode.Accepted

        with patch.object(rename_dialog.RenameFoldersDialog, "exec", accept):
            self.assertTrue(window._batch_rename([0, 1, 2, 3]))
        self.assertEqual(self.names(), ["S_exp_1", "S_exp_2", "exp_3"])
        self.assertEqual([i.label for i in session.analyses][:3], ["S_exp_1", "S_exp_2", "exp_3"])
        self.assertEqual(session.n_points, 30)
        self.assertTrue(session.has_unsaved_changes)
        self.assertIn("Renamed 2 folders", window.statusBar().currentMessage())
        # The options are remembered for next time, the texts are not.
        dialog = rename_dialog.RenameFoldersDialog(
            [rename_dialog.RenameItem(0, "S_exp_1", None)], session.check_rename, window)
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.projects_box.isChecked())
        self.assertEqual(dialog.prefix.text(), "")

    def test_menus(self):
        window = self.window()
        self.assertFalse(window.rename_analyses_action.isEnabled())
        window._add_analyses(self.folders[:2])
        self.assertTrue(window.rename_analyses_action.isEnabled())
        panel = window.analyses_panel
        with patch.object(panel, "start_rename") as start:
            window.rename_analyses_action.trigger()  # F2 without a multiple selection
        start.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
