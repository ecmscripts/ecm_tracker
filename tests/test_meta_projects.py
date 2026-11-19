"""Meta projects (``.ecmmeta``): a saved list of analyses that open together again."""
import json
import os
import shutil
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.core import meta_project
from app.scripting import Session
from app.scripting.runner import run_script
from app.scripting.session import SessionError
from tests.test_workspace import _Experiments
from tests.windows import close_discarding

Yes, No, Cancel, Save, Discard = (
    QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No,
    QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save,
    QMessageBox.StandardButton.Discard)


class MetaProjectFile(_Experiments):
    def test_paths_are_stored_relative_and_absolute(self):
        path = meta_project.write_meta_project(self.parent / "all", self.folders, active=1)
        self.assertTrue(path.endswith(".ecmmeta"))
        with open(path, encoding="utf-8") as f:
            document = json.load(f)
        self.assertEqual([e["relative"] for e in document["analyses"]], ["exp_1", "exp_2", "exp_3"])
        meta = meta_project.read_meta_project(path)
        self.assertEqual(meta.paths, tuple(str(f) for f in self.folders))
        self.assertEqual(meta.active, 1)
        # Moved together with the folders: the relative paths find them.
        moved = self.root / "moved"
        shutil.copytree(self.parent, moved)
        meta = meta_project.read_meta_project(moved / "all.ecmmeta")
        self.assertEqual(meta.paths[0], str(moved / "exp_1"))
        # Moved away from them: the absolute paths do.
        shutil.copy(path, self.root / "away.ecmmeta")
        self.assertEqual(meta_project.read_meta_project(self.root / "away.ecmmeta").paths[2],
                         str(self.folders[2]))

    def test_unreadable_files_are_refused(self):
        bad = self.root / "bad.ecmmeta"
        bad.write_text("{not json")
        with self.assertRaisesRegex(ValueError, "Could not read"):
            meta_project.read_meta_project(bad)
        bad.write_text(json.dumps({"format": "something else"}))
        with self.assertRaisesRegex(ValueError, "not an ECM Tracker meta project"):
            meta_project.read_meta_project(bad)


class SessionMetaProjects(_Experiments):
    def saved_meta(self, active=1):
        """Three analyses, ``active`` tracked and saved, listed in ``<parent>/all.ecmmeta``."""
        session = Session()
        session.add_analyses(self.folders)
        session.switch_analysis(active)
        self.track(session)
        session.save_all_projects()
        return session, session.save_meta_project(self.parent / "all")

    def test_reopening_lists_everything_and_continues_with_the_active_one(self):
        session, path = self.saved_meta()
        self.assertEqual(session.meta_project_path, path)
        self.assertFalse(session.meta_project_changed)
        meta = meta_project.read_meta_project(path)
        self.assertEqual(meta.paths, tuple(str(f) for f in self.folders))  # folders, not projects
        self.assertEqual(meta.active, 1)
        points = session.n_points
        fresh = Session()
        with self.count_validations() as validations:
            indices = fresh.open_meta_project(path)
        self.assertEqual(indices, [0, 1, 2])
        self.assertEqual([i.label for i in fresh.analyses], ["exp_1", "exp_2", "exp_3"])
        self.assertEqual(fresh.active_analysis, 1)
        self.assertEqual(fresh.n_points, points)  # its project opened with the folder
        self.assertEqual(validations.call_count, 1)  # only the active one was decoded
        self.assertEqual(fresh.meta_project_path, path)
        self.assertFalse(fresh.meta_project_changed)

    def test_opening_closes_other_analyses_unless_kept(self):
        _, path = self.saved_meta()
        other = self.root / "other"
        shutil.copytree(self.folders[0], other)
        session = Session()
        session.add_analyses([other, self.folders[2]])
        session.switch_analysis(1)
        session.add_seeds([(20, 20)])  # unsaved work in an analysis the meta project lists
        self.assertEqual(session.meta_project_closes(path), [0])
        session.open_meta_project(path, keep_open=True)
        self.assertEqual([i.label for i in session.analyses], ["other", "exp_3", "exp_1", "exp_2"])
        self.assertTrue(session.meta_project_changed)  # "other" is not in it
        self.assertEqual(session.active_analysis, 3)
        session.open_meta_project(path)  # closes "other"; exp_3 keeps its unsaved seed
        self.assertEqual([i.label for i in session.analyses], ["exp_1", "exp_2", "exp_3"])
        self.assertTrue(session.analyses[2].unsaved)
        self.assertFalse(session.meta_project_changed)
        session.close_analysis(0)
        self.assertTrue(session.meta_project_changed)
        session.save_meta_project(path)
        self.assertEqual(len(meta_project.read_meta_project(path).paths), 2)

    def test_closing_the_active_analysis_when_opening(self):
        _, path = self.saved_meta(active=2)
        other = self.root / "other"
        shutil.copytree(self.folders[0], other)
        session = Session()
        session.open_directory(other)
        session.open_meta_project(path)
        self.assertEqual([i.label for i in session.analyses], ["exp_1", "exp_2", "exp_3"])
        self.assertEqual(session.active_analysis, 2)

    def test_missing_analyses_are_skipped_and_kept(self):
        _, path = self.saved_meta()
        shutil.rmtree(self.folders[0])
        session = Session()
        session.open_meta_project(path)
        self.assertEqual([i.label for i in session.analyses], ["exp_2", "exp_3"])
        self.assertEqual(session.meta_project_missing, (str(self.folders[0]),))
        session.save_meta_project(path)  # the missing one stays listed
        self.assertEqual(len(meta_project.read_meta_project(path).paths), 3)
        session.save_meta_project(self.root / "copy")  # but not in another meta project
        self.assertEqual(len(meta_project.read_meta_project(self.root / "copy.ecmmeta").paths), 2)
        for folder in self.folders[1:]:
            shutil.rmtree(folder)
        with self.assertRaisesRegex(SessionError, "None of the analyses"):
            Session().open_meta_project(path)

    def test_an_active_analysis_that_cannot_open_stays_listed(self):
        _, path = self.saved_meta()
        project = self.folders[1] / "exp_2.ecmproj"
        project.write_bytes(b"broken")
        session = Session()
        session.open_meta_project(path)
        self.assertEqual(len(session.analyses), 3)
        self.assertIsNone(session.active_analysis)
        self.assertTrue(session.analyses[1].error)

    def test_a_project_saved_elsewhere_is_listed_as_its_file(self):
        session = Session()
        session.open_directory(self.folders[0])
        session.add_seeds([(20, 20)])
        elsewhere = session.save_project(self.root / "elsewhere.ecmproj")
        session.save_meta_project(self.root / "all")
        meta = meta_project.read_meta_project(self.root / "all.ecmmeta")
        self.assertEqual(meta.paths, (elsewhere,))
        fresh = Session()
        fresh.open_meta_project(self.root / "all.ecmmeta")
        self.assertEqual(fresh.project_path, elsewhere)
        self.assertEqual(fresh.n_seeds, 1)

    def test_closing_every_analysis_forgets_it(self):
        session, _ = self.saved_meta()
        for _ in range(3):
            session.close_analysis(0)
        self.assertIsNone(session.meta_project_path)

    def test_the_meta_project_follows_renamed_folders(self):
        session, path = self.saved_meta()
        session.rename_analysis(0, "renamed")
        meta = meta_project.read_meta_project(path)
        self.assertEqual(meta.paths[0], str(self.parent / "renamed"))
        self.assertFalse(session.meta_project_changed)
        self.assertEqual(len(Session().open_meta_project(path)), 3)

    def test_recorded_and_replayed(self):
        _, path = self.saved_meta()
        session = Session()
        recorder = session.start_recording()
        session.open_meta_project(path)
        session.save_meta_project(self.root / "again")
        session.stop_recording()
        script = recorder.script()
        self.assertIn("session.open_meta_project(", script)
        self.assertIn(path, script)
        self.assertIn("session.save_meta_project(", script)
        os.remove(self.root / "again.ecmmeta")
        macro = self.root / "macro.py"
        macro.write_text(script, encoding="utf-8")
        replay = Session()
        run_script(str(macro), session=replay)
        self.assertEqual(replay.active_analysis, 1)
        self.assertTrue((self.root / "again.ecmmeta").is_file())


class WindowMetaProjects(_Experiments):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from app.gui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(close_discarding, window)
        return window

    def test_save_then_reopen_from_the_recent_menu(self):
        window = self.window()
        window._add_analyses(self.folders)
        window._switch_analysis(2)
        window.session.add_seeds([(20, 20)])
        target = str(self.parent / "experiments.ecmmeta")
        self.assertEqual(window._default_meta_dir(), str(self.parent))
        with patch.object(QFileDialog, "getSaveFileName", return_value=(target, "")) as chooser, \
                patch.object(QMessageBox, "question", return_value=Yes) as ask:
            self.assertTrue(window._save_meta_project())  # no meta project yet: asks where
        self.assertEqual(chooser.call_args.args[2], target)  # named after the parent folder
        self.assertIn("1 analysis has unsaved changes", ask.call_args.args[2])
        self.assertTrue((self.folders[2] / "exp_3.ecmproj").is_file())  # saved too
        self.assertEqual(window.analyses_card.title(), "Analyses — experiments")
        self.assertEqual(window._recent_meta(), [target])

        other = self.window()
        other._rebuild_recent_meta_menu()
        texts = [a.text() for a in other._recent_meta_menu.actions() if a.text()]
        self.assertEqual(texts, ["&1  experiments", "Clear Recent Meta Projects"])
        other._recent_meta_menu.actions()[0].trigger()
        self.assertEqual([i.label for i in other.session.analyses], ["exp_1", "exp_2", "exp_3"])
        self.assertEqual(other.session.active_analysis, 2)
        self.assertEqual(other.session.n_seeds, 1)

    def test_opening_asks_about_other_analyses(self):
        _, path = SessionMetaProjects.saved_meta(self)
        other = self.root / "other"
        shutil.copytree(self.folders[0], other)
        window = self.window()
        window._open_analysis(str(other))
        window.session.add_seeds([(20, 20)])
        with patch.object(type(window), "_ask_close_others", return_value=None):
            self.assertFalse(window._open_meta_project_file(path))  # cancelled
        self.assertEqual(len(window.session.analyses), 1)
        with patch.object(type(window), "_ask_close_others", return_value="close"), \
                patch.object(QMessageBox, "question", return_value=Cancel) as ask:
            self.assertFalse(window._open_meta_project_file(path))  # its unsaved work: cancelled
        self.assertIn("other", ask.call_args.args[2])
        with patch.object(type(window), "_ask_close_others", return_value="close"), \
                patch.object(QMessageBox, "question", return_value=Save):
            self.assertTrue(window._open_meta_project_file(path))
        self.assertTrue((other / "other.ecmproj").is_file())
        self.assertEqual([i.label for i in window.session.analyses], ["exp_1", "exp_2", "exp_3"])
        self.assertEqual(window.session.active_analysis, 1)

    def test_quitting_remembers_the_active_analysis(self):
        _, path = SessionMetaProjects.saved_meta(self)
        window = self.window()
        self.assertTrue(window._open_meta_project_file(path))
        window._switch_analysis(0)
        with patch.object(QMessageBox, "question") as ask:
            self.assertTrue(window.close())
        ask.assert_not_called()  # nothing added or closed
        self.assertEqual(meta_project.read_meta_project(path).active, 0)

    def test_quitting_after_adding_asks_to_update(self):
        _, path = SessionMetaProjects.saved_meta(self)
        other = self.root / "other"
        shutil.copytree(self.folders[0], other)
        window = self.window()
        window._open_meta_project_file(path)
        window._add_analyses([str(other)])
        window.show()
        with patch.object(QMessageBox, "question", return_value=Cancel):
            self.assertFalse(window.close())
        with patch.object(QMessageBox, "question", return_value=No):
            self.assertTrue(window.close())
        self.assertEqual(len(meta_project.read_meta_project(path).paths), 3)  # not updated
        window = self.window()
        window._open_meta_project_file(path)
        window._add_analyses([str(other)])
        with patch.object(QMessageBox, "question", return_value=Yes):
            self.assertTrue(window.close())
        self.assertEqual(len(meta_project.read_meta_project(path).paths), 4)

    def test_a_dropped_meta_project_opens(self):
        from app.gui.main_window import classify_drop
        _, path = SessionMetaProjects.saved_meta(self)
        self.assertEqual(classify_drop([path]), ("meta_project", path))
        window = self.window()
        window._open_path("meta_project", path)
        self.assertEqual(len(window.session.analyses), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
