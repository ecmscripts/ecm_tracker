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


class PressureRestoreIsVerified(TemporaryCase):
    """CR-4: a reopened Pressure–Strain project never silently re-aligns different pressures."""

    START_MS = 1_768_467_600_000  # 2026-01-15 09:00 UTC, the first frame's capture time

    def pressure_project(self, local_names=False):
        import csv
        from datetime import datetime

        images = self.root / "images"
        paths = make_sequence(str(images), n_frames=6)
        for index, path in enumerate(paths):  # the camera names frames by their capture time
            stamp_ms = self.START_MS + 500 * index
            name = (datetime.fromtimestamp(stamp_ms / 1000).strftime("Image_%Y%m%d%H%M%S")
                    + f"{stamp_ms % 1000:03d}.png" if local_names else f"Image_{stamp_ms:016d}.png")
            os.replace(path, images / name)
        csv_path = self.root / "pressure.csv"
        start = self.START_MS / 1000 - 2 * 3600  # a log running 2 h before and after the frames
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Timestamp", "Arduino_ms", "Raw_mbar"])
            for minute in range(241):
                stamp = datetime.fromtimestamp(start + 60 * minute).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                writer.writerow([stamp, 60000 * minute, 1000 + minute])
        s = Session()
        s.open_directory(images)
        engine = s.plugin("pressure_strain")
        engine.load_pressure(csv_path)
        expected = engine.aligned.pressure_mbar.copy()
        return s.save_project(images / "pressure.ecmproj"), csv_path, expected

    def reopen(self, project):
        s = Session()
        warnings = []
        s.plugins.set_handlers(warning=lambda plugin_id, message: warnings.append(message))
        s.open_project(project)
        return s.plugin("pressure_strain"), warnings

    def test_unchanged_pressure_file_restores_the_same_pressures(self):
        project, _, expected = self.pressure_project()
        engine, warnings = self.reopen(project)
        self.assertEqual(warnings, [])
        np.testing.assert_array_equal(engine.aligned.pressure_mbar, expected)

    def test_changed_pressure_file_is_refused(self):
        project, csv_path, _ = self.pressure_project()
        text = csv_path.read_text(encoding="utf-8").replace(",1100\n", ",1999\n")
        csv_path.write_text(text, encoding="utf-8")  # one sample corrected after saving
        engine, warnings = self.reopen(project)
        self.assertFalse(engine.has_pressure)
        self.assertEqual(len(warnings), 1)
        self.assertIn("changed", warnings[0])

    def test_pressure_log_read_in_another_time_zone_is_refused(self):
        project, _, _ = self.pressure_project()
        with patch("plugins.pressure_strain.analysis.datetime", _OneHourEastDatetime):
            engine, warnings = self.reopen(project)
        self.assertFalse(engine.has_pressure, "the frames' pressures moved by one hour")
        self.assertEqual(len(warnings), 1)
        self.assertIn("time zone", warnings[0])

    def test_local_time_frame_names_follow_the_time_zone_with_the_log(self):
        project, _, expected = self.pressure_project(local_names=True)
        with patch("plugins.pressure_strain.analysis.datetime", _OneHourEastDatetime):
            engine, warnings = self.reopen(project)
        self.assertEqual(warnings, [])
        np.testing.assert_array_equal(engine.aligned.pressure_mbar, expected)


class MtsEnergyReferenceFailsLoudly(TemporaryCase):
    """CR-5: a failed elastic-energy fit is an error, not a reference at the window's start."""

    def experiment(self, hold=0):
        from tests.test_mts_uniaxial import _write_sensor, make_mts_experiment

        exp = make_mts_experiment(str(self.root / "experiment"), n_frames=10)
        if hold:  # the crop begins with a displacement hold before the loading ramp
            k = 520
            ramp = np.linspace(0.0, 2.0, k - hold)
            u = np.concatenate([np.zeros(hold), ramp])
            f = np.concatenate([np.zeros(hold), np.maximum(0.0, 3.0 * (ramp - 0.5))])
            _write_sensor(exp["sensor_file"], [np.linspace(0.0, 0.9, k), u, f, np.zeros(k), f],
                          ["Time", "Achse-2 Weg", "Achse-2 Kraft Filter", "Achse-4 Weg",
                           "Achse-4 Kraft Filter"], ["Sec", "mm", "N", "mm", "N"])
        engine = Session().plugin("mts_uniaxial")
        engine.load_experiment(exp["root"], resume=False)
        return engine

    def test_failed_fit_is_reported_and_sets_no_reference(self):
        import warnings
        from app.scripting.session import SessionError
        from plugins.mts_uniaxial.reference_algorithms import ELASTIC_ENERGY
        from plugins.mts_uniaxial.state import Step

        engine = self.experiment(hold=120)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(SessionError):
                engine.detect_reference(ELASTIC_ENERGY)  # default search window = whole crop
        self.assertFalse(engine.state.done(Step.REFERENCE))
        self.assertIsNone(engine.state.ref_sensor_index)

    def test_successful_fit_gives_the_same_reference_as_before(self):
        import warnings
        from plugins.mts_uniaxial import sync
        from plugins.mts_uniaxial.reference_algorithms import ELASTIC_ENERGY, elastic_energy_minimum

        engine = self.experiment()
        st = engine.state
        disp = sync.composite_displacement(st.sensor)[st.crop_start:st.crop_end + 1]
        force = sync.composite_force(st.sensor, st.force_channel)[st.crop_start:st.crop_end + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = elastic_energy_minimum(disp, force)
            engine.detect_reference(ELASTIC_ENERGY)
        self.assertEqual(st.ref_sensor_index, st.crop_start + expected)


class MtsResumeUsesTheSelectedFiles(TemporaryCase):
    """CR-6: resuming never silently swaps the files the user selected for the saved ones."""

    def experiment(self, sensor_name="specimen.dat"):
        import shutil
        from tests.test_mts_uniaxial import make_mts_experiment
        from plugins.mts_uniaxial.reference_algorithms import PREFORCE

        exp = make_mts_experiment(str(self.root / "experiment"), n_frames=10)
        if sensor_name != "specimen.dat":
            shutil.move(exp["sensor_file"], os.path.join(exp["root"], "mts", sensor_name))
        engine = Session().plugin("mts_uniaxial")
        engine.load_experiment(exp["root"], sensor=f"mts/{sensor_name}", resume=False)
        engine.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
        return exp

    def corrected_sensor(self, exp):
        """A corrected copy of the sensor file (forces doubled), as a user would select it."""
        with open(exp["sensor_file"], encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        rows = lines[:5]
        for line in lines[5:]:
            cells = line.split("\t")
            cells[2], cells[4] = f"{float(cells[2]) * 2:.6g}", f"{float(cells[4]) * 2:.6g}"
            rows.append("\t".join(cells))
        path = os.path.join(exp["root"], "mts", "specimen_corrected.dat")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(rows) + "\n")
        return path

    def test_resuming_with_another_selected_sensor_file_is_refused(self):
        from app.scripting.session import SessionError
        from plugins.mts_uniaxial.state import Step

        exp = self.experiment()
        self.corrected_sensor(exp)
        engine = Session().plugin("mts_uniaxial")
        with self.assertRaises(SessionError):
            engine.load_experiment(exp["root"], sensor="mts/specimen_corrected.dat", resume=True)
        self.assertFalse(engine.state.done(Step.LOAD))
        self.assertTrue(engine.load_experiment(exp["root"], sensor="mts/specimen.dat", resume=True))
        self.assertTrue(engine.load_experiment(exp["root"], resume=True))  # the saved files
        self.assertEqual(os.path.normcase(engine.state.sensor_file), os.path.normcase(
            os.path.normpath(exp["sensor_file"])))

    def test_project_with_a_custom_sensor_file_resumes_without_the_default_one(self):
        exp = self.experiment(sensor_name="run1.dat")
        engine = Session().plugin("mts_uniaxial")
        self.assertTrue(engine.load_experiment(exp["root"], resume=True))
        self.assertTrue(engine.state.sensor_file.endswith("run1.dat"))

    def test_window_shows_the_files_a_resume_uses(self):
        from app.plugins import PluginContext
        from plugins.mts_uniaxial.window import MtsUniaxialWindow
        from tests.windows import close_discarding
        from app.gui.main_window import MainWindow

        exp = self.experiment(sensor_name="run1.dat")
        _app()
        window = MainWindow()
        self.addCleanup(close_discarding, window)
        plugin = MtsUniaxialWindow(PluginContext(window, "mts_uniaxial"), window.session.plugin("mts_uniaxial"))
        self.addCleanup(plugin.close)
        plugin._set_root_candidate(exp["root"])
        self.assertEqual(os.path.normpath(plugin.sensor_edit.text()), os.path.normpath("mts/run1.dat"))
        self.assertEqual(os.path.normpath(plugin.images_edit.text()), "veddac")


class MtsWindowNeverDestroysByAccident(TemporaryCase):
    """CR-7 / CR-8: dismissing a question or scrolling the MTS window never discards work."""

    def tracked_experiment(self):
        from app.gui.main_window import MainWindow
        from app.plugins import PluginContext
        from plugins.mts_uniaxial.reference_algorithms import PREFORCE
        from plugins.mts_uniaxial.window import MtsUniaxialWindow
        from tests.test_mts_uniaxial import make_mts_experiment
        from tests.windows import close_discarding

        app = _app()
        window = MainWindow()
        self.addCleanup(close_discarding, window)
        exp = make_mts_experiment(str(self.root / "experiment"), n_frames=10)
        engine = window.session.plugin("mts_uniaxial")
        engine.load_experiment(exp["root"], resume=False)
        engine.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
        window.session.set_roi_rectangle(60, 50, 240, 180)
        window.session.detect_corners(maxCorners=60)
        window.session.track()
        plugin = MtsUniaxialWindow(PluginContext(window, "mts_uniaxial"), engine)
        self.addCleanup(plugin.close)
        self.addCleanup(plugin.dispose)
        plugin.show()
        app.processEvents()
        return window, plugin, exp

    def saved_files(self, exp):
        from plugins.mts_uniaxial import project_io

        folder = project_io.project_dir(exp["root"])
        return {name: os.path.isfile(os.path.join(folder, name))
                for name in ("trackers.npz", "reference.json")}

    def test_escape_on_the_resume_question_changes_nothing(self):
        from PySide6.QtCore import QTimer, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QMessageBox
        from plugins.mts_uniaxial.state import Step

        window, plugin, exp = self.tracked_experiment()
        self.assertEqual(self.saved_files(exp), {"trackers.npz": True, "reference.json": True})
        seen = []

        def answer():
            box = QApplication.activeModalWidget()
            if not isinstance(box, QMessageBox):
                QTimer.singleShot(20, answer)
                return
            # Recognized by its text: macOS drops message-box titles (windowTitle() is empty).
            resume = "project already exists in this folder" in box.text()
            seen.append("resume" if resume else box.text())
            if resume:
                QTest.keyClick(box, Qt.Key.Key_Escape)  # the user means "never mind"
            else:  # an unsaved-work question first: go on to the resume question
                box.button(QMessageBox.StandardButton.Discard).click()
                QTimer.singleShot(20, answer)

        plugin._set_root_candidate(exp["root"])
        QTimer.singleShot(50, answer)
        plugin._on_load()
        self.assertIn("resume", seen)
        self.assertEqual(self.saved_files(exp), {"trackers.npz": True, "reference.json": True})
        self.assertTrue(window.session.has_result)
        self.assertTrue(plugin.engine.state.done(Step.TRACK))

    def test_scrolling_the_window_over_its_fields_changes_nothing(self):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QApplication

        window, plugin, exp = self.tracked_experiment()
        st = plugin.engine.state
        before = (st.ref_image_global, st.force_channel, st.crop_start, st.crop_end, st.offset_ms)
        # One notch over each field, as when scrolling the long panel with the mouse wheel.
        for widget in (plugin.ref_spin, plugin.force_box, plugin.offset_spin, plugin.crop_range,
                       plugin.search_range, plugin.axis_angle):
            for notches in (1, -1):
                position = QPointF(widget.width() / 2, widget.height() / 2)
                event = QWheelEvent(position, QPointF(widget.mapToGlobal(position.toPoint())),
                                    QPoint(0, 0), QPoint(0, 120 * notches), Qt.MouseButton.NoButton,
                                    Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
                QApplication.sendEvent(widget, event)
                _app().processEvents()
        self.assertEqual((st.ref_image_global, st.force_channel, st.crop_start, st.crop_end,
                          st.offset_ms), before)
        self.assertTrue(window.session.has_result)
        self.assertEqual(self.saved_files(exp), {"trackers.npz": True, "reference.json": True})


class MtsFolderWorkSurvivesAnOlderProject(TemporaryCase):
    """CR-9: an analysis restored from an older .ecmproj never overwrites or deletes the newer
    MTS work kept in the experiment folder."""

    def setUp(self):
        super().setUp()
        from tests.test_mts_uniaxial import make_mts_experiment
        from plugins.mts_uniaxial.reference_algorithms import PREFORCE

        self.exp = make_mts_experiment(str(self.root / "experiment"), n_frames=10)
        root = self.exp["root"]
        older = Session()  # A: tracked and saved as an ECM Tracker project
        engine = older.plugin("mts_uniaxial")
        engine.load_experiment(root, resume=False)
        engine.detect_reference(PREFORCE, search=(20, 150), preforce=0.2)
        older.set_roi_rectangle(60, 50, 240, 180)
        older.detect_corners(maxCorners=60)
        older.track()
        self.project = older.save_project(older.default_project_path())
        newer = Session()  # B: later work in the folder project only (never saved as .ecmproj)
        engine = newer.plugin("mts_uniaxial")
        engine.load_experiment(root, resume=True)
        engine.set_crop(30, engine.state.sensor.n_samples - 40)
        engine.set_reference(4)
        newer.set_roi_rectangle(60, 50, 240, 180)
        newer.detect_corners(maxCorners=60)
        newer.track()

    def folder(self):
        from plugins.mts_uniaxial import project_io

        folder = project_io.project_dir(self.exp["root"])
        with open(os.path.join(folder, project_io.MANIFEST), encoding="utf-8") as handle:
            manifest = handle.read()
        trackers = os.path.join(folder, "trackers.npz")
        with open(trackers, "rb") as handle:
            return manifest, handle.read()

    def test_older_project_leaves_the_folder_project_untouched(self):
        from app.scripting.session import SessionError

        before = self.folder()
        s = Session()
        warnings = []
        s.plugins.set_handlers(warning=lambda plugin_id, message: warnings.append(message))
        s.open_project(self.project)
        engine = s.plugin("mts_uniaxial")
        self.assertEqual(len(warnings), 1, "the user is told the folder is left alone")
        engine.set_specimen(11.0, 0.5)  # a parameter: kept in this analysis only
        self.assertEqual(engine.state.material_width, 11.0)
        with self.assertRaises(SessionError):  # steps and exports would write into the folder
            engine.set_offset(5.0)
        with self.assertRaises(SessionError):
            engine.export_measures()
        s.detect_corners(maxCorners=40)  # discards A's result: the folder's B tracking stays
        self.assertEqual(self.folder(), before)

    def test_project_matching_the_folder_still_writes_to_it(self):
        from plugins.mts_uniaxial import project_io

        s = Session()  # B is resumed and saved: the folder project is this analysis's own
        engine = s.plugin("mts_uniaxial")
        engine.load_experiment(self.exp["root"], resume=True)
        project = s.save_project(self.root / "newer.ecmproj")
        reopened = Session()
        warnings = []
        reopened.plugins.set_handlers(warning=lambda plugin_id, message: warnings.append(message))
        reopened.open_project(project)
        engine = reopened.plugin("mts_uniaxial")
        self.assertEqual(warnings, [])
        engine.set_specimen(12.0, 0.5)
        self.assertEqual(project_io.load_project(self.exp["root"]).material_width, 12.0)


class UnicodeImagePaths(TemporaryCase):
    """High finding H-1 (fixed): images in folders or files with non-ASCII names load."""

    def write(self, path, image, extension=".png"):
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(extension, image)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())  # not cv2.imwrite: it shares the ANSI path problem

    def test_sequence_and_pair_in_non_ascii_folders_load(self):
        rng = np.random.default_rng(1)
        frames = [rng.integers(0, 255, (24, 32, 3), dtype=np.uint8) for _ in range(2)]
        folder = self.root / "Müller_10µm" / "細胞"
        for index, frame in enumerate(frames):
            self.write(folder / f"bild_{index}_ä.png", frame)
        s = Session()
        self.assertEqual(s.open_directory(folder), 2)
        np.testing.assert_array_equal(s.frame(1), frames[1])
        pair = Session()
        pair.open_image_pair(folder / "bild_0_ä.png", folder / "bild_1_ä.png")
        self.assertEqual(pair.n_images, 2)

    def test_decoding_is_unchanged_for_every_supported_format(self):
        import cv2
        from app.core.image_sequence import ImageSequence, _normalize_to_bgr_u8

        rng = np.random.default_rng(2)
        images = {".png": rng.integers(0, 65535, (20, 30), dtype=np.uint16),
                  ".tif": rng.integers(0, 255, (20, 30, 3), dtype=np.uint8),
                  ".bmp": rng.integers(0, 255, (20, 30), dtype=np.uint8),
                  ".jpg": rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)}
        for extension, image in images.items():
            path = self.root / "ascii" / f"frame{extension}"
            self.write(path, image, extension)
            expected = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # the previous decoder
            sequence = ImageSequence([str(path)])
            np.testing.assert_array_equal(sequence.load_bgr(0), _normalize_to_bgr_u8(expected))

    def test_unreadable_files_raise_with_their_path(self):
        from app.core.image_sequence import ImageSequence

        empty = self.root / "leer_ü.png"
        empty.write_bytes(b"")
        corrupt = self.root / "kaputt_ü.png"
        corrupt.write_bytes(b"not an image")
        for path in (empty, corrupt, self.root / "fehlt_ü.png"):
            with self.assertRaises(OSError) as raised:
                ImageSequence([str(path)]).load_bgr(0)
            self.assertIn(path.name, str(raised.exception))


def _one_hour_east():
    from datetime import datetime

    class OneHourEast(datetime):
        """Local wall-clock times as read on a computer one time zone further east."""

        def timestamp(self):
            return super().timestamp() - 3600.0

    return OneHourEast


_OneHourEastDatetime = _one_hour_east()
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
