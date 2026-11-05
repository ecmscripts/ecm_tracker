"""Regressions for whole-project review findings 1–8: durability, numerics, and GUI isolation."""
import csv
import builtins
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core import project_io, tracker_io
from app.scripting import Session
from tests.synthetic import make_sequence
from tests.windows import close_discarding


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecm-reliability-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"TRACKER_CONFIG_DIR": str(self.root / "config")})
        env.start()
        self.addCleanup(env.stop)

    def session(self, name="images", tracked=False):
        images = self.root / name
        if not images.exists():
            make_sequence(str(images), n_frames=4)
        session = Session()
        session.open_directory(images)
        session.set_roi_rectangle(60, 60, 220, 170)
        session.detect_corners(maxCorners=20)
        if tracked:
            session.track()
        return session


class Persistence(TemporaryCase):
    def test_cancel_restart_edit_save_reopen_export(self):
        from app.scripting.session import OperationCancelled

        s = self.session()
        with self.assertRaises(OperationCancelled):
            s.track(progress=lambda done, total: True)
        self.assertFalse(s.has_result)
        s.track()
        s.remove_points([0, 2])
        s.set_tracking_params(win_size=35)
        expected = s.result.coords_fw[:, s.active_mask].copy()
        path = s.save_project(self.root / "workflow.ecmproj")
        reopened = Session()
        reopened.open_project(path)
        self.assertFalse(reopened.has_unsaved_changes)
        self.assertEqual(reopened.tracking_params["win_size"], 35)
        np.testing.assert_array_equal(reopened.active_mask, s.active_mask)
        output, bounds, shape = reopened.export_npy(self.root / "coords.npy")
        self.assertEqual(shape, expected.shape)
        np.testing.assert_array_equal(np.load(output), expected)
        self.assertEqual(Path(bounds).read_text().strip(), "0 3")
        reopened.export_csv(self.root / "coords.csv")
        with (self.root / "coords.csv").open(newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual([row[0] for row in rows[1:]], [f"img_{i}.png" for i in range(4)])
        np.testing.assert_allclose(np.array([row[1:] for row in rows[1:]], float),
                                   expected.reshape(4, -1), atol=1e-4)

    def test_settings_changes_survive_parking_recovery_and_save_all(self):
        s = self.session()
        path = s.save_project(self.root / "work.ecmproj")
        revision = s.revision
        s.set_tracking_params(win_size=35)
        self.assertEqual(s.revision, revision)  # changing settings does not invalidate results
        self.assertTrue(s.has_unsaved_changes)
        s.checkpoint()
        [copy] = Path(s._storage()).glob("*.ecmproj")
        restored = Session()
        [index] = restored.recover_analyses([copy])
        restored.switch_analysis(index)
        self.assertTrue(restored.has_unsaved_changes)
        self.assertEqual(restored.tracking_params["win_size"], 35)
        other = self.session("other")
        s.open_directory(other.state.source_dir, new_analysis=True)
        self.assertTrue(s.analyses[0].unsaved)
        s.switch_analysis(0)
        self.assertTrue(s.has_unsaved_changes)
        self.assertEqual(s.tracking_params["win_size"], 35)
        s.save_all_projects()
        self.assertFalse(s.has_unsaved_changes)
        reopened = Session()
        reopened.open_project(path)
        self.assertEqual(reopened.tracking_params["win_size"], 35)
        self.assertFalse(reopened.has_unsaved_changes)

    def test_deleting_all_work_is_dirty_and_recoverable(self):
        for saved in (False, True):
            with self.subTest(saved=saved):
                s = self.session()
                if saved:
                    s.save_project(self.root / "work.ecmproj")
                s.clear_roi()
                self.assertEqual(s.n_seeds, 0)
                self.assertFalse(s.has_result)
                self.assertTrue(s.has_unsaved_changes)
                s.checkpoint()
                [copy] = Path(s._storage()).glob("*.ecmproj")
                restored = Session()
                [index] = restored.recover_analyses([copy])
                restored.switch_analysis(index)
                self.assertTrue(restored.has_unsaved_changes)
                self.assertEqual(restored.n_seeds, 0)
                self.assertEqual(restored.roi_corners, [])
                path = restored.save_project(self.root / "empty.ecmproj")
                reopened = Session()
                reopened.open_project(path)
                self.assertFalse(reopened.has_unsaved_changes)
                self.assertEqual(reopened.n_seeds, 0)
                reopened.set_grid_params(spacing_x=37)
                self.assertTrue(reopened.has_unsaved_changes)

    def test_reference_change_retains_dirty_state_across_switches(self):
        s = self.session(tracked=True)
        s.save_project(self.root / "work.ecmproj")
        s.set_frame_range(reference=1)
        self.assertTrue(s.has_unsaved_changes)
        other = self.session("other")
        s.open_directory(other.state.source_dir, new_analysis=True)
        s.switch_analysis(0)
        self.assertTrue(s.has_unsaved_changes)
        self.assertEqual(s.reference_index, 1)
        self.assertEqual(s.n_seeds, 0)

    def test_fresh_sequence_and_navigation_do_not_inherit_dirty_work(self):
        s = self.session()
        s.save_project(self.root / "work.ecmproj")
        s.set_current_frame(1)
        s.set_display_params(marker_size=7)
        self.assertFalse(s.has_unsaved_changes)
        s.open_directory(s.state.source_dir)
        s.set_roi_rectangle(60, 60, 220, 170)
        self.assertFalse(s.has_unsaved_changes)
        path = s.save_project_copy(self.root / "fresh.ecmproj")
        s.open_project(path, as_new=True)
        self.assertTrue(s.has_unsaved_changes)

    def test_tracker_transaction_does_not_clean_changes_made_during_commit(self):
        s = self.session()
        with s.save_trackers_transaction(self.root / "t.npz"):
            s.set_tracking_params(win_size=35)
        self.assertTrue(s.has_unsaved_changes)

    def test_mts_manifest_failure_preserves_live_work_and_recovery(self):
        from tests.test_mts_uniaxial import make_mts_experiment
        from plugins.mts_uniaxial import project_io as mts_io
        from plugins.mts_uniaxial.state import Step

        root = str(self.root / "experiment")
        make_mts_experiment(root, n_frames=4)
        s = Session()
        mts = s.plugin("mts_uniaxial")
        mts.load_experiment(root, resume=False)
        mts.set_reference(0)
        s.set_roi_rectangle(60, 60, 220, 170)
        s.detect_corners(maxCorners=20)
        s.checkpoint()
        [copy] = Path(s._storage()).glob("*.ecmproj")
        old_recovery = copy.read_bytes()
        save_manifest = mts_io.save_manifest
        calls = []

        def fail_track_commit(state):
            calls.append(state.completed_through)
            if state.completed_through == int(Step.TRACK):
                raise OSError("simulated manifest disk failure")
            return save_manifest(state)

        with patch.object(mts_io, "save_manifest", side_effect=fail_track_commit):
            s.track()
        self.assertIn(int(Step.TRACK), calls)
        self.assertTrue(s.has_result)
        self.assertTrue(s.has_unsaved_changes)
        self.assertEqual(copy.read_bytes(), old_recovery)
        self.assertEqual(mts.state.completed_through, int(Step.REFERENCE))
        tracker_path = Path(mts_io.project_dir(root)) / "trackers.npz"
        self.assertTrue(tracker_io.load_trackers(tracker_path)["has_result"])
        fresh = Session()
        fresh.plugin("mts_uniaxial").load_experiment(root, resume=True)
        self.assertFalse(fresh.has_result)  # an uncommitted artifact is never auto-resumed
        s.checkpoint()
        recovered = Session()
        recovered.open_project(copy, as_new=True)
        np.testing.assert_array_equal(recovered.result.coords_fw, s.result.coords_fw)
        s.track()  # retry succeeds and only now retires the recovery copy
        self.assertFalse(s.has_unsaved_changes)
        self.assertFalse(copy.exists())
        fresh.plugin("mts_uniaxial").load_experiment(root, resume=True)
        self.assertTrue(fresh.has_result)
        with patch.object(mts_io, "save_manifest", side_effect=fail_track_commit):
            s.remove_points([0])
        self.assertTrue(s.has_unsaved_changes)
        s.checkpoint()
        self.assertTrue(copy.exists())


class Numerics(TemporaryCase):
    def test_affine_lk_scores_and_bounds_describe_the_returned_warp(self):
        from app.core.trackers.lk_affine import AffineLucasKanade
        from app.core.trackers import icgn

        rng = np.random.default_rng(2)
        prev = cv2.GaussianBlur(rng.integers(20, 190, (140, 180), dtype=np.uint8), (9, 9), 2)
        cur = np.clip(prev.astype(float) + 60, 0, 255).astype("uint8")
        pts = np.array([[x, y] for y in range(25, 120, 15) for x in range(25, 160, 15)], float)
        algorithm = AffineLucasKanade()
        for interpolation in (0, 1):
            for normalize in (False, True):
                with self.subTest(interpolation=interpolation, normalize=normalize):
                    tracker = algorithm.start_pass(algorithm.defaults | dict(
                        normalize=normalize, max_iter=1, min_correlation=.75, interpolation=interpolation))
                    out, status, err = tracker(prev, cur, pts, np.ones(len(pts), bool))
                    rows = np.arange(len(pts))
                    warp = tracker._initial_warp(rows, out)
                    image = icgn.spline_coefficients(cur) if interpolation else cur.astype(np.float32).ravel()
                    g, inside = tracker._sample(image, rows, warp)
                    f = tracker._gather(rows)[0].astype(float)
                    f -= f.mean(axis=1, keepdims=True)
                    g = g.astype(float) - g.mean(axis=1, keepdims=True)
                    score = np.einsum("pn,pn->p", f, g) / (np.linalg.norm(f, axis=1) * np.linalg.norm(g, axis=1))
                    accepted = status == 1
                    self.assertTrue(accepted.any())
                    self.assertTrue(inside[accepted].all())
                    self.assertTrue((score[accepted] >= .75 - 1e-6).all())
                    np.testing.assert_allclose(err[accepted], np.maximum(0, 1-score[accepted]), atol=1e-6)

    def test_pressure_restores_both_ends_of_an_affine_fit(self):
        from plugins.pressure_strain.analysis import compute_principal_strains

        ref = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 7]], float)
        physical = np.array([[1.2, .12], [.05, .9]])
        corrections = np.array([[[1.1, .1], [.1, 1.]], [[1.2, -.1], [-.1, .9]]])
        residual = np.linalg.inv(corrections[1]) @ physical @ corrections[0]
        coords = np.array([ref, ref @ residual.T + [3, 7]])
        status = np.ones(coords.shape[:2], dtype=np.uint8)
        status[1, -1] = 0
        coords[1, -1] = [10000, -10000]  # failed tracks stay excluded
        original = coords.copy()
        series = compute_principal_strains(coords, status, alignment_affines=corrections)
        expected = np.linalg.svd(physical, compute_uv=False) - 1
        np.testing.assert_allclose([series.epsilon_1[1], series.epsilon_2[1]], expected, atol=1e-12)
        self.assertEqual(series.epsilon_1[0], 0)
        self.assertEqual(series.n_valid_points[1], 4)
        np.testing.assert_array_equal(coords, original)

    def test_pressure_pair_plot_and_export_restore_removed_scale(self):
        from tests.test_pressure_strain import _write_pressure, _logger_rows

        rng = np.random.default_rng(123)
        image = cv2.GaussianBlur(rng.integers(0, 256, (320, 420, 3), dtype=np.uint8), (5, 5), 1)
        physical = 1.1 * np.eye(2)
        center = np.array([209.5, 159.5])
        dest = cv2.warpAffine(image, np.column_stack((physical, center - physical @ center)), (420, 320))
        paths = [self.root / "Image_1791895394319.png", self.root / "Image_1791895395319.png"]
        for path, data in zip(paths, (image, dest)):
            self.assertTrue(cv2.imwrite(str(path), data))
        s = Session()
        s.open_image_pair(*paths, mode="scale", scale=1/1.1)
        h, w = s.image_size()
        s.set_roi_rectangle(40, 40, w-40, h-40)
        s.detect_corners(maxCorners=80)
        s.track()
        pressure = s.plugin("pressure_strain")
        sensor = self.root / "pressure.csv"
        _write_pressure(sensor, _logger_rows(1791895394.319, [0, 1000], [100, 200]))
        pressure.load_pressure(sensor)
        np.testing.assert_allclose(pressure.strains().epsilon_1, [0, .1], atol=.002)
        np.testing.assert_allclose(pressure.plot_series().strain, [0, .1], atol=.002)
        path = self.root / "strain.csv"
        pressure.export_csv(path)
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertAlmostEqual(float(rows[1]["strain"]), .1, delta=.002)
        self.assertEqual(json.loads(rows[0]["provenance_json"])["strain_coordinates"],
                         "alignment_scale_shear_restored")
        s.set_frame_range(reference=1)
        s.set_roi_rectangle(40, 40, w-40, h-40)
        s.detect_corners(maxCorners=80)
        s.track()
        np.testing.assert_array_equal(pressure.strains().epsilon_1, [0])


class MacroAndParser(TemporaryCase):
    def test_macro_preserves_partial_bound_edits(self):
        s = self.session()
        recorder = s.start_recording()
        s.set_frame_range(reference=1)
        s.set_frame_range(last=2)
        s.stop_recording()
        replay = self.session()
        exec(recorder.body(), {"session": replay})
        self.assertEqual((replay.reference_index, replay.last_index), (1, 2))
        self.assertEqual(replay.n_seeds, s.n_seeds)

    def test_macro_preserves_destructive_range_round_trip(self):
        s = self.session(tracked=True)
        recorder = s.start_recording()
        s.set_frame_range(last=2)
        s.set_frame_range(last=3)
        s.stop_recording()
        replay = self.session(tracked=True)
        exec(recorder.body(), {"session": replay})
        self.assertFalse(replay.has_result)
        self.assertEqual(replay.last_index, s.last_index)

    def test_truncated_image_row_is_rejected_with_line_number(self):
        from plugins.mts_uniaxial.parsers import parse_image_log

        path = self.root / "VDCCam.log"
        for middle in ("img_1.png", "img_1.png\t", "img_1.png\tbad"):
            with self.subTest(middle=middle):
                path.write_text("File\tTime [ms]\nimg_0.png\t0\n" + middle + "\nimg_2.png\t200\n")
                with self.assertRaisesRegex(ValueError, "row 3.*timestamp.*cannot be skipped"):
                    parse_image_log(path)
        path.write_text("File\tTime [ms]\nimg_0.png\t0\n# comment\n\nimg_2.png\t200\n")
        parsed = parse_image_log(path)
        self.assertEqual(parsed.filenames, ["img_0.png", "img_2.png"])

    def test_bad_mts_log_does_not_replace_the_active_experiment(self):
        from tests.test_mts_uniaxial import make_mts_experiment

        s = self.session(tracked=True)
        result, sequence = s.result, s.state.sequence
        root = str(self.root / "experiment")
        experiment = make_mts_experiment(root, n_frames=4)
        log = Path(experiment["log_path"])
        lines = log.read_text().splitlines()
        lines[4] = "img_1.png"
        log.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "timestamp"):
            s.plugin("mts_uniaxial").load_experiment(root, resume=False)
        self.assertIs(s.result, result)
        self.assertIs(s.state.sequence, sequence)


class GuiReliability(TemporaryCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from app.gui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.deleteLater)
        self.addCleanup(close_discarding, window)
        return window

    def test_script_save_failure_keeps_original_file_and_dirty_buffer(self):
        window = self.window()
        editor_window = window.scripting.ensure_editor()
        path = self.root / "script.py"
        original = b"print('original')\n"
        path.write_bytes(original)
        editor = editor_window.open_script(path)
        editor.setPlainText("print('replacement')\n")
        editor.document().setModified(True)
        for failure in ("fsync", "replace"):
            with self.subTest(failure=failure):
                with patch("app.core.atomic_io.os." + failure, side_effect=OSError("disk failure")), \
                        patch.object(QMessageBox, "critical") as error:
                    self.assertFalse(editor_window.save_editor(editor))
                error.assert_called_once()
                self.assertEqual(path.read_bytes(), original)
                self.assertTrue(editor.document().isModified())
                self.assertEqual(list(self.root.glob(".script.py-*")), [])
        self.assertTrue(editor_window.save_editor(editor))
        self.assertEqual(path.read_text(), "print('replacement')\n")
        self.assertFalse(editor.document().isModified())

    def test_partial_script_write_does_not_truncate_the_existing_file(self):
        window = self.window()
        editor_window = window.scripting.ensure_editor()
        path = self.root / "script.py"
        original = b"print('original work')\n"
        path.write_bytes(original)
        editor = editor_window.open_script(path)
        editor.setPlainText("print('replacement work')\n")
        editor.document().setModified(True)
        real_open, real_fdopen = builtins.open, os.fdopen

        @contextmanager
        def partial_write(handle):
            with handle:
                write = handle.write

                def fail(text):
                    write(text[:5])
                    raise OSError("disk full after partial write")

                with patch.object(handle, "write", side_effect=fail):
                    yield handle

        # Exercise the same disk-full failure for direct writes and atomic temporary writes.
        with patch("app.gui.scripting.editor.open", create=True,
                   side_effect=lambda *a, **kw: partial_write(real_open(*a, **kw))), \
                patch("app.core.atomic_io.os.fdopen",
                      side_effect=lambda *a, **kw: partial_write(real_fdopen(*a, **kw))), \
                patch.object(QMessageBox, "critical"):
            self.assertFalse(editor_window.save_editor(editor))
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(editor.document().isModified())
        self.assertEqual(list(self.root.glob(".script.py-*")), [])

    def test_auxiliary_dialogs_cannot_mutate_during_script_event_pumping(self):
        window = self.window()
        seeded = self.session()
        s = window.session
        s.adopt_sequence(seeded.state.sequence)
        s.set_seeds(seeded.seeds)
        s.track()
        s.remove_points([1])  # there is something for Cleanup's Undo to restore
        window._open_cleanup()
        window._open_point_manager()
        point = window._point_manager
        cleanup = window._cleanup_dialog
        manager = window.plugin_manager.open_manager()
        point.table.selectRow(0)
        mask = s.active_mask.copy()
        during = []

        def click():
            during.append((window.scripting.busy, point.isEnabled(), cleanup.isEnabled(), manager.isEnabled()))
            point.delete_btn.click()
            point.deleteRequested.emit()  # also protect a previously queued action
            cleanup.undoRequested.emit()
            cleanup.removeIncompleteRequested.emit()
            cleanup.applyRequested.emit()

        QTimer.singleShot(0, click)
        outcome = window.scripting.execute_source(
            "import time\nend = time.monotonic() + .15\nwhile time.monotonic() < end:\n    pass\n",
            "<dialog lock test>", channel="editor")
        self.assertTrue(outcome.ok, outcome.error)
        self.assertEqual(during, [(True, False, False, False)])
        np.testing.assert_array_equal(s.active_mask, mask)
        self.assertTrue(all(d.isEnabled() for d in (point, cleanup, manager)))
        point.table.selectRow(0)
        point.delete_btn.click()
        self.assertEqual(s.n_active, int(mask.sum()) - 1)

    def test_dialogs_opened_while_locked_stay_locked_and_pending_plugin_toggle_is_ignored(self):
        window = self.window()
        s = self.session()
        window.session.adopt_sequence(s.state.sequence)
        window.session.set_seeds(s.seeds)
        window.session.track()
        manager = window.plugin_manager.open_manager()
        item = manager.list.item(0)
        item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked
                           else Qt.CheckState.Checked)  # schedules a deferred plugin change
        with patch.object(window.plugin_manager, "set_enabled") as change:
            window.set_scripts_running(True)
            window._open_cleanup()
            window._open_point_manager()
            window.plugin_manager.open_manager()
            self.app.processEvents()
            change.assert_not_called()
        self.assertFalse(window._cleanup_dialog.isEnabled())
        self.assertFalse(window._point_manager.isEnabled())
        self.assertFalse(manager.isEnabled())
        window.set_scripts_running(False)
        self.assertTrue(manager.isEnabled())


if __name__ == "__main__":
    unittest.main()
