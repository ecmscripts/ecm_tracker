"""Checks for trying tracker settings on a few points: app.core.probe, session.preview_track and
the Tracker Lab window.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_tracker_lab
The probe and Session checks are Qt-free; the window checks build a real MainWindow.
"""
import os
import tempfile
import threading
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import cv2
import numpy as np

from app.core import probe, trackers
from app.core.image_sequence import ImageSequence, discover
from app.core.tracking import track
from app.scripting import Session
from app.scripting.session import OperationCancelled, SessionError
from tests.test_recovery import HIDDEN, N_FRAMES, _frames, _matrix, _on_disk, _params
from tests.test_trackers import _same_result
from tests.windows import close_discarding

_APP = None


# ------------------------------------------------------------------ choosing probes
def test_probes_are_spread_and_include_the_troubled_points():
    ys, xs = np.mgrid[0:100:10, 0:200:10]
    points = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
    chosen = probe.pick_probes(points, 12)
    assert len(chosen) == 12 and len(set(chosen.tolist())) == 12 and list(chosen) == sorted(chosen)
    assert np.array_equal(chosen, probe.pick_probes(points, 12))  # deterministic
    # Spread: every point of the grid is near some probe, and the corners are taken.
    nearest = np.linalg.norm(points[:, None] - points[chosen][None], axis=2).min(axis=1)
    assert nearest.max() < 60
    corners = {0, 19, 180, 199}
    assert len(corners & set(chosen.tolist())) >= 3
    assert len(probe.pick_probes(points, 1000)) == len(points)  # never more than there are
    assert list(probe.pick_probes(points[:1], 5)) == [0]
    assert len(probe.pick_probes(np.zeros((0, 2)), 5)) == 0
    assert len(probe.pick_probes(np.zeros((7, 2)), 4)) == 4  # coincident points: no repeats
    for bad in (0, -3, 2.5, True, None):
        try:
            probe.pick_probes(points, bad)
        except ValueError:
            continue
        raise AssertionError(f"count={bad!r} must be rejected")

    # With a result, a third of the probes are its worst points: lost ones, then large FB errors.
    frames, seeds, _ = _frames()
    result = track(frames, 0, N_FRAMES - 1, seeds, _params("lk_affine"), method="lk_affine")
    lost = np.flatnonzero(result.status_fw[-1] == 0)
    assert lost.size >= 4
    chosen = probe.pick_probes(seeds, 12, result=result)
    assert len(set(chosen.tolist()) & set(lost.tolist())) >= 4
    assert len(chosen) == 12
    active = np.ones(len(seeds), dtype=bool)
    active[lost] = False  # removed points are not "troubled" any more
    calm = probe.pick_probes(seeds, 12, result=result, active=active)
    assert len(set(calm.tolist()) & set(lost.tolist())) < 4
    # A result of other points (another seed set) is ignored rather than misread.
    assert np.array_equal(probe.pick_probes(seeds[:20], 6, result=result), probe.pick_probes(seeds[:20], 6))


# ------------------------------------------------------------------ the frame store
class _Counting:
    def __init__(self, frames):
        self.frames, self.loads = frames, []

    def __len__(self):
        return len(self.frames)

    def load_gray(self, index):
        self.loads.append(index)
        return self.frames[index]


def test_frame_store_decodes_each_frame_once():
    frames, seeds, _ = _frames(hidden=())
    source = _Counting(frames)
    store = probe.FrameStore(source)
    assert len(store) == N_FRAMES
    params = _params("lk_affine")
    first = probe.run_probe(store, 0, N_FRAMES - 1, seeds[:6], "lk_affine", params)
    assert sorted(source.loads) == list(range(N_FRAMES)) and store.decoded == N_FRAMES
    assert store.holds(0, N_FRAMES - 1) and store.decode_seconds >= 0
    again = probe.run_probe(store, 0, N_FRAMES - 1, seeds[:6], "lk_affine", dict(params, win_size=17))
    assert len(source.loads) == N_FRAMES  # nothing decoded for the second settings
    assert first.shape_fw is not None and again.win_size == 17
    assert not store.load_gray(3).flags.writeable
    # Exactly the full pipeline on these frames (the store only keeps them).
    direct = track(frames, 0, N_FRAMES - 1, seeds[:6], params, method="lk_affine")
    assert _same_result(first, direct)

    # Beyond its budget the store keeps the most recent frames and decodes the others again.
    small = _Counting(frames)
    tight = probe.FrameStore(small, budget=3 * frames[0].nbytes)
    for index in (0, 1, 2, 3, 0):
        tight.load_gray(index)
    assert small.loads == [0, 1, 2, 3, 0] and not tight.holds(0, 3) and tight.holds(2, 3)

    # Two threads never decode at the same time (an abandoned run and its successor).
    busy, overlaps = [0], []

    class Slow(_Counting):
        def load_gray(self, index):
            busy[0] += 1
            overlaps.append(busy[0])
            value = super().load_gray(index)
            busy[0] -= 1
            return value

    shared = probe.FrameStore(Slow(frames), budget=1)
    threads = [threading.Thread(target=lambda: [shared.load_gray(i) for i in range(N_FRAMES)])
               for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert max(overlaps) == 1


# ------------------------------------------------------------------ what a probe shows
def test_summary_and_explanations():
    frames, seeds, _ = _frames()
    plain = probe.run_probe(frames, 0, N_FRAMES - 1, seeds, "lk_affine", _params("lk_affine"))
    found = probe.run_probe(frames, 0, N_FRAMES - 1, seeds, "lk_affine", _params("lk_affine", recover=True))
    before, after = probe.summarize(plain, 1.5), probe.summarize(found)
    lost = int((plain.status_fw[-1] == 0).sum())
    assert before.n_points == len(seeds) and before.n_frames == N_FRAMES and before.seconds == 1.5
    assert before.lost == lost > 0 and before.valid_last == len(seeds) - lost
    assert before.complete == before.valid_last and before.recovered == 0
    assert after.lost == 0 and after.recovered == lost and after.complete < after.valid_last
    assert after.valid_share > before.valid_share and np.isfinite(after.fb_median) and after.seconds is None

    hidden = int(np.flatnonzero(plain.status_fw[-1] == 0)[0])
    kept = int(np.flatnonzero(plain.status_fw.all(axis=0))[0])
    assert probe.explain(plain, kept) == "Tracked on every frame."
    text = probe.explain(plain, hidden)
    assert text.startswith(f"Lost at frame {HIDDEN[0]}: ") and "Found again" not in text
    if plain.loss_reason_fw[hidden] == trackers.LOW_SCORE:
        assert "correlated only" in text and "(the minimum is 0.75)" in text
    again = probe.explain(found, hidden)
    count = int(found.recovered_fw[:, hidden].sum())
    assert f"Found again on {count} later frame" in again and "without a position" in again
    assert "no valid position on the last frame" in probe.backward_note(plain, hidden)
    assert probe.backward_note(plain, kept) == "" and probe.backward_note(found, kept) == ""
    assert probe.score_limit({"min_zncc": 0.7}) == 0.7 and probe.score_limit({"win_size": 21}) is None

    # A rough time for the whole point set: in proportion for the per-point algorithms.
    assert probe.estimate_full_run(2.0, 0.5, 10, 1000, "dic", workers=1) == 150.0
    assert probe.estimate_full_run(2.0, 0.5, 10, 1000, "dic", workers=5) == 30.0
    assert probe.estimate_full_run(2.0, 0.5, 10, 1000, "lk") == 1.5  # per frame, not per point
    assert probe.estimate_full_run(0.2, 0.5, 10, 1000, "dic", workers=1) == 0.0


def test_patches_stand_still_when_the_track_is_right():
    frames, seeds, truth = _frames(hidden=())
    t, k = 8, 22
    half = probe.patch_half(21)
    assert half == 21 and probe.patch_half(3) == probe.PATCH_MIN_HALF and probe.patch_half(999) == probe.PATCH_MAX_HALF
    reference, current, difference = probe.patches(frames[0], frames[t], seeds[k], truth[t, k], _matrix(t), half)
    assert reference.shape == current.shape == difference.shape == (2 * half + 1,) * 2
    assert reference.dtype == np.uint8 and difference.dtype == np.float32
    inner = (slice(6, -6),) * 2
    assert difference[inner].mean() < 0.15, difference[inner].mean()  # the same material
    # Without the deformation only the shift is undone, and a wrong position shows at once.
    shifted = probe.patches(frames[0], frames[t], seeds[k], truth[t, k], None, half)[2]
    wrong = probe.patches(frames[0], frames[t], seeds[k], truth[t, k] + [6.0, 4.0], _matrix(t), half)[2]
    assert shifted[inner].mean() > 1.5 * difference[inner].mean()
    assert wrong[inner].mean() > 4 * difference[inner].mean()
    # Unknown (NaN) or degenerate shapes fall back to the identity instead of failing.
    for shape in (np.full((2, 2), np.nan), np.zeros((2, 2))):
        assert np.array_equal(probe.patches(frames[0], frames[t], seeds[k], truth[t, k], shape, half)[1],
                              probe.patches(frames[0], frames[t], seeds[k], truth[t, k], None, half)[1])
    flat = np.full_like(frames[0], 90)
    assert not probe.patches(flat, flat, seeds[k], seeds[k], None, half)[2].any()
    # Near the border the patch is padded, not an error.
    assert probe.patches(frames[0], frames[t], [1.0, 1.0], [2.0, 3.0], None, half)[0].shape == (2 * half + 1,) * 2

    # Cutting the patches from crops around the point gives the same images.
    class Bgr:
        def load_bgr(self, index):
            return cv2.cvtColor(frames[index], cv2.COLOR_GRAY2BGR)

    start, now = seeds[k].astype(np.float64), truth[t, k]
    a, origin = probe.gray_around(Bgr(), 0, start, probe.patch_reach(half))
    b, offset = probe.gray_around(Bgr(), t, now, probe.patch_reach(half, _matrix(t)))
    assert a.shape[0] < frames[0].shape[0] and b.shape[1] < frames[0].shape[1]
    cropped = probe.patches(a, b, start - origin, now - offset, _matrix(t), half)
    assert np.array_equal(cropped[0], reference) and np.array_equal(cropped[1], current)
    corner, where = probe.gray_around(Bgr(), 0, [0.5, 199.0], 10.0)
    assert where == (0, 189) and corner.shape == (11, 12)


# ------------------------------------------------------------------ the session
def _session():
    frames, seeds, truth = _frames()
    session = Session()
    session.open_directory(_on_disk(frames))
    session.set_seeds(seeds)
    return session, seeds, truth


def test_preview_tracks_a_few_points_and_changes_nothing():
    session, seeds, _ = _session()
    try:
        Session().probe_points()
    except SessionError:
        pass
    else:
        raise AssertionError("probing needs a sequence")
    session.set_tracking_method("lk_affine", win_size=21)
    indices = session.probe_points(10)
    assert len(indices) == 10 and np.array_equal(indices, session.probe_points(10))
    revision, settings = session.revision, session.state.settings_revision
    params = dict(session.tracking_params)
    recorder = session.start_recording()
    preview = session.preview_track(indices)
    assert preview.n_points == 10 and preview.n_frames == N_FRAMES and preview.shape_fw is not None
    assert np.array_equal(preview.coords_fw[0], seeds[indices])
    other = session.preview_track(indices, method="dic", subset_radius=10, recover=True)
    assert other.tracking_method == "dic" and other.tracking_params["recover"] is True
    # Nothing changed and nothing was recorded: a preview is a read.
    assert session.result is None and session.tracking_method == "lk_affine"
    assert dict(session.tracking_params) == params and session.state.tracking_params_for("dic")["subset_radius"] == 15
    assert (session.revision, session.state.settings_revision) == (revision, settings)
    assert not session.has_unsaved_changes or session.n_seeds  # seeds alone are the unsaved work
    script = recorder.script()
    assert "session." not in script.split("session = get_session()", 1)[1], script
    session.stop_recording()

    # What the preview says about a point is what the full run does to it.
    full = session.track()
    assert np.allclose(full.coords_fw[:, indices], preview.coords_fw, atol=1e-3)
    assert np.array_equal(full.status_fw[:, indices], preview.status_fw)
    assert np.array_equal(full.loss_reason_fw[indices], preview.loss_reason_fw)
    # With a result, the default probes include its lost points.
    default = session.probe_points()
    lost = np.flatnonzero(full.status_fw[-1] == 0)
    assert len(default) == 24 and len(set(default.tolist()) & set(lost.tolist())) >= 4
    assert session.preview_track().n_points == 24

    for bad, error in (([999], IndexError), ([-1], IndexError), ([1, 1], ValueError),
                       ([], ValueError), ([1.5], ValueError)):
        try:
            session.preview_track(bad)
        except error:
            continue
        raise AssertionError(f"points={bad!r} must raise {error.__name__}")
    for kwargs, error in ((dict(win_size=1), ValueError), (dict(nonsense=3), TypeError),
                          (dict(method="none"), ValueError)):
        try:
            session.preview_track(indices, **kwargs)
        except error:
            continue
        raise AssertionError(f"{kwargs} must raise {error.__name__}")
    try:
        session.preview_track(indices, progress=lambda done, total: True)
    except OperationCancelled:
        pass
    else:
        raise AssertionError("a cancelled preview must say so")
    assert _same_result(session.result, full)  # still the full run's result
    session.clear_seeds()
    try:
        session.preview_track()
    except SessionError:
        pass
    else:
        raise AssertionError("a preview needs seed points")


def test_preview_reads_the_normalized_frames():
    frames, seeds, _ = _frames(hidden=())
    dimmed = [np.clip(f.astype(np.float32) * (1.0 - 0.04 * t), 0, 255).astype(np.uint8)
              for t, f in enumerate(frames)]
    session = Session()
    session.open_directory(_on_disk(dimmed))
    session.set_seeds(seeds)
    session.set_tracking_method("lk", win_size=21)
    indices = session.probe_points(8)
    raw = session.preview_track(indices)
    session.set_normalization((20, 20, 220, 160), "gain")
    evened = session.preview_track(indices)
    assert not np.array_equal(raw.coords_fw, evened.coords_fw)  # other pixels were tracked
    full = session.track()
    assert np.array_equal(full.coords_fw[:, indices], evened.coords_fw)


# ---------------------------------------------------------------------- the window
def _window(background=False, seeds=True):
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui import main_window
    from app.gui.main_window import MainWindow
    from app.gui.tracker_lab import TrackerLabDialog

    frames, points, truth = _frames()
    window = MainWindow()
    window.resize(1100, 760)
    window.show()
    window.session.open_directory(_on_disk(frames))
    if seeds:
        window.session.set_seeds(points)
    window.session.set_tracking_method("lk_affine", win_size=21)
    with patch.object(main_window, "TrackerLabDialog",
                      lambda parent: TrackerLabDialog(parent, background=background)):
        window._open_tracker_lab()
    _APP.processEvents()
    return window, window._tracker_lab, points


def _settle(lab):
    """Let a pending run start and finish (the debounce timer, the thread, its queued signals)."""
    for _ in range(400):
        if lab._timer.isActive():
            lab._schedule(now=True)
        lab.wait(30)
        _APP.processEvents()
        if not lab.busy():
            return
    raise AssertionError("the probes never finished")


def test_lab_previews_a_draft_and_applies_it():
    from PySide6.QtWidgets import QTableWidgetItem

    window, lab, seeds = _window()
    try:
        assert window.tracker_lab_action.isEnabled() and window._tracker_lab is lab
        window._open_tracker_lab()  # again: the same window comes to the front
        assert window._tracker_lab is lab
        probes = lab.probes()
        assert len(probes) == 24 and np.array_equal(probes, window.session.probe_points(24))
        _settle(lab)
        applied = lab.result("applied")
        assert applied is not None and lab.result("draft") is applied and lab.is_applied()
        assert applied.n_points == 24 and np.array_equal(applied.coords_fw[0], seeds[probes])
        assert not lab.apply_btn.isEnabled() and lab.run_btn.isEnabled()
        assert lab.status_label.text() == "These are the applied settings."
        lost = np.flatnonzero(applied.status_fw[-1] == 0)
        assert lost.size >= 2
        assert lab.summary.item(0, 1).text() == f"{24 - lost.size} of 24"
        assert lab.summary.item(0, 0).text() == "Applied: Affine Lucas-Kanade"
        assert lab.summary.item(1, 0).text() == "Draft: same as applied"
        assert lab.table.rowCount() == 24
        assert lab.table.item(int(lost[0]), 1).text() == f"lost at {HIDDEN[0]}"
        assert lab.table.item(int(lost[0]), 4).text().startswith(f"Lost at frame {HIDDEN[0]}")
        assert "usually recovers more" not in lab.estimate_label.text()

        # Changing a value tracks the probes again with the draft; the session is untouched.
        recorder = window.session.start_recording()
        lab.form.field("recover").setChecked(True)
        assert lab.busy() and not lab.is_applied() and lab.apply_btn.isEnabled()
        assert lab.status_label.text() == "Tracking the probes…"
        _settle(lab)
        draft = lab.result("draft")
        assert draft is not applied and draft.has_recovered and draft.status_fw[-1].all()
        assert lab.result("applied") is applied  # not tracked again: it was kept
        assert window.session.tracking_params["recover"] is False and window.state.result is None
        assert lab.status_label.text() == "Preview, not applied yet."
        assert lab.summary.item(1, 1).text() == "24 of 24" and lab.summary.item(1, 3).text() == str(lost.size)
        assert lab.summary.item(1, 0).text() == "Draft: Affine Lucas-Kanade"
        assert lab.table.item(int(lost[0]), 2).text().startswith("recovered on ")
        assert f"all {len(seeds)} points" in lab.estimate_label.text()
        # Recovery starts from tracked neighbours, and only the probes are tracked here: the
        # window says that a full run finds more.
        assert "usually recovers more" in lab.estimate_label.text()

        # The selected probe: a sentence, the patches, the curves; a click on the chart
        # goes to that frame.
        lab.select_probe(int(lost[0]))
        assert lab.selected_seed() == int(probes[lost[0]])
        assert f"Probe {int(probes[lost[0]])}: Lost at frame {HIDDEN[0]}" in lab.detail_label.text()
        assert "Found again" in lab.detail_label.text()
        window.session.set_current_frame(HIDDEN[1] + 1)
        _APP.processEvents()
        assert lab.patch_view._images is not None and "Found again on this frame" in lab.patch_view._note
        window.session.set_current_frame(HIDDEN[0])
        assert lab.patch_view._note.startswith("No valid position") or lab.patch_view._note.startswith("Found again")
        window.session.set_current_frame(1)
        assert lab.patch_view._note.startswith("Tracked on this frame")
        assert lab.chart._count == N_FRAMES and lab.chart._lost_at == HIDDEN[0]
        assert len(lab.chart._lanes) == 2 and len(lab.chart._lanes[0][1]) == 2  # applied + draft
        assert abs(lab.chart._lanes[0][2] - 0.25) < 1e-9  # the limit: 1 - minimum correlation
        lab.chart.frameRequested.emit(6)
        assert window.session.current_index == 6
        for widget in (lab, lab.patch_view, lab.chart, window.canvas):
            assert not widget.grab().isNull()

        # Going back to settings tried before is instant: their result was kept.
        lab.form.field("recover").setChecked(False)
        assert lab.result("draft") is applied and lab.is_applied()
        lab.form.field("recover").setChecked(True)
        _settle(lab)
        assert lab.result("draft") is draft

        # Apply: one recorded command; the draft is then the applied settings.
        lab.apply_btn.click()
        assert window.session.tracking_params["recover"] is True and lab.is_applied()
        assert lab.result("applied") is draft and not lab.apply_btn.isEnabled()
        script = recorder.script()
        assert script.count("session.set_tracking_method(") == 1 and "recover=True" in script, script
        assert "preview" not in script

        # Apply & Run applies and tracks all points; the Lab pauses meanwhile and resumes.
        lab.form.field("win_size").setValue(23)
        lab.run_btn.click()
        _APP.processEvents()
        result = window.state.result
        assert result is not None and result.n_points == len(seeds) and result.win_size == 23
        assert result.has_recovered and window.session.tracking_params["win_size"] == 23
        assert not lab._paused
        _settle(lab)
        assert lab.is_applied() and lab.result("applied").win_size == 23
        window.session.stop_recording()
        assert isinstance(lab.table.item(0, 0), QTableWidgetItem)
    finally:
        close_discarding(window)


def test_lab_follows_the_session():
    window, lab, seeds = _window()
    try:
        _settle(lab)
        first = lab.result("applied")
        # Settings changed elsewhere: a draft that was simply the applied settings follows ...
        window.session.set_tracking_method("dic", subset_radius=10)
        _settle(lab)
        assert lab.draft()[0] == "dic" and lab.is_applied()
        assert lab.result("applied").tracking_method == "dic"
        # ... a draft the user edited stays.
        lab.form.field("subset_radius").setValue(12)
        _settle(lab)
        window.session.set_tracking_params(min_zncc=0.6)
        _settle(lab)
        assert lab.draft()[1]["subset_radius"] == 12 and not lab.is_applied()
        assert lab.result("applied").tracking_params["min_zncc"] == 0.6
        assert lab.result("draft").win_size == 25

        # Another range: other frames are tracked.
        window.session.set_frame_range(last=N_FRAMES - 3)
        _settle(lab)
        assert lab.result("draft").n_frames == N_FRAMES - 2
        assert np.array_equal(lab.probes(), window.session.probe_points(24))

        # Other seed points: the probes are chosen anew among them.
        window.session.set_seeds(seeds[:30])
        _settle(lab)
        assert lab.probes().max() < 30 and lab.result("draft").n_points == len(lab.probes()) == 24
        window.session.clear_seeds()
        _APP.processEvents()
        assert len(lab.probes()) == 0 and lab.result("draft") is None and not lab.busy()
        assert not lab.run_btn.isEnabled() and "seed points first" in lab.status_label.text()
        assert not lab.grab().isNull()
        window.session.set_seeds(seeds)
        _settle(lab)
        assert len(lab.probes()) == 24 and lab.result("draft") is not None

        # A normalization changes the frames the probes are tracked on.
        before = lab.result("draft")
        window.session.set_normalization((20, 20, 220, 160), "linear")
        _settle(lab)
        assert lab.result("draft") is not before

        # While a script runs the window is locked and tracks nothing; then it carries on.
        window.set_scripts_running(True)
        assert not lab.isEnabled() and lab._paused and not lab.busy()
        assert lab.status_label.text() == "Paused while the tracking runs."
        lab.form.field("subset_radius").setValue(11)  # (as a script could not, but a signal can)
        assert not lab.busy()
        window.set_scripts_running(False)
        assert lab.isEnabled() and not lab._paused
        _settle(lab)
        assert lab.result("draft").win_size == 23

        # Another sequence: the window closes (its probes belong to the old images).
        frames, _, _ = _frames(hidden=())
        window.session.open_directory(_on_disk(frames))
        _APP.processEvents()
        assert window._tracker_lab is None and lab._closed
        assert lab._paint_probes not in window.canvas._overlays
        assert first is not None
    finally:
        close_discarding(window)


def test_lab_probes_can_be_picked_on_the_image():
    from PySide6.QtCore import QPointF

    window, lab, seeds = _window()
    try:
        _settle(lab)
        probes = lab.probes()
        lab.count_box.setValue(8)
        lab.pick_btn.click()
        _settle(lab)
        assert len(lab.probes()) == 8 and lab.result("draft").n_points == 8
        lab.set_probes([5, 3, 3, 40])
        _settle(lab)
        assert list(lab.probes()) == [3, 5, 40] and lab.table.rowCount() == 3
        for bad in ([-1], [len(seeds)]):
            try:
                lab.set_probes(bad)
            except IndexError:
                continue
            raise AssertionError("probe indices outside the seeds must be rejected")

        # The picker takes the canvas; a click on a seed of the reference frame adds a probe,
        # a click on a probe selects it.
        window.add_points_action.setChecked(True)
        lab.image_btn.setChecked(True)
        assert window.canvas._interaction is lab._tool and not window.add_points_action.isChecked()
        window.session.set_current_frame(0)
        x, y = seeds[20]
        lab.handle_canvas_click(QPointF(float(x), float(y)))
        assert list(lab.probes()) == [3, 5, 20, 40] and lab.selected_seed() == 20
        _settle(lab)
        assert lab.result("draft").n_points == 4
        x, y = seeds[40]
        lab.handle_canvas_click(QPointF(float(x), float(y)))
        assert lab.selected_seed() == 40 and len(lab.probes()) == 4
        lab.handle_canvas_click(QPointF(3.0, 3.0))  # nothing there: nothing happens
        assert lab.selected_seed() == 40 and len(lab.probes()) == 4
        # On another frame a click selects the probe where the draft tracked it to.
        window.session.set_current_frame(3)
        row = int(np.flatnonzero(lab.probes() == 5)[0])
        px, py = lab.result("draft").coords_fw[3, row]
        lab.handle_canvas_click(QPointF(float(px), float(py)))
        assert lab.selected_seed() == 5
        x, y = seeds[10]
        lab.handle_canvas_click(QPointF(float(x), float(y)))  # not the reference frame: no new probe
        assert len(lab.probes()) == 4

        lab.remove_btn.click()
        assert list(lab.probes()) == [3, 20, 40]
        _settle(lab)
        # Another tool takes the canvas: the picker lets go, and its button shows it.
        window.pan_tool_action.setChecked(True)
        window.add_points_action.setChecked(True)
        assert lab._tool is None and not lab.image_btn.isChecked()
        lab.image_btn.setChecked(True)
        lab.image_btn.setChecked(False)
        assert window.canvas._interaction is None
        lab.set_probes([7])
        _settle(lab)
        assert not lab.remove_btn.isEnabled()  # the last probe stays
        assert len(probes) == 24

        # Closing gives the canvas back.
        lab.image_btn.setChecked(True)
        lab.close()
        _APP.processEvents()
        assert window._tracker_lab is None and window.canvas._interaction is None
        assert lab._paint_probes not in window.canvas._overlays
    finally:
        close_discarding(window)


def test_lab_without_seeds_and_with_failing_settings():
    window, lab, seeds = _window(seeds=False)
    try:
        assert len(lab.probes()) == 0 and not lab.busy() and lab.result("draft") is None
        assert "seed points first" in lab.status_label.text() and not lab.run_btn.isEnabled()
        assert not lab.pick_btn.isEnabled() and not lab.grab().isNull()
        window.session.set_seeds(seeds)
        _settle(lab)
        assert len(lab.probes()) == 24 and lab.result("draft") is not None

        # Settings the tracker refuses are reported in the window, and it recovers from them.
        from app.core.trackers import lk_affine

        def refuse(self, params):
            raise ValueError("this window size is not possible")

        with patch.object(lk_affine.AffineLucasKanade, "start_pass", refuse):
            lab.form.field("win_size").setValue(25)
            _settle(lab)
            assert lab.result("draft") is None and not lab.busy()
            assert lab.status_label.text() == "this window size is not possible"
            assert lab.patch_view._note == "this window size is not possible"
        lab.form.field("win_size").setValue(27)
        _settle(lab)
        assert lab.result("draft").win_size == 27 and lab.status_label.text() == "Preview, not applied yet."

        # "Back to the applied settings" drops the draft.
        lab.reset_btn.click()
        assert lab.is_applied() and lab.form.field("win_size").value() == 21 and not lab.reset_btn.isEnabled()
        _settle(lab)
        assert lab.result("draft") is lab.result("applied")
    finally:
        close_discarding(window)


def test_lab_never_uses_results_of_a_session_state_that_is_gone():
    """The session can change between two of the window's updates: inside a command, and while
    the window is paused. Results and probes of the old state must not be used then."""
    from app.scripting.session import command

    window, lab, seeds = _window()
    try:
        _settle(lab)
        assert int(lab.probes().max()) >= 10

        @command(record=False)
        def reseed_and_track(session):  # as a plugin engine command does: several steps in one
            session.set_seeds(seeds[:10])
            return session.track()

        result = reseed_and_track(window.session)  # (the run's progress pauses and resumes the Lab)
        assert result.n_points == 10 and window.state.result is result
        _settle(lab)
        assert int(lab.probes().max()) < 10 and lab.result("draft").n_points == len(lab.probes())

        window.session.set_seeds(seeds)
        window.session.set_frame_range(last=4)
        _settle(lab)
        assert lab.result("draft").n_frames == 5
        window.set_scripts_running(True)  # paused: nothing is tracked until the script ends
        window.session.set_frame_range(last=N_FRAMES - 1)
        assert lab.result("draft") is None and lab.result("applied") is None
        window.session.set_current_frame(8)  # a frame the kept results do not have
        window.canvas.repaint()
        _APP.processEvents()
        assert lab._paint_probes in window.canvas._overlays  # the overlay did not fail
        assert lab.patch_view._images is None and not lab.grab().isNull()
        window.session.set_seeds(seeds[:12])  # and other seeds, still paused
        assert int(lab.probes().max()) < 12 and lab.result("draft") is None
        window.canvas.repaint()
        window.set_scripts_running(False)
        _settle(lab)
        assert lab.result("draft").n_frames == N_FRAMES
        assert lab.result("draft").n_points == len(lab.probes()) == 12
        assert lab._paint_probes in window.canvas._overlays
    finally:
        close_discarding(window)


def test_lab_gives_the_canvas_back_and_ends_with_the_main_window():
    from app.gui.point_manager import PointSelectInteraction

    window, lab, _ = _window(background=True)
    try:
        _settle(lab)
        window._open_point_manager()
        _APP.processEvents()
        assert isinstance(window.canvas._interaction, PointSelectInteraction)
        lab.image_btn.setChecked(True)
        assert window.canvas._interaction is lab._tool
        lab.image_btn.setChecked(False)  # the Point Manager selects by click again
        assert isinstance(window.canvas._interaction, PointSelectInteraction)
        lab.image_btn.setChecked(True)
        window._point_manager.close()
        window._open_point_manager()  # opening it takes the canvas from the picker
        assert isinstance(window.canvas._interaction, PointSelectInteraction)
        assert lab._tool is None and not lab.image_btn.isChecked()
        lab.form.field("win_size").setValue(25)
        lab._schedule(now=True)  # probes are being tracked when the main window closes
    finally:
        close_discarding(window)
    lab.wait(30)
    assert lab._closed and window._tracker_lab is None and not lab._runner.running


def test_lab_keeps_exact_values_it_only_shows_rounded():
    """A number box rounds to its decimals. A stored value with more of them is not a draft, and
    applying another change must not round it."""
    window, lab, _ = _window()
    try:
        _settle(lab)
        exact = dict(min_eig_threshold=0.00012345678, epsilon=0.0123456789)
        window.session.set_tracking_params(**exact)
        _settle(lab)
        assert lab.form.field("min_eig_threshold").value() != exact["min_eig_threshold"]
        assert lab.is_applied() and not lab.apply_btn.isEnabled() and not lab.reset_btn.isEnabled()
        assert {k: lab.draft()[1][k] for k in exact} == exact
        assert lab.result("draft") is lab.result("applied")
        lab.form.field("win_size").setValue(25)
        params = lab.draft()[1]
        assert params["win_size"] == 25 and {k: params[k] for k in exact} == exact
        lab.form.field("epsilon").setValue(0.02)  # this one the user did change
        assert lab.draft()[1]["epsilon"] == 0.02
        lab.apply_btn.click()
        applied = window.session.tracking_params
        assert applied["min_eig_threshold"] == exact["min_eig_threshold"]
        assert applied["epsilon"] == 0.02 and applied["win_size"] == 25 and lab.is_applied()
        # The Tracker dialog's form, on its own, reports the shown values.
        assert lab.form.values()[1]["min_eig_threshold"] == lab.form.field("min_eig_threshold").value()
    finally:
        close_discarding(window)


def test_lab_tracks_on_a_background_thread_and_drops_stale_results():
    window, lab, seeds = _window(background=True)
    try:
        assert lab._runner.background
        _settle(lab)
        applied = lab.result("applied")
        assert applied is not None
        direct = track(ImageSequence(discover(window.state.source_dir)), 0, N_FRAMES - 1,
                       seeds[lab.probes()], dict(window.session.tracking_params), method="lk_affine")
        assert _same_result(applied, direct)  # the thread tracks what the pipeline tracks

        # Two changes in quick succession: the first run is abandoned, its results are dropped.
        lab.form.field("win_size").setValue(17)
        lab._schedule(now=True)
        token = lab._runner.token
        lab.form.field("win_size").setValue(19)
        lab._schedule(now=True)
        assert lab._runner.token > token
        _settle(lab)
        assert lab.result("draft").win_size == 19
        assert all(entry[0].win_size != 17 for entry in lab._results.values())

        # Closing while probes are tracked ends the run quietly.
        lab.form.field("win_size").setValue(25)
        lab._schedule(now=True)
        lab.close()
        lab.wait(30)
        _APP.processEvents()
        assert window._tracker_lab is None and lab._closed
        # A full run with the window closed needs nothing from it.
        window._run_tracking()
        assert window.state.result is not None
    finally:
        close_discarding(window)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
