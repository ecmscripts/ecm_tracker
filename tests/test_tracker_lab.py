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




def test_outcomes_frame_states_and_comparison():
    frames, seeds, _ = _frames()
    plain = probe.run_probe(frames, 0, N_FRAMES - 1, seeds, "lk_affine", _params("lk_affine"))
    found = probe.run_probe(frames, 0, N_FRAMES - 1, seeds, "lk_affine", _params("lk_affine", recover=True))
    lost = np.flatnonzero(plain.status_fw[-1] == 0)
    kept = np.flatnonzero(plain.status_fw.all(axis=0))
    assert lost.size and kept.size

    codes = probe.outcomes(plain)
    assert (codes[lost] == probe.LOST_POINT).all() and (codes[kept] == probe.TRACKED_THROUGHOUT).all()
    again = probe.outcomes(found)
    assert (again[lost] == probe.FOUND_AGAIN).all() and (again[kept] == probe.TRACKED_THROUGHOUT).all()
    for result in (plain, found):
        summary = probe.summarize(result)
        assert summary.tracked + summary.found_again + summary.lost == summary.n_points
    assert probe.summarize(found).found_again == lost.size and probe.summarize(plain).found_again == 0

    # Per frame: tracked up to the loss, "lost here" on that frame, nothing after it ...
    states = probe.frame_states(plain)
    assert states.shape == (N_FRAMES, len(seeds)) and states.dtype == np.uint8
    k = int(lost[0])
    at = int(plain.lost_at()[k])
    assert at == HIDDEN[0]
    assert (states[:at, k] == probe.ON_TRACK).all() and states[at, k] == probe.LOST_HERE
    assert (states[at + 1:, k] == probe.NO_POSITION).all()
    assert (states[:, kept] == probe.ON_TRACK).all()
    # ... and with recovery the frames it was found again on.
    recovered = probe.frame_states(found)[:, k]
    assert (recovered == probe.RECOVERED_HERE).sum() == int(found.recovered_fw[:, k].sum()) > 0
    assert recovered[at] in (probe.LOST_HERE, probe.RECOVERED_HERE)

    # The comparison in words.
    text = probe.compare(plain, found)
    assert text.startswith(f"B brings {lost.size} more probes to the last frame"), text
    assert f"treat {lost.size} of the {len(seeds)} probes differently" in text, text
    assert probe.compare(found, plain).startswith(f"B brings {lost.size} fewer probe")
    same = probe.compare(plain, plain, 1.0, 3.0)
    assert same.startswith("Both bring") and "about the same" in same and "3.0× slower" in same
    assert "treat every probe alike" in same
    assert "faster" in probe.compare(plain, plain, 3.0, 1.0)
    assert "slower" not in probe.compare(plain, plain, 1.0, 1.2)
    try:
        probe.compare(plain, probe.run_probe(frames, 0, N_FRAMES - 1, seeds[:3], "lk_affine",
                                             _params("lk_affine")))
    except ValueError:
        pass
    else:
        raise AssertionError("results of other probes cannot be compared")


# ---------------------------------------------------------------------- the window
def _window(background=False, seeds=True, window=None):
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui import main_window
    from app.gui.main_window import MainWindow
    from app.gui.tracker_lab import TrackerLabDialog

    frames, points, truth = _frames()
    if window is None:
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


def test_lab_compares_two_setups_and_uses_either():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window, lab, seeds = _window()
    try:
        assert window.tracker_lab_action.isEnabled() and window._tracker_lab is lab
        window._open_tracker_lab()  # again: the same window comes to the front
        assert window._tracker_lab is lab
        probes = lab.probes()
        assert len(probes) == 24 and np.array_equal(probes, window.session.probe_points(24))
        _settle(lab)

        # Both setups open as the settings in use: one run, one lane, B says so.
        a = lab.result("a")
        assert a is not None and lab.result("b") is a and lab.same_setups()
        assert lab.in_use("a") and lab.in_use("b")
        assert a.n_points == 24 and np.array_equal(a.coords_fw[0], seeds[probes])
        assert lab.cards["a"].in_use.isVisibleTo(lab) and not lab.cards["a"].use_btn.isVisibleTo(lab)
        assert lab.cards["b"].subtitle.text() == "The same settings as A"
        assert lab.run_btn.text() == "Run tracking with A = B" and lab.run_btn.isEnabled()
        assert lab.status_label.text() == "Up to date"
        lost = np.flatnonzero(a.status_fw[-1] == 0)
        assert lost.size >= 2
        assert lab.score_cards["a"].summary_text() == f"{24 - lost.size} of 24 probes reach the last frame"
        assert "same settings as A" in lab.score_cards["b"].summary_text()
        assert "same settings" in lab.verdict_label.text()
        assert len(lab.grid._lanes) == 1
        # Problems first: the lost probes lead the map, and the selection follows its top.
        order = lab.grid.order()
        assert set(order[:lost.size]) == set(lost.tolist()) and lab._selected == order[0]

        # Changing B tracks the probes again with B; A is kept, the session is untouched.
        recorder = window.session.start_recording()
        lab.cards["b"].form.field("recover").setChecked(True)
        assert lab.busy() and not lab.same_setups() and not lab.in_use("b") and lab.in_use("a")
        assert lab.cards["b"].use_btn.isVisibleTo(lab) and lab.cards["a"].in_use.isVisibleTo(lab)
        assert lab.cards["b"].subtitle.text() == "1 setting differs from A"
        assert lab.cards["b"].form.label("recover").property("differs") == "b"
        assert lab.cards["a"].form.label("recover").property("differs") == "a"
        assert lab.cards["b"].form.label("win_size").property("differs") == ""
        assert lab.status_label.text() == "Tracking the probes…"
        _settle(lab)
        b = lab.result("b")
        assert b is not a and b.has_recovered and b.status_fw[-1].all()
        assert lab.result("a") is a  # not tracked again: it was kept
        assert window.session.tracking_params["recover"] is False and window.state.result is None
        assert lab.run_btn.text() == "Run tracking with A"
        assert lab.score_cards["b"].summary_text() == "24 of 24 probes reach the last frame"
        assert f"brings {lost.size} more probes" in lab.verdict_label.text()
        # Recovery starts from tracked neighbours, and only the probes are tracked here: the
        # window says that a full run finds more.
        assert "usually recovers more" in lab.footnote.text()
        assert len(lab.grid._lanes) == 2
        tip = lab._describe_cell(int(lost[0]), HIDDEN[0])
        assert f"frame {HIDDEN[0]}" in tip and "A: lost here" in tip and "\nB: " in tip, tip

        # The selected probe: what each setup did (frame numbers are links), the images, the
        # curves; a click on a link or on the chart goes to that frame.
        lab.select_probe(int(lost[0]))
        assert lab.selected_seed() == int(probes[lost[0]]) and not lab._auto_select
        assert lab.probe_title.text() == f"Probe #{int(probes[lost[0]])}"
        assert f'Lost at <a href="frame:{HIDDEN[0]}">frame {HIDDEN[0]}</a>' in lab.sentences["a"].text()
        assert "Found again" in lab.sentences["b"].text()
        lab._on_link(f"frame:{HIDDEN[0]}")
        assert window.session.current_index == HIDDEN[0]
        window.session.set_current_frame(HIDDEN[1] + 1)
        _APP.processEvents()
        assert lab.patches.has_images()
        captions = lab.patches.captions()
        assert captions[0].startswith("no position") and captions[1].startswith("found again"), captions
        window.session.set_current_frame(1)
        assert all(c.startswith("tracked") for c in lab.patches.captions())
        assert lab.chart.frame_count == N_FRAMES
        quality, distance = lab.chart.lanes()
        assert len(quality[1]) == 2 and len(distance[1]) == 2  # A and B on one scale
        assert abs(quality[2] - 0.25) < 1e-9  # the limit: 1 - minimum correlation
        assert [lost_at for _c, lost_at, _f in lab.chart.markers()] == [HIDDEN[0], HIDDEN[0]]
        lab.chart.frameRequested.emit(6)
        assert window.session.current_index == 6
        # The map: arrows step through the frames and the probes.
        QTest.keyClick(lab.grid, Qt.Key.Key_Right)
        assert window.session.current_index == 7
        row = lab._selected
        QTest.keyClick(lab.grid, Qt.Key.Key_Down)
        order = lab.grid.order()
        assert lab._selected == order[min(order.index(row) + 1, len(order) - 1)]
        for widget in (lab, lab.patches, lab.chart, lab.grid, window.canvas):
            assert not widget.grab().isNull()

        # Use B: one recorded command; A keeps its settings and its result.
        lab.cards["b"].use_btn.click()
        assert window.session.tracking_params["recover"] is True
        assert lab.in_use("b") and not lab.in_use("a")
        assert lab.setup("a")[1]["recover"] is False
        assert lab.result("a") is a and lab.result("b") is b
        assert lab.cards["a"].use_btn.isVisibleTo(lab) and lab.run_btn.text() == "Run tracking with B"
        script = recorder.script()
        assert script.count("session.set_tracking_method(") == 1 and "recover=True" in script, script
        assert "preview" not in script

        # Use A and run: applies A and tracks all points; the Lab pauses meanwhile and resumes.
        lab.cards["a"].use_and_run_action.trigger()
        _APP.processEvents()
        result = window.state.result
        assert result is not None and result.n_points == len(seeds)
        assert window.session.tracking_params["recover"] is False and not result.has_recovered
        assert not lab._paused and lab.in_use("a") and not lab.in_use("b")
        _settle(lab)
        window.session.stop_recording()

        # Swap, copy and reset are instant: the results of settings tried before are kept.
        lab.swap_setups()
        assert lab.setup("a")[1]["recover"] is True and lab.setup("b")[1]["recover"] is False
        assert lab.result("a") is b and lab.result("b") is a and not lab.busy()
        lab.copy_setup("a", "b")
        assert lab.same_setups() and lab.result("b") is b
        lab.reset_setup("a")
        lab.reset_setup("b")
        assert lab.in_use("a") and lab.in_use("b") and lab.result("a") is a
    finally:
        close_discarding(window)


def test_lab_compares_algorithms_that_measure_differently():
    window, lab, seeds = _window()
    try:
        _settle(lab)
        lk = lab.cards["a"].form
        lk.method.setCurrentIndex(lk.method.findData("lk"))
        lab.cards["b"].form.field("recover").setChecked(True)
        _settle(lab)
        assert lab.result("a").tracking_method == "lk" and lab.result("b").tracking_method == "lk_affine"
        assert lab.cards["a"].subtitle.text() == "Another algorithm than B"
        assert lab.cards["a"].form._form.labelForField(lk.method).property("differs") == "a"
        assert not lab.in_use("a") and not lab.in_use("b")
        assert lab.run_btn.text() == "Run tracking"  # neither: the settings in use
        lab.select_probe(0)
        titles = [title for title, _series, _limit in lab.chart.lanes()]
        # An LK error and a correlation have no common scale: a lane each, then the FB lane.
        assert titles == ["A: Match error", "B: 1 − correlation", "FB distance (px)"], titles
        window.session.set_current_frame(3)
        marks = lab._shown_markers()
        assert {which for _r, which, *_ in marks} == {"a", "b"} and len(marks) == 2 * len(lab.probes())
        window.canvas.repaint()
        assert lab._paint_probes in window.canvas._overlays
    finally:
        close_discarding(window)


def test_lab_follows_the_session():
    window, lab, seeds = _window()
    try:
        _settle(lab)
        first = lab.result("a")
        # Settings changed elsewhere: setups that were simply the settings in use follow ...
        window.session.set_tracking_method("dic", subset_radius=10)
        _settle(lab)
        assert lab.setup("a")[0] == lab.setup("b")[0] == "dic" and lab.in_use("a") and lab.in_use("b")
        assert lab.result("a").tracking_method == "dic"
        # ... one the user edited stays.
        lab.cards["b"].form.field("subset_radius").setValue(12)
        _settle(lab)
        window.session.set_tracking_params(min_zncc=0.6)
        _settle(lab)
        assert lab.setup("b")[1]["subset_radius"] == 12 and not lab.in_use("b")
        assert lab.setup("a")[1]["min_zncc"] == 0.6 and lab.in_use("a")
        assert lab.result("a").tracking_params["min_zncc"] == 0.6
        assert lab.result("b").win_size == 25

        # Another range: other frames are tracked.
        window.session.set_frame_range(last=N_FRAMES - 3)
        _settle(lab)
        assert lab.result("b").n_frames == N_FRAMES - 2
        assert lab.grid._count == N_FRAMES - 2
        assert np.array_equal(lab.probes(), window.session.probe_points(24))

        # Other seed points: the probes are chosen anew among them.
        window.session.set_seeds(seeds[:30])
        _settle(lab)
        assert lab.probes().max() < 30 and lab.result("b").n_points == len(lab.probes()) == 24
        window.session.clear_seeds()
        _APP.processEvents()
        assert len(lab.probes()) == 0 and lab.result("b") is None and not lab.busy()
        assert not lab.run_btn.isEnabled() and lab.status_label.text() == "No seed points"
        assert "seed points first" in lab.grid._hint and not lab.choose_btn.isEnabled()
        assert not lab.grab().isNull()
        window.session.set_seeds(seeds)
        _settle(lab)
        assert len(lab.probes()) == 24 and lab.result("b") is not None

        # A normalization changes the frames the probes are tracked on.
        before = lab.result("b")
        window.session.set_normalization((20, 20, 220, 160), "linear")
        _settle(lab)
        assert lab.result("b") is not before

        # While a script runs the window is locked and tracks nothing; then it carries on.
        window.set_scripts_running(True)
        assert not lab.isEnabled() and lab._paused and not lab.busy()
        assert lab.status_label.text() == "Paused while the tracking runs"
        lab.cards["b"].form.field("subset_radius").setValue(11)  # (as a script could not, but a signal can)
        assert not lab.busy()
        window.set_scripts_running(False)
        assert lab.isEnabled() and not lab._paused
        _settle(lab)
        assert lab.result("b").win_size == 23

        # Another sequence: the window closes (its probes belong to the old images).
        frames, _, _ = _frames(hidden=())
        window.session.open_directory(_on_disk(frames))
        _APP.processEvents()
        assert window._tracker_lab is None and lab._closed
        assert lab._paint_probes not in window.canvas._overlays
        assert first is not None
    finally:
        close_discarding(window)


def test_lab_remembers_setup_b_between_openings():
    window, lab, seeds = _window()
    try:
        _settle(lab)
        form = lab.cards["b"].form
        form.method.setCurrentIndex(form.method.findData("dic"))
        form.field("subset_radius", "dic").setValue(12)
        lab.count_box.setValue(10)
        lab.order_box.setCurrentIndex(lab.order_box.findData("seed"))
        _settle(lab)
        lab.close()
        _APP.processEvents()
        window, lab, _ = _window(window=window)
        # A opens as the settings in use, B as it was left; the probe count and order too.
        assert lab.setup("a")[0] == "lk_affine" and lab.in_use("a")
        assert lab.setup("b")[0] == "dic" and lab.setup("b")[1]["subset_radius"] == 12
        assert lab.count_box.value() == 10 and lab.order_box.currentData() == "seed"
        _settle(lab)
        assert len(lab.probes()) == 10 and lab.result("b").tracking_method == "dic"
        assert lab.grid.order() == list(range(10))
    finally:
        close_discarding(window)


def test_lab_probes_can_be_picked_on_the_image():
    from PySide6.QtCore import QPointF

    window, lab, seeds = _window()
    try:
        _settle(lab)
        probes = lab.probes()
        lab.count_box.setValue(8)  # chooses at once
        _settle(lab)
        assert len(lab.probes()) == 8 and lab.result("b").n_points == 8
        lab.choose_btn.click()
        _settle(lab)
        assert len(lab.probes()) == 8
        lab.set_probes([5, 3, 3, 40])
        _settle(lab)
        assert list(lab.probes()) == [3, 5, 40] and len(lab.grid.order()) == 3
        for bad in ([-1], [len(seeds)]):
            try:
                lab.set_probes(bad)
            except IndexError:
                continue
            raise AssertionError("probe indices outside the seeds must be rejected")

        # The picker takes the canvas; a click on a seed of the reference frame adds a probe,
        # a click on a probe selects it.
        window.add_points_action.setChecked(True)
        lab.pick_btn.setChecked(True)
        assert window.canvas._interaction is lab._tool and not window.add_points_action.isChecked()
        window.session.set_current_frame(0)
        x, y = seeds[20]
        lab.handle_canvas_click(QPointF(float(x), float(y)))
        assert list(lab.probes()) == [3, 5, 20, 40] and lab.selected_seed() == 20
        _settle(lab)
        assert lab.result("b").n_points == 4 and lab.selected_seed() == 20
        x, y = seeds[40]
        lab.handle_canvas_click(QPointF(float(x), float(y)))
        assert lab.selected_seed() == 40 and len(lab.probes()) == 4
        lab.handle_canvas_click(QPointF(3.0, 3.0))  # nothing there: nothing happens
        assert lab.selected_seed() == 40 and len(lab.probes()) == 4
        # On another frame a click selects the probe where it was tracked to.
        window.session.set_current_frame(3)
        row = int(np.flatnonzero(lab.probes() == 5)[0])
        px, py = lab.result("b").coords_fw[3, row]
        lab.handle_canvas_click(QPointF(float(px), float(py)))
        assert lab.selected_seed() == 5
        x, y = seeds[10]
        lab.handle_canvas_click(QPointF(float(x), float(y)))  # not the reference frame: no new probe
        assert len(lab.probes()) == 4

        lab.remove_btn.click()
        assert list(lab.probes()) == [3, 20, 40] and lab.selected_seed() is not None
        _settle(lab)
        # Another tool takes the canvas: the picker lets go, and its button shows it.
        window.pan_tool_action.setChecked(True)
        window.add_points_action.setChecked(True)
        assert lab._tool is None and not lab.pick_btn.isChecked()
        lab.pick_btn.setChecked(True)
        lab.pick_btn.setChecked(False)
        assert window.canvas._interaction is None
        lab.set_probes([7])
        _settle(lab)
        assert not lab.remove_btn.isEnabled()  # the last probe stays
        assert len(probes) == 24

        # Closing gives the canvas back.
        lab.pick_btn.setChecked(True)
        lab.close()
        _APP.processEvents()
        assert window._tracker_lab is None and window.canvas._interaction is None
        assert lab._paint_probes not in window.canvas._overlays
    finally:
        close_discarding(window)


def test_lab_without_seeds_and_with_failing_settings():
    window, lab, seeds = _window(seeds=False)
    try:
        assert len(lab.probes()) == 0 and not lab.busy() and lab.result("b") is None
        assert lab.status_label.text() == "No seed points" and not lab.run_btn.isEnabled()
        assert not lab.choose_btn.isEnabled() and not lab.grab().isNull()
        window.session.set_seeds(seeds)
        _settle(lab)
        assert len(lab.probes()) == 24 and lab.result("b") is not None

        # Settings the tracker refuses are reported on their card; the other setup still works.
        from app.core.trackers import lk_affine

        def refuse(self, params):
            raise ValueError("this window size is not possible")

        with patch.object(lk_affine.AffineLucasKanade, "start_pass", refuse):
            lab.cards["b"].form.field("win_size").setValue(25)
            _settle(lab)
            assert lab.result("b") is None and lab.result("a") is not None and not lab.busy()
            card = lab.score_cards["b"]
            assert "this window size is not possible" in card.message.text()
            assert card.message.property("error") == "true"
            assert "cannot be tracked" in lab.sentences["b"].text()
            assert lab.status_label.text() == "Up to date"
        lab.cards["b"].form.field("win_size").setValue(27)
        _settle(lab)
        assert lab.result("b").win_size == 27
        assert lab.score_cards["b"].message.property("error") == "false"

        lab.reset_setup("b")
        assert lab.in_use("b") and lab.cards["b"].form.field("win_size").value() == 21
        _settle(lab)
        assert lab.result("b") is lab.result("a")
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
        assert int(lab.probes().max()) < 10 and lab.result("a").n_points == len(lab.probes())

        window.session.set_seeds(seeds)
        window.session.set_frame_range(last=4)
        _settle(lab)
        assert lab.result("a").n_frames == 5
        window.set_scripts_running(True)  # paused: nothing is tracked until the script ends
        window.session.set_frame_range(last=N_FRAMES - 1)
        assert lab.result("a") is None and lab.result("b") is None
        window.session.set_current_frame(8)  # a frame the kept results do not have
        window.canvas.repaint()
        _APP.processEvents()
        assert lab._paint_probes in window.canvas._overlays  # the overlay did not fail
        assert not lab.patches.has_images() and not lab.grab().isNull()
        window.session.set_seeds(seeds[:12])  # and other seeds, still paused
        assert int(lab.probes().max()) < 12 and lab.result("a") is None
        window.canvas.repaint()
        window.set_scripts_running(False)
        _settle(lab)
        assert lab.result("a").n_frames == N_FRAMES
        assert lab.result("a").n_points == len(lab.probes()) == 12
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
        lab.pick_btn.setChecked(True)
        assert window.canvas._interaction is lab._tool
        lab.pick_btn.setChecked(False)  # the Point Manager selects by click again
        assert isinstance(window.canvas._interaction, PointSelectInteraction)
        lab.pick_btn.setChecked(True)
        window._point_manager.close()
        window._open_point_manager()  # opening it takes the canvas from the picker
        assert isinstance(window.canvas._interaction, PointSelectInteraction)
        assert lab._tool is None and not lab.pick_btn.isChecked()
        lab.cards["b"].form.field("win_size").setValue(25)
        lab._schedule(now=True)  # probes are being tracked when the main window closes
    finally:
        close_discarding(window)
    lab.wait(30)
    assert lab._closed and window._tracker_lab is None and not lab._runner.running


def test_lab_keeps_exact_values_it_only_shows_rounded():
    """A number box rounds to its decimals. A stored value with more of them is not an edit, and
    using a setup with another change must not round it."""
    window, lab, _ = _window()
    try:
        _settle(lab)
        exact = dict(min_eig_threshold=0.00012345678, epsilon=0.0123456789)
        window.session.set_tracking_params(**exact)
        _settle(lab)
        form = lab.cards["b"].form
        assert form.field("min_eig_threshold").value() != exact["min_eig_threshold"]
        assert lab.in_use("a") and lab.in_use("b") and lab.cards["b"].in_use.isVisibleTo(lab)
        assert {k: lab.setup("b")[1][k] for k in exact} == exact
        assert lab.result("b") is lab.result("a")
        form.field("win_size").setValue(25)
        params = lab.setup("b")[1]
        assert params["win_size"] == 25 and {k: params[k] for k in exact} == exact
        form.field("epsilon").setValue(0.02)  # this one the user did change
        assert lab.setup("b")[1]["epsilon"] == 0.02
        assert lab.use("b")
        applied = window.session.tracking_params
        assert applied["min_eig_threshold"] == exact["min_eig_threshold"]
        assert applied["epsilon"] == 0.02 and applied["win_size"] == 25 and lab.in_use("b")
        # Copying a setup keeps the exact values too.
        lab.copy_setup("b", "a")
        assert lab.setup("a") == lab.setup("b") and lab.in_use("a")
        # The Tracker dialog's form, on its own, reports the shown values.
        assert form.values()[1]["min_eig_threshold"] == form.field("min_eig_threshold").value()
    finally:
        close_discarding(window)


def test_lab_tracks_on_a_background_thread_and_drops_stale_results():
    window, lab, seeds = _window(background=True)
    try:
        assert lab._runner.background
        _settle(lab)
        applied = lab.result("a")
        assert applied is not None
        direct = track(ImageSequence(discover(window.state.source_dir)), 0, N_FRAMES - 1,
                       seeds[lab.probes()], dict(window.session.tracking_params), method="lk_affine")
        assert _same_result(applied, direct)  # the thread tracks what the pipeline tracks

        # Two changes in quick succession: the first run is abandoned, its results are dropped.
        form = lab.cards["b"].form
        form.field("win_size").setValue(17)
        lab._schedule(now=True)
        token = lab._runner.token
        form.field("win_size").setValue(19)
        lab._schedule(now=True)
        assert lab._runner.token > token
        _settle(lab)
        assert lab.result("b").win_size == 19
        assert all(entry[0].win_size != 17 for entry in lab._results.values())

        # Closing while probes are tracked ends the run quietly.
        form.field("win_size").setValue(25)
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


def test_probe_map_shows_every_frame_and_reports_clicks():
    global _APP
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.tracker_lab import STATE_HEX, ProbeGrid, _nice_step

    assert [_nice_step(12, 10), _nice_step(1000, 10), _nice_step(5, 10), _nice_step(60, 4)] == [2, 100, 1, 20]
    grid = ProbeGrid()
    grid.resize(400, 200)
    grid.show()
    frames, points = 1000, 3
    states = np.zeros((frames, points), dtype=np.uint8)
    states[500, 1] = probe.LOST_HERE  # one frame among a thousand
    states[501:, 1] = probe.NO_POSITION
    grid.set_data(10, frames, ["#1", "#2", "#3"], [("A", QColor("#2563eb"), states)], [2, 0, 1])
    _APP.processEvents()
    # A column of the narrow map that covers several frames shows the one that says most.
    left, width = grid._lanes_span()
    image = grid._lane_image(0, int(width))
    middle = int(width * 500 / frames)
    columns = {image.pixelColor(x, 1).name() for x in range(max(0, middle - 1), middle + 2)}
    assert STATE_HEX[probe.LOST_HERE] in columns, columns
    assert image.pixelColor(0, 0).name() == STATE_HEX[probe.ON_TRACK]
    rows, frames_asked = [], []
    grid.probeSelected.connect(rows.append)
    grid.frameRequested.connect(frames_asked.append)
    height = grid.row_height()
    QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(int(left + width / 2), height + 2))
    assert rows == [0] and frames_asked and abs(frames_asked[-1] - 510) <= 2  # the second row shown: probe 0
    QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(10, 2))
    assert rows[-1] == 2 and len(frames_asked) == 1  # on the label: no frame
    grid.set_selected(0)
    grid.set_current(15)
    assert not grid.grab().isNull()
    grid.set_hint("Nothing to show")
    assert grid.order() == [] and not grid.grab().isNull()
    grid.close()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
