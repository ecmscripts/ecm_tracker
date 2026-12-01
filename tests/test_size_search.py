"""Checks for finding a good window size: app.core.size_search, session.optimize_window_size and
the Tracker Lab's window-size dialog.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_size_search
The search and Session checks are Qt-free; the window checks build a real MainWindow.
"""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import numpy as np

from app.core import size_search, trackers
from app.scripting import Session
from app.scripting.session import OperationCancelled, SessionError
from tests.test_recovery import _frames, _on_disk
from tests.windows import close_discarding

_APP = None
N_PROBES = 24


def _fake(kept: int, error: float, *, hard_error: float = None, n_hard: int = 4,
          frames: int = 10) -> SimpleNamespace:
    """A stand-in for a probe result: ``kept`` of 24 probes valid on every frame (the others
    lost from frame 1), each kept probe with FB error ``error``. The first ``n_hard`` probes are
    the hard ones: lost first, and with ``hard_error`` while they are kept."""
    status = np.zeros((frames, N_PROBES), dtype=np.uint8)
    status[0] = 1
    order = list(range(n_hard, N_PROBES)) + list(range(n_hard))  # the hard probes are lost first
    status[:, order[:kept]] = 1
    fb = np.full(N_PROBES, np.inf)
    fb[order[:kept]] = error
    if hard_error is not None:
        hard = [k for k in range(n_hard) if k in order[:kept]]
        fb[hard] = hard_error
    return SimpleNamespace(status_fw=status, fb_mean_error=fb, n_points=N_PROBES)


def _runs(table):
    return {value: (result, 0.1) for value, result in table.items()}


# ------------------------------------------------------------------------ the rules
def test_sizes_values_and_limits():
    lk = size_search.size_param("lk_affine")
    dic = size_search.size_param("dic")
    assert lk.name == "win_size" and dic.name == "subset_radius"
    assert all(size_search.size_param(a.id) is not None for a in trackers.available())
    values = size_search.allowed_values(lk, 9, 21)
    assert values == [9, 11, 13, 15, 17, 19, 21]  # odd only: the parameter's step
    assert size_search.allowed_values(dic, 3, 6) == [3, 4, 5, 6]
    low, high = size_search.default_range(lk, 31)
    assert (low, high) == (13, 77) and low % 2 == 1 and high % 2 == 1
    assert size_search.default_range(dic, 3) == (3, 7)  # at least five sizes, within the range
    assert size_search.default_range(dic, 100) == (40, 100)
    assert size_search.default_range(lk, 201)[1] == 201
    plan = size_search.initial_values(size_search.allowed_values(lk, 9, 99), include=[31])
    assert plan[0] == 9 and plan[-1] == 99 and 31 in plan and 7 <= len(plan) <= 8
    grid = size_search.initial_values(size_search.allowed_values(lk, 9, 99))
    gaps = np.diff(np.log(grid))
    assert len(grid) == size_search.INITIAL_TRIALS and gaps.max() < 1.5 * gaps.min()  # even on a log scale
    assert size_search.initial_values([3, 4, 5]) == [3, 4, 5]
    for low, high in ((9, 9), (21, 9), (1, 21), (9, 999), (9, 11), (9.0, 21), (True, 21)):
        try:
            size_search.check_limits(lk, low, high)
        except size_search.SizeSearchError:
            continue
        raise AssertionError(f"limits {low}..{high} must be refused")
    for bad in (-0.1, 1.5, "0.1", True):
        try:
            size_search.check_tolerances(bad, 0.2)
        except size_search.SizeSearchError:
            continue
        raise AssertionError(f"tolerance {bad!r} must be refused")


def test_the_smallest_size_close_to_the_best_on_both_counts():
    # Survival rises and levels off, the error falls and levels off: the knee is recommended.
    table = {9: _fake(14, 0.05), 13: _fake(19, 0.03), 17: _fake(23, 0.012), 21: _fake(24, 0.010),
             29: _fake(24, 0.0095), 39: _fake(24, 0.0094), 53: _fake(24, 0.0093)}
    found = size_search.summarize("lk_affine", {"win_size": 31}, _runs(table))
    assert found.best == 21 and found.bar == 1.0, found
    assert [t.value for t in found.trials if t.acceptable] == [21, 29, 39, 53]
    assert found.trial(13).acceptable is False and found.best_trial.window == 21
    assert found.params_for(25)["win_size"] == 25 and "win_size" not in found.params
    assert "smallest size close to the best on both counts" in found.explanation
    assert not found.notes

    # One lucky size does not set the bar: its neighbours keep fewer, so its trend is ordinary.
    lucky = {**table, 17: _fake(24, 0.012), 21: _fake(19, 0.010), 29: _fake(19, 0.0095),
             39: _fake(19, 0.0094), 53: _fake(19, 0.0093)}
    judged = size_search.summarize("lk_affine", {"win_size": 31}, _runs(lucky))
    assert judged.survival_star < 1.0 and judged.trial(17).survival == 1.0
    assert judged.best > 17, judged.best

    # Most probes at small sizes, most precise at large ones: neither decides alone. Within the
    # tolerances there is no size good at both, so the best compromise is recommended and
    # the search says so.
    split = {9: _fake(24, 0.040), 13: _fake(24, 0.030), 17: _fake(22, 0.020), 21: _fake(20, 0.012),
             29: _fake(18, 0.010), 39: _fake(17, 0.009)}
    compromise = size_search.summarize("lk_affine", {"win_size": 31}, _runs(split))
    assert compromise.bar > 1.0 and compromise.best in (17, 21), compromise
    assert any("best compromise" in note for note in compromise.notes)
    # Widening a tolerance favours that count.
    lenient = size_search.summarize("lk_affine", {"win_size": 31}, _runs(split), error_tolerance=1.0)
    strict = size_search.summarize("lk_affine", {"win_size": 31}, _runs(split), survival_tolerance=0.5)
    assert lenient.best <= compromise.best <= strict.best and lenient.best < strict.best

    # A small window must not look precise by losing the hard probes: the error is compared
    # over the probes the competitive sizes all track.
    # Half the probes are hard (FB 0.04); size 13 loses two of them. On its own probes its
    # median would be 0.010 against 0.025 for the sizes that keep all: a bias, not precision.
    biased = {v: _fake(24, 0.010, hard_error=0.04, n_hard=12) for v in (17, 21, 29)}
    biased[13] = _fake(22, 0.010, hard_error=0.04, n_hard=12)
    fair = size_search.summarize("lk_affine", {"win_size": 31}, _runs(biased))
    assert np.median(biased[17].fb_mean_error) == 0.025
    assert fair.trial(13).error == fair.trial(17).error == fair.trial(29).error == 0.010

    # One probe more or less is never significant, whatever the tolerance.
    one = {9: _fake(23, 0.01), 13: _fake(24, 0.01), 17: _fake(24, 0.01)}
    assert size_search.summarize("lk_affine", {"win_size": 31}, _runs(one), survival_tolerance=0.0).best == 9

    # Notes: the limits, a hopeless case, few probes.
    edge = size_search.summarize("lk_affine", {"win_size": 31}, _runs(table), low=21, high=53)
    assert edge.best == 21 and any("smaller minimum" in n for n in edge.notes)
    rising = {9: _fake(5, 0.05), 13: _fake(8, 0.03), 17: _fake(11, 0.01)}
    top = size_search.summarize("lk_affine", {"win_size": 31}, _runs(rising), low=9, high=17)
    assert top.best == 17 and any("larger maximum" in n for n in top.notes)
    assert any("fewer than half" in n for n in top.notes)
    try:
        size_search.decide({}, 0.05, 0.25)
    except ValueError:
        pass
    else:
        raise AssertionError("nothing to decide must be refused")


def test_the_search_finds_the_knee_with_few_runs():
    # A model: survival rises to a plateau at 25 px, the error falls to one at about 31 px.
    def model(value):
        kept = int(round(24 - 10 * max(0.0, 25 - value) / 16))
        error = 0.01 + 0.04 * max(0.0, 31 - value) / 22
        return _fake(max(0, min(24, kept)), error)

    calls = []

    def evaluate(value):
        calls.append(value)
        return model(value), 0.2

    found = size_search.search(evaluate, "lk_affine", {"win_size": 31}, 9, 99)
    assert len(calls) == len(set(calls)) <= size_search.INITIAL_TRIALS + size_search.MAX_REFINEMENTS + 1
    exhaustive = size_search.summarize("lk_affine", {"win_size": 31},
                                       _runs({v: model(v) for v in size_search.allowed_values(
                                           size_search.size_param("lk_affine"), 9, 99)}))
    assert abs(found.best - exhaustive.best) <= 4, (found.best, exhaustive.best, calls)
    # The bisection refined near the knee: the size just below the recommendation was tried.
    below = [v for v in calls if v < found.best]
    assert max(below) >= found.best - 4
    # Runs already made are reused, and the setup's current size is always among the sizes.
    again = []
    known = {v: (model(v), 0.2) for v in calls}
    repeat = size_search.search(lambda v: (again.append(v), (model(v), 0.2))[1], "lk_affine",
                                {"win_size": 31}, 9, 99, known=known)
    assert repeat.best == found.best and again == []
    assert 31 in [t.value for t in found.trials]
    # started() announces each new run; None from evaluate cancels.
    announced = []
    size_search.search(evaluate, "lk_affine", {"win_size": 31}, 9, 99,
                       started=lambda n, estimate, v: announced.append((n, v)))
    assert [n for n, _v in announced] == list(range(len(announced))) and announced
    assert size_search.search(lambda v: None, "lk_affine", {"win_size": 31}, 9, 99) is None


# ------------------------------------------------------------------------ the session
def _session(method="dic", **params):
    frames, seeds, _ = _frames()
    session = Session()
    session.open_directory(_on_disk(frames))
    session.set_seeds(seeds)
    session.set_tracking_method(method, **params)
    return session


def test_session_optimizes_the_window_size_and_changes_nothing():
    session = _session("dic", subset_radius=10)
    revision, settings = session.revision, session.state.settings_revision
    recorder = session.start_recording()
    steps = []
    found = session.optimize_window_size(progress=lambda done, total: steps.append((done, total)) and False)
    assert found.method == "dic" and found.param == "subset_radius"
    assert (found.low, found.high) == size_search.default_range(size_search.size_param("dic"), 10)
    assert found.low <= found.best <= found.high and 10 in [t.value for t in found.trials]
    assert steps and steps[-1][0] == steps[-1][1] and all(a <= b for (a, _), (b, _) in zip(steps, steps[1:]))
    # A read: the settings, the result and the recording are untouched.
    assert session.tracking_params["subset_radius"] == 10 and session.result is None
    assert (session.revision, session.state.settings_revision) == (revision, settings)
    assert "optimize" not in recorder.script() and "set_tracking" not in recorder.script().split("get_session()", 1)[1]
    session.stop_recording()
    # Its runs are probe runs: the same as a preview with that size.
    preview = session.preview_track(session.probe_points(), subset_radius=found.best)
    assert np.array_equal(found.results[found.best].coords_fw, preview.coords_fw)

    other = session.optimize_window_size(method="lk_affine", low=9, high=41, win_size=21,
                                         error_tolerance=0.1, points=list(range(0, 60, 5)))
    assert other.method == "lk_affine" and 9 <= other.best <= 41 and other.best % 2 == 1
    assert other.trials[0].n_points == 12 and any("more probes" in n for n in other.notes)
    for kwargs, error in ((dict(low=9, high=9), ValueError), (dict(low=4, high=300), ValueError),
                          (dict(survival_tolerance=2), ValueError), (dict(nonsense=1), TypeError),
                          (dict(points=[1]), ValueError), (dict(points=[0, 999]), IndexError),
                          (dict(method="none"), ValueError)):
        try:
            session.optimize_window_size(**kwargs)
        except error:
            continue
        raise AssertionError(f"{kwargs} must raise {error.__name__}")
    try:
        session.optimize_window_size(progress=lambda done, total: True)
    except OperationCancelled:
        pass
    else:
        raise AssertionError("a cancelled search must say so")
    session.clear_seeds()
    try:
        session.optimize_window_size()
    except SessionError:
        pass
    else:
        raise AssertionError("a search needs seed points")


# ------------------------------------------------------------------------ the window
def _lab(method="lk_affine", **params):
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui import main_window
    from app.gui.main_window import MainWindow
    from app.gui.tracker_lab import TrackerLabDialog

    frames, points, _ = _frames()
    window = MainWindow()
    window.resize(1100, 760)
    window.show()
    window.session.open_directory(_on_disk(frames))
    window.session.set_seeds(points)
    window.session.set_tracking_method(method, **params)
    with patch.object(main_window, "TrackerLabDialog",
                      lambda parent: TrackerLabDialog(parent, background=False)):
        window._open_tracker_lab()
    _APP.processEvents()
    lab = window._tracker_lab
    return window, lab


def test_lab_finds_the_window_size_of_a_setup():
    window, lab = _lab("lk_affine", win_size=21)
    try:
        _APP.processEvents()
        assert lab.result("a") is not None and not lab.busy()
        assert lab.cards["b"].size_btn.isVisibleTo(lab) and lab.cards["b"].size_btn.isEnabled()
        recorder = window.session.start_recording()
        dialog = lab.open_size_search("b")
        assert dialog is not None and lab._size_dialog is dialog and dialog.isVisible()
        assert (dialog.low_box.value(), dialog.high_box.value()) == size_search.default_range(
            size_search.size_param("lk_affine"), 21)
        assert dialog.chart._hint and not dialog.use_btn.isVisible()
        started = []
        dialog.runner.trialStarted.connect(lambda token, n, estimate, value: started.append(value))
        dialog.start()
        _APP.processEvents()
        found = dialog.search
        assert found is not None and dialog._finished and dialog.chosen == found.best
        assert 21 not in started  # the size the Lab had already tracked was not tracked again
        assert 21 in [t.value for t in found.trials]
        assert dialog.use_btn.isVisible() and str(found.best) in dialog.use_btn.text()
        assert "smallest size" in dialog.result_label.text() and "Done" in dialog.status_label.text()
        assert dialog.start_btn.text() == "Search again"
        assert not dialog.grab().isNull() and not dialog.chart.grab().isNull()
        # Every run is now in the Lab's cache: any size tried shows at once in a setup.
        known = lab.known_runs("lk_affine", lab.setup("b")[1], "win_size",
                               [t.value for t in found.trials])
        assert sorted(known) == [t.value for t in found.trials]

        # Another size can be chosen on the chart; Use puts it into the setup, nothing more.
        other = next(t.value for t in found.trials if t.value != found.best)
        dialog.chart.valueChosen.emit(other)
        assert dialog.chosen == other and "Chosen instead" in dialog.result_label.text()
        dialog.use_btn.click()
        _APP.processEvents()
        assert lab._size_dialog is None and lab.setup("b")[1]["win_size"] == other
        assert not lab.busy() and lab.result("b") is not None  # shown at once: it was tracked
        assert lab.result("b") is found.results[other]
        assert window.session.tracking_params["win_size"] == 21  # the session is untouched
        assert "set_tracking" not in recorder.script().split("get_session()", 1)[1]
        window.session.stop_recording()

        # Tighter criteria change the verdict of the sizes already tried, without new runs.
        dialog = lab.open_size_search("a")
        dialog.start()
        _APP.processEvents()
        tried = len(dialog.search.trials)
        dialog.error_box.setValue(0)
        dialog.survival_box.setValue(0)
        assert len(dialog.search.trials) == tried and dialog.search.error_tolerance == 0.0
        # Narrower limits keep only the runs inside them; Search again tracks what is missing.
        dialog.low_box.setValue(dialog.search.trials[1].value)
        assert dialog.search.low == dialog.low_box.value()
        dialog.high_box.setValue(dialog.low_box.value())
        dialog.start()
        assert "limits" in dialog.status_label.text().lower()
        dialog.close()
        _APP.processEvents()
        assert lab._size_dialog is None and lab.setup("a")[1]["win_size"] == 21
    finally:
        close_discarding(window)


def test_size_search_stops_and_ends_with_the_lab():
    window, lab = _lab("dic", subset_radius=10)
    try:
        dialog = lab.open_size_search("b")
        dialog.background = True
        assert lab.tracks_in_background() is False  # the test Lab tracks in the GUI thread
        dialog.start()  # (so this runs at once; a stop afterwards is harmless)
        dialog.stop()
        assert not dialog.running() and dialog.start_btn.text() in ("Search again", "Start")
        # The probes changed under the dialog: it says so instead of tracking stale points.
        dialog._context = ("gone",)
        dialog.start()
        assert "changed" in dialog.status_label.text()
        # A setup without a size parameter has no button (and no dialog).
        from app.core.trackers.base import Param, TrackingAlgorithm

        class NoSize(TrackingAlgorithm):
            id = "nosize_test"
            label = "No size"
            params = (Param("gain", 1.0, "gain", 0.0, 2.0),)

            def start_pass(self, params):
                raise NotImplementedError

        trackers.register(NoSize())
        try:
            assert size_search.size_param("nosize_test") is None
            assert window.session.optimize_window_size.__doc__
            try:
                window.session.optimize_window_size(method="nosize_test")
            except SessionError:
                pass
            else:
                raise AssertionError("an algorithm without a size cannot be optimized")
        finally:
            trackers.unregister("nosize_test")
        lab.close()
        _APP.processEvents()
        assert lab._size_dialog is None or not lab._size_dialog.isVisible()
    finally:
        close_discarding(window)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
