"""Checks for finding lost points again (app.core.recovery, the trackers' ``recover`` parameter).

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_recovery
The pipeline, file and Session checks are Qt-free; the last ones build a real MainWindow.
"""
import csv
import os
import tempfile
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import cv2
import numpy as np

from app.core import recovery, tracker_io, trackers
from app.core.cleanup import build_mask, compute_metrics, thresholds_from_filters
from app.core.image_sequence import ImageSequence, discover
from app.core.quality import frame_quality
from app.core.result import TrackerResult
from app.core.tracking import track
from app.scripting import Session
from tests.test_trackers import _counting_workers, _Frames, _same_result, _speckle_spectrum, _to_uint8
from tests.windows import close_discarding

_APP = None
N_FRAMES = 10
HIDDEN = (4, 5)  # frames on which a flat patch covers part of the specimen
PATCH = (118, 74, 34)  # its centre (x, y) and radius, in image coordinates
# Small windows keep the checks fast; the specimen stretches, shears and turns a little.
SETTINGS = {"lk_affine": {"win_size": 21}, "dic": {"subset_radius": 10}}


def _matrix(t):
    c, s = np.cos(np.deg2rad(0.5 * t)), np.sin(np.deg2rad(0.5 * t))
    return np.array([[c, -s], [s, c]]) @ np.array([[1 + 0.02 * t, 0.004 * t], [0.0, 1 - 0.008 * t]])


def _seeds():
    ys, xs = np.mgrid[40:161:20, 42:219:22]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)


def _frames(hidden=HIDDEN, jump=None, n=N_FRAMES):
    """Speckle frames deforming by ``_matrix(t)`` about the centre, and the seeds' true
    positions. On the ``hidden`` frames a flat patch covers the points around ``PATCH``; from
    frame ``jump[0]`` on everything is shifted by ``jump[1]`` (a sudden move of the specimen)."""
    base = np.real(np.fft.ifft2(_speckle_spectrum(200, 260)))
    h, w = base.shape
    centre = np.array([w / 2, h / 2])
    seeds = _seeds()
    yy, xx = np.mgrid[0:h, 0:w]
    covered = (xx - PATCH[0]) ** 2 + (yy - PATCH[1]) ** 2 <= PATCH[2] ** 2
    frames, truth = _Frames(), []
    for t in range(n):
        a = _matrix(t)
        offset = centre - a @ centre
        if jump is not None and t >= jump[0]:
            offset = offset + np.asarray(jump[1], dtype=np.float64)
        image = _to_uint8(cv2.warpAffine(base, np.hstack([a, offset[:, None]]), (w, h),
                                         flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), base)
        if t in hidden:
            image = image.copy()
            image[covered] = 128
        frames.append(image)
        truth.append(seeds @ a.T + offset)
    return frames, seeds, np.array(truth)


def _params(method, **overrides):
    return dict(trackers.get(method).defaults, **SETTINGS[method], **overrides)


def _on_disk(frames):
    folder = tempfile.mkdtemp(prefix="recovery_")
    for i, frame in enumerate(frames):
        cv2.imwrite(os.path.join(folder, f"img_{i:02d}.png"), frame)
    return folder


def _under_patch(truth):
    """(frames, points) bool: the point's window touches the flat patch on a hidden frame."""
    near = np.zeros(truth.shape[:2], dtype=bool)
    for t in HIDDEN:
        near[t] = np.linalg.norm(truth[t] - PATCH[:2], axis=1) <= PATCH[2] + 2
    return near


# ------------------------------------------------------------------ the pipeline
def test_recovery_is_off_by_default_and_optional_in_old_parameter_sets():
    for method in ("lk_affine", "dic"):
        algorithm = trackers.get(method)
        assert algorithm.defaults["recover"] is False  # old settings and macros reproduce
        old = {k: v for k, v in algorithm.defaults.items() if k != "recover"}
        assert algorithm.checked(old)["recover"] is False  # a set written before it existed
        assert algorithm.validate(old)["recover"] is False
        gray = np.zeros((60, 60), dtype=np.uint8)
        assert algorithm.start_recovery(algorithm.defaults, gray, np.float32([[30, 30]])) is None
    assert "recover" not in trackers.get("lk").defaults
    assert trackers.get("lk").start_recovery(trackers.get("lk").defaults, None, None) is None


def test_hidden_points_come_back():
    frames, seeds, truth = _frames()
    hidden = _under_patch(truth)
    assert 4 <= hidden.any(axis=0).sum() <= len(seeds) - 20  # some points, with many neighbours left
    for method in ("lk_affine", "dic"):
        plain = track(frames, 0, N_FRAMES - 1, seeds, _params(method), method=method)
        lost = ~plain.status_fw[-1].astype(bool)
        assert lost.sum() >= 4 and not plain.has_recovered, method
        assert not np.any(np.diff(plain.status_fw.astype(int), axis=0) > 0)  # cumulative

        result = track(frames, 0, N_FRAMES - 1, seeds, _params(method, recover=True), method=method)
        valid = result.status_fw.astype(bool)
        assert valid[-1].all() and valid[HIDDEN[1] + 1:].all(), method  # everybody is back
        assert result.has_recovered and result.recovered_fw[:, lost].any(axis=0).all()
        assert not (result.recovered_fw & ~valid).any()  # a recovered entry is a valid one
        assert not result.recovered_fw[:, ~lost].any()  # points that were never lost: untouched
        # What the pass itself tracked is exactly what it tracked without recovery.
        own = plain.status_fw.astype(bool)
        assert np.array_equal(result.coords_fw[own], plain.coords_fw[own])
        assert np.array_equal(result.err_fw[own], plain.err_fw[own])
        assert np.array_equal(valid & ~result.recovered_fw, own)
        # A recovered position is a measurement against the point's own window: as accurate
        # as a tracked one, not an interpolation of its neighbours.
        error = np.linalg.norm(result.coords_fw - truth, axis=2)
        assert error[result.recovered_fw].max() < 0.1, (method, error[result.recovered_fw].max())
        # (A window the patch covers in part is still tracked by the pass itself, slightly
        # off: that is the tracker's own acceptance, with or without recovery.)
        partly = np.zeros_like(hidden)
        for t in HIDDEN:
            partly[t] = np.linalg.norm(truth[t] - PATCH[:2], axis=1) <= PATCH[2] + 14
        assert error[valid & ~partly].max() < 0.1
        assert np.all(result.err_fw[result.recovered_fw] < 0.1)  # 1 - ZNCC of a good match
        # A point is not invented where it cannot be seen: under the patch it stays invalid ...
        deep = np.zeros_like(hidden)
        for t in HIDDEN:
            deep[t] = np.linalg.norm(truth[t] - PATCH[:2], axis=1) <= PATCH[2] - 12
        assert deep.any() and not valid[deep].any(), method
        # ... and holds its last valid position there (a frozen track), with an infinite error.
        invalid = ~valid
        assert np.array_equal(result.coords_fw[1:][invalid[1:]], result.coords_fw[:-1][invalid[1:]])
        assert np.isinf(result.err_fw[invalid]).all()
        # The backward pass starts from the recovered end points, so the round trip is judged.
        assert np.isfinite(result.fb_mean_error).all()
        assert result.fb_mean_error[~partly.any(axis=0)].max() < 0.1
        assert np.median(result.fb_mean_error[lost]) < 0.1
        assert result.status_bw[-1].all() and np.array_equal(result.coords_bw[-1], result.coords_fw[-1])
        assert not result.recovered_bw[-1].any()
        # Why and where each point's own track ended is kept.
        lost_at = result.lost_at()
        assert np.all(lost_at[lost] == HIDDEN[0]) and np.all(lost_at[~lost] == -1)
        assert np.all(np.isin(result.loss_reason_fw[lost], (trackers.LOW_SCORE, trackers.NOT_CONVERGED)))
        assert np.all(result.loss_reason_fw[~lost] == trackers.TRACKED)
        assert result.tracking_params["recover"] is True


def test_nothing_lost_means_nothing_changes():
    frames, seeds, _ = _frames(hidden=())
    for method in ("lk_affine", "dic"):
        plain = track(frames, 0, N_FRAMES - 1, seeds, _params(method), method=method)
        progress = []
        result = track(frames, 0, N_FRAMES - 1, seeds, _params(method, recover=True),
                       lambda done, total: progress.append((done, total)), method=method)
        assert plain.status_fw.all() and _same_result(result, plain), method
        assert not result.has_recovered
        total = 2 * (N_FRAMES - 1)
        assert progress[-1] == (total, total) and progress == sorted(progress)
        assert all(t == total for _, t in progress)
        assert sum(1 for done, _ in progress if done == total) == 1  # "finished" is said once


def test_a_frame_nobody_survives():
    """A jump further than the search reaches loses every point at once: no neighbour is left
    to predict from, so the shift of the image content carries the estimates."""
    frames, seeds, truth = _frames(hidden=(), jump=(5, (8.0, -14.0)))
    params = _params("dic", search_radius=4)
    plain = track(frames, 0, N_FRAMES - 1, seeds, params, method="dic")
    assert not plain.status_fw[5:].any() and plain.status_fw[:5].all()
    assert np.isinf(plain.fb_mean_error).all()
    result = track(frames, 0, N_FRAMES - 1, seeds, dict(params, recover=True), method="dic")
    valid = result.status_fw.astype(bool)
    assert valid.all(), valid.mean()
    assert result.recovered_fw[5:].all() and not result.recovered_fw[:5].any()
    assert np.linalg.norm(result.coords_fw - truth, axis=2).max() < 0.1
    # Backward the same jump comes first. A point the tracker's own step mismatched there (it
    # accepted a wrong place) is not recovery's to correct: the forward-backward error flags it.
    assert result.status_bw.all() and np.isfinite(result.fb_mean_error).all()
    suspect = result.fb_mean_error > 0.1
    assert suspect.sum() <= 2 and not result.recovered_bw[:, suspect].any()
    assert result.recovered_bw[:5, ~suspect].all() and not result.recovered_bw[5:].any()
    backward = np.linalg.norm(result.coords_bw - truth, axis=2)
    assert backward[:, ~suspect].max() < 0.1


def test_recovery_needs_a_fixed_reference():
    frames, seeds, _ = _frames()
    for method, reference in (("lk_affine", trackers.INCREMENTAL), ("dic", trackers.INCREMENTAL),
                              ("dic", trackers.AUTO)):
        plain = track(frames, 0, N_FRAMES - 1, seeds, _params(method, reference=reference), method=method)
        result = track(frames, 0, N_FRAMES - 1, seeds,
                       _params(method, reference=reference, recover=True), method=method)
        assert _same_result(result, plain) and not result.has_recovered, (method, reference)


def test_cancelling_during_the_recovery():
    frames, seeds, _ = _frames()
    params = _params("lk_affine", recover=True)
    total = 2 * (N_FRAMES - 1)
    for stop_at in (2, N_FRAMES // 2 + 1, N_FRAMES + 2, total - 1):  # in each of the four phases
        seen = []

        def cancel(done, total_, stop_at=stop_at):
            seen.append(done)
            return done >= stop_at

        assert track(frames, 0, N_FRAMES - 1, seeds, params, cancel, method="lk_affine") is None
        assert seen and seen[-1] >= stop_at and seen[-1] < total


def test_worker_processes_give_the_same_recovered_result():
    frames, _, truth = _frames()
    ys, xs = np.mgrid[30:171:7, 30:231:7]  # dense: several chunks
    seeds = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)
    seq = ImageSequence(discover(_on_disk(frames)))
    from app.core import tracking

    assert len(seeds) > 3 * tracking.CHUNK_POINTS
    with _counting_workers() as started:
        for method in ("lk_affine", "dic"):
            params = _params(method, recover=True)
            del started[:]
            single = track(seq, 0, N_FRAMES - 1, seeds, params, method=method)
            assert not started and single.has_recovered and single.status_fw[-1].mean() > 0.95
            for workers in (2, 3):
                del started[:]
                progress = []
                result = track(seq, 0, N_FRAMES - 1, seeds, params,
                               lambda done, total: progress.append((done, total)),
                               method=method, workers=workers)
                assert len(started) == 2 * workers  # a pass each: the recovery sits between them
                assert all(process.poll() is not None for process, _ in started)
                assert _same_result(result, single), (method, workers)
                for name in ("recovered_fw", "recovered_bw", "loss_reason_fw", "loss_reason_bw"):
                    assert np.array_equal(getattr(result, name), getattr(single, name)), name
                assert np.array_equal(result.loss_score_fw, single.loss_score_fw, equal_nan=True)
                total = 2 * (N_FRAMES - 1)
                assert progress[-1] == (total, total) and progress == sorted(progress)


def test_workers_report_loss_reasons_without_recovery():
    """The loss reasons travel through worker processes like the other arrays."""
    frames, _, _ = _frames()
    ys, xs = np.mgrid[30:171:7, 30:231:7]
    seeds = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)
    seq = ImageSequence(discover(_on_disk(frames)))
    params = _params("dic")
    single = track(seq, 0, N_FRAMES - 1, seeds, params, method="dic")
    with _counting_workers() as started:
        result = track(seq, 0, N_FRAMES - 1, seeds, params, method="dic", workers=3)
        assert len(started) == 3  # both passes in one job, as before
    assert _same_result(result, single)
    assert np.array_equal(result.loss_reason_fw, single.loss_reason_fw)
    assert np.array_equal(result.loss_reason_bw, single.loss_reason_bw)
    assert (single.loss_reason_fw != trackers.TRACKED).any()
    assert np.all((single.loss_reason_bw == trackers.NO_SEED) == (single.status_fw[-1] == 0))


# ------------------------------------------------------------- loss reasons
def test_loss_reasons_say_why_a_point_was_lost():
    base = np.real(np.fft.ifft2(_speckle_spectrum(200, 260)))
    still = _to_uint8(base, base)
    flat = still.copy()
    flat[90:140, 150:210] = 90  # a textureless area on every frame
    seeds = np.float32([[60.3, 60.3],     # tracked
                        [180.3, 115.3],   # in the flat area: nothing to match
                        [6.3, 100.3],     # its window does not fit in the image
                        [120.3, 60.3]])   # hidden from frame 2 on
    frames = _Frames(flat.copy() for _ in range(4))
    for t in (2, 3):
        frames[t][40:80, 100:140] = 128
    for method in ("lk_affine", "dic"):
        result = track(frames, 0, 3, seeds, _params(method), method=method)
        reasons = result.loss_reason_fw
        assert reasons[0] == trackers.TRACKED and result.status_fw[:, 0].all()
        assert reasons[1] == trackers.WEAK_TEXTURE, (method, reasons)
        assert reasons[2] == trackers.LEFT_IMAGE, (method, reasons)
        assert reasons[3] in (trackers.LOW_SCORE, trackers.NOT_CONVERGED), (method, reasons)
        assert list(result.lost_at()) == [-1, 1, 1, 2]
        assert np.isnan(result.loss_score_fw[[0, 1, 2]]).all()
        if reasons[3] == trackers.LOW_SCORE and np.isfinite(result.loss_score_fw[3]):
            limit = _params(method).get("min_correlation", _params(method).get("min_zncc"))
            assert result.loss_score_fw[3] < limit
        # Backward: only the tracked point has a seed on the last frame.
        assert result.loss_reason_bw[0] == trackers.TRACKED
        assert np.all(result.loss_reason_bw[1:] == trackers.NO_SEED)
        assert list(result.lost_at(backward=True)) == [-1, 3, 3, 3]
    # An algorithm that gives no reason (plain LK returns only a status): "lost".
    moved = _Frames([still, np.zeros_like(still)])
    lk = track(moved, 0, 1, seeds[:1], trackers.get("lk").defaults, method="lk")
    assert lk.loss_reason_fw[0] in (trackers.TRACKED, trackers.LOST)
    assert (lk.loss_reason_fw[0] == trackers.LOST) == (lk.status_fw[1, 0] == 0)


def test_a_refinement_that_runs_away_did_not_leave_the_image():
    """On a frame without the specimen's texture the refinement can wander off, also out of the
    image. A point in the middle of the image did not leave it: the reason must not say so."""
    from app.core.trackers import icgn

    base = np.real(np.fft.ifft2(_speckle_spectrum(200, 260)))
    still = _to_uint8(base, base)
    noise = np.random.default_rng(9).integers(0, 255, still.shape, dtype=np.uint8)
    frames = _Frames([still, still, noise, noise])
    ys, xs = np.mgrid[70:131:20, 80:181:20]
    seeds = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32) + np.float32(0.3)
    for method in ("lk_affine", "dic"):
        result = track(frames, 0, 3, seeds, _params(method), method=method)
        assert result.status_fw[1].all() and not result.status_fw[2].any(), method
        assert not np.any(result.loss_reason_fw == trackers.LEFT_IMAGE), (method, result.loss_reason_fw)
        assert np.all(np.isin(result.loss_reason_fw, (trackers.LOW_SCORE, trackers.NOT_CONVERGED)))
    points = np.float64([[5, 100], [130, 100], [250, 100], [130, 3], [130, 196]])
    assert list(icgn.near_border(points, 260, 200, 10.0)) == [True, False, True, True, True]


def test_window_leaving_the_image_is_named():
    frames, _, _ = _frames(hidden=())
    shifted = _Frames(np.roll(frames[0], -6 * t, axis=1) for t in range(6))  # content moves left
    seeds = np.float32([[130.3, 100.3], [28.3, 100.3]])
    for method in ("lk_affine", "dic"):
        result = track(shifted, 0, 5, seeds, _params(method), method=method)
        assert result.status_fw[:, 0].all()
        assert not result.status_fw[-1, 1] and result.loss_reason_fw[1] == trackers.LEFT_IMAGE, method
        # Recovery does not bring back what has left the image.
        again = track(shifted, 0, 5, seeds, _params(method, recover=True), method=method)
        assert np.array_equal(again.status_fw, result.status_fw) and not again.has_recovered


# ------------------------------------------------------------- the building blocks
def test_neighbourhood_predicts_an_affine_motion_exactly():
    rng = np.random.default_rng(4)
    reference = rng.uniform(0, 200, (60, 2))
    linear = np.array([[1.2, 0.1], [-0.05, 0.9]])
    current = reference @ linear.T + np.array([7.0, -3.0])
    members = np.ones(60, dtype=bool)
    members[:3] = False
    hood = recovery.Neighbourhood(reference, members)
    tracked = members.copy()
    tracked[10:20] = False  # lost points: predicted from their tracked neighbours
    positions, shapes, support, ok = hood.fit(np.where(tracked[:, None], current, 0.0), tracked)
    assert ok[members].all() and not ok[~members].any()
    assert np.allclose(positions[members], current[members], atol=1e-9)
    assert np.allclose(shapes[members], linear, atol=1e-9)
    assert support[members].min() >= recovery.MIN_NEIGHBOURS and (support[~members] == 0).all()
    # Too few tracked neighbours, or neighbours on a line, predict nothing.
    few = np.zeros(60, dtype=bool)
    few[[20, 21, 22]] = True
    assert not hood.fit(current, few)[3].any()
    line = np.column_stack([np.arange(30.0), np.zeros(30)])
    assert not recovery.Neighbourhood(line, np.ones(30, dtype=bool)).fit(line + 1.0, np.ones(30, dtype=bool))[3].any()
    # One point, or none at all, is no neighbourhood (and no error).
    for count in (0, 1):
        tiny = recovery.Neighbourhood(reference[:count], np.ones(count, dtype=bool))
        assert not tiny.fit(reference[:count], np.ones(count, dtype=bool))[3].any()


def test_frame_motion_and_content_shift():
    rng = np.random.default_rng(5)
    previous = rng.uniform(0, 100, (20, 2))
    linear = np.array([[1.05, 0.02], [0.0, 0.97]])
    a, b = recovery.affine_motion(previous, previous @ linear.T + [3.0, -2.0])
    assert np.allclose(a, linear) and np.allclose(b, [3.0, -2.0])
    # Too few points, points on a line, or a map that mirrors the material say nothing.
    assert recovery.affine_motion(previous[:5], previous[:5] + [1.5, 0.5]) is None
    assert recovery.affine_motion(previous[:0], previous[:0]) is None
    line = np.column_stack([np.arange(10.0), 2.0 * np.arange(10.0)])
    assert recovery.affine_motion(line, line + 1.0) is None
    assert recovery.affine_motion(previous, previous * [1.0, -1.0]) is None
    # The content shift has the sign of the motion from the first frame to the second.
    base = np.real(np.fft.ifft2(_speckle_spectrum(200, 260)))
    first = _to_uint8(base, base)
    second = np.roll(first, (9, -14), axis=(0, 1))  # 14 px left, 9 px down
    shift = recovery.content_shift(first, second, np.float64([[100, 80], [180, 140]]), 30.0)
    assert np.allclose(shift, [-14.0, 9.0], atol=0.5), shift
    assert np.array_equal(recovery.content_shift(first[:4, :4], first[:4, :4], [[1, 1]], 1.0), np.zeros(2))
    assert np.allclose(recovery.content_shift(first, first, np.zeros((0, 2)), 4.0), 0.0, atol=0.05)
    # A large area is reduced before it is correlated; the shift comes back in full pixels.
    big = cv2.resize(first, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
    moved = np.roll(big, (30, -48), axis=(0, 1))
    assert max(big.shape) > recovery.SHIFT_MAX_SIDE
    wide = recovery.content_shift(big, moved, np.float64([[60, 60], [1500, 1140]]), 30.0)
    assert np.allclose(wide, [-48.0, 30.0], atol=2.0), wide
    # A single point still gets an area large enough to correlate.
    assert np.allclose(recovery.content_shift(first, second, [[130.0, 100.0]], 4.0), [-14.0, 9.0], atol=0.5)
    assert recovery.gate_for(11) == recovery.GATE_PIXELS and recovery.gate_for(80) == 10.0


def test_matcher_results_do_not_depend_on_the_other_rows():
    frames, seeds, truth = _frames(hidden=())
    for method in ("lk_affine", "dic"):
        algorithm = trackers.get(method)
        matcher = algorithm.start_recovery(_params(method, recover=True), frames[0], seeds)
        assert matcher is not None and matcher.usable.all()
        rows = np.arange(len(seeds))
        guess = truth[6] + 0.8
        shapes = np.tile(_matrix(6), (len(seeds), 1, 1))
        found, ok, err, out = matcher.match(frames[6], rows, guess, shapes)
        assert ok.all() and np.linalg.norm(found - truth[6], axis=1).max() < 0.1
        assert np.allclose(out, _matrix(6), atol=0.02) and np.all(err < 0.1)
        part = rows[[3, 17, 40]]
        some = matcher.match(frames[6], part, guess[part], shapes[part])
        assert np.array_equal(some[0], found[part]) and np.array_equal(some[2], err[part])
        # A guess far off scores too low at the start and is given up without iterating.
        off = matcher.match(frames[6], rows, guess + 25.0, shapes, min_start_score=0.5)
        assert not off[1].any()
        empty = matcher.match(frames[6], rows[:0], guess[:0], shapes[:0])
        assert empty[0].shape == (0, 2) and empty[3].shape == (0, 2, 2)
        # A point whose window cannot be matched is never "found".
        edge = np.float32([[4.0, 4.0], [130.3, 100.3]])
        weak = algorithm.start_recovery(_params(method, recover=True), frames[0], edge)
        assert list(weak.usable) == [False, True]
        assert list(weak.match(frames[1], [0, 1], edge.astype(float), np.tile(np.eye(2), (2, 1, 1)))[1]) == [False, True]


# ------------------------------------------------------------- results and files
def _tracked(method="lk_affine", **overrides):
    frames, seeds, truth = _frames()
    return track(frames, 0, N_FRAMES - 1, seeds, _params(method, recover=True, **overrides),
                 method=method), seeds, truth


def test_result_validates_recovered_entries():
    result, _, _ = _tracked()
    arrays = {name: getattr(result, name) for name in tracker_io.RESULT_ARRAY_DTYPES}
    base = dict(reference_index=0, last_index=N_FRAMES - 1, **arrays)
    bad = np.array(result.recovered_fw)
    bad[np.argwhere(result.status_fw == 0)[0][0], np.argwhere(result.status_fw == 0)[0][1]] = True
    for wrong in (dict(recovered_fw=bad), dict(recovered_fw=np.zeros((2, 2), dtype=bool)),
                  dict(loss_reason_fw=np.full(result.n_points, 99)),
                  dict(loss_score_bw=np.zeros(3)), dict(shape_fw=np.zeros((2, 2)))):
        try:
            TrackerResult(**base, **wrong)
        except ValueError:
            continue
        raise AssertionError(f"{list(wrong)} must be rejected")
    # A result built without the optional arrays (an older file) derives what it can.
    plain = TrackerResult(**base)
    assert not plain.recovered_fw.any() and plain.recovered_fw.shape == result.status_fw.shape
    own_lost = ~result.status_fw.astype(bool).all(axis=0)
    assert np.array_equal(plain.loss_reason_fw != trackers.TRACKED, own_lost)
    assert np.isnan(plain.loss_score_fw).all() and plain.shape_fw is None
    for name in ("recovered_fw", "loss_reason_fw", "loss_score_fw"):
        assert not getattr(result, name).flags.writeable


def test_recovered_results_survive_tracker_files():
    result, seeds, _ = _tracked()
    arrays = {name: getattr(result, name)
              for name in (*tracker_io.RESULT_ARRAY_DTYPES, *tracker_io.OPTIONAL_RESULT_ARRAYS)}
    common = dict(total_images=N_FRAMES, reference_index=0, last_index=N_FRAMES - 1, current_index=0,
                  features=seeds, roi_corners=None, active_mask=np.ones(len(seeds), dtype=bool),
                  win_size=result.win_size, lk_params={}, shi_tomasi_params={}, grid_params={},
                  sequence_fingerprint="a" * 64, error_kind=result.error_kind,
                  tracking_params=dict(result.tracking_params), tracking_method="lk_affine")
    path = os.path.join(tempfile.mkdtemp(prefix="trk_"), "recovered.npz")
    tracker_io.save_trackers(path, result_arrays=arrays, **common)
    bundle = tracker_io.load_trackers(path)
    assert bundle["file_version"] == tracker_io.RECOVERY_VERSION
    for name, value in arrays.items():
        assert np.array_equal(bundle["result_arrays"][name], value, equal_nan=True), name
    loaded = TrackerResult(reference_index=0, last_index=N_FRAMES - 1, win_size=bundle["win_size"],
                           error_kind=bundle["error_kind"], tracking_params=bundle["tracking_params"],
                           tracking_method=bundle["tracking_method"], **bundle["result_arrays"])
    assert _same_result(loaded, result) and np.array_equal(loaded.recovered_fw, result.recovered_fw)

    # Without the marks the same statuses are a revived track, which stays an error ...
    stripped = {k: v for k, v in arrays.items() if not k.startswith("recovered_")}
    try:
        tracker_io.tracker_arrays(result_arrays=stripped, **common)
    except ValueError as exc:
        assert "cumulative" in str(exc)
    else:
        raise AssertionError("revived tracks without recovery marks must be rejected")
    # ... and marks on entries that are not valid are refused too.
    wrong = dict(arrays, recovered_fw=np.ones_like(result.recovered_fw))
    try:
        tracker_io.tracker_arrays(result_arrays=wrong, **common)
    except ValueError:
        pass
    else:
        raise AssertionError("recovery marks on invalid entries must be rejected")

    # A result without recovered entries is written as before (older builds read it).
    frames, _, _ = _frames()
    plain = track(frames, 0, N_FRAMES - 1, seeds, _params("lk_affine"), method="lk_affine")
    plain_arrays = {name: getattr(plain, name)
                    for name in (*tracker_io.RESULT_ARRAY_DTYPES, *tracker_io.OPTIONAL_RESULT_ARRAYS)}
    written = tracker_io.tracker_arrays(result_arrays=plain_arrays, **common)
    assert "recovered_fw" not in written and "loss_reason_fw" in written
    plain_path = os.path.join(os.path.dirname(path), "plain.npz")
    tracker_io.save_trackers(plain_path, result_arrays=plain_arrays, **common)
    reread = tracker_io.load_trackers(plain_path)
    assert reread["file_version"] == tracker_io.VERSION
    assert np.array_equal(reread["result_arrays"]["loss_reason_fw"], plain.loss_reason_fw)
    assert "recovered_fw" not in reread["result_arrays"]
    # A reason code from a newer build reads as "lost", not as an error.
    future = dict(plain_arrays, loss_reason_fw=np.where(plain.loss_reason_fw > 0, 200, 0))
    tracker_io.save_trackers(plain_path, result_arrays=future, **common)
    codes = tracker_io.load_trackers(plain_path)["result_arrays"]["loss_reason_fw"]
    assert set(np.unique(codes)) <= {trackers.TRACKED, trackers.LOST}


def test_quality_and_cleanup_count_recovered_frames():
    result, seeds, _ = _tracked()
    quality = frame_quality(result, None)
    assert np.array_equal(quality.n_recovered, result.recovered_fw.sum(axis=1))
    assert quality.n_valid[HIDDEN[0]] < quality.n_valid[-1] == len(seeds)  # it rises again
    half = np.arange(len(seeds)) % 2 == 0
    assert np.array_equal(frame_quality(result, half).n_recovered, result.recovered_fw[:, half].sum(axis=1))
    metrics = compute_metrics(result, None, (200, 260))
    counts = result.recovered_fw.sum(axis=0)
    assert np.array_equal(metrics.recovered_count, counts) and counts.max() > 0
    assert np.array_equal(metrics.fail_count_fw, (result.status_fw == 0).sum(axis=0))
    keep = build_mask(metrics, thresholds_from_filters(recovered=0))
    assert np.array_equal(keep, counts == 0) and 0 < keep.sum() < len(seeds)
    assert build_mask(metrics, thresholds_from_filters(recovered=N_FRAMES)).all()
    # "Complete tracks" still means valid on every frame: a point with a hidden frame is not.
    complete = build_mask(metrics, thresholds_from_filters(fw_failures=0, bw_failures=0))
    assert np.array_equal(complete, result.status_fw.all(axis=0) & result.status_bw.all(axis=0))


# ------------------------------------------------------------------ the session
def _session(method="lk_affine"):
    frames, seeds, truth = _frames()
    session = Session()
    session.open_directory(_on_disk(frames))
    session.set_seeds(seeds)
    return session, seeds, truth


def test_session_tracks_exports_and_cleans_up_with_recovery():
    session, seeds, truth = _session()
    recorder = session.start_recording()
    result = session.track(method="lk_affine", win_size=21, recover=True)
    assert result.has_recovered and session.tracking_params["recover"] is True
    assert np.array_equal(session.recovered(), result.recovered_fw)
    assert f"{int(result.recovered_fw.sum())} positions recovered" in session.summary()
    valid = session.valid()
    assert valid[-1].all() and not valid.all()
    complete = valid.all(axis=0)
    folder = tempfile.mkdtemp(prefix="export_")

    # The default exports are unchanged: complete tracks only, no NaN.
    path, _, shape = session.export_npy(os.path.join(folder, "coords.npy"))
    assert shape == (N_FRAMES, int(complete.sum()), 2) and np.isfinite(np.load(path)).all()
    with np.load(os.path.join(folder, "coords.bundle.npz")) as bundle:
        assert "valid" not in bundle.files

    path, _, shape = session.export_npy(os.path.join(folder, "all.npy"), complete_only=False)
    coords = np.load(path)
    assert shape == (N_FRAMES, len(seeds), 2)
    assert np.array_equal(np.isfinite(coords).all(axis=2), valid)  # NaN exactly where not valid
    assert np.linalg.norm(coords - truth, axis=2)[result.recovered_fw].max() < 0.1
    with np.load(os.path.join(folder, "all.bundle.npz")) as bundle:
        assert np.array_equal(bundle["valid"], valid)
        assert np.array_equal(bundle["point_ids"], np.arange(len(seeds)))

    csv_path, _ = session.export_csv(os.path.join(folder, "all.csv"), complete_only=False)
    with open(csv_path, newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == N_FRAMES + 1 and len(rows[0]) == 1 + 2 * len(seeds)
    cells = np.array([[cell != "" for cell in row[1:]] for row in rows[1:]])
    assert np.array_equal(cells[:, 0::2], valid) and np.array_equal(cells[:, 1::2], valid)
    for bad in (None, 1, "no"):
        try:
            session.export_npy(os.path.join(folder, "bad.npy"), complete_only=bad)
        except ValueError:
            continue
        raise AssertionError(f"complete_only={bad!r} must be rejected")

    # Cleanup can drop what needed recovery; a strain is fitted on the frames a point is valid.
    assert np.array_equal(session.cleanup_mask(recovered=0), ~result.recovered_fw.any(axis=0))
    field = session.strain()
    assert np.isfinite(field.exx[-1]).sum() > 0.8 * len(seeds)
    removed = session.cleanup(recovered=0)
    assert removed == int(result.recovered_fw.any(axis=0).sum()) and session.n_active == len(seeds) - removed
    assert not session.recovered().any()
    script = recorder.script()
    session.stop_recording()
    assert "recover=True" in script and "complete_only=False" in script, script
    assert "session.cleanup(recovered=0)" in script
    assert script.count("complete_only") == 2  # the default stays out of the macro

    # The macro reproduces the result; a project file keeps it.
    replay = Session()
    code = script.split("session = get_session()", 1)[1]
    replay.open_directory(session.source_dir)
    replay.set_seeds(seeds)
    exec(compile(code, "<macro>", "exec"), {"session": replay})  # (writes the exports again)
    assert _same_result(replay.result, result) and np.array_equal(replay.result.recovered_fw, result.recovered_fw)
    assert np.array_equal(replay.active_mask, session.active_mask)
    project = session.save_project(os.path.join(folder, "p.ecmproj"))
    reopened = Session()
    reopened.open_project(project)
    assert _same_result(reopened.result, result)
    assert np.array_equal(reopened.result.recovered_fw, result.recovered_fw)
    assert np.array_equal(reopened.result.loss_reason_fw, result.loss_reason_fw)
    assert np.array_equal(reopened.active_mask, session.active_mask)


def test_session_rejects_recover_where_it_does_not_exist():
    session, _, _ = _session()
    try:
        session.track(method="lk", recover=True)
    except TypeError as exc:
        assert "recover" in str(exc)
    else:
        raise AssertionError("plain LK has no recover parameter")
    for bad in (1, "yes", None):
        try:
            session.set_tracking_method("dic", recover=bad)
        except ValueError:
            continue
        raise AssertionError(f"recover={bad!r} must be rejected")
    assert session.result is None


# ---------------------------------------------------------------------- the GUI
def _window():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.main_window import MainWindow

    frames, seeds, truth = _frames()
    window = MainWindow()
    window.resize(1100, 760)
    window.show()
    window.session.open_directory(_on_disk(frames))
    window.session.set_seeds(seeds)
    return window, seeds


def test_window_shows_and_exports_recovered_points():
    from PySide6.QtWidgets import QFileDialog

    from app.gui.cleanup_dialog import CleanupDialog

    window, seeds = _window()
    try:
        window.session.set_tracking_method("lk_affine", win_size=21, recover=True)
        window._run_tracking()
        result = window.state.result
        assert result is not None and result.has_recovered
        message = window.statusBar().currentMessage()
        assert f"Recovered {int(result.recovered_fw.sum())} positions" in message, message
        # Every frame paints: rings for recovered points, trails across their gaps.
        for trail in ("previous", "full", "none"):
            window.session.set_display_params(trail=trail, show_vectors=trail == "full")
            for frame in range(N_FRAMES):
                window.session.set_current_frame(frame)
                assert not window.canvas.grab().isNull()
        # The timeline's lane rises again, and says how many of the valid points were recovered.
        cut = HIDDEN[1] + 1
        tip = window.timeline.bar._tooltip(cut)
        assert f"{int(result.recovered_fw[cut].sum())} of them recovered" in tip, tip
        assert "recovered" not in window.timeline.bar._tooltip(1)
        assert not window.timeline.bar.grab().isNull()

        # Export: complete tracks by default, every active point with the option.
        folder = tempfile.mkdtemp(prefix="gui_export_")
        complete = int(result.status_fw.all(axis=0).sum())
        recorder = window.session.start_recording()
        with patch.object(QFileDialog, "getSaveFileName",
                          return_value=(os.path.join(folder, "a.npy"), "")):
            window._export()
        assert np.load(os.path.join(folder, "a.npy")).shape[1] == complete
        window.export_incomplete_action.setChecked(True)
        with patch.object(QFileDialog, "getSaveFileName",
                          return_value=(os.path.join(folder, "b.npy"), "")):
            window._export()
        with patch.object(QFileDialog, "getSaveFileName",
                          return_value=(os.path.join(folder, "b.csv"), "")):
            window._export_csv()
        assert np.load(os.path.join(folder, "b.npy")).shape[1] == len(seeds)
        script = recorder.script()
        window.session.stop_recording()
        assert script.count("session.export_npy(") == 2 and script.count("session.export_csv(") == 1
        assert script.count("complete_only") == 2 and script.count("complete_only=False") == 2, script

        # With the option, points that are valid on no complete track can still be exported.
        window.session.remove_points(np.flatnonzero(result.status_fw.all(axis=0)).tolist())
        assert window.export_toolbar_action.isEnabled()
        window.export_incomplete_action.setChecked(False)
        assert not window.export_toolbar_action.isEnabled()
        window.session.undo_cleanup()

        # The Cleanup dialog offers "Frames recovered" only for a result that has some.
        window._open_cleanup()
        dialog = window._cleanup_dialog
        assert isinstance(dialog, CleanupDialog) and dialog.recovered.enable.isEnabled()
        dialog.recovered.enable.setChecked(True)
        dialog.recovered.value_box.setValue(0)
        _APP.processEvents()
        assert window._preview_keep is not None
        assert np.array_equal(window._preview_keep, ~result.recovered_fw.any(axis=0))
        dialog.close()
        window.session.track(recover=False)
        window._open_cleanup()
        assert not window._cleanup_dialog.recovered.enable.isEnabled()
        window._cleanup_dialog.close()
    finally:
        close_discarding(window)


def test_tracker_dialog_offers_recovery():
    from app.gui.dialogs import TrackerDialog

    window, _ = _window()
    try:
        def exec_(dialog):
            assert "recover" not in dialog.form._fields["lk"]
            dialog.method.setCurrentIndex(dialog.method.findData("dic"))
            box = dialog.field("recover")
            assert box.isVisibleTo(dialog) and not box.isChecked() and box.toolTip()
            box.setChecked(True)
            return True

        with patch.object(TrackerDialog, "exec", new=exec_):
            window._open_tracker_dialog()
        assert window.session.tracking_method == "dic" and window.session.tracking_params["recover"] is True
    finally:
        close_discarding(window)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
