"""The tracking pipeline: forward + backward passes of a pluggable algorithm.

The pipeline is algorithm-independent; the frame-to-frame step comes from the selected
:mod:`app.core.trackers` algorithm (pyramidal Lucas-Kanade by default).

An algorithm that declares ``parallel = True`` has its points split into fixed-size chunks
(:data:`CHUNK_POINTS`), each tracked by its own step. The chunks are independent, so they can be
spread over worker processes (:mod:`app.core.track_workers`); because the chunk layout never
depends on the number of workers, the result is the same with one process or many.
"""
import os
import warnings
from typing import Callable, List, Optional

import numpy as np

from app.core import trackers
from app.core.image_sequence import ImageSequence
from app.core.result import TrackerResult
from app.core.trackers.lk import DEFAULT_LK  # noqa: F401  (re-exported for existing callers)

ProgressCb = Callable[[int, int], bool]  # (done, total) -> cancel?

#: Points per chunk of a parallel algorithm. Fixed, so results do not depend on the machine.
CHUNK_POINTS = 128
#: Worker processes are only started for at least this many points x frames: below it, starting
#: them costs more than they save.
MIN_PARALLEL_WORK = 8000
#: Upper bound of the automatic worker count (``workers=0``).
MAX_AUTO_WORKERS = 8


def default_workers() -> int:
    """The automatic worker count: half the logical CPUs, at most :data:`MAX_AUTO_WORKERS`."""
    return max(1, min(MAX_AUTO_WORKERS, (os.cpu_count() or 1) // 2))


class _Lane:
    """One chunk of points through one pass. Results are stored at the *position within the
    pass's frame order* (index 0 = the seed frame)."""

    def __init__(self, n: int, seed_pts, step, seed_valid=None):
        p = len(seed_pts)
        self.step = step
        self.coords = np.zeros((n, p, 2), dtype=np.float32)
        self.status = np.zeros((n, p), dtype=np.uint8)
        self.err = np.zeros((n, p), dtype=np.float32)
        self.coords[0] = seed_pts
        self.alive = (
            np.ones(p, dtype=bool)
            if seed_valid is None
            else np.asarray(seed_valid, dtype=bool).reshape(p).copy()
        )
        self.status[0] = self.alive.astype(np.uint8)
        self.err[0, ~self.alive] = np.inf
        self.prev_pts = np.asarray(seed_pts).reshape(-1, 2).astype(np.float32)

    def advance(self, i: int, prev_gray, cur_gray) -> None:
        """Run the algorithm's step (see trackers.Step) for the transition into position ``i``."""
        coords, alive = self.coords, self.alive
        p = len(alive)
        nxt, st, er = self.step(prev_gray, cur_gray, self.prev_pts, alive.copy())
        # A step's status describes only this one frame-to-frame transition. A point that has
        # already been lost must never become valid again: its returned location is undefined and
        # feeding that location into the next transition can create a plausible-looking "revived"
        # track. Keep validity cumulative and freeze dead points at their last valid coordinate.
        if nxt is None or st is None:
            next_pts = coords[i - 1].copy()
            step_valid = np.zeros(p, dtype=bool)
            step_err = np.full(p, np.inf, dtype=np.float32)
        else:
            next_pts = np.array(nxt, dtype=np.float32).reshape(-1, 2)
            step_valid = np.asarray(st).reshape(-1).astype(bool)
            if next_pts.shape != (p, 2) or step_valid.shape != (p,):
                raise ValueError("The tracking algorithm returned an unexpected result shape")
            step_valid &= np.isfinite(next_pts).all(axis=1)
            step_err = (
                np.array(er, dtype=np.float32).reshape(-1)
                if er is not None
                else np.full(p, np.inf, dtype=np.float32)
            )
            if step_err.shape != (p,):
                raise ValueError("The tracking algorithm returned an unexpected error shape")
            step_err[~np.isfinite(step_err)] = np.inf

        alive &= step_valid
        next_pts[~alive] = coords[i - 1, ~alive]
        step_err[~alive] = np.inf
        coords[i] = next_pts
        self.status[i] = alive.astype(np.uint8)
        self.err[i] = step_err
        self.prev_pts = next_pts


def _track_pass(get_gray, frame_order, lanes: List[_Lane], progress, total, done0,
                prepare=None):
    """Advance every lane along ``frame_order`` (global indices), frame by frame, so the lanes
    share each decoded frame. ``prepare`` is the algorithm's ``prepare_steps`` hook, called
    before the lanes of a frame transition. Returns the progress count, or None if cancelled."""
    prev_gray = get_gray(frame_order[0])
    done = done0
    for i in range(1, len(frame_order)):
        cur_gray = get_gray(frame_order[i])
        if prepare is not None:
            prepare([lane.step for lane in lanes], prev_gray, cur_gray,
                    [lane.prev_pts for lane in lanes], [lane.alive.copy() for lane in lanes])
        for lane in lanes:
            lane.advance(i, prev_gray, cur_gray)
        prev_gray = cur_gray
        done += 1
        if progress is not None and progress(done, total):
            return None
    return done


def track_chunks(get_gray, reference_index: int, last_index: int, seed_chunks, algorithm,
                 params: dict, progress: Optional[ProgressCb] = None):
    """Track each array of ``seed_chunks`` with its own step of ``algorithm``: forward
    (reference -> last), then backward seeded from the forward pass's last-frame positions.

    Returns, per chunk, ``(coords_fw, status_fw, err_fw, coords_bw, status_bw, err_bw)`` in cut
    order (row 0 = the reference frame), or None if ``progress(done, total)`` asked to cancel.
    """
    n = last_index - reference_index + 1
    total = 2 * (n - 1)
    # One chunk needs no sharing; the hook never changes a result, so skipping it is safe.
    prepare = getattr(algorithm, "prepare_steps", None) if len(seed_chunks) > 1 else None
    forward = [_Lane(n, seeds, algorithm.start_pass(params)) for seeds in seed_chunks]
    done = _track_pass(get_gray, list(range(reference_index, last_index + 1)), forward,
                       progress, total, 0, prepare)
    if done is None:
        return None
    # Backward pass: seed from forward's last-frame positions, walk last -> reference. A point
    # that did not survive the complete forward pass has no trustworthy last-frame seed: keep it
    # invalid throughout the backward pass so FB metrics cannot be rescued by garbage.
    backward = [
        _Lane(n, lane.coords[n - 1], algorithm.start_pass(params),
              seed_valid=lane.status[n - 1].astype(bool))
        for lane in forward
    ]
    done = _track_pass(get_gray, list(range(last_index, reference_index - 1, -1)), backward,
                       progress, total, done, prepare)
    if done is None:
        return None
    # Reindex backward arrays from pass order (last..reference) to cut order (reference..last).
    return [
        (fw.coords, fw.status, fw.err, bw.coords[::-1].copy(), bw.status[::-1].copy(),
         bw.err[::-1].copy())
        for fw, bw in zip(forward, backward)
    ]


def _compute_fb_errors(coords_fw, coords_bw, status_fw, status_bw):
    diff = np.linalg.norm(coords_fw - coords_bw, axis=2)  # (N, P)
    valid = (status_fw == 1) & (status_bw == 1)  # (N, P)
    if diff.shape[0] == 1:
        zeros = np.zeros(diff.shape[1], dtype=np.float32)
        return zeros, zeros.copy()
    # The last frame is the backward seed, so its discrepancy is identically zero and carries no
    # round-trip information. Including it would systematically bias every FB mean downward.
    valid[-1] = False
    p = diff.shape[1]
    fb_mean = np.full(p, np.inf, dtype=np.float32)
    fb_max = np.full(p, np.inf, dtype=np.float32)
    for j in range(p):
        col = diff[valid[:, j], j]
        if col.size:
            fb_mean[j] = col.mean()
            fb_max[j] = col.max()
    return fb_mean, fb_max


def _seed_chunks(seed_pts: np.ndarray, algorithm) -> list:
    """The point chunks ``algorithm`` tracks independently (one chunk unless it is parallel)."""
    if not getattr(algorithm, "parallel", False) or len(seed_pts) <= CHUNK_POINTS:
        return [seed_pts]
    return [seed_pts[i:i + CHUNK_POINTS] for i in range(0, len(seed_pts), CHUNK_POINTS)]


def _process_count(workers: int, n_chunks: int, n_frames: int, n_points: int) -> int:
    """How many worker processes to use (1 = track in this process)."""
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 0:
        raise ValueError("workers must be an integer >= 0 (0 = automatic)")
    count = min(default_workers() if workers == 0 else workers, n_chunks)
    if count < 2 or n_frames < 2 or n_points * n_frames < MIN_PARALLEL_WORK:
        return 1
    return count


def track(
    sequence: ImageSequence,
    reference_index: int,
    last_index: int,
    seed_pts: np.ndarray,
    params: dict,
    progress_cb: Optional[ProgressCb] = None,
    *,
    method: str = trackers.DEFAULT_METHOD,
    workers: int = 1,
    normalized=None,
) -> Optional[TrackerResult]:
    """Track seed_pts forward (reference->last) then backward (last->reference, seeded from
    the forward result's last-frame positions) with the registered algorithm `method`, using
    its flat `params`. Returns None if cancelled via progress_cb.

    ``workers`` is the largest number of worker processes a ``parallel`` algorithm may use
    (0 = automatic, see :func:`default_workers`); it changes the run time, never the result.

    ``normalized`` is a :class:`~app.core.normalization.NormalizedFrames` view of ``sequence``:
    the tracker then reads its intensity-normalized frames instead of the original ones.

    coords_bw is reindexed so coords_bw[t] aligns with coords_fw[t] (cut 0 = reference).
    """
    algorithm = trackers.get(method)
    seed_pts = np.asarray(seed_pts, dtype=np.float32).reshape(-1, 2)
    if not 0 <= reference_index <= last_index < len(sequence):
        raise ValueError("Tracking range is outside the loaded image sequence")
    if seed_pts.shape[0] == 0 or not np.isfinite(seed_pts).all():
        raise ValueError("Tracking requires at least one finite seed point")
    if normalized is not None and normalized.sequence is not sequence:
        raise ValueError("The normalized frames belong to another image sequence")
    get_gray = sequence.load_gray if normalized is None else normalized.load_gray
    h, w = get_gray(reference_index).shape[:2]
    if np.any(seed_pts < 0) or np.any(seed_pts[:, 0] >= w) or np.any(seed_pts[:, 1] >= h):
        raise ValueError("Tracking seeds must be inside the reference image")
    n = last_index - reference_index + 1
    chunks = _seed_chunks(seed_pts, algorithm)
    processes = _process_count(workers, len(chunks), n, len(seed_pts))

    parts = None
    if processes > 1:
        from app.core import track_workers  # deferred: only parallel runs need it

        if not track_workers.supports(sequence, algorithm):
            processes = 1
    if processes > 1:
        try:
            parts = track_workers.track_chunks(
                sequence, reference_index, last_index, chunks, algorithm, params,
                progress_cb, processes, normalized=normalized)
        except track_workers.WorkersUnavailable as exc:
            # The chunks are the same either way, so tracking here gives the identical result.
            warnings.warn(f"Tracking without worker processes: {exc}",
                          RuntimeWarning, stacklevel=2)
        else:
            if parts is None:
                return None
    if parts is None:
        parts = track_chunks(get_gray, reference_index, last_index, chunks,
                             algorithm, params, progress_cb)
        if parts is None:
            return None

    coords_fw, status_fw, err_fw, coords_bw, status_bw, err_bw = (
        arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)
        for arrays in zip(*parts)
    )
    fb_mean, fb_max = _compute_fb_errors(coords_fw, coords_bw, status_fw, status_bw)

    return TrackerResult(
        reference_index=reference_index,
        last_index=last_index,
        coords_fw=coords_fw,
        status_fw=status_fw,
        err_fw=err_fw,
        coords_bw=coords_bw,
        status_bw=status_bw,
        err_bw=err_bw,
        fb_mean_error=fb_mean,
        fb_max_error=fb_max,
        win_size=algorithm.window_size(params),
        error_kind=algorithm.error_kind(params),
        tracking_params=dict(params),
        tracking_method=algorithm.id,
    )
