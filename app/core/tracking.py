"""The tracking pipeline: forward + backward passes of a pluggable algorithm.

The pipeline is algorithm-independent; the frame-to-frame step comes from the selected
:mod:`app.core.trackers` algorithm (pyramidal Lucas-Kanade by default).

An algorithm that declares ``parallel = True`` has its points split into fixed-size chunks
(:data:`CHUNK_POINTS`), each tracked by its own step. The chunks are independent, so they can be
spread over worker processes (:mod:`app.core.track_workers`); because the chunk layout never
depends on the number of workers, the result is the same with one process or many.

An algorithm that offers it (``start_recovery``, the ``recover`` parameter) has the points each
pass lost looked for again afterwards, from where their tracked neighbours are
(:mod:`app.core.recovery`). That runs in this process on the pass's complete arrays, so it does
not depend on the number of workers either.
"""
import os
import warnings
from typing import Callable, List, NamedTuple, Optional

import numpy as np

from app.core import trackers
from app.core.image_sequence import ImageSequence
from app.core.result import TrackerResult
from app.core.trackers.base import LOSS_REASONS, LOST, NO_SEED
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


class PassArrays(NamedTuple):
    """What one pass found for a set of points, in *pass order* (row 0 = the pass's first
    frame): the reference frame for the forward pass, the last frame for the backward one."""

    coords: np.ndarray  # (n, P, 2) float32
    status: np.ndarray  # (n, P) uint8
    err: np.ndarray  # (n, P) float32
    loss_reason: np.ndarray  # (P,) uint8, a trackers.LOSS_REASONS code (0 = never lost)
    loss_score: np.ndarray  # (P,) float32, the score that was not good enough (NaN = none)
    shapes: Optional[np.ndarray] = None  # (n, P, 2, 2) float32 when recorded (NaN = unknown)


class _Lane:
    """One chunk of points through one pass. Results are stored at the *position within the
    pass's frame order* (index 0 = the seed frame)."""

    def __init__(self, n: int, seed_pts, step, seed_valid=None, record_shapes: bool = False):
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
        # Why each point's track ended (0: it has not), and the score that was not enough.
        self.loss_reason = np.where(self.alive, 0, NO_SEED).astype(np.uint8)
        self.loss_score = np.full(p, np.nan, dtype=np.float32)
        self.shapes = None
        if record_shapes:
            self.shapes = np.full((n, p, 2, 2), np.nan, dtype=np.float32)
            self.shapes[0, self.alive] = np.eye(2, dtype=np.float32)

    def advance(self, i: int, prev_gray, cur_gray) -> None:
        """Run the algorithm's step (see trackers.Step) for the transition into position ``i``."""
        coords, alive = self.coords, self.alive
        p = len(alive)
        was_alive = alive.copy()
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
        self._note_losses(was_alive & ~alive)
        if self.shapes is not None and alive.any():
            shapes = getattr(self.step, "shapes", None)
            shapes = shapes() if callable(shapes) else None
            if shapes is not None and np.shape(shapes) == (p, 2, 2):
                self.shapes[i, alive] = np.asarray(shapes, dtype=np.float32)[alive]

    def _note_losses(self, lost: np.ndarray) -> None:
        """Remember why the points ``lost`` in the last step ended, as far as the step says."""
        if not lost.any():
            return
        p = len(lost)
        self.loss_reason[lost] = LOST
        reasons = getattr(self.step, "loss_reasons", None)
        if reasons is not None and np.shape(reasons) == (p,):
            reasons = np.asarray(reasons)
            known = lost & np.isin(reasons, [code for code in LOSS_REASONS if code])
            self.loss_reason[known] = reasons[known]
        scores = getattr(self.step, "loss_scores", None)
        if scores is not None and np.shape(scores) == (p,):
            scores = np.asarray(scores, dtype=np.float32)
            known = lost & np.isfinite(scores)
            self.loss_score[known] = scores[known]

    def arrays(self) -> PassArrays:
        return PassArrays(self.coords, self.status, self.err, self.loss_reason, self.loss_score,
                          self.shapes)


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


def track_pass(get_gray, frame_order, seed_chunks, valid_chunks, algorithm, params: dict,
               progress: Optional[ProgressCb] = None, *, total: Optional[int] = None,
               done0: int = 0, record_shapes: bool = False) -> Optional[List[PassArrays]]:
    """One pass along ``frame_order`` (global frame indices): each array of ``seed_chunks``
    (positions on ``frame_order[0]``) tracked with its own step of ``algorithm``.
    ``valid_chunks`` gives, per chunk, which seeds are valid (None: all); the others stay
    invalid throughout.

    Returns one :class:`PassArrays` per chunk, or None if ``progress(done, total)`` asked to
    cancel; ``done`` counts the frame transitions from ``done0``, ``total`` defaults to the
    transitions of this pass.
    """
    n = len(frame_order)
    if total is None:
        total = n - 1
    # One chunk needs no sharing; the hook never changes a result, so skipping it is safe.
    prepare = getattr(algorithm, "prepare_steps", None) if len(seed_chunks) > 1 else None
    if valid_chunks is None:
        valid_chunks = [None] * len(seed_chunks)
    lanes = [_Lane(n, seeds, algorithm.start_pass(params), seed_valid=valid,
                   record_shapes=record_shapes)
             for seeds, valid in zip(seed_chunks, valid_chunks)]
    if _track_pass(get_gray, list(frame_order), lanes, progress, total, done0, prepare) is None:
        return None
    return [lane.arrays() for lane in lanes]


def track_chunks(get_gray, reference_index: int, last_index: int, seed_chunks, algorithm,
                 params: dict, progress: Optional[ProgressCb] = None, *,
                 record_shapes: bool = False):
    """Both passes for each array of ``seed_chunks``, without a recovery in between: forward
    (reference -> last), then backward seeded from the forward pass's last-frame positions.

    Returns, per chunk, ``(forward, backward)``, two :class:`PassArrays` each in its own pass
    order, or None if ``progress(done, total)`` asked to cancel.
    """
    steps = last_index - reference_index
    total = 2 * steps
    forward = track_pass(get_gray, range(reference_index, last_index + 1), seed_chunks, None,
                         algorithm, params, progress, total=total, record_shapes=record_shapes)
    if forward is None:
        return None
    backward = track_pass(get_gray, range(last_index, reference_index - 1, -1),
                          *backward_seeds(forward), algorithm, params, progress,
                          total=total, done0=steps)
    if backward is None:
        return None
    return list(zip(forward, backward))


def backward_seeds(forward: List[PassArrays]):
    """``(seed_chunks, valid_chunks)`` of the backward pass: the forward pass's last-frame
    positions. A point that is not valid there has no trustworthy seed: it stays invalid
    throughout the backward pass, so FB metrics cannot be rescued by garbage."""
    return ([part.coords[-1] for part in forward],
            [part.status[-1].astype(bool) for part in forward])


def _merge(parts: List[PassArrays]) -> PassArrays:
    """The chunks of a pass side by side (writable arrays: a recovery fills them in)."""
    if len(parts) == 1:
        return parts[0]
    shapes = None
    if all(part.shapes is not None for part in parts):
        shapes = np.concatenate([part.shapes for part in parts], axis=1)
    return PassArrays(
        np.concatenate([part.coords for part in parts], axis=1),
        np.concatenate([part.status for part in parts], axis=1),
        np.concatenate([part.err for part in parts], axis=1),
        np.concatenate([part.loss_reason for part in parts]),
        np.concatenate([part.loss_score for part in parts]),
        shapes,
    )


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


class _Run:
    """One tracking run: where its frames come from, and how its passes are computed (worker
    processes while they work, else this process)."""

    def __init__(self, sequence, normalized, reference_index, last_index, algorithm, params,
                 processes, record_shapes):
        self.sequence = sequence
        self.normalized = normalized
        self.get_gray = sequence.load_gray if normalized is None else normalized.load_gray
        self.reference_index = reference_index
        self.last_index = last_index
        self.algorithm = algorithm
        self.params = params
        self.processes = processes
        self.record_shapes = record_shapes

    def _in_workers(self, call):
        """``call(track_workers)`` while worker processes are in use; None once they are not
        (the caller then tracks here: the chunks are the same, so is the result)."""
        if self.processes < 2:
            return None
        from app.core import track_workers  # deferred: only parallel runs need it

        try:
            return call(track_workers), True
        except track_workers.WorkersUnavailable as exc:
            warnings.warn(f"Tracking without worker processes: {exc}", RuntimeWarning, stacklevel=4)
            self.processes = 1
            return None

    def both_passes(self, chunks, progress):
        """Forward and backward without a recovery: per chunk ``(forward, backward)``."""
        done = self._in_workers(lambda workers: workers.track_chunks(
            self.sequence, self.reference_index, self.last_index, chunks, self.algorithm,
            self.params, progress, self.processes, normalized=self.normalized))
        if done is not None:
            return done[0]
        return track_chunks(self.get_gray, self.reference_index, self.last_index, chunks,
                            self.algorithm, self.params, progress,
                            record_shapes=self.record_shapes)

    def one_pass(self, frame_order, chunks, valid, progress, total, done0, record_shapes=False):
        done = self._in_workers(lambda workers: workers.track_pass(
            self.sequence, list(frame_order), chunks, valid, self.algorithm, self.params,
            progress, self.processes, normalized=self.normalized, total=total, done0=done0))
        if done is not None:
            return done[0]
        return track_pass(self.get_gray, frame_order, chunks, valid, self.algorithm,
                          self.params, progress, total=total, done0=done0,
                          record_shapes=record_shapes)


def _recovering_run(run: _Run, seed_pts, chunks, matcher, progress_cb, n):
    """Forward pass, recovery, backward pass, recovery. Returns ``(forward, backward,
    recovered_fw, recovered_bw)`` with the passes merged and in pass order, or None if cancelled.

    Progress stays ``(done, total)`` with ``total = 2 * (n - 1)``: each pass and each recovery
    is ``n - 1`` half steps.
    """
    from app.core import recovery  # deferred: needs scipy

    steps = n - 1
    total = 2 * steps
    algorithm, params = run.algorithm, run.params
    gate = recovery.gate_for(algorithm.window_size(params))

    def halves(offset):
        """A progress callback counting half steps from ``offset`` half steps."""
        if progress_cb is None:
            return None
        return lambda done, _total=None: progress_cb((offset + done) // 2, total)

    def recover(frame_order, arrays, matcher, offset):
        report = halves(offset)
        return recovery.recover(
            run.get_gray, list(frame_order), arrays.coords, arrays.status, arrays.err, matcher,
            gate, None if report is None else (lambda row: report(row - 1)), arrays.shapes)

    forward_order = range(run.reference_index, run.last_index + 1)
    parts = run.one_pass(forward_order, chunks, None, halves(0), steps, 0, run.record_shapes)
    if parts is None:
        return None
    forward = _merge(parts)
    recovered_fw = recover(forward_order, forward, matcher, steps)
    if recovered_fw is None:
        return None

    backward_order = range(run.last_index, run.reference_index - 1, -1)
    seeds, valid = forward.coords[-1], forward.status[-1].astype(bool)
    seed_chunks = _seed_chunks(seeds, algorithm)
    valid_chunks = _seed_chunks(valid, algorithm)
    parts = run.one_pass(backward_order, seed_chunks, valid_chunks, halves(2 * steps), steps, 0)
    if parts is None:
        return None
    backward = _merge(parts)
    recovered_bw = np.zeros_like(recovered_fw)
    if valid.any():
        matcher = algorithm.start_recovery(params, run.get_gray(run.last_index), seeds)
        if matcher is not None:
            recovered_bw = recover(backward_order, backward, matcher, 3 * steps)
            if recovered_bw is None:
                return None
    if progress_cb is not None and progress_cb(total, total):
        return None
    return forward, backward, recovered_fw, recovered_bw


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
    record_shapes: bool = False,
) -> Optional[TrackerResult]:
    """Track seed_pts forward (reference->last) then backward (last->reference, seeded from
    the forward result's last-frame positions) with the registered algorithm `method`, using
    its flat `params`. Returns None if cancelled via progress_cb.

    ``workers`` is the largest number of worker processes a ``parallel`` algorithm may use
    (0 = automatic, see :func:`default_workers`); it changes the run time, never the result.

    ``normalized`` is a :class:`~app.core.normalization.NormalizedFrames` view of ``sequence``:
    the tracker then reads its intensity-normalized frames instead of the original ones.

    With an algorithm's ``recover`` parameter the points each pass lost are looked for again
    (:mod:`app.core.recovery`); the result's ``recovered_fw`` / ``recovered_bw`` mark what was
    found that way. Validity is then no longer cumulative: a point can be invalid on some
    frames and valid again later.

    ``record_shapes`` keeps every point's local deformation gradient per frame of the forward
    pass (``result.shape_fw``, as far as the algorithm estimates one). It is meant for a few
    points (a preview): the run then stays in this process.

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
    reference_gray = get_gray(reference_index)
    h, w = reference_gray.shape[:2]
    if np.any(seed_pts < 0) or np.any(seed_pts[:, 0] >= w) or np.any(seed_pts[:, 1] >= h):
        raise ValueError("Tracking seeds must be inside the reference image")
    n = last_index - reference_index + 1
    chunks = _seed_chunks(seed_pts, algorithm)
    processes = 1 if record_shapes else _process_count(workers, len(chunks), n, len(seed_pts))
    if processes > 1:
        from app.core import track_workers  # deferred: only parallel runs need it

        if not track_workers.supports(sequence, algorithm):
            processes = 1
    run = _Run(sequence, normalized, reference_index, last_index, algorithm, params, processes,
               bool(record_shapes))

    matcher = algorithm.start_recovery(params, reference_gray, seed_pts) if n > 1 else None
    if matcher is None:
        parts = run.both_passes(chunks, progress_cb)
        if parts is None:
            return None
        forward = _merge([fw for fw, _ in parts])
        backward = _merge([bw for _, bw in parts])
        recovered_fw = recovered_bw = None
    else:
        done = _recovering_run(run, seed_pts, chunks, matcher, progress_cb, n)
        if done is None:
            return None
        forward, backward, recovered_fw, recovered_bw = done

    # Reindex the backward arrays from pass order (last..reference) to cut order.
    coords_bw, status_bw, err_bw = (a[::-1].copy() for a in backward[:3])
    if recovered_bw is not None:
        recovered_bw = recovered_bw[::-1].copy()
    fb_mean, fb_max = _compute_fb_errors(forward.coords, coords_bw, forward.status, status_bw)

    return TrackerResult(
        reference_index=reference_index,
        last_index=last_index,
        coords_fw=forward.coords,
        status_fw=forward.status,
        err_fw=forward.err,
        coords_bw=coords_bw,
        status_bw=status_bw,
        err_bw=err_bw,
        fb_mean_error=fb_mean,
        fb_max_error=fb_max,
        win_size=algorithm.window_size(params),
        error_kind=algorithm.error_kind(params),
        tracking_params=dict(params),
        tracking_method=algorithm.id,
        recovered_fw=recovered_fw,
        recovered_bw=recovered_bw,
        loss_reason_fw=forward.loss_reason,
        loss_reason_bw=backward.loss_reason,
        loss_score_fw=forward.loss_score,
        loss_score_bw=backward.loss_score,
        shape_fw=forward.shapes,
    )
