"""Tracking a few points as a preview of a tracker's settings (Qt-free).

A full run takes minutes; a few dozen *probe* points take a second or two, and they are tracked
by the same pipeline on the same frames, so a probe's own track is the one a full run gives that
point. (Recovering lost points is the exception: it starts from a point's tracked neighbours,
and a probe run has only the probes, so a full run finds more.) This module is what the Tracker
Lab window and ``session.preview_track`` share:

* :func:`pick_probes` chooses which seed points to try: spread over the specimen, plus the ones
  the current result had most trouble with.
* :class:`FrameStore` keeps the decoded frames of the tracked range, so trying other settings
  again and again decodes every frame only once.
* :func:`run_probe` tracks the probes (in this process, recording each point's local
  deformation) and :func:`summarize` condenses the outcome; :func:`outcomes` and
  :func:`frame_states` classify it per probe and per frame, and :func:`compare` says in words
  how two settings fare on the same probes.
* :func:`explain` says in words what happened to one probe, and :func:`patches` cuts the
  images that show it: the point's reference window next to the current frame, resampled back
  into the reference shape, where a correct track stands still.
"""
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.core import trackers
from app.core.result import TrackerResult
from app.core.tracking import default_workers, track
from app.core.trackers.base import LOSS_REASONS, LOW_SCORE, NO_SEED, TRACKED

#: Probe points tried by default.
DEFAULT_PROBES = 24
#: Share of the probes given to the points the current result had most trouble with.
TROUBLE_SHARE = 3
#: Bytes of decoded gray frames a :class:`FrameStore` keeps (about 1 GiB).
FRAME_BUDGET = 1 << 30
#: Half side (px) of the image patches shown for a probe, as a multiple of the tracker's window.
PATCH_WINDOWS = 1.0
PATCH_MIN_HALF, PATCH_MAX_HALF = 16, 96


def pick_probes(points, count: int = DEFAULT_PROBES, *, result: Optional[TrackerResult] = None,
                active=None) -> np.ndarray:
    """Indices (sorted) of ``count`` of ``points`` (P, 2) to probe.

    The points are spread evenly: starting from the one nearest the centre, each next one is
    the point farthest from those already chosen. With a ``result`` of these points, up to a
    third are first given to its worst ones: those without a valid position on the last frame,
    then the largest mean forward-backward errors (``active``, (P,) bool, limits that to the
    points still in the active set). The choice is deterministic.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    total = len(points)
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("The number of probe points must be a positive integer")
    count = min(int(count), total)
    if count == 0:
        return np.zeros(0, dtype=np.intp)
    chosen = []
    if result is not None and result.n_points == total and count >= TROUBLE_SHARE:
        pool = np.ones(total, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        fb = np.where(np.isfinite(result.fb_mean_error), result.fb_mean_error, np.inf)
        lost = result.status_fw[-1] == 0
        # Lost points first, then by FB error; only points that actually stand out.
        troubled = np.flatnonzero(pool & (lost | (fb > _typical(fb[pool & ~lost]))))
        order = np.lexsort((troubled, -np.where(np.isfinite(fb[troubled]), fb[troubled], 0.0),
                            ~lost[troubled]))
        chosen = [int(i) for i in troubled[order][:count // TROUBLE_SHARE]]
    distance = np.full(total, np.inf)
    for index in chosen:
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    if not chosen:
        centre = points.mean(axis=0)
        chosen = [int(np.argmin(np.linalg.norm(points - centre, axis=1)))]
        distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < count:
        distance[chosen] = -1.0
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return np.array(sorted(chosen), dtype=np.intp)


def _typical(values) -> float:
    """A robust "clearly worse than the rest" level of FB errors (median + 3 scaled MADs)."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return np.inf
    median = float(np.median(finite))
    return median + 3.0 * 1.4826 * float(np.median(np.abs(finite - median)))


class FrameStore:
    """The gray frames of ``frames`` (anything with ``len`` and ``load_gray``: a sequence
    reader, or its normalized view), kept decoded up to ``budget`` bytes.

    It stands in for the sequence in :func:`app.core.tracking.track`. Access is serialized by a
    lock, so a run that is being abandoned on one thread and its successor on another never use
    the underlying decoder at the same time."""

    def __init__(self, frames, budget: int = FRAME_BUDGET):
        self._frames = frames
        self._budget = int(budget)
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._lock = threading.Lock()
        self.decode_seconds = 0.0  # time spent decoding so far
        self.decoded = 0  # frames decoded so far (not served from memory)

    def __len__(self) -> int:
        return len(self._frames)

    def load_gray(self, index: int) -> np.ndarray:
        with self._lock:
            gray = self._cache.get(index)
            if gray is not None:
                self._cache.move_to_end(index)
                return gray
            start = time.perf_counter()
            gray = np.ascontiguousarray(self._frames.load_gray(index))
            gray.setflags(write=False)
            self.decode_seconds += time.perf_counter() - start
            self.decoded += 1
            self._cache[index] = gray
            limit = max(2, self._budget // max(1, gray.nbytes))
            while len(self._cache) > limit:
                self._cache.popitem(last=False)
            return gray

    def holds(self, first: int, last: int) -> bool:
        """Whether every frame ``first..last`` is in memory (a run then decodes nothing)."""
        with self._lock:
            return all(index in self._cache for index in range(first, last + 1))


def run_probe(frames, reference_index: int, last_index: int, points, method: str, params: dict,
              progress=None) -> Optional[TrackerResult]:
    """Track ``points`` (k, 2) with ``method`` / ``params`` over ``reference..last`` of
    ``frames`` (a :class:`FrameStore`, or anything :func:`~app.core.tracking.track` reads).

    The run stays in this process and records the points' deformation (``result.shape_fw``).
    Returns None if ``progress(done, total)`` asked to cancel."""
    return track(frames, reference_index, last_index, points, params, progress, method=method,
                 workers=1, record_shapes=True)


#: What happened to a probe over the whole range in the forward pass (:func:`outcomes`):
#: tracked on every frame by its own track, valid on the last frame only thanks to recovery
#: (it was lost on the way and found again), or without a position on the last frame.
TRACKED_THROUGHOUT, FOUND_AGAIN, LOST_POINT = 0, 1, 2
#: What a probe has on one frame of the forward pass (:func:`frame_states`), ordered by how
#: much it says: a frame that shows several states at once (a narrow chart) shows the largest.
ON_TRACK, RECOVERED_HERE, NO_POSITION, LOST_HERE = 0, 1, 2, 3


def outcomes(result: TrackerResult) -> np.ndarray:
    """``(P,)`` uint8: :data:`TRACKED_THROUGHOUT`, :data:`FOUND_AGAIN` or :data:`LOST_POINT`
    for every point of ``result`` (the forward pass)."""
    valid = result.status_fw.astype(bool)
    codes = np.full(result.n_points, TRACKED_THROUGHOUT, dtype=np.uint8)
    codes[~valid.all(axis=0) | result.recovered_fw.any(axis=0)] = FOUND_AGAIN
    codes[~valid[-1]] = LOST_POINT
    return codes


def frame_states(result: TrackerResult) -> np.ndarray:
    """``(F, P)`` uint8: what every point has on every frame of the forward pass. The frame its
    own track ended on is :data:`LOST_HERE` (unless it was found again right there), later frames
    without a position :data:`NO_POSITION`, recovered ones :data:`RECOVERED_HERE`."""
    valid = result.status_fw.astype(bool)
    states = np.where(valid, ON_TRACK, NO_POSITION).astype(np.uint8)
    states[valid & result.recovered_fw] = RECOVERED_HERE
    lost = result.lost_at()
    columns = np.flatnonzero(lost >= 0)
    rows = lost[columns]
    missing = ~valid[rows, columns]
    states[rows[missing], columns[missing]] = LOST_HERE
    return states


@dataclass(frozen=True)
class ProbeSummary:
    """What a preview run did to its probe points."""

    n_points: int
    n_frames: int
    complete: int  # valid on every frame (forward)
    valid_last: int  # valid on the last frame
    recovered: int  # points with at least one recovered frame
    fb_median: float  # median of the finite mean FB errors, px (NaN: none)
    valid_share: float  # share of all point-frames with a valid position
    seconds: Optional[float] = None  # how long the run took
    tracked: int = 0  # tracked on every frame by their own track (no loss, nothing recovered)

    @property
    def lost(self) -> int:
        """Points without a valid position on the last frame."""
        return self.n_points - self.valid_last

    @property
    def found_again(self) -> int:
        """Points valid on the last frame that were lost on the way and found again."""
        return self.valid_last - self.tracked


def summarize(result: TrackerResult, seconds: Optional[float] = None) -> ProbeSummary:
    valid = result.status_fw.astype(bool)
    fb = result.fb_mean_error[np.isfinite(result.fb_mean_error)]
    return ProbeSummary(
        n_points=result.n_points,
        n_frames=result.n_frames,
        complete=int(valid.all(axis=0).sum()),
        valid_last=int(valid[-1].sum()),
        recovered=int(result.recovered_fw.any(axis=0).sum()),
        fb_median=float(np.median(fb)) if fb.size else float("nan"),
        valid_share=float(valid.mean()),
        seconds=seconds,
        tracked=int((outcomes(result) == TRACKED_THROUGHOUT).sum()),
    )


def compare(a: TrackerResult, b: TrackerResult, seconds_a: Optional[float] = None,
            seconds_b: Optional[float] = None, names=("A", "B")) -> str:
    """A sentence or two on how the probes fare with ``b`` against ``a`` (both of the same
    probes): how many reach the last frame, the forward-backward error, the time (``seconds_*``:
    the tracking time of each run, without decoding frames), and on how many probes they differ.
    """
    first, second = names
    if a.n_points != b.n_points:
        raise ValueError("Both results must be of the same probe points")
    sa, sb = summarize(a), summarize(b)
    n = sa.n_points
    parts = []
    gain = sb.valid_last - sa.valid_last
    if gain:
        more = "more" if gain > 0 else "fewer"
        parts.append(f"{second} brings {abs(gain)} {more} probe{'s' if abs(gain) != 1 else ''} to "
                     f"the last frame ({sb.valid_last} of {n} against {sa.valid_last})")
    elif sa.valid_last == n:
        parts.append(f"Both bring all {n} probes to the last frame")
    else:
        parts.append(f"Both bring {sa.valid_last} of {n} probes to the last frame")
    fa, fb = sa.fb_median, sb.fb_median
    if np.isfinite(fa) and np.isfinite(fb) and fa > 0 and fb > 0:
        ratio = fb / fa
        values = f"({_px(fb)} against {_px(fa)})"
        if ratio >= 1.2:
            amount = f"{ratio:.1f}×" if ratio >= 2 else f"{(ratio - 1) * 100:.0f} %"
            parts.append(f"its median forward–backward error is {amount} larger {values}")
        elif ratio <= 1 / 1.2:
            amount = f"{1 / ratio:.1f}×" if ratio <= 0.5 else f"{(1 - ratio) * 100:.0f} %"
            parts.append(f"its median forward–backward error is {amount} smaller {values}")
        else:
            parts.append(f"its median forward–backward error is about the same {values}")
    if seconds_a and seconds_b and seconds_a > 0.05 and seconds_b > 0.05:
        ratio = seconds_b / seconds_a
        if ratio >= 1.5:
            parts.append(f"it is {ratio:.1f}× slower")
        elif ratio <= 1 / 1.5:
            parts.append(f"it is {1 / ratio:.1f}× faster")
    text = parts[0]
    if len(parts) > 1:
        text += "; " + "; ".join(parts[1:])
    text += "."
    differ = int(((outcomes(a) != outcomes(b)) | (a.lost_at() != b.lost_at())).sum())
    if differ:
        text += (f" {first} and {second} treat {differ} of the {n} probes differently.")
    else:
        text += f" {first} and {second} treat every probe alike."
    return text


def _px(value: float) -> str:
    return f"{value:.2g} px" if value < 0.01 else f"{value:.3g} px"


def estimate_full_run(seconds: float, decode_seconds: float, n_probes: int, n_points: int,
                      method: str, workers: int = 0) -> float:
    """A rough duration (s) of tracking all ``n_points`` (without reading the frames), from a
    preview of ``n_probes`` that took ``seconds``, ``decode_seconds`` of them decoding frames.

    An algorithm that tracks every point on its own costs in proportion to the points, shared
    among its worker processes; the others mostly cost per frame, whatever the points."""
    tracking = max(0.0, float(seconds) - float(decode_seconds))
    algorithm = trackers.get(method)
    if not getattr(algorithm, "parallel", False) or n_probes <= 0:
        return tracking
    processes = default_workers() if workers == 0 else max(1, int(workers))
    return tracking * n_points / n_probes / processes


def explain(result: TrackerResult, point: int, params: Optional[dict] = None) -> str:
    """One sentence on what happened to probe ``point`` (a column of ``result``) in the forward
    pass: tracked throughout, or where and why its own track ended and what recovery found."""
    lost_at = int(result.lost_at()[point])
    recovered = int(result.recovered_fw[:, point].sum())
    if lost_at < 0:
        return "Tracked on every frame."
    frame = result.reference_index + lost_at
    reason = int(result.loss_reason_fw[point])
    text = LOSS_REASONS.get(reason, LOSS_REASONS[1])
    if reason == TRACKED:
        text = LOSS_REASONS[1]
    score = float(result.loss_score_fw[point])
    if reason == LOW_SCORE and np.isfinite(score):
        limit = score_limit(params or dict(result.tracking_params))
        text = f"its match correlated only {score:.2f}" + (
            f" (the minimum is {limit:.2f})" if limit is not None else "")
    sentence = f"Lost at frame {frame}: {text}."
    missing = int((result.status_fw[:, point] == 0).sum())
    if recovered:
        sentence += (f" Found again on {recovered} later frame{'s' if recovered != 1 else ''}"
                     + (f"; {missing} without a position." if missing else "."))
    return sentence


def score_limit(params: dict) -> Optional[float]:
    """The correlation a match needs with tracker parameters ``params``, where they name one."""
    for name in ("min_correlation", "min_zncc"):
        value = params.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def backward_note(result: TrackerResult, point: int) -> str:
    """What the backward pass did with probe ``point`` ("" when it tracked it throughout)."""
    reason = int(result.loss_reason_bw[point])
    if reason == NO_SEED:
        return "Not tracked backward: it has no valid position on the last frame."
    lost_at = int(result.lost_at(backward=True)[point])
    if lost_at < 0:
        return ""
    return (f"Backward pass lost at frame {result.reference_index + lost_at}: "
            f"{LOSS_REASONS.get(reason, LOSS_REASONS[1])}.")


def patch_half(window_size: int) -> int:
    """Half side (px) of the patches shown for a tracker with a ``window_size`` px window."""
    return int(np.clip(round(PATCH_WINDOWS * max(1, int(window_size))), PATCH_MIN_HALF, PATCH_MAX_HALF))


def gray_around(frames, index: int, point, reach: float):
    """The gray image of frame ``index`` of ``frames`` (anything with ``load_bgr``) within
    ``reach`` px of ``point``, and that crop's (x, y) origin: for cutting :func:`patches`
    without converting whole frames."""
    bgr = frames.load_bgr(index)
    height, width = bgr.shape[:2]
    x, y = (float(v) for v in np.asarray(point, dtype=np.float64).reshape(2))
    x0 = int(np.clip(np.floor(x - reach), 0, max(0, width - 1)))
    y0 = int(np.clip(np.floor(y - reach), 0, max(0, height - 1)))
    x1 = int(np.clip(np.ceil(x + reach) + 1, x0 + 1, width))
    y1 = int(np.clip(np.ceil(y + reach) + 1, y0 + 1, height))
    return cv2.cvtColor(np.ascontiguousarray(bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY), (x0, y0)


def patch_reach(half: int, shape=None) -> float:
    """How far (px) from a point :func:`patches` reads the frame for a patch of ``half``."""
    stretch = 1.0
    if shape is not None:
        candidate = np.asarray(shape, dtype=np.float64).reshape(2, 2)
        if np.isfinite(candidate).all():
            stretch = max(1.0, float(np.linalg.norm(candidate, 2)))
    return float(np.sqrt(2.0) * (half + 1) * min(stretch, 8.0) + 2.0)


def patches(reference_gray, gray, reference_point, point, shape=None, half: int = 31):
    """The images that show how well a point is tracked on a frame.

    ``reference_gray`` / ``gray`` are the reference frame and the frame looked at (or crops of
    them, with the points in the crops' coordinates: see :func:`gray_around`);
    ``reference_point`` / ``point`` the point's (x, y) on each; ``shape`` its (2, 2) deformation
    gradient there (None or non-finite: the identity, i.e. only the translation is undone).

    Returns three ``(2 * half + 1)`` square arrays: the reference window (uint8), the current
    frame resampled into the reference shape (uint8; the same material at the same pixels when
    the track is right) and their difference after matching mean and contrast (float32,
    0 = identical, in units of the reference window's standard deviation).
    """
    size = 2 * int(half) + 1
    linear = np.eye(2)
    if shape is not None:
        candidate = np.asarray(shape, dtype=np.float64).reshape(2, 2)
        if np.isfinite(candidate).all() and abs(np.linalg.det(candidate)) > 1e-6:
            linear = candidate

    def cut(image, centre, matrix):
        centre = np.asarray(centre, dtype=np.float64).reshape(2)
        # Patch pixel (i, j) shows the image at centre + matrix @ (i - half, j - half).
        offset = centre - matrix @ np.array([half, half], dtype=np.float64)
        warp = np.hstack([matrix, offset.reshape(2, 1)]).astype(np.float64)
        return cv2.warpAffine(np.asarray(image), warp, (size, size),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    reference = cut(reference_gray, reference_point, np.eye(2))
    current = cut(gray, point, linear)
    a = reference.astype(np.float32)
    b = current.astype(np.float32)
    spread_a, spread_b = float(a.std()), float(b.std())
    if spread_a < 1e-6 or spread_b < 1e-6:
        difference = np.zeros((size, size), dtype=np.float32)
    else:
        difference = np.abs((a - a.mean()) / spread_a - (b - b.mean()) / spread_b)
    return reference, current, difference
