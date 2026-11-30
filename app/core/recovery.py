"""Finding lost points again (Qt-free).

A tracking pass follows every point from frame to frame, so one bad frame (a reflection, motion
blur, a jump the search does not cover) ends a point's track for the rest of the pass. But with
a fixed reference window, where a point is on a frame depends only on that frame, the window and
a starting guess, and the guess does not have to come from the point's own previous position.
Three sources are tried, the most local first:

* **Its neighbours.** The specimen is continuous, so the well-tracked points around a lost one
  say where it should be and how its window is deformed: one affine map fitted to their motion
  (:class:`Neighbourhood`, the fit :mod:`app.core.strain` makes for a strain window).
* **All tracked points.** Where too few neighbours are tracked, one affine map fitted to every
  point that is (the specimen's overall deformation).
* **Its own estimate.** Its position on the previous frame (measured or estimated), carried
  along with the motion since then of the points tracked on both frames: that of its
  neighbours where enough of them are, else of all of them. When most of them are lost at once
  (the whole frame jumped or blurred), the few that are left may be mismatches: then the shift
  of the image content carries the estimates instead. For a point that was found on the
  previous frame this is the best guess, and it is tried first.

From a guess the algorithm's :class:`~app.core.trackers.base.Matcher` refines the point against
its *own reference window* and accepts it by the algorithm's own criterion. The guess is only
where the search starts: an accepted position is a measurement like any other (no smoothing, no
drift), and a point that is really hidden on a frame stays invalid there.

:func:`recover` works on the finished arrays of one pass, frame by frame, in rounds: points
recovered in one round are neighbours for the next. Everything here is computed from the whole
point set in a fixed order, so the result does not depend on how the pass itself was computed
(one process or many).
"""
from typing import Callable, Optional

import cv2
import numpy as np

from app.core.affine import fit_affine

#: Nearest neighbours (in the pass's first frame) whose motion predicts a point.
NEIGHBOURS = 16
#: Tracked neighbours a prediction needs: three define an affine map, one more checks it.
MIN_NEIGHBOURS = 4
#: A neighbourhood whose tracked points are this much longer than wide lies (nearly) on a line:
#: its affine map is not determined across the line, so it predicts nothing.
MAX_CONDITION = 25.0
#: Points matched per call of the matcher. Fixed, like the tracking chunks.
MATCH_CHUNK = 128
#: A guess whose window correlates less than this with the reference window is not refined:
#: the refinement only converges from within the texture's correlation length, where the
#: correlation is already clearly positive. Keeps points that are really hidden cheap.
MIN_START_SCORE = 0.2
#: A recovered point may lie this far (px) from its prediction, or this share of the window.
GATE_PIXELS = 3.0
GATE_WINDOW_SHARE = 0.125
#: Points an affine motion of the whole specimen is fitted to (fewer say too little).
MIN_MOTION_POINTS = 6
#: When less than this share of the points tracked on one frame is still tracked on the next,
#: the frame as a whole jumped or degraded, and the survivors are not trusted to say how.
MASS_LOSS_SHARE = 0.5
#: Guesses tried for one point on one frame: its neighbours' (again when more of them are
#: tracked), all tracked points', its own carried estimate.
MAX_ATTEMPTS = 4
#: A guess this close (px) to one that already failed for the point on this frame is not tried:
#: the refinement would end where it ended before.
SAME_GUESS = 1.0
#: The image area a content shift is measured on: at least / at most this many px a side
#: (a larger area is reduced first), so its cost does not grow with the image.
SHIFT_MIN_SIDE, SHIFT_MAX_SIDE = 96, 768


def gate_for(window_size: int) -> float:
    """How far (px) a recovered point may lie from where it was predicted, for an algorithm
    whose window is ``window_size`` px wide."""
    return max(GATE_PIXELS, GATE_WINDOW_SHARE * float(window_size))


class Neighbourhood:
    """The nearest neighbours of a set of points on a pass's first frame, and the local affine
    motion of each neighbourhood on a later frame."""

    def __init__(self, reference, members):
        """``reference`` (P, 2): the positions on the first frame; ``members`` (P,) bool: the
        points that take part (the others neither predict nor get a prediction)."""
        from scipy import sparse  # deferred: only a recovery needs scipy
        from scipy.spatial import cKDTree

        reference = np.asarray(reference, dtype=np.float64).reshape(-1, 2)
        members = np.asarray(members, dtype=bool).reshape(-1)
        self.reference = reference
        self.n_points = len(reference)
        index = np.flatnonzero(members)
        rows = cols = np.zeros(0, dtype=np.intp)
        if index.size:
            k = min(NEIGHBOURS + 1, index.size)  # a point is its own nearest neighbour
            _, nearest = cKDTree(reference[index]).query(reference[index], k=k)
            nearest = np.asarray(nearest).reshape(index.size, k)
            rows = np.repeat(index, k)
            cols = index[nearest.ravel()]
        # windows[i, j] = 1 where point j is in the neighbourhood of point i (i itself included).
        self._windows = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(self.n_points, self.n_points))
        centre = reference[index].mean(axis=0) if index.size else np.zeros(2)
        self._x = np.where(members[:, None], reference - centre, 0.0)

    def fit(self, coords, tracked):
        """The affine motion of every point's neighbourhood from the first frame to a frame
        where the points ``tracked`` (P,) bool are at ``coords`` (P, 2).

        Returns ``(positions (P, 2), shapes (P, 2, 2), support (P,), ok (P,))``: where the fit
        puts each point and its deformation gradient there, how many tracked points its
        neighbourhood holds, and whether that is a usable prediction."""
        tracked = np.asarray(tracked, dtype=bool)
        w = tracked.astype(np.float64)
        x, y = self._x[:, 0], self._x[:, 1]
        displacement = np.where(tracked[:, None], np.asarray(coords, dtype=np.float64) - self.reference, 0.0)
        u, v = displacement[:, 0], displacement[:, 1]
        windows = self._windows
        n = windows @ w
        sx, sy = windows @ (w * x), windows @ (w * y)
        sxx, sxy, syy = windows @ (w * x * x), windows @ (w * x * y), windows @ (w * y * y)
        su, sv = windows @ u, windows @ v
        sux, suy, svx, svy = windows @ (u * x), windows @ (u * y), windows @ (v * x), windows @ (v * y)
        inverse_n = 1.0 / np.maximum(n, 1.0)
        axx, axy, ayy = sxx - sx * sx * inverse_n, sxy - sx * sy * inverse_n, syy - sy * sy * inverse_n
        hux, huy = sux - su * sx * inverse_n, suy - su * sy * inverse_n
        hvx, hvy = svx - sv * sx * inverse_n, svy - sv * sy * inverse_n
        half_trace = 0.5 * (axx + ayy)
        det = axx * ayy - axy * axy
        spread = np.sqrt(np.maximum(half_trace * half_trace - det, 0.0))
        largest, smallest = half_trace + spread, half_trace - spread
        ok = ((n >= MIN_NEIGHBOURS) & (largest > 0)
              & (smallest > largest / MAX_CONDITION ** 2))
        det = np.where(ok, det, 1.0)
        gxx, gxy = (hux * ayy - huy * axy) / det, (huy * axx - hux * axy) / det
        gyx, gyy = (hvx * ayy - hvy * axy) / det, (hvy * axx - hvx * axy) / det
        dx, dy = x - sx * inverse_n, y - sy * inverse_n  # from the neighbourhood's centroid
        positions = self.reference + np.stack(
            [su * inverse_n + gxx * dx + gxy * dy, sv * inverse_n + gyx * dx + gyy * dy], axis=1)
        shapes = np.empty((self.n_points, 2, 2))
        shapes[:, 0, 0], shapes[:, 0, 1] = 1.0 + gxx, gxy
        shapes[:, 1, 0], shapes[:, 1, 1] = gyx, 1.0 + gyy
        # The material does not turn inside out: such a fit is no prediction.
        ok &= (shapes[:, 0, 0] * shapes[:, 1, 1] - shapes[:, 0, 1] * shapes[:, 1, 0]) > 0
        ok &= np.isfinite(positions).all(axis=1)
        return positions, shapes, np.rint(n).astype(np.intp), ok


def affine_motion(source, target):
    """The affine map ``x -> A x + b`` that takes the points ``source`` (k, 2) to ``target``,
    as ``(A (2, 2), b (2,))``; None when they are too few or (nearly) on a line to say, or the
    fit would turn the material inside out."""
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    if len(source) < MIN_MOTION_POINTS:
        return None
    fitted = fit_affine(source, target)
    if fitted is None:
        return None
    _, linear, offset = fitted
    if not np.linalg.det(linear) > 0:
        return None
    return linear, offset


def _span(low: float, high: float, limit: int, least: int):
    """Whole pixels ``[a, b)`` inside ``[0, limit)`` that cover ``low..high`` and are at least
    ``least`` wide where the image allows."""
    a, b = int(np.floor(low)), int(np.ceil(high)) + 1
    if b - a < least:
        a = int(np.floor(0.5 * (low + high) - 0.5 * least))
        b = a + least
    if a < 0:
        a, b = 0, b - a
    if b > limit:
        a, b = a - (b - limit), limit
    return max(a, 0), b


def content_shift(previous_gray, gray, points, margin: float):
    """The shift (dx, dy) of the image content around ``points`` (k, 2, positions on
    ``previous_gray``) from ``previous_gray`` to ``gray``, by phase correlation; zero when it
    cannot be measured. For frames on which the tracked points do not say how the specimen
    moved."""
    height, width = gray.shape[:2]
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points):
        low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
        x0, x1 = _span(low[0], high[0], width, SHIFT_MIN_SIDE)
        y0, y1 = _span(low[1], high[1], height, SHIFT_MIN_SIDE)
    else:
        x0, y0, x1, y1 = 0, 0, width, height
    a = np.asarray(previous_gray[y0:y1, x0:x1], dtype=np.float32)
    b = np.asarray(gray[y0:y1, x0:x1], dtype=np.float32)
    if a.shape != b.shape or min(a.shape) < 8:
        return np.zeros(2)
    scale = np.ones(2)
    factor = int(np.ceil(max(a.shape) / SHIFT_MAX_SIDE))
    if factor > 1:
        size = (max(8, a.shape[1] // factor), max(8, a.shape[0] // factor))
        scale = np.array([a.shape[1] / size[0], a.shape[0] / size[1]])
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    try:
        window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, window)
    except cv2.error:
        return np.zeros(2)
    shift = np.array([dx, dy], dtype=np.float64) * scale
    return shift if np.isfinite(shift).all() else np.zeros(2)


def _match(matcher, gray, rows, positions, shapes):
    """``matcher.match`` for ``rows`` in fixed chunks; returns its four arrays for all rows."""
    found = np.empty((len(rows), 2))
    ok = np.zeros(len(rows), dtype=bool)
    err = np.full(len(rows), np.inf)
    out = np.empty((len(rows), 2, 2))
    for start in range(0, len(rows), MATCH_CHUNK):
        part = slice(start, start + MATCH_CHUNK)
        found[part], ok[part], err[part], out[part] = matcher.match(
            gray, rows[part], positions[part], shapes[part], MIN_START_SCORE)
    return found, ok, err, out


def recover(get_gray, frame_order, coords, status, err, matcher, gate: float,
            progress: Optional[Callable[[int], bool]] = None, shapes=None):
    """Find the lost points of one finished pass again, in place.

    ``coords`` (n, P, 2) float32, ``status`` (n, P) uint8 and ``err`` (n, P) float32 are the
    pass's arrays in pass order (row 0 = its first frame, ``frame_order[0]``); ``matcher`` was
    started on that frame at ``coords[0]``. A recovered position is written into them (status
    1, the matcher's err), and afterwards every invalid entry holds the point's last valid
    position before it, like a frozen track. ``shapes`` (n, P, 2, 2), when given, receives the
    deformation gradient of the recovered entries.

    Returns the ``(n, P)`` bool array of the recovered entries, or None if ``progress(i)``
    (called with the row being worked on) asked to cancel; the arrays are then partly updated.
    """
    n, p = status.shape
    recovered = np.zeros((n, p), dtype=bool)
    seeded = status[0].astype(bool)
    candidates = seeded & np.asarray(matcher.usable, dtype=bool)
    lost_rows = (candidates[None, :] & (status == 0)).any(axis=1)
    if not lost_rows.any():
        return recovered
    first = int(np.argmax(lost_rows))  # >= 1: every candidate is valid on the first frame
    hood = Neighbourhood(coords[0], seeded)
    reference = hood.reference
    height, width = get_gray(frame_order[0]).shape[:2]

    # Per point: where it is on the previous row (measured or estimated) and its deformation.
    tracked = status[first - 1].astype(bool) & seeded
    estimate = coords[first - 1].astype(np.float64)
    shape = np.tile(np.eye(2), (p, 1, 1))
    _, fitted, _, fine = hood.fit(estimate, tracked)
    shape[fine] = fitted[fine]

    for i in range(first, n):
        if progress is not None and progress(i):
            return None
        chain = status[i].astype(bool) & seeded  # what the pass itself tracked on this row
        positions = coords[i].astype(np.float64)
        todo = candidates & ~chain
        measured = chain.copy()
        if not todo.any():
            _, fitted, _, fine = hood.fit(positions, measured)
            shape[fine] = fitted[fine]
            estimate, tracked = positions, measured
            continue

        # The carried estimates: the previous positions, moved like the points tracked on both
        # rows moved since. If most of the points the pass itself still tracked on the previous
        # row are gone on this one, the frame jumped or degraded as a whole and the survivors
        # may be mismatches: the image content says how it moved.
        common = tracked & chain
        before = status[i - 1].astype(bool) & ~recovered[i - 1] & seeded
        motion = None
        trusted = common.sum() >= max(MIN_MOTION_POINTS, MASS_LOSS_SHARE * before.sum())
        if trusted:
            motion = affine_motion(estimate[common], positions[common])
        if motion is None:
            shift = content_shift(get_gray(frame_order[i - 1]), get_gray(frame_order[i]),
                                  estimate[candidates], 4.0 * gate)
            motion = (np.eye(2), shift)
        linear, offset = motion
        carried = estimate @ linear.T + offset
        carried_shape = np.einsum("ij,pjk->pik", linear, shape)
        if trusted:
            # Closer than the whole specimen's motion: that of a point's own neighbours. The
            # step since the previous row is a displacement field over the first frame, so its
            # gradient there adds to the deformation gradient.
            stepped, gradient, _, near = hood.fit(reference + (positions - estimate), common)
            carried[near] = estimate[near] + (stepped[near] - reference[near])
            carried_shape[near] = shape[near] + (gradient[near] - np.eye(2))
        positions[~chain] = carried[~chain]
        new_shape = carried_shape.copy()

        gray = get_gray(frame_order[i])
        attempts = np.zeros(p, dtype=np.intp)
        tried_at = np.full((MAX_ATTEMPTS, p, 2), np.nan)  # the guesses that were refined
        tried_support = np.full(p, -1, dtype=np.intp)
        tried_whole = np.zeros(p, dtype=bool)
        tried_carried = np.zeros(p, dtype=bool)
        while True:
            predicted, fitted, support, fine = hood.fit(positions, measured)
            whole = affine_motion(reference[measured], positions[measured])
            waiting = todo & ~measured & (attempts < MAX_ATTEMPTS)
            # The best guess that has not been tried. A point that was found on the previous
            # row: its own position, moved on (one frame of motion to bridge). Else the most
            # local one: its neighbours' (again whenever more of them are tracked), all
            # tracked points', its own carried estimate.
            by_own = waiting & tracked & ~tried_carried
            by_local = waiting & ~by_own & fine & (support > tried_support)
            by_whole = waiting & ~by_own & ~by_local & ~tried_whole & (whole is not None)
            by_carried = by_own | (waiting & ~by_local & ~by_whole & ~tried_carried)
            attempt = by_local | by_whole | by_carried
            if not attempt.any():
                break
            guess, guess_shape = carried.copy(), carried_shape.copy()
            if whole is not None:
                guess[by_whole] = reference[by_whole] @ whole[0].T + whole[1]
                guess_shape[by_whole] = whole[0]
            guess[by_local] = predicted[by_local]
            guess_shape[by_local] = fitted[by_local]
            tried_support[by_local] = support[by_local]
            tried_whole |= by_whole
            tried_carried |= by_carried
            # (NaN, an unused slot, compares False: nothing was tried there.)
            repeated = (np.linalg.norm(tried_at - guess[None], axis=2) < SAME_GUESS).any(axis=0)
            inside = ((guess[:, 0] >= 0) & (guess[:, 0] <= width - 1)
                      & (guess[:, 1] >= 0) & (guess[:, 1] <= height - 1))
            rows = np.flatnonzero(attempt & inside & ~repeated)
            if not rows.size:
                continue  # nothing new to refine from these sources; others may have some
            tried_at[attempts[rows], rows] = guess[rows]
            attempts[rows] += 1
            found, good, score, matched = _match(matcher, gray, rows, guess[rows], guess_shape[rows])
            good &= np.isfinite(found).all(axis=1)
            good &= np.linalg.norm(found - guess[rows], axis=1) <= gate
            accepted = rows[good]
            coords[i, accepted] = found[good]
            status[i, accepted] = 1
            err[i, accepted] = score[good]
            recovered[i, accepted] = True
            positions[accepted] = coords[i, accepted]  # the stored (float32) values
            measured[accepted] = True
            new_shape[accepted] = matched[good]
            if shapes is not None:
                shapes[i, accepted] = matched[good]

        # The estimates the next row starts from: a point that is still missing is where its
        # neighbours put it, else where its own estimate was carried to.
        predicted, fitted, _, fine = hood.fit(positions, measured)
        missing = ~measured
        positions[missing & fine] = predicted[missing & fine]
        keep = recovered[i]  # a recovered point's own matched shape beats its neighbours' fit
        new_shape[fine & ~keep] = fitted[fine & ~keep]
        estimate, shape, tracked = positions, new_shape, measured

    # An invalid entry holds the last valid position before it (a frozen track).
    for i in range(first, n):
        invalid = status[i] == 0
        coords[i, invalid] = coords[i - 1, invalid]
        err[i, invalid] = np.inf
    return recovered
