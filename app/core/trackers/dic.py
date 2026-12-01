"""Subset-based digital image correlation (DIC).

Every point is the centre of a square *subset* cut from a reference frame. In each new frame the
subset is matched by the zero-normalized cross-correlation (ZNCC), which is insensitive to
brightness offset and contrast changes:

1. **Initial guess.** An integer-pixel ZNCC template search (``search_radius``) of the point's
   previous-frame subset around its previous position, so frame-to-frame motion up to that size
   is caught even when the subset has deformed a lot since its reference frame.
2. **Sub-pixel refinement.** Inverse-compositional Gauss-Newton (IC-GN) on the ZNSSD criterion
   with cubic B-spline interpolation. With the first-order shape function the subset may
   stretch, shear and rotate (u, ux, uy, v, vx, vy), which keeps the match accurate under strain;
   the zero-order one only translates it. The converged shape is the next frame's initial guess.
3. **Acceptance.** A point is lost when IC-GN does not converge, its subset leaves the image, or
   the final ZNCC is below ``min_zncc``. The step's error value is ``1 - ZNCC`` (0 = perfect).

By default each pass correlates against the subsets of its first frame (the reference frame
forward, the last frame backward): positions then do not accumulate drift. Updating a subset to
the current frame (when its ZNCC drops, or every frame) follows larger deformations at the cost
of drift.

Reference: Pan, Li & Tong (2013), "Fast, robust and accurate digital image correlation
calculation without redundant computations", Experimental Mechanics 53, 1277-1289.
"""
import cv2
import numpy as np

from app.core.trackers import icgn
from app.core.trackers.base import (
    AUTO,
    FIXED,
    INCREMENTAL,
    LEFT_IMAGE,
    LOST,
    LOW_SCORE,
    NOT_CONVERGED,
    WEAK_TEXTURE,
    Matcher,
    Param,
    TrackingAlgorithm,
    recover_param,
    register,
)

# Subset pixels refined together: keeps the per-pixel temporaries cache-sized.
_BATCH_SAMPLES = 1 << 14
_EPS = icgn.EPS
# A reference subset whose Hessian is this ill-conditioned has too little texture to track.
_MIN_CONDITION = 1e-10
# ``ref_frame`` of a point whose reference subset is kept in the pass itself (see _keep_subsets).
_OWN = -1


class _DicPass:
    """One pass of DIC: per-point reference subsets, current subset shapes, and the frames the
    reference subsets were cut from. Whole frames are kept only for the pass's first frame and
    the newest one subsets were cut from (shared by the chunks of a process); points that still
    refer to an older frame get their subsets copied out before it is dropped, so updating
    references when the ZNCC drops never holds a frame per update.

    After every call ``loss_reasons`` / ``loss_scores`` say why the points that call failed
    were lost (see :data:`app.core.trackers.base.Step`)."""

    def __init__(self, params: dict):
        self.radius = params["subset_radius"]
        self.affine = params["shape"] == 1
        self.search_radius = params["search_radius"]
        self.reference = params["reference"]
        self.update_zncc = params["update_zncc"]
        self.min_zncc = params["min_zncc"]
        self.max_iter = params["max_iter"]
        self.tolerance = params["tolerance"]
        dy, dx = np.mgrid[-self.radius:self.radius + 1, -self.radius:self.radius + 1]
        self.dx_int = dx.ravel()
        self.dy_int = dy.ravel()
        self.dx = self.dx_int.astype(np.float64)
        self.dy = self.dy_int.astype(np.float64)
        self.dx32 = self.dx.astype(np.float32)
        self.dy32 = self.dy.astype(np.float32)
        self.batch = max(1, _BATCH_SAMPLES // self.dx.size)
        self.center = None  # set from the pass's first frame on the first call
        self._frames = {}  # frame id -> (image, d/dx, d/dy), each flattened float32
        self._next_frame = 0
        self._own = None  # (f, d/dx, d/dy) float32 (points, subset pixels): ref_frame == _OWN
        self.loss_reasons = None
        self.loss_scores = None

    # ---- state ------------------------------------------------------------------
    def _start(self, gray, pts, alive) -> None:
        p = len(pts)
        self.height, self.width = gray.shape[:2]
        m = 6 if self.affine else 2
        self.center = np.zeros((p, 2), dtype=np.intp)  # reference subset centre (pixel)
        self.offset = np.zeros((p, 2))  # point - centre, in the reference frame
        self.ref_frame = np.zeros(p, dtype=np.intp)
        self.f_mean = np.zeros(p)
        self.f_norm = np.zeros(p)
        self.h_inv = np.zeros((p, m, m))
        self.shape = np.zeros((p, 4))  # ux, uy, vx, vy of the current subset warp
        # Deformation from the pass's first frame to the frame a point's subset was cut from
        # (the identity unless the reference is updated): the current shape times it is the total.
        self.base = np.tile(np.eye(2), (p, 1, 1))
        self.usable = np.zeros(p, dtype=bool)
        self.reason = np.full(p, LOST, dtype=np.uint8)  # why a point is not usable
        self._set_references(gray, pts, np.flatnonzero(alive))

    def _set_references(self, gray, pts, idx) -> None:
        """Cut the reference subsets of points ``idx`` around ``pts`` from ``gray``."""
        frame = self._next_frame
        self._next_frame += 1
        self._frames[frame] = icgn.reference_images(gray)
        centres = np.rint(pts[idx]).astype(np.intp)
        low = self.radius + icgn.GRADIENT_MARGIN
        fits = ((centres[:, 0] >= low) & (centres[:, 0] < self.width - low)
                & (centres[:, 1] >= low) & (centres[:, 1] < self.height - low))
        self.usable[idx] = False
        self.reason[idx[~fits]] = LEFT_IMAGE
        idx, centres = idx[fits], centres[fits]
        self.ref_frame[idx] = frame
        self.center[idx] = centres
        self.offset[idx] = pts[idx] - centres
        self.base[idx] = np.einsum("pij,pjk->pik", self._linear(self.shape[idx]), self.base[idx])
        self.shape[idx] = 0.0
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            f, fx, fy = (a.astype(np.float64) for a in self._gather(rows))
            mean = f.mean(axis=1)
            f -= mean[:, None]
            norm = np.sqrt(np.einsum("pn,pn->p", f, f))
            sd = icgn.steepest_descent(fx, fy, self.dx, self.dy, self.affine)
            hessian = np.einsum("pni,pnj->pij", sd, sd)
            eig = np.linalg.eigvalsh(hessian)
            ok = (norm > _EPS) & (eig[:, -1] > 0) & (eig[:, 0] > _MIN_CONDITION * eig[:, -1])
            self.h_inv[rows[ok]] = np.linalg.inv(hessian[ok])
            self.f_mean[rows] = mean
            self.f_norm[rows] = norm
            self.usable[rows] = ok
            self.reason[rows[~ok]] = WEAK_TEXTURE
        live = set(np.unique(self.ref_frame[self.usable]).tolist())
        for older in [key for key in self._frames if key in live and key not in (0, frame)]:
            self._keep_subsets(np.flatnonzero(self.usable & (self.ref_frame == older)))
            live.discard(older)
        for stale in [key for key in self._frames if key not in live]:
            del self._frames[stale]

    @staticmethod
    def _linear(shape):
        """(k, 2, 2) linear parts of the subset warps with shape parameters ``shape`` (k, 4)."""
        return np.stack([np.stack([1.0 + shape[:, 0], shape[:, 1]], axis=1),
                         np.stack([shape[:, 2], 1.0 + shape[:, 3]], axis=1)], axis=1)

    def shapes(self):
        """(P, 2, 2) deformation gradient of every point from the pass's first frame to the
        current one (None before the first call)."""
        if self.center is None:
            return None
        return np.einsum("pij,pjk->pik", self._linear(self.shape), self.base)

    def _keep_subsets(self, rows) -> None:
        """Copy the reference subsets of points ``rows`` out of their frame (it is dropped)."""
        if self._own is None:
            size = (len(self.center), self.dx_int.size)
            self._own = tuple(np.empty(size, dtype=np.float32) for _ in range(3))
        for start in range(0, rows.size, self.batch):
            batch = rows[start:start + self.batch]
            for own, values in zip(self._own, self._gather(batch)):
                own[batch] = values
        self.ref_frame[rows] = _OWN

    def _gather(self, rows):
        """Reference intensities and gradients (float32, (k, n)) of points ``rows``."""
        flat = ((self.center[rows, 1:] + self.dy_int) * self.width
                + (self.center[rows, :1] + self.dx_int))
        f = np.empty(flat.shape, dtype=np.float32)
        fx = np.empty(flat.shape, dtype=np.float32)
        fy = np.empty(flat.shape, dtype=np.float32)
        frames = self.ref_frame[rows]
        for frame in np.unique(frames):
            sel = frames == frame
            if frame == _OWN:
                own = rows[sel]
                f[sel], fx[sel], fy[sel] = (a[own] for a in self._own)
                continue
            image, gx, gy = self._frames[frame]
            f[sel] = image.take(flat[sel])
            fx[sel] = gx.take(flat[sel])
            fy[sel] = gy.take(flat[sel])
        return f, fx, fy

    # ---- the step -----------------------------------------------------------------
    def __call__(self, prev_gray, cur_gray, prev_pts, alive):
        prev_pts = np.asarray(prev_pts, dtype=np.float64)
        if self.center is None:
            self._start(prev_gray, prev_pts, alive)
        p = len(prev_pts)
        next_pts = prev_pts.copy()
        status = np.zeros(p, dtype=np.uint8)
        err = np.full(p, np.inf)
        zncc = np.full(p, -1.0)
        idx = np.flatnonzero(np.asarray(alive, dtype=bool) & self.usable)
        # A point that was not usable any more fails for the reason that made it so.
        reasons = np.where(np.asarray(alive, dtype=bool) & ~self.usable, self.reason, 0).astype(np.uint8)
        scores = np.full(p, np.nan)
        guess = prev_pts[idx]
        if self.search_radius and idx.size:
            guess = guess + self._search(prev_gray, cur_gray, guess)
        image = icgn.spline_coefficients(cur_gray)
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            warp, why, score = self._refine(
                image, rows, self._initial_warp(rows, guess[start:start + self.batch]))
            # A subset can also leave the image because the refinement ran away with it: the
            # point itself left only if it was at the border before.
            ran_away = (why == LEFT_IMAGE) & ~icgn.near_border(
                prev_pts[rows], self.width, self.height, 2.0 * self.radius + 2.0)
            why[ran_away] = NOT_CONVERGED
            converged = why == 0
            ok = converged & (score >= self.min_zncc)
            next_pts[rows] = self._positions(rows, warp)
            status[rows[ok]] = 1
            err[rows[ok]] = np.maximum(0.0, 1.0 - score[ok])
            zncc[rows] = score
            self.shape[rows] = np.stack(
                [warp[:, 0, 0] - 1.0, warp[:, 0, 1], warp[:, 1, 0], warp[:, 1, 1] - 1.0], axis=1
            )
            self.usable[rows[~ok]] = False
            reasons[rows] = np.where(ok, 0, np.where(converged, LOW_SCORE, why))
            scores[rows[converged & ~ok]] = score[converged & ~ok]
            self.reason[rows[~ok]] = reasons[rows[~ok]]

        tracked = np.flatnonzero(status)
        if self.reference == INCREMENTAL:
            update = tracked
        elif self.reference == AUTO:
            update = tracked[zncc[tracked] < self.update_zncc]
        else:
            update = tracked[:0]
        if update.size:
            self._set_references(cur_gray, next_pts, update)
        self.loss_reasons, self.loss_scores = reasons, scores
        return next_pts, status, err

    def _search(self, prev_gray, cur_gray, pts):
        """Integer (dx, dy) by which each point's previous-frame subset best matches (ZNCC) in
        the current frame within the search radius; 0 where no search is possible."""
        r, s = self.radius, self.search_radius
        h, w = cur_gray.shape[:2]
        shifts = np.zeros((len(pts), 2))
        for j, (cx, cy) in enumerate(np.rint(pts).astype(int)):
            if not (r <= cx < w - r and r <= cy < h - r):
                continue
            template = prev_gray[cy - r:cy + r + 1, cx - r:cx + r + 1]
            if template.min() == template.max():
                continue  # a flat template matches everywhere
            x0, y0 = max(0, cx - r - s), max(0, cy - r - s)
            region = cur_gray[y0:min(h, cy + r + s + 1), x0:min(w, cx + r + s + 1)]
            scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (bx, by) = cv2.minMaxLoc(scores)
            if np.isfinite(peak):
                shifts[j] = (x0 + bx - (cx - r), y0 + by - (cy - r))
        return shifts

    # ---- IC-GN ----------------------------------------------------------------------
    def _initial_warp(self, rows, guess):
        """(k, 2, 3) subset warps with the current shape, translated so each point is at ``guess``."""
        return self._warp(rows, guess, self._linear(self.shape[rows]))

    def _warp(self, rows, guess, linear):
        """(k, 2, 3) subset warps with linear part ``linear`` (k, 2, 2), translated so each
        point is at ``guess``."""
        a00, a01, a10, a11 = linear[:, 0, 0], linear[:, 0, 1], linear[:, 1, 0], linear[:, 1, 1]
        d = self.offset[rows]
        c = self.center[rows]
        u = guess[:, 0] - c[:, 0] - a00 * d[:, 0] - a01 * d[:, 1]
        v = guess[:, 1] - c[:, 1] - a10 * d[:, 0] - a11 * d[:, 1]
        return np.stack([np.stack([a00, a01, u], axis=1), np.stack([a10, a11, v], axis=1)], axis=1)

    def _positions(self, rows, warp):
        d = self.offset[rows]
        return self.center[rows] + np.einsum("pij,pj->pi", warp[:, :, :2], d) + warp[:, :, 2]

    def _warped_subset(self, image, rows, warp):
        """Current-frame intensities under ``warp`` and whether the subset is inside the image."""
        xs, ys = icgn.window_points(self.center[rows], warp, self.dx, self.dy)
        inside = ((xs.min(axis=1) >= 1.0) & (xs.max(axis=1) <= self.width - 3.0)
                  & (ys.min(axis=1) >= 1.0) & (ys.max(axis=1) <= self.height - 3.0))
        return icgn.sample_spline(image, self.width, xs, ys), inside

    def _refine(self, image, rows, warp, min_start_score: float = -1.0):
        """IC-GN on the ZNSSD criterion. Returns (warp, why, ZNCC): ``why`` is 0 for a converged
        point, else why it was lost (its subset left the image, the current subset is flat, or
        the iteration did not converge); the ZNCC is -1 where it did not converge.

        The ZNCC is that of the last iteration, whose update moved the subset by less than the
        tolerance. Per-pixel arithmetic is float32; the 6x6 solve and the warps are float64.
        With ``min_start_score`` above -1 a point whose ZNCC at the given warp is lower is given
        up at once (a matcher's cheap test of a guess).
        """
        f, fx, fy = self._gather(rows)
        f -= self.f_mean[rows, None]
        k = len(rows)
        why = np.full(k, NOT_CONVERGED, dtype=np.uint8)
        zncc = np.full(k, -1.0)
        active = np.arange(k)
        for iteration in range(self.max_iter):
            if not active.size:
                break
            g, inside = self._warped_subset(image, rows[active], warp[active])
            g -= g.mean(axis=1, keepdims=True)
            g_norm = np.sqrt(np.einsum("pn,pn->p", g, g, dtype=np.float64))
            textured = g_norm > _EPS
            usable = inside & textured
            g_norm = np.where(usable, g_norm, 1.0)
            f_norm = self.f_norm[rows[active]]
            score = np.einsum("pn,pn->p", f[active], g, dtype=np.float64) / (f_norm * g_norm)
            poor = np.zeros(active.size, dtype=bool)
            if iteration == 0 and min_start_score > -1.0:
                poor = usable & ~(score >= min_start_score)
                usable &= ~poor
            residual = f[active] - (f_norm / g_norm).astype(np.float32)[:, None] * g
            rx, ry = fx[active] * residual, fy[active] * residual
            gradient = icgn.gradient(rx, ry, self.dx32, self.dy32, self.affine)
            dp = -np.einsum("pij,pj->pi", self.h_inv[rows[active]], gradient.astype(np.float64))
            inverse, invertible = icgn.inverse_delta(dp)
            usable &= invertible
            why[active[poor | (inside & ~textured)]] = LOW_SCORE
            why[active[~inside]] = LEFT_IMAGE
            moved = active[usable]
            warp[moved] = icgn.compose(warp[moved], inverse[usable])
            done = usable & (icgn.step_size(dp, self.radius) < self.tolerance)
            why[active[done]] = 0
            zncc[active[done]] = score[done]
            active = active[usable & ~done]
        return warp, why, zncc


class _DicMatcher(Matcher):
    """Matches points against their subsets on one fixed frame, each from a given guess: the
    refinement and the acceptance of :class:`_DicPass`, without its frame-to-frame state."""

    def __init__(self, params: dict, gray, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self._pass = _DicPass(params)
        self._pass._start(gray, points, np.ones(len(points), dtype=bool))
        self.usable = self._pass.usable.copy()
        self.usable.setflags(write=False)

    def match(self, gray, rows, positions, shapes, min_start_score: float = -1.0):
        state = self._pass
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        found = np.array(positions, dtype=np.float64).reshape(-1, 2)
        out_shapes = np.array(shapes, dtype=np.float64).reshape(-1, 2, 2)
        ok = np.zeros(len(rows), dtype=bool)
        err = np.full(len(rows), np.inf)
        if not rows.size:
            return found, ok, err, out_shapes
        linear = out_shapes if state.affine else np.tile(np.eye(2), (len(rows), 1, 1))
        image = icgn.spline_coefficients(gray)
        for start in range(0, rows.size, state.batch):
            part = np.arange(start, min(rows.size, start + state.batch))
            # A subset that cannot be matched has no Hessian: it would "converge" where it is.
            part = part[self.usable[rows[part]]]
            if not part.size:
                continue
            batch = rows[part]
            warp, why, score = state._refine(
                image, batch, state._warp(batch, found[part], linear[part]), min_start_score)
            good = (why == 0) & (score >= state.min_zncc)
            found[part[good]] = state._positions(batch, warp)[good]
            out_shapes[part[good]] = warp[good][:, :, :2]
            err[part[good]] = np.maximum(0.0, 1.0 - score[good])
            ok[part[good]] = True
        return found, ok, err, out_shapes


class DigitalImageCorrelation(TrackingAlgorithm):
    id = "dic"
    parallel = True  # every subset is matched on its own
    label = "Digital image correlation (DIC)"
    description = ("Subset matching by ZNCC with sub-pixel IC-GN refinement. "
                   "Quality is reported as 1 − ZNCC (0 = perfect match).")
    size_param = "subset_radius"
    params = (
        Param("subset_radius", 15, "subset radius (px)", 3, 100,
              help="Half-width of the square correlation subset: 15 gives 31 × 31 px. Larger subsets "
                   "are more robust on weak texture but average more local deformation."),
        Param("shape", 1, "subset shape",
              choices=(("First-order (stretch, shear, rotate)", 1), ("Zero-order (translate only)", 0)),
              help="First-order lets each subset deform with the material, which keeps the match "
                   "accurate under strain."),
        Param("search_radius", 8, "search radius (px)", 0, 200,
              help="Integer-pixel search around the previous position before sub-pixel refinement; "
                   "covers frame-to-frame motion up to this size. 0 = small motion only."),
        Param("reference", FIXED, "reference subset",
              choices=(("Fixed: pass start frame (no drift)", FIXED),
                       ("Update when ZNCC drops", AUTO),
                       ("Every frame (incremental)", INCREMENTAL)),
              help="Updating follows larger deformations but accumulates drift."),
        Param("update_zncc", 0.9, "update below ZNCC", 0.0, 1.0, step=0.01, decimals=3,
              help="With 'Update when ZNCC drops': re-cut a point's subset from the current frame "
                   "once its ZNCC falls below this."),
        Param("min_zncc", 0.7, "minimum ZNCC", 0.0, 1.0, step=0.01, decimals=3,
              help="A point whose best match correlates less than this is lost."),
        Param("max_iter", 30, "max iterations", 1, 500),
        Param("tolerance", 0.001, "convergence (px)", 0.000001, 1.0, step=0.0001, decimals=6,
              help="IC-GN stops when an update moves the subset by less than this."),
        recover_param(),
    )

    def error_kind(self, params: dict) -> str:
        return "photometric"  # 1 - ZNCC: a normalized photometric mismatch, lower is better

    def window_size(self, params: dict) -> int:
        return 2 * int(params["subset_radius"]) + 1

    def start_pass(self, params: dict):
        return _DicPass(self.checked(params))

    def start_recovery(self, params: dict, gray, points):
        params = self.checked(params)
        if not params["recover"] or params["reference"] != FIXED:
            return None
        return _DicMatcher(params, gray, points)


register(DigitalImageCorrelation())
