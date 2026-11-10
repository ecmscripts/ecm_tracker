"""Lucas-Kanade with an affine window.

Plain LK moves each point's square window rigidly, so under strain or rotation the window content
stops matching and the point drifts. Here the window may also stretch, shear and rotate with the
material: its warp has six parameters (u, ux, uy, v, vx, vy), estimated by inverse-compositional
Gauss-Newton (Baker & Matthews, "Lucas-Kanade 20 years on: a unifying framework", IJCV 56, 2004).

1. **Prediction.** OpenCV's pyramidal LK tracks every point from the previous frame to the current
   one, which catches large frame-to-frame motion coarse to fine at C++ speed.
2. **Affine refinement.** At full resolution the window, with the shape it had in the previous
   frame, is refined from the predicted position against its reference window.
3. **Acceptance.** A point is lost when its window does not fit in the reference frame or has too
   little texture (``min_eig_threshold``, OpenCV's scale), the window leaves the image or the
   update degenerates, or the final zero-normalized cross-correlation (ZNCC) is below
   ``min_correlation``. The step's error value is ``1 - ZNCC`` (0 = perfect).

With the default fixed reference every frame is matched against the windows of the pass's first
frame, so positions do not drift while the shape follows the deformation (Blender's "Affine"
motion model with keyframe matching). "Previous frame" re-cuts the windows from every frame.
"""
import cv2
import numpy as np

from app.core.trackers import icgn
from app.core.trackers.base import FIXED, INCREMENTAL, Param, TrackingAlgorithm, register

BILINEAR, SPLINE = 0, 1

# Window pixels refined together: keeps the per-pixel temporaries cache-sized.
_BATCH_SAMPLES = 1 << 14
# A reference window whose Hessian is this ill-conditioned has too little texture to track.
_MIN_CONDITION = 1e-10


def predict(prev_gray, cur_gray, points, predictor: dict):
    """OpenCV's pyramidal LK from float32 ``points`` (k, 2) in the previous frame: positions
    (k, 2) in the current frame and whether each was found. A point's prediction does not depend
    on which other points are in the call."""
    predicted, found, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, points.reshape(-1, 1, 2), None, **predictor)
    return predicted.reshape(-1, 2), found.reshape(-1)


class _AffineLkPass:
    """One pass: per point the reference window (centre pixel, intensity statistics, inverse
    Hessian) and the shape (2x2 linear part) of its current warp."""

    def __init__(self, params: dict):
        self.radius = params["win_size"] // 2
        self.reference = params["reference"]
        self.normalize = params["normalize"]
        self.spline = params["interpolation"] == SPLINE
        self.min_correlation = params["min_correlation"]
        self.max_iter = params["max_iter"]
        self.epsilon = params["epsilon"]
        self.min_eig = params["min_eig_threshold"]
        window = 2 * self.radius + 1
        self.predictor = dict(
            winSize=(window, window),
            maxLevel=params["max_level"],
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        dy, dx = np.mgrid[-self.radius:self.radius + 1, -self.radius:self.radius + 1]
        self.dx_int = dx.ravel()
        self.dy_int = dy.ravel()
        self.dx = self.dx_int.astype(np.float64)
        self.dy = self.dy_int.astype(np.float64)
        self.dx32 = self.dx.astype(np.float32)
        self.dy32 = self.dy.astype(np.float32)
        # An affine window's extremes are its corners: they decide whether it is inside.
        self.corner_dx = np.array([-1.0, 1.0, -1.0, 1.0]) * self.radius
        self.corner_dy = np.array([-1.0, -1.0, 1.0, 1.0]) * self.radius
        self.batch = max(1, _BATCH_SAMPLES // self.dx.size)
        self.center = None  # set from the pass's first frame on the first call
        # (previous frame, current frame, predicted, found) of the points _trackable returns,
        # left by AffineLucasKanade.prepare_steps for the next call.
        self.shared_prediction = None

    # ---- state ------------------------------------------------------------------
    def _start(self, gray, pts, alive) -> None:
        p = len(pts)
        self.height, self.width = gray.shape[:2]
        self.center = np.zeros((p, 2), dtype=np.intp)  # reference window centre (pixel)
        self.offset = np.zeros((p, 2))  # point - centre, in the reference frame
        self.f_mean = np.zeros(p)
        self.f_norm = np.zeros(p)
        self.h_inv = np.zeros((p, 6, 6))
        self.shape = np.tile(np.eye(2), (p, 1, 1))  # linear part of the current warp
        self.usable = np.zeros(p, dtype=bool)
        self._set_references(gray, pts, np.flatnonzero(alive))

    def _set_references(self, gray, pts, idx) -> None:
        """Cut the reference windows of points ``idx`` around ``pts`` from ``gray``."""
        self._ref = icgn.reference_images(gray)
        centres = np.rint(pts[idx]).astype(np.intp)
        low = self.radius + icgn.GRADIENT_MARGIN
        fits = ((centres[:, 0] >= low) & (centres[:, 0] < self.width - low)
                & (centres[:, 1] >= low) & (centres[:, 1] < self.height - low))
        self.usable[idx] = False
        idx, centres = idx[fits], centres[fits]
        self.center[idx] = centres
        self.offset[idx] = pts[idx] - centres
        self.shape[idx] = np.eye(2)
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            f, fx, fy = (a.astype(np.float64) for a in self._gather(rows))
            mean = f.mean(axis=1)
            f -= mean[:, None]
            norm = np.sqrt(np.einsum("pn,pn->p", f, f))
            sd = icgn.steepest_descent(fx, fy, self.dx, self.dy, True)
            hessian = np.einsum("pni,pnj->pij", sd, sd)
            eig = np.linalg.eigvalsh(hessian)
            ok = ((norm > icgn.EPS) & (eig[:, -1] > 0) & (eig[:, 0] > _MIN_CONDITION * eig[:, -1])
                  & (self._min_eigenvalue(hessian) >= self.min_eig))
            self.h_inv[rows[ok]] = np.linalg.inv(hessian[ok])
            self.f_mean[rows] = mean
            self.f_norm[rows] = norm
            self.usable[rows] = ok

    def _min_eigenvalue(self, hessian):
        """OpenCV's texture measure from the translation block of the Hessians: the smaller
        eigenvalue of the gradient matrix per window pixel, with OpenCV's Scharr scaling
        (1/1024 for 0..255 frames)."""
        a, b, c = hessian[:, 0, 0], hessian[:, 0, 3], hessian[:, 3, 3]
        return (a + c - np.sqrt((a - c) ** 2 + 4.0 * b * b)) / (2.0 * 1024.0 * self.dx.size)

    def _gather(self, rows):
        """Reference intensities and gradients (float32, (k, n)) of points ``rows``."""
        flat = ((self.center[rows, 1:] + self.dy_int) * self.width
                + (self.center[rows, :1] + self.dx_int))
        image, gx, gy = self._ref
        return image.take(flat), gx.take(flat), gy.take(flat)

    # ---- the step -----------------------------------------------------------------
    def _trackable(self, prev_gray, prev_pts, alive):
        """Indices of the points this transition tracks (float64 ``prev_pts``); cuts the
        reference windows on the pass's first call."""
        if self.center is None:
            self._start(prev_gray, prev_pts, alive)
        return np.flatnonzero(np.asarray(alive, dtype=bool) & self.usable)

    def _predict(self, prev_gray, cur_gray, prev_pts, idx):
        """Pyramidal-LK positions (k, 2) of points ``idx`` in the current frame and whether each
        was found: the prediction prepare_steps made for all chunks at once, else this chunk's."""
        shared, self.shared_prediction = self.shared_prediction, None
        if (shared is not None and shared[0] is prev_gray and shared[1] is cur_gray
                and len(shared[2]) == idx.size):
            return shared[2], shared[3]
        return predict(prev_gray, cur_gray, prev_pts[idx].astype(np.float32), self.predictor)

    def __call__(self, prev_gray, cur_gray, prev_pts, alive):
        prev_pts = np.asarray(prev_pts, dtype=np.float64)
        idx = self._trackable(prev_gray, prev_pts, alive)
        p = len(prev_pts)
        next_pts = prev_pts.copy()
        status = np.zeros(p, dtype=np.uint8)
        err = np.full(p, np.inf)
        if idx.size:
            predicted, found = self._predict(prev_gray, cur_gray, prev_pts, idx)
            predicted = predicted.astype(np.float64)
            # A point the predictor loses is refined from where it was.
            guess = np.where(found.reshape(-1, 1).astype(bool) & np.isfinite(predicted),
                             predicted, prev_pts[idx])
            image = icgn.spline_coefficients(cur_gray) if self.spline else icgn.pixels(cur_gray)
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            warp, lost, zncc = self._refine(image, rows, self._initial_warp(rows, guess[start:start + self.batch]))
            ok = ~lost & (zncc >= self.min_correlation)
            next_pts[rows] = self._positions(rows, warp)
            status[rows[ok]] = 1
            err[rows[ok]] = np.maximum(0.0, 1.0 - zncc[ok])
            self.shape[rows] = warp[:, :, :2]
            self.usable[rows[~ok]] = False

        tracked = np.flatnonzero(status)
        if self.reference == INCREMENTAL and tracked.size:
            self._set_references(cur_gray, next_pts, tracked)
        return next_pts, status, err

    # ---- IC-GN ----------------------------------------------------------------------
    def _initial_warp(self, rows, guess):
        """(k, 2, 3) window warps with the current shape, translated so each point is at ``guess``."""
        shape = self.shape[rows]
        t = guess - self.center[rows] - np.einsum("pij,pj->pi", shape, self.offset[rows])
        return np.concatenate([shape, t[:, :, None]], axis=2)

    def _positions(self, rows, warp):
        return (self.center[rows] + np.einsum("pij,pj->pi", warp[:, :, :2], self.offset[rows])
                + warp[:, :, 2])

    def _sample(self, image, rows, warp):
        """Current-frame intensities under ``warp`` and whether the window is inside the image."""
        centre = self.center[rows]
        cx, cy = icgn.window_points(centre, warp, self.corner_dx, self.corner_dy)
        lo, hi = (1.0, 3.0) if self.spline else (0.0, 1.0)
        inside = ((cx.min(axis=1) >= lo) & (cx.max(axis=1) <= self.width - hi)
                  & (cy.min(axis=1) >= lo) & (cy.max(axis=1) <= self.height - hi))
        xs, ys = icgn.window_points(centre, warp, self.dx, self.dy)
        sample = icgn.sample_spline if self.spline else icgn.sample_bilinear
        return sample(image, self.width, xs, ys), inside

    def _refine(self, image, rows, warp):
        """IC-GN on the SSD, or with ``normalize`` the ZNSSD, criterion.

        Returns the warps, which points were lost (the window left the image or the update
        degenerated) and the ZNCC evaluated at the returned, fully updated warp.
        """
        f, fx, fy = self._gather(rows)
        f0 = f - self.f_mean[rows, None].astype(np.float32)
        f_norm = self.f_norm[rows]
        lost = np.zeros(len(rows), dtype=bool)
        zncc = np.full(len(rows), -1.0)
        active = np.arange(len(rows))
        for _ in range(self.max_iter):
            if not active.size:
                break
            g, usable = self._sample(image, rows[active], warp[active])
            g0 = g - g.mean(axis=1, keepdims=True)
            g_norm = np.sqrt(np.einsum("pn,pn->p", g0, g0, dtype=np.float64))
            usable &= g_norm > icgn.EPS
            g_norm = np.where(usable, g_norm, 1.0)
            if self.normalize:
                residual = f0[active] - (f_norm[active] / g_norm).astype(np.float32)[:, None] * g0
            else:
                residual = f[active] - g
            gradient = icgn.gradient(fx[active] * residual, fy[active] * residual,
                                     self.dx32, self.dy32, True)
            dp = -np.einsum("pij,pj->pi", self.h_inv[rows[active]], gradient.astype(np.float64))
            inverse, invertible = icgn.inverse_delta(dp)
            usable &= invertible
            lost[active[~usable]] = True
            moved = active[usable]
            warp[moved] = icgn.compose(warp[moved], inverse[usable])
            done = usable & (icgn.step_size(dp, self.radius) < self.epsilon)
            active = active[usable & ~done]
        # Even the final permitted update can leave the image or spoil a good match.
        # Acceptance and reported error must describe the coordinates we actually return.
        lost |= ~np.isfinite(warp).all(axis=(1, 2))
        active = np.flatnonzero(~lost)
        if active.size:
            g, usable = self._sample(image, rows[active], warp[active])
            g0 = g - g.mean(axis=1, keepdims=True)
            g_norm = np.sqrt(np.einsum("pn,pn->p", g0, g0, dtype=np.float64))
            usable &= g_norm > icgn.EPS
            score = np.einsum("pn,pn->p", f0[active], g0, dtype=np.float64) / (
                f_norm[active] * np.where(usable, g_norm, 1.0))
            usable &= np.isfinite(score)
            lost[active[~usable]] = True
            zncc[active[usable]] = np.clip(score[usable], -1.0, 1.0)
        return warp, lost, zncc


class AffineLucasKanade(TrackingAlgorithm):
    id = "lk_affine"
    parallel = True  # every window is matched on its own
    label = "Affine Lucas-Kanade"
    description = ("Lucas-Kanade whose window stretches, shears and rotates with the material. "
                   "Quality is reported as 1 − ZNCC (0 = perfect match).")
    params = (
        Param("reference", FIXED, "reference window",
              choices=(("Fixed: pass start frame (no drift)", FIXED),
                       ("Previous frame (incremental)", INCREMENTAL)),
              help="Fixed matches every frame against the windows of the pass's first frame, "
                   "with the affine shape following the deformation, so positions do not drift. "
                   "Previous frame re-cuts the windows each frame and accumulates drift."),
        Param("win_size", 31, "window size (px)", 5, 201, step=2,
              help="Side of the square window (odd). Affine windows need more texture than "
                   "translation-only ones: larger windows are more robust but average more "
                   "local deformation."),
        Param("max_level", 3, "pyramid levels", 0, 10,
              help="Levels of the pyramidal LK that predicts each frame's motion; more levels "
                   "catch larger frame-to-frame motion."),
        Param("normalize", True, "normalize intensities",
              help="Match zero-mean, unit-norm windows: insensitive to brightness and contrast "
                   "changes such as photobleaching. Off: the classic sum of squared differences."),
        Param("interpolation", SPLINE, "interpolation",
              choices=(("Cubic B-spline (accurate)", SPLINE), ("Bilinear (fast)", BILINEAR)),
              help="Sub-pixel sampling of the current frame. The B-spline has a quarter of the "
                   "bilinear sub-pixel bias."),
        Param("min_correlation", 0.75, "minimum correlation", 0.0, 1.0, step=0.01, decimals=3,
              help="A point whose final match correlates (ZNCC) less than this is lost."),
        Param("max_iter", 20, "max iterations", 1, 500),
        Param("epsilon", 0.01, "convergence (px)", 0.000001, 10.0, step=0.001, decimals=6,
              help="Refinement stops when an update moves the window by less than this."),
        Param("min_eig_threshold", 1e-4, "minEigThreshold", 0.0, 1.0, step=0.0001, decimals=6,
              help="Windows with less texture are not tracked (OpenCV's minimum-eigenvalue scale)."),
    )

    def error_kind(self, params: dict) -> str:
        return "photometric"  # 1 - ZNCC: a normalized photometric mismatch, lower is better

    def window_size(self, params: dict) -> int:
        return 2 * (int(params["win_size"]) // 2) + 1

    def start_pass(self, params: dict):
        return _AffineLkPass(self.checked(params))

    def prepare_steps(self, steps, prev_gray, cur_gray, points, alive) -> None:
        """Predict the points of all chunks with one pyramidal-LK call. OpenCV builds the
        pyramids and derivative images of both frames on every call, which on large frames
        costs more than tracking a chunk does."""
        requests = []
        for step, pts, living in zip(steps, points, alive):
            pts = np.asarray(pts, dtype=np.float64)
            requests.append(pts[step._trackable(prev_gray, pts, living)].astype(np.float32))
        if not sum(len(request) for request in requests):
            return
        predicted, found = predict(prev_gray, cur_gray, np.concatenate(requests),
                                   steps[0].predictor)
        start = 0
        for step, request in zip(steps, requests):
            stop = start + len(request)
            step.shared_prediction = (prev_gray, cur_gray, predicted[start:stop], found[start:stop])
            start = stop


register(AffineLucasKanade())
