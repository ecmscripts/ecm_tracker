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

from app.core.trackers.base import Param, TrackingAlgorithm, register

FIXED, AUTO, INCREMENTAL = 0, 1, 2

# Fourth-order central difference, the usual DIC gradient operator (needs 2 px of margin).
_DERIVATIVE = np.array([[1.0, -8.0, 0.0, 8.0, -1.0]], dtype=np.float32) / 12.0
_GRADIENT_MARGIN = 2

# Cubic B-spline interpolation, the DIC standard: on real specimen texture it has about a quarter
# of the sub-pixel bias of cubic convolution (Catmull-Rom). Its prefilter, which turns pixel values
# into spline coefficients, is the inverse of [1, 4, 1] / 6: sqrt(3) * z^|k| with pole
# z = sqrt(3) - 2. Truncated at |k| <= 12 it is exact to ~1e-7, so one separable OpenCV filter
# per frame replaces the usual recursive filter.
_POLE = np.sqrt(3.0) - 2.0
_PREFILTER = (np.sqrt(3.0) * _POLE ** np.abs(np.arange(-12, 13))).astype(np.float32)

# Subset pixels refined together: keeps the per-pixel temporaries cache-sized.
_BATCH_SAMPLES = 1 << 14
_EPS = 1e-9
# A reference subset whose Hessian is this ill-conditioned has too little texture to track.
_MIN_CONDITION = 1e-10


def _spline_coefficients(gray) -> np.ndarray:
    """Flattened float32 cubic B-spline coefficients of a grayscale frame."""
    image = np.asarray(gray, dtype=np.float32)
    return cv2.sepFilter2D(image, cv2.CV_32F, _PREFILTER, _PREFILTER,
                           borderType=cv2.BORDER_REFLECT_101).ravel()


def _bspline_weights(t):
    """Cubic B-spline weights of the coefficients at offsets -1, 0, 1, 2 for fractional t."""
    t2 = t * t
    t3 = t2 * t
    w0 = (1.0 - t) ** 3 / 6.0
    w1 = 0.5 * t3 - t2 + 2.0 / 3.0
    w3 = t3 / 6.0
    return w0, w1, 1.0 - w0 - w1 - w3, w3


def _sample(flat, width, xs, ys):
    """Cubic B-spline interpolation (float32) at (xs, ys) from the row-major coefficients ``flat``
    (see :func:`_spline_coefficients`).

    Positions are float64 so large coordinates keep their sub-pixel part exactly. Callers check
    that every needed sample lies in [1, width-3] x [1, height-3]; positions outside are clamped
    there (meaningless values, but no out-of-bounds access).
    """
    height = flat.size // width
    xs = np.clip(xs, 1.0, width - 3.0)
    ys = np.clip(ys, 1.0, height - 3.0)
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    wx = _bspline_weights((xs - x0).astype(np.float32))
    wy = _bspline_weights((ys - y0).astype(np.float32))
    base = (y0.astype(np.intp) - 1) * width + (x0.astype(np.intp) - 1)
    out = None
    for j in range(4):
        row = base + j * width
        line = (wx[0] * flat.take(row) + wx[1] * flat.take(row + 1)
                + wx[2] * flat.take(row + 2) + wx[3] * flat.take(row + 3))
        out = wy[j] * line if out is None else out + wy[j] * line
    return out


class _DicPass:
    """One pass of DIC: per-point reference subsets, current subset shapes, and the frames the
    reference subsets were cut from (one for a fixed reference)."""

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
        self.usable = np.zeros(p, dtype=bool)
        self._set_references(gray, pts, np.flatnonzero(alive))

    def _set_references(self, gray, pts, idx) -> None:
        """Cut the reference subsets of points ``idx`` around ``pts`` from ``gray``."""
        image = np.asarray(gray, dtype=np.float32)
        frame = self._next_frame
        self._next_frame += 1
        self._frames[frame] = (
            image.ravel(),
            cv2.filter2D(image, -1, _DERIVATIVE).ravel(),
            cv2.filter2D(image, -1, _DERIVATIVE.T).ravel(),
        )
        centres = np.rint(pts[idx]).astype(np.intp)
        low = self.radius + _GRADIENT_MARGIN
        fits = ((centres[:, 0] >= low) & (centres[:, 0] < self.width - low)
                & (centres[:, 1] >= low) & (centres[:, 1] < self.height - low))
        self.usable[idx] = False
        idx, centres = idx[fits], centres[fits]
        self.ref_frame[idx] = frame
        self.center[idx] = centres
        self.offset[idx] = pts[idx] - centres
        self.shape[idx] = 0.0
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            f, fx, fy = (a.astype(np.float64) for a in self._gather(rows))
            mean = f.mean(axis=1)
            f -= mean[:, None]
            norm = np.sqrt(np.einsum("pn,pn->p", f, f))
            sd = self._steepest_descent(fx, fy)
            hessian = np.einsum("pni,pnj->pij", sd, sd)
            eig = np.linalg.eigvalsh(hessian)
            ok = (norm > _EPS) & (eig[:, -1] > 0) & (eig[:, 0] > _MIN_CONDITION * eig[:, -1])
            self.h_inv[rows[ok]] = np.linalg.inv(hessian[ok])
            self.f_mean[rows] = mean
            self.f_norm[rows] = norm
            self.usable[rows] = ok
        live = set(np.unique(self.ref_frame[self.usable]).tolist())
        for stale in [key for key in self._frames if key not in live]:
            del self._frames[stale]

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
        guess = prev_pts[idx]
        if self.search_radius and idx.size:
            guess = guess + self._search(prev_gray, cur_gray, guess)
        image = _spline_coefficients(cur_gray)
        for start in range(0, idx.size, self.batch):
            rows = idx[start:start + self.batch]
            warp, ok, score = self._refine(image, rows, self._initial_warp(rows, guess[start:start + self.batch]))
            ok &= score >= self.min_zncc
            next_pts[rows] = self._positions(rows, warp)
            status[rows[ok]] = 1
            err[rows[ok]] = np.maximum(0.0, 1.0 - score[ok])
            zncc[rows] = score
            self.shape[rows] = np.stack(
                [warp[:, 0, 0] - 1.0, warp[:, 0, 1], warp[:, 1, 0], warp[:, 1, 1] - 1.0], axis=1
            )
            self.usable[rows[~ok]] = False

        tracked = np.flatnonzero(status)
        if self.reference == INCREMENTAL:
            update = tracked
        elif self.reference == AUTO:
            update = tracked[zncc[tracked] < self.update_zncc]
        else:
            update = tracked[:0]
        if update.size:
            self._set_references(cur_gray, next_pts, update)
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
    def _steepest_descent(self, fx, fy):
        if self.affine:
            return np.stack([fx, fx * self.dx, fx * self.dy, fy, fy * self.dx, fy * self.dy], axis=2)
        return np.stack([fx, fy], axis=2)

    def _initial_warp(self, rows, guess):
        """(k, 2, 3) subset warps with the current shape, translated so each point is at ``guess``."""
        shape = self.shape[rows]
        a00, a01, a10, a11 = 1.0 + shape[:, 0], shape[:, 1], shape[:, 2], 1.0 + shape[:, 3]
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
        c = self.center[rows]
        xs = c[:, :1] + warp[:, 0, :1] * self.dx + warp[:, 0, 1:2] * self.dy + warp[:, 0, 2:]
        ys = c[:, 1:] + warp[:, 1, :1] * self.dx + warp[:, 1, 1:2] * self.dy + warp[:, 1, 2:]
        inside = ((xs.min(axis=1) >= 1.0) & (xs.max(axis=1) <= self.width - 3.0)
                  & (ys.min(axis=1) >= 1.0) & (ys.max(axis=1) <= self.height - 3.0))
        return _sample(image, self.width, xs, ys), inside

    def _inverse_delta(self, dp):
        """3x3 inverses of the incremental warps ``dp`` and whether each is invertible."""
        k = len(dp)
        if self.affine:
            a, b, tu, c, d, tv = 1.0 + dp[:, 1], dp[:, 2], dp[:, 0], dp[:, 4], 1.0 + dp[:, 5], dp[:, 3]
        else:
            a, d, b, c = np.ones(k), np.ones(k), np.zeros(k), np.zeros(k)
            tu, tv = dp[:, 0], dp[:, 1]
        det = a * d - b * c
        ok = np.abs(det) > _EPS
        det = np.where(ok, det, 1.0)
        inv = np.zeros((k, 3, 3))
        inv[:, 0, 0], inv[:, 0, 1] = d / det, -b / det
        inv[:, 1, 0], inv[:, 1, 1] = -c / det, a / det
        inv[:, 0, 2] = -(inv[:, 0, 0] * tu + inv[:, 0, 1] * tv)
        inv[:, 1, 2] = -(inv[:, 1, 0] * tu + inv[:, 1, 1] * tv)
        inv[:, 2, 2] = 1.0
        return inv, ok

    def _step_size(self, dp):
        """Largest displacement change (px) the update causes inside the subset, approximately."""
        if self.affine:
            shape = dp[:, [1, 2, 4, 5]] * self.radius
            return np.sqrt(dp[:, 0] ** 2 + dp[:, 3] ** 2 + np.einsum("pi,pi->p", shape, shape))
        return np.hypot(dp[:, 0], dp[:, 1])

    def _refine(self, image, rows, warp):
        """IC-GN on the ZNSSD criterion. Returns (warp, converged, ZNCC; -1 if not converged).

        The ZNCC is that of the last iteration, whose update moved the subset by less than the
        tolerance. Per-pixel arithmetic is float32; the 6x6 solve and the warps are float64.
        """
        f, fx, fy = self._gather(rows)
        f -= self.f_mean[rows, None]
        k = len(rows)
        converged = np.zeros(k, dtype=bool)
        zncc = np.full(k, -1.0)
        active = np.arange(k)
        for _ in range(self.max_iter):
            if not active.size:
                break
            g, inside = self._warped_subset(image, rows[active], warp[active])
            g -= g.mean(axis=1, keepdims=True)
            g_norm = np.sqrt(np.einsum("pn,pn->p", g, g, dtype=np.float64))
            usable = inside & (g_norm > _EPS)
            g_norm = np.where(usable, g_norm, 1.0)
            f_norm = self.f_norm[rows[active]]
            score = np.einsum("pn,pn->p", f[active], g, dtype=np.float64) / (f_norm * g_norm)
            residual = f[active] - (f_norm / g_norm).astype(np.float32)[:, None] * g
            rx, ry = fx[active] * residual, fy[active] * residual
            if self.affine:
                gradient = np.stack([rx.sum(axis=1), rx @ self.dx32, rx @ self.dy32,
                                     ry.sum(axis=1), ry @ self.dx32, ry @ self.dy32], axis=1)
            else:
                gradient = np.stack([rx.sum(axis=1), ry.sum(axis=1)], axis=1)
            dp = -np.einsum("pij,pj->pi", self.h_inv[rows[active]], gradient.astype(np.float64))
            inverse, invertible = self._inverse_delta(dp)
            usable &= invertible
            moved = active[usable]
            full = np.concatenate([warp[moved], np.broadcast_to([[[0.0, 0.0, 1.0]]], (moved.size, 1, 3))], axis=1)
            warp[moved] = np.einsum("pij,pjk->pik", full, inverse[usable])[:, :2]
            done = usable & (self._step_size(dp) < self.tolerance)
            converged[active[done]] = True
            zncc[active[done]] = score[done]
            active = active[usable & ~done]
        return warp, converged, zncc


class DigitalImageCorrelation(TrackingAlgorithm):
    id = "dic"
    label = "Digital image correlation (DIC)"
    description = ("Subset matching by ZNCC with sub-pixel IC-GN refinement. "
                   "Quality is reported as 1 − ZNCC (0 = perfect match).")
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
    )

    def error_kind(self, params: dict) -> str:
        return "photometric"  # 1 - ZNCC: a normalized photometric mismatch, lower is better

    def window_size(self, params: dict) -> int:
        return 2 * int(params["subset_radius"]) + 1

    def start_pass(self, params: dict):
        return _DicPass(self.checked(params))


register(DigitalImageCorrelation())
