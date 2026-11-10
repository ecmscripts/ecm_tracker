"""Full-field strain from tracked points (Qt-free).

At every point and frame a local deformation gradient ``F`` is fitted by least squares to the
motion of the points around it: all valid points whose *reference* position lies within
``radius`` px of the point's own (the "strain window", the point itself included) are fitted
with one affine map reference -> current, exactly as the analysis plugins fit one ``F`` to a
whole zone. A larger window averages more points, so it is less noisy but resolves less detail.

From ``F`` come the Green-Lagrange strain ``E = (F^T F - I) / 2`` (``exx``, ``eyy`` and the
tensor shear ``exy``, in image axes: x right, y down) and the principal stretches
``lambda1 >= lambda2``, reported like the plugins as the linear strains ``e = lambda - 1``.

A point has no strain (NaN) on a frame where it is not validly tracked, where fewer than
:data:`MIN_POINTS` valid points lie in its window, where those points are (nearly) collinear,
or where the fitted ``F`` is not orientation preserving.

All arrays are cut-indexed like :class:`~app.core.result.TrackerResult`: row 0 is the reference
frame, where every strain is exactly zero.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from app.core.affine import MAX_GEOMETRY_CONDITION

#: Valid points (the point itself included) a strain window needs. Three define an affine map
#: exactly; more are needed for the fit to average tracking noise instead of reproducing it.
MIN_POINTS = 6
#: The automatic window radius, in units of the typical distance between neighbouring points:
#: on a regular grid this takes in the two nearest rings (21 points away from the edges).
AUTO_RADIUS_FACTOR = 2.5
#: Per-point quantities of a :class:`StrainField`, by name.
COMPONENTS = ("exx", "eyy", "exy", "e1", "e2", "max_shear", "area_change", "rotation_deg")
# Frames fitted at once: bounds the temporaries of a long sequence.
_FRAME_BATCH = 64


def auto_radius(points) -> float:
    """A strain-window radius (px) suited to the spacing of ``points``:
    :data:`AUTO_RADIUS_FACTOR` times the median distance to the nearest neighbour."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) < 2:
        raise ValueError("A strain window needs at least two points")
    distance, _ = cKDTree(finite).query(finite, k=2)
    spacing = float(np.median(distance[:, 1]))
    if not spacing > 0:
        raise ValueError("The points coincide: there is no spacing to size a strain window from")
    return AUTO_RADIUS_FACTOR * spacing


def _radius(radius, points) -> float:
    if radius is None or radius == 0:
        return auto_radius(points)
    if isinstance(radius, bool) or not isinstance(radius, (int, float, np.integer, np.floating)):
        raise ValueError("The strain window radius must be a number of pixels (or None: automatic)")
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("The strain window radius must be finite and positive (or None: automatic)")
    return radius


class StrainWindow:
    """The strain windows of a fixed set of reference points: which points lie around each.

    Built once per point set and radius, then applied to any number of frames with
    :meth:`deformation_gradients`."""

    def __init__(self, reference_points, radius: Optional[float] = None):
        """``reference_points`` is ``(P, 2)``; ``radius`` in px (None or 0: :func:`auto_radius`)."""
        reference = np.array(reference_points, dtype=np.float64)
        if reference.ndim != 2 or reference.shape[1] != 2:
            raise ValueError("Reference points must have shape (points, 2)")
        self.reference = reference
        self.n_points = len(reference)
        self._usable = np.isfinite(reference).all(axis=1)
        self.radius = _radius(radius, reference)
        usable = np.flatnonzero(self._usable)
        pairs = (cKDTree(reference[usable]).query_pairs(self.radius, output_type="ndarray")
                 if usable.size > 1 else np.zeros((0, 2), dtype=np.intp))
        rows = np.concatenate([usable[pairs[:, 0]], usable[pairs[:, 1]], usable])
        cols = np.concatenate([usable[pairs[:, 1]], usable[pairs[:, 0]], usable])
        # windows[i, j] = 1 where point j lies in the window of point i (symmetric, with i).
        self._windows = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(self.n_points, self.n_points))
        # Centred coordinates keep the sums of products small (they only enter as differences).
        centre = reference[usable].mean(axis=0) if usable.size else np.zeros(2)
        self._x = np.where(self._usable[:, None], reference - centre, 0.0)

    @property
    def window_sizes(self) -> np.ndarray:
        """``(P,)`` points in each window, the point itself included."""
        return np.asarray(self._windows.sum(axis=1)).ravel().astype(int)

    def deformation_gradients(self, coords, valid=None):
        """Fit ``F`` at every point of each frame.

        ``coords`` is ``(P, 2)`` or ``(frames, P, 2)`` current positions and ``valid`` the
        matching bool array (default: every finite position). Returns ``(F, n)``: ``F`` with a
        trailing ``(2, 2)`` (NaN where there is no strain) and ``n``, the valid points each fit
        used (0 where the point itself is not valid)."""
        coords = np.asarray(coords, dtype=np.float64)
        single = coords.ndim == 2
        if single:
            coords = coords[None]
        if coords.ndim != 3 or coords.shape[1:] != (self.n_points, 2):
            raise ValueError(f"coords must have shape (frames, {self.n_points}, 2)")
        ok = self._usable[None] & np.isfinite(coords).all(axis=2)
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            if single:
                valid = valid[None]
            if valid.shape != coords.shape[:2]:
                raise ValueError("valid must match the (frames, points) shape of coords")
            ok &= valid
        gradients = np.empty(coords.shape[:2] + (2, 2))
        counts = np.empty(coords.shape[:2], dtype=int)
        for start in range(0, len(coords), _FRAME_BATCH):
            rows = slice(start, start + _FRAME_BATCH)
            gradients[rows], counts[rows] = self._fit(coords[rows], ok[rows])
        return (gradients[0], counts[0]) if single else (gradients, counts)

    def _fit(self, coords, ok):
        """Weighted least squares for a batch of frames, all points at once: with the window
        sums of 1, X, X X^T, u and u X^T (u = displacement, X = reference position),
        ``grad u = (S_uX - S_u S_X^T / n) (S_XX - S_X S_X^T / n)^-1`` and ``F = I + grad u``."""
        w = ok.T.astype(np.float64)  # (P, T)
        windows = self._windows
        x, y = self._x[:, :1], self._x[:, 1:]
        displacement = np.where(ok[..., None], coords - self.reference, 0.0)
        u, v = displacement[..., 0].T, displacement[..., 1].T  # (P, T), zero where not valid
        n = windows @ w
        sx, sy = windows @ (w * x), windows @ (w * y)
        sxx, sxy, syy = windows @ (w * x * x), windows @ (w * x * y), windows @ (w * y * y)
        su, sv = windows @ u, windows @ v
        sux, suy, svx, svy = windows @ (u * x), windows @ (u * y), windows @ (v * x), windows @ (v * y)
        inverse_n = 1.0 / np.maximum(n, 1.0)
        axx, axy, ayy = sxx - sx * sx * inverse_n, sxy - sx * sy * inverse_n, syy - sy * sy * inverse_n
        hux, huy = sux - su * sx * inverse_n, suy - su * sy * inverse_n
        hvx, hvy = svx - sv * sx * inverse_n, svy - sv * sy * inverse_n
        # The eigenvalues of the 2x2 scatter matrix say whether the window's points span a plane.
        half_trace = 0.5 * (axx + ayy)
        det = axx * ayy - axy * axy
        spread = np.sqrt(np.maximum(half_trace * half_trace - det, 0.0))
        largest, smallest = half_trace + spread, half_trace - spread
        fitted = (ok.T & (n >= MIN_POINTS) & (largest > 0)
                  & (smallest > largest / MAX_GEOMETRY_CONDITION ** 2))
        det = np.where(fitted, det, 1.0)
        gradient = np.empty(w.shape + (2, 2))
        gradient[..., 0, 0] = 1.0 + (hux * ayy - huy * axy) / det
        gradient[..., 0, 1] = (huy * axx - hux * axy) / det
        gradient[..., 1, 0] = (hvx * ayy - hvy * axy) / det
        gradient[..., 1, 1] = 1.0 + (hvy * axx - hvx * axy) / det
        # Mechanics needs an orientation-preserving F; anything else is a failed fit.
        fitted &= (gradient[..., 0, 0] * gradient[..., 1, 1]
                   - gradient[..., 0, 1] * gradient[..., 1, 0]) > 0
        gradient[~fitted] = np.nan
        counts = np.where(ok.T, np.rint(n), 0).astype(int)
        return gradient.transpose(1, 0, 2, 3), counts.T


def green_lagrange(F):
    """``(exx, eyy, exy)`` of the Green-Lagrange strain ``(F^T F - I) / 2`` for ``F`` with a
    trailing ``(2, 2)``; ``exy`` is the tensor shear (half the engineering shear)."""
    F = np.asarray(F, dtype=np.float64)
    a, b, c, d = F[..., 0, 0], F[..., 0, 1], F[..., 1, 0], F[..., 1, 1]
    return 0.5 * (a * a + c * c - 1.0), 0.5 * (b * b + d * d - 1.0), 0.5 * (a * b + c * d)


def principal_stretches(F):
    """``(lambda1, lambda2)``, ``lambda1 >= lambda2``, of ``F`` with a trailing ``(2, 2)``: the
    square roots of the eigenvalues of ``F^T F``."""
    exx, eyy, exy = green_lagrange(F)
    mean = exx + eyy + 1.0  # half the trace of C = F^T F
    spread = np.sqrt((exx - eyy) ** 2 + 4.0 * exy * exy)  # half the difference of its eigenvalues
    return np.sqrt(mean + spread), np.sqrt(np.maximum(mean - spread, 0.0))


def component(F, name: str) -> np.ndarray:
    """The strain quantity ``name`` (one of :data:`COMPONENTS`) of ``F`` with a trailing
    ``(2, 2)``. See :class:`StrainField` for their definitions."""
    if name in ("exx", "eyy", "exy"):
        return green_lagrange(F)[("exx", "eyy", "exy").index(name)]
    if name in ("e1", "e2", "max_shear"):
        lambda1, lambda2 = principal_stretches(F)
        if name == "max_shear":
            return 0.5 * (lambda1 - lambda2)
        return (lambda1 if name == "e1" else lambda2) - 1.0
    F = np.asarray(F, dtype=np.float64)
    if name == "area_change":
        return F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0] - 1.0
    if name == "rotation_deg":
        return np.degrees(np.arctan2(F[..., 1, 0] - F[..., 0, 1], F[..., 0, 0] + F[..., 1, 1]))
    raise ValueError(f"Unknown strain quantity {name!r}. Available: {', '.join(COMPONENTS)}")


@dataclass(frozen=True)
class StrainField:
    """Local deformation at every point and frame (see the module docstring).

    ``F[t, p]`` is the deformation gradient of point ``p`` at cut frame ``t`` (NaN where there
    is no strain) and ``n_points[t, p]`` the number of valid points its fit used. Derived, each
    ``(frames, points)``:

    * ``exx``, ``eyy``, ``exy`` - Green-Lagrange strain in image axes (``exy``: tensor shear).
    * ``lambda1 >= lambda2`` - principal stretches; ``e1``, ``e2`` - ``lambda - 1``.
    * ``max_shear`` - ``(lambda1 - lambda2) / 2``.
    * ``area_change`` - ``det F - 1``.
    * ``rotation_deg`` - rigid rotation of the neighbourhood (degrees; positive turns the
      image x axis toward the image y axis).
    """

    radius: float
    F: np.ndarray  # (frames, points, 2, 2) float64
    n_points: np.ndarray  # (frames, points) int

    def __post_init__(self):
        for name in ("F", "n_points"):
            value = np.array(getattr(self, name))
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def defined(self) -> np.ndarray:
        """``(frames, points)`` bool: where a strain was fitted."""
        return np.isfinite(self.F).all(axis=(2, 3))

    def component(self, name: str) -> np.ndarray:
        """The quantity ``name`` (one of :data:`COMPONENTS`, ``lambda1`` or ``lambda2``)."""
        if name in ("lambda1", "lambda2"):
            return principal_stretches(self.F)[name == "lambda2"]
        return component(self.F, name)

    exx = property(lambda self: component(self.F, "exx"))
    eyy = property(lambda self: component(self.F, "eyy"))
    exy = property(lambda self: component(self.F, "exy"))
    e1 = property(lambda self: component(self.F, "e1"))
    e2 = property(lambda self: component(self.F, "e2"))
    max_shear = property(lambda self: component(self.F, "max_shear"))
    area_change = property(lambda self: component(self.F, "area_change"))
    rotation_deg = property(lambda self: component(self.F, "rotation_deg"))
    lambda1 = property(lambda self: principal_stretches(self.F)[0])
    lambda2 = property(lambda self: principal_stretches(self.F)[1])


def strain_field(coords, valid=None, radius: Optional[float] = None) -> StrainField:
    """The :class:`StrainField` of tracked ``coords`` ``(frames, points, 2)``, row 0 being the
    reference configuration. ``valid`` is the matching ``(frames, points)`` bool array (default:
    every finite position); a point not valid on the reference frame never has a strain.
    ``radius`` is the strain-window radius in px (None or 0: :func:`auto_radius`)."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[2] != 2 or coords.shape[0] == 0:
        raise ValueError("coords must have nonempty shape (frames, points, 2)")
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != coords.shape[:2]:
            raise ValueError("valid must match the (frames, points) shape of coords")
        reference = np.where(valid[0][:, None], coords[0], np.nan)
    else:
        reference = coords[0]
    window = StrainWindow(reference, radius)
    F, n_points = window.deformation_gradients(coords, valid)
    return StrainField(radius=window.radius, F=F, n_points=n_points)
