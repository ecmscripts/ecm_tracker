"""The Affine Zone Tool engine: polygon zones, per-zone homogeneous deformation, RANSAC, export.

Qt-free (importable headless). For each polygon zone the tracked points inside it are fit (least
squares, reference → frame) with an affine map ``x' = F x + b``. The linear part ``F`` is the
zone's homogenized **deformation gradient**; its left Cauchy–Green tensor ``B = F Fᵀ`` yields the
two **principal stretches** ``λ1 ≥ λ2`` and their unit eigenvectors (principal directions in the
current configuration). The translation ``b`` is irrelevant for motion analysis and is discarded.
"""
from __future__ import annotations

import csv
import os
import re
import weakref
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.plugins import Change, PluginEngine, SessionError, command, require_int
from app.plugins.analysis import (
    ROI,
    atomic_open,
    compose_alignment_affines,
    fit_affine,
    principal_stretches,
    ransac_affine,
    ransac_parameters,
)

MIN_ZONE_POINTS = 3  # an affine fit needs at least 3 correspondences (and a polygon 3 vertices)

#: The ``quality_flag`` column of the CSV export: the analysis's quality flag as a number.
QUALITY_FLAG_CODES = {None: 0, "green": 1, "yellow": 2, "red": 3}

# Distinct, non-red palette — red is reserved for RANSAC-preview outliers.
PALETTE = [
    "#2563eb",  # blue
    "#16a34a",  # green
    "#f59e0b",  # amber
    "#9333ea",  # purple
    "#0891b2",  # teal
    "#db2777",  # magenta
    "#65a30d",  # olive
    "#92400e",  # brown
    "#0ea5e9",  # sky
    "#7c3aed",  # violet
]

_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def default_zone_color(index: int) -> str:
    """A distinct, non-red ``#rrggbb`` color for the zone at ``index`` (cycles ``PALETTE``)."""
    return PALETTE[index % len(PALETTE)]


def next_zone_color(used) -> str:
    """The least-used palette color among the zones' colors ``used`` (first in palette order on a
    tie): a free color while there is one, then the palette cycles evenly.

    After deleting a zone its color is free again, so a new zone never repeats a color that is
    still on screen while the palette lasts."""
    counts = {color: 0 for color in PALETTE}
    for color in used:
        color = str(color).lower()
        if color in counts:
            counts[color] += 1
    return min(PALETTE, key=lambda color: counts[color])  # min() keeps the first of equals


def _color(color) -> str:
    if not isinstance(color, str) or not _HEX_COLOR.match(color):
        raise ValueError(f"A zone color is a '#rrggbb' string, got {color!r}")
    return color.lower()


def _polygon(polygon) -> List[Tuple[float, float]]:
    try:
        array = np.asarray(polygon, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("A zone polygon is a sequence of (x, y) vertices") from None
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("A zone polygon is a sequence of (x, y) vertices")
    if len(array) < MIN_ZONE_POINTS:
        raise ValueError(f"A zone polygon needs at least {MIN_ZONE_POINTS} vertices, got {len(array)}")
    if not np.isfinite(array).all():
        raise ValueError("Zone polygon vertices must be finite")
    return [(float(x), float(y)) for x, y in array]


@dataclass(frozen=True)
class Zone:
    """A drawn polygon zone (image coordinates, drawn on the reference frame) and its color."""

    polygon: Tuple[Tuple[float, float], ...]
    color: str = PALETTE[0]

    def __post_init__(self):
        object.__setattr__(self, "polygon", tuple(_polygon(self.polygon)))
        object.__setattr__(self, "color", _color(self.color))


@dataclass(frozen=True, eq=False)
class ZoneStretch:
    """One zone's homogeneous deformation from the reference frame to a frame.

    ``F`` is the reported 2x2 deformation gradient; ``lambda_1 ≥ lambda_2`` the principal
    stretches with unit directions ``v1``/``v2`` (current configuration); ``point_ids`` the
    original columns of the active, valid points inside the zone that the fit used.
    """

    zone: int
    n_points: int
    lambda_1: float
    lambda_2: float
    v1: Tuple[float, float]
    v2: Tuple[float, float]
    F: np.ndarray
    point_ids: np.ndarray


@dataclass(frozen=True, eq=False)
class StretchSeries:
    """Principal stretches of every zone over the tracked frames (what the plot shows).

    ``lambda_1`` / ``lambda_2`` have shape ``(zones, frames)``; NaN where a zone has no valid fit.
    ``frame_indices`` are the global frame indices of the columns.
    """

    frame_indices: np.ndarray
    lambda_1: np.ndarray
    lambda_2: np.ndarray


def points_in_polygon(polygon, pts):
    """Boolean mask of which (x, y) rows of ``pts`` fall inside ``polygon``. Delegates to
    ``ROI.contains_many`` so the point-in-polygon test lives in one place."""
    return ROI(list(polygon)).contains_many(pts)


def fit_zone_deformation(polygon, ref_pts, cur_pts, valid=None):
    """Least-squares affine fit for the points inside ``polygon``.

    Returns ``(local_idx, F, b)`` where ``local_idx`` indexes into the active-point arrays, ``F``
    is the 2×2 deformation gradient (linear part of ``x' = F x + b``) and ``b`` is the translation
    (discarded by callers). Returns ``None`` if the zone holds too few points.

    ``valid`` (optional) is a bool mask over the active points; points that are False — e.g. a
    track LK lost at this frame, whose last position was carried forward — are excluded so dead
    tracks don't bias the deformation gradient.
    """
    return _fit_members(polygon, ref_pts, cur_pts, valid)


def _fit_members(polygon, ref_pts, cur_pts, valid=None, inside=None):
    """:func:`fit_zone_deformation` with an optional precomputed membership mask ``inside``."""
    inside = points_in_polygon(polygon, ref_pts) if inside is None else np.array(inside, dtype=bool)
    if valid is not None:
        inside &= np.asarray(valid, dtype=bool)
    fit = fit_affine(ref_pts, cur_pts, inside)
    if fit is not None and (np.linalg.det(fit[1]) <= 0 or np.linalg.cond(fit[1]) > 1e8):
        return None
    return fit


def _ransac_affine(src, dst, sample_size, reproj, max_iters, confidence):
    """Custom RANSAC affine fit of ``src`` → ``dst`` using ``sample_size`` points per hypothesis.

    Generalizes OpenCV's minimal-sample (3-point) RANSAC: each hypothesis is a least-squares affine
    fit over ``sample_size`` randomly drawn correspondences (exact when ``sample_size == 3``, an
    averaging fit when larger — less sensitive to noise on any single inlier, at the cost of needing
    more iterations to draw an all-inlier sample). Inliers are points whose reprojection error is
    ``<= reproj`` px; the best consensus set wins and the model is refit on it. The iteration count
    adapts to the running best inlier ratio (capped at ``max_iters``) so ``confidence`` keeps
    OpenCV's meaning. Deterministic (fixed seed) so the live preview is stable across re-runs.

    Returns ``(M, inliers)``: ``M`` is the 2×3 affine (``None`` if no 3+-point consensus is found),
    ``inliers`` a bool array aligned to the input rows. If there are too few points to separate
    signal from noise (``n <= sample_size``), every point is an inlier (nothing to clean).
    """
    return ransac_affine(
        src,
        dst,
        sample_size=sample_size,
        reproj=reproj,
        max_iters=max_iters,
        confidence=confidence,
    )


def fit_zone_affine(polygon, ref_pts, cur_pts, reproj=3.0, sample_size=3, max_iters=2000,
                    confidence=0.99, valid=None, inside=None):
    """RANSAC affine fit for the points inside ``polygon`` (used by the cleaning dialog).

    Uses a custom RANSAC (:func:`_ransac_affine`) with ``sample_size`` points per hypothesis fit
    (3 = minimal exact sample, more = least-squares averaging). Returns ``(local_idx, M, inliers)``
    where ``M`` is the 2×3 affine (or None) and ``inliers`` is a bool array aligned to ``local_idx``.
    Returns ``None`` if the zone holds too few points. ``valid`` (optional) excludes lost tracks
    before RANSAC, as in :func:`fit_zone_deformation`; ``inside`` (optional) is a precomputed
    membership mask over ``ref_pts``.
    """
    inside = points_in_polygon(polygon, ref_pts) if inside is None else np.array(inside, dtype=bool)
    if valid is not None:
        inside = inside & np.asarray(valid, dtype=bool)
    local_idx = np.where(inside)[0]
    if local_idx.size < MIN_ZONE_POINTS:
        return None
    src = ref_pts[local_idx].astype(np.float64)
    dst = cur_pts[local_idx].astype(np.float64)
    M, inliers = _ransac_affine(
        src, dst, sample_size=sample_size, reproj=reproj,
        max_iters=max_iters, confidence=confidence,
    )
    return local_idx, M, inliers


class AffineZonesEngine(PluginEngine):
    """Polygon zones with a homogeneous (affine) deformation fit each: ``session.plugin("affine_zones")``.

    Zones are polygons in image coordinates, drawn on the reference frame: a zone holds the
    tracked points whose reference-frame position lies inside it. For any tracked frame each zone
    is fit with ``x' = F x + b`` (active points valid at that frame) and reported as principal
    stretches ``λ1 ≥ λ2`` of ``B = F Fᵀ`` with their directions. RANSAC cleaning removes a zone's
    points that do not follow its affine motion (undoable in the main window's Cleanup)::

        zones = session.plugin("affine_zones")
        z = zones.add_zone([(60, 50), (240, 50), (240, 180), (60, 180)])
        zones.add_all_points_zone()               # convex hull of all active points
        zones.set_zone_polygon(z, [(60, 40), (250, 40), (250, 180), (60, 180)])  # reshape
        zones.apply_ransac(z, reproj=2.0)         # judged at the last tracked frame
        for s in zones.stretches(session.last_index):
            print(s and (s.lambda_1, s.lambda_2))
        zones.export_csv(r"C:/data/zone_stretches.csv")
        zones.remove_zone(1)                      # or remove_zones([...]), clear_zones()

    Zone indices are 0-based (the window shows them as "Zone 1", ...). ``include_alignment``
    restores an aligned image pair's scale/shear in the reported stretches (identity otherwise).
    Loading another sequence, or moving the reference frame, removes the zones. The zones are
    saved with the project and come back when it (or its analysis) is opened again.
    """

    #: Change kind: the zone list (polygons or colors) changed.
    ZONES = "zones"
    #: Version of the :meth:`project_state` format.
    STATE_VERSION = 1

    def __init__(self, ctx):
        super().__init__(ctx)
        self._zones: List[Zone] = []
        self._reference_owner: Optional[int] = None  # reference frame the zones were drawn on
        # (weakref to the coords array, {polygon: membership mask}): see memberships(). Keyed on
        # the identity of the context's cached coords snapshot, replaced whenever the points change.
        self._membership_cache = None

    # ---- reads ------------------------------------------------------------------------------
    @property
    def zones(self) -> Tuple[Zone, ...]:
        """The zones (immutable :class:`Zone` objects), in index order."""
        return tuple(self._zones)

    def correction_at(self, cut: int, include_alignment: bool = True) -> np.ndarray:
        """2x2 alignment-restoration matrix of tracked frame ``cut`` (identity unless
        ``include_alignment`` and the sequence is an aligned image pair)."""
        if not include_alignment:
            return np.eye(2)
        return self.ctx.alignment_affine(self.ctx.cut_to_global(cut))

    def fit_zone(self, zone: Zone, ref_pts, cur_pts, cut: int, valid=None, *,
                 include_alignment: bool = True, inside=None):
        """Reported ``(local_idx, F)`` of one zone between the reference and frame ``cut``, or None.

        Membership/validity are determined before restoring deformation. Translation is
        deliberately omitted; RANSAC continues to use the uncorrected pixel-space fit.
        ``inside`` (optional) is the zone's precomputed membership mask over ``ref_pts``
        (:meth:`memberships`); it only saves the point-in-polygon test, the fit is the same.
        """
        fit = _fit_members(zone.polygon, ref_pts, cur_pts, valid, inside)
        if fit is None:
            return None
        indices, F, _b = fit
        if include_alignment:
            F = compose_alignment_affines(F, self.correction_at(cut), self.correction_at(0))
        if not np.isfinite(F).all() or np.linalg.det(F) <= 0 or np.linalg.cond(F) > 1e8:
            return None
        return indices, F

    def memberships(self) -> List[np.ndarray]:
        """Per zone, the read-only bool mask of the active points whose reference-frame position
        lies inside it ([] without a result). Cached until the points or the zones change."""
        coords = self.ctx.coords(active_only=True)
        if coords is None:
            self._membership_cache = None
            return [np.zeros(0, dtype=bool) for _ in self._zones]
        cache = self._membership_cache
        known = cache[1] if cache is not None and cache[0]() is coords else {}
        masks = {}  # only the current polygons: edited-away shapes are dropped
        for zone in self._zones:
            mask = masks.get(zone.polygon, known.get(zone.polygon))
            if mask is None:
                mask = points_in_polygon(zone.polygon, coords[0])
                mask.setflags(write=False)
            masks[zone.polygon] = mask
        # A weak reference: the cache must not keep a discarded result's coordinates alive.
        self._membership_cache = (weakref.ref(coords), masks)
        return [masks[zone.polygon] for zone in self._zones]

    def fits(self, frame: Optional[int] = None, *, include_alignment: bool = True):
        """Per zone, ``(local_idx, F)`` at global ``frame`` (default: the current frame) or None
        where the zone has no valid fit (also: no result, or a frame outside the tracked range)."""
        cut = self._cut(frame)
        coords = self.ctx.coords(active_only=True)
        if cut is None or coords is None or coords.shape[1] == 0:
            return [None] * len(self._zones)
        ref_pts, cur_pts = coords[0], coords[cut]
        valid = self._valid_at(cut)
        return [self.fit_zone(zone, ref_pts, cur_pts, cut, valid,
                              include_alignment=include_alignment, inside=inside)
                for zone, inside in zip(self._zones, self.memberships())]

    def outlines(self, frame: Optional[int] = None) -> List[Optional[np.ndarray]]:
        """Per zone, its polygon carried to global ``frame`` (default: the current frame) by the
        zone's pixel-space affine fit ``x' = F x + b`` -- the outline follows the material --
        as an ``(N, 2)`` array; None where the zone has no valid fit there. On the reference
        frame this is the drawn polygon."""
        cut = self._cut(frame)
        coords = self.ctx.coords(active_only=True)
        if cut is None or coords is None or coords.shape[1] == 0:
            return [None] * len(self._zones)
        ref_pts, cur_pts = coords[0], coords[cut]
        valid = self._valid_at(cut)
        out = []
        for zone, inside in zip(self._zones, self.memberships()):
            polygon = np.asarray(zone.polygon, dtype=np.float64)
            if cut == 0:
                out.append(polygon)
                continue
            fit = _fit_members(zone.polygon, ref_pts, cur_pts, valid, inside)
            out.append(None if fit is None else polygon @ fit[1].T + fit[2])
        return out

    def stretches(self, frame: Optional[int] = None, *,
                  include_alignment: bool = True) -> List[Optional[ZoneStretch]]:
        """Per zone, its :class:`ZoneStretch` at global ``frame`` (default: the current frame),
        or None where the zone has no valid fit there."""
        ids = self.ctx.point_indices()
        out = []
        for z, fit in enumerate(self.fits(frame, include_alignment=include_alignment)):
            if fit is None:
                out.append(None)
                continue
            local_idx, F = fit
            lam1, lam2, v1, v2 = principal_stretches(F)
            out.append(ZoneStretch(z, int(local_idx.size), float(lam1), float(lam2),
                                   (float(v1[0]), float(v1[1])), (float(v2[0]), float(v2[1])),
                                   np.array(F), ids[local_idx]))
        return out

    def series(self, *, include_alignment: bool = True) -> Optional[StretchSeries]:
        """λ1/λ2 of every zone over all tracked frames, or None without active tracked points."""
        ctx = self.ctx
        coords = ctx.coords(active_only=True)
        if coords is None or coords.shape[1] == 0:
            return None
        n = ctx.frame_count
        lam1 = np.full((len(self._zones), n), np.nan)
        lam2 = np.full((len(self._zones), n), np.nan)
        status = ctx.track_status(active_only=True)
        for z, (zone, inside) in enumerate(zip(self._zones, self.memberships())):
            for t in range(n):
                valid = None if status is None else (status[t] == 1)
                fit = self.fit_zone(zone, coords[0], coords[t], t, valid,
                                    include_alignment=include_alignment, inside=inside)
                if fit is not None:
                    lam1[z, t], lam2[z, t], _v1, _v2 = principal_stretches(fit[1])
        frames = np.array([ctx.cut_to_global(t) for t in range(n)], dtype=np.int64)
        return StretchSeries(frames, lam1, lam2)

    def ransac_preview(self, zone: int, *, frame: Optional[int] = None, sample_size: int = 6,
                       reproj: float = 3.0, max_iters: int = 2000, confidence: float = 0.99):
        """``(local_idx, inliers)`` that :meth:`apply_ransac` would judge with the same arguments
        (``local_idx`` indexes the active points; ``~inliers`` are the outliers), or None when the
        zone has no valid fit at that frame (or there is no tracking result)."""
        z = self._zone_index(zone)
        params = ransac_parameters(sample_size, reproj, max_iters, confidence)
        cut = self._ransac_cut(frame)
        coords = self.ctx.coords(active_only=True)
        if cut is None or coords is None or coords.shape[1] == 0:
            return None
        fit = fit_zone_affine(self._zones[z].polygon, coords[0], coords[cut], valid=self._valid_at(cut),
                              inside=self.memberships()[z], **params)
        if fit is None or fit[1] is None:
            return None
        local_idx, _M, inliers = fit
        return local_idx, inliers

    def ransac_outliers(self, zones=None, *, frame: Optional[int] = None, sample_size: int = 6,
                        reproj: float = 3.0, max_iters: int = 2000, confidence: float = 0.99):
        """``(previews, outliers)`` that :meth:`apply_ransac_zones` would judge with the same
        arguments: every listed zone (None = all) is fit against the **same** active points, so
        overlapping zones don't influence each other. ``previews`` maps each zone with a valid fit
        to ``(local_idx, inliers)``; ``outliers`` is the sorted, unique array of active-point
        indices that are an outlier of at least one of them."""
        params = ransac_parameters(sample_size, reproj, max_iters, confidence)
        previews = {}
        for z in self._zone_list(zones):
            preview = self.ransac_preview(z, frame=frame, **params)
            if preview is not None:
                previews[z] = preview
        parts = [local_idx[~inliers] for local_idx, inliers in previews.values()]
        outliers = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
        return previews, outliers

    @staticmethod
    def analysis_label(include_alignment: bool = True) -> str:
        """How the reported stretches relate to the images (for titles and export dialogs)."""
        return ("Alignment scale/shear included; axes in restored, rotation-aligned coordinates."
                if include_alignment else "Residual deformation in aligned image coordinates.")

    # ---- commands -----------------------------------------------------------------------------
    @command
    def add_zone(self, polygon, color: Optional[str] = None, index: Optional[int] = None) -> int:
        """Add a zone: a polygon ``[(x, y), ...]`` of at least 3 vertices in image coordinates
        (drawn on the reference frame). ``color`` is ``'#rrggbb'`` (default: the first palette
        color no zone uses). ``index`` inserts the zone at that position (later zones move down
        one index; default: append). Returns the new zone's index."""
        if not self.ctx.has_sequence:
            raise SessionError("Load an image sequence before adding zones.")
        position = len(self._zones) if index is None else require_int(index, "index")
        if not 0 <= position <= len(self._zones):
            raise IndexError(f"index must lie in 0..{len(self._zones)}, got {position}")
        if color is None:
            color = next_zone_color(zone.color for zone in self._zones)
        zone = Zone(_polygon(polygon), color)
        with self._change(self.ZONES):
            if not self._zones:
                self._reference_owner = self.ctx.reference_index
            self._zones.insert(position, zone)
        return position

    @command
    def add_all_points_zone(self, color: Optional[str] = None) -> int:
        """Add one zone enclosing every active tracked point (the convex hull of their
        reference-frame positions). Returns its index."""
        coords = self.ctx.coords(active_only=True)
        if coords is None or coords.shape[1] < MIN_ZONE_POINTS:
            raise SessionError("Need at least 3 tracked points to make an all-points zone.")
        hull = cv2.convexHull(coords[0].astype(np.float32)).reshape(-1, 2)
        if len(hull) < MIN_ZONE_POINTS:  # collinear points -> degenerate hull
            raise SessionError("Tracked points are collinear — can't form an all-points zone.")
        return self.add_zone([(float(x), float(y)) for x, y in hull], color)

    @command
    def remove_zone(self, index: int) -> None:
        """Remove the zone at ``index`` (later zones move up one index)."""
        z = self._zone_index(index)
        with self._change(self.ZONES):
            del self._zones[z]
            if not self._zones:
                self._reference_owner = None

    @command
    def remove_zones(self, indices) -> None:
        """Remove several zones at once, e.g. ``remove_zones([0, 2])`` (the remaining zones keep
        their order and are renumbered)."""
        if indices is None:
            raise ValueError("indices is a sequence of zone indices (clear_zones() removes all)")
        doomed = sorted(self._zone_list(indices), reverse=True)
        if not doomed:
            return
        with self._change(self.ZONES):
            for z in doomed:
                del self._zones[z]
            if not self._zones:
                self._reference_owner = None

    @command
    def set_zone_polygon(self, index: int, polygon) -> None:
        """Replace a zone's polygon (``[(x, y), ...]``, at least 3 vertices, image coordinates
        on the reference frame): move it, or move, add or remove vertices. Keeps its color."""
        z = self._zone_index(index)
        zone = Zone(_polygon(polygon), self._zones[z].color)
        if zone != self._zones[z]:
            with self._change(self.ZONES):
                self._zones[z] = zone

    @command
    def clear_zones(self) -> None:
        """Remove every zone."""
        if self._zones:
            with self._change(self.ZONES):
                self._zones.clear()
                self._reference_owner = None

    @command(record=False)
    def set_zone_color(self, index: int, color: str) -> None:
        """Recolor a zone (``'#rrggbb'``). Cosmetic: not recorded in macros."""
        z = self._zone_index(index)
        color = _color(color)
        if self._zones[z].color != color:
            with self._change(self.ZONES):
                self._zones[z] = Zone(self._zones[z].polygon, color)

    @command
    def apply_ransac(self, zone: int, *, frame: Optional[int] = None, sample_size: int = 6,
                     reproj: float = 3.0, max_iters: int = 2000, confidence: float = 0.99) -> int:
        """Drop a zone's points that do not follow its affine motion; returns how many.

        RANSAC fits the zone's active points valid at global ``frame`` (default: the last tracked
        frame) against the reference frame with ``sample_size`` points per hypothesis; points
        farther than ``reproj`` px from the consensus model are removed from the active set
        (undoable in the main window's Cleanup). Raises :class:`SessionError` if the zone has no
        valid fit at that frame."""
        z = self._zone_index(zone)
        if not self.ctx.has_result:
            raise SessionError("No tracking result. Run tracking first.")
        revision = self.ctx.revision
        preview = self.ransac_preview(z, frame=frame, sample_size=sample_size, reproj=reproj,
                                      max_iters=max_iters, confidence=confidence)
        if preview is None:
            raise SessionError(f"Zone {z + 1} has no valid RANSAC fit at that frame "
                               f"(fewer than {MIN_ZONE_POINTS} valid points or no consensus).")
        local_idx, inliers = preview
        dropped = int((~inliers).sum())
        if dropped:
            keep = np.ones(self.ctx.n_active, dtype=bool)
            keep[local_idx[~inliers]] = False
            self.ctx.apply_keep_mask(keep, revision=revision)
            self.ctx.status(f"Zone {z + 1}: dropped {dropped} outlier(s). Undo in the Cleanup dialog.")
        return dropped

    @command
    def apply_ransac_zones(self, zones=None, *, frame: Optional[int] = None, sample_size: int = 6,
                           reproj: float = 3.0, max_iters: int = 2000, confidence: float = 0.99) -> int:
        """RANSAC-clean several zones at once (``zones``: indices, None = all); returns how many
        points were removed.

        Unlike calling :meth:`apply_ransac` per zone, every zone is judged against the same
        active points (:meth:`ransac_outliers`) and the union of their outliers is removed in one
        step (undoable in the main window's Cleanup), so overlapping zones give the same result
        in any order. Zones without a valid fit are skipped; raises :class:`SessionError` if
        none has one."""
        if not self.ctx.has_result:
            raise SessionError("No tracking result. Run tracking first.")
        revision = self.ctx.revision
        previews, outliers = self.ransac_outliers(
            zones, frame=frame, sample_size=sample_size, reproj=reproj, max_iters=max_iters,
            confidence=confidence)
        if not previews:
            raise SessionError(f"No zone has a valid RANSAC fit at that frame (fewer than "
                               f"{MIN_ZONE_POINTS} valid points or no consensus).")
        if outliers.size:
            keep = np.ones(self.ctx.n_active, dtype=bool)
            keep[outliers] = False
            self.ctx.apply_keep_mask(keep, revision=revision)
            self.ctx.status(f"{len(previews)} zones: dropped {outliers.size} outlier(s). "
                            "Undo in the Cleanup dialog.")
        return int(outliers.size)

    @command
    def export_csv(self, path, *, include_alignment: bool = True) -> str:
        """Write every zone's stretches for every tracked frame as CSV; returns the path.

        Columns: ``zone`` (1-based), ``frame_global``, ``n_points``, ``lambda1``, ``lambda2``,
        ``v1x``, ``v1y``, ``v2x``, ``v2y``, ``quality_flag`` (the analysis's quality flag as it is
        at export time, the same on every row: 0 none, 1 green, 2 yellow, 3 red). Frames where a
        zone has no valid fit are omitted."""
        ctx = self.ctx
        coords = ctx.coords(active_only=True)
        if coords is None:
            raise SessionError("No tracking result. Run tracking first.")
        if not self._zones:
            raise SessionError("There are no zones to export. Add a zone first.")
        path = os.fspath(path)
        ref_pts = coords[0]
        ref_global = ctx.reference_index
        status = ctx.track_status(active_only=True)
        quality = QUALITY_FLAG_CODES[self._quality_flag()]
        with atomic_open(path, newline="") as f:
            w = csv.writer(f)
            w.writerow(["zone", "frame_global", "n_points",
                        "lambda1", "lambda2", "v1x", "v1y", "v2x", "v2y", "quality_flag"])
            members = self.memberships()
            for cut in range(ctx.frame_count):
                cur_pts = coords[cut]
                valid = None if status is None else (status[cut] == 1)
                for z, zone in enumerate(self._zones):
                    fit = self.fit_zone(zone, ref_pts, cur_pts, cut, valid,
                                        include_alignment=include_alignment, inside=members[z])
                    if fit is None:
                        continue
                    local_idx, F = fit
                    lam1, lam2, v1, v2 = principal_stretches(F)
                    w.writerow([z + 1, ref_global + cut, local_idx.size,
                                f"{lam1:.6f}", f"{lam2:.6f}",
                                f"{v1[0]:.6f}", f"{v1[1]:.6f}",
                                f"{v2[0]:.6f}", f"{v2[1]:.6f}", quality])
        ctx.status(f"Exported zone stretches to {path}")
        return path

    # ---- projects -------------------------------------------------------------------------------
    def project_state(self) -> Optional[dict]:
        """The zones (polygons, colors) and the reference frame they were drawn on; None
        without zones."""
        if not self._zones:
            return None
        return {
            "version": self.STATE_VERSION,
            "reference": self._reference_owner,
            "zones": [{"polygon": [[x, y] for x, y in zone.polygon], "color": zone.color}
                      for zone in self._zones],
        }

    def restore_project_state(self, state) -> None:
        """Restore the zones saved with the project (they must belong to its reference frame)."""
        if not isinstance(state, dict) or state.get("version") != self.STATE_VERSION:
            raise ValueError("The saved zones have an unknown format.")
        reference = require_int(state.get("reference"), "reference")
        if reference != self.ctx.reference_index:
            raise SessionError(f"The saved zones were drawn on reference frame {reference}, but the "
                               f"reference frame is {self.ctx.reference_index}.")
        entries = state.get("zones")
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise ValueError("The saved zones are invalid.")
        zones = [Zone(e.get("polygon"), e.get("color")) for e in entries]  # validates both
        with self._change(self.ZONES):
            self._zones = zones
            self._reference_owner = reference if zones else None

    # ---- host changes ---------------------------------------------------------------------------
    def on_session_changed(self, kinds) -> None:
        if not self._zones:
            return
        moved = Change.RANGE in kinds and self.ctx.reference_index != self._reference_owner
        if Change.SEQUENCE in kinds or moved:
            # Zones belong to the old images / were drawn on the old reference frame.
            with self._change(self.ZONES):
                self._zones.clear()
                self._reference_owner = None

    # ---- helpers ----------------------------------------------------------------------------------
    def _quality_flag(self) -> Optional[str]:
        """The quality flag of the active analysis (``"green"``, ``"yellow"``, ``"red"``), or
        None when it has none."""
        session = self.ctx.session
        index = session.active_analysis
        return None if index is None else session.analyses[index].flag

    def _zone_index(self, index) -> int:
        index = require_int(index, "zone index")
        if not 0 <= index < len(self._zones):
            raise IndexError(f"No zone {index}; zone indices are 0..{len(self._zones) - 1}"
                             if self._zones else f"No zone {index}; there are no zones")
        return index

    def _zone_list(self, zones) -> List[int]:
        """Validated, de-duplicated zone indices (None = every zone), in the given order."""
        if zones is None:
            return list(range(len(self._zones)))
        if isinstance(zones, (str, bytes)):
            raise ValueError("zones is a sequence of zone indices")
        try:
            items = list(zones)
        except TypeError:
            raise ValueError("zones is a sequence of zone indices") from None
        return list(dict.fromkeys(self._zone_index(z) for z in items))

    def _cut(self, frame) -> Optional[int]:
        """Cut index of global ``frame`` (None = current frame); None outside the result."""
        ctx = self.ctx
        if not ctx.has_result:
            return None
        if frame is None:
            return ctx.current_cut
        frame = require_int(frame, "frame")
        if not ctx.reference_index <= frame <= ctx.last_index:
            return None
        return frame - ctx.reference_index

    def _ransac_cut(self, frame) -> Optional[int]:
        """Cut index for RANSAC: global ``frame`` (default: the last tracked frame), validated."""
        ctx = self.ctx
        if not ctx.has_result:
            return None
        if frame is None:
            return ctx.frame_count - 1
        frame = require_int(frame, "frame")
        if not ctx.reference_index <= frame <= ctx.last_index:
            raise ValueError(f"frame must lie in the tracked range {ctx.reference_index}..{ctx.last_index}, "
                             f"got {frame}")
        return frame - ctx.reference_index

    def _valid_at(self, cut):
        """Per-active-point bool mask: True where the track is valid at frame ``cut``."""
        status = self.ctx.track_status(active_only=True)
        if status is None or cut is None:
            return None
        return status[cut] == 1
