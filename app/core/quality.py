"""Per-frame and per-point quality summaries of a tracking result (Qt-free).

These feed the visual side of the app: the timeline's quality lanes, point coloring on the
canvas and the Cleanup dialog's suggested thresholds. All per-frame arrays are cut-indexed
(row 0 = the reference frame), like :class:`~app.core.result.TrackerResult`.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.core.result import TrackerResult

#: Robust z-score above which :func:`robust_cutoff` calls a value an outlier.
OUTLIER_Z = 3.0
# Scales the median absolute deviation to the standard deviation of normally distributed data.
_MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class FrameQuality:
    """Per cut frame: how many active points are valid, and their median FB error."""

    n_active: int
    n_valid: np.ndarray  # (N,) int, active points forward-valid at each frame
    fb_median: np.ndarray  # (N,) float, median forward-backward distance (NaN: no information)
    # (N,) int, how many of n_valid were found again after being lost (None: not counted)
    n_recovered: Optional[np.ndarray] = None

    @property
    def valid_fraction(self) -> np.ndarray:
        if self.n_active == 0:
            return np.zeros(len(self.n_valid))
        return self.n_valid / self.n_active


def frame_quality(result: TrackerResult, active: Optional[np.ndarray]) -> FrameQuality:
    """Summarize ``result`` frame by frame over the ``active`` points (all points if None).

    The forward-backward distance of a frame compares where the forward and the backward pass
    put each point there. The last frame seeds the backward pass, so its distance is zero by
    construction and carries no information: it is reported as NaN, like frames where no active
    point is valid in both passes.
    """
    if active is None:
        active = np.ones(result.n_points, dtype=bool)
    active = np.asarray(active, dtype=bool)
    fw = result.status_fw.astype(bool) & active
    n_valid = fw.sum(axis=1)
    both = fw & result.status_bw.astype(bool)
    both[-1] = False
    distance = np.linalg.norm(result.coords_fw - result.coords_bw, axis=2)
    distance = np.where(both, distance, np.nan)
    fb_median = np.full(result.n_frames, np.nan)
    rows = both.any(axis=1)
    if rows.any():
        fb_median[rows] = np.nanmedian(distance[rows], axis=1)
    n_recovered = (result.recovered_fw & active).sum(axis=1)
    return FrameQuality(n_active=int(active.sum()), n_valid=n_valid, fb_median=fb_median,
                        n_recovered=n_recovered)


def displacement(result: TrackerResult, cut: int) -> np.ndarray:
    """``(P,)`` distance of every point at cut frame ``cut`` from its reference position."""
    return np.linalg.norm(result.coords_fw[cut] - result.coords_fw[0], axis=1)


def max_displacement(result: TrackerResult) -> np.ndarray:
    """``(P,)`` largest distance from the reference position over the frames a point is valid.

    Positions are frozen once a point fails, so the frames after a failure add nothing new."""
    distance = np.linalg.norm(result.coords_fw - result.coords_fw[0], axis=2)
    distance = np.where(result.status_fw.astype(bool), distance, 0.0)
    return distance.max(axis=0)


def color_scale(values: np.ndarray, percentile: float = 95.0) -> float:
    """A robust upper bound for coloring ``values``: their ``percentile`` over the finite values.

    Using a high percentile instead of the maximum keeps one runaway point from washing every
    other point out to the bottom of the scale. Always positive (1.0 when nothing is finite)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    scale = float(np.percentile(finite, percentile))
    if scale <= 0:
        scale = float(finite.max())
    return scale if scale > 0 else 1.0


def robust_cutoff(values: np.ndarray, z: float = OUTLIER_Z) -> Optional[float]:
    """Outlier threshold ``median + z * sigma`` of the finite ``values``, or None if there are none.

    ``sigma`` is the median absolute deviation scaled to a normal standard deviation, so a few
    wild values cannot inflate it. When more than half of the values are identical the deviation
    is zero; the ordinary standard deviation is used then, and the median itself when every
    finite value is the same (so nothing finite is called an outlier)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    median = float(np.median(finite))
    sigma = _MAD_TO_SIGMA * float(np.median(np.abs(finite - median)))
    if sigma == 0:
        sigma = float(finite.std())
    return median + z * sigma
