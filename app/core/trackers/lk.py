"""Pyramidal Lucas-Kanade sparse optical flow (cv2.calcOpticalFlowPyrLK), the default algorithm."""
import cv2
import numpy as np

from app.core.trackers.base import Param, TrackingAlgorithm, register

# Flat LK parameters (assembled into cv2 kwargs by _cv_lk_kwargs).
DEFAULT_LK = dict(
    win_size=21,
    max_level=3,
    max_iter=30,
    epsilon=0.01,
    flags=0,
    min_eig_threshold=1e-4,
)


def _cv_lk_kwargs(p: dict) -> dict:
    required = set(DEFAULT_LK)
    missing = sorted(required - set(p))
    if missing:
        raise ValueError(f"Missing LK parameter(s): {', '.join(missing)}")
    try:
        win_size = int(p["win_size"])
        max_level = int(p["max_level"])
        max_iter = int(p["max_iter"])
        epsilon = float(p["epsilon"])
        flags = int(p["flags"])
        min_eig = float(p["min_eig_threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError("LK parameters must be numeric") from exc
    if win_size < 3 or max_level < 0 or max_iter < 1 or epsilon <= 0 or min_eig < 0:
        raise ValueError("LK parameters are outside their valid ranges")
    if flags not in (0, cv2.OPTFLOW_LK_GET_MIN_EIGENVALS):
        raise ValueError("LK flags must select standard error (0) or minimum-eigenvalue error (8)")
    if not np.isfinite(epsilon) or not np.isfinite(min_eig):
        raise ValueError("LK parameters must be finite")
    return dict(
        winSize=(win_size, win_size),
        maxLevel=max_level,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            max_iter,
            epsilon,
        ),
        flags=flags,
        minEigThreshold=min_eig,
    )


class LucasKanade(TrackingAlgorithm):
    id = "lk"
    label = "Pyramidal Lucas-Kanade"
    description = "Sparse optical flow on an image pyramid (OpenCV calcOpticalFlowPyrLK)."
    params = (
        Param("win_size", DEFAULT_LK["win_size"], "winSize (square)", 3, 201, step=2),
        Param("max_level", DEFAULT_LK["max_level"], "maxLevel", 0, 10),
        Param("max_iter", DEFAULT_LK["max_iter"], "criteria max iter", 1, 1000),
        Param("epsilon", DEFAULT_LK["epsilon"], "criteria epsilon", 0.0001, 10.0, step=0.001, decimals=4),
        # OpenCV defines bit 4 as USE_INITIAL_FLOW, which this app intentionally cannot select
        # because it does not supply a separate initial next-point estimate. Bit 8 switches the
        # error output to minimum eigenvalues; all other values are meaningless here or unsafe.
        Param("flags", DEFAULT_LK["flags"], "error measure",
              choices=(("Standard LK error", 0), ("Minimum eigenvalue", cv2.OPTFLOW_LK_GET_MIN_EIGENVALS))),
        Param("min_eig_threshold", DEFAULT_LK["min_eig_threshold"], "minEigThreshold", 0.0, 1.0,
              step=0.0001, decimals=6),
    )

    @property
    def settings_section(self) -> str:
        return "lk"  # predates the registry; keeps users' saved defaults

    def error_kind(self, params: dict) -> str:
        if int(params.get("flags", 0)) & cv2.OPTFLOW_LK_GET_MIN_EIGENVALS:
            return "min_eigenvalue"
        return "photometric"

    def window_size(self, params: dict) -> int:
        return int(params["win_size"])

    def start_pass(self, params: dict):
        lk_kwargs = _cv_lk_kwargs(params)

        def step(prev_gray, cur_gray, prev_pts, alive):
            return cv2.calcOpticalFlowPyrLK(
                prev_gray, cur_gray, prev_pts.reshape(-1, 1, 2), None, **lk_kwargs
            )

        return step


register(LucasKanade())
