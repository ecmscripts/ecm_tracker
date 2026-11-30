from dataclasses import dataclass, field
from types import MappingProxyType
from copy import deepcopy

import numpy as np

from app.core.trackers.base import LOSS_REASONS, LOST, NO_SEED, TRACKED


@dataclass(frozen=True)
class TrackerResult:
    """Immutable raw tracking output. Never mutated after creation — cleanup operates on a
    separate active mask held by ProjectState.

    All per-frame arrays are indexed by *cut* index (0 = reference frame, n_frames-1 = last),
    so coords_fw[t] and coords_bw[t] describe the same frame and can be compared directly.
    """

    reference_index: int
    last_index: int

    coords_fw: np.ndarray  # (N, P, 2) float32
    status_fw: np.ndarray  # (N, P) uint8
    err_fw: np.ndarray  # (N, P) float32

    coords_bw: np.ndarray  # (N, P, 2) float32
    status_bw: np.ndarray  # (N, P) uint8
    err_bw: np.ndarray  # (N, P) float32

    fb_mean_error: np.ndarray  # (P,) float32
    fb_max_error: np.ndarray  # (P,) float32

    # Local window size (px) of the producing algorithm (LK's win_size; 0 = none), so overlays can
    # show the actual search window even if the user later edits the Tracker params.
    win_size: int = 0
    error_kind: str = "photometric"
    tracking_params: dict = field(default_factory=dict)
    # Id of the producing app.core.trackers algorithm; results predating the registry are LK.
    tracking_method: str = "lk"

    # (N, P) bool: entries that were found again after the point's own track had ended (see
    # app.core.recovery). They are valid (status 1) like any tracked entry; with them a point's
    # validity is not cumulative: it can be invalid on some frames and valid again later.
    # None (a result tracked without recovery, or an older file) reads as "none".
    recovered_fw: np.ndarray = None
    recovered_bw: np.ndarray = None
    # (P,) uint8: why each point's own track ended in that pass, a trackers.LOSS_REASONS code
    # (0 = it never did). None (an older file) is derived from the statuses, without a reason.
    loss_reason_fw: np.ndarray = None
    loss_reason_bw: np.ndarray = None
    # (P,) float32: the match score (e.g. the ZNCC) that was not good enough; NaN = none.
    loss_score_fw: np.ndarray = None
    loss_score_bw: np.ndarray = None
    # (N, P, 2, 2) float32 or None: each point's local deformation gradient from the reference
    # frame, where the run recorded it (tracking.track(record_shapes=True)); NaN = unknown.
    # Only kept in memory: it is not written to tracker or project files.
    shape_fw: np.ndarray = None

    def __post_init__(self) -> None:
        """Validate all aligned-array invariants and enforce the immutability contract."""
        # Own every buffer: merely marking a caller-owned array read-only would still allow its
        # original owner to mutate the supposedly immutable result through another reference.
        dtypes = {
            "coords_fw": np.float32,
            "status_fw": np.uint8,
            "err_fw": np.float32,
            "coords_bw": np.float32,
            "status_bw": np.uint8,
            "err_bw": np.float32,
            "fb_mean_error": np.float32,
            "fb_max_error": np.float32,
        }
        raw_arrays = {name: np.asarray(getattr(self, name)) for name in dtypes}
        coords = raw_arrays["coords_fw"]
        if coords.ndim != 3 or coords.shape[2] != 2:
            raise ValueError("coords_fw must have shape (frames, points, 2)")
        n, p = coords.shape[:2]
        if n == 0 or p == 0:
            raise ValueError("TrackerResult must contain at least one frame and one point")
        expected = {
            "coords_fw": (n, p, 2),
            "status_fw": (n, p),
            "err_fw": (n, p),
            "coords_bw": (n, p, 2),
            "status_bw": (n, p),
            "err_bw": (n, p),
            "fb_mean_error": (p,),
            "fb_max_error": (p,),
        }
        for name, shape in expected.items():
            if raw_arrays[name].shape != shape:
                raise ValueError(f"{name} has shape {raw_arrays[name].shape}; expected {shape}")
        if self.reference_index < 0 or self.last_index < self.reference_index:
            raise ValueError("TrackerResult contains an invalid frame range")
        if n != self.last_index - self.reference_index + 1:
            raise ValueError("TrackerResult frame axis does not match its reference/last range")
        for name in ("reference_index", "last_index", "win_size"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.error_kind not in {"photometric", "min_eigenvalue", "unknown"}:
            raise ValueError("Unknown LK error kind")
        # Deliberately not checked against the registry: a saved result stays loadable after the
        # algorithm that produced it is gone.
        if not isinstance(self.tracking_method, str) or not self.tracking_method:
            raise ValueError("tracking_method must be a non-empty algorithm id")
        object.__setattr__(self, "tracking_params", MappingProxyType(deepcopy(dict(self.tracking_params))))
        if self.win_size < 0:
            raise ValueError("TrackerResult win_size cannot be negative")
        for name in ("coords_fw", "coords_bw"):
            if not np.isfinite(raw_arrays[name]).all():
                raise ValueError(f"{name} must contain only finite coordinates")
        for name in ("status_fw", "status_bw"):
            if not np.isin(raw_arrays[name], (0, 1)).all():
                raise ValueError(f"{name} must contain only 0/1")
        for name in ("err_fw", "err_bw", "fb_mean_error", "fb_max_error"):
            if np.isnan(raw_arrays[name].astype(np.float64, copy=False)).any() or (raw_arrays[name] < 0).any():
                raise ValueError(f"{name} cannot contain NaN or negative values")
        self._own_diagnostics(n, p, raw_arrays)

        arrays = {
            name: np.array(raw_arrays[name], dtype=dtype, copy=True)
            for name, dtype in dtypes.items()
        }

        for name in (
            "coords_fw",
            "status_fw",
            "err_fw",
            "coords_bw",
            "status_bw",
            "err_bw",
            "fb_mean_error",
            "fb_max_error",
        ):
            value = arrays[name]
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def _own_diagnostics(self, n: int, p: int, raw_arrays: dict) -> None:
        """Validate, complete and own the optional arrays (recovered entries, loss reasons)."""
        def owned(name, array, dtype):
            array = np.array(array, dtype=dtype, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
            return array

        chains = {}
        for suffix in ("fw", "bw"):
            status = raw_arrays[f"status_{suffix}"].astype(bool)
            recovered = getattr(self, f"recovered_{suffix}")
            if recovered is None:
                recovered = np.zeros((n, p), dtype=bool)
            else:
                recovered = np.asarray(recovered)
                if recovered.shape != (n, p):
                    raise ValueError(f"recovered_{suffix} has shape {recovered.shape}; expected {(n, p)}")
                if recovered.dtype != np.bool_ and not np.isin(recovered, (0, 1)).all():
                    raise ValueError(f"recovered_{suffix} must be boolean")
                recovered = recovered.astype(bool)
                if (recovered & ~status).any():
                    raise ValueError(f"recovered_{suffix} marks entries that are not valid")
            owned(f"recovered_{suffix}", recovered, bool)
            chains[suffix] = status & ~recovered  # what the point's own track covers

        # A point's own track runs from the pass's first frame: the reference frame forward,
        # the last frame backward.
        seeds = {"fw": chains["fw"][0], "bw": chains["bw"][-1]}
        for suffix in ("fw", "bw"):
            reason = getattr(self, f"loss_reason_{suffix}")
            if reason is None:
                reason = np.where(chains[suffix].all(axis=0), TRACKED,
                                  np.where(seeds[suffix], LOST, NO_SEED))
            else:
                reason = np.asarray(reason)
                if reason.shape != (p,):
                    raise ValueError(f"loss_reason_{suffix} has shape {reason.shape}; expected {(p,)}")
                if not np.isin(reason, list(LOSS_REASONS)).all():
                    raise ValueError(f"loss_reason_{suffix} contains unknown reason codes")
            owned(f"loss_reason_{suffix}", reason, np.uint8)
            score = getattr(self, f"loss_score_{suffix}")
            if score is None:
                score = np.full(p, np.nan, dtype=np.float32)
            else:
                score = np.asarray(score)
                if score.shape != (p,):
                    raise ValueError(f"loss_score_{suffix} has shape {score.shape}; expected {(p,)}")
            owned(f"loss_score_{suffix}", score, np.float32)

        if self.shape_fw is not None:
            shapes = np.asarray(self.shape_fw)
            if shapes.shape != (n, p, 2, 2):
                raise ValueError(f"shape_fw has shape {shapes.shape}; expected {(n, p, 2, 2)}")
            owned("shape_fw", shapes, np.float32)

    @property
    def n_frames(self) -> int:
        return self.coords_fw.shape[0]

    @property
    def has_recovered(self) -> bool:
        """Whether any entry of either pass was found again after its point was lost."""
        return bool(self.recovered_fw.any() or self.recovered_bw.any())

    def lost_at(self, backward: bool = False) -> np.ndarray:
        """``(P,)`` cut index of the first frame each point's own track does not cover in the
        forward pass (``backward``: the last such frame, the first the backward pass misses on
        its way from the last frame to the reference); -1 where the track is complete."""
        if backward:
            chain = (self.status_bw.astype(bool) & ~self.recovered_bw)[::-1]
        else:
            chain = self.status_fw.astype(bool) & ~self.recovered_fw
        missing = ~chain
        first = np.where(missing.any(axis=0), missing.argmax(axis=0), -1)
        if backward:
            first = np.where(first >= 0, self.n_frames - 1 - first, -1)
        return first

    @property
    def n_points(self) -> int:
        return self.coords_fw.shape[1]
