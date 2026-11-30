"""Hot-swappable point-tracking algorithms (see :mod:`app.core.trackers.base`).

``get(method)`` returns a registered :class:`TrackingAlgorithm`; :func:`register` adds one,
which makes it selectable in the Tracker dialog and via ``session.set_tracking_method(id)``.
Built in: pyramidal Lucas-Kanade (``"lk"``, the default), its affine-window variant
(``"lk_affine"``) and subset-based digital image correlation (``"dic"``).
"""
from app.core.trackers.base import (
    AUTO,
    DEFAULT_METHOD,
    ERROR_KINDS,
    FIXED,
    INCREMENTAL,
    LEFT_IMAGE,
    LOSS_REASONS,
    LOST,
    LOW_SCORE,
    NO_SEED,
    NOT_CONVERGED,
    TRACKED,
    WEAK_TEXTURE,
    Matcher,
    Param,
    Step,
    TrackingAlgorithm,
    available,
    get,
    is_registered,
    recover_param,
    register,
    unregister,
)
from app.core.trackers import lk  # noqa: F401  (registers the built-in default first)
from app.core.trackers import lk_affine  # noqa: F401
from app.core.trackers import dic  # noqa: F401

__all__ = [
    "AUTO",
    "DEFAULT_METHOD",
    "ERROR_KINDS",
    "FIXED",
    "INCREMENTAL",
    "LEFT_IMAGE",
    "LOSS_REASONS",
    "LOST",
    "LOW_SCORE",
    "NO_SEED",
    "NOT_CONVERGED",
    "TRACKED",
    "WEAK_TEXTURE",
    "Matcher",
    "Param",
    "Step",
    "TrackingAlgorithm",
    "available",
    "get",
    "is_registered",
    "recover_param",
    "register",
    "unregister",
]
