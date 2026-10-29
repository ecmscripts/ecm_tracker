"""Stable Qt-free SDK helpers. Import these instead of implementation modules.

fit_affine: (N,2) reference/current arrays -> (eligible indices, F, translation) or None.
Rejects fewer than three finite points or geometry condition >= 1e4.
principal_stretches: B=F F.T, descending stretches, current-image unit axes; axes NaN
for equal stretches. Rejects det(F)<=0 or condition(F)>1e8.
compute_series: (frames,points,2), milliseconds, optional 0/1 status -> aligned
engineering strains lambda-1. Invalid rows/undefined axes are NaN, not zero.
ransac_affine: deterministic; returned inliers satisfy the returned model's threshold.
ransac_parameters: the validated keyword arguments of ransac_affine (use it in every engine
command that takes RANSAC parameters, so all plugins accept exactly the same values).
ROI: plugin-owned polygon helper. Never mutates the host ROI.
atomic_open/atomic_save_npy: atomic replacement of ONE file, not a multi-file transaction.
compose_alignment_affines(F,current,reference): current @ F @ inv(reference), using
the 2x2 restoration maps from ctx.alignment_affine(global_index).
"""
from app.core.affine import (
    fit_affine, principal_stretches, principal_directions_defined, ransac_affine,
)
from app.core.kinematics import (
    MIN_FIT_POINTS, KinematicsSeries, compute_series, eps_2_incompressible,
    fit_deformation_gradient, principal_decomposition_B,
)
from app.core.roi import ROI
from app.core.atomic_io import atomic_open, atomic_save_npy
from app.core.pair_transform import compose_alignment_affines
from app.plugins.base import require_float, require_int


def ransac_parameters(sample_size=6, reproj=3.0, max_iters=2000, confidence=0.99) -> dict:
    """Validated ``ransac_affine`` keyword arguments: ``sample_size`` >= 3 points per hypothesis
    (int), finite ``reproj`` >= 0 px, ``max_iters`` >= 1 (int), 0 < ``confidence`` < 1.
    Raises ``ValueError`` naming the offending argument."""
    sample_size = require_int(sample_size, "sample_size")
    max_iters = require_int(max_iters, "max_iters")
    reproj = require_float(reproj, "reproj")
    confidence = require_float(confidence, "confidence")
    if sample_size < MIN_FIT_POINTS:
        raise ValueError(f"sample_size must be at least {MIN_FIT_POINTS}, got {sample_size}")
    if reproj < 0:
        raise ValueError(f"reproj must be >= 0 px, got {reproj!r}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be at least 1, got {max_iters}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}")
    return dict(sample_size=sample_size, reproj=reproj, max_iters=max_iters, confidence=confidence)
