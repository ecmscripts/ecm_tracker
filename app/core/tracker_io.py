"""Save/load a complete tracker session to a single self-contained ``.npz`` file.

A saved tracker bundles the reference seed points and (if tracking has been run) the full
``TrackerResult`` arrays plus the active cleanup mask, so a session can be reloaded and
overlaid back onto the same image sequence. Numeric arrays go into the ``.npz`` directly;
all scalar/structured metadata (indices, ROI corners, parameter dicts) is JSON-encoded
into a single ``meta`` entry stored as a unicode array — so loading never needs
``allow_pickle``.

Kept Qt-free and free of ``app.models`` (dependency rule gui -> models -> core): callers
pass and receive plain primitives, exactly like :mod:`app.core.export`. Reconstructing a
``TrackerResult`` from the returned arrays is the GUI layer's job.
"""
import json
import os
from zipfile import BadZipFile

import numpy as np

from app.core.atomic_io import atomic_open
from app.core.normalization import UNKNOWN as UNKNOWN_NORMALIZATION
from app.core.normalization import Normalization
from app.core.trackers.base import DEFAULT_METHOD, LOSS_REASONS, LOST

FORMAT = "ecmtracker-trackers"
VERSION = 3
# Written instead of VERSION for a result with recovered entries (see app.core.recovery): its
# statuses are not cumulative, which a reader that only knows version 3 must not accept as if
# they were. Every other file stays version 3, readable by builds that predate recovery.
RECOVERY_VERSION = 4
SUPPORTED_VERSIONS = {1, 2, VERSION, RECOVERY_VERSION}

# The eight TrackerResult arrays, with their on-disk dtypes (mirrors tracker_result.py).
RESULT_ARRAY_DTYPES = {
    "coords_fw": np.float32,
    "status_fw": np.uint8,
    "err_fw": np.float32,
    "coords_bw": np.float32,
    "status_bw": np.uint8,
    "err_bw": np.float32,
    "fb_mean_error": np.float32,
    "fb_max_error": np.float32,
}
# Optional TrackerResult arrays, absent in files that predate them: the entries found again
# after a point was lost, and why each point's own track ended (reason code, failing score).
OPTIONAL_RESULT_ARRAYS = {
    "recovered_fw": np.bool_,
    "recovered_bw": np.bool_,
    "loss_reason_fw": np.uint8,
    "loss_reason_bw": np.uint8,
    "loss_score_fw": np.float32,
    "loss_score_bw": np.float32,
}


def _reject_nonfinite(token):
    raise ValueError(f"Non-finite JSON number {token!r} is not supported")


def save_trackers(path, **snapshot):
    """Write a tracker session to ``path`` (a single ``.npz``); return the path written.

    ``snapshot`` are the keyword arguments of :func:`tracker_arrays`; the file is validated
    completely before it replaces a previously good one."""
    path = os.fspath(path)
    if not path.endswith(".npz"):
        path += ".npz"
    arrays = tracker_arrays(**snapshot)
    with atomic_open(path, "wb") as f:
        np.savez(f, **arrays)
    return path


def tracker_arrays(
    *,
    total_images,
    reference_index,
    last_index,
    current_index,
    features,
    roi_corners,
    active_mask,
    result_arrays,
    win_size,
    lk_params,
    shi_tomasi_params,
    grid_params,
    sequence_fingerprint=None,
    error_kind="unknown",
    tracking_params=None,
    tracking_method=None,
    selected_tracking_method=None,
    tracking_param_sets=None,
    normalization=None,
    tracked_normalization=UNKNOWN_NORMALIZATION,
):
    """The validated ``.npz`` entries of a tracker session (see :func:`save_trackers`).

    ``features`` is the ``(P, 2)`` reference-frame seed array (required). ``result_arrays``
    is a dict of the eight :class:`TrackerResult` arrays (and any of its optional ones, see
    :data:`OPTIONAL_RESULT_ARRAYS`), or ``None`` when tracking hasn't been run;
    ``active_mask`` is the ``(P,)`` keep mask, or ``None`` in that case.
    ``roi_corners`` is a list of ``(x, y)`` tuples or ``None``.
    ``tracking_method``/``tracking_params`` describe the algorithm that produced the result;
    ``selected_tracking_method``/``tracking_param_sets`` (``{method: params}``) are the
    session's current tracker settings.
    ``sequence_fingerprint`` is the validated ordered image-content identity and is required for
    v2 files, preventing same-length sessions from being applied to a different experiment.
    ``normalization`` is the intensity normalization's settings dict (``None``: off) and
    ``tracked_normalization`` what the result was tracked with (a settings dict, ``None`` for
    the original images, or ``"unknown"``); files without them read as ``has_normalization``
    False.
    """
    for name, value in (("total_images", total_images), ("reference_index", reference_index),
                        ("last_index", last_index), ("current_index", current_index), ("win_size", win_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 2:
        raise ValueError("features must have shape (points, 2)")
    has_result = result_arrays is not None
    if not (
        isinstance(sequence_fingerprint, str)
        and len(sequence_fingerprint) == 64
        and all(c in "0123456789abcdef" for c in sequence_fingerprint.lower())
    ):
        raise ValueError("A validated 64-character sequence fingerprint is required")

    meta = {
        "format": FORMAT,
        "version": VERSION,
        "total_images": int(total_images),
        "reference_index": int(reference_index),
        "last_index": int(last_index),
        "current_index": int(current_index),
        "has_result": bool(has_result),
        "has_roi": roi_corners is not None,
        "roi_corners": (
            [[float(x), float(y)] for x, y in roi_corners]
            if roi_corners is not None
            else None
        ),
        "win_size": int(win_size),
        "lk_params": dict(lk_params),
        "shi_tomasi_params": dict(shi_tomasi_params),
        "grid_params": dict(grid_params),
        "sequence_fingerprint": sequence_fingerprint,
        "error_kind": error_kind,
        "tracking_params": dict(tracking_params or {}),
        "tracking_method": tracking_method or DEFAULT_METHOD,
        "selected_tracking_method": selected_tracking_method or DEFAULT_METHOD,
        "tracking_param_sets": {
            str(method): dict(params) for method, params in (tracking_param_sets or {}).items()
        },
        "normalization": None if normalization is None else dict(normalization),
        "tracked_normalization": (
            tracked_normalization if tracked_normalization in (None, UNKNOWN_NORMALIZATION)
            else dict(tracked_normalization)),
    }

    arrays = {"features": features}
    if has_result:
        arrays["active_mask"] = np.asarray(active_mask, dtype=bool).reshape(-1)
        for name, dtype in RESULT_ARRAY_DTYPES.items():
            arrays[name] = np.asarray(result_arrays[name], dtype=dtype)
        for name, dtype in OPTIONAL_RESULT_ARRAYS.items():
            value = result_arrays.get(name)
            if value is None:
                continue
            value = np.asarray(value, dtype=dtype)
            if name.startswith("recovered_") and not value.any():
                continue  # nothing recovered: the file stays what older builds read
            arrays[name] = value
        if "recovered_fw" in arrays or "recovered_bw" in arrays:
            meta["version"] = RECOVERY_VERSION
    arrays["meta"] = np.array(json.dumps(meta, allow_nan=False))

    class Bundle(dict):
        @property
        def files(self):
            return list(self)
    _parse(meta, Bundle(arrays))  # Validate before anything is written.
    return arrays


def load_trackers(path):
    """Read a tracker session written by :func:`save_trackers`.

    Returns a dict with keys: ``total_images``, ``reference_index``, ``last_index``,
    ``current_index``, ``has_result``, ``features``, ``roi_corners`` (or None),
    ``active_mask`` (or None), ``result_arrays`` (dict or None), ``win_size``,
    ``lk_params``, ``shi_tomasi_params``, ``grid_params``, ``tracking_method``,
    ``selected_tracking_method``, ``tracking_param_sets`` (files that predate them say LK),
    ``has_normalization``, ``normalization`` and ``tracked_normalization`` (see
    :func:`tracker_arrays`; files that predate them: False, None, ``"unknown"``).

    Raises :class:`ValueError` (with a human-readable message) if the file cannot be read,
    is not a tracker file, has an unknown version, or is internally inconsistent.
    """
    try:
        loaded = np.load(path, allow_pickle=False)
        if not hasattr(loaded, "files"):
            # np.load returned a bare ndarray (a plain .npy, not our .npz bundle).
            raise ValueError("Not a tracker file (expected a .npz bundle).")

        with loaded as data:
            if "meta" not in data.files:
                raise ValueError("Not a tracker file (no metadata).")
            raw_meta = np.asarray(data["meta"])
            if raw_meta.shape != ():
                raise ValueError("Tracker file metadata must be a scalar JSON value.")
            try:
                meta = json.loads(str(raw_meta.item()), parse_constant=_reject_nonfinite)
            except (TypeError, ValueError) as exc:
                raise ValueError("Tracker file metadata is corrupt.") from exc
            return _parse(meta, data)
    except ValueError:
        raise
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Could not read tracker file: {exc}") from exc


def _parse(meta, data):
    if not isinstance(meta, dict):
        raise ValueError("Tracker file metadata must be a JSON object.")
    if meta.get("format") != FORMAT:
        raise ValueError("This file is not an ECM Tracker tracker file.")
    for name in ("version", "total_images", "reference_index", "last_index", "current_index", "win_size"):
        if name in meta and type(meta[name]) is not int:
            raise ValueError(f"Tracker {name} must be an integer.")
    try:
        file_version = int(meta.get("version", 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Tracker file version is invalid.") from exc
    if file_version not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unsupported tracker file version: {meta.get('version')}.")

    if "features" not in data.files:
        raise ValueError("Tracker file is missing reference points.")
    features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 2:
        raise ValueError("Reference points have an unexpected shape.")
    if features.shape[0] == 0 or not np.isfinite(features).all():
        raise ValueError("Reference points must be non-empty and finite.")
    p = features.shape[0]

    try:
        total_images = int(meta["total_images"])
        reference_index = int(meta["reference_index"])
        last_index = int(meta["last_index"])
        current_index = int(meta.get("current_index", reference_index))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Tracker file frame metadata is missing or invalid.") from exc
    if total_images <= 0:
        raise ValueError("Tracker file has an invalid image count.")
    if not 0 <= reference_index <= last_index < total_images:
        raise ValueError("Tracker file contains an invalid reference/last frame range.")
    if not 0 <= current_index < total_images:
        raise ValueError("Tracker file contains an invalid current frame index.")
    n = last_index - reference_index + 1

    raw_has_result = meta.get("has_result", False)
    if not isinstance(raw_has_result, bool):
        raise ValueError("Tracker file has an invalid has_result flag.")
    has_result = raw_has_result
    result_arrays = None
    active_mask = None
    if has_result:
        missing = [k for k in RESULT_ARRAY_DTYPES if k not in data.files]
        if missing or "active_mask" not in data.files:
            raise ValueError("Tracker file claims a result but is missing tracked arrays.")
        expected_shapes = {
            "coords_fw": (n, p, 2),
            "status_fw": (n, p),
            "err_fw": (n, p),
            "coords_bw": (n, p, 2),
            "status_bw": (n, p),
            "err_bw": (n, p),
            "fb_mean_error": (p,),
            "fb_max_error": (p,),
        }
        result_arrays = {}
        for name, dtype in RESULT_ARRAY_DTYPES.items():
            raw_array = np.asarray(data[name])
            if raw_array.shape != expected_shapes[name]:
                raise ValueError(
                    f"Tracked array {name!r} has shape {tuple(raw_array.shape)}; "
                    f"expected {expected_shapes[name]}."
                )
            if name.startswith("status_") and not np.isin(raw_array, (0, 1)).all():
                raise ValueError(f"Tracked status array {name!r} contains values other than 0/1.")
            array = np.asarray(raw_array, dtype=dtype)
            if name.startswith("coords_") and not np.isfinite(array).all():
                raise ValueError(f"Tracked coordinate array {name!r} contains NaN or infinity.")
            if (
                file_version >= 2
                and (name.startswith("err_") or name.startswith("fb_"))
                and np.isnan(array).any()
            ):
                raise ValueError(f"Tracked error array {name!r} contains NaN.")
            result_arrays[name] = array

        optional_shapes = {"recovered_fw": (n, p), "recovered_bw": (n, p),
                           "loss_reason_fw": (p,), "loss_reason_bw": (p,),
                           "loss_score_fw": (p,), "loss_score_bw": (p,)}
        for name, dtype in OPTIONAL_RESULT_ARRAYS.items():
            if name not in data.files:
                continue
            raw_array = np.asarray(data[name])
            if raw_array.shape != optional_shapes[name]:
                raise ValueError(
                    f"Tracked array {name!r} has shape {tuple(raw_array.shape)}; "
                    f"expected {optional_shapes[name]}."
                )
            if name.startswith("recovered_"):
                if raw_array.dtype != np.bool_ and not np.isin(raw_array, (0, 1)).all():
                    raise ValueError(f"Tracked array {name!r} contains values other than boolean/0/1.")
            elif name.startswith("loss_reason_"):
                if raw_array.dtype.kind not in "iub":
                    raise ValueError(f"Tracked array {name!r} must hold integer reason codes.")
                # A code this build does not know (a newer one) reads as "lost, no reason".
                raw_array = np.where(np.isin(raw_array, list(LOSS_REASONS)), raw_array, LOST)
            elif raw_array.dtype.kind not in "fiu":
                raise ValueError(f"Tracked array {name!r} must be numeric.")
            result_arrays[name] = np.asarray(raw_array, dtype=dtype)

        raw_mask = np.asarray(data["active_mask"])
        if raw_mask.shape != (p,):
            raise ValueError("Active mask length doesn't match the number of points.")
        if raw_mask.dtype != np.bool_ and not np.isin(raw_mask, (0, 1)).all():
            raise ValueError("Active mask contains values other than boolean/0/1.")
        active_mask = raw_mask.astype(bool, copy=False)

        if file_version == 1:
            result_arrays = _migrate_v1_result(result_arrays)
        else:
            _validate_result_semantics(result_arrays, features)

    roi_corners = meta.get("roi_corners")
    if roi_corners is not None:
        try:
            roi_array = np.asarray(roi_corners, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Tracker ROI metadata is invalid.") from exc
        if (
            roi_array.ndim != 2
            or roi_array.shape[1] != 2
            or roi_array.shape[0] < 3
            or not np.isfinite(roi_array).all()
        ):
            raise ValueError("Tracker ROI must contain at least three finite (x, y) corners.")
        roi_corners = [(float(x), float(y)) for x, y in roi_array]

    def parameter_dict(name):
        value = meta.get(name, {})
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError(f"Tracker parameter section {name!r} must be an object.")
        return dict(value)

    fingerprint = meta.get("sequence_fingerprint")
    if fingerprint is not None:
        if not (
            isinstance(fingerprint, str)
            and len(fingerprint) == 64
            and all(c in "0123456789abcdef" for c in fingerprint.lower())
        ):
            raise ValueError("Tracker sequence fingerprint is invalid.")
    if file_version >= 2 and fingerprint is None:
        raise ValueError("Tracker file is missing its required sequence fingerprint.")

    if meta.get("error_kind", "unknown") not in {"photometric", "min_eigenvalue", "unknown"}:
        raise ValueError("Unknown LK error kind.")
    # Files written before tracking algorithms were selectable were all produced by LK.
    methods = {}
    for name in ("tracking_method", "selected_tracking_method"):
        method = meta.get(name, DEFAULT_METHOD)
        if not isinstance(method, str) or not method:
            raise ValueError(f"Tracker {name} metadata is invalid.")
        methods[name] = method
    param_sets = meta.get("tracking_param_sets", {})
    if not isinstance(param_sets, dict) or not all(isinstance(v, dict) for v in param_sets.values()):
        raise ValueError("Tracker tracking_param_sets metadata must map methods to objects.")
    try:
        win_size = int(meta.get("win_size", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Tracker win_size metadata is invalid.") from exc
    if win_size < 0:
        raise ValueError("Tracker win_size metadata cannot be negative.")

    has_normalization = "normalization" in meta
    normalization = meta.get("normalization")
    tracked_normalization = meta.get("tracked_normalization", UNKNOWN_NORMALIZATION)
    try:
        for value in (normalization, tracked_normalization):
            if value is not None and value != UNKNOWN_NORMALIZATION:
                Normalization.from_dict(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tracker intensity normalization metadata is invalid: {exc}") from exc
    if normalization == UNKNOWN_NORMALIZATION:
        raise ValueError("Tracker intensity normalization metadata is invalid.")

    return {
        "total_images": total_images,
        "reference_index": reference_index,
        "last_index": last_index,
        "current_index": current_index,
        "has_result": has_result,
        "features": features,
        "roi_corners": roi_corners,
        "active_mask": active_mask,
        "result_arrays": result_arrays,
        "win_size": win_size,
        "lk_params": parameter_dict("lk_params"),
        "shi_tomasi_params": parameter_dict("shi_tomasi_params"),
        "grid_params": parameter_dict("grid_params"),
        "sequence_fingerprint": fingerprint,
        "file_version": file_version,
        "error_kind": meta.get("error_kind", "unknown") if file_version >= 3 else "unknown",
        "tracking_params": parameter_dict("tracking_params"),
        **methods,
        "tracking_param_sets": {method: dict(params) for method, params in param_sets.items()},
        "has_normalization": has_normalization,
        "normalization": normalization,
        "tracked_normalization": tracked_normalization,
    }


def _migrate_v1_result(arrays):
    """Upgrade legacy transition-local statuses to v2's cumulative/frozen-track semantics."""
    migrated = {name: np.array(value, copy=True) for name, value in arrays.items()}
    cf, sf, ef = migrated["coords_fw"], migrated["status_fw"], migrated["err_fw"]
    cb, sb, eb = migrated["coords_bw"], migrated["status_bw"], migrated["err_bw"]
    ef[~np.isfinite(ef)] = np.inf
    eb[~np.isfinite(eb)] = np.inf

    sf[:] = np.minimum.accumulate(sf, axis=0)
    for t in range(1, sf.shape[0]):
        dead = sf[t] == 0
        cf[t, dead] = cf[t - 1, dead]
        ef[t, dead] = np.inf

    # Backward tracking progresses last -> reference. A dead forward endpoint is not a valid seed.
    sb[-1] &= sf[-1]
    sb[:] = np.minimum.accumulate(sb[::-1], axis=0)[::-1]
    for t in range(sb.shape[0] - 2, -1, -1):
        dead = sb[t] == 0
        cb[t, dead] = cb[t + 1, dead]
        eb[t, dead] = np.inf

    migrated["fb_mean_error"], migrated["fb_max_error"] = _fb_summaries(cf, cb, sf, sb)
    return migrated


def _fb_summaries(cf, cb, sf, sb):
    """``(fb_mean_error, fb_max_error)`` from the tracked arrays: the distance between the two
    passes over the frames valid in both (the last frame, the backward seed, excluded)."""
    diff = np.linalg.norm(cf - cb, axis=2)
    valid = (sf == 1) & (sb == 1)
    if valid.shape[0] > 1:
        valid[-1] = False  # identical backward seed carries no FB information
    mean = np.full(sf.shape[1], np.inf, dtype=np.float32)
    maximum = np.full(sf.shape[1], np.inf, dtype=np.float32)
    if valid.shape[0] == 1:
        mean.fill(0.0)
        maximum.fill(0.0)
    else:
        for point in range(sf.shape[1]):
            values = diff[valid[:, point], point]
            if values.size:
                mean[point] = float(values.mean())
                maximum[point] = float(values.max())
    return mean, maximum


def _validate_result_semantics(arrays, features):
    """Reject revived tracks and inconsistent seeds; derive FB summaries from raw evidence.

    A point's *own* track (its valid entries that were not recovered) must be cumulative:
    only entries marked as recovered may be valid after it ended."""
    cf, sf = arrays["coords_fw"], arrays["status_fw"]
    cb, sb = arrays["coords_bw"], arrays["status_bw"]
    if not np.array_equal(features, cf[0]):
        raise ValueError("Reference points do not match tracked reference coordinates.")
    if not np.array_equal(cb[-1], cf[-1]):
        raise ValueError("Backward seeds must match forward endpoints.")
    recovered = {}
    for suffix, status in (("fw", sf), ("bw", sb)):
        marks = arrays.get(f"recovered_{suffix}")
        marks = np.zeros(status.shape, dtype=bool) if marks is None else marks.astype(bool)
        if (marks & (status == 0)).any():
            raise ValueError("Recovered entries must be valid.")
        recovered[suffix] = marks
    own_fw = (sf == 1) & ~recovered["fw"]
    own_bw = (sb == 1) & ~recovered["bw"]
    if not own_fw[0].all() or np.any(np.diff(own_fw.astype(int), axis=0) > 0):
        raise ValueError("Forward statuses must be cumulative from valid reference seeds.")
    if (np.any(np.diff(own_bw.astype(int), axis=0) < 0) or recovered["bw"][-1].any()
            or np.any(sb[-1] > sf[-1])):
        raise ValueError("Backward statuses must be cumulative from valid forward endpoints.")
    for name in ("err_fw", "err_bw", "fb_mean_error", "fb_max_error"):
        if (arrays[name] < 0).any():
            raise ValueError(f"{name} cannot be negative.")
    for xy, status in ((cf, sf), (cb[::-1], sb[::-1])):
        if not np.array_equal(xy[1:][status[1:] == 0], xy[:-1][status[1:] == 0]):
            raise ValueError("Failed tracks must retain their last valid coordinates.")
    # Summaries are derived, not authoritative serialized inputs.
    arrays["fb_mean_error"], arrays["fb_max_error"] = _fb_summaries(cf, cb, sf, sb)
