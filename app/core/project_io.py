"""Save and open complete projects (``.ecmproj``): the image sequence plus the tracker session.

A project file is a zip archive with two entries:

``project.json``
    Format and version, the image sequence (the ordered image paths, or an aligned pair's
    embedded setup) with its content fingerprint, the frame range and current frame, the ROI
    and the detection/tracking parameters.
``trackers.npz``
    The tracker snapshot of :mod:`app.core.tracker_io`, present once there are seed points.
    When present it is authoritative for everything it holds (seeds, ROI, range, parameters,
    tracking result and cleanup mask).

Image paths are stored relative to the project file with ``/`` separators, so a project kept
next to its images survives being moved or synced between Windows and macOS, and also as
absolute paths, the fallback for a project moved away from its images. Whoever opens a project
re-verifies the images against the saved fingerprint, so a project is never applied to images
that changed.

Kept Qt-free and free of ``app.models``, like :mod:`app.core.tracker_io`: callers pass and
receive plain data (``app.scripting.session`` builds and applies it).
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.core.atomic_io import atomic_open
from app.core.image_pair import portable_path

FORMAT = "ecmtracker-project"
VERSION = 1
SUFFIX = ".ecmproj"
MANIFEST = "project.json"
TRACKERS = "trackers.npz"


def with_suffix(path) -> str:
    """``path`` as an absolute project path ending in :data:`SUFFIX`."""
    path = os.path.abspath(os.fspath(path))
    return path if path.lower().endswith(SUFFIX) else path + SUFFIX


def path_entry(paths, base_dir) -> dict:
    """How a list of files is stored: relative to ``base_dir`` (where possible) and absolute."""
    paths = [os.path.abspath(os.fspath(p)) for p in paths]
    return {
        "relative": [portable_path(p, base_dir) for p in paths],
        "absolute": [p.replace(os.sep, "/") for p in paths],
    }


def candidate_paths(entry: dict, base_dir) -> List[Tuple[List[str], bool]]:
    """Where the files of a :func:`path_entry` may be now: ``[(paths, relative?), ...]``.

    The relative form (resolved against ``base_dir``) comes first, then the absolute one; only
    forms whose files all exist are returned, each once. Existing files may still be other
    images with the same names, so the caller verifies them in this order. ValueError names the
    first missing file when neither form is complete."""
    relative = [os.path.normpath(os.path.join(base_dir, p)) for p in entry["relative"]]
    absolute = [os.path.normpath(p) for p in entry["absolute"]]
    found = []
    for candidate, is_relative in ((relative, True), (absolute, False)):
        same = any([os.path.normcase(p) for p in c] == [os.path.normcase(p) for p in candidate]
                   for c, _ in found)
        if not same and all(os.path.exists(p) for p in candidate):
            found.append((candidate, is_relative))
    if not found:
        missing = next(p for p in relative if not os.path.exists(p))
        raise ValueError(f"The project's images were not found (missing: {missing}). Move the "
                         "project back next to its images, or restore the image folder.")
    return found


def write_project(path, manifest: dict, tracker_arrays: Optional[dict]) -> str:
    """Atomically write a project file; returns its absolute path (with the suffix).

    ``manifest`` is validated first, so an invalid one never replaces a good file."""
    path = with_suffix(path)
    manifest = {"format": FORMAT, "version": VERSION, **manifest}
    _check_manifest(manifest)
    text = json.dumps(manifest, indent=2, allow_nan=False)
    trackers = None
    if tracker_arrays is not None:
        buffer = io.BytesIO()
        np.savez(buffer, **tracker_arrays)
        trackers = buffer.getvalue()
    with atomic_open(path, "wb") as handle:
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MANIFEST, text)
            if trackers is not None:
                # Stored, not deflated: the arrays are float data that barely compresses.
                archive.writestr(TRACKERS, trackers, compress_type=zipfile.ZIP_STORED)
    return path


@dataclass(frozen=True)
class Project:
    """A project file's contents, read and structurally validated by :func:`read_project`."""

    path: str
    manifest: dict
    trackers: Optional[bytes]  # the trackers.npz entry, or None before any seed points

    @property
    def base_dir(self) -> str:
        return os.path.dirname(self.path)


def read_project(path) -> Project:
    """Read a project file. ValueError (with a readable message) if it cannot be used."""
    path = os.path.abspath(os.fspath(path))
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if MANIFEST not in names:
                raise ValueError("This file is not an ECM Tracker project.")
            text = archive.read(MANIFEST).decode("utf-8")
            trackers = archive.read(TRACKERS) if TRACKERS in names else None
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError, KeyError) as exc:
        raise ValueError(f"Could not read the project file: {exc}") from exc
    try:
        manifest = json.loads(text, parse_constant=_reject_nonfinite)
    except ValueError as exc:
        raise ValueError("The project file is corrupt (unreadable project.json).") from exc
    _check_manifest(manifest)
    return Project(path, manifest, trackers)


def _reject_nonfinite(token):
    raise ValueError(f"Non-finite JSON number {token!r} is not supported")


def _is_fingerprint(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value.lower()))


def _is_path_entry(entry, count=None) -> bool:
    if not isinstance(entry, dict):
        return False
    lists = [entry.get("relative"), entry.get("absolute")]
    if not all(isinstance(v, list) and v and all(isinstance(p, str) and p for p in v) for v in lists):
        return False
    return len(lists[0]) == len(lists[1]) and (count is None or len(lists[0]) == count)


def _check_manifest(manifest) -> None:
    """Structural validation; the values are re-validated where they are applied."""
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("This file is not an ECM Tracker project.")
    if type(manifest.get("version")) is not int or manifest["version"] < 1:
        raise ValueError("The project file version is invalid.")
    if manifest["version"] > VERSION:
        raise ValueError("This project was saved by a newer version of ECM Tracker.")
    sequence = manifest.get("sequence")
    if not isinstance(sequence, dict) or not _is_fingerprint(sequence.get("fingerprint")):
        raise ValueError("The project does not describe a verified image sequence.")
    kind = sequence.get("kind")
    if kind == "images":
        if not (_is_path_entry(sequence.get("images")) and _is_path_entry(sequence.get("source_dir"), 1)):
            raise ValueError("The project's image list is invalid.")
    elif kind == "pair":
        if not (isinstance(sequence.get("setup"), dict) and _is_path_entry(sequence.get("sources"), 2)):
            raise ValueError("The project's image pair setup is invalid.")
    else:
        raise ValueError(f"Unknown project sequence kind {kind!r}.")
    frames = manifest.get("frames")
    if not isinstance(frames, dict) or any(
        type(frames.get(k)) is not int for k in ("total", "reference", "last", "current")
    ):
        raise ValueError("The project's frame range is invalid.")
    if not 0 <= frames["reference"] <= frames["last"] < frames["total"] or not 0 <= frames["current"] < frames["total"]:
        raise ValueError("The project's frame range is invalid.")
    roi = manifest.get("roi")
    if roi is not None and not (
        isinstance(roi, list) and len(roi) >= 3
        and all(isinstance(c, list) and len(c) == 2 for c in roi)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for c in roi for v in c)
    ):
        raise ValueError("The project's ROI is invalid.")
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict) or not all(
        isinstance(parameters.get(k), dict) for k in ("tracking_param_sets", "shi_tomasi", "grid")
    ) or not isinstance(parameters.get("tracking_method"), str):
        raise ValueError("The project's parameters are invalid.")
    copy_of = manifest.get("copy_of")
    if copy_of is not None and not isinstance(copy_of, str):
        raise ValueError("The project's origin is invalid.")
