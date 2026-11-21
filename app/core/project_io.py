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

Optional manifest entries: ``normalization`` (the intensity normalization's settings, see
:mod:`app.core.normalization`; never pixels) and ``tracked_normalization`` (the settings the
stored result was tracked with: null = the original images, which is also what a project
without the entry means; ``"unknown"`` for a result loaded from a tracker file), ``summary`` (counts shown before a
project is opened), ``plugins``
(``{plugin id: JSON object}``, the state each plugin engine keeps with the analysis; opaque here),
and in crash-recovery copies ``copy_of`` (the project the copy was made from) and ``unsaved``.

Kept Qt-free and free of ``app.models``, like :mod:`app.core.tracker_io`: callers pass and
receive plain data (``app.scripting.session`` builds and applies it).
"""
from __future__ import annotations

import copy
import io
import json
import os
import zipfile
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np

from app.core.atomic_io import atomic_open
from app.core.image_pair import AlignedImagePairSequence, pair_setup_metadata, portable_path

FORMAT = "ecmtracker-project"
VERSION = 1
SUFFIX = ".ecmproj"
MANIFEST = "project.json"
TRACKERS = "trackers.npz"
SUMMARY_KEYS = ("seeds", "points", "active")


def with_suffix(path) -> str:
    """``path`` as an absolute project path ending in :data:`SUFFIX`."""
    path = os.path.abspath(os.fspath(path))
    return path if path.lower().endswith(SUFFIX) else path + SUFFIX


def find_project(folder) -> Optional[str]:
    """The project kept in ``folder``: the most recently saved ``.ecmproj`` directly inside it
    that analyses this folder's images, or None.

    Projects of something else saved there (an image pair, another folder's images) are not
    it. One that cannot be read still counts, so opening the folder reports the problem rather
    than silently opening the bare images. Hidden files (an interrupted atomic write) are
    ignored."""
    found = folder_projects(folder)
    return found[-1] if found else None


def folder_projects(folder) -> list:
    """Every project of ``folder``'s images kept in it (see :func:`find_project`), oldest first."""
    folder = os.path.abspath(os.fspath(folder))
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    found = []
    for name in names:
        path = os.path.join(folder, name)
        if not name.lower().endswith(SUFFIX) or name.startswith(".") or not os.path.isfile(path):
            continue
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            continue
        try:
            manifest = read_manifest(path)
        except ValueError:
            found.append((stamp, name, path))  # unreadable: let opening it say why
            continue
        if (manifest["sequence"]["kind"] == "images" and os.path.normcase(
                manifest_folder(manifest, folder)) == os.path.normcase(folder)):
            found.append((stamp, name, path))
    return [path for _, _, path in sorted(found)]


def free_project_path(directory, stem: str, taken: Iterable[str] = ()) -> str:
    """``<directory>/<stem>.ecmproj``, or ``<stem>-2.ecmproj``, ``-3`` ... when that name is an
    existing file or in ``taken`` (paths reserved by other open analyses). Never an existing file."""
    taken = {os.path.normcase(os.path.abspath(p)) for p in taken}
    number = 1
    while True:
        name = stem if number == 1 else f"{stem}-{number}"
        path = os.path.abspath(os.path.join(os.fspath(directory), name + SUFFIX))
        if not os.path.exists(path) and os.path.normcase(path) not in taken:
            return path
        number += 1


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


def sequence_spec(sequence, source_dir, base_dir) -> dict:
    """The manifest's ``sequence`` entry for a verified sequence, paths relative to ``base_dir``."""
    if isinstance(sequence, AlignedImagePairSequence):
        spec = {"kind": "pair", "setup": pair_setup_metadata(sequence, base_dir),
                "sources": path_entry(sequence.paths, base_dir)}
    else:
        source_dir = source_dir or os.path.dirname(os.path.abspath(sequence.paths[0]))
        spec = {"kind": "images", "images": path_entry(sequence.paths, base_dir),
                "source_dir": path_entry([source_dir], base_dir)}
    spec["fingerprint"] = sequence.fingerprint
    return spec


def rebase_manifest(manifest: dict, base_dir) -> dict:
    """A copy of ``manifest`` for a project stored in ``base_dir``: the relative image paths are
    recomputed from the absolute ones, and the crash-recovery entries are dropped."""
    manifest = copy.deepcopy(manifest)
    manifest.pop("copy_of", None)
    manifest.pop("unsaved", None)
    spec = manifest["sequence"]
    if spec["kind"] == "pair":
        absolute = spec["sources"]["absolute"]
        spec["sources"] = path_entry(absolute, base_dir)
        spec["setup"]["sources"] = [portable_path(p, base_dir) for p in absolute]
    else:
        spec["images"] = path_entry(spec["images"]["absolute"], base_dir)
        spec["source_dir"] = path_entry(spec["source_dir"]["absolute"], base_dir)
    return manifest


def relocate_manifest(manifest: dict, moved: Callable, old_base, new_base) -> dict:
    """A copy of ``manifest`` after files were moved or renamed (folders renamed on disk).

    ``moved(path)`` says where an absolute path is now, returning ``path`` itself when it did
    not move (an :class:`app.core.renaming.PathMap`); the project itself was in ``old_base``
    and is in ``new_base`` now (the same folder when it did not move). Each relative path is
    resolved from the old location and written for the new one, so it stays exact even where
    the absolute path is stale (a project saved on another computer); the absolute paths, the
    ``copy_of`` entry and the absolute paths in the plugins' states are moved as they are."""
    manifest = copy.deepcopy(manifest)
    old_base = os.path.abspath(os.fspath(old_base))
    new_base = os.path.abspath(os.fspath(new_base))
    same_base = os.path.normcase(old_base) == os.path.normcase(new_base)

    def relative(path: str) -> str:
        resolved = os.path.normpath(os.path.join(old_base, path))
        now = moved(resolved)
        if now is resolved and same_base:
            return path
        return portable_path(now, new_base)

    def absolute(path: str) -> str:
        now = moved(path)
        return path if now is path else os.fspath(now).replace(os.sep, "/")

    def relocate_entry(entry: dict) -> dict:
        return {"relative": [relative(p) for p in entry["relative"]],
                "absolute": [absolute(p) for p in entry["absolute"]]}

    spec = manifest["sequence"]
    if spec["kind"] == "pair":
        spec["sources"] = relocate_entry(spec["sources"])
        sources = spec["setup"].get("sources")
        if isinstance(sources, list) and all(isinstance(p, str) for p in sources):
            spec["setup"]["sources"] = [relative(p) for p in sources]
    else:
        spec["images"] = relocate_entry(spec["images"])
        spec["source_dir"] = relocate_entry(spec["source_dir"])
    if isinstance(manifest.get("copy_of"), str):
        manifest["copy_of"] = os.fspath(moved(manifest["copy_of"]))
    if "plugins" in manifest:
        manifest["plugins"] = _move_strings(manifest["plugins"], moved)
    return manifest


def _move_strings(value, moved):
    """``value`` (JSON data) with every string that is a moved absolute path replaced."""
    if isinstance(value, dict):
        return {key: _move_strings(item, moved) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_strings(item, moved) for item in value]
    if isinstance(value, str):
        return os.fspath(moved(value))
    return value


def relocate_project(path, moved: Callable, old_path=None) -> bool:
    """Rewrite the paths in project file ``path`` after files were moved (see
    :func:`relocate_manifest`; ``old_path``: where the project file itself was before, default
    ``path``). The tracker data is copied as it is and the file keeps its modification time (it
    still is the same save, and :func:`find_project` picks the newest). Returns True if the
    file was rewritten, False when nothing in it moved. ValueError for a file that is not a
    readable project, OSError when it cannot be written."""
    path = os.path.abspath(os.fspath(path))
    old_path = path if old_path is None else os.path.abspath(os.fspath(old_path))
    manifest = read_manifest(path)
    relocated = relocate_manifest(manifest, moved, os.path.dirname(old_path), os.path.dirname(path))
    if relocated == manifest:
        return False
    project = read_project(path)
    if project.manifest != manifest:
        raise ValueError(f"The project file {path} changed while it was being updated.")
    stat = os.stat(path)
    write_project(path, relocated, tracker_bytes=project.trackers)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return True


def manifest_folder(manifest: dict, base_dir) -> str:
    """The image folder a manifest describes (a pair: its reference image's folder), resolved
    like :func:`candidate_paths`: relative to ``base_dir`` when it exists there, else absolute."""
    spec = manifest["sequence"]
    entry = spec["source_dir"] if spec["kind"] == "images" else spec["sources"]
    relative = os.path.normpath(os.path.join(base_dir, entry["relative"][0]))
    folder = relative if os.path.exists(relative) else os.path.normpath(entry["absolute"][0])
    return folder if spec["kind"] == "images" else os.path.dirname(folder)


def manifest_summary(manifest: dict) -> dict:
    """The manifest's ``summary`` counts (missing or invalid ones left out)."""
    summary = manifest.get("summary")
    if not isinstance(summary, dict):
        return {}
    return {k: v for k, v in summary.items()
            if k in SUMMARY_KEYS and type(v) is int and v >= 0}


def write_project(path, manifest: dict, tracker_arrays: Optional[dict] = None, *,
                  tracker_bytes: Optional[bytes] = None) -> str:
    """Atomically write a project file; returns its absolute path (with the suffix).

    The tracker snapshot is given as arrays, or as the already serialized ``trackers.npz``
    entry of another project (``tracker_bytes``). ``manifest`` is validated first, so an invalid
    one never replaces a good file."""
    path = with_suffix(path)
    manifest = {"format": FORMAT, "version": VERSION, **manifest}
    _check_manifest(manifest)
    text = json.dumps(manifest, indent=2, allow_nan=False)
    trackers = tracker_bytes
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
    return _read(path, trackers=True)


def read_manifest(path) -> dict:
    """Only the validated ``project.json`` of a project file (fast: the tracker data is not
    read). ValueError (with a readable message) if it cannot be used."""
    return _read(path, trackers=False).manifest


def _read(path, *, trackers: bool) -> Project:
    path = os.path.abspath(os.fspath(path))
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if MANIFEST not in names:
                raise ValueError("This file is not an ECM Tracker project.")
            text = archive.read(MANIFEST).decode("utf-8")
            data = archive.read(TRACKERS) if trackers and TRACKERS in names else None
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError, KeyError) as exc:
        raise ValueError(f"Could not read the project file: {exc}") from exc
    try:
        manifest = json.loads(text, parse_constant=_reject_nonfinite)
    except ValueError as exc:
        raise ValueError("The project file is corrupt (unreadable project.json).") from exc
    _check_manifest(manifest)
    return Project(path, manifest, data)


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
    tracked = manifest.get("tracked_normalization")
    if (not (manifest.get("normalization") is None or isinstance(manifest["normalization"], dict))
            or not (tracked is None or tracked == "unknown" or isinstance(tracked, dict))):
        raise ValueError("The project's intensity normalization is invalid.")
    plugins = manifest.get("plugins", {})
    if not isinstance(plugins, dict) or not all(
        isinstance(k, str) and k and isinstance(v, dict) for k, v in plugins.items()
    ):
        raise ValueError("The project's plugin settings are invalid.")
    copy_of = manifest.get("copy_of")
    if copy_of is not None and not isinstance(copy_of, str):
        raise ValueError("The project's origin is invalid.")
    if not isinstance(manifest.get("unsaved", False), bool):
        raise ValueError("The project's saved state is invalid.")
