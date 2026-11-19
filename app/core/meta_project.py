"""Meta projects (``.ecmmeta``): a saved list of analyses that open together.

A meta project holds no analysis data of its own. It names the image folders and project files
of a workspace (see :mod:`app.scripting.workspace`) and which of them was active, so opening it
lists the same analyses again and continues with the one that was being worked on. Each
analysis keeps its own work in its own project file (:mod:`app.core.project_io`).

The file is a small JSON document. Paths are stored relative to the meta project file (``/``
separators, so a meta project kept next to its experiment folders survives being moved or
synced between Windows and macOS) and absolute, the fallback for a meta project moved away from
them.

Kept Qt-free: callers pass and receive plain paths.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

from app.core.atomic_io import atomic_open
from app.core.image_pair import portable_path

FORMAT = "ecmtracker-meta-project"
VERSION = 1
SUFFIX = ".ecmmeta"


@dataclass(frozen=True)
class MetaProject:
    """A meta project as read from disk."""

    paths: Tuple[str, ...]  # each analysis's folder or project file (absolute; may be missing)
    active: Optional[int]  # index into ``paths`` of the analysis that was active, if any


def with_suffix(path) -> str:
    """``path`` as an absolute meta project path ending in :data:`SUFFIX`."""
    path = os.path.abspath(os.fspath(path))
    return path if path.lower().endswith(SUFFIX) else path + SUFFIX


def write_meta_project(path, paths: Sequence, active: Optional[int] = None) -> str:
    """Write a meta project listing ``paths`` (image folders / project files), ``active`` the
    index of the active one. Atomic. Returns the written path."""
    path = with_suffix(path)
    base_dir = os.path.dirname(path)
    paths = [os.path.abspath(os.fspath(p)) for p in paths]
    if active is not None and not 0 <= active < len(paths):
        raise ValueError(f"active index {active} is outside 0..{len(paths) - 1}")
    document = {
        "format": FORMAT,
        "version": VERSION,
        "analyses": [{"relative": portable_path(p, base_dir), "absolute": p.replace(os.sep, "/")}
                     for p in paths],
        "active": active,
    }
    with atomic_open(path, "w") as f:
        json.dump(document, f, indent=2)
        f.write("\n")
    return path


def read_meta_project(path) -> MetaProject:
    """Read a meta project. Each path is where it is now: the relative form (resolved against
    the meta project's folder) when it exists, else the absolute one when that exists, else the
    relative one (missing). ValueError if the file is not a readable meta project."""
    path = os.path.abspath(os.fspath(path))
    try:
        with open(path, encoding="utf-8") as f:
            document = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read the meta project {path}: {exc}") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ValueError(f"{path} is not an ECM Tracker meta project.")
    if not isinstance(document.get("version"), int) or document["version"] > VERSION:
        raise ValueError(f"{os.path.basename(path)} was written by a newer ECM Tracker "
                         f"(version {document.get('version')}).")
    entries = document.get("analyses")
    if not isinstance(entries, list) or not all(
            isinstance(e, dict) and isinstance(e.get("relative"), str)
            and isinstance(e.get("absolute"), str) for e in entries):
        raise ValueError(f"The meta project {path} is damaged (its list of analyses).")
    base_dir = os.path.dirname(path)
    paths = tuple(_resolve(e, base_dir) for e in entries)
    active = document.get("active")
    if not (isinstance(active, int) and not isinstance(active, bool) and 0 <= active < len(paths)):
        active = None
    return MetaProject(paths, active)


def relocate_meta_project(path, moved: Callable) -> bool:
    """Rewrite a meta project after folders were renamed: ``moved(path)`` returns where a path
    is now. True if the file changed."""
    meta = read_meta_project(path)
    paths = [os.fspath(moved(p)) for p in meta.paths]
    if [os.path.normcase(p) for p in paths] == [os.path.normcase(p) for p in meta.paths]:
        return False
    write_meta_project(path, paths, meta.active)
    return True


def _resolve(entry: dict, base_dir: str) -> str:
    relative = os.path.normpath(os.path.join(base_dir, entry["relative"]))
    absolute = os.path.normpath(entry["absolute"])
    for candidate in (relative, absolute):
        if os.path.exists(candidate):
            return candidate
    return relative
