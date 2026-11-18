"""Quality flags of analyses: a green, yellow or red mark set by hand for each measurement.

A flag is a note about the measurement, not part of its analysis: it is written at once (never
an unsaved change) to a small JSON file in the image folder, ``.ecm_tracker.json``, so it stays
with the images (also on another machine that syncs the folder) and can be set before the
folder was ever opened or saved as a project. The file holds one flag per analysis of that
folder: the folder's own image sequence under :data:`FOLDER_KEY`, an image pair under its label.
Other keys of the file are kept as they are.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

from app.core.atomic_io import atomic_open

FLAGS = ("green", "yellow", "red")  # best to worst
FILE_NAME = ".ecm_tracker.json"
FOLDER_KEY = "."  # the folder's own image sequence


def validate_flag(flag) -> Optional[str]:
    """A flag (``"green"``, ``"yellow"``, ``"red"``), or None for no flag (``None``, ``""``,
    ``"none"``). Raises ValueError for anything else."""
    if flag is None:
        return None
    if isinstance(flag, str):
        name = flag.strip().lower()
        if name in ("", "none"):
            return None
        if name in FLAGS:
            return name
    raise ValueError(f"A quality flag is one of {', '.join(map(repr, FLAGS))} or None, not {flag!r}")


def flags_path(folder) -> str:
    return os.path.join(os.fspath(folder), FILE_NAME)


def _read(folder) -> dict:
    try:
        with open(flags_path(folder), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_flags(folder) -> Dict[str, str]:
    """Every valid flag kept in ``folder`` (``{key: flag}``); empty when there is no file or it
    cannot be read."""
    flags = _read(folder).get("flags")
    if not isinstance(flags, dict):
        return {}
    return {key: value for key, value in flags.items()
            if isinstance(key, str) and isinstance(value, str) and value in FLAGS}


def read_flag(folder, key: str = FOLDER_KEY) -> Optional[str]:
    return read_flags(folder).get(key)


def write_flag(folder, key: str, flag) -> None:
    """Set (or, with None, remove) the flag ``key`` of ``folder``. Raises OSError when the file
    cannot be written; ValueError for an invalid flag."""
    flag = validate_flag(flag)
    data = _read(folder)
    flags = data.get("flags")
    flags = dict(flags) if isinstance(flags, dict) else {}
    if flag is None:
        if key not in flags and not os.path.exists(flags_path(folder)):
            return  # nothing to remove: do not create the file
        flags.pop(key, None)
    else:
        flags[key] = flag
    data["version"] = 1
    data["flags"] = flags
    with atomic_open(flags_path(folder)) as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
