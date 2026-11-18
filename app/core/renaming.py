"""Rename experiment folders: batch-rename rules, folder-name checks, and moving folders on disk
with rollback.

* :class:`RenameRule` turns folder names into new names (find and replace, optionally with a
  regular expression, a prefix and a suffix, a change of case, and ``{n}`` numbering).
* :func:`name_error` / :func:`check_renames` say why a new name cannot be used. The checks are
  the same on every platform (folders here are synced between Windows and macOS), so a name
  that works on one machine works on the other.
* :class:`Mover` renames folders and files, and undoes what it did when a later step fails.
* :class:`PathMap` says where a path is after the renames.

Qt-free; the session (:meth:`app.scripting.session.Session.rename_analyses`) puts it together.
"""
from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from app.core.project_io import SUFFIX

CASES = {"keep": "Keep as is", "lower": "lowercase", "upper": "UPPERCASE",
         "capitalize": "Capitalize Words"}
NUMBER_TOKEN = "{n}"
MAX_NAME = 255
_INVALID = frozenset('<>:"/\\|?*')
_RESERVED = frozenset(["CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                       *(f"LPT{i}" for i in range(1, 10))])
_WORD_START = re.compile(r"(^|[\s_\-.])(\w)")


# ---- names ----------------------------------------------------------------------
def name_error(name) -> Optional[str]:
    """Why ``name`` cannot be a folder name (on Windows or macOS), or None if it can."""
    if not isinstance(name, str) or not name.strip():
        return "The name is empty."
    if name in (".", ".."):
        return f"{name!r} is not a folder name."
    bad = [c for c in dict.fromkeys(name) if c in _INVALID]
    if bad:
        return "A folder name cannot contain " + " ".join(bad) + "."
    if any(ord(c) < 32 for c in name):
        return "A folder name cannot contain control characters."
    if name != name.strip():
        return "The name starts or ends with a space."
    if name.endswith("."):
        return "A folder name cannot end with a dot."
    if name.startswith("."):
        return "A name starting with a dot hides the folder."
    if name.split(".")[0].upper() in _RESERVED:
        return f"{name.split('.')[0]} is a reserved name on Windows."
    if len(name) > MAX_NAME:
        return f"The name is longer than {MAX_NAME} characters."
    return None


@dataclass(frozen=True)
class RenameRule:
    """How a batch rename turns each name into a new one: ``find`` is replaced by ``replace``
    (every occurrence; ``regex``: a regular expression, ``replace`` may use ``\\1`` or
    ``\\g<name>``), then the case is changed, then ``prefix`` and ``suffix`` are added.
    ``{n}`` in ``replace``, ``prefix`` or ``suffix`` is the item's number: ``start`` for the
    first name, counting up, with at least ``digits`` digits."""

    find: str = ""
    replace: str = ""
    match_case: bool = False
    regex: bool = False
    prefix: str = ""
    suffix: str = ""
    case: str = "keep"  # a CASES key
    start: int = 1
    digits: int = 1

    @property
    def uses_numbers(self) -> bool:
        return any(NUMBER_TOKEN in text for text in (self.replace, self.prefix, self.suffix))

    def pattern(self) -> Optional["re.Pattern"]:
        """The compiled search pattern (None without ``find``). ValueError for an invalid
        regular expression."""
        if not self.find:
            return None
        flags = 0 if self.match_case else re.IGNORECASE
        try:
            return re.compile(self.find if self.regex else re.escape(self.find), flags)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from None

    def number(self, position: int) -> str:
        return str(self.start + position).zfill(max(1, self.digits))

    def apply(self, name: str, position: int = 0, pattern=None) -> str:
        """The new name of ``name``, the ``position``-th name of the batch (0-based).
        ValueError for an invalid regular expression or group reference."""
        if self.case not in CASES:
            raise ValueError(f"Unknown case {self.case!r}; one of {', '.join(CASES)}")
        number = self.number(position)
        pattern = self.pattern() if pattern is None else pattern
        if pattern is not None:
            replace = self.replace.replace(NUMBER_TOKEN, number)
            if self.regex:
                try:
                    name = pattern.sub(lambda match: match.expand(replace), name)
                except (re.error, IndexError) as exc:
                    raise ValueError(f"Invalid replacement: {exc}") from None
            else:
                name = pattern.sub(lambda _match: replace, name)
        if self.case == "lower":
            name = name.lower()
        elif self.case == "upper":
            name = name.upper()
        elif self.case == "capitalize":
            name = _WORD_START.sub(lambda m: m.group(1) + m.group(2).upper(), name)
        return (self.prefix.replace(NUMBER_TOKEN, number) + name
                + self.suffix.replace(NUMBER_TOKEN, number))

    def apply_all(self, names: Sequence[str]) -> List[str]:
        """The new names of ``names``, numbered in this order. ValueError as :meth:`apply`."""
        pattern = self.pattern()
        return [self.apply(name, position, pattern) for position, name in enumerate(names)]


# ---- paths --------------------------------------------------------------------------
def _key(path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(path))))


def same_path(a, b) -> bool:
    """True if ``a`` and ``b`` name the same file or folder (also by a different case on a
    case-insensitive disk)."""
    if _key(a) == _key(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def is_inside(path, folder) -> bool:
    """True if ``path`` is ``folder`` or below it."""
    path, folder = _key(path), _key(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


class PathMap:
    """Where paths are after folders were renamed (``folders``: ``[(old, new), ...]``) and then
    files (``files``: ``[(path after the folder renames, final path), ...]``). Paths outside
    these come back unchanged."""

    def __init__(self, folders: Iterable[Tuple[str, str]] = (), files: Iterable[Tuple[str, str]] = ()):
        # ("folders" | "files", [(old, new, key of old), ...]), applied in this order
        self._steps = []
        for kind, pairs in (("folders", folders), ("files", files)):
            pairs = [(_normal(old), _normal(new)) for old, new in pairs]
            if pairs:
                self._steps.append((kind, [(old, new, _key(old)) for old, new in pairs]))

    def __bool__(self) -> bool:
        return bool(self._steps)

    def inverse(self) -> "PathMap":
        """The renames undone: maps every new path back to its old one."""
        inverse = PathMap()
        inverse._steps = [(kind, [(new, old, _key(new)) for old, new, _ in pairs])
                          for kind, pairs in reversed(self._steps)]
        return inverse

    def moved(self, path) -> bool:
        return path is not None and self(path) != path

    def __call__(self, path):
        """Where ``path`` is now: ``path`` itself (the same object) if it did not move. A path
        that is not absolute on this computer (e.g. one saved on another computer) never moves.
        A path written with ``/`` keeps that separator."""
        if not isinstance(path, (str, os.PathLike)):
            return path
        text = os.fspath(path)
        if not text or not os.path.isabs(text):
            return path
        result = original = os.path.normpath(text)
        for kind, pairs in self._steps:
            key = os.path.normcase(result)
            for old, new, old_key in pairs:
                if kind == "folders" and (key == old_key or key.startswith(old_key.rstrip(os.sep) + os.sep)):
                    result = new + result[len(old):]
                    break
                if kind == "files" and key == old_key:
                    result = new
                    break
        if result == original:
            return path
        if os.sep != "/" and "/" in text and "\\" not in text:
            result = result.replace(os.sep, "/")
        return result


def _normal(path) -> str:
    return os.path.normpath(os.path.abspath(os.fspath(path)))


# ---- checks ---------------------------------------------------------------------
def check_renames(folders: Sequence[str], names: Sequence[str]) -> List[Optional[str]]:
    """Why each folder cannot get its new name (``None``: it can, or the name is unchanged).

    A new name is checked with :func:`name_error`, must not be taken (by a folder or file next
    to it that is not renamed away in the same batch, or by another folder of the batch), and
    a folder of the batch must not be inside another one of it."""
    folders = [os.path.normpath(os.path.abspath(os.fspath(f))) for f in folders]
    problems: List[Optional[str]] = [None] * len(folders)
    moving = [i for i, (folder, name) in enumerate(zip(folders, names))
              if name != os.path.basename(folder)]
    moving_keys = {_key(folders[i]): folders[i] for i in moving}
    for i in moving:
        folder, name = folders[i], names[i]
        error = name_error(name)
        if error is None and not os.path.isdir(folder):
            error = "The folder no longer exists."
        if error is None:
            outer = _outer(_key(folder), moving_keys)
            if outer is not None:
                error = (f"It is inside {os.path.basename(outer)}, which is renamed too. "
                         "Rename them one at a time.")
        problems[i] = error
    # A name may be taken by a folder that is renamed away in the same batch, but only if that
    # rename can happen itself: repeat until no further rename fails.
    while True:
        sources = {_key(folders[i]) for i in moving if problems[i] is None}
        targets = set()
        failed = False
        for i in moving:
            if problems[i] is not None:
                continue
            folder, name = folders[i], names[i]
            target = os.path.join(os.path.dirname(folder), name)
            key = _key(target)
            if key in targets:
                problems[i] = f"{name} is also the new name of another folder here."
            elif os.path.lexists(target) and not same_path(target, folder) and key not in sources:
                problems[i] = f"{name} already exists here."
            else:
                targets.add(key)
                continue
            failed = True
        if not failed:
            return problems


def _outer(key: str, folders: dict) -> Optional[str]:
    """The folder of ``folders`` (``{key: path}``) that contains the folder ``key``, if any
    (walking up its parents: fast for many folders)."""
    parent = os.path.dirname(key)
    while parent and parent != key:
        if parent in folders:
            return folders[parent]
        key, parent = parent, os.path.dirname(parent)
    return None


# ---- doing it -------------------------------------------------------------------
class Mover:
    """Renames folders and files, remembering each step so :meth:`rollback` can undo them."""

    def __init__(self):
        self.steps: List[Tuple[str, str]] = []

    def rename(self, old: str, new: str) -> None:
        """Rename ``old`` to ``new`` (never over an existing file or folder). OSError names
        the file and says why."""
        if os.path.lexists(new) and not same_path(old, new):
            raise FileExistsError(f"Could not rename {old} to {os.path.basename(new)}: "
                                  "that name already exists.")
        try:
            os.rename(old, new)
        except OSError as exc:
            message = f"Could not rename {old} to {os.path.basename(new)}: {exc.strerror or exc}"
            # OSError(errno, text) keeps the kind (PermissionError ...); its strerror is the text.
            raise (OSError(exc.errno, message) if exc.errno is not None else OSError(message)) from exc
        self.steps.append((old, new))

    def move_folders(self, moves: Sequence[Tuple[str, str]]) -> None:
        """Rename the folders ``[(old, new), ...]`` (all checked with :func:`check_renames`).
        A folder whose new name is the old name of another one of the batch (swapping two
        names) goes through a temporary hidden name first."""
        sources = {_key(old) for old, _ in moves}
        staged, direct = [], []
        for old, new in moves:
            if _key(new) in sources and _key(new) != _key(old):
                temporary = os.path.join(os.path.dirname(old), f".renaming-{uuid.uuid4().hex[:12]}")
                self.rename(old, temporary)
                staged.append((temporary, new))
            else:
                direct.append((old, new))
        for old, new in direct + staged:
            self.rename(old, new)

    def rollback(self) -> List[str]:
        """Undo every step, newest first; returns what could not be undone."""
        problems = []
        while self.steps:
            old, new = self.steps.pop()
            try:
                os.rename(new, old)
            except OSError as exc:
                problems.append(f"{new} → {old}: {exc}")
        return problems


def renamed_project_name(name: str, old_name: str, new_name: str) -> Optional[str]:
    """The new file name of project file ``name`` when its folder ``old_name`` becomes
    ``new_name``: ``<old_name>.ecmproj`` and the numbered ``<old_name>-2.ecmproj`` ... are named
    after the folder and follow it; None for any other name."""
    match = re.fullmatch(re.escape(old_name) + r"(-\d+)?" + re.escape(SUFFIX), name, re.IGNORECASE)
    return None if match is None else new_name + (match.group(1) or "") + SUFFIX


def project_renames(folder: str, old_name: str, new_name: str) -> List[Tuple[str, str]]:
    """The project files in ``folder`` named after it (see :func:`renamed_project_name`) with
    their new paths, ``[(path, new path), ...]``. A project whose new name is already taken
    keeps its name."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    renames = []
    for name in names:
        new = renamed_project_name(name, old_name, new_name)
        path = os.path.join(folder, name)
        if new is None or not os.path.isfile(path):
            continue
        target = os.path.join(folder, new)
        if not os.path.lexists(target) or same_path(target, path):
            renames.append((path, target))
    return renames
