"""Crash recovery: the window's analyses are kept on disk while they have unsaved changes.

Each running window owns one folder, ``<config>/recovery/<id>/``, guarded by the lock file
``<id>.lock`` it holds for its lifetime. The window's session keeps its inactive analyses there
(:attr:`Session.storage_dir <app.scripting.session.Session.storage_dir>`), and the timer here
refreshes the active analysis's copy every minute. Each copy is an ordinary project file (see
:mod:`app.core.project_io`) that says whether it holds unsaved work. A later launch can tell
the folder of an instance that crashed (its lock is free) from the folder of one that is still
running, and offers the unsaved copies. The folder is removed when the window closes normally.

Files of the previous layout (``autosave-<id>.ecmproj`` beside ``autosave-<id>.lock``, one per
window) are recognised as well.
"""
import glob
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from typing import List, Optional

from PySide6.QtCore import QLockFile, QObject, QTimer, Signal

from app.core import project_io, settings
from app.core.project_io import SUFFIX

INTERVAL_MS = 60_000
_LOCK = ".lock"


def recovery_dir() -> str:
    return os.path.join(settings.config_dir(), "recovery")


def _lock_file(base: str) -> QLockFile:
    lock = QLockFile(base + _LOCK)
    lock.setStaleLockTime(0)  # stale only when its process is gone, never by age
    return lock


@dataclass(frozen=True)
class Orphan:
    """What an instance that did not close normally left behind."""

    files: List[str]  # its copies holding unsaved work
    leftovers: List[str]  # everything to delete once handled (its folder or file, its lock)
    modified: float  # newest modification time


def _holds_unsaved_work(path: str) -> bool:
    try:
        return project_io.read_manifest(path).get("unsaved", True)  # earlier copies: always
    except ValueError:
        return False  # unreadable: nothing to offer


def find_orphans(directory: Optional[str] = None) -> List[Orphan]:
    """The recovery folders (and earlier single files) of instances that are not running,
    newest first."""
    directory = directory or recovery_dir()
    found = []
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    for name in names:
        path = os.path.join(directory, name)
        if os.path.isdir(path):
            base, files = path, sorted(glob.glob(os.path.join(path, "*" + SUFFIX)))
        elif name.endswith(SUFFIX):
            base, files = path[: -len(SUFFIX)], [path]
        else:
            continue
        lock = _lock_file(base)
        if not lock.tryLock(0):
            continue  # its owner is running
        lock.unlock()
        stamps = [os.path.getmtime(p) for p in files] or [os.path.getmtime(path)]
        found.append(Orphan([f for f in files if _holds_unsaved_work(f)],
                            [path, base + _LOCK], max(stamps)))
    return sorted(found, key=lambda orphan: orphan.modified, reverse=True)


def discard_orphan(orphan: Orphan) -> None:
    for path in orphan.leftovers:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError:
                pass


class Autosave(QObject):
    """Owns this window's recovery folder (the session's storage for inactive analyses) and
    refreshes the active analysis's copy every :data:`INTERVAL_MS`. ``can_save()`` must return
    False while a command or script is running (the state may be mid-change then). ``failed``
    reports write errors, once per distinct message."""

    failed = Signal(str)

    def __init__(self, session, can_save, directory: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._session = session
        self._can_save = can_save
        self._root = directory or recovery_dir()
        self.directory = os.path.join(self._root, uuid.uuid4().hex)
        self._lock: Optional[QLockFile] = None
        self._last_error = None
        self._timer = QTimer(self)
        self._timer.setInterval(INTERVAL_MS)
        self._timer.timeout.connect(self.tick)
        session.storage_dir = self.storage

    def storage(self) -> str:
        """This window's recovery folder, created and locked on first use."""
        if self._lock is None:
            os.makedirs(self._root, exist_ok=True)
            lock = _lock_file(self.directory)
            if not lock.tryLock(0):
                raise OSError(f"Could not lock the recovery folder {self.directory}")
            self._lock = lock
        os.makedirs(self.directory, exist_ok=True)
        return self.directory

    def start(self) -> None:
        self._timer.start()

    def tick(self) -> None:
        """Bring the active analysis's copy up to date (or remove it: nothing unsaved)."""
        if not self._can_save():
            return
        try:
            self._session.checkpoint()
        except (OSError, ValueError) as exc:
            message = f"Autosave failed: {exc}"
            if message != self._last_error:
                self._last_error = message
                self.failed.emit(message)
            return
        self._last_error = None

    def stop(self) -> None:
        """The window closes normally: no recovery is needed."""
        self._timer.stop()
        if self._lock is not None:
            # A virus scanner or indexer may hold a file briefly; a copy left behind with
            # unsaved work would be offered again at the next start.
            for attempt in range(5):
                shutil.rmtree(self.directory, ignore_errors=True)
                if not os.path.exists(self.directory):
                    break
                time.sleep(0.1)
            self._lock.unlock()
            self._lock = None
