"""Crash recovery: periodic copies of the session while it has unsaved changes.

Each running window owns one recovery file, ``<config>/recovery/autosave-<id>.ecmproj`` (an
ordinary project file, see :mod:`app.core.project_io`), guarded by a lock file it holds for its
lifetime. A later launch can therefore tell the file of an instance that crashed (its lock is
free) from the file of one that is still running. The file is removed as soon as the session is
saved or has nothing left to protect, and when the window closes normally.
"""
import glob
import os
import uuid
from typing import List, Optional

from PySide6.QtCore import QLockFile, QObject, QTimer, Signal

from app.core import settings
from app.core.project_io import SUFFIX

INTERVAL_MS = 60_000
_PREFIX = "autosave-"


def recovery_dir() -> str:
    return os.path.join(settings.config_dir(), "recovery")


def _lock_file(project_path: str) -> QLockFile:
    lock = QLockFile(project_path[: -len(SUFFIX)] + ".lock")
    lock.setStaleLockTime(0)  # stale only when its process is gone, never by age
    return lock


def find_orphans(directory: Optional[str] = None) -> List[str]:
    """Recovery files left by instances that did not close normally, newest first."""
    directory = directory or recovery_dir()
    found = []
    for path in glob.glob(os.path.join(directory, _PREFIX + "*" + SUFFIX)):
        lock = _lock_file(path)
        if lock.tryLock(0):  # its owner is gone
            lock.unlock()
            found.append(path)
    return sorted(found, key=os.path.getmtime, reverse=True)


def discard_orphan(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


class Autosave(QObject):
    """Writes this window's recovery file every :data:`INTERVAL_MS` while there are unsaved
    changes that differ from the last copy. ``can_save()`` must return False while a command or
    script is running (the state may be mid-change then). ``failed`` reports write errors, once
    per distinct message."""

    failed = Signal(str)

    def __init__(self, session, can_save, directory: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._session = session
        self._can_save = can_save
        self._directory = directory or recovery_dir()
        self.path = os.path.join(self._directory, f"{_PREFIX}{uuid.uuid4().hex}{SUFFIX}")
        self._lock: Optional[QLockFile] = None
        self._written_revision = None
        self._last_error = None
        self._timer = QTimer(self)
        self._timer.setInterval(INTERVAL_MS)
        self._timer.timeout.connect(self.tick)

    def start(self) -> None:
        self._timer.start()

    def tick(self) -> None:
        """Write a fresh copy if needed; remove the file when there is nothing to protect."""
        state = self._session.state
        if not state.has_unsaved_changes:
            self.discard()
            return
        if state.revision == self._written_revision or not self._can_save():
            return
        try:
            if self._lock is None:
                os.makedirs(self._directory, exist_ok=True)
                lock = _lock_file(self.path)
                if not lock.tryLock(0):
                    raise OSError(f"Could not lock the recovery file {self.path}")
                self._lock = lock
            self._session.save_project_copy(self.path)
        except (OSError, ValueError) as exc:
            message = f"Autosave failed: {exc}"
            if message != self._last_error:
                self._last_error = message
                self.failed.emit(message)
            return
        self._written_revision = state.revision
        self._last_error = None

    def save_now(self) -> bool:
        """Write the copy now if there is unsaved work; True if an up-to-date copy is on disk."""
        self.tick()
        return self._lock is not None and self._written_revision == self._session.state.revision

    def discard(self) -> None:
        """Remove this window's recovery file and release its lock."""
        if self._lock is None:
            return
        self._written_revision = None
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass
        except OSError:
            pass  # still locked by a reader: a later tick or launch cleans it up
        self._lock.unlock()
        self._lock = None

    def stop(self) -> None:
        """The window closes normally: no recovery is needed."""
        self._timer.stop()
        self.discard()
