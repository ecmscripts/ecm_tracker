"""Shared pytest setup: keep tests from leaking main windows into later tests.

Many tests create a ``MainWindow`` and never close it. Left open, those windows pile up and
change how later tests behave: every window registers the same application-wide shortcuts
(Ctrl+1 … for the quick-script slots), and Qt fires none of a shortcut that is ambiguous, so a
later test waiting for Ctrl+2 to stop an endless script hangs. After each test, the main windows
it opened and left visible are closed, discarding unsaved work (:func:`close_discarding`).
Windows opened before the test (``setUpClass``) are left alone.
"""
import os
import tempfile

import pytest

# Closing a window saves UI settings. Tests that set their own config folder undo that before this
# cleanup runs, so give it a throwaway one: never the user's real settings.
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))


def _open_main_windows():
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        return set()
    from app.gui.main_window import MainWindow

    return {w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow) and w.isVisible()}


_DIALOG_FUNCTIONS = {
    "QMessageBox": ("question", "warning", "critical", "information", "about"),
    "QFileDialog": ("getOpenFileName", "getOpenFileNames", "getSaveFileName",
                    "getExistingDirectory"),
    "QInputDialog": ("getText", "getInt", "getDouble", "getItem"),
}


@pytest.fixture(autouse=True)
def _restore_dialog_functions():
    """Some tests answer dialogs by assigning e.g. ``QMessageBox.question = staticmethod(...)``
    and never put it back, so every later test got that answer without its dialog showing.
    Put the originals back after each test."""
    from PySide6 import QtWidgets

    saved = {(cls, name): getattr(QtWidgets, cls).__dict__[name]
             for cls, names in _DIALOG_FUNCTIONS.items() for name in names}
    yield
    for (cls, name), original in saved.items():
        if getattr(QtWidgets, cls).__dict__.get(name) is not original:
            setattr(getattr(QtWidgets, cls), name, original)


@pytest.fixture(autouse=True)
def _close_leaked_main_windows():
    before = _open_main_windows()
    yield
    leaked = _open_main_windows() - before
    if not leaked:
        return
    from tests.windows import close_discarding

    for window in leaked:
        close_discarding(window)
