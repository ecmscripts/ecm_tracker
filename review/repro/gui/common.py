"""Shared setup for the GUI repro scripts: isolated config dir, offscreen Qt, a MainWindow."""
import os
import sys
import tempfile

ROOT = r"C:\Users\raulh\software\ecm_tracker"
sys.path.insert(0, ROOT)
_TMP = tempfile.mkdtemp(prefix="ecm-gui-review-")
os.environ["TRACKER_CONFIG_DIR"] = os.path.join(_TMP, "config")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication([])


def tmpdir(name):
    path = os.path.join(_TMP, name)
    os.makedirs(path, exist_ok=True)
    return path


def make_window(n_frames=6, folder_name="seq", **kw):
    from app.gui.main_window import MainWindow
    from app.plugins.testing import make_sequence

    folder = tmpdir(folder_name)
    make_sequence(folder, n_frames=n_frames, **kw)
    window = MainWindow()
    window.resize(1000, 700)
    window.show()
    APP.processEvents()
    window.session.open_directory(folder, new_analysis=True)
    APP.processEvents()
    return window, folder


def close(window):
    from tests.windows import close_discarding
    close_discarding(window)
