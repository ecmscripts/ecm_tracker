"""While a GUI command runs with a pumping progress dialog (tracking), the Script Editor is not
locked: it is a separate top-level window (not blocked by the window-modal progress dialog) and
its Run action only checks whether a *script* runs. A script started there runs nested inside
session.track()."""
from common import APP, close, make_window

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

window, folder = make_window(n_frames=6)
s = window.session
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=40)
editor = window.scripting.show_editor()
editor.current_editor().setPlainText(
    "print('script runs; session busy =', session.busy, '; seeds before =', session.n_seeds)\n"
    "session.clear_seeds()\n"
    "print('seeds after =', session.n_seeds)\n")
APP.processEvents()
print("editor window parent:", editor.parent(), "| editor modality-blocked parent chain shares main window:",
      editor.window() is window)

handler = window.session.progress_handler
fired = []


def progress_handler(label, total, delay_ms):
    cm = handler(label, total, delay_ms)

    class Wrapped:
        def __enter__(self):
            inner = cm.__enter__()

            def cb(done, total_):
                if not fired:
                    fired.append(True)
                    print("modal widget during tracking:", type(APP.activeModalWidget()).__name__)
                    editor.activateWindow()
                    APP.processEvents()
                    # F5 delivered through the platform layer (modality is enforced there)
                    QTest.keyClick(editor.windowHandle(), Qt.Key.Key_F5)
                    APP.processEvents()
                return inner(done, total_)
            return cb

        def __exit__(self, *exc):
            return cm.__exit__(*exc)
    return Wrapped()


window.session.progress_handler = progress_handler
window._run_tracking()
print("editor output:\n" + editor.output.toPlainText())
print("result:", s.result, "| seeds:", s.n_seeds, "| status:", repr(window.statusBar().currentMessage()))
close(window)
