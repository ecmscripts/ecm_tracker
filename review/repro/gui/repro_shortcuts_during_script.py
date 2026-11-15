"""While console/editor code runs, MainWindow.set_scripts_running disables the menu bar and the
toolbar, but do the menu actions' keyboard shortcuts (Ctrl+S, Ctrl+L, Ctrl+E ...) still fire?"""
from common import APP, close, make_window

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

window, folder = make_window()
window.activateWindow()
APP.processEvents()
fired = []
for name in ("save_project_action", "load_trackers_action", "export_action", "close_analysis_action",
             "save_project_as_action"):
    action = getattr(window, name)
    action.setEnabled(True)
    action.triggered.connect(lambda _=False, n=name: fired.append((n, window.scripting.busy)))
# disconnect real slots so nothing actually opens a dialog
for action in (window.save_project_action, window.load_trackers_action, window.export_action,
               window.close_analysis_action, window.save_project_as_action):
    try:
        action.triggered.disconnect()
    except Exception:
        pass
    action.triggered.connect(lambda _=False, a=action: fired.append((a.text(), window.scripting.busy)))


def press():
    print("menu bar enabled while the script runs:", window.menuBar().isEnabled())
    focus = APP.focusWidget() or window
    for key, mods in ((Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier),
                      (Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier),
                      (Qt.Key.Key_E, Qt.KeyboardModifier.ControlModifier),
                      (Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)):
        QTest.keyClick(focus, key, mods)


QTimer.singleShot(50, press)
outcome = window.scripting.execute_source(
    "import time\nend = time.monotonic() + .5\nwhile time.monotonic() < end:\n    pass\n",
    "<lock test>", channel="editor")
print("script ok:", outcome.ok)
print("actions triggered (name, script running?):", fired)

# Control: the same keys when no script runs.
fired.clear()
press()
print("control, no script:", fired)
close(window)
