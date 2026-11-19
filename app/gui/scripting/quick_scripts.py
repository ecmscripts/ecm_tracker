"""Quick scripts: three script slots, run with one click on the buttons beside the timeline's
play controls, or from anywhere in the application with Ctrl+1 / Ctrl+2 / Ctrl+3 (⌘ on macOS).

A slot holds the path of a ``.py`` file. That is a preference of the machine (the ``"scripting"``
settings section, like the console history), never part of a project. A slot runs like
Scripting → Run Script File… (the shared namespace, output in the Python console, the window
locked meanwhile), except that the console only opens when the script fails, and a Script Editor
tab with unsaved changes to the file runs as shown (the editor's own F5 rule), so "edit, then
Ctrl+1" runs what you see.

Assign a script by clicking an empty slot, dropping a ``.py`` file on a button, from a button's
right-click menu, or from the Script Editor (Run → Assign to Quick Slot).

While a quick script runs the window is locked (and the console may be hidden), so its own slot
stays live as the stop control: clicking it or pressing its shortcut again interrupts the script.
"""
import os
import time
from typing import List, Optional

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QToolButton, QWidget

from app.gui.icon_loader import load_icon

SLOTS = 3
SETTINGS_KEY = "quick_scripts"  # in the host's "scripting" settings section
FILE_FILTER = "Python scripts (*.py)"
_KEYS = (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3)


def shortcut(slot: int) -> QKeySequence:
    """Ctrl+<slot number>; Qt shows and matches it as ⌘ on macOS."""
    return QKeySequence(Qt.Modifier.CTRL | _KEYS[slot])


def shortcut_text(slot: int) -> str:
    return shortcut(slot).toString(QKeySequence.SequenceFormat.NativeText)


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class QuickScripts(QObject):
    """The slots of a :class:`~app.gui.scripting.host.ScriptingHost` and their run actions
    (``actions[slot]``, with the application-wide shortcut)."""

    changed = Signal()  # a slot's script, the running slot or the busy state changed: redraw

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.running: Optional[int] = None  # the slot whose script runs now
        # From busy_changed's argument: host.busy (the executor's flag) is still False while
        # busy_changed(True) is being delivered.
        self._busy = False
        self._paths: List[Optional[str]] = self._load()
        self.actions: List[QAction] = []
        for slot in range(SLOTS):
            action = QAction(host.window)
            action.setShortcut(shortcut(slot))
            # Works from the Script Editor, the console and plugin windows too (a modal dialog
            # still blocks it).
            action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            action.triggered.connect(lambda _checked=False, s=slot: self.run(s))
            host.window.addAction(action)  # registers the shortcut even while no menu shows it
            self.actions.append(action)
        host.busy_changed.connect(self._on_busy)
        self._update_actions()

    # ---- slots ------------------------------------------------------------------
    def _load(self) -> List[Optional[str]]:
        stored = self.host._settings().get(SETTINGS_KEY)
        stored = stored if isinstance(stored, list) else []
        paths = [p if isinstance(p, str) and p else None for p in stored[:SLOTS]]
        return paths + [None] * (SLOTS - len(paths))

    def path(self, slot: int) -> Optional[str]:
        return self._paths[slot]

    def name(self, slot: int) -> str:
        path = self._paths[slot]
        return os.path.basename(path) if path else ""

    def exists(self, slot: int) -> bool:
        path = self._paths[slot]
        return bool(path) and os.path.isfile(path)

    def assign(self, slot: int, path) -> None:
        """Put the script at ``path`` in ``slot`` (``None`` empties it)."""
        self._paths[slot] = os.path.abspath(os.fspath(path)) if path else None
        self.host._update_settings(**{SETTINGS_KEY: list(self._paths)})
        self._refresh()

    def clear(self, slot: int) -> None:
        self.assign(slot, None)

    def choose(self, slot: int, parent=None) -> bool:
        """Ask for a script file for ``slot``; False if the user cancelled."""
        current = self._paths[slot]
        folder = os.path.dirname(current) if current and os.path.isdir(os.path.dirname(current)) \
            else self.host.script_dir()
        path, _ = QFileDialog.getOpenFileName(parent or self.host.window,
                                              f"Script for Quick Slot {slot + 1}", folder, FILE_FILTER)
        if not path:
            return False
        self.host.remember_script_dir(os.path.dirname(path))
        self.assign(slot, path)
        self._status(f"Quick slot {slot + 1} runs {os.path.basename(path)} ({shortcut_text(slot)}).")
        return True

    # ---- running ----------------------------------------------------------------
    def can_run(self) -> bool:
        return not (self.host.busy or self.host.session.busy)

    def run(self, slot: int):
        """Run the script in ``slot`` (an empty slot asks for one instead). Returns the
        :class:`~app.scripting.executor.RunOutcome`, or None when nothing ran. Called again
        for the slot that is running, it stops that script."""
        if self.running is not None and slot == self.running:
            self.host.request_stop()
            self._status(f"Stopping {self.name(slot)}…")
            return None
        if not self.can_run():
            self._status("Busy: wait until the running script or command has finished.")
            return None
        path = self._paths[slot]
        if path is None:
            self.choose(slot)
            return None
        if not os.path.isfile(path):
            answer = QMessageBox.question(
                self.host.window, "Script not found",
                f"Quick slot {slot + 1}'s script no longer exists:\n{path}\n\n"
                "Choose another script for this slot?")
            if answer == QMessageBox.StandardButton.Yes:
                self.choose(slot)
            return None
        name = os.path.basename(path)
        source = self._unsaved_buffer(path)
        self._status(f"Running {name}: press {shortcut_text(slot)} or click slot {slot + 1} "
                     "again to stop it.")
        self._set_running(slot)
        started = time.perf_counter()
        try:
            outcome = self.host.run_file(path, source=source, reveal=False)
        finally:
            self._set_running(None)
        elapsed = time.perf_counter() - started
        if outcome is None:
            self._status(f"Quick slot {slot + 1}: could not read {name} (see the console).")
        elif outcome.ok:
            unsaved = " (unsaved editor version)" if source is not None else ""
            self._status(f"Ran {name}{unsaved} in {elapsed:.2f} s.")
        else:
            verb = "Stopped" if outcome.interrupted else "Failed"
            where = f" at line {outcome.line}" if outcome.line else ""
            self._status(f"{name}: {verb.lower()}{where} (see the console).")
        return outcome

    def _set_running(self, slot: Optional[int]) -> None:
        self.running = slot
        self._refresh()

    def _on_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh()

    def slot_enabled(self, slot: int) -> bool:
        """While a script runs only the running quick slot (its stop control) stays enabled."""
        return not self._busy or slot == self.running

    def _refresh(self) -> None:
        self._update_actions()
        self.changed.emit()

    def _unsaved_buffer(self, path: str) -> Optional[str]:
        """The text of a Script Editor tab with unsaved changes to ``path``, if there is one."""
        editor = self.host.editor
        if editor is None:
            return None
        for tab in editor.editors():
            if tab.path and _same_file(tab.path, path) and tab.document().isModified():
                return tab.toPlainText()
        return None

    # ---- presentation -------------------------------------------------------------
    def describe(self, slot: int) -> str:
        """Menu text of ``slot``'s run action."""
        if slot == self.running:
            return f"&{slot + 1}  Stop {self.name(slot)}"
        if self._paths[slot] is None:
            return f"&{slot + 1}  (empty: assign a script…)"
        missing = "" if self.exists(slot) else "  (not found)"
        return f"&{slot + 1}  {self.name(slot)}{missing}"

    def _update_actions(self) -> None:
        for slot, action in enumerate(self.actions):
            action.setText(self.describe(slot))
            action.setToolTip(self._paths[slot] or f"Assign a script to quick slot {slot + 1}")
            action.setEnabled(self.slot_enabled(slot))

    def _status(self, text: str) -> None:
        self.host.window.statusBar().showMessage(text, 6000)


class QuickScriptButton(QToolButton):
    """One slot: click runs it (or assigns a script when empty), right-click offers the rest,
    and a ``.py`` file dropped on it is assigned."""

    def __init__(self, quick: QuickScripts, slot: int, parent=None):
        super().__init__(parent)
        self.quick = quick
        self.slot = slot
        self.setObjectName("quickScript")
        self.setText(str(slot + 1))
        self.setAcceptDrops(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)
        self.clicked.connect(lambda: self.quick.run(self.slot))
        self.refresh()

    def state(self) -> str:
        """"running", "empty", "set" or "missing" (the file was moved or deleted): the QSS
        ``slot`` property."""
        if self.quick.running == self.slot:
            return "running"
        if self.quick.path(self.slot) is None:
            return "empty"
        return "set" if self.quick.exists(self.slot) else "missing"

    def refresh(self) -> None:
        state = self.state()
        if self.property("slot") != state:
            self.setProperty("slot", state)
            self.style().unpolish(self)
            self.style().polish(self)
        self.setIcon(load_icon("square", "#b91c1c", 12) if state == "running" else QIcon())
        self.setEnabled(self.quick.slot_enabled(self.slot))
        key = shortcut_text(self.slot)
        path = self.quick.path(self.slot)
        if state == "running":
            tip = f"<b>Stop {self.quick.name(self.slot)}</b> ({key})"
        elif state == "empty":
            tip = (f"<b>Quick script {self.slot + 1}</b> (empty)<br>Click to choose a script, or drop "
                   f"a .py file here. Then click or press {key} to run it.")
        else:
            missing = "<br><span style='color:#b91c1c'>The file was not found.</span>" if state == "missing" else ""
            tip = (f"<b>Run {self.quick.name(self.slot)}</b> ({key})<br>"
                   f"<span style='color:#8a9099'>{path}</span>{missing}<br>Right-click to change.")
        self.setToolTip(tip)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            self.refresh()  # the file may have been moved since the last change
        return super().event(event)

    # ---- context menu -----------------------------------------------------------------
    def _show_menu(self, position) -> None:
        quick, slot = self.quick, self.slot
        if quick.running is not None:
            return  # while it runs the slot is only its stop control
        path = quick.path(slot)
        menu = QMenu(self)
        # The key after a tab is shown in the shortcut column without registering a second,
        # ambiguous shortcut (the slot's action has it).
        label = f"Run {quick.name(slot)}" if path else "Run"
        run = menu.addAction(f"{label}	{shortcut_text(slot)}", lambda: quick.run(slot))
        run.setEnabled(path is not None and quick.can_run())
        edit = menu.addAction("Open in Script Editor", self._open_in_editor)
        edit.setEnabled(quick.exists(slot))
        menu.addSeparator()
        menu.addAction("Assign Script…", lambda: quick.choose(slot, self.window()))
        current = self._editor_script()
        if current:
            menu.addAction(f"Assign “{os.path.basename(current)}” from the Editor",
                           lambda: quick.assign(slot, current))
        menu.addSeparator()
        menu.addAction("Clear Slot", lambda: quick.clear(slot)).setEnabled(path is not None)
        menu.exec(self.mapToGlobal(position))

    def _editor_script(self) -> Optional[str]:
        """The saved file in the Script Editor's current tab, unless it is this slot's already."""
        editor = self.quick.host.editor
        tab = editor.current_editor() if editor is not None else None
        path = tab.path if tab is not None else None
        current = self.quick.path(self.slot)
        return path if path and not (current and _same_file(path, current)) else None

    def _open_in_editor(self) -> None:
        path = self.quick.path(self.slot)
        editor = self.quick.host.show_editor()
        try:
            editor.open_script(path)
        except (OSError, UnicodeDecodeError) as exc:
            QMessageBox.critical(editor, "Open failed", str(exc))

    # ---- drag and drop ------------------------------------------------------------
    @staticmethod
    def _dropped_script(event) -> Optional[str]:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            path = urls[0].toLocalFile()
            if path.lower().endswith(".py") and os.path.isfile(path):
                return path
        return None

    def dragEnterEvent(self, event) -> None:
        if self.isEnabled() and self._dropped_script(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        path = self._dropped_script(event)
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.quick.assign(self.slot, path)
        self.quick._status(f"Quick slot {self.slot + 1} runs {os.path.basename(path)} "
                           f"({shortcut_text(self.slot)}).")


class QuickScriptBar(QWidget):
    """The three slot buttons behind a small caption icon, for the timeline's control row."""

    def __init__(self, quick: QuickScripts, parent=None):
        super().__init__(parent)
        self.quick = quick
        icon = QLabel()
        icon.setObjectName("quickScriptIcon")
        icon.setPixmap(load_icon("zap", "#9aa1aa", 14).pixmap(QSize(14, 14)))
        icon.setToolTip("Quick scripts: assign a script to a slot, then click it or press "
                        f"{shortcut_text(0)} / {shortcut_text(1)} / {shortcut_text(2)} anywhere in the app.")
        self.buttons = [QuickScriptButton(quick, slot) for slot in range(SLOTS)]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(icon)
        layout.addSpacing(1)
        for button in self.buttons:
            layout.addWidget(button)
        quick.changed.connect(self.refresh)

    def refresh(self) -> None:
        for button in self.buttons:
            button.refresh()
