"""Public plugin SDK for the ECM Tracker (the Qt half; the Qt-free half is :mod:`app.plugins.base`).

Start with ``plugins/PLUGIN_CONTRACT.md`` for the standalone authoring contract. A plugin is a small Python package
under ``plugins/`` that subclasses :class:`TrackerPlugin` and, when launched from the
side pane, builds a Qt window. Its workflow state and actions live in its scripting
**engine** (:class:`PluginEngine`, Qt-free, ``ENGINE = MyEngine`` on the plugin class): the
window calls engine commands, and scripts, the console, headless runs and the macro recorder
reach the same engine as ``session.plugin("<id>")``.

Everything the window may touch — the tracked coordinates, the images, the ROI, the active mask,
the canvas, mouse input, persistent settings — is reached through a single
:class:`PluginContext` instance handed to the plugin as ``self.ctx``:

* **Read data** — ``ctx.tracks()``, ``ctx.frame_bgr(i)``, ``ctx.roi``, ``ctx.metrics()`` …
  (shared with the engine's :class:`EngineContext`).
* **Draw overlays** — ``ctx.add_overlay(fn)`` where ``fn(painter, ctx)`` paints in *screen*
  space (use ``ctx.image_to_screen(x, y)`` to place things).
* **Capture the mouse** — ``ctx.begin_canvas_interaction(handler)`` with a
  :class:`CanvasInteraction`; you receive clicks/drags in *image* coordinates.
* **React** — ``ctx.subscribe(ctx.signals.result_changed, fn)`` for host changes and
  ``ctx.subscribe(engine, fn)`` for your engine's changes; both are released on unload.

Index convention (important): every index in this API is a **global** frame index (position in
the loaded folder, ``0 .. ctx.n_total_images-1``). The tracked-data arrays returned by
``coords()`` are indexed by **cut** index (``0`` = the reference frame). Use
``ctx.global_to_cut`` / ``ctx.cut_to_global`` to convert; you never need to know the internals.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import QObject, QPointF, Signal

from app.core import settings
from app.plugins.base import (  # noqa: F401 -- re-exported: `from app.plugins.api import ...`
    API_VERSION,
    SUPPORTED_API_VERSIONS,
    Change,
    EngineContext,
    OperationCancelled,
    PluginEngine,
    SessionError,
    StaleResultError,
    TrackerPlugin,
    TrackingSnapshot,
    command,
)

# Overlay painter signature: fn(painter: QPainter, ctx: PluginContext) -> None
OverlayFn = Callable[..., None]


class PluginSignals(QObject):
    """A Qt signal hub broadcasting tracker state changes to plugins.

    Connect to these to refresh your view reactively, e.g.::

        self.ctx.subscribe(self.ctx.signals.frame_changed, self._redraw)

    * ``sequence_changed`` — a new image sequence was loaded (all downstream state reset).
    * ``frame_changed(int)`` — the displayed frame changed; argument is the global index.
    * ``range_changed`` — the reference/last bounds changed.
    * ``seeds_changed`` — the seed points changed.
    * ``roi_changed`` — the ROI was completed or cleared.
    * ``result_changed`` — a tracking result was produced or discarded.
    * ``mask_changed`` — the active (keep) mask changed (cleanup applied/undone).

    They fire after every change, whoever made it (the user, a script, a plugin engine), once
    the outermost command finished and after the plugin engines reacted.
    """

    sequence_changed = Signal()
    frame_changed = Signal(int)
    result_changed = Signal()
    mask_changed = Signal()
    roi_changed = Signal()
    range_changed = Signal()
    seeds_changed = Signal()


class CanvasInteraction:
    """Base class for a temporary canvas mouse-capture mode.

    Install one with ``ctx.begin_canvas_interaction(self)`` and remove it with
    ``ctx.end_canvas_interaction()``. While installed, left-button press/move/release are
    delivered here (instead of the built-in ROI click); middle/right-drag still pans, and the
    ROI/Pan tools are switched off to avoid conflicts. All points are in **image** coordinates.

    Override only the methods you need; the defaults are no-ops. Exceptions raised here are
    swallowed by the canvas so a bug can't crash the app — log inside your handler if needed.
    """

    def on_press(self, image_pt: QPointF, event) -> None:  # noqa: D401
        """Left-button press at ``image_pt`` (a QPointF in image coordinates)."""

    def on_move(self, image_pt: QPointF, event) -> None:
        """Mouse move at ``image_pt`` (fires continuously; ignore if you only want clicks)."""

    def on_release(self, image_pt: QPointF, event) -> None:
        """Left-button release at ``image_pt``."""

    def on_cancel(self) -> None:
        """Called when the interaction is force-removed (replaced or ended). Clean up here."""


class PluginContext(EngineContext):
    """The façade a plugin window uses to reach everything in the app.

    One instance is created per plugin and passed as ``self.ctx``. It is a thin, stable wrapper
    over the main window; it deliberately hides ``MainWindow`` / ``ProjectState`` internals so
    plugins keep working as the core evolves. It has every read accessor of
    :class:`EngineContext` (``ctx.session`` is the scripting session) plus the GUI: canvas,
    overlays, mouse capture, Qt signals, settings and status bar. Treat every array returned
    here as **read-only** unless a method name says otherwise.
    """

    def __init__(self, main_window, plugin_id: str = "plugin"):
        super().__init__(main_window.session, plugin_id)
        self._window = main_window
        self._overlay_wrappers: dict = {}
        self._interaction_handler = None
        self._subscriptions = []

    def subscribe(self, source, callback):
        """Call ``callback`` on every emission of ``source`` until unsubscribe() or host disposal;
        returns unsubscribe().

        ``source`` is a Qt signal (``ctx.signals.result_changed``) or an object with
        ``add_listener`` — your plugin's engine (``ctx.subscribe(engine, fn)``: ``fn(kinds)``
        runs after each engine change)."""
        if self._disposed:
            raise RuntimeError("Plugin context has been disposed")
        if hasattr(source, "add_listener"):
            remove = source.add_listener(callback)
        else:
            source.connect(callback)

            def remove():
                try:
                    source.disconnect(callback)
                except (RuntimeError, TypeError):
                    pass
        entry = [remove]
        self._subscriptions.append(entry)

        def unsubscribe():
            if entry in self._subscriptions:
                self._subscriptions.remove(entry)
                entry[0]()
        return unsubscribe

    def dispose(self) -> None:
        """Idempotently release host-managed callbacks, overlays and mouse capture."""
        if self._disposed:
            return
        for (remove,) in list(self._subscriptions):
            remove()
        self._subscriptions.clear()
        for fn in list(self._overlay_wrappers):
            self.remove_overlay(fn)
        self.end_canvas_interaction()
        super().dispose()

    def set_frame_range(self, reference: int, last: int) -> None:
        """Atomically set both global bounds (clamped to the loaded sequence); changed bounds
        discard the tracking result. Engines use the strict ``ctx.session.set_frame_range``."""
        self._window.set_frame_range(reference, last)

    # ---- identity / plumbing -------------------------------------------
    @property
    def window(self):
        """The ``MainWindow`` — use as the parent for your plugin's Qt windows/dialogs."""
        return self._window

    @property
    def canvas(self):
        """The :class:`CanvasView`. Prefer the helpers below, but it's here for advanced use."""
        return self._window.canvas

    @property
    def signals(self) -> PluginSignals:
        """The :class:`PluginSignals` hub — connect to react to state changes."""
        return self._window.signals

    # ---- session / status ----------------------------------------------
    def status(self, message: str, timeout: int = 4000) -> None:
        """Show a transient message in the main-window status bar."""
        self._window.statusBar().showMessage(message, timeout)

    def confirm_unsaved(self, action: str = "loading other images") -> bool:
        """Before a window action replaces the active analysis's images (an engine command that
        loads a sequence): offer to save its unsaved seed points, tracking and cleanup. Asks
        Save / Discard / Cancel only when there is unsaved work; returns True to go ahead, False
        if the user cancelled (or saving failed). ``action`` completes "Save the changes
        before ...?"."""
        return self._window._confirm_unsaved(action)

    def request_redraw(self) -> None:
        """Repaint the canvas (call after changing what your overlay draws)."""
        self._window.canvas.update()

    # ---- frame indices --------------------------------------------------
    def set_current_frame(self, global_index: int) -> None:
        """Move the app's current frame to ``global_index`` (clamped to the loaded range).

        Drives the same path as the main Current slider: updates the canvas, status bar and tool
        states, and emits ``signals.frame_changed``. No-op if no sequence is loaded.
        """
        self._window._go_to_frame(global_index)

    def set_reference_frame(self, global_index: int) -> None:
        """Move the reference (start) frame to ``global_index`` (clamped to ``0 .. last_index``).

        Drives the same path as the main Reference slider: re-scopes the tracked range and, because
        the ROI is defined on the reference frame, clears any existing ROI and seed features
        (emitting ``signals.roi_changed``). If a tracking result exists and the reference actually
        moves, the result is discarded (its cut-indexed arrays are tied to the old reference),
        emitting ``signals.result_changed``. No-op if no sequence is loaded.
        """
        self._window._set_reference_frame(global_index)

    def set_last_frame(self, global_index: int) -> None:
        """Move the last frame to ``global_index`` (clamped to ``reference_index .. last loaded
        frame``).

        Drives the same path as the main Last slider: re-scopes the tracked range. If a tracking
        result exists and the last frame actually moves, the result is discarded (re-scoping the
        range invalidates its cut-indexed arrays), emitting ``signals.result_changed``. No-op if
        no sequence is loaded.
        """
        self._window._set_last_frame(global_index)

    # ---- images ---------------------------------------------------------
    def load_sequence(self, paths: List[str], source_dir: Optional[str] = None) -> bool:
        """Load an explicit, pre-ordered list of image paths as the active sequence.

        Order is preserved verbatim (no filename sort) — pass the paths in the exact order you
        want them indexed (e.g. acquisition-log order). The images replace the active analysis's:
        all downstream state (ROI, seed features, result, mask) is reset and
        ``signals.sequence_changed`` emitted. ``source_dir`` is remembered as the default
        save/open directory. It first offers to save the active analysis's unsaved work (False
        if the user cancels). Errors are shown in a message box and return False. Engines use
        the raising ``ctx.session.load_sequence`` (a window calls :meth:`confirm_unsaved` before
        such a command).
        """
        return self._window.load_sequence_from_paths(list(paths), source_dir)

    def save_trackers(self, path: str) -> None:
        """Save the current reference points and (if tracked) the full result to ``path``.

        Writes a single self-contained ``.npz`` (see :mod:`app.core.tracker_io`) holding the
        seed points, the tracking arrays + active mask, the ROI, the frame range and the
        detection/LK parameters — the same format as ``File -> Save Trackers``. Use it to
        persist the tracking state alongside your plugin's own project files, then restore it
        with :meth:`load_trackers`. Raises ``ValueError`` if there are no reference points and
        ``OSError`` if the write fails."""
        self._window.save_trackers_to(path)

    def load_trackers(self, path: str, *, expected_range=None) -> None:
        """Load a ``.npz`` written by :meth:`save_trackers` and overlay it onto the open sequence.

        Restores the seeds, tracking result, active mask, ROI and frame range, emitting
        ``signals.result_changed`` / ``mask_changed`` / ``roi_changed`` so the UI and plugins
        refresh. Current files require the same ordered image-content fingerprint; legacy v1 files
        can only be checked by frame count. A mismatch or bad/foreign file raises ``ValueError``.
        This is the only way a plugin can install a full tracking result back into the core."""
        self._window.load_trackers_from(path, expected_range=expected_range)

    # ---- canvas overlays ------------------------------------------------
    def add_overlay(self, fn: OverlayFn) -> None:
        """Register an overlay painter ``fn(painter, ctx)``.

        ``fn`` is called on every repaint, in **screen** space, after the built-in overlays.
        Convert image coordinates with :meth:`image_to_screen`. Keep it fast (it runs on the UI
        thread each paint). A painter that raises is auto-removed. Remember to
        :meth:`remove_overlay` in your window's ``closeEvent`` / plugin ``on_unload``.
        """
        if fn in self._overlay_wrappers:
            wrapper = self._overlay_wrappers[fn]
            # Canvas removes a painter that raises. Permit an explicit re-add after the plugin has
            # corrected transient state instead of leaving the context's registry permanently stale.
            if wrapper not in self._window.canvas._overlays:
                self._window.canvas.add_overlay(wrapper)
            return

        def wrapper(painter, _canvas, _fn=fn):
            _fn(painter, self)

        self._overlay_wrappers[fn] = wrapper
        self._window.canvas.add_overlay(wrapper)

    def remove_overlay(self, fn: OverlayFn) -> None:
        """Unregister an overlay painter previously added with :meth:`add_overlay`."""
        wrapper = self._overlay_wrappers.pop(fn, None)
        if wrapper is not None:
            self._window.canvas.remove_overlay(wrapper)

    def image_to_screen(self, x: float, y: float) -> QPointF:
        """Map an image-space point to widget/screen coordinates (for overlay painting)."""
        return self._window.canvas.image_to_screen(x, y)

    def screen_to_image(self, point: QPointF) -> QPointF:
        """Map a widget/screen point back to image coordinates."""
        return self._window.canvas.screen_to_image(point)

    # ---- canvas interaction --------------------------------------------
    def begin_canvas_interaction(self, handler: CanvasInteraction) -> None:
        """Capture canvas mouse input with ``handler`` (a :class:`CanvasInteraction`).

        The ROI and Pan tools are switched off so they don't conflict. Always pair with
        :meth:`end_canvas_interaction` (e.g. when your window closes)."""
        win = self._window
        if getattr(win, "define_roi_action", None) is not None and win.define_roi_action.isChecked():
            win._cancel_roi_definition()
        if hasattr(win, "_deactivate_point_tools"):
            win._deactivate_point_tools()
        if getattr(win, "pan_tool_action", None) is not None and win.pan_tool_action.isChecked():
            win.pan_tool_action.setChecked(False)
        win.canvas.set_interaction(handler)
        self._interaction_handler = handler

    def end_canvas_interaction(self) -> None:
        """Release this context's mouse capture without disturbing a newer owner."""
        handler, self._interaction_handler = self._interaction_handler, None
        if handler is not None and self._window.canvas._interaction is handler:
            self._window.canvas.clear_interaction()
            restore = getattr(self._window, "_restore_point_manager_interaction", None)
            if restore is not None:
                restore()  # an open Point Manager gets its click-to-select back

    # ---- persistent settings -------------------------------------------
    def get_settings(self) -> dict:
        """Return this plugin's persisted settings dict (empty if none saved yet). Stored in the
        shared ``settings.json`` under a key unique to your plugin. These are UI preferences:
        pass any value that affects a result to the engine command explicitly."""
        return settings.get_section(self._section()) or {}

    def save_settings(self, data: dict) -> None:
        """Persist this plugin's settings dict (overwrites the previous one)."""
        settings.update_section(self._section(), data)

    def _section(self) -> str:
        return f"plugin:{self._plugin_id}"
