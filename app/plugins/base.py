"""Qt-free half of the plugin SDK: the plugin class, its scripting engine, and their context.

A plugin is a package under ``plugins/`` that exposes a :class:`TrackerPlugin` subclass. Since
API 2 a plugin has two halves:

* an **engine** (:class:`PluginEngine`, Qt-free) that owns the plugin's workflow state and
  exposes every action as a ``@command`` method. A session creates it on first use —
  ``session.plugin("my_plugin")`` — and keeps it for its lifetime, so the plugin window, the
  Python console, scripts and headless runs (``tracker --run``) drive the very same object, and
  the macro recorder writes each user action as ``session.plugin('my_plugin').command(...)``;
* an optional **window** (built in :meth:`TrackerPlugin.launch`, PySide6) — a view that calls
  engine commands and redraws on engine events. It never changes plugin state itself.

Declare the engine with ``ENGINE = MyEngine`` on the plugin class; import the window lazily in
``launch()`` so the package (and with it the engine) imports without Qt. See
``plugins/PLUGIN_CONTRACT.md`` for the complete authoring contract.

Index convention: every frame index is **global** (position in the loaded sequence). Tracked
arrays are indexed by **cut** index on axis 0 (``0`` = the reference frame).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from app.scripting.session import (
    DISPLAY,
    FRAME,
    MASK,
    NORMALIZATION,
    PAIR,
    PARAMS,
    PROJECT,
    RANGE,
    RESULT,
    ROI_KIND,
    SEEDS,
    SEQUENCE,
    WORKSPACE,
    OperationCancelled,
    SessionError,
    StaleResultError,
    command,
)

#: The SDK version a new plugin declares (``API_VERSION = 2``). Version 2 adds engines.
API_VERSION = 2
#: Plugin API versions this host loads. Version 1 plugins (no engine) keep working unchanged.
SUPPORTED_API_VERSIONS = (1, 2)

__all__ = [
    "API_VERSION",
    "SUPPORTED_API_VERSIONS",
    "Change",
    "EngineContext",
    "OperationCancelled",
    "PluginEngine",
    "SessionError",
    "StaleResultError",
    "TrackerPlugin",
    "TrackingSnapshot",
    "command",
    "require_float",
    "require_int",
]


class Change:
    """Kinds of session change, as passed to :meth:`PluginEngine.on_session_changed`.

    ``SEQUENCE`` a new sequence replaced everything; ``RANGE`` the reference/last bounds moved;
    ``FRAME`` the displayed frame changed (navigation only); ``ROI``; ``SEEDS``; ``RESULT`` a
    tracking result was installed or discarded (resets the mask); ``MASK`` the active keep-mask
    changed; ``PARAMS`` detection/tracking parameters; ``DISPLAY`` marker display preferences;
    ``PAIR`` image-pair editor settings; ``PROJECT`` the project file or the saved/unsaved state
    (a save, or a project opened); ``WORKSPACE`` the list of open analyses changed (one added,
    saved or closed); ``NORMALIZATION`` the intensity normalization was set, changed or removed
    (the frames ``ctx.frame_*`` return look different; tracked coordinates stay). Switching to another analysis also reports ``SEQUENCE``: to an engine it is
    a new image sequence.
    """

    SEQUENCE = SEQUENCE
    RANGE = RANGE
    FRAME = FRAME
    ROI = ROI_KIND
    SEEDS = SEEDS
    RESULT = RESULT
    MASK = MASK
    PARAMS = PARAMS
    DISPLAY = DISPLAY
    PAIR = PAIR
    PROJECT = PROJECT
    WORKSPACE = WORKSPACE
    NORMALIZATION = NORMALIZATION


def require_int(value, name: str) -> int:
    """``value`` as a Python ``int`` (numpy integers accepted); ``ValueError`` for anything else,
    bools and floats included. For validating engine command arguments consistently."""
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def require_float(value, name: str) -> float:
    """``value`` as a finite Python ``float`` (ints and numpy numbers accepted); ``ValueError``
    otherwise (bools, NaN and infinities included)."""
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _readonly(array):
    value = np.array(array, copy=True)
    value.setflags(write=False)
    return value


@dataclass(frozen=True)
class TrackingSnapshot:
    """Aligned, detached read-only arrays. Axis 0 is frame_indices; axis 1 is point_ids.

    A false valid entry is a frozen/failed track, NEVER a measured displacement.
    revision belongs to the session that produced this snapshot.
    """
    revision: int
    frame_indices: np.ndarray
    point_ids: np.ndarray
    coords: np.ndarray
    valid: np.ndarray
    quality: np.ndarray
    error_kind: str
    reference_index: int
    last_index: int
    tracking_params: Mapping = field(default_factory=dict)
    tracking_method: str = "lk"

    def __post_init__(self):
        object.__setattr__(self, "tracking_params", MappingProxyType(deepcopy(dict(self.tracking_params))))


class EngineContext:
    """Read access to the host project for a plugin engine (Qt-free; ``engine.ctx``).

    Everything here reads the session the engine belongs to; :attr:`session` is that session —
    the full scripting API (``ctx.session.set_frame_range(...)``, ``ctx.session.load_trackers(...)``)
    and the only way an engine changes host state. The GUI's :class:`~app.plugins.api.PluginContext`
    (a plugin window's ``ctx``) is a subclass that adds the canvas, overlays, mouse capture,
    Qt signals and settings.

    Treat every array returned here as **read-only**.
    """

    def __init__(self, session, plugin_id: str = "plugin"):
        self._session = session
        self._plugin_id = plugin_id
        self._snapshot_cache = {}
        self._disposed = False

    # ---- identity ---------------------------------------------------------------
    @property
    def plugin_id(self) -> str:
        """The plugin's id: its folder name, as in ``session.plugin(plugin_id)``."""
        return self._plugin_id

    @property
    def session(self):
        """The :class:`~app.scripting.session.Session` this plugin works on (the scripting API)."""
        if self._disposed:
            raise RuntimeError("Plugin context has been disposed")
        return self._session

    @property
    def _state(self):
        if self._disposed:
            raise RuntimeError("Plugin context has been disposed")
        return self._session.state

    @property
    def revision(self) -> int:
        """Monotonic scientific-state version; display-only frame changes do not increment it."""
        return self._state.revision

    def dispose(self) -> None:
        """Idempotently release cached data; afterwards every accessor raises."""
        self._disposed = True
        self._snapshot_cache.clear()

    # ---- messages ---------------------------------------------------------------
    def status(self, message: str, timeout: int = 4000) -> None:
        """A transient, informational message (the main-window status bar; logged headless)."""
        self._session.plugins._status(str(message), timeout)

    def warn(self, message: str) -> None:
        """Report a problem that did not stop the command (e.g. a project file could not be
        written although the data is loaded). Shown to the user in the GUI; logged headless.
        Raise an exception instead when the command could not do its job."""
        self._session.plugins._warn(self._plugin_id, str(message))

    # ---- tracked data ---------------------------------------------------------------
    def tracks(self, active_only: bool = True) -> Optional[TrackingSnapshot]:
        """Return a coherent snapshot, cached until scientific state changes."""
        state = self._state
        result = state.result
        if result is None:
            self._snapshot_cache.clear()
            return None
        key = (self.revision, id(result), bool(active_only),
               state.active_mask.tobytes() if state.active_mask is not None else None)
        if key not in self._snapshot_cache:
            ids = np.arange(result.n_points)
            if active_only and state.active_mask is not None:
                ids = ids[state.active_mask]
            snapshot = TrackingSnapshot(
                self.revision, _readonly(np.arange(result.reference_index, result.last_index + 1)),
                _readonly(ids), _readonly(result.coords_fw[:, ids]),
                _readonly(result.status_fw[:, ids].astype(bool)), _readonly(result.err_fw[:, ids]),
                result.error_kind, result.reference_index, result.last_index, result.tracking_params,
                result.tracking_method)
            self._snapshot_cache = {key: snapshot}
        return self._snapshot_cache[key]

    def frame_tracks(self, global_index: int, active_only: bool = True):
        """Return (point_ids, xy, valid) for one global frame, or None outside the result."""
        if isinstance(global_index, bool) or not isinstance(global_index, (int, np.integer)):
            raise ValueError("Frame index must be an integer")
        snap = self.tracks(active_only)
        if snap is None or not snap.reference_index <= global_index <= snap.last_index:
            return None
        i = global_index - snap.reference_index
        return snap.point_ids, snap.coords[i], snap.valid[i]

    @property
    def result(self):
        """The raw, immutable ``TrackerResult`` (escape hatch for advanced arrays such as the
        backward pass and FB errors), or ``None``. Prefer validity-aware ``tracks()``."""
        return self._state.result

    @property
    def has_result(self) -> bool:
        """True once tracking has produced a result."""
        return self._state.result is not None

    @property
    def frame_count(self) -> int:
        """Number of frames in the tracked range (``coords`` axis 0). 0 if no result."""
        return self._state.result.n_frames if self.has_result else 0

    @property
    def point_count(self) -> int:
        """Total number of tracked points P (before filtering). 0 if no result."""
        return self._state.result.n_points if self.has_result else 0

    @property
    def active_mask(self) -> Optional[np.ndarray]:
        """The ``(P,)`` bool keep-mask: True where a point survived cleanup. ``None`` if no
        result. Read-only — change it with :meth:`apply_keep_mask`."""
        mask = self._state.active_mask
        if mask is None:
            return None
        view = mask.view()
        view.setflags(write=False)
        return view

    @property
    def n_active(self) -> int:
        """Number of currently-kept points."""
        m = self.active_mask
        return int(m.sum()) if m is not None else 0

    def point_indices(self) -> Optional[np.ndarray]:
        """Original column indices (into the full P points) of the kept points, matching the
        order of ``coords(active_only=True)``'s second axis. ``None`` if no result."""
        m = self.active_mask
        if m is None:
            return None
        return np.where(m)[0]

    def coords(self, active_only: bool = True) -> Optional[np.ndarray]:
        """Tracked forward coordinates as an ``(frames, points, 2)`` float32 array of ``(x, y)``.

        With ``active_only=True`` (default) only kept points are returned, so the point axis
        matches :meth:`point_indices`. With ``active_only=False`` all P points are returned.
        Returns ``None`` if there is no result. Indexed by **cut** index on axis 0
        (``coords[0]`` is the reference frame).
        """
        snapshot = self.tracks(active_only)
        return snapshot.coords if snapshot is not None else None

    def track_status(self, active_only: bool = True) -> Optional[np.ndarray]:
        """Forward per-frame tracking status as an ``(frames, points)`` uint8 array, aligned to
        :meth:`coords` (``1`` = the point was tracked OK at that frame, ``0`` = LK failed and the
        position was carried forward). Use it to drop dead/frozen tracks before fitting. Same
        ``active_only`` semantics as :meth:`coords`; ``None`` if there is no result."""
        snapshot = self.tracks(active_only)
        return snapshot.valid.view(np.uint8) if snapshot is not None else None

    def strain(self, radius: Optional[float] = None, active_only: bool = True):
        """Full-field strain of the tracked points: a ``StrainField`` (``app/core/strain.py``),
        cached; ``None`` if there is no result.

        At every point and frame a local deformation gradient ``F`` is fitted to the points
        within ``radius`` px in the reference frame (``None``: 2.5 times the typical point
        spacing). ``field.F`` is ``(frames, points, 2, 2)``; ``field.exx`` / ``eyy`` / ``exy``
        (Green-Lagrange), ``e1`` / ``e2`` (principal stretch - 1), ``lambda1`` / ``lambda2``,
        ``max_shear``, ``area_change`` and ``rotation_deg`` are ``(frames, points)``, aligned
        with :meth:`coords` (cut-indexed, same ``active_only`` semantics) and NaN where a point
        is not validly tracked or its window holds fewer than 6 valid points."""
        if not self.has_result:
            return None
        return self._session.strain(radius, active_only)

    def metrics(self):
        """Per-point quality metrics (FB error, failure counts, max step, out-of-bounds …),
        computed once and cached. ``None`` if no result. See ``app/core/cleanup.py:Metrics``."""
        if not self.has_result:
            return None
        return self._session.metrics()

    def apply_keep_mask(self, keep: np.ndarray, *, revision: Optional[int] = None) -> int:
        """Filter the tracked points by a boolean keep-mask, undoably; returns how many points
        were removed.

        ``keep`` may be length P (all points) or length ``n_active`` (current kept points only).
        Points marked False are removed from the active set; the operation is pushed onto the
        cleanup undo stack (the user can Undo it in the Cleanup dialog) and emits
        ``mask_changed``. No-op if there is no result. Points already filtered out stay
        filtered out — this only ever shrinks the active set, never resurrects points.
        ``revision`` (from a :class:`TrackingSnapshot`) rejects a mask computed from stale data.
        """
        if revision is not None and revision != self.revision:
            raise ValueError("Stale tracking snapshot; refresh before applying a mask.")
        mask = self.active_mask
        if mask is None:
            return 0
        keep = np.asarray(keep, dtype=bool)
        if keep.ndim != 1:
            raise ValueError(f"keep mask must be one-dimensional, got shape {keep.shape}")
        if keep.size == self.point_count:
            full = keep
        elif keep.size == self.n_active:
            # Expand to full length; inactive points are dropped by the `active & full` step
            # regardless, so they need no special handling here.
            full = np.zeros(self.point_count, dtype=bool)
            full[self.point_indices()] = keep
        else:
            raise ValueError(
                f"keep mask length {keep.size} is neither P={self.point_count} "
                f"nor n_active={self.n_active}"
            )
        return self._apply_full_keep_mask(full)

    def _apply_full_keep_mask(self, full: np.ndarray) -> int:
        return self._session.apply_keep_mask(full)

    # ---- session / frames ---------------------------------------------------------------
    @property
    def has_sequence(self) -> bool:
        """True once an image sequence is loaded."""
        return self._state.has_sequence

    @property
    def n_total_images(self) -> int:
        """Number of frames in the full loaded folder."""
        return self._state.total_images

    @property
    def source_dir(self) -> Optional[str]:
        """Directory the active image sequence was loaded from, or ``None``.

        This is the same directory the core application uses as the default location for
        sequence-related open/save dialogs.
        """
        return self._state.source_dir

    @property
    def reference_index(self) -> int:
        """Global index of the reference frame (cut 0)."""
        return self._state.reference_index

    @property
    def last_index(self) -> int:
        """Global index of the last tracked frame."""
        return self._state.last_index

    @property
    def current_index(self) -> int:
        """Global index of the frame currently shown on the canvas."""
        return self._state.current_index

    @property
    def current_cut(self) -> Optional[int]:
        """Cut index of the current frame, or ``None`` if it is outside the tracked range."""
        s = self._state
        return s.global_to_cut(s.current_index) if s.current_in_range else None

    def global_to_cut(self, global_index: int) -> int:
        """Convert a global frame index to a cut index (``global - reference``)."""
        return self._state.global_to_cut(global_index)

    def cut_to_global(self, cut_index: int) -> int:
        """Convert a cut index to a global frame index (``reference + cut``)."""
        return self._state.cut_to_global(cut_index)

    # ---- images ---------------------------------------------------------
    @property
    def frame_paths(self) -> tuple[str, ...]:
        """Ordered image paths for all global frames as an immutable tuple.

        The order exactly matches global frame indices and :attr:`n_total_images`.  An empty
        tuple is returned when no sequence is loaded.  Plugins may inspect file metadata through
        these paths; pixel access should continue to use :meth:`frame_bgr` and its variants.
        For aligned pairs these remain the original source paths; their raw pixels/dimensions
        may differ from the cropped frames returned by the image helpers.
        """
        sequence = self._state.sequence
        return tuple(sequence.paths) if sequence is not None else ()

    def image_size(self) -> Optional[Tuple[int, int]]:
        """``(height, width)`` of the frames, or ``None`` if no sequence is loaded."""
        return self._state.image_size()

    def frame_bgr(self, global_index: int, *, raw: bool = False) -> np.ndarray:
        """Frame at ``global_index`` as an ``(H, W, 3)`` uint8 **BGR** array (OpenCV order).

        Aligned pairs return the shared crop, in the same coordinates as tracking results.
        The frame is what the tracker and the canvas show: intensity-normalized while the user
        has a normalization set. ``raw=True`` returns the original image.
        """
        sequence = self._require_sequence()
        return (sequence if raw else self._state.frames).load_bgr(global_index)

    def frame_gray(self, global_index: int, *, raw: bool = False) -> np.ndarray:
        """Frame at ``global_index`` as an ``(H, W)`` uint8 grayscale array (normalized like
        :meth:`frame_bgr` unless ``raw``)."""
        sequence = self._require_sequence()
        return (sequence if raw else self._state.frames).load_gray(global_index)

    def frame_rgb(self, global_index: int, *, raw: bool = False) -> np.ndarray:
        """Frame at ``global_index`` as an ``(H, W, 3)`` uint8 **RGB** array (for Qt/matplotlib)."""
        return cv2.cvtColor(self.frame_bgr(global_index, raw=raw), cv2.COLOR_BGR2RGB)

    def alignment_affine(self, global_index: int) -> np.ndarray:
        """Detached read-only 2x2 deformation-restoration matrix C for a global frame.

        Identity for ordinary sequences, the original pair reference, or rigid-only alignment.
        For a destination warped by L=R U (polar rotation/stretch), C=R inv(U) R.T.
        Restore a residual fit with C_current @ F @ inv(C_reference). This restores scale/shear,
        never alignment translation/rotation. Reported axes live in restored, rotation-aligned
        coordinates; map them through inv(C_current) to overlay them on the aligned pixels.
        All frame/track accessors continue to return aligned coordinates.
        """
        from app.core.image_pair import AlignedImagePairSequence

        sequence = self._require_sequence()
        if isinstance(global_index, bool) or not isinstance(global_index, (int, np.integer)) or not 0 <= global_index < len(sequence):
            raise IndexError("Alignment frame index is outside the loaded sequence")
        matrix = sequence.alignment.correction if isinstance(sequence, AlignedImagePairSequence) and global_index == 1 else np.eye(2)
        return _readonly(matrix)

    def _require_sequence(self):
        seq = self._state.sequence
        if seq is None:
            raise RuntimeError("No image sequence is loaded.")
        return seq

    # ---- ROI ------------------------------------------------------------
    @property
    def roi(self):
        """Detached ROI copy, or None; editing it cannot change the host."""
        return deepcopy(self._state.roi)

    @property
    def roi_corners(self) -> List[Tuple[float, float]]:
        """The ROI corner points ``[(x, y), …]`` in image coordinates (empty if no ROI)."""
        roi = self._state.roi
        return list(roi.corners) if roi is not None else []

    def roi_contains(self, x: float, y: float) -> bool:
        """True if image point ``(x, y)`` lies inside a *complete* ROI."""
        roi = self._state.roi
        return bool(roi is not None and roi.contains(x, y))

    def roi_mask(self) -> Optional[np.ndarray]:
        """A filled ``(H, W)`` uint8 (0/255) ROI mask at image resolution, or ``None``."""
        roi = self._state.roi
        size = self._state.image_size()
        if roi is None or not roi.is_complete or size is None:
            return None
        return roi.mask(size[0], size[1])


class PluginEngine:
    """Base class of a plugin's scripting engine: its state and its commands (Qt-free).

    Subclass it in a module that does not import Qt, declare it on the plugin class
    (``ENGINE = MyEngine``) and decorate every state-changing action with ``@command``::

        from app.plugins import Change, PluginEngine, SessionError, command

        class ZoneEngine(PluginEngine):
            \"\"\"Zones: ``session.plugin("zones")``.\"\"\"

            ZONES = "zones"  # this engine's change kind

            def __init__(self, ctx):
                super().__init__(ctx)
                self._zones = []

            @property
            def zones(self):                  # reads: plain methods/properties
                return tuple(self._zones)

            @command
            def add_zone(self, polygon) -> int:   # actions: commands with plain-data arguments
                with self._change(self.ZONES):
                    self._zones.append([tuple(map(float, p)) for p in polygon])
                return len(self._zones) - 1

            def on_session_changed(self, kinds):  # host changes made by others
                if Change.SEQUENCE in kinds and self._zones:
                    with self._change(self.ZONES):
                        self._zones.clear()

    One engine exists per session and plugin; it outlives the plugin's window and is discarded
    only when the plugin's code is unloaded (reload / disable / remove) or the session ends.

    **Commands** (``@command``) change state. A top-level call — from the plugin window, the
    console, a script — is recorded as ``session.plugin('<id>').<name>(...)`` (keyword
    arguments equal to their default are omitted), so arguments must be plain data (numbers,
    strings, paths, lists/tuples/dicts of those, numeric arrays) and must fully determine the
    result: never read the current frame, a widget, or saved preferences inside a command.
    Session commands a command runs are part of it (not recorded separately) and all
    notifications are delivered once, when the outermost command returns. A command that fails
    must raise (``SessionError``/``ValueError``/``OSError`` …) and is not recorded.

    **Events.** Wrap state changes in ``with self._change(KIND):`` (or call ``self._notify(KIND)``
    for derived data); listeners added with :meth:`add_listener` — the plugin window — receive the
    ``frozenset`` of kinds once the outermost command finished.

    **Host changes.** :meth:`on_session_changed` receives the session changes made by anyone
    *but this engine* (the user, a script, another plugin); follow-ups of your own session
    changes belong in the command that made them.

    **Projects.** State that belongs to the analysis (zones, a loaded experiment, its settings)
    is saved with it: return it from :meth:`project_state` and take it back in
    :meth:`restore_project_state`. Changes of it give the analysis unsaved changes.
    """

    def __init__(self, ctx: EngineContext):
        self.ctx = ctx
        self.__after: List[Callable[[frozenset], None]] = []
        self.__before: List[Callable[[frozenset], None]] = []
        self.__pending: set = set()
        self.__unloaded = False

    # ---- host protocol (the @command decorator and the session's registry) -----------------
    def _command_host(self):
        if self.__unloaded:
            raise SessionError(
                f"This {self.ctx.plugin_id!r} engine was unloaded (the plugin was reloaded, "
                f"disabled or removed); use session.plugin({self.ctx.plugin_id!r}) again.")
        return self.ctx.session, f"session.plugin({self.ctx.plugin_id!r})", self

    def _engine_initialized(self) -> bool:
        return hasattr(self, "_PluginEngine__pending")

    def _take_pending(self) -> frozenset:
        kinds, self.__pending = frozenset(self.__pending), set()
        return kinds

    def _has_pending(self) -> bool:
        return bool(self.__pending)

    def _after_listeners(self) -> list:
        return list(self.__after)

    def _unload(self) -> None:
        """Called by the registry: run :meth:`on_unload`, then drop listeners and the context."""
        if self.__unloaded:
            return
        self.__unloaded = True
        try:
            self.on_unload()
        finally:
            self.__after.clear()
            self.__before.clear()
            self.__pending.clear()
            self.ctx.dispose()

    # ---- events (for the plugin window) ----------------------------------------------------
    def add_listener(self, after=None, *, before=None) -> Callable[[], None]:
        """Subscribe to this engine's changes; returns a function that unsubscribes.

        ``after(kinds)`` runs once the outermost command finished; ``before(kinds)`` just before
        a change is applied. ``kinds`` is the ``frozenset`` of the engine's change kinds. A
        plugin window should subscribe through ``ctx.subscribe(engine, callback)``, which
        unsubscribes automatically when the plugin unloads."""
        if after is not None:
            self.__after.append(after)
        if before is not None:
            self.__before.append(before)

        def unsubscribe():
            if after in self.__after:
                self.__after.remove(after)
            if before in self.__before:
                self.__before.remove(before)

        return unsubscribe

    @contextmanager
    def _change(self, *kinds):
        """Context manager wrapping a state change of the engine's own kinds (see the class
        docstring). Nests freely inside commands; listeners hear about it once at the end."""
        kinds = frozenset(kinds)
        session = self.ctx.session
        registry = session.plugins
        for listener in list(self.__before):
            registry._call_listener(self.ctx.plugin_id, listener, kinds)
        session._depth += 1
        try:
            yield
        finally:
            self.__pending |= kinds
            session._depth -= 1
            if session._depth == 0:
                session._flush_events()

    def _notify(self, *kinds) -> None:
        """Tell listeners that data of ``kinds`` changed (e.g. derived data after a host change)."""
        with self._change(*kinds):
            pass

    # ---- hooks -------------------------------------------------------------------------------
    def on_session_changing(self, kinds: frozenset) -> None:
        """Optional: a session change made by someone else is about to be applied."""

    def on_session_changed(self, kinds: frozenset) -> None:
        """Optional: react to session changes made by someone else (see :class:`Change`).

        Runs before the GUI refreshes and before plugin windows hear about the change, so they
        observe an engine that already reacted. Changes made here are not recorded (they are
        consequences, not user actions). An exception is reported, never propagated."""

    def on_unload(self) -> None:
        """Optional: release files, caches or workers when the engine is discarded."""

    # ---- projects ----------------------------------------------------------------------------
    def project_state(self) -> Optional[dict]:
        """Optional: this plugin's state of the active analysis, saved with its project.

        Return a JSON object (a dict of strings, finite numbers, booleans, None, lists and dicts;
        include a version number of your format) or None when there is nothing to save. It is
        stored in the ``.ecmproj`` file — and in the copies that keep inactive analyses and
        unsaved work — and handed to :meth:`restore_project_state` when the analysis is opened
        again. Store what defines your results (zones, files loaded, parameters, steps reached),
        not view state. File paths: also store them relative to something that moves with the
        data (``self.ctx.source_dir``, the images' folder), as the project may be opened
        elsewhere. Keep it fast and free of side effects: the session compares it after each of
        your commands, and a change gives the analysis unsaved changes."""
        return None

    def restore_project_state(self, state: dict) -> None:
        """Optional: install ``state`` (a :meth:`project_state` of the analysis just opened).

        Called when a project or an analysis of the workspace with state for this plugin is
        opened — after :meth:`on_session_changed` reset the engine for the new sequence (the
        session's range, ROI, seeds and result are already the project's) — or when the engine
        is created while such an analysis is active. Not called when there is no saved state
        (the ``SEQUENCE`` reset applies). Validate everything: raise (changing nothing) if the
        state cannot be used — the user is warned and the saved state is kept in the project
        until the engine has state of its own. Never change the session here; wrap your changes
        in ``self._change(...)`` so the window redraws."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: session.plugin({self.ctx.plugin_id!r})>"


class TrackerPlugin:
    """Base class for a plugin. Subclass it and implement :meth:`launch`.

    Declare the package's plugin by assigning ``PLUGIN = YourClass`` in the package
    ``__init__.py`` (the manager also auto-detects a lone ``TrackerPlugin`` subclass).

    Lifecycle: the manager owns your context and returned window. A visible-window relaunch
    re-focuses it. Relaunch after an ordinary close calls launch() again on the same instance
    (return your cached window to keep its state; a different returned window replaces and
    deletes the closed one). Relaunch after the window was deleted disposes the old instance
    and creates a new one. The engine (:attr:`engine`) is NOT tied to the window: it lives as
    long as the session and the loaded plugin code.
    Action-only plugins returning None may receive repeated launch calls on the same instance.

    Minimal example (``plugins/hello/__init__.py``; the window module is imported lazily so the
    package — and its engine — import without Qt)::

        from app.plugins import TrackerPlugin

        from .engine import HelloEngine

        class HelloPlugin(TrackerPlugin):
            API_VERSION = 2
            NAME = "Hello"
            DESCRIPTION = "Reports how many points are tracked."
            ENGINE = HelloEngine  # scripts: session.plugin("hello")

            def launch(self):
                from .window import HelloWindow

                window = HelloWindow(self.ctx, self.engine)
                window.show()
                return window

        PLUGIN = HelloPlugin
    """

    #: SDK version the plugin was written for (see :data:`SUPPORTED_API_VERSIONS`).
    API_VERSION: int = API_VERSION
    #: Display name shown on the side-pane button and in the Plugin Manager.
    NAME: str = "Unnamed Plugin"
    #: One-line description (used as the button's tooltip).
    DESCRIPTION: str = ""
    #: Sort key for the side-pane / Plugin Manager (ascending; ties broken by NAME). Lower floats
    #: to the top. Leave at the default to be ordered after pinned plugins, alphabetically.
    ORDER: int = 100
    #: The plugin's :class:`PluginEngine` subclass (its scriptable state and commands), or None.
    ENGINE: Optional[type] = None

    def __init__(self, ctx):
        self.ctx = ctx

    @property
    def engine(self) -> Optional[PluginEngine]:
        """This plugin's engine in the window's session — the same object scripts reach as
        ``session.plugin(<id>)`` — created on first use; ``None`` if :attr:`ENGINE` is None."""
        engine_cls = type(self).ENGINE
        if engine_cls is None:
            return None
        return self.ctx.session.plugins._attach(self.ctx.plugin_id, engine_cls)

    def launch(self):
        """Build and show the plugin's window; return it (a ``QWidget``) so it stays alive.

        Called on the Qt main thread each time the side-pane button is clicked. Returning ``None``
        is allowed (e.g. for a plugin that just runs an action), but then the plugin is
        responsible for keeping any windows it creates referenced.
        """
        raise NotImplementedError

    def on_unload(self) -> None:
        """Optional: called when plugins are reloaded. Remove overlays / interactions here."""
