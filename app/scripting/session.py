"""The scripting kernel: one object that runs the whole tracking workflow.

A :class:`Session` owns a :class:`~app.models.project_state.ProjectState` and exposes every
workflow step as a plain Python method — open images, set the frame range, define the ROI,
seed points, track, clean up, export, save/load. It is **Qt-free**, so the identical code runs

* headless, in your own program::

      from ecm_tracker import Session
      s = Session()
      s.open_directory(r"C:/data/experiment")
      s.set_roi_rectangle(60, 50, 240, 180)
      s.detect_corners(maxCorners=300)
      s.track()
      s.cleanup(fb_mean=0.5, drop_left_image=True)
      s.export_npy(r"C:/data/experiment/coords.npy")

* inside the GUI, where ``MainWindow`` routes its own toolbar/menu actions through the same
  methods (``window.session``) and the Python console / Script Editor get it as ``session``.

That single path is what makes macro recording exact: while a
:class:`~app.scripting.recorder.Recorder` is attached, each *top-level* command is written out
as the Python call that reproduces it (nested commands and commands issued by signal handlers
are consequences, not user actions, and are not recorded).

Plugins extend the session the same way: ``session.plugin("mts_uniaxial")`` returns that
plugin's *engine* (:class:`~app.plugins.base.PluginEngine`), whose ``@command`` methods share
this module's event batching and recording (recorded as
``session.plugin('mts_uniaxial').set_crop(0, 120)``). See :mod:`app.scripting.plugins`.

A session can hold several analyses (one per experiment folder, project or image pair) and
works on one of them at a time: see :attr:`Session.analyses`, :meth:`Session.open_analysis` and
:mod:`app.scripting.workspace`.

Observers learn about state changes through :meth:`Session.add_listener`; callbacks receive a
``frozenset`` of change kinds (``SEQUENCE``, ``RANGE``, ``FRAME``, ``ROI``, ``SEEDS``,
``RESULT``, ``MASK``, ``PARAMS``, ``DISPLAY``, ``PAIR``, ``PROJECT``, ``WORKSPACE``,
``NORMALIZATION``). ``before`` callbacks run just before
a change is applied (the GUI tears down editors bound to the old state there), ``after``
callbacks once the outermost command has finished. Plugin engines are notified before these
listeners, so the GUI and plugin windows always observe engines that already reacted.

Index convention: every frame index here is **global** (position in the loaded sequence). Arrays
of tracked data are indexed by **cut** index on axis 0 (``0`` = the reference frame); use
:meth:`Session.global_to_cut` / :meth:`Session.cut_to_global` to convert.
"""
from __future__ import annotations

import functools
import inspect
import io
import math
import os
import shutil
import tempfile
import time
import weakref
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from app.core import analysis_flags, meta_project, project_io, renaming, tracker_io, trackers
from app.core.cleanup import Metrics, build_mask, compute_metrics, thresholds_from_filters
from app.core.export import export, export_csv, export_strain
from app.core.feature_detection import regular_grid, shi_tomasi
from app.core.image_pair import (
    AlignedImagePairSequence,
    load_pair_setup,
    pair_from_setup,
    save_pair_setup,
)
from app.core.image_sequence import ImageSequence, discover
from app.core.normalization import DEFAULT_METHOD as DEFAULT_NORMALIZATION_METHOD
from app.core.normalization import UNKNOWN as UNKNOWN_NORMALIZATION
from app.core.normalization import Normalization
from app.core.pair_transform import PairAlignment
from app.core.result import TrackerResult
from app.core.roi import CIRCLE_SEGMENTS, ROI, circle_corners, rectangle_corners
from app.core.tracking import track
from app.models.project_state import (
    MAX_TRACKING_WORKERS,
    ProjectState,
    validate_display,
    validate_grid,
    validate_lk,
    validate_shi_tomasi,
    validate_tracking_method,
)
from app.scripting.workspace import Analysis, AnalysisInfo, file_signature, folder_label, sequence_label

# Change kinds delivered to listeners.
SEQUENCE = "sequence"  # a new sequence replaced everything downstream
RANGE = "range"  # reference/last bounds changed
FRAME = "frame"  # the current (displayed) frame changed
ROI_KIND = "roi"
SEEDS = "seeds"  # reference seed points changed
RESULT = "result"  # tracking result installed or discarded (resets the mask)
MASK = "mask"  # active keep-mask changed on an existing result
PARAMS = "params"  # detection / tracking parameters changed
DISPLAY = "display"  # marker display preferences changed
PAIR = "pair"  # aligned-pair editor settings changed without touching geometry
PROJECT = "project"  # the project file or the saved/unsaved state changed (save, open)
WORKSPACE = "workspace"  # analyses were added, closed, saved or switched (see Session.analyses)
NORMALIZATION = "normalization"  # the intensity normalization was set, changed or removed

# Switching analyses replaces all of this at once.
_ANALYSIS_KINDS = (SEQUENCE, RANGE, FRAME, ROI_KIND, SEEDS, RESULT, MASK, PARAMS, PAIR, PROJECT,
                   WORKSPACE, NORMALIZATION)

# ProgressCb: (done, total) -> True to cancel.
ProgressCb = Callable[[int, int], bool]


@dataclass
class _Loaded:
    """A verified analysis, ready to install (nothing in the session has changed yet)."""

    sequence: ImageSequence
    source_dir: Optional[str]
    path: Optional[str] = None  # the project file it was read from (None: only images)
    manifest: Optional[dict] = None
    bundle: Optional[dict] = None  # the tracker snapshot; authoritative when present
    result: Optional[TrackerResult] = None
    roi: Optional[ROI] = None
    from_scratch: bool = False  # read from the analysis's own scratch copy
    normalization: Optional[Normalization] = None
    tracked_normalization: object = None  # of `result`, see ProjectState


class SessionError(ValueError):
    """A command cannot run in the session's current state (e.g. tracking without seeds)."""


class StaleResultError(SessionError):
    """The tracking inputs changed while tracking ran, so the result was discarded."""


class OperationCancelled(Exception):
    """A long-running command was cancelled through its progress callback."""


def command(_fn=None, *, record: bool = True, coalesce: bool = False):
    """Mark a method as a command: event batching + macro recording.

    Used on :class:`Session` methods and on plugin engine methods
    (:class:`~app.plugins.base.PluginEngine`); both share the session's command depth, so a
    plugin command that runs several session commands produces one consolidated notification.
    Listener notifications are deferred until the outermost command returns, so observers see
    one consistent update. A successful *top-level* call is recorded as Python source (keyword
    arguments equal to the method's defaults and ``progress`` callbacks are left out).
    ``coalesce`` collapses consecutive recordings of the same command into its last call.
    ``record=False`` marks cosmetic or navigation commands that never reach a macro.
    """

    def deco(fn):
        signature = inspect.signature(fn)
        defaults = {
            name: p.default
            for name, p in signature.parameters.items()
            if p.default is not inspect.Parameter.empty
        }

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            # The owning session, the recorded target ("session" or "session.plugin('id')") and
            # the engine whose changes these are (None for the session's own commands).
            session, target, origin = self._command_host()
            # Top-level = no other command running (an engine's bare `_change` block does not
            # count); `_depth` additionally counts change blocks, for notification batching.
            top = session._command_depth == 0
            session._command_depth += 1
            session._depth += 1
            previous_origin = session._origin
            if origin is not None:
                session._origin = origin
            ok = False
            try:
                value = fn(self, *args, **kwargs)
                ok = True
                return value
            finally:
                session._origin = previous_origin
                session._command_depth -= 1
                session._depth -= 1
                if session._depth == 0:
                    if ok and top and record:
                        recorded = {
                            k: v for k, v in kwargs.items()
                            if k != "progress" and not (k in defaults and _same(v, defaults[k]))
                        }
                        session._record(target, fn.__name__, args, recorded, coalesce=coalesce)
                    session._flush_events()

        wrapper.__ecm_command__ = True
        wrapper.__ecm_recorded__ = record
        return wrapper

    return deco(_fn) if _fn is not None else deco


def is_command(member) -> bool:
    """True if ``member`` (a function or bound method) is a ``@command``."""
    return bool(getattr(member, "__ecm_command__", False))


def _same(a, b) -> bool:
    try:
        return bool(a == b) and type(a) is type(b)
    except (TypeError, ValueError):
        return False


def _normal_path(path) -> str:
    """``path`` absolute and normalized for comparison (case-folded on Windows)."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _plain(value):
    """numpy scalar -> Python scalar (the parameter validators only accept Python numbers)."""
    return value.item() if isinstance(value, np.generic) else value


def _normalization_record(tracked):
    """A ``tracked_normalization`` as plain data: a settings dict, None or ``"unknown"``."""
    return tracked if tracked is None or tracked == UNKNOWN_NORMALIZATION else tracked.to_dict()


def _index(value, name: str) -> int:
    value = _plain(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer frame index, got {value!r}")
    return value


def _strict_params(section: str, validator, current: dict, updates: dict) -> dict:
    """Merge ``updates`` over ``current`` and reject unknown keys or out-of-range values.

    The ``validate_*`` helpers silently fall back to defaults for bad persisted input; a script
    must instead fail loudly, so every requested value has to survive validation unchanged.
    """
    unknown = sorted(set(updates) - set(current))
    if unknown:
        raise TypeError(
            f"Unknown {section} parameter(s): {', '.join(unknown)}. "
            f"Valid: {', '.join(current)}"
        )
    updates = {k: _plain(v) for k, v in updates.items()}
    merged = validator({**current, **updates})
    for key, value in updates.items():
        if merged[key] != value or isinstance(merged[key], bool) != isinstance(value, bool):
            raise ValueError(f"Invalid value for {section} parameter {key!r}: {value!r}")
    return merged


def _points(points, name: str) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1 and array.size == 2:
        array = array.reshape(1, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must be a sequence of (x, y) pairs")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


class Session:
    """A complete, scriptable tracking session (see the module docstring for an overview).

    ``Session()`` starts empty with the built-in parameter defaults (independent of the GUI's
    saved preferences, so a script behaves identically on every machine). Pass an existing
    ``ProjectState`` to drive state that something else (the GUI) also displays.

    ``progress_handler``, when set, is a context-manager factory
    ``handler(label, total, delay_ms) -> ProgressCb`` used for long commands (loading,
    tracking) that were not given an explicit ``progress=`` callback.
    """

    #: Rounds of follow-up notifications (listeners issuing commands) before giving up.
    MAX_NOTIFICATION_ROUNDS = 100

    def __init__(self, state: Optional[ProjectState] = None):
        self.state = state if state is not None else ProjectState(use_saved_defaults=False)
        self.progress_handler = None
        self._before: List[Callable[[frozenset], None]] = []
        self._after: List[Callable[[frozenset], None]] = []
        self._depth = 0  # commands + change blocks in progress (notifications wait for 0)
        self._command_depth = 0  # commands in progress (recording: only top-level ones)
        # kind -> ids of the engines that made the change (None: the session itself / the user)
        self._pending: dict = {}
        self._origin = None  # the plugin engine whose command or hook is running, if any
        self._dispatching = False
        self._validating = False
        self._recorder = None
        self._record_suspended = 0
        self._metrics_cache = None
        self._export_cache = None
        self._strain_cache = None
        self._plugins = None  # PluginRegistry, created on first use of `plugins`
        # Plugin id -> the project state (``project_io`` "plugins" entry) of the active analysis
        # that no plugin engine holds: not created yet, unloaded, or failed to restore it. Saved
        # with the project as it is; an engine created later restores its entry.
        self._plugin_states: dict = {}
        # New content was installed: the engines restore their states at the next notification
        # (after their on_session_changed reset), see PluginRegistry._session_changed.
        self._plugins_reinstalled = False
        # The workspace: every open analysis, and the one the live state holds.
        self._analyses: List[Analysis] = []
        self._active: Optional[Analysis] = None
        #: Where inactive analyses keep their data: a callable returning a directory (the GUI's
        #: crash-recovery folder), or None for a private temporary directory that is removed
        #: when the session is garbage collected or Python exits.
        self.storage_dir: Optional[Callable[[], str]] = None
        self._temporary_storage = None
        self._transitioning = 0  # an analysis is being parked / installed (see _transition)
        # The meta project the workspace was last opened from or saved to (see
        # open_meta_project), the analyses it listed then (their uids: a reference may change,
        # see _meta_ref) and the entries of it that could not be found (kept when it is saved
        # again).
        self._meta_project_path: Optional[str] = None
        self._meta_uids: Optional[List[str]] = None
        self._meta_missing: List[str] = []

    def _command_host(self):
        """``(session, recorded target, origin)`` for the ``@command`` decorator."""
        return self, "session", None

    # ==================================================================== events
    def add_listener(self, after=None, *, before=None) -> Callable[[], None]:
        """Subscribe to state changes; returns a function that unsubscribes.

        ``after(kinds)`` runs once the outermost command finished; ``before(kinds)`` runs just
        before each change is applied. ``kinds`` is a ``frozenset`` of change-kind strings."""
        if after is not None:
            self._after.append(after)
        if before is not None:
            self._before.append(before)

        def unsubscribe():
            if after in self._after:
                self._after.remove(after)
            if before in self._before:
                self._before.remove(before)

        return unsubscribe

    @contextmanager
    def _change(self, *kinds):
        kinds = frozenset(kinds)
        origin = self._origin
        if self._plugins is not None:
            self._plugins._session_changing(kinds, origin)
        for listener in list(self._before):
            listener(kinds)
        self._depth += 1
        try:
            yield
        finally:
            key = None if origin is None else id(origin)
            for kind in kinds:
                self._pending.setdefault(kind, set()).add(key)
            self._depth -= 1
            if self._depth == 0:
                self._flush_events()

    def _flush_events(self) -> None:
        """Deliver pending notifications: plugin engines first, then the listeners, then the
        engines' own events (to plugin windows). Repeats while listeners issue further commands."""
        if self._dispatching:
            return
        error = None
        rounds = 0
        while self._pending or (self._plugins is not None and self._plugins._has_pending()):
            rounds += 1
            if rounds > self.MAX_NOTIFICATION_ROUNDS:
                self._pending = {}
                if self._plugins is not None:
                    self._plugins._discard_pending()
                raise RuntimeError("State-change notifications did not settle: listeners keep "
                                   "changing the state they are notified about.")
            pending, self._pending = self._pending, {}
            self._dispatching = True
            try:
                if pending:
                    kinds = frozenset(pending)
                    restore, self._plugins_reinstalled = self._plugins_reinstalled, False
                    if self._plugins is not None:
                        self._plugins._session_changed(pending, restore)  # isolates plugin failures
                    for listener in list(self._after):
                        try:
                            listener(kinds)
                        except Exception as exc:  # deliver to every listener, re-raise the first failure
                            error = error or exc
                if self._plugins is not None:
                    self._plugins._flush_engine_events()
            finally:
                self._dispatching = False
        if error is not None:
            raise error

    # =================================================================== plugins
    @property
    def plugins(self):
        """The plugins' scripting engines: ``session.plugins.ids()``, ``session.plugins.mts_uniaxial``.

        See :meth:`plugin` (the form macros record) and :mod:`app.scripting.plugins`."""
        if self._plugins is None:
            from app.scripting.plugins import PluginRegistry

            self._plugins = PluginRegistry(self)
        return self._plugins

    def plugin(self, plugin_id: str):
        """The scripting engine of plugin ``plugin_id`` (its folder name), created on first use.

        Engines own a plugin's workflow state; their commands are recorded as
        ``session.plugin('<id>').<command>(...)``. The plugin window and scripts share one
        engine, so a command typed here updates an open plugin window and vice versa.
        Raises :class:`SessionError` for an unknown, disabled or broken plugin, or one without
        a scripting engine. ``session.plugins.ids()`` lists the scriptable plugins."""
        return self.plugins.get(plugin_id)

    def _plugin_project_states(self) -> dict:
        """The ``plugins`` entry of the active analysis's project: every engine's project state,
        and the states no engine holds. SessionError if an engine cannot provide its state."""
        states = dict(self._plugin_states)
        if self._plugins is not None:
            states.update(self._plugins._project_states())
        return states

    def _plugin_state_changed(self, engine) -> None:
        """The registry noticed that ``engine``'s project state changed (during notification):
        like a parameter change, the analysis now differs from its project file."""
        previous, self._origin = self._origin, engine
        try:
            with self._change(PROJECT):
                self.state.touch_plugin_state()
        finally:
            self._origin = previous

    def _plugin_state_outside_trackers(self) -> bool:
        """Whether the analysis holds plugin project state that a tracker file cannot store:
        the state of any plugin except the one whose command is running (an engine that writes
        a tracker file as part of its own saved record, like MTS Uniaxial, persists its state
        itself). Such an analysis is not saved by writing or loading a tracker file."""
        try:
            states = self._plugin_project_states()
        except SessionError:
            return True  # a state that cannot be read cannot be known to be saved
        owner = None
        if self._origin is not None and self._plugins is not None:
            owner = next((plugin_id for plugin_id, engine in self._plugins._engines.items()
                          if engine is self._origin), None)
        return any(plugin_id != owner for plugin_id in states)

    def _mark_saved(self) -> None:
        """The live state is the saved one now, the plugins' states as they are included (an
        engine change made before, in the same command, is no unsaved change)."""
        self.state.mark_saved()
        if self._plugins is not None:
            self._plugins._rebase()

    # ================================================================= recording
    def start_recording(self, recorder=None):
        """Attach a :class:`~app.scripting.recorder.Recorder` (a new one by default) and
        return it. Every top-level command from now on is recorded as Python source."""
        from app.scripting.recorder import Recorder

        self._recorder = recorder if recorder is not None else Recorder()
        return self._recorder

    def stop_recording(self):
        """Detach and return the active recorder (``None`` if not recording).
        ``recorder.script()`` is the runnable macro."""
        recorder, self._recorder = self._recorder, None
        return recorder

    @property
    def recorder(self):
        """The active recorder, or ``None``."""
        return self._recorder

    @property
    def is_recording(self) -> bool:
        return self._recorder is not None

    @contextmanager
    def suspend_recording(self):
        """Commands issued inside this block are not recorded (used while the console or a
        script runs: their *source* is recorded instead of the commands it expands to)."""
        self._record_suspended += 1
        try:
            yield
        finally:
            self._record_suspended -= 1

    def _can_record(self) -> bool:
        return self._recorder is not None and not self._record_suspended and not self._dispatching

    def _record(self, target, name, args=(), kwargs=None, *, coalesce=False) -> None:
        if self._can_record():
            self._recorder.record_call(target, name, args, kwargs, coalesce=coalesce)

    def record_command(self, target: str, name: str, *args, **kwargs) -> None:
        """Record ``target.name(*args, **kwargs)`` as if a top-level command had run.

        For front ends that perform an action through lower-level calls (e.g. the GUI's pair
        alignment editor, or launching a plugin as ``app.launch_plugin(...)``)."""
        if self._command_depth == 0:
            self._record(target, name, args, kwargs)

    # ============================================================ read-only view
    @property
    def revision(self) -> int:
        """Monotonic version of the scientific state (navigation does not change it)."""
        return self.state.revision

    @property
    def has_sequence(self) -> bool:
        return self.state.has_sequence

    @property
    def n_images(self) -> int:
        """Number of frames in the loaded sequence (0 if none)."""
        return self.state.total_images

    @property
    def frame_paths(self) -> Tuple[str, ...]:
        """Ordered source image paths; index = global frame index."""
        sequence = self.state.sequence
        return tuple(sequence.paths) if sequence is not None else ()

    @property
    def source_dir(self) -> Optional[str]:
        return self.state.source_dir

    @property
    def project_path(self) -> Optional[str]:
        """The ``.ecmproj`` file the session was opened from or last saved to (None: untitled)."""
        return self.state.project_path

    @property
    def busy(self) -> bool:
        """True while a command runs (e.g. tracking, whose progress dialog pumps GUI events)."""
        return self._depth > 0

    @property
    def has_unsaved_changes(self) -> bool:
        """True when seed points or a tracking result differ from the last save or load of a
        project or tracker file."""
        return self.state.has_unsaved_changes

    @property
    def is_image_pair(self) -> bool:
        return isinstance(self.state.sequence, AlignedImagePairSequence)

    @property
    def pair_alignment(self) -> Optional[dict]:
        """The aligned pair's alignment as keyword arguments, or ``None`` for a plain sequence."""
        if not self.is_image_pair:
            return None
        return self.state.sequence.alignment.metadata()

    @property
    def reference_index(self) -> int:
        return self.state.reference_index

    @property
    def last_index(self) -> int:
        return self.state.last_index

    @property
    def current_index(self) -> int:
        return self.state.current_index

    @property
    def n_range_frames(self) -> int:
        """Frames in the reference..last range (both inclusive); 0 without a sequence."""
        return self.state.n_cut if self.has_sequence else 0

    def global_to_cut(self, global_index: int) -> int:
        return self.state.global_to_cut(global_index)

    def cut_to_global(self, cut_index: int) -> int:
        return self.state.cut_to_global(cut_index)

    def image_size(self) -> Optional[Tuple[int, int]]:
        """``(height, width)`` of the frames, or ``None`` without a sequence."""
        return self.state.image_size()

    def frame(self, index: int, *, raw: bool = False) -> np.ndarray:
        """Frame at global ``index`` as a read-only ``(H, W, 3)`` uint8 **BGR** array: what the
        tracker sees, i.e. intensity-normalized while a :attr:`normalization` is set.
        ``raw=True`` returns the original image."""
        return self._frames(raw).load_bgr(_index(index, "index"))

    def frame_gray(self, index: int, *, raw: bool = False) -> np.ndarray:
        """Frame at global ``index`` as an ``(H, W)`` uint8 grayscale array (normalized like
        :meth:`frame` unless ``raw``)."""
        return self._frames(raw).load_gray(_index(index, "index"))

    def _frames(self, raw: bool = False):
        sequence = self._require_sequence()
        return sequence if raw else self.state.frames

    @property
    def normalization(self) -> Optional[dict]:
        """The intensity normalization as a detached dict (``region`` = ``[x, y, width,
        height]``, ``method``, ``strength``, ``low``, ``high``), or ``None`` when the tracker
        reads the original images. See :meth:`set_normalization`."""
        current = self.state.normalization
        return None if current is None else current.to_dict()

    @property
    def normalization_stale(self) -> bool:
        """True when the tracking result was computed with other normalization settings than
        the current ones (run :meth:`track` again to bring it up to date)."""
        return self.state.normalization_stale

    def normalization_lut(self, index: int) -> Optional[np.ndarray]:
        """The ``(256,)`` uint8 lookup table the normalization applies to global frame
        ``index`` (the identity for the reference frame); ``None`` without a normalization."""
        self._require_sequence()
        index = _index(index, "index")
        if not 0 <= index < self.state.total_images:
            raise IndexError(f"Frame index {index} is outside 0..{self.state.total_images - 1}")
        if self.state.normalization is None:
            return None
        return self.state.frames.lut(index).copy()

    @property
    def roi(self) -> Optional[ROI]:
        """A detached copy of the ROI (editing it does not change the session), or ``None``."""
        return deepcopy(self.state.roi)

    @property
    def roi_corners(self) -> List[Tuple[float, float]]:
        roi = self.state.roi
        return list(roi.corners) if roi is not None else []

    @property
    def seeds(self) -> Optional[np.ndarray]:
        """Copy of the ``(N, 2)`` float32 reference-frame seed points, or ``None``."""
        features = self.state.features
        return None if features is None else np.array(features, copy=True)

    @property
    def n_seeds(self) -> int:
        features = self.state.features
        return 0 if features is None else len(features)

    @property
    def corner_params(self) -> dict:
        """Shi-Tomasi / Harris parameters (copy) used by :meth:`detect_corners`."""
        return dict(self.state.shi_tomasi_params)

    @property
    def grid_params(self) -> dict:
        return dict(self.state.grid_params)

    @property
    def tracking_method(self) -> str:
        """Id of the tracking algorithm :meth:`track` uses (``"lk"``: pyramidal Lucas-Kanade)."""
        return self.state.tracking_method

    @property
    def tracking_methods(self) -> List[str]:
        """Ids of the available tracking algorithms (:mod:`app.core.trackers`)."""
        return [algorithm.id for algorithm in trackers.available()]

    @property
    def tracking_params(self) -> dict:
        """Parameters (copy) of the selected tracking algorithm."""
        return dict(self.state.tracking_params)

    @property
    def lk_params(self) -> dict:
        """Lucas-Kanade parameters (copy), used by :meth:`track` while ``"lk"`` is selected."""
        return dict(self.state.lk_params)

    @property
    def tracking_workers(self) -> int:
        """Worker processes :meth:`track` may use (0 = automatic); see
        :meth:`set_tracking_workers`."""
        return self.state.tracking_workers

    @property
    def display_params(self) -> dict:
        return dict(self.state.display_params)

    @property
    def result(self) -> Optional[TrackerResult]:
        """The immutable raw :class:`TrackerResult` (all points, cut-indexed), or ``None``."""
        return self.state.result

    @property
    def has_result(self) -> bool:
        return self.state.result is not None

    @property
    def n_points(self) -> int:
        """Total tracked points P (before cleanup); 0 without a result."""
        return self.state.result.n_points if self.has_result else 0

    @property
    def active_mask(self) -> Optional[np.ndarray]:
        """Copy of the ``(P,)`` keep-mask (True = survived cleanup), or ``None``."""
        mask = self.state.active_mask
        return None if mask is None else mask.copy()

    @property
    def n_active(self) -> int:
        mask = self.state.active_mask
        return int(mask.sum()) if mask is not None else 0

    @property
    def can_undo_cleanup(self) -> bool:
        return bool(self.state.undo_stack)

    def point_ids(self, active_only: bool = True) -> np.ndarray:
        """Column indices (into all P points) matching :meth:`coords`' point axis."""
        result = self._require_result()
        ids = np.arange(result.n_points)
        return ids[self.state.active_mask] if active_only else ids

    def frame_indices(self) -> np.ndarray:
        """Global frame index of each row of :meth:`coords` (``reference .. last``)."""
        result = self._require_result()
        return np.arange(result.reference_index, result.last_index + 1)

    def coords(self, active_only: bool = True) -> np.ndarray:
        """Forward-tracked ``(frames, points, 2)`` float32 ``(x, y)`` coordinates (a copy).

        Axis 0 is the cut index (row 0 = reference frame). Positions where a track has failed are
        frozen at the last valid location; check :meth:`valid` before using them."""
        return np.array(self._require_result().coords_fw[:, self.point_ids(active_only)])

    def valid(self, active_only: bool = True) -> np.ndarray:
        """``(frames, points)`` bool: True where the forward track was valid."""
        return self._require_result().status_fw[:, self.point_ids(active_only)].astype(bool)

    def recovered(self, active_only: bool = True) -> np.ndarray:
        """``(frames, points)`` bool: True where a valid forward position was found again after
        the point had been lost (tracking with ``recover=True``; all False otherwise). Such a
        position is matched against the point's own reference window like any other. With
        recovered entries :meth:`valid` is not cumulative: a point can be invalid on some
        frames and valid again later."""
        return np.array(self._require_result().recovered_fw[:, self.point_ids(active_only)])

    def metrics(self) -> Metrics:
        """Per-point quality metrics of the current result (cached; see ``app.core.cleanup``)."""
        result = self._require_result()
        roi_key = tuple(self.roi_corners)
        cached = self._metrics_cache
        if cached is None or cached[0] is not result or cached[1] != roi_key:
            self._metrics_cache = (result, roi_key, compute_metrics(result, self.state.roi, self.image_size()))
        return self._metrics_cache[2]

    def strain(self, radius: Optional[float] = None, active_only: bool = True):
        """The full-field strain of the tracked points: a
        :class:`~app.core.strain.StrainField` (cached).

        At every point and frame a local deformation gradient ``F`` is fitted to the points
        whose reference position lies within ``radius`` px (the strain window; ``None`` = 2.5
        times the typical point spacing). ``field.exx`` / ``eyy`` / ``exy`` (Green-Lagrange),
        ``e1`` / ``e2`` (principal stretch - 1), ``F`` and more are ``(frames, points)`` arrays
        aligned with :meth:`coords` and :meth:`point_ids`; row 0 is the reference frame. They
        are NaN where a point is not validly tracked or has fewer than 6 valid points in its
        window. With ``active_only`` (default) removed points get no strain and do not
        influence the strain of the points around them."""
        from app.core.strain import strain_field  # deferred: needs scipy

        result = self._require_result()
        key = (self.state.revision, float(radius) if radius else None, bool(active_only))
        cached = self._strain_cache
        if cached is None or cached[0] is not result or cached[1] != key:
            ids = self.point_ids(active_only)
            if ids.size < 2:
                raise SessionError("Strain needs at least two tracked points.")
            field = strain_field(result.coords_fw[:, ids], result.status_fw[:, ids].astype(bool), radius)
            self._strain_cache = (result, key, field)
        return self._strain_cache[2]

    def cleanup_mask(self, **filters) -> np.ndarray:
        """The ``(P,)`` keep-mask :meth:`cleanup` would AND into the active mask, without
        applying it. Filters are as for :meth:`cleanup`."""
        return build_mask(self.metrics(), thresholds_from_filters(**filters))

    def exportable_mask(self) -> Optional[np.ndarray]:
        """Active points that stayed valid on every frame of the tracked range (what the
        exports write), or ``None`` without a result."""
        result, active = self.state.result, self.state.active_mask
        if result is None or active is None:
            return None
        if self._export_cache is None or self._export_cache[0] is not result:
            self._export_cache = (result, np.all(result.status_fw == 1, axis=0))
        return active & self._export_cache[1]

    def summary(self) -> str:
        """A human-readable multi-line description of the session state."""
        s = self.state
        lines = ["ECM Tracker session"]
        if not s.has_sequence:
            lines.append("  sequence : none loaded")
        else:
            h, w = self.image_size()
            kind = "image pair" if self.is_image_pair else "frames"
            lines.append(f"  sequence : {s.total_images} {kind} ({w}x{h} px) from {s.source_dir}")
            lines.append(
                f"  range    : reference {s.reference_index} -> last {s.last_index} "
                f"({s.n_cut} frames), current {s.current_index}"
            )
        roi = s.roi
        lines.append(f"  ROI      : {len(roi.corners)} corners" if roi is not None and roi.is_complete
                     else "  ROI      : none")
        lines.append(f"  seeds    : {self.n_seeds}")
        if s.normalization is not None:
            n = s.normalization
            x, y, w, h = n.region
            lines.append(f"  normalize: {n.method}, strength {n.strength:g}, region {w}x{h} px "
                         f"at ({x}, {y})"
                         + (" (the tracking result predates it)" if s.normalization_stale else ""))
        if s.result is not None:
            lines.append(
                f"  tracking : {s.result.n_points} points x {s.result.n_frames} frames, "
                f"{self.n_active} active, {int(self.exportable_mask().sum())} exportable"
                + (f", {int(s.result.recovered_fw.sum())} positions recovered"
                   if s.result.recovered_fw.any() else "")
            )
        else:
            lines.append("  tracking : none")
        if len(self._analyses) > 1:
            active = self.active_analysis
            lines.append(f"  analyses : {len(self._analyses)} open"
                         + (f", this is #{active}" if active is not None else ", none active"))
        if self._plugins is not None and self._plugins.loaded():
            lines.append(f"  plugins  : {', '.join(self._plugins.loaded())} (engines in use)")
        lines.append(f"  recording: {'on' if self.is_recording else 'off'}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        s = self.state
        if not s.has_sequence:
            return "<Session: no sequence loaded>"
        parts = [f"{s.total_images} frames", f"range {s.reference_index}..{s.last_index}"]
        if s.roi is not None and s.roi.is_complete:
            parts.append("ROI")
        parts.append(f"{self.n_seeds} seeds")
        if s.result is not None:
            parts.append(f"tracked {self.n_active}/{s.result.n_points} active")
        return f"<Session: {', '.join(parts)}>"

    __str__ = summary

    # ====================================================================== guards
    def _require_sequence(self):
        if self.state.sequence is None:
            raise SessionError("No image sequence is loaded. Use open_directory() first.")
        return self.state.sequence

    def _require_roi(self) -> ROI:
        self._require_sequence()
        roi = self.state.roi
        if roi is None or not roi.is_complete:
            raise SessionError("Define a complete ROI first (set_roi / set_roi_rectangle / set_roi_circle).")
        return roi

    def _require_result(self) -> TrackerResult:
        if self.state.result is None:
            raise SessionError("No tracking result. Run track() first.")
        return self.state.result

    def _require_pair(self) -> AlignedImagePairSequence:
        sequence = self._require_sequence()
        if not isinstance(sequence, AlignedImagePairSequence):
            raise SessionError("The loaded sequence is not an aligned image pair.")
        return sequence

    def _discard_result(self) -> None:
        """Drop the result and everything derived from it (call inside a RESULT change)."""
        self.state.result = None
        self.state.active_mask = None
        self.state.undo_stack = []
        self.state.tracked_normalization = UNKNOWN_NORMALIZATION

    def _result_kinds(self):
        return (RESULT,) if self.state.result is not None else ()

    def _progress(self, label: str, total: int, delay_ms: int, override):
        if override is not None:
            return nullcontext(override)
        if self.progress_handler is None:
            return nullcontext(None)
        return self.progress_handler(label, total, delay_ms)

    # ============================================================ sequence loading
    @command
    def open_directory(self, path, *, new_analysis: bool = False,
                       progress: Optional[ProgressCb] = None) -> int:
        """Load every supported image in folder ``path`` (natural filename order).
        Returns the number of frames. Resets ROI, seeds and tracking.

        Like every ``open_*`` command, this replaces the active analysis's content;
        ``new_analysis=True`` adds it as a new analysis instead (the current one stays open, see
        :meth:`open_analysis`, which also opens a project kept in the folder)."""
        path = os.fspath(path)
        paths = discover(path)
        if not paths:
            raise SessionError(f"No supported images were found in {path}")
        return self.load_sequence(paths, path, new_analysis=new_analysis, progress=progress)

    @command
    def open_files(self, paths: Sequence, *, new_analysis: bool = False,
                   progress: Optional[ProgressCb] = None) -> int:
        """Load the given image files, sorted in natural filename order."""
        files = discover([os.fspath(p) for p in paths])
        if not files:
            raise SessionError("None of the given files is a supported image.")
        return self.load_sequence(files, os.path.dirname(files[0]), new_analysis=new_analysis,
                                  progress=progress)

    @command
    def load_sequence(self, paths: Sequence, source_dir=None, *, new_analysis: bool = False,
                      progress: Optional[ProgressCb] = None) -> int:
        """Load an explicit, pre-ordered list of image paths (order is kept verbatim).

        Every frame is decoded and checked for a common size before anything changes, so a
        failed load leaves the session untouched. Returns the number of frames."""
        paths = [os.fspath(p) for p in paths]
        if not paths:
            raise SessionError("load_sequence() needs at least one image path.")
        sequence = ImageSequence(paths)
        if source_dir is None:
            source_dir = os.path.dirname(os.path.abspath(paths[0]))
        self.adopt_sequence(sequence, os.fspath(source_dir), new_analysis=new_analysis,
                            progress=progress)
        return len(sequence)

    @command(record=False)
    def adopt_sequence(self, sequence: ImageSequence, source_dir=None, *, setup_path=None,
                       new_analysis: bool = False, progress: Optional[ProgressCb] = None) -> None:
        """Install an already-constructed sequence object (validated first if needed).

        It replaces the active analysis's content, or with ``new_analysis`` becomes a new
        analysis of the workspace. Low-level entry for front ends and plugins that build their
        own sequence; not recorded (record the high-level command that produced the sequence
        instead)."""
        if sequence.fingerprint is None:
            self.validate_sequence(sequence, progress)
        current = self._active_entry()
        with self._change(SEQUENCE, WORKSPACE), self._transition():
            if current is not None and new_analysis:
                self._park(current)  # raises (changing nothing) if it cannot be stored
                self._active = None
                try:
                    self._install_sequence(sequence, source_dir, setup_path)
                except BaseException:
                    self._unload_live()  # the parked analysis is safe; none is half installed
                    raise
            else:
                self._install_sequence(sequence, source_dir, setup_path)
                if current is not None:
                    # Its content was replaced: an old scratch copy and what it was opened as
                    # no longer describe it.
                    self._drop_scratch(current)
                    current.origin = current.copy_of = current.error = current.saved_state = None
                    current.recovered = False
            if self._active is None:
                self._active = Analysis()
                self._analyses.append(self._active)

    def _install_sequence(self, sequence, source_dir, setup_path=None) -> None:
        with self._change(SEQUENCE):
            self.state.load_sequence(sequence, source_dir)
            self.state.pair_setup_path = setup_path
            self._metrics_cache = self._export_cache = self._strain_cache = None  # hold on to the old result
            self._plugin_states = {}  # new content: its project (_apply_loaded) may bring some
            self._plugins_reinstalled = True

    def validate_sequence(self, sequence, progress: Optional[ProgressCb] = None) -> None:
        """Decode and fingerprint every frame of ``sequence`` (no state change). Raises
        :class:`OperationCancelled` if the progress callback cancels."""
        if self._validating:
            raise RuntimeError("An image sequence is already being validated.")
        self._validating = True
        try:
            with self._progress("Validating images...", len(sequence), 500, progress) as cb:
                valid = sequence.validate_all(cb)
        finally:
            self._validating = False
        if not valid:
            raise OperationCancelled("Image loading cancelled.")

    @command
    def open_image_pair(self, reference_path, destination_path, *, new_analysis: bool = False,
                        **alignment) -> None:
        """Load two images as an aligned pair (frame 0 = reference, 1 = destination).

        ``alignment`` keywords build a :class:`~app.core.pair_transform.PairAlignment`
        (``translation=(dx, dy)``, ``mode``, ``scale``, ``affine_stretch``,
        ``rotation_enabled``, ``angle_degrees``); unspecified fields keep their defaults."""
        paths = [os.fspath(reference_path), os.fspath(destination_path)]
        sequence = AlignedImagePairSequence(paths, alignment=PairAlignment(**alignment))
        self.validate_sequence(sequence, None)
        sequence.source_bgr(0)
        sequence.source_bgr(1)
        self.adopt_sequence(sequence, os.path.dirname(sequence.paths[0]), new_analysis=new_analysis)

    @command
    def set_pair_alignment(self, **alignment) -> None:
        """Re-align the loaded image pair (same keywords as :meth:`open_image_pair`).

        A geometry change re-crops the pair and resets ROI, seeds and tracking; a change of
        editor-only presets keeps everything."""
        sequence = self._require_pair()
        new = PairAlignment(**alignment)
        if new.same_geometry(sequence.alignment):
            if new != sequence.alignment:
                with self._change(PAIR):
                    self.state.sequence = sequence.with_editor_settings(new)
                    self.state.touch_settings()
            return
        candidate = sequence.with_alignment(new)
        self.validate_sequence(candidate, None)
        candidate.source_bgr(0)
        candidate.source_bgr(1)
        self.adopt_sequence(candidate, os.path.dirname(sequence.paths[0]),
                            setup_path=self.state.pair_setup_path)

    @command
    def open_pair_setup(self, path, *, new_analysis: bool = False) -> None:
        """Load an image pair from a saved ``.ecmpair.json`` setup (sources are re-verified)."""
        sequence = load_pair_setup(path)
        self.adopt_sequence(sequence, os.path.dirname(sequence.paths[0]),
                            setup_path=os.path.abspath(os.fspath(path)), new_analysis=new_analysis)

    @command
    def save_pair_setup(self, path) -> str:
        """Save the aligned pair's geometry to ``path`` (``.ecmpair.json``); returns the path."""
        sequence = self._require_pair()
        with self._change(PAIR):
            self.state.pair_setup_path = save_pair_setup(path, sequence)
        return self.state.pair_setup_path

    # ============================================================== frame range
    @command
    def set_frame_range(self, reference: Optional[int] = None, last: Optional[int] = None) -> None:
        """Set the tracked range ``reference .. last`` (global indices; ``None`` keeps a bound).

        Moving the reference clears the ROI and seeds (they live on the reference frame); any
        change of the range discards the tracking result."""
        s = self.state
        self._require_sequence()
        reference = s.reference_index if reference is None else _index(reference, "reference")
        last = s.last_index if last is None else _index(last, "last")
        if not 0 <= reference <= last < s.total_images:
            raise IndexError(
                f"Frame range must satisfy 0 <= reference <= last < {s.total_images}; "
                f"got reference={reference}, last={last}"
            )
        if (reference, last) == (s.reference_index, s.last_index):
            return
        ref_changed = reference != s.reference_index
        kinds = [RANGE, *self._result_kinds()]
        if ref_changed:
            kinds += [ROI_KIND, SEEDS]
        with self._change(*kinds):
            s.reference_index, s.last_index = reference, last
            self._discard_result()
            if ref_changed:
                s.roi = s.features = None
            s.touch()

    @command(record=False)
    def set_current_frame(self, index: int) -> None:
        """Show global frame ``index`` (display/navigation only; not recorded)."""
        index = _index(index, "index")
        self._require_sequence()
        if not 0 <= index < self.state.total_images:
            raise IndexError(f"Frame index {index} is outside 0..{self.state.total_images - 1}")
        with self._change(FRAME):
            self.state.set_current(index)

    # ======================================================================= ROI
    @command
    def set_roi(self, corners: Sequence[Tuple[float, float]]) -> None:
        """Set a polygonal ROI from ``[(x, y), ...]`` image coordinates (>= 3 corners).
        Discards an existing tracking result; seed points are kept."""
        self._require_sequence()
        array = _points(corners, "ROI corners")
        if len(array) < ROI.MIN_CORNERS:
            raise ValueError(f"An ROI needs at least {ROI.MIN_CORNERS} corners")
        with self._change(ROI_KIND, *self._result_kinds()):
            self._discard_result()
            self.state.roi = ROI([(float(x), float(y)) for x, y in array])
            self.state.touch()

    @command
    def set_roi_rectangle(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Rectangular ROI spanned by the opposite corners ``(x0, y0)`` and ``(x1, y1)``."""
        x0, y0, x1, y1 = (float(_plain(v)) for v in (x0, y0, x1, y1))
        if x0 == x1 or y0 == y1:
            raise ValueError("A rectangle ROI needs a non-zero width and height")
        self.set_roi(rectangle_corners(x0, y0, x1, y1))

    @command
    def set_roi_circle(self, cx: float, cy: float, radius: float, segments: int = CIRCLE_SEGMENTS) -> None:
        """Circular ROI (a ``segments``-gon) centred on ``(cx, cy)``."""
        cx, cy, radius = (float(_plain(v)) for v in (cx, cy, radius))
        segments = _index(segments, "segments")
        if not (radius > 0 and math.isfinite(radius)) or segments < ROI.MIN_CORNERS:
            raise ValueError("A circle ROI needs a positive radius and at least 3 segments")
        self.set_roi(circle_corners(cx, cy, radius, segments))

    @command
    def clear_roi(self) -> None:
        """Remove the ROI and the seed points (and any tracking result)."""
        self._require_sequence()
        with self._change(ROI_KIND, SEEDS, *self._result_kinds()):
            self._discard_result()
            self.state.roi = None
            self.state.features = None
            self.state.touch()

    # ================================================================ parameters
    @command
    def set_corner_params(self, **params) -> dict:
        """Update Shi-Tomasi parameters (``maxCorners``, ``qualityLevel``, ``minDistance``,
        ``blockSize``, ``useHarrisDetector``, ``k``). Returns the full parameter set."""
        merged = _strict_params("corner", validate_shi_tomasi, self.state.shi_tomasi_params, params)
        if merged != self.state.shi_tomasi_params:
            with self._change(PARAMS):
                self.state.shi_tomasi_params = merged
                self.state.touch_settings()
        return dict(merged)

    @command
    def set_grid_params(self, **params) -> dict:
        """Update the regular-grid spacing (``spacing_x``, ``spacing_y`` in px)."""
        merged = _strict_params("grid", validate_grid, self.state.grid_params, params)
        if merged != self.state.grid_params:
            with self._change(PARAMS):
                self.state.grid_params = merged
                self.state.touch_settings()
        return dict(merged)

    def _update_tracking(self, method: str, params: dict, *, select: bool) -> dict:
        algorithm = trackers.get(method)
        current = self.state.tracking_params_for(algorithm.id)
        merged = _strict_params(algorithm.label or algorithm.id, algorithm.validate, current, params)
        if merged != current or (select and algorithm.id != self.state.tracking_method):
            with self._change(PARAMS):
                if select:
                    self.state.tracking_method = algorithm.id
                self.state.tracking_param_sets[algorithm.id] = merged
                self.state.touch_settings()
        return dict(merged)

    @command
    def set_tracking_method(self, method: str, **params) -> dict:
        """Select the tracking algorithm (one of :attr:`tracking_methods`) and update any of its
        parameters given as keywords. Returns the algorithm's full parameter set."""
        return self._update_tracking(method, params, select=True)

    @command
    def set_tracking_params(self, **params) -> dict:
        """Update parameters of the selected tracking algorithm; returns its full set."""
        return self._update_tracking(self.state.tracking_method, params, select=False)

    @command
    def set_lk_params(self, **params) -> dict:
        """Update Lucas-Kanade parameters (``reference`` 0 fixed / 2 incremental, ``win_size``,
        ``max_level``, ``max_iter``, ``epsilon``, ``flags`` 0/8, ``min_eig_threshold``),
        whichever algorithm is selected."""
        return self._update_tracking("lk", params, select=False)

    @command(record=False)
    def set_tracking_workers(self, workers: int) -> int:
        """Set how many worker processes :meth:`track` may use for the algorithms that track
        every point independently (``"lk_affine"``, ``"dic"``): 0 = automatic (half the CPU
        cores, at most 8), 1 = none. Returns the value.

        This only changes how long tracking takes, never its result, so it is a preference of
        the machine: it is not recorded in macros and not saved in projects."""
        if (isinstance(workers, bool) or not isinstance(workers, int)
                or not 0 <= workers <= MAX_TRACKING_WORKERS):
            raise ValueError(f"workers must be an integer in 0..{MAX_TRACKING_WORKERS} (0 = automatic)")
        self.state.tracking_workers = workers
        return workers

    @command(record=False)
    def set_display_params(self, **params) -> dict:
        """Update marker display preferences (``show_markers``, ``marker_size``,
        ``marker_opacity``, ``show_window_box``, ``show_roi``; ``color_by`` = ``"uniform"``,
        ``"fb_error"``, ``"displacement"`` or a local strain (``"exx"``, ``"eyy"``, ``"exy"``,
        ``"e1"``, ``"e2"``: see :meth:`strain`) with its ``strain_radius`` in px (0 =
        automatic) and ``strain_map`` (fill the area between the points); ``trail`` =
        ``"none"``, ``"previous"`` or ``"full"``; ``show_vectors`` and their ``vector_scale``).
        Cosmetic; not recorded."""
        merged = _strict_params("display", validate_display, self.state.display_params, params)
        if merged != self.state.display_params:
            with self._change(DISPLAY):
                self.state.display_params = merged
        return dict(merged)

    # ============================================================= normalization
    @command(coalesce=True)
    def set_normalization(self, region, method: str = DEFAULT_NORMALIZATION_METHOD, *,
                          strength: float = 1.0, low: float = 1.0, high: float = 99.0) -> dict:
        """Even out brightness changes between frames, without touching the images.

        The gray values inside ``region`` = ``(x, y, width, height)`` (image pixels) are
        compared, on every frame, with the same region on the reference frame, and each frame
        gets the intensity mapping that makes them agree. ``method``: ``"gain"`` (scale the
        brightness to the reference's mean), ``"offset"`` (shift it), ``"linear"`` (match mean
        and standard deviation: brightness and contrast), ``"percentile"`` (map the ``low`` /
        ``high`` percentiles onto the reference's) or ``"histogram"`` (match the whole
        distribution). ``strength`` blends from the original (0) to the full correction (1).

        The tracker, corner detection, the display and :meth:`frame` then read the normalized
        frames; the image files and the loaded sequence are unchanged, so the settings can be
        changed or removed (:meth:`clear_normalization`) at any time. The reference frame is
        the target and is never changed. An existing tracking result is kept (see
        :attr:`normalization_stale`); the settings are saved with the project. Returns them."""
        self._require_sequence()
        new = Normalization(region, method, strength=_plain(strength), low=_plain(low),
                            high=_plain(high))
        new.check_fits(*self.image_size())
        if new != self.state.normalization:
            with self._change(NORMALIZATION):
                self.state.normalization = new
                self.state.touch_settings()
        return new.to_dict()

    @command
    def clear_normalization(self) -> None:
        """Remove the intensity normalization: the tracker and the display read the original
        images again. An existing tracking result is kept."""
        if self.state.normalization is None:
            return
        with self._change(NORMALIZATION):
            self.state.normalization = None
            self.state.touch_settings()

    # ===================================================================== seeds
    def _install_seeds(self, features) -> None:
        with self._change(SEEDS, *self._result_kinds()):
            self._discard_result()
            self.state.features = features
            self.state.touch()

    def _check_inside(self, points: np.ndarray) -> None:
        h, w = self.image_size()
        inside = (points[:, 0] >= 0) & (points[:, 1] >= 0) & (points[:, 0] < w) & (points[:, 1] < h)
        if not inside.all():
            bad = points[~inside][0]
            raise ValueError(f"Seed point ({bad[0]:g}, {bad[1]:g}) is outside the {w}x{h} image")

    @command
    def detect_corners(self, **params) -> int:
        """Detect Shi-Tomasi corners inside the ROI on the reference frame; returns the count.

        Keyword arguments update :attr:`corner_params` first (recorded macros pass all of them,
        so a replay does not depend on saved preferences). Replaces the seeds and discards any
        tracking result."""
        roi = self._require_roi()
        if params:
            self.set_corner_params(**params)
        gray = self.state.frames.load_gray(self.state.reference_index)
        h, w = gray.shape[:2]
        features = shi_tomasi(gray, roi.mask(h, w), self.state.shi_tomasi_params)
        self._install_seeds(features)
        return len(features)

    @command
    def detect_grid(self, **params) -> int:
        """Seed a regular grid (``spacing_x``, ``spacing_y``) inside the ROI; returns the count.
        Points of an ROI that extends past the image border are dropped."""
        roi = self._require_roi()
        if params:
            self.set_grid_params(**params)
        h, w = self.image_size()
        grid = regular_grid(roi, **self.state.grid_params)
        inside = (grid[:, 0] >= 0) & (grid[:, 1] >= 0) & (grid[:, 0] < w) & (grid[:, 1] < h)
        features = grid[inside]
        self._install_seeds(features)
        return len(features)

    @command
    def set_seeds(self, points) -> int:
        """Replace the seed points with ``[(x, y), ...]`` (inside the image); returns the count."""
        self._require_sequence()
        array = _points(points, "Seed points") if len(points) else np.empty((0, 2))
        self._check_inside(array)
        self._install_seeds(array.astype(np.float32) if len(array) else None)
        return len(array)

    @command
    def add_seed(self, x: float, y: float) -> int:
        """Append one seed point; returns the new seed count."""
        return self.add_seeds([(x, y)])

    @command
    def add_seeds(self, points) -> int:
        """Append seed points ``[(x, y), ...]``; returns the new seed count."""
        self._require_sequence()
        array = _points(points, "Seed points").astype(np.float32)
        self._check_inside(array)
        current = self.state.features
        combined = array if current is None or len(current) == 0 else np.vstack([current, array])
        self._install_seeds(combined.astype(np.float32))
        return len(combined)

    @command
    def remove_seeds(self, indices: Iterable[int]) -> int:
        """Delete seed points by index; returns the remaining count."""
        features = self.state.features
        if features is None or len(features) == 0:
            raise SessionError("There are no seed points to remove.")
        indices = sorted({_index(i, "seed index") for i in indices})
        if any(not 0 <= i < len(features) for i in indices):
            raise IndexError(f"Seed indices must be in 0..{len(features) - 1}")
        remaining = np.delete(features, indices, axis=0)
        self._install_seeds(remaining if len(remaining) else None)
        return len(remaining)

    @command
    def clear_seeds(self) -> None:
        """Remove all seed points (and any tracking result)."""
        self._require_sequence()
        self._install_seeds(None)

    # ================================================================== tracking
    @command
    def track(self, *, method: Optional[str] = None, progress: Optional[ProgressCb] = None,
              **params) -> TrackerResult:
        """Track the seeds forward (reference -> last) and backward with the selected
        algorithm (:attr:`tracking_method`, pyramidal Lucas-Kanade by default).

        ``method`` selects the algorithm first and keyword arguments update its parameters
        (see :meth:`set_tracking_method`). Returns the new result and resets the active mask
        to all points. Raises :class:`OperationCancelled` if cancelled. With a
        :attr:`normalization` the intensity-normalized frames are tracked.

        ``"lk_affine"`` and ``"dic"`` share large jobs among worker processes
        (:meth:`set_tracking_workers`); the result does not depend on how many. With their
        ``recover=True`` the points a pass loses are looked for again on every later frame,
        from where their tracked neighbours are, and accepted only if they match their own
        reference window (it needs the fixed ``reference``): a point hidden for a few frames
        comes back. :meth:`recovered` marks what was found that way, and :meth:`valid` is then
        not cumulative."""
        sequence = self._require_sequence()
        features = self.state.features
        if features is None or len(features) == 0:
            raise SessionError("No seed points to track. Detect or add seeds first.")
        if method is not None or params:
            self.set_tracking_method(self.state.tracking_method if method is None else method, **params)
        s = self.state
        revision = s.revision
        normalization = s.normalization
        normalized = s.frames if normalization is not None else None
        n = s.last_index - s.reference_index + 1
        with self._progress("Tracking...", max(1, 2 * (n - 1)), 0, progress) as cb:
            result = track(sequence, s.reference_index, s.last_index, features.copy(),
                           dict(s.tracking_params), cb, method=s.tracking_method,
                           workers=s.tracking_workers, normalized=normalized)
        if result is None:
            raise OperationCancelled("Tracking cancelled.")
        if s.revision != revision:
            raise StaleResultError("Tracking inputs changed while tracking ran; the stale result was discarded.")
        with self._change(RESULT):
            s.undo_stack = []
            s.touch()
            s.result = result
            s.active_mask = np.ones(result.n_points, dtype=bool)
            s.tracked_normalization = normalization  # what these coordinates were tracked on
        return result

    def probe_points(self, count: int = 24) -> np.ndarray:
        """Indices of ``count`` seed points that represent the rest (for :meth:`preview_track`):
        spread evenly over the seeds and, when a tracking result exists, up to a third of them
        its most troubled points (lost before the last frame, or the largest forward-backward
        errors among the active points). Deterministic."""
        from app.core.probe import pick_probes

        self._require_sequence()
        features = self.state.features
        if features is None or len(features) == 0:
            raise SessionError("No seed points to probe. Detect or add seeds first.")
        result = self.state.result
        if result is not None and result.n_points != len(features):
            result = None
        return pick_probes(features, count, result=result,
                           active=self.state.active_mask if result is not None else None)

    def preview_track(self, points=None, *, method: Optional[str] = None,
                      progress: Optional[ProgressCb] = None, **params) -> TrackerResult:
        """Track only a few seed points, to try a method or parameters without a full run.

        ``points`` are seed indices (default: :meth:`probe_points`); ``method`` and the keyword
        parameters are as for :meth:`track`, but nothing is changed: not the session's tracker
        settings, not its result. Returns the :class:`TrackerResult` of those points (its
        columns follow ``points``), tracked by the same pipeline on the same frames as a full
        run, so a point's own track is the one a full run gives it. With ``recover=True`` a
        full run usually finds more: recovery starts from a point's tracked neighbours, and
        here only ``points`` are tracked. ``result.shape_fw`` additionally holds each point's
        local deformation gradient per frame where the algorithm estimates one.
        Raises :class:`OperationCancelled` if cancelled."""
        sequence = self._require_sequence()
        s = self.state
        features = s.features
        if features is None or len(features) == 0:
            raise SessionError("No seed points to track. Detect or add seeds first.")
        algorithm = trackers.get(s.tracking_method if method is None else method)
        merged = _strict_params(algorithm.label or algorithm.id, algorithm.validate,
                                s.tracking_params_for(algorithm.id), params)
        if points is None:
            indices = [int(i) for i in self.probe_points()]
        else:
            indices = [_index(i, "seed index") for i in points]
            if not indices:
                raise ValueError("No seed points were given to preview")
            if any(not 0 <= i < len(features) for i in indices):
                raise IndexError(f"Seed indices must be in 0..{len(features) - 1}")
            if len(set(indices)) != len(indices):
                raise ValueError("Seed indices to preview must not repeat")
        normalized = s.frames if s.normalization is not None else None
        n = s.last_index - s.reference_index + 1
        with self._progress("Tracking a preview...", max(1, 2 * (n - 1)), 500, progress) as cb:
            result = track(sequence, s.reference_index, s.last_index, features[indices].copy(),
                           dict(merged), cb, method=algorithm.id, workers=1,
                           normalized=normalized, record_shapes=True)
        if result is None:
            raise OperationCancelled("The preview was cancelled.")
        return result

    def optimize_window_size(self, points=None, *, method: Optional[str] = None,
                             low: Optional[int] = None, high: Optional[int] = None,
                             survival_tolerance: Optional[float] = None,
                             error_tolerance: Optional[float] = None,
                             progress: Optional[ProgressCb] = None, **params):
        """Find the smallest good window size for a tracker by trying sizes on a few seed
        points (``points``: seed indices, default :meth:`probe_points`).

        ``method`` and the keyword parameters are as for :meth:`preview_track`; the size
        parameter (``win_size`` for Lucas-Kanade, ``subset_radius`` for DIC) is tried from
        ``low`` to ``high`` (default: about 0.4x to 2.5x of its current value). A size is
        acceptable when it keeps about as many probe positions as the best size (within
        ``survival_tolerance``, a share, default 0.05, and at least one probe) and has about its
        forward-backward error (within ``error_tolerance``, relative, default 0.25); the
        smallest acceptable size is recommended (see :mod:`app.core.size_search`).

        Returns a :class:`~app.core.size_search.SizeSearch` (``.best``, ``.trials``,
        ``.explanation``, ``.params_for(value)``). Nothing is changed and nothing is recorded:
        apply a size with :meth:`set_tracking_params`. Raises :class:`OperationCancelled` if
        cancelled."""
        from app.core import size_search
        from app.core.probe import FrameStore, run_probe

        self._require_sequence()
        s = self.state
        features = s.features
        if features is None or len(features) == 0:
            raise SessionError("No seed points to track. Detect or add seeds first.")
        algorithm = trackers.get(s.tracking_method if method is None else method)
        param = size_search.size_param(algorithm.id)
        if param is None:
            raise SessionError(f"{algorithm.label or algorithm.id} has no window size to optimize")
        merged = _strict_params(algorithm.label or algorithm.id, algorithm.validate,
                                s.tracking_params_for(algorithm.id), params)
        default_low, default_high = size_search.default_range(param, int(merged[param.name]))
        low = default_low if low is None else low
        high = default_high if high is None else high
        survival_tolerance = (size_search.DEFAULT_SURVIVAL_TOLERANCE
                              if survival_tolerance is None else survival_tolerance)
        error_tolerance = (size_search.DEFAULT_ERROR_TOLERANCE
                           if error_tolerance is None else error_tolerance)
        try:
            size_search.check_limits(param, low, high)
            size_search.check_tolerances(survival_tolerance, error_tolerance)
        except size_search.SizeSearchError as exc:
            raise ValueError(str(exc)) from None
        if points is None:
            indices = [int(i) for i in self.probe_points()]
        else:
            indices = [_index(i, "seed index") for i in points]
            if len(indices) < 2 or len(set(indices)) != len(indices):
                raise ValueError("Give at least two different seed indices")
            if any(not 0 <= i < len(features) for i in indices):
                raise IndexError(f"Seed indices must be in 0..{len(features) - 1}")
        store = FrameStore(s.frames)  # every size reads the same frames: decode them once
        steps = max(1, 2 * (s.last_index - s.reference_index))
        points_xy = features[indices].copy()
        budget = (size_search.INITIAL_TRIALS + size_search.MAX_REFINEMENTS + 1) * steps
        with self._progress("Trying window sizes...", budget, 500, progress) as cb:
            number = [0]

            def started(index, _estimate, _value):
                number[0] = index

            def evaluate(value):
                start = time.perf_counter()

                def report(done, _total):
                    return cb(min(budget - 1, number[0] * steps + done), budget)

                result = run_probe(store, s.reference_index, s.last_index, points_xy,
                                   algorithm.id, dict(merged, **{param.name: value}),
                                   None if cb is None else report)
                return None if result is None else (result, time.perf_counter() - start)

            found = size_search.search(evaluate, algorithm.id, merged, low, high,
                                       survival_tolerance=survival_tolerance,
                                       error_tolerance=error_tolerance, started=started)
            if found is not None and cb is not None:
                cb(budget, budget)
        if found is None:
            raise OperationCancelled("The window size search was cancelled.")
        return found

    @command
    def clear_tracking(self) -> None:
        """Discard the tracking result (seeds and ROI are kept)."""
        if self.state.result is None:
            return
        with self._change(RESULT):
            self._discard_result()
            self.state.touch()

    # =================================================================== cleanup
    @command
    def cleanup(self, **filters) -> int:
        """Drop low-quality points; returns how many were removed. Undo with :meth:`undo_cleanup`.

        Each keyword enables one filter: band limits keep a point iff its metric is <= the
        limit — ``fw_failures``, ``bw_failures`` (frames the point is lost for in the forward /
        backward pass), ``opencv_error``, ``mean_error``, ``fb_mean``, ``fb_max``, ``distance``
        (max per-frame step, px), ``recovered`` (forward frames on which the point was found
        again after being lost, see :meth:`recovered`) — except ``min_eigenvalue`` (keep iff
        >= limit);
        ``drop_left_image=True`` / ``drop_left_roi=True`` drop points that ever left the image /
        ROI. Unlisted filters are off. ``cleanup(fw_failures=0, bw_failures=0)`` keeps only
        complete tracks (valid on every frame in both passes)."""
        return self.apply_keep_mask(self.cleanup_mask(**filters))

    @command(record=False)
    def apply_keep_mask(self, keep) -> int:
        """AND a full-length ``(P,)`` bool keep-mask into the active mask, undoably; returns how
        many points were removed. Points only ever leave the active set. Recorded as the
        equivalent :meth:`remove_points` call."""
        active = self.state.active_mask
        if active is None:
            return 0
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != active.shape:
            raise ValueError(f"keep mask shape {keep.shape} does not match active mask shape {active.shape}")
        dropped = np.flatnonzero(active & ~keep)
        if dropped.size == 0:
            return 0
        with self._change(MASK):
            self.state.undo_stack.append(active.copy())
            self.state.touch()
            self.state.active_mask = active & keep
        if self._command_depth == 1:  # called directly, not from another command (cleanup() ...)
            self._record("session", "remove_points", (dropped.tolist(),))
        return int(dropped.size)

    @command
    def remove_points(self, indices: Iterable[int]) -> int:
        """Remove tracked points by column index (into all P points), undoably."""
        result = self._require_result()
        indices = [_index(i, "point index") for i in indices]
        if any(not 0 <= i < result.n_points for i in indices):
            raise IndexError(f"Point indices must be in 0..{result.n_points - 1}")
        keep = np.ones(result.n_points, dtype=bool)
        keep[indices] = False
        return self.apply_keep_mask(keep)

    @command
    def undo_cleanup(self) -> bool:
        """Restore the active mask from before the last cleanup/removal; False if none."""
        if not self.state.undo_stack:
            return False
        with self._change(MASK):
            self.state.touch()
            self.state.active_mask = self.state.undo_stack.pop()
        return True

    # ==================================================================== export
    def _require_exportable(self) -> np.ndarray:
        self._require_result()
        mask = self.exportable_mask()
        if not mask.any():
            raise SessionError("No fully valid tracked points remain to export.")
        return mask

    def _export_selection(self, complete_only):
        """``(keep mask, valid)`` of a coordinate export: the complete tracks (``valid`` None),
        or every active point with its ``(frames, points)`` validity."""
        if not isinstance(complete_only, bool):
            raise ValueError("complete_only must be True or False")
        if complete_only:
            return self._require_exportable(), None
        result = self._require_result()
        mask = self.state.active_mask.copy()
        if not mask.any():
            raise SessionError("No active tracked points remain to export.")
        return mask, result.status_fw.astype(bool)

    @command
    def export_npy(self, path, complete_only: bool = True):
        """Write surviving coordinates as ``.npy`` (+ ``.bundle.npz`` and a sequence range file).
        Returns ``(coords_path, sequence_path, (frames, points, 2))``.

        By default only the points valid on every frame are written. ``complete_only=False``
        writes every active point, with NaN where it has no valid position (a point lost
        partway, or hidden on some frames and recovered later); the bundle then also holds
        ``valid`` (frames, points)."""
        mask, valid = self._export_selection(complete_only)
        result = self.state.result
        path = os.fspath(path)
        return export(result.coords_fw, mask, result.reference_index, result.last_index,
                      os.path.dirname(path), os.path.basename(path), valid=valid)

    @command
    def export_strain(self, path, radius: Optional[float] = None) -> str:
        """Write the strain field (:meth:`strain`) of the active points, with their coordinates,
        as one ``.npz``; returns the written path. ``radius`` is the strain-window radius in px
        (``None`` = automatic).

        Arrays: ``frame_indices``, ``point_ids``, ``reference_coords``, ``coords``, ``valid``,
        ``F`` (frames, points, 2, 2), ``exx``, ``eyy``, ``exy``, ``e1``, ``e2``, ``n_points``,
        ``radius``. Unlike the coordinate exports this keeps points that are lost partway:
        their strains are NaN from then on (see ``valid``)."""
        field = self.strain(radius)
        return export_strain(os.fspath(path), field, self.coords(), self.valid(),
                             self.point_ids(), self.frame_indices())

    @command
    def export_csv(self, path, complete_only: bool = True):
        """Write surviving coordinates as CSV (one row per frame, ``x, y`` per point).
        Returns ``(csv_path, (frames, points, 2))``. ``complete_only=False`` writes every
        active point, with empty cells where it has no valid position (see :meth:`export_npy`)."""
        mask, valid = self._export_selection(complete_only)
        result = self.state.result
        names = [os.path.basename(self.state.sequence.paths[g])
                 for g in range(result.reference_index, result.last_index + 1)]
        path = os.fspath(path)
        return export_csv(result.coords_fw, mask, names, os.path.dirname(path),
                          os.path.basename(path), valid=valid)

    # ============================================================ save / load
    def _tracker_snapshot(self) -> dict:
        """Keyword arguments of :func:`app.core.tracker_io.tracker_arrays` for the current state."""
        s = self.state
        result = s.result
        arrays = None if result is None else {
            name: getattr(result, name)
            for name in (*tracker_io.RESULT_ARRAY_DTYPES, *tracker_io.OPTIONAL_RESULT_ARRAYS)}
        return dict(
            total_images=s.total_images,
            reference_index=s.reference_index,
            last_index=s.last_index,
            current_index=s.current_index,
            features=s.features,
            roi_corners=(s.roi.corners if s.roi is not None and s.roi.is_complete else None),
            active_mask=s.active_mask if result is not None else None,
            result_arrays=arrays,
            win_size=(result.win_size if result is not None else s.lk_params.get("win_size", 0)),
            lk_params=s.lk_params,
            shi_tomasi_params=s.shi_tomasi_params,
            grid_params=s.grid_params,
            sequence_fingerprint=s.sequence.fingerprint,
            error_kind=result.error_kind if result is not None else "unknown",
            tracking_params=dict(result.tracking_params) if result is not None else {},
            tracking_method=result.tracking_method if result is not None else None,
            selected_tracking_method=s.tracking_method,
            tracking_param_sets=s.tracking_param_sets,
            normalization=None if s.normalization is None else s.normalization.to_dict(),
            tracked_normalization=_normalization_record(
                s.tracked_normalization if result is not None else UNKNOWN_NORMALIZATION),
        )

    @command
    def save_trackers(self, path) -> str:
        """Save seeds, ROI, range, parameters and (if tracked) the full result + mask to one
        ``.npz``; returns the written path. Without an open project file this marks the session
        saved (with one, the project is the document: see :meth:`save_project`), unless plugins
        keep project state a tracker file cannot hold (e.g. affine zones)."""
        with self.save_trackers_transaction(path) as written:
            return written

    @contextmanager
    def save_trackers_transaction(self, path):
        """Write trackers and mark them saved only after the caller's dependent writes succeed.

        Plugins with a separate manifest use this context manager to commit both files before
        retiring recovery data. An exception preserves the prior dirty status and recovery data.
        """
        s = self.state
        self._require_sequence()
        if s.features is None or len(s.features) == 0:
            raise SessionError("No reference points to save.")
        written = tracker_io.save_trackers(path, **self._tracker_snapshot())
        key, entry = self._content_key(), self._active_entry()
        yield written
        if (s.project_path is None and self._active_entry() is entry and self._content_key() == key
                and not self._plugin_state_outside_trackers()):
            with self._change(PROJECT, WORKSPACE):
                self._mark_saved()
                self._drop_scratch(entry)  # its recovery copy is obsolete

    @command
    def load_trackers(self, path, *, expected_range=None) -> dict:
        """Overlay a tracker ``.npz`` onto the loaded sequence (it must be the same images);
        restores seeds, ROI, range, parameters, the intensity normalization (a file written
        before tracker files stored it keeps the current one), result and mask. Returns the
        loaded bundle."""
        s = self.state
        self._require_sequence()
        bundle = tracker_io.load_trackers(path)
        self._check_bundle(bundle, s.sequence, expected_range)
        normalization = self._bundle_normalization(bundle, s.sequence)
        # A file written before tracker files held the normalization cannot hold a current one.
        saved = (s.project_path is None and not self._plugin_state_outside_trackers()
                 and (normalization is not None or s.normalization is None))
        self._apply_bundle(bundle, self._bundle_result(bundle), saved=saved,
                           normalization=normalization)
        return bundle

    @staticmethod
    def _bundle_normalization(bundle: dict, sequence) -> Optional[tuple]:
        """``(normalization, tracked_normalization)`` stored in a tracker snapshot, checked
        against ``sequence``; None for a file that predates them."""
        if not bundle.get("has_normalization"):
            return None
        try:
            current = bundle["normalization"]
            if current is not None:
                current = Normalization.from_dict(current)
                current.check_fits(*sequence.load_bgr(0).shape[:2])
            tracked = bundle["tracked_normalization"]
            if tracked is not None and tracked != UNKNOWN_NORMALIZATION:
                tracked = Normalization.from_dict(tracked)
        except (TypeError, ValueError) as exc:
            raise SessionError(f"The tracker file's intensity normalization is invalid: {exc}") from exc
        return current, tracked

    @staticmethod
    def _check_bundle(bundle: dict, sequence, expected_range=None) -> None:
        """Refuse a loaded tracker snapshot that does not belong to ``sequence``."""
        if bundle["total_images"] != len(sequence):
            raise ValueError(
                f"This tracker file is for a {bundle['total_images']}-frame sequence, but the "
                f"open sequence has {len(sequence)} frames."
            )
        expected, actual = bundle.get("sequence_fingerprint"), sequence.fingerprint
        if expected is not None and actual is not None and expected != actual:
            raise ValueError(
                "This tracker file belongs to a different image sequence. The frame count "
                "matches, but the ordered image-content fingerprint does not."
            )
        if expected_range is not None and tuple(expected_range) != (bundle["reference_index"], bundle["last_index"]):
            raise ValueError("Saved tracker range does not match the expected project reference.")

    @staticmethod
    def _bundle_result(bundle: dict) -> Optional[TrackerResult]:
        """The tracking result of a checked tracker snapshot (None if it has none)."""
        if not bundle["has_result"]:
            return None
        return TrackerResult(reference_index=bundle["reference_index"],
                             last_index=bundle["last_index"], win_size=bundle["win_size"],
                             error_kind=bundle.get("error_kind", "unknown"),
                             tracking_params=bundle.get("tracking_params", {}),
                             tracking_method=bundle["tracking_method"],
                             **bundle["result_arrays"])

    def _apply_bundle(self, bundle: dict, candidate: Optional[TrackerResult], *, saved: bool,
                      normalization: Optional[tuple] = None) -> None:
        """Install a checked tracker snapshot and its result (:meth:`_bundle_result`);
        ``saved`` marks it as the saved state. ``normalization`` is the snapshot's
        ``(normalization, tracked_normalization)`` (:meth:`_bundle_normalization`) to restore;
        None leaves the normalization alone (a project restores its own from the manifest)."""
        s = self.state
        kinds = (RANGE, SEEDS, ROI_KIND, RESULT, MASK, FRAME, PARAMS, PROJECT)
        with self._change(*kinds, *((NORMALIZATION,) if normalization is not None else ())):
            s.touch()
            s.undo_stack = []
            # tracker_io has already validated the complete frame-range invariant.
            s.reference_index = bundle["reference_index"]
            s.last_index = bundle["last_index"]
            s.set_current(bundle["current_index"])
            s.roi = ROI(bundle["roi_corners"]) if bundle["roi_corners"] is not None else None
            s.features = bundle["features"]
            s.result = candidate
            s.active_mask = bundle["active_mask"] if candidate is not None else None
            s.tracked_normalization = UNKNOWN_NORMALIZATION  # unless the file says
            if normalization is not None:
                s.normalization = normalization[0]
                if candidate is not None:
                    s.tracked_normalization = normalization[1]
            self._restore_params(bundle["tracking_param_sets"], bundle["selected_tracking_method"],
                                 bundle["shi_tomasi_params"], bundle["grid_params"])
            s.lk_params = validate_lk(bundle["lk_params"])
            if saved:
                self._mark_saved()
                self._drop_scratch(self._active_entry())  # its recovery copy is obsolete

    def _restore_params(self, param_sets: dict, method, shi_tomasi, grid) -> None:
        """Saved detection/tracking parameters, merged over the built-ins (like ProjectState).
        Sets of algorithms not installed here are dropped; a result keeps its own copy."""
        s = self.state
        for name, params in param_sets.items():
            if trackers.is_registered(name):
                s.tracking_param_sets[name] = trackers.get(name).validate(params)
        s.tracking_method = validate_tracking_method(method)
        s.shi_tomasi_params = validate_shi_tomasi(shi_tomasi)
        s.grid_params = validate_grid(grid)

    # ================================================================== projects
    def _summary(self) -> dict:
        """The project's ``summary`` counts (shown for a project before it is opened)."""
        return {"seeds": self.n_seeds, "points": self.n_points, "active": self.n_active}

    def _project_manifest(self, base_dir: str) -> dict:
        """The ``project.json`` contents for the current state (paths relative to ``base_dir``)."""
        s = self.state
        sequence = self._require_sequence()
        if sequence.fingerprint is None:
            raise SessionError("The image sequence has not been verified yet.")
        roi = s.roi if s.roi is not None and s.roi.is_complete else None
        manifest = {
            "sequence": project_io.sequence_spec(sequence, s.source_dir, base_dir),
            "summary": self._summary(),
            "frames": {"total": s.total_images, "reference": s.reference_index,
                       "last": s.last_index, "current": s.current_index},
            "roi": None if roi is None else [[float(x), float(y)] for x, y in roi.corners],
            "parameters": {
                "tracking_method": s.tracking_method,
                "tracking_param_sets": {m: dict(p) for m, p in s.tracking_param_sets.items()},
                "shi_tomasi": dict(s.shi_tomasi_params),
                "grid": dict(s.grid_params),
            },
        }
        if s.normalization is not None:
            manifest["normalization"] = s.normalization.to_dict()
        if s.result is not None:
            # Always written with a result: a project without the entry was saved before
            # normalization existed, so its result was tracked on the original images.
            manifest["tracked_normalization"] = _normalization_record(s.tracked_normalization)
        plugins = self._plugin_project_states()
        if plugins:
            manifest["plugins"] = plugins
        return manifest

    def _claim_project(self, path, entry) -> None:
        """SessionError if project file ``path`` belongs to an open analysis other than ``entry``
        (None: a new one): two analyses bound to one file would show each other's data and
        overwrite each other's saves."""
        target = os.path.normcase(project_io.with_suffix(path))
        for other in self._analyses:
            project = self.state.project_path if other is self._active else other.project_path
            if other is not entry and project and os.path.normcase(os.path.abspath(project)) == target:
                label = self._info(other, other is self._active).label
                raise SessionError(
                    f"{project_io.with_suffix(path)} is the project of another open analysis "
                    f"({label}). Switch to that analysis, or close it first, or use another file.")

    def _write_project(self, path, **extra) -> str:
        s = self.state
        path = project_io.with_suffix(path)
        manifest = {**self._project_manifest(os.path.dirname(path)), **extra}
        has_seeds = s.features is not None and len(s.features) > 0
        arrays = tracker_io.tracker_arrays(**self._tracker_snapshot()) if has_seeds else None
        return project_io.write_project(path, manifest, arrays)

    @command
    def save_project(self, path) -> str:
        """Save the whole session as a project file (``.ecmproj``): the image sequence (paths and
        content fingerprint), frame range, ROI, parameters, the intensity normalization, seeds
        and, once tracked, the result and cleanup mask, plus the plugins' state of this analysis (e.g. affine zones, the MTS
        experiment). The session becomes that project; returns the written path. A project file
        another open analysis uses is refused."""
        s = self.state
        self._claim_project(path, self._active_entry())
        written = self._write_project(path)
        with self._change(PROJECT, WORKSPACE):
            s.project_path = written
            self._mark_saved()
            entry = self._active_entry()
            self._drop_scratch(entry)  # its crash-recovery copy is obsolete now
            entry.saved_state = (self._content_key(), file_signature(written))
            entry.copy_of = None
            entry.recovered = False
        return written

    def save_project_copy(self, path) -> str:
        """Write the session to a project file without making it the session's project or
        marking anything saved (backups, autosave). Not a command, so never recorded."""
        return self._write_project(path, copy_of=self.state.project_path,
                                   unsaved=self.state.has_unsaved_changes)

    def _project_sequence(self, project, progress):
        """``(sequence, source_dir)`` of a project: its images, validated and verified against the
        saved fingerprint. The files next to the project are tried first, then the original
        absolute paths (a project copied beside other images of the same names still opens
        its own)."""
        spec = project.manifest["sequence"]
        base = project.base_dir
        entry = spec["sources"] if spec["kind"] == "pair" else spec["images"]
        error = None  # why a location could not be read (reported if none could)
        for paths, relative in project_io.candidate_paths(entry, base):
            try:
                if spec["kind"] == "pair":
                    sequence = pair_from_setup(dict(spec["setup"], sources=paths), base)
                    source_dir = os.path.dirname(sequence.paths[0])
                else:
                    sequence = ImageSequence(paths)
                    self.validate_sequence(sequence, progress)
                    stored_dir = spec["source_dir"]
                    source_dir = os.path.normpath(os.path.join(base, stored_dir["relative"][0])
                                                  if relative else stored_dir["absolute"][0])
            except (OSError, ValueError) as exc:  # unreadable, or a pair whose sources changed
                error = error or exc
                continue
            if sequence.fingerprint == spec["fingerprint"] and len(sequence) == project.manifest["frames"]["total"]:
                return sequence, source_dir
            error = SessionError("The project's images changed since it was saved (their content "
                                 "no longer matches the saved fingerprint).")
        raise error

    def _load_project_file(self, path, progress, known=None) -> _Loaded:
        """Read and verify a project file without changing the session.

        ``known`` is ``(sequence, source_dir)`` of an already verified sequence, used instead of
        decoding the images again when it is the project's (a parked analysis)."""
        project = project_io.read_project(path)
        manifest = project.manifest
        spec = manifest["sequence"]
        if (known is not None and known[0].fingerprint == spec["fingerprint"]
                and len(known[0]) == manifest["frames"]["total"]
                and (spec["kind"] == "pair") == isinstance(known[0], AlignedImagePairSequence)):
            sequence, source_dir = known
        else:
            sequence, source_dir = self._project_sequence(project, progress)
        loaded = _Loaded(sequence, source_dir, path=project.path, manifest=manifest)
        try:
            if manifest.get("normalization") is not None:
                loaded.normalization = Normalization.from_dict(manifest["normalization"])
                loaded.normalization.check_fits(*sequence.load_bgr(0).shape[:2])
            tracked = manifest.get("tracked_normalization")  # absent: an older project
            if tracked is None or tracked == UNKNOWN_NORMALIZATION:
                loaded.tracked_normalization = tracked
            else:
                loaded.tracked_normalization = Normalization.from_dict(tracked)
        except (TypeError, ValueError) as exc:
            raise SessionError(f"The project's intensity normalization is invalid: {exc}") from exc
        if project.trackers is not None:
            loaded.bundle = tracker_io.load_trackers(io.BytesIO(project.trackers))
            self._check_bundle(loaded.bundle, sequence)
            loaded.result = self._bundle_result(loaded.bundle)
        elif manifest["roi"] is not None:
            loaded.roi = ROI([(float(x), float(y)) for x, y in manifest["roi"]])
            if not loaded.roi.is_complete:
                raise SessionError("The project's ROI is invalid.")
        return loaded

    def _load_images(self, folder, progress) -> _Loaded:
        """The verified images of ``folder`` (no state change)."""
        paths = discover(folder)
        if not paths:
            raise SessionError(f"No supported images were found in {folder}")
        sequence = ImageSequence(paths)
        self.validate_sequence(sequence, progress)
        return _Loaded(sequence, os.path.abspath(folder))

    def _apply_loaded(self, loaded: _Loaded) -> None:
        """Restore a loaded project's state onto its just installed sequence."""
        s = self.state
        if loaded.manifest is not None:
            # The engines restore theirs once they have reacted to the new sequence.
            self._plugin_states = deepcopy(loaded.manifest.get("plugins", {}))
        if loaded.bundle is not None:
            self._apply_bundle(loaded.bundle, loaded.result, saved=False)
        elif loaded.manifest is not None:
            frames, parameters = loaded.manifest["frames"], loaded.manifest["parameters"]
            with self._change(RANGE, ROI_KIND, FRAME, PARAMS):
                s.touch()
                s.reference_index, s.last_index = frames["reference"], frames["last"]
                s.set_current(frames["current"])
                s.roi = loaded.roi
                self._restore_params(parameters["tracking_param_sets"], parameters["tracking_method"],
                                     parameters["shi_tomasi"], parameters["grid"])
        if loaded.manifest is not None:
            with self._change(NORMALIZATION):
                s.normalization = loaded.normalization
                if s.result is not None:
                    s.tracked_normalization = loaded.tracked_normalization
                s.touch_settings()

    @command
    def open_project(self, path, *, as_new: bool = False, new_analysis: bool = False,
                     progress: Optional[ProgressCb] = None) -> int:
        """Open a project saved with :meth:`save_project`.

        The images are reloaded and verified against the saved fingerprint, then the frame
        range, ROI, seeds, parameters, tracking result and cleanup mask are restored. Nothing
        changes if any of that fails. The plugins restore their saved state afterwards (one that
        cannot is reported as a plugin warning, and its saved state is kept for the next save).
        ``as_new`` opens the contents as a new, unsaved project (no project path), as when
        restoring an autosave. ``new_analysis`` adds it as a new analysis instead of replacing
        the active one's content (see :meth:`open_analysis`). Returns the number of frames.
        A project that is already open as another analysis is refused (switch to it with
        :meth:`switch_analysis` or :meth:`open_analysis`)."""
        s = self.state
        self._claim_project(path, None if new_analysis else self._active_entry())
        loaded = self._load_project_file(path, progress)
        # Everything is verified: only now does the session change.
        self.adopt_sequence(loaded.sequence, loaded.source_dir, new_analysis=new_analysis)
        self._apply_loaded(loaded)
        with self._change(PROJECT):
            s.project_path = None if as_new else loaded.path
            if as_new:
                s.mark_unsaved()
            else:
                self._mark_saved()
            self._active.saved_state = (None if as_new else
                                        (self._content_key(), file_signature(loaded.path)))
        return len(loaded.sequence)

    # ================================================================= workspace
    # Commands that act on one analysis take ``analysis``: None (the active one), an index of
    # :attr:`analyses`, or the folder / project path it was opened as (AnalysisInfo.key). The GUI
    # passes the path where there is one, so recorded macros find the same analysis again.

    @property
    def analyses(self) -> List[AnalysisInfo]:
        """The analyses open in this session, in list order (see :mod:`app.scripting.workspace`).

        One is active (the one every other command works on); the others keep only a little in
        memory. Open more with :meth:`open_analysis` / :meth:`add_analyses`."""
        active = self._active_entry()
        return [self._info(entry, entry is active) for entry in self._analyses]

    @property
    def active_analysis(self) -> Optional[int]:
        """Index of the active analysis in :attr:`analyses` (None: no sequence is loaded)."""
        active = self._active_entry()
        return None if active is None else self._analyses.index(active)

    def find_analysis(self, path) -> Optional[int]:
        """Index of the open analysis that the image folder or project file ``path`` is (the
        one :meth:`open_analysis` would switch to rather than add), or None."""
        try:
            candidate = self._new_analysis(os.path.abspath(os.fspath(path)))
        except (OSError, ValueError):
            return None
        self._active_entry()
        entry = self._find_analysis(candidate)
        return None if entry is None else self._analyses.index(entry)

    def default_project_path(self, analysis=None) -> Optional[str]:
        """Where an analysis (default: the active one) is saved: its project file or, for one
        never saved, a new file in its image folder named after the folder
        (``<folder>/<folder>.ecmproj``; ``-2``, ``-3`` ... are appended rather than overwriting
        an existing file). None when there is no analysis."""
        entry = self._target(analysis)
        if entry is None:
            return None
        project = self.state.project_path if entry is self._active else entry.project_path
        return project or self._default_path(entry)

    @command
    def add_analyses(self, paths) -> List[int]:
        """Add image folders and/or project files (``.ecmproj``) as analyses without opening
        them: nothing is decoded until :meth:`switch_analysis`. A folder that keeps a project
        of its images (the most recently saved one) opens as that project, with its tracking
        and settings. Folders and projects that are already open are not added twice. Returns
        the index of each in :attr:`analyses`."""
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        self._active_entry()
        candidates = [self._new_analysis(os.path.abspath(os.fspath(p))) for p in paths]
        indices = []
        with self._change(WORKSPACE):
            for candidate in candidates:
                entry = self._find_analysis(candidate)
                if entry is None:
                    self._analyses.append(candidate)
                    entry = candidate
                indices.append(self._analyses.index(entry))
        return indices

    @command
    def open_analysis(self, path, *, without_project: bool = False,
                      progress: Optional[ProgressCb] = None) -> int:
        """Open an image folder or a project file as an analysis and make it the active one;
        the current analysis stays open in the workspace. An already open folder or project is
        switched to. ``without_project`` opens a folder's images without the project kept in it.
        Returns its index in :attr:`analyses`. Nothing changes if it cannot be opened."""
        self._active_entry()
        count = len(self._analyses)
        [index] = self.add_analyses([path])
        try:
            self.switch_analysis(index, without_project=without_project, progress=progress)
        except BaseException:
            if index >= count:  # added by this call: do not leave it behind
                with self._change(WORKSPACE):
                    self._analyses.pop(index)
            raise
        return index

    @command
    def switch_analysis(self, analysis, *, without_project: bool = False,
                        progress: Optional[ProgressCb] = None) -> None:
        """Make an analysis the active one: an index of :attr:`analyses`, or the folder or
        project path it was opened as (one that is not open yet is opened, as by
        :meth:`open_analysis`).

        The current analysis is kept as it is (unsaved changes included; its data waits on disk).
        An analysis opened before comes back exactly as it was left, without decoding its
        images again; one that was only listed is opened now (its images are verified, and the
        project kept in its folder is restored). ``without_project`` opens a listed folder's
        images without that project. If it cannot be opened the active analysis is unchanged and
        the reason is kept as the analysis's ``error``."""
        if isinstance(analysis, (str, os.PathLike)) and self._entry_by_key(analysis) is None:
            self.open_analysis(analysis, without_project=without_project, progress=progress)
            return
        entry = self._target(analysis)
        if entry is self._active:
            if without_project:
                raise SessionError("This analysis is already open.")
            return
        try:
            loaded = self._prepare_analysis(entry, without_project, progress)
        except (OSError, ValueError) as exc:
            with self._change(WORKSPACE):
                entry.error = str(exc)
            raise
        current = self._active_entry()
        with self._change(*_ANALYSIS_KINDS), self._transition():
            if current is not None:
                self._park(current)  # raises (changing nothing) if it cannot be stored
                self._active = None
            try:
                self._install_analysis(entry, loaded)
            except BaseException as exc:
                # The previous analysis is parked safely: leave none half installed.
                self._unload_live()
                entry.error = str(exc) or type(exc).__name__
                raise

    @command
    def close_analysis(self, analysis=None) -> None:
        """Close an analysis (default: the active one), discarding its unsaved changes (save
        them first with :meth:`save_analysis`). Closing the active analysis activates the
        nearest analysis that was opened before, or leaves the session without a sequence when
        there is none."""
        entry = self._target(analysis)
        if entry is None:
            raise SessionError("No analysis is open.")
        if entry is not self._active:
            with self._change(WORKSPACE):
                self._drop_scratch(entry)
                self._analyses.remove(entry)
                self._forget_meta_project_if_empty()
            return
        position = self._analyses.index(entry)
        candidates = sorted((e for e in self._analyses if e.opened),
                            key=lambda e: (abs(self._analyses.index(e) - position),
                                           self._analyses.index(e) < position))
        successor = loaded = None
        for candidate in candidates:
            try:
                loaded = self._prepare_analysis(candidate, False, None)
            except OperationCancelled:
                continue
            except (OSError, ValueError) as exc:
                candidate.error = str(exc)  # reported by the WORKSPACE change below
                continue
            successor = candidate
            break
        with self._change(*_ANALYSIS_KINDS), self._transition():
            self._drop_scratch(entry)
            self._analyses.remove(entry)
            self._forget_meta_project_if_empty()
            self._active = None
            if successor is None:
                self._unload_live()
            else:
                try:
                    self._install_analysis(successor, loaded)
                except Exception as exc:  # the closing itself succeeded
                    self._unload_live()
                    successor.error = str(exc) or type(exc).__name__

    # ---- meta projects: a saved list of analyses ----------------------------------------
    @property
    def meta_project_path(self) -> Optional[str]:
        """The meta project (``.ecmmeta``) the open analyses were last opened from or saved to,
        or None. Closing every analysis forgets it."""
        return self._meta_project_path

    @property
    def meta_project_missing(self) -> Tuple[str, ...]:
        """The folders / projects of :attr:`meta_project_path` that could not be found when it
        was opened (they stay in it when it is saved again)."""
        return tuple(self._meta_missing)

    @property
    def meta_project_changed(self) -> bool:
        """Analyses were added or closed since :attr:`meta_project_path` was opened or saved, so
        it no longer lists the open ones (which one is active does not count)."""
        if self._meta_project_path is None:
            return False
        return [entry.uid for entry, _ in self._meta_entries()] != self._meta_uids

    @command
    def save_meta_project(self, path) -> str:
        """Save the list of open analyses as a meta project (``.ecmmeta``): their image folders
        (or project files) and which one is active, so :meth:`open_meta_project` opens them all
        together again and continues with that one.

        It does not save the analyses' own work: save that first (:meth:`save_all_projects`),
        each in its own project, which the folder then opens with. An image pair that was never
        saved has no file to list and is left out. Entries that could not be found when the meta
        project was opened stay in it. Returns the written path."""
        path = meta_project.with_suffix(path)
        entries = self._meta_entries()
        refs = [ref for _, ref in entries]
        active = next((i for i, (entry, _) in enumerate(entries) if entry is self._active), None)
        same_file = (self._meta_project_path is not None
                     and _normal_path(path) == _normal_path(self._meta_project_path))
        missing = self._meta_missing if same_file else []
        known = {_normal_path(ref) for ref in refs}
        missing = [p for p in missing if _normal_path(p) not in known]
        if not refs:
            raise SessionError("There is no analysis to list in a meta project (an image pair "
                               "has to be saved as a project first).")
        written = meta_project.write_meta_project(path, refs + missing, active)
        with self._change(WORKSPACE):
            self._meta_project_path = written
            self._meta_uids = [entry.uid for entry, _ in entries]
            self._meta_missing = missing
        return written

    def meta_project_closes(self, path) -> List[int]:
        """Indices of the open analyses that :meth:`open_meta_project` closes (those that are
        not part of the meta project at ``path``). ValueError if it cannot be read."""
        entries, _, _ = self._meta_project_entries(os.path.abspath(os.fspath(path)))
        return [index for index, entry in enumerate(self._analyses)
                if not any(entry is e for e in entries)]

    @command
    def open_meta_project(self, path, *, keep_open: bool = False,
                          progress: Optional[ProgressCb] = None) -> List[int]:
        """Open a meta project (see :meth:`save_meta_project`): list its analyses (nothing is
        decoded) and make the one that was active when it was saved active again.

        Open analyses that are not part of it are closed, discarding their unsaved changes (save
        them first), unless ``keep_open``. Its analyses that are open already stay as they are,
        unsaved changes included. Folders and projects that cannot be found any more are
        skipped (:attr:`meta_project_missing` lists them). If the active one cannot be opened it
        stays listed with its ``error``, and the others are open all the same. Returns the
        indices of its analyses in :attr:`analyses`."""
        path = os.path.abspath(os.fspath(path))
        entries, target, missing = self._meta_project_entries(path)
        if not entries:
            raise SessionError(f"None of the analyses of {os.path.basename(path)} were found:\n"
                               + "\n".join(missing))
        outsiders = [] if keep_open else [e for e in self._analyses
                                          if not any(e is entry for entry in entries)]
        closes_active = any(e is self._active for e in outsiders)
        with self._change(*(_ANALYSIS_KINDS if closes_active else (WORKSPACE,))), self._transition():
            for entry in outsiders:
                self._drop_scratch(entry)
            if closes_active:
                self._unload_live()
            kept = [] if not keep_open else self._analyses
            self._analyses = kept + [e for e in entries if not any(e is k for k in kept)]
            self._meta_project_path = path
            self._meta_missing = missing
            self._meta_uids = [entry.uid for entry, _ in self._meta_entries()
                               if any(entry is e for e in entries)]
        if target is None and self._active is None:
            target = entries[0]
        if target is not None and target is not self._active:
            try:
                self.switch_analysis(self._analyses.index(target), progress=progress)
            except Exception:  # noqa: BLE001 - it stays listed with its error
                pass
        return [self._analyses.index(entry) for entry in entries]

    def _meta_project_entries(self, path):
        """``(entries, active, missing)`` for the meta project at ``path``: its analyses (the
        open one where an analysis is open already, else a new listed one; each once), the one
        that was active (or None) and the paths that are no image folder or project any more."""
        meta = meta_project.read_meta_project(path)
        self._active_entry()
        entries, missing, active = [], [], None
        for number, item in enumerate(meta.paths):
            try:
                candidate = self._new_analysis(item)
            except (OSError, ValueError):
                missing.append(item)
                continue
            entry = self._find_analysis(candidate, self._analyses + entries) or candidate
            if not any(entry is e for e in entries):
                entries.append(entry)
            if number == meta.active:
                active = entry
        return entries, active, missing

    def _meta_ref(self, entry: Analysis) -> Optional[str]:
        """What a meta project lists for an analysis: its image folder (which opens with the
        project kept in it) when that is unambiguous, i.e. the analysis is unsaved or its project
        is the only one of the folder; else its project file (saved elsewhere, one of several
        projects of the folder, an image pair). A folder with several projects opens the newest,
        which another save there changes. None for an image pair that was never saved."""
        project = self.state.project_path if entry is self._active else entry.project_path
        if not self._is_pair(entry):
            folder = self._entry_folder(entry)
            if folder and (project is None or [_normal_path(p) for p in project_io.folder_projects(
                    folder)] == [_normal_path(project)]):
                return os.path.abspath(folder)
        return os.path.abspath(project) if project else None

    def _meta_entries(self) -> List[Tuple[Analysis, str]]:
        """``[(analysis, what a meta project lists for it), ...]`` of the open analyses that a
        meta project can list."""
        self._active_entry()
        pairs = [(entry, self._meta_ref(entry)) for entry in self._analyses]
        return [(entry, ref) for entry, ref in pairs if ref]

    def _forget_meta_project_if_empty(self) -> None:
        if not self._analyses:
            self._meta_project_path = self._meta_uids = None
            self._meta_missing = []

    def _relocate_meta_project(self, paths: "renaming.PathMap") -> None:
        """After folders were renamed: the current meta project follows them."""
        if self._meta_project_path is None:
            return
        self._meta_project_path = os.fspath(paths(self._meta_project_path))
        self._meta_missing = [os.fspath(paths(p)) for p in self._meta_missing]
        try:
            meta_project.relocate_meta_project(self._meta_project_path, paths)
        except (OSError, ValueError):
            pass  # best effort: it keeps the old names, and saving it again fixes that

    @command
    def set_analysis_flag(self, analysis, flag) -> None:
        """Mark an analysis (None: the active one) with a quality flag: ``"green"``,
        ``"yellow"`` or ``"red"``, or None to remove it. The flag is a note about the
        measurement, not part of its analysis: it is written at once to
        ``.ecm_tracker.json`` in its image folder (so it is never an unsaved change, and a
        folder that was only listed can be flagged too) and shown by :attr:`analyses`."""
        flag = analysis_flags.validate_flag(flag)
        entry = self._target(analysis)
        if entry is None:
            raise SessionError("No analysis is open.")
        slot = self._flag_slot(entry)
        if slot is None:
            raise SessionError("This analysis has no image folder to keep its flag in.")
        if self._flag(entry) == flag and analysis_flags.read_flag(*slot) == flag:
            return
        try:
            analysis_flags.write_flag(*slot, flag)
        except OSError as exc:
            raise SessionError(f"Could not write the quality flag to {slot[0]}: {exc}") from exc
        with self._change(WORKSPACE):
            # Every analysis of that folder and key (normally one) shows the new flag.
            for other in self._analyses:
                if other.flag_cache is not None and other.flag_cache[0] == slot:
                    other.flag_cache = (slot, flag)
            entry.flag_cache = (slot, flag)

    def check_rename(self, names) -> List[Optional[str]]:
        """Why the analyses of ``names`` (as for :meth:`rename_analyses`) cannot get these folder
        names: one entry per item, in order, None where the rename is possible (or the name is
        unchanged). Changes nothing; a batch-rename preview shows these."""
        return self._rename_plan(names)[1]

    @command
    def rename_analysis(self, analysis, name: str, *, rename_projects: bool = True) -> str:
        """Rename the image folder of one analysis (None: the active one) to ``name`` (a folder
        name, not a path); see :meth:`rename_analyses`. Returns the folder's new path."""
        return self.rename_analyses({analysis: name}, rename_projects=rename_projects)[0]

    @command
    def rename_analyses(self, names, *, rename_projects: bool = True) -> List[str]:
        """Rename the image folders of analyses on disk: ``names`` maps each analysis (an index
        of :attr:`analyses`, or the folder / project path it was opened as) to its folder's new
        name (a name, not a path), as a dict or as ``(analysis, name)`` pairs.

        Everything that refers to the folders follows them: with ``rename_projects``, the
        project files in a folder named after it (``<old>.ecmproj``, ``<old>-2.ecmproj`` ...)
        get the new name; every project file in the renamed folders and every project and
        crash-recovery copy of an open analysis is rewritten with the new image paths (keeping
        its modification time), and every open analysis is updated (the active one keeps its
        unsaved changes, current frame and cleanup history). Quality flags move with their folder.

        All or nothing: the names are checked first (see :meth:`check_rename`, a SessionError
        lists the problems), and if renaming fails on disk (e.g. a file in the folder is in use)
        everything renamed so far is renamed back before the error is raised. An image pair has
        no folder of its own; an open image pair whose images would move must be closed first.
        Returns the new folder path of each item, in order."""
        rows, problems = self._rename_plan(names)
        if any(problems):
            lines = [f"{self._rename_title(entry, folder, analysis)}: {problem}"
                     for (analysis, entry, folder, _), problem in zip(rows, problems) if problem]
            raise SessionError(("Cannot rename this folder" if len(lines) == 1 else
                                f"Cannot rename {len(lines)} folders") + ":\n" + "\n".join(lines))
        moves = {}
        for _, _, folder, name in rows:
            target = os.path.join(os.path.dirname(folder), name)
            if name != os.path.basename(folder):
                moves.setdefault(os.path.normcase(folder), (folder, target))
        moves = list(moves.values())
        if moves:
            self._rename_folders(moves, rename_projects)
        return [os.path.join(os.path.dirname(folder), name) for _, _, folder, name in rows]

    def _rename_plan(self, names):
        """``(rows, problems)``: ``rows`` is ``[(analysis, entry, folder, name), ...]`` for the
        items of ``names`` (entry / folder None where it cannot be found), ``problems`` why each
        cannot be renamed (None: it can, or keeps its name)."""
        if isinstance(names, dict):
            items = list(names.items())
        elif isinstance(names, (str, bytes, os.PathLike)) or not isinstance(names, Iterable):
            raise TypeError("names maps each analysis to its folder's new name (a dict, or "
                            "(analysis, name) pairs)")
        else:
            items = [tuple(item) for item in names]
            if any(len(item) != 2 for item in items):
                raise TypeError("names holds (analysis, new folder name) pairs")
        self._active_entry()
        by_key = {}  # the analyses by the paths they are named by (one lookup for many items)
        for entry in self._analyses:
            for key in self._keys(entry):
                by_key.setdefault(os.path.normcase(os.path.abspath(key)), entry)
        rows, problems = [], []
        for analysis, name in items:
            entry = folder = problem = None
            try:
                if isinstance(analysis, (str, os.PathLike)):
                    entry = by_key.get(os.path.normcase(os.path.abspath(os.fspath(analysis))))
                    if entry is None:
                        raise SessionError(f"No open analysis was opened from {os.fspath(analysis)}")
                else:
                    entry = self._target(analysis)
                if entry is None:
                    raise SessionError("No analysis is open.")
            except (SessionError, IndexError, TypeError) as exc:
                problem = str(exc)
            if problem is None and not isinstance(name, str):
                problem = f"A folder name is text, not {type(name).__name__}."
            if problem is None:
                folder = self._rename_folder(entry)
                if folder is None:
                    problem = "An image pair has no folder of its own to rename."
            rows.append((analysis, entry, folder, name))
            problems.append(problem)
        # The same folder named more than once (two analyses of one folder): one rename.
        first = {}
        for i, (_, _, folder, name) in enumerate(rows):
            if problems[i] is None:
                j = first.setdefault(os.path.normcase(folder), i)
                if j != i and rows[j][3] != name:
                    problems[i] = f"The same folder is also renamed to {rows[j][3]}."
        unique = [i for i in first.values() if problems[i] is None]
        checked = renaming.check_renames([rows[i][2] for i in unique], [rows[i][3] for i in unique])
        for i, problem in zip(unique, checked):
            problems[i] = problem
        for i, (_, _, folder, name) in enumerate(rows):  # repeats share their first's verdict
            if problems[i] is None and first.get(os.path.normcase(folder or "")) not in (None, i):
                problems[i] = problems[first[os.path.normcase(folder)]]
        # An open image pair cannot follow its images (its sources are fixed when it is built).
        pairs = [other for other in self._analyses
                 if isinstance(self._sequence_of(other)[0], AlignedImagePairSequence)]
        for i in unique:
            folder, name = rows[i][2], rows[i][3]
            if problems[i] is not None or name == os.path.basename(folder):
                continue
            for other in pairs:
                if any(renaming.is_inside(p, folder) for p in self._sequence_of(other)[0].paths):
                    problems[i] = (f"The open image pair {self._info(other, other is self._active).label} "
                                   "uses images in this folder. Close it first.")
                    break
        return rows, problems

    def _rename_folder(self, entry: Analysis) -> Optional[str]:
        """The image folder a rename of ``entry`` renames (None: an image pair)."""
        if self._is_pair(entry):
            return None
        folder = self._entry_folder(entry)
        return os.path.normpath(folder) if folder else None

    def _rename_title(self, entry, folder, analysis) -> str:
        if folder:
            return os.path.basename(folder)
        if entry is not None:
            return self._info(entry, entry is self._active).label
        return str(analysis)

    def _rename_folders(self, moves, rename_projects: bool) -> None:
        """Rename the checked folders ``[(old, new), ...]`` and update everything that refers to
        them (see :meth:`rename_analyses`)."""
        folders = renaming.PathMap(moves)
        active = self._active_entry()
        s = self.state
        # The active analysis is parked around the rename when anything it uses moves, so it
        # comes back exactly as it was, reading its files (and its plugins' files) from the new
        # place.
        park = active is not None and (
            any(folders.moved(p) for p in (s.source_dir, s.project_path, s.pair_setup_path))
            or self._sequence_moves(s.sequence, folders))
        with self._change(*(_ANALYSIS_KINDS if park else (WORKSPACE,))), self._transition():
            if park:
                self._park(active)  # raises (changing nothing) if it cannot be stored
                self._active = None
            try:
                paths, signatures = self._move_on_disk(moves, rename_projects)
                for entry in self._analyses:
                    self._move_entry(entry, paths, signatures)
                self._relocate_meta_project(paths)
            finally:
                if park:
                    try:
                        self._install_analysis(active, self._prepare_analysis(active, False, None))
                    except Exception as exc:  # the rename itself is done (or undone)
                        self._unload_live()
                        active.error = str(exc) or type(exc).__name__

    @staticmethod
    def _sequence_moves(sequence, paths: "renaming.PathMap") -> bool:
        if sequence is None:
            return False
        return any(paths.moved(folder) for folder in {os.path.dirname(p) for p in sequence.paths})

    def _move_on_disk(self, moves, rename_projects: bool):
        """Rename the folders, then the project files named after them, then rewrite the paths
        in every project file concerned. Returns ``(paths, signatures)``: the
        :class:`~app.core.renaming.PathMap` of all renames, and ``{normcase(path): (signature
        before, after)}`` of the rewritten files. On failure everything is undone and the error
        raised."""
        mover = renaming.Mover()
        rewritten = []  # (path now, path before) of the rewritten project files
        paths = renaming.PathMap(moves)
        try:
            mover.move_folders(moves)
            files = []
            if rename_projects:
                for old, new in moves:
                    for path, target in renaming.project_renames(new, os.path.basename(old),
                                                                 os.path.basename(new)):
                        if path != target:  # (only the case differs: still renamed)
                            mover.rename(path, target)
                            files.append((path, target))
            paths = renaming.PathMap(moves, files)
            before = paths.inverse()
            projects = {}  # normcase(path now): (path now, path before)
            for _, new in moves:
                for name in sorted(os.listdir(new)):
                    path = os.path.join(new, name)
                    if (name.lower().endswith(project_io.SUFFIX) and not name.startswith(".")
                            and os.path.isfile(path)):
                        projects.setdefault(os.path.normcase(path), (path, before(path)))
            for entry in self._analyses:
                kept = [entry.file, entry.project_path, entry.copy_of,
                        self._scratch_path(entry) if entry.has_scratch else None]
                for path in filter(None, kept):
                    now = paths(path)
                    if os.path.isfile(now):
                        projects.setdefault(os.path.normcase(now), (now, path))
            signatures = {}
            for key, (path, old_path) in projects.items():
                signature = file_signature(path)
                try:
                    changed = project_io.relocate_project(path, paths, old_path)
                except ValueError:
                    continue  # not a readable project: nothing of the analyses to update
                if changed:
                    rewritten.append((path, old_path))
                    signatures[key] = (signature, file_signature(path))
        except BaseException as exc:
            problems = mover.rollback()
            back = paths.inverse()
            for path, old_path in reversed(rewritten):
                try:
                    project_io.relocate_project(old_path, back, path)
                except (OSError, ValueError) as undo:
                    problems.append(f"{old_path}: {undo}")
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            if problems:
                raise SessionError(f"{reason}\n\nUndoing the rename failed too:\n" + "\n".join(problems)) from exc
            if isinstance(exc, OSError):
                raise SessionError(f"{reason}\n\nNothing was renamed.") from exc
            raise
        return paths, signatures

    def _move_entry(self, entry: Analysis, paths: "renaming.PathMap", signatures: dict) -> None:
        """Point an analysis's bookkeeping at the renamed folders and files."""
        moved_folder = paths.moved(entry.folder)
        entry.folder = paths(entry.folder)
        entry.file = paths(entry.file)
        entry.project_path = paths(entry.project_path)
        entry.copy_of = paths(entry.copy_of)
        entry.source_dir = paths(entry.source_dir)
        entry.pair_setup_path = paths(entry.pair_setup_path)
        if entry.origin is not None:
            entry.origin = (entry.origin[0], paths(entry.origin[1]))
        sequence = entry.sequence
        if (sequence is not None and not isinstance(sequence, AlignedImagePairSequence)
                and self._sequence_moves(sequence, paths)):
            sequence.relocate([paths(p) for p in sequence.paths])
        if entry.file_signature is not None and entry.file:
            change = signatures.get(os.path.normcase(entry.file))
            if change is not None:  # rewritten: still its save if it was before
                entry.file_signature = change[1] if entry.file_signature == change[0] else None
        if moved_folder and not self._is_pair(entry):
            entry.label = folder_label(entry.folder)
        entry.flag_cache = None

    @command
    def save_analysis(self, analysis=None, path=None) -> str:
        """Save an analysis (default: the active one) as a project without switching to it: to
        ``path``, else to its project file, else to :meth:`default_project_path` (next to its
        images). It becomes that project. Returns the written path."""
        entry = self._target(analysis)
        if entry is None:
            raise SessionError("No analysis is open.")
        if entry is self._active:
            return self.save_project(self.default_project_path() if path is None else path)
        if not (entry.opened or entry.recovered):
            raise SessionError(f"{entry.label} has not been opened, so it has nothing to save.")
        target = project_io.with_suffix(path) if path is not None else (
            entry.project_path or self._default_path(entry))
        self._claim_project(target, entry)
        if entry.file_signature is not None and file_signature(entry.file) != entry.file_signature:
            raise SessionError(f"The project file of {entry.label} changed on disk since the "
                               "analysis was last active. Open it to save it.")
        project = project_io.read_project(entry.file)
        base_dir = os.path.dirname(target)
        if entry.opened:
            manifest = {k: v for k, v in project.manifest.items() if k not in ("copy_of", "unsaved")}
            try:
                manifest["sequence"] = project_io.sequence_spec(entry.sequence, entry.source_dir, base_dir)
            finally:
                entry.sequence.release_frames()  # a pair's setup re-reads its two images
        else:
            manifest = project_io.rebase_manifest(project.manifest, base_dir)
        written = project_io.write_project(target, manifest, tracker_bytes=project.trackers)
        with self._change(WORKSPACE):
            self._drop_scratch(entry)
            entry.project_path = entry.file = written
            entry.file_is_scratch = False
            entry.file_signature = file_signature(written) if entry.opened else None
            entry.dirty = entry.unsaved = entry.recovered = False
            entry.copy_of = None
        return written

    @command
    def save_all_projects(self) -> List[str]:
        """Save every analysis that has unsaved changes (see :meth:`save_analysis`; one never
        saved goes next to its images). Returns the written paths. If some cannot be saved, the
        others still are, and a SessionError lists the failures."""
        active = self._active_entry()
        written, failed = [], []
        for entry in list(self._analyses):
            if not (self.state.has_unsaved_changes if entry is active else entry.unsaved):
                continue
            label = self._info(entry, entry is active).label
            try:
                written.append(self.save_analysis(self._analyses.index(entry)))
            except (OSError, ValueError) as exc:
                failed.append(f"{label}: {exc}")
        if failed:
            raise SessionError("Could not save " + ("this analysis" if len(failed) == 1 else
                               f"{len(failed)} analyses") + ":\n" + "\n".join(failed))
        return written

    @command(record=False)
    def recover_analyses(self, paths) -> List[int]:
        """Add crash-recovery copies (project files holding unsaved work) as analyses with
        unsaved changes; they open when switched to and save next to their original project.
        Each file is copied into the session's storage first, so the originals can be deleted
        afterwards. Returns their indices. Not recorded."""
        self._active_entry()
        entries = []
        try:
            for path in paths:
                path = os.path.abspath(os.fspath(path))
                manifest = project_io.read_manifest(path)
                folder = project_io.manifest_folder(manifest, os.path.dirname(path))
                spec = manifest["sequence"]
                stem = ("-".join(os.path.splitext(os.path.basename(p))[0]
                                 for p in spec["sources"]["absolute"])
                        if spec["kind"] == "pair" else None)
                entry = Analysis(folder=folder, label=self._manifest_label(manifest, folder),
                                 n_frames=manifest["frames"]["total"],
                                 summary=project_io.manifest_summary(manifest),
                                 recovered=True, copy_of=manifest.get("copy_of"), stem=stem)
                entry.file = self._scratch_path(entry)
                entry.file_is_scratch = True
                shutil.copyfile(path, entry.file)
                entry.has_scratch = True
                entries.append(entry)
        except BaseException:
            for entry in entries:
                self._drop_scratch(entry)
            raise
        with self._change(WORKSPACE):
            self._analyses.extend(entries)
        return [self._analyses.index(entry) for entry in entries]

    def checkpoint(self) -> None:
        """Keep the active analysis's scratch copy (its crash-recovery copy) current: written
        when it has unsaved changes the copy does not hold yet, removed when it has none.
        Raises OSError / ValueError if it cannot be written. Not a command: call it between
        commands (the GUI's autosave timer does, every minute)."""
        entry = self._active_entry()
        if entry is None:
            return
        if not self.state.has_unsaved_changes:
            self._drop_scratch(entry)
        elif not (entry.has_scratch and entry.scratch_key == self._content_key()):
            self._write_scratch(entry)

    # ---- workspace internals ------------------------------------------------------------
    def _content_key(self) -> Tuple[int, int]:
        """Identifies everything a project file stores about the live state."""
        return self.state.revision, self.state.settings_revision

    @contextmanager
    def _transition(self):
        """While one analysis is parked and another installed, the live state belongs to no
        entry yet: :meth:`_active_entry` must not mistake it for a new analysis."""
        self._transitioning += 1
        try:
            yield
        finally:
            self._transitioning -= 1

    def _unload_live(self) -> None:
        """No analysis is active (inside a change block): the session shows no sequence."""
        self.state.unload()
        self._active = None
        self._metrics_cache = self._export_cache = self._strain_cache = None
        self._plugin_states = {}
        self._plugins_reinstalled = True

    def _active_entry(self) -> Optional[Analysis]:
        """The active analysis (created for a sequence the workspace has not seen yet, e.g. a
        ProjectState handed to ``Session()``); None without a sequence."""
        if self._active is None and self.state.has_sequence and not self._transitioning:
            self._active = Analysis()
            self._analyses.append(self._active)
        return self._active

    def _analysis(self, index) -> Analysis:
        self._active_entry()
        index = _index(index, "analysis index")
        if not 0 <= index < len(self._analyses):
            raise IndexError(f"Analysis index {index} is outside 0..{len(self._analyses) - 1}"
                             if self._analyses else "No analysis is open.")
        return self._analyses[index]

    def _keys(self, entry: Analysis) -> List[str]:
        """The paths an analysis is found by: what it was opened as, and its project file."""
        project = self.state.project_path if entry is self._active else entry.project_path
        return [p for p in (entry.origin[1] if entry.origin else None, project) if p]

    def _entry_by_key(self, path) -> Optional[Analysis]:
        path = os.path.normcase(os.path.abspath(os.fspath(path)))
        return next((entry for entry in self._analyses
                     if any(os.path.normcase(os.path.abspath(k)) == path for k in self._keys(entry))),
                    None)

    def _target(self, analysis) -> Optional[Analysis]:
        """The analysis an ``analysis`` argument names (None: the active one, if any)."""
        active = self._active_entry()
        if analysis is None:
            return active
        if isinstance(analysis, (str, os.PathLike)):
            entry = self._entry_by_key(analysis)
            if entry is None:
                raise SessionError(f"No open analysis was opened from {os.fspath(analysis)}")
            return entry
        return self._analysis(analysis)

    @staticmethod
    def _folder_of(sequence, source_dir) -> str:
        """The image folder of a sequence (an image pair: its reference image's folder)."""
        if isinstance(sequence, AlignedImagePairSequence) or not source_dir:
            return os.path.dirname(os.path.abspath(sequence.paths[0]))
        return os.path.abspath(source_dir)

    @staticmethod
    def _manifest_label(manifest: dict, folder: str) -> str:
        spec = manifest["sequence"]
        if spec["kind"] == "pair":
            return " ↔ ".join(os.path.basename(p) for p in spec["sources"]["absolute"])
        return folder_label(folder)

    def _info(self, entry: Analysis, active: bool) -> AnalysisInfo:
        keys = self._keys(entry)
        key = keys[0] if keys else None
        if active:
            s = self.state
            return AnalysisInfo(
                label=sequence_label(s.sequence, s.source_dir),
                folder=self._folder_of(s.sequence, s.source_dir), project_path=s.project_path,
                active=True, opened=True, unsaved=s.has_unsaved_changes, n_frames=s.total_images,
                n_seeds=self.n_seeds, n_points=self.n_points, n_active=self.n_active,
                recovered=entry.recovered, key=key, flag=self._flag(entry), uid=entry.uid,
                pair=self._is_pair(entry))
        summary = entry.summary
        return AnalysisInfo(
            label=entry.label, folder=entry.folder, project_path=entry.project_path, active=False,
            opened=entry.opened, unsaved=entry.unsaved, n_frames=entry.n_frames,
            n_seeds=summary.get("seeds"), n_points=summary.get("points"),
            n_active=summary.get("active"), recovered=entry.recovered, error=entry.error, key=key,
            flag=self._flag(entry), uid=entry.uid, pair=self._is_pair(entry))

    def _sequence_of(self, entry: Analysis):
        """``(sequence, source_dir)`` of an analysis: the live ones while it is active, its
        parked ones (None, None before it was opened)."""
        if entry is self._active:
            return self.state.sequence, self.state.source_dir
        return entry.sequence, entry.source_dir

    def _entry_folder(self, entry: Analysis) -> Optional[str]:
        """The image folder of an analysis: of its live or parked sequence (an image pair: its
        reference image's folder), else what its listing says (None if nothing does)."""
        sequence, source_dir = self._sequence_of(entry)
        return self._folder_of(sequence, source_dir) if sequence is not None else entry.folder

    def _is_pair(self, entry: Analysis) -> bool:
        sequence, _ = self._sequence_of(entry)
        if sequence is not None:
            return isinstance(sequence, AlignedImagePairSequence)
        return entry.stem is not None or " ↔ " in entry.label  # listed: what its project says

    def _flag_slot(self, entry: Analysis) -> Optional[Tuple[str, str]]:
        """``(folder, key)``: where the quality flag of an analysis is kept (see
        :mod:`app.core.analysis_flags`), or None when it has no folder."""
        sequence, source_dir = self._sequence_of(entry)
        pair = self._is_pair(entry)
        folder = self._entry_folder(entry)
        # listed: what its folder or project says
        label = sequence_label(sequence, source_dir) if sequence is not None else entry.label
        if not folder:
            return None
        return os.path.abspath(folder), (label if pair else analysis_flags.FOLDER_KEY)

    def _flag(self, entry: Analysis) -> Optional[str]:
        """The quality flag of an analysis (read from its folder once, then cached)."""
        slot = self._flag_slot(entry)
        if slot is None:
            return None
        if entry.flag_cache is None or entry.flag_cache[0] != slot:
            entry.flag_cache = (slot, analysis_flags.read_flag(*slot))
        return entry.flag_cache[1]

    def _new_analysis(self, path: str) -> Analysis:
        """A listed (not yet opened) analysis for an image folder or a project file."""
        if os.path.isdir(path):
            n_images = len(discover(path))
            if not n_images:
                raise SessionError(f"No supported images were found in {path}")
            project = project_io.find_project(path)
            summary = {}
            if project is not None:
                try:
                    summary = project_io.manifest_summary(project_io.read_manifest(project))
                except ValueError:
                    pass  # reported when the analysis is opened
            return Analysis(folder=path, project=project, file=project, n_frames=n_images,
                            summary=summary, origin=("folder", path))
        if path.lower().endswith(project_io.SUFFIX) and os.path.isfile(path):
            manifest = project_io.read_manifest(path)
            folder = project_io.manifest_folder(manifest, os.path.dirname(path))
            return Analysis(folder=folder, project=path, file=path,
                            label=self._manifest_label(manifest, folder),
                            n_frames=manifest["frames"]["total"],
                            summary=project_io.manifest_summary(manifest),
                            origin=("project", path))
        raise SessionError(f"Not an image folder or an ECM Tracker project: {path}")

    def _find_analysis(self, candidate: Analysis, among=None) -> Optional[Analysis]:
        """The open analysis (or the one of ``among``) that ``candidate`` (a new folder or
        project) already is, if any."""
        kind, path = candidate.origin
        path = os.path.normcase(path)
        project = candidate.project_path and os.path.normcase(candidate.project_path)
        for entry in (self._analyses if among is None else among):
            if entry.origin and entry.origin[0] == kind and os.path.normcase(entry.origin[1]) == path:
                return entry
            other = self.state.project_path if entry is self._active else entry.project_path
            if project and other and os.path.normcase(os.path.abspath(other)) == project:
                return entry
        return None

    def _default_path(self, entry: Analysis) -> str:
        if entry.copy_of:
            directory = os.path.dirname(entry.copy_of)
            stem = os.path.splitext(os.path.basename(entry.copy_of))[0]
        else:
            sequence, _ = self._sequence_of(entry)
            directory = self._entry_folder(entry)
            if isinstance(sequence, AlignedImagePairSequence):
                stem = "-".join(os.path.splitext(os.path.basename(p))[0] for p in sequence.paths)
            else:
                stem = entry.stem or os.path.basename(os.path.normpath(directory)) or "project"
        taken = [self.state.project_path if e is self._active else e.project_path
                 for e in self._analyses if e is not entry]
        return project_io.free_project_path(directory, stem, [p for p in taken if p])

    def _storage(self) -> str:
        if self.storage_dir is not None:
            return os.path.abspath(self.storage_dir())
        if self._temporary_storage is None:
            path = tempfile.mkdtemp(prefix="ecmtracker-analyses-")
            weakref.finalize(self, shutil.rmtree, path, True)
            self._temporary_storage = os.path.abspath(path)
        return self._temporary_storage

    def _scratch_path(self, entry: Analysis) -> str:
        return os.path.join(self._storage(), entry.uid + project_io.SUFFIX)

    def _write_scratch(self, entry: Analysis) -> None:
        """Write the live state (``entry`` is active) to its scratch copy."""
        s = self.state
        self._write_project(self._scratch_path(entry), copy_of=s.project_path or entry.copy_of,
                            unsaved=s.has_unsaved_changes)
        entry.has_scratch, entry.scratch_key = True, self._content_key()

    def _drop_scratch(self, entry: Optional[Analysis]) -> None:
        if entry is None or not entry.has_scratch:
            return
        try:
            os.remove(self._scratch_path(entry))
        except OSError:
            pass  # already gone, or removed with the storage directory later
        entry.has_scratch, entry.scratch_key = False, None

    def _park(self, entry: Analysis) -> None:
        """Take the active analysis out of the live state: its data to disk (its own project
        file when that is still exactly the live state, else its scratch copy), its verified
        images (no decoded frames) and cleanup history into ``entry``. Raises, changing
        nothing, if the scratch copy cannot be written."""
        s = self.state
        key = self._content_key()
        own = (s.project_path is not None and entry.saved_state is not None
               and entry.saved_state == (key, file_signature(s.project_path)))
        if own:  # saved, and neither the state nor the file changed since
            self._drop_scratch(entry)
            entry.file, entry.file_is_scratch = s.project_path, False
            entry.file_signature = entry.saved_state[1]
        else:
            if not (entry.has_scratch and entry.scratch_key == key):
                self._write_scratch(entry)
            entry.file, entry.file_is_scratch = self._scratch_path(entry), True
            entry.file_signature = None
        entry.sequence, entry.source_dir = s.sequence, s.source_dir
        entry.pair_setup_path, entry.project_path = s.pair_setup_path, s.project_path
        entry.folder = self._folder_of(s.sequence, s.source_dir)
        entry.label = sequence_label(s.sequence, s.source_dir)
        entry.current_index = s.current_index
        entry.undo_stack = list(s.undo_stack)
        entry.dirty = s.content_changed
        entry.unsaved = s.has_unsaved_changes
        entry.n_frames = s.total_images
        entry.summary = self._summary()
        entry.saved_state = None  # describes the live state only
        entry.error = None
        s.sequence.release_frames()

    def _prepare_analysis(self, entry: Analysis, without_project: bool, progress) -> _Loaded:
        """Read and verify what activating ``entry`` installs (no state change)."""
        if entry.opened:
            if without_project:
                raise SessionError("This analysis is already open.")
            known = (entry.sequence, entry.source_dir) if entry.sequence.unchanged_on_disk() else None
            loaded = self._load_project_file(entry.file, progress, known)
            loaded.from_scratch = entry.file_is_scratch
            return loaded
        if without_project:
            if entry.recovered or entry.folder is None:
                raise SessionError("Only an image folder can be opened without its project.")
            return self._load_images(entry.folder, progress)
        file = entry.file
        if entry.origin is not None and entry.origin[0] == "folder":
            # The folder's project now: it may have been saved or removed since it was listed.
            file = entry.file = entry.project_path = project_io.find_project(entry.folder)
        if file is None:
            return self._load_images(entry.folder, progress)
        loaded = self._load_project_file(file, progress)
        loaded.from_scratch = entry.file_is_scratch  # a recovered copy
        return loaded

    def _install_analysis(self, entry: Analysis, loaded: _Loaded) -> None:
        """Make ``entry`` the active analysis with the verified ``loaded`` as its content
        (inside the caller's change block and transition, nothing active any more)."""
        s = self.state
        reused = entry.opened and loaded.sequence is entry.sequence
        scratch = loaded.from_scratch
        # The parked extras belong to exactly this content: its scratch copy, or its own project
        # file unchanged since it was parked.
        extras = entry.opened and (scratch or (entry.file_signature is not None
                                               and file_signature(loaded.path) == entry.file_signature))
        self._install_sequence(loaded.sequence, loaded.source_dir,
                               entry.pair_setup_path if reused else None)
        self._apply_loaded(loaded)
        with self._change(FRAME, MASK, PROJECT, WORKSPACE):
            if extras:
                s.set_current(entry.current_index)
                if s.result is not None:
                    s.undo_stack = list(entry.undo_stack)
            s.project_path = entry.project_path if scratch else loaded.path
            if scratch and entry.dirty:
                s.mark_unsaved(has_work=entry.unsaved)
            elif loaded.path is not None:
                self._mark_saved()
            key = self._content_key()
            if scratch:
                entry.scratch_key = key  # the copy holds exactly this state
            entry.saved_state = ((key, file_signature(loaded.path))
                                 if loaded.path is not None and not scratch else None)
            entry.sequence = entry.file_signature = None
            entry.undo_stack = []
            entry.error = None
            self._active = entry
