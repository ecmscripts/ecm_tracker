"""The MTS Uniaxial engine: the experiment project and every workflow step (Qt-free).

``session.plugin("mts_uniaxial")``. It owns the only :class:`MtsProjectState` and drives the core
through the session (load the sequence in acquisition-log order, set the tracked range, persist and
restore tracking). The plugin window is a view over it: every button and field calls one of the
commands below, so the same workflow runs from a script, headless, and replays from a macro.

Integrity rules (unchanged from the window-only implementation): steps form a strict dependency
chain (:class:`~.state.Step`); editing a step wipes everything downstream, in memory and on disk;
any change of the tracked range, result or active mask — made here or anywhere else — re-persists
``trackers.npz`` and invalidates exports.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from app.plugins import (
    Change,
    OperationCancelled,
    PluginEngine,
    SessionError,
    command,
    require_float,
    require_int,
)
from app.plugins.analysis import ransac_parameters

from . import kinematics, parsers, project_io, sync
from .reference_algorithms import ELASTIC_ENERGY, PREFORCE, REGISTRY, _elastic_energy_index, elastic_energy_minimum
from .state import STEP_ARTIFACTS, MtsProjectState, Step

DEFAULT_IMAGES_SUBDIR = "veddac"
DEFAULT_SENSOR_REL = "mts/specimen.dat"
LOG_NAME = "VDCCam.log"
DEFAULT_PREFORCE_N = 0.1
FORCE_BASES = ("reference_change", "absolute")

# Per-frame derived-measures columns: (key, header, always_on). "always_on" columns (the
# time/frame anchors) are written unconditionally; the others are selectable.
MEASURE_COLUMNS = [
    ("frame_global", "frame_global", True),
    ("time_s", "time_s", True),
    ("lambda_1", "lambda_1", False),
    ("lambda_2", "lambda_2", False),
    ("eps_1", "eps_1", False),
    ("eps_2", "eps_2", False),
    ("eps_2_ico", "eps_2_ico", False),
    ("pk_stress_MPa", "pk_stress_MPa", False),
    ("cauchy_stress_MPa", "cauchy_stress_MPa", False),
    ("force_N", "force_N", False),
    ("displacement_mm", "displacement_mm", False),
    ("angle_deg", "angle_deg", False),
    ("n_points", "n_points", False),
    ("in_range", "in_range", True),
]
MEASURE_INT_KEYS = {"frame_global", "n_points", "in_range"}
OPTIONAL_MEASURES = tuple(key for key, _header, always in MEASURE_COLUMNS if not always)
CAUCHY = "cauchy_stress_MPa"  # valid only for an incompressible material

# Every artifact filename, for clearing a project folder before a fresh load.
_ALL_FILES = [f for files in STEP_ARTIFACTS.values() for f in files]


class ProjectExistsError(SessionError):
    """``load_experiment`` found a saved project but was not told whether to resume it."""


class ResumeError(SessionError):
    """The saved project cannot be resumed (its raw files changed or its manifest is damaged)."""


def _path_key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _fmt_cell(key, val) -> str:
    if key in MEASURE_INT_KEYS:
        return str(int(val))
    v = float(val)
    return "nan" if not np.isfinite(v) else f"{v:.6g}"


_FOREIGN_FOLDER_TEXT = (
    "The MTS project in {folder} holds a different state of this experiment than this analysis "
    "(e.g. work done there after this project was saved). This analysis leaves that folder "
    "untouched: its MTS steps (sync, crop, reference) and exports cannot be changed here. To "
    "continue the folder's work, load the experiment in the MTS Uniaxial window and resume it; "
    "to replace it, load it and start fresh.")


def _energy_fit_index(displacement, force) -> int:
    """The elastic-energy reference of a search window: the unchanged fit of
    :func:`~.reference_algorithms.elastic_energy_minimum`, without that function's fallback to
    index 0 (too few samples, failed or degenerate fit), which would silently zero every
    quantity at the window's first sample. Raises SessionError instead."""
    u = np.asarray(displacement, dtype=float)
    f = np.asarray(force, dtype=float)
    if u.size < 20:
        raise SessionError("The elastic-energy fit needs at least 20 sensor samples in the "
                           "search window.")
    try:
        return int(_elastic_energy_index(u, f))
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        raise SessionError(
            f"The elastic-energy fit failed in this search window ({exc}). Limit the search "
            "window to the loading ramp (e.g. exclude a displacement hold at its start), or "
            "use another reference method.") from exc


class MtsUniaxialEngine(PluginEngine):
    """MTS uniaxial tensile test: sync force/displacement with the images, set the range, export.

    ``session.plugin("mts_uniaxial")``. The workflow, in order (each step invalidates the ones
    after it)::

        mts = session.plugin("mts_uniaxial")
        mts.set_specimen(10.0, 0.5)                       # cross-section in mm (a parameter)
        mts.load_experiment(r"C:/data/specimen-3", resume=False)   # veddac/ + mts/specimen.dat
        mts.set_force_channel("average")                  # "A", "B" or "average"
        mts.set_offset(0.0)                               # ms; + = sensor recorded later
        mts.set_crop(120, 4800)                           # first/last sensor sample
        mts.detect_reference("Set preforce", preforce=0.1)  # sets the core's reference..last
        session.set_roi_rectangle(60, 50, 240, 180)       # then track in the core
        session.detect_corners()
        session.track()
        mts.apply_ransac()                                # homogeneous-motion outlier filter
        mts.export_aligned()                              # coords + aligned force/displacement
        mts.export_measures()                             # strains, stretches, stresses per frame

    Work is saved in ``<root>/mts_uniaxial_project/`` after every step; reopen it with
    ``load_experiment(root, resume=True)``. The experiment is also saved with the app's project
    (``session.save_project``) and restored when that project is opened again, together with its
    tracking. Reads: ``state`` (the project; read-only),
    ``kinematics()``, ``per_frame_force_N()``, ``aligned_force_displacement()``,
    ``ransac_outliers()``, ``summary()``. Algorithms for ``detect_reference``: ``ALGORITHMS``.
    """

    # Change kinds (what an engine listener receives).
    PROJECT = "project"      # an experiment was loaded, resumed or detached: everything changed
    SYNC = "sync"            # force channel / temporal offset
    CROP = "crop"            # experiment window
    REFERENCE = "reference"  # reference frame set or invalidated
    MATERIAL = "material"    # specimen cross-section, incompressibility, force basis, loading axis
    TRACKING = "tracking"    # tracking persisted / invalidated, exports written / invalidated

    ALGORITHMS = tuple(REGISTRY)
    FORCE_CHANNELS = sync.FORCE_CHANNELS
    FORCE_BASES = FORCE_BASES
    OPTIONAL_MEASURES = OPTIONAL_MEASURES

    def __init__(self, ctx):
        super().__init__(ctx)
        self.state = MtsProjectState()
        self._generation = 0  # bumped whenever `state` is replaced (cache keys)
        self._kin_cache = None  # (key, KinematicsSeries)

    # ================================================================== reads
    @property
    def ready(self) -> bool:
        """True once a reference is set and the core has a tracking result (post-processing)."""
        return self.state.done(Step.REFERENCE) and self.ctx.has_result

    @staticmethod
    def has_project(root) -> bool:
        """True if ``root`` holds a saved MTS Uniaxial project."""
        return os.path.isfile(os.path.join(project_io.project_dir(os.fspath(root)), project_io.MANIFEST))

    def sensor_to_image(self, sensor_index: int) -> int:
        """Global image frame nearest to sensor sample ``sensor_index`` (with the offset applied)."""
        st = self._require(Step.LOAD)
        return sync.sensor_index_to_image_index(
            sensor_index, sync.sensor_time_ms(st.sensor), st.image_log.time_ms, st.offset_ms
        )

    def aligned_force_displacement(self):
        """``(displacement, force, in_range)`` interpolated at every global image frame (not
        zeroed). The exports and plots use exactly these values."""
        st = self._require(Step.LOAD)
        sen, log = st.sensor, st.image_log
        stms = sync.sensor_time_ms(sen)
        disp_img, _ = sync.interp_to_images(
            log.time_ms, stms, sync.composite_displacement(sen), st.offset_ms)
        force_img, in_range = sync.interp_to_images(
            log.time_ms, stms, sync.composite_force(sen, st.force_channel), st.offset_ms)
        return disp_img, force_img, in_range

    def kinematics(self):
        """Per-frame :class:`KinematicsSeries` (stretches, strains, directions) of the active
        points over the tracked range, or ``None`` before a reference and a tracking result."""
        if not self.ready:
            self._kin_cache = None
            return None
        st, ctx = self.state, self.ctx
        key = (ctx.revision, self._generation, st.loading_axis_deg)
        if self._kin_cache is None or self._kin_cache[0] != key:
            coords = ctx.coords(active_only=True)
            log = st.image_log
            if coords is None or coords.shape[1] == 0 or log is None:
                return None
            status = ctx.track_status(active_only=True)
            ref = ctx.reference_index
            img_t = np.array([log.time_ms[ref + t] for t in range(ctx.frame_count)])
            series = kinematics.compute_series(coords, img_t, status, loading_axis_deg=st.loading_axis_deg)
            self._kin_cache = (key, series)
        return self._kin_cache[1]

    def per_frame_force_N(self):
        """Per-frame force (N) over the tracked range — the change from the reference frame for
        the ``"reference_change"`` force basis, absolute otherwise; NaN outside the sensor's time
        coverage. ``None`` before a reference and a tracking result."""
        if not self.ready:
            return None
        _disp, force_img, in_range = self.aligned_force_displacement()
        ref, n = self.ctx.reference_index, self.ctx.frame_count
        zero = float(force_img[ref]) if self.state.force_basis == "reference_change" else 0.0
        values = np.array([force_img[ref + t] - zero for t in range(n)])
        values[~in_range[ref:ref + n]] = np.nan
        return values

    def ransac_outliers(self, *, sample_size: int = 6, reproj: float = 3.0, max_iters: int = 2000,
                        confidence: float = 0.99):
        """Run RANSAC (reference → last frame, all active points) without applying it.

        Returns ``(outliers, None)`` — a bool mask over the active points, True = a point
        :meth:`apply_ransac` would drop — or ``(None, reason)`` when the fit cannot run. Points
        not valid at both the reference and the last frame are never judged (kept). Invalid
        parameters raise ``ValueError``."""
        params = ransac_parameters(sample_size, reproj, max_iters, confidence)
        if not self.ready:
            return None, "Run tracking and set a reference frame first."
        ctx = self.ctx
        coords = ctx.coords(active_only=True)
        if coords is None or coords.shape[1] < kinematics.MIN_FIT_POINTS:
            return None, "Need at least 3 active points to filter."
        last = ctx.frame_count - 1
        status = ctx.track_status(active_only=True)
        if status is not None:
            valid = (status[0] == 1) & (status[last] == 1)
        else:
            valid = np.ones(coords.shape[1], dtype=bool)
        vidx = np.where(valid)[0]
        if vidx.size < kinematics.MIN_FIT_POINTS:
            return None, "Too few points are valid at both the reference and the last frame."
        M, inliers = kinematics.ransac_affine(coords[0][vidx], coords[last][vidx], **params)
        if M is None:
            return None, "No consensus affine found."
        outliers = np.zeros(ctx.n_active, dtype=bool)
        outliers[vidx[~inliers]] = True  # points invalid at ref-or-last are not judged, so kept
        return outliers, None

    def default_measures(self) -> Tuple[str, ...]:
        """The measure columns :meth:`export_measures` writes by default (Cauchy stress only for
        an incompressible material)."""
        return tuple(k for k in OPTIONAL_MEASURES if k != CAUCHY or self.state.incompressible)

    def summary(self) -> str:
        """A human-readable description of the project and its progress."""
        st = self.state
        if not st.done(Step.LOAD):
            return "MTS Uniaxial: no experiment loaded."
        sen, log = st.sensor, st.image_log
        lines = [
            f"MTS Uniaxial project in {st.root}",
            f"  data      : {log.n_images} images, {sen.n_samples} sensor samples",
            f"  sync      : force {st.force_channel}, offset {st.offset_ms:g} ms",
            f"  crop      : samples {st.crop_start}..{st.crop_end}",
        ]
        if st.done(Step.REFERENCE):
            lines.append(f"  reference : frame {st.ref_image_global} -> last {st.last_image_global} "
                         f"({st.ref_algorithm})")
        else:
            lines.append("  reference : not set")
        axis = "major principal (tensile)" if st.loading_axis_deg is None else f"{st.loading_axis_deg:g} deg"
        lines.append(f"  specimen  : {st.material_width:g} x {st.material_thickness:g} mm, "
                     f"{'incompressible' if st.incompressible else 'compressible'}, "
                     f"force {st.force_basis.replace('_', ' ')}, axis {axis}")
        lines.append(f"  progress  : {Step(st.completed_through).name if st.completed_through >= 0 else 'none'}")
        return "\n".join(lines)

    # ================================================================== commands: load
    @command
    def load_experiment(self, root, *, images: Optional[str] = None,
                        sensor: Optional[str] = None, resume: Optional[bool] = None) -> bool:
        """Load an experiment: the images in acquisition-log order plus the MTS sensor stream.

        ``images`` (the frames + ``VDCCam.log``) and ``sensor`` (the ``.dat`` file, or a folder
        holding one) are relative to ``root`` unless absolute; None means the saved project's
        files when resuming, else :data:`DEFAULT_IMAGES_SUBDIR` / :data:`DEFAULT_SENSOR_REL`.
        When ``root`` already holds a saved project, ``resume=True`` resumes it (channel, crop,
        reference and tracking are restored; files given that are not the project's are refused)
        and ``resume=False`` starts fresh, overwriting it; ``resume=None`` then raises
        :class:`ProjectExistsError`. Returns True if a project was resumed. The specimen
        parameters (``set_specimen`` …) carry over into a fresh load."""
        root = os.fspath(root)
        if not root or not os.path.isdir(root):
            raise SessionError(f"Experiment root folder not found:\n{root}")
        exists = self.has_project(root)
        if exists and resume is None:
            raise ProjectExistsError(
                f"An MTS Uniaxial project already exists in {root}. Pass resume=True to resume it "
                "or resume=False to start fresh and overwrite it.")
        if resume:
            if not exists:
                raise SessionError(f"There is no saved MTS Uniaxial project in {root} to resume.")
            resumed = project_io.load_project(root)
            if resumed is None:
                raise ResumeError(
                    "The saved project could not be resumed (its raw sensor/log files changed, or its "
                    "manifest is unreadable). Load with resume=False to start fresh and overwrite the "
                    "saved project, including any saved tracking.")
            if images is not None or sensor is not None:
                # Resuming restores the project's own files; never silently swap in others.
                images_dir, sensor_path, _ = self._resolve_inputs(
                    root, resumed.images_dir if images is None else images,
                    resumed.sensor_file if sensor is None else sensor)
                for given, saved, what in ((images_dir, resumed.images_dir, "images folder"),
                                           (sensor_path, resumed.sensor_file, "sensor file")):
                    if _path_key(given) != _path_key(saved):
                        raise SessionError(
                            f"The saved project uses the {what}\n{saved}\nnot the selected\n{given}\n\n"
                            "Resume with the project's files, or start fresh (resume=False) to "
                            "use the selected ones.")
            self._adopt_state(resumed)
            return True
        images_dir, sensor_path, log_path = self._resolve_inputs(
            root, DEFAULT_IMAGES_SUBDIR if images is None else images,
            DEFAULT_SENSOR_REL if sensor is None else sensor)
        image_log = parsers.parse_image_log(log_path)
        sensor_data = parsers.parse_sensor(sensor_path)
        ordered = parsers.resolve_image_paths(image_log, images_dir)
        self._fresh_load(root, images_dir, sensor_path, log_path, image_log, sensor_data, ordered)
        return False

    def saved_inputs(self, root) -> Optional[Tuple[str, str]]:
        """``(images folder, sensor file)`` a resume of the project in ``root`` uses, or None
        when ``root`` holds no readable project (nothing is parsed)."""
        return project_io.saved_inputs(os.fspath(root))

    def check_inputs(self, root, images: str, sensor: str) -> dict:
        """Where ``images`` and ``sensor`` (as for :meth:`load_experiment`) resolve below
        ``root``, without parsing anything: ``{"images": (images_dir, log_path) or None,
        "sensor": path or None, "images_error": str or None, "sensor_error": str or None}``."""
        root = os.fspath(root)
        result = {"images": None, "sensor": None, "images_error": None, "sensor_error": None}
        try:
            result["images"] = self._resolve_images(root, images)
        except SessionError as exc:
            result["images_error"] = str(exc)
        try:
            result["sensor"] = self._resolve_sensor(root, sensor)
        except SessionError as exc:
            result["sensor_error"] = str(exc)
        return result

    @staticmethod
    def _resolve_path(root: str, text) -> Optional[str]:
        text = os.fspath(text).strip()
        if not text:
            return None
        return text if os.path.isabs(text) else os.path.join(root, text)

    @classmethod
    def _resolve_images(cls, root: str, images) -> Tuple[str, str]:
        images_dir = cls._resolve_path(root, images)
        if not (images_dir and os.path.isdir(images_dir)):
            raise SessionError(f"Images folder not found:\n{images_dir}")
        log_path = os.path.join(images_dir, LOG_NAME)
        if not os.path.isfile(log_path):
            logs = sorted(glob.glob(os.path.join(images_dir, "*.log")))
            if not logs:
                raise SessionError(f"No image log ({LOG_NAME} or *.log) found in:\n{images_dir}")
            log_path = logs[0]
        return images_dir, log_path

    @classmethod
    def _resolve_sensor(cls, root: str, sensor) -> str:
        sensor_path = cls._resolve_path(root, sensor)
        if sensor_path and os.path.isdir(sensor_path):  # a folder was given — find the .dat inside
            dats = sorted(glob.glob(os.path.join(sensor_path, "*.dat")))
            sensor_path = dats[0] if dats else sensor_path
        if not (sensor_path and os.path.isfile(sensor_path)):
            raise SessionError(f"Sensor file not found:\n{sensor_path}")
        return sensor_path

    @classmethod
    def _resolve_inputs(cls, root: str, images: str, sensor: str):
        images_dir, log_path = cls._resolve_images(root, images)
        sensor_path = cls._resolve_sensor(root, sensor)
        return images_dir, sensor_path, log_path

    def _load_sequence(self, paths, root) -> None:
        """Install the experiment's frames in the core (validated first; nothing changes on error)."""
        try:
            self.ctx.session.load_sequence(list(paths), root)
        except OperationCancelled:
            raise
        except Exception as exc:
            raise SessionError(f"The experiment's images could not be loaded: {exc}") from exc

    def _set_state(self, st: MtsProjectState) -> None:
        self.state = st
        self._generation += 1
        self._kin_cache = None

    def _fresh_load(self, root, images_dir, sensor_path, log_path, image_log, sensor, ordered) -> None:
        old = self.state
        st = MtsProjectState()
        st.root, st.images_dir, st.sensor_file, st.log_path = root, images_dir, sensor_path, log_path
        st.image_log, st.sensor, st.ordered_paths = image_log, sensor, ordered
        st.force_channel, st.offset_ms = "average", 0.0
        st.crop_start, st.crop_end = 0, sensor.n_samples - 1
        # The specimen parameters are properties of the specimen, not of the loaded files.
        st.material_width, st.material_thickness = old.material_width, old.material_thickness
        st.incompressible, st.force_basis = old.incompressible, old.force_basis
        st.loading_axis_deg = old.loading_axis_deg
        st.completed_through = int(Step.CROP)  # channel + crop have valid defaults
        # Validate and install the sequence before touching an existing on-disk project. A corrupt
        # candidate therefore cannot wipe a resumable project. If persistence later fails, the
        # successfully loaded experiment remains usable in memory and the user gets a warning.
        self._load_sequence(ordered, root)
        with self._change(self.PROJECT):
            self._set_state(st)
        try:
            self._wipe_artifacts(root, _ALL_FILES)  # clear a stale project
            project_io.save_load(st)
            project_io.save_channel(st)
            project_io.save_crop(st)
        except OSError as exc:
            self.ctx.warn("The experiment is loaded in memory, but its project files could not be "
                          f"written:\n\n{exc}")
        self.ctx.status(f"Loaded {image_log.n_images} images and {sensor.n_samples} sensor samples.")

    def _adopt_state(self, st: MtsProjectState) -> None:
        """Take over a resumed project: load the sequence, re-apply the range, restore tracking."""
        self._load_sequence(st.ordered_paths, st.root)
        with self._change(self.PROJECT):
            self._set_state(st)
        session = self.ctx.session
        if st.done(Step.REFERENCE) and st.ref_image_global is not None:
            session.set_frame_range(int(st.ref_image_global), int(st.last_image_global))
            session.set_current_frame(int(st.ref_image_global))
            if st.done(Step.TRACK):
                self._restore_trackers(st)
        self.ctx.status("Resumed MTS Uniaxial project.")

    def _restore_trackers(self, st: MtsProjectState) -> None:
        """Reinstall the saved core tracking result (``trackers.npz``). A missing or unreadable
        file degrades gracefully to the REFERENCE-only resume."""
        path = os.path.join(project_io.project_dir(st.root), "trackers.npz")
        try:
            self.ctx.session.load_trackers(path, expected_range=(st.ref_image_global, st.last_image_global))
        except (OSError, ValueError) as exc:
            with self._change(self.TRACKING):
                st.completed_through = int(Step.REFERENCE)
            self.ctx.status(f"Could not restore trackers: {exc}")

    # ================================================================== commands: sync / crop
    @command(coalesce=True)
    def set_force_channel(self, channel: str) -> None:
        """Force signal: clamp ``"A"``, clamp ``"B"`` or their ``"average"``. Invalidates the
        reference (displacement is always clamp A + clamp B)."""
        st = self._require(Step.LOAD)
        self._require_own_folder()
        if channel not in sync.FORCE_CHANNELS:
            raise ValueError(f"Force channel must be one of {', '.join(sync.FORCE_CHANNELS)}, got {channel!r}")
        if channel != st.force_channel:
            self._change_sync(channel, st.offset_ms)

    @command(coalesce=True)
    def set_offset(self, offset_ms: float) -> None:
        """Temporal offset in ms added to the sensor timeline (positive = the sensor recorded later
        than the images). Invalidates the reference."""
        st = self._require(Step.LOAD)
        self._require_own_folder()
        offset_ms = require_float(offset_ms, "offset_ms")
        if offset_ms != st.offset_ms:
            self._change_sync(st.force_channel, offset_ms)

    def _change_sync(self, channel: str, offset_ms: float) -> None:
        st = self.state
        with self._change(self.SYNC, self.REFERENCE):
            st.force_channel, st.offset_ms = channel, offset_ms
            files = st.invalidate_from(Step.REFERENCE)  # offset/channel feed the reference, not the crop
            self._wipe_artifacts(st.root, files)
            st.completed_through = int(Step.CROP)
        try:
            project_io.save_channel(st)
        except OSError as exc:
            self.ctx.warn(f"Could not save channel settings:\n\n{exc}")

    @command(coalesce=True)
    def set_crop(self, start: int, end: int) -> None:
        """Experiment window: first and last sensor sample (inclusive). Invalidates the reference."""
        st = self._require(Step.LOAD)
        self._require_own_folder()
        start, end = require_int(start, "start"), require_int(end, "end")
        n = st.sensor.n_samples
        if not 0 <= start <= end < n:
            raise IndexError(f"Crop must satisfy 0 <= start <= end < {n}; got start={start}, end={end}")
        if (start, end) == (st.crop_start, st.crop_end):
            return
        with self._change(self.CROP, self.REFERENCE):
            st.crop_start, st.crop_end = start, end
            files = st.invalidate_from(Step.REFERENCE)
            self._wipe_artifacts(st.root, files)
            st.completed_through = int(Step.CROP)
        try:
            project_io.save_crop(st)
        except OSError as exc:
            self.ctx.warn(f"Could not save crop settings:\n\n{exc}")

    # ================================================================== commands: reference
    @command
    def detect_reference(self, algorithm: str, *, search: Optional[Sequence[int]] = None,
                         preforce: float = DEFAULT_PREFORCE_N) -> int:
        """Find the zero-stress reference with ``algorithm`` (one of :attr:`ALGORITHMS`) and set
        the core's tracked range to reference .. crop end. Returns the reference frame.

        ``search=(first, last)`` limits the search to a sub-window of the crop (sensor samples;
        default: the whole crop). ``preforce`` is the threshold (N) of ``"Set preforce"``.
        Displacement and force are zeroed at the reference frame."""
        st = self._require(Step.CROP)
        self._require_own_folder()
        fn = REGISTRY.get(algorithm)
        if fn is None:
            raise ValueError(f"Unknown reference algorithm {algorithm!r}. Available: {', '.join(REGISTRY)}")
        if search is None:
            lo, hi = st.crop_start, st.crop_end
        else:
            lo, hi = (require_int(v, "search bound") for v in search)
            if not st.crop_start <= lo <= hi <= st.crop_end:
                raise IndexError(f"search must lie inside the crop {st.crop_start}..{st.crop_end}; got {lo}..{hi}")
        preforce = require_float(preforce, "preforce")
        sen = st.sensor
        disp = sync.composite_displacement(sen)[lo:hi + 1]
        force = sync.composite_force(sen, st.force_channel)[lo:hi + 1]
        # Keep the published-in-preparation energy method exactly as implemented (its own
        # failures are reported by _energy_fit_index). Other methods can distinguish failed
        # detection from a genuine first-sample result.
        if algorithm != ELASTIC_ENERGY:
            if disp.size < 3 or not np.isfinite(disp).all() or not np.isfinite(force).all():
                raise SessionError("Reference search needs at least three finite samples.")
            if algorithm == PREFORCE and not np.any(force > preforce):
                raise SessionError("No sample exceeds the preforce threshold.")
            if algorithm.startswith("Force onset"):
                base = force[:max(3, int(round(.05 * force.size)))]
                if not np.any(force > base.mean() + 5 * max(base.std(), 1e-9)):
                    raise SessionError("No force onset found in this search window.")
            if algorithm.startswith("Force-displacement knee") and (np.ptp(disp) == 0 or np.ptp(force) == 0):
                raise SessionError("The reference window has no identifiable knee.")
        # local index within the sub-window -> absolute sensor index -> nearest global image frame.
        if fn is elastic_energy_minimum:
            local = _energy_fit_index(disp, force)
        else:
            local = int(fn(disp, force, preforce) if algorithm == PREFORCE else fn(disp, force))
        abs_idx = lo + max(0, min(local, hi - lo))
        last_idx = self.sensor_to_image(st.crop_end)  # last frame is the crop end, not the sub-window
        ref_idx = self.sensor_to_image(abs_idx)
        params = {"search_start": lo, "search_end": hi, "preforce": preforce}
        self._apply_reference(ref_idx, max(ref_idx, last_idx), algorithm, abs_idx, params)
        return self.state.ref_image_global

    @command
    def set_reference(self, frame: int) -> int:
        """Set the reference frame by hand (global index); the last frame stays at the crop end
        (or the current last frame). Sets the core's tracked range. Returns the frame."""
        st = self._require(Step.CROP)
        self._require_own_folder()
        frame = require_int(frame, "frame")
        if not 0 <= frame < st.image_log.n_images:
            raise IndexError(f"Reference frame must be in 0..{st.image_log.n_images - 1}, got {frame}")
        last = st.last_image_global
        if last is None:
            last = self.sensor_to_image(st.crop_end)
        params = dict(st.reference_parameters) or {
            "search_start": st.crop_start, "search_end": st.crop_end, "preforce": DEFAULT_PREFORCE_N}
        self._apply_reference(frame, max(frame, int(last)), "manual override", None, params)
        return self.state.ref_image_global

    def _apply_reference(self, ref_global: int, last_global: int, algo: str, sensor_idx, params: dict) -> None:
        st = self.state
        session = self.ctx.session
        m = st.image_log.n_images
        ref_global = max(0, min(int(ref_global), m - 1))
        last_global = max(ref_global, min(int(last_global), m - 1))
        disp_img, force_img, covered = self.aligned_force_displacement()
        if not covered[ref_global]:
            raise SessionError(f"Reference frame {ref_global} is outside the synchronized sensor coverage.")
        same_range = (session.reference_index, session.last_index) == (ref_global, last_global)
        keep_tracking = same_range and session.has_result
        with self._change(self.REFERENCE, self.TRACKING):
            st.ref_algorithm = algo
            st.reference_parameters = dict(params)
            st.ref_sensor_index = int(sensor_idx) if sensor_idx is not None else None
            st.ref_image_global = ref_global
            st.last_image_global = last_global
            st.zero_disp = float(disp_img[ref_global])
            st.zero_force = float(force_img[ref_global])
            files = st.invalidate_from(Step.EXPORT if keep_tracking else Step.TRACK)
            self._wipe_artifacts(st.root, files)
            st.completed_through = int(Step.REFERENCE)
            try:
                project_io.save_reference(st)
            except OSError as exc:
                st.invalidate_from(Step.REFERENCE)
                raise OSError(f"Could not save the reference:\n\n{exc}") from exc
        # Drive the core: the tracked range is reference .. last (moving the reference clears the
        # ROI and seeds; a changed range discards the tracking result).
        session.set_frame_range(ref_global, last_global)
        if keep_tracking:
            self._persist_trackers()
        session.set_current_frame(ref_global)  # show the reference frame so the ROI can be drawn there
        self.ctx.status(f"Reference frame {ref_global}, last frame {last_global} ({algo}).")

    # ================================================================== commands: specimen
    @command(coalesce=True)
    def set_specimen(self, width_mm: float, thickness_mm: float) -> None:
        """Reference cross-section of the specimen in mm (A₀ = width × thickness). A parameter,
        not a workflow step: it never invalidates tracking, only a previous ``measures.csv``."""
        width, thickness = require_float(width_mm, "width_mm"), require_float(thickness_mm, "thickness_mm")
        if width <= 0 or thickness <= 0:
            raise ValueError("Specimen width and thickness must be positive (mm)")
        st = self.state
        if (width, thickness) != (st.material_width, st.material_thickness):
            with self._change(self.MATERIAL):
                st.material_width, st.material_thickness = width, thickness
                self._material_changed()

    @command(coalesce=True)
    def set_incompressible(self, incompressible: bool) -> None:
        """Incompressible material (enables Cauchy stress and the incompressible predictions)."""
        if not isinstance(incompressible, (bool, np.bool_)):
            raise ValueError(f"incompressible must be True or False, got {incompressible!r}")
        st = self.state
        if bool(incompressible) != st.incompressible:
            with self._change(self.MATERIAL):
                st.incompressible = bool(incompressible)
                self._material_changed()

    @command(coalesce=True)
    def set_force_basis(self, basis: str) -> None:
        """Stress force basis: ``"reference_change"`` (change from the reference frame) or
        ``"absolute"`` (measured force, including the preload)."""
        if basis not in FORCE_BASES:
            raise ValueError(f"Force basis must be one of {', '.join(FORCE_BASES)}, got {basis!r}")
        st = self.state
        if basis != st.force_basis:
            with self._change(self.MATERIAL):
                st.force_basis = basis
                self._material_changed()

    @command(coalesce=True)
    def set_loading_axis(self, degrees: Optional[float]) -> None:
        """Measured loading axis in the reference image (degrees clockwise from +x, -180..180), or
        ``None`` to assume the major principal stretch is axial (tensile tests only)."""
        if degrees is not None:
            degrees = require_float(degrees, "degrees")
            if not -180.0 <= degrees <= 180.0:
                raise ValueError(f"The loading axis must be within -180..180 degrees, got {degrees}")
        st = self.state
        if degrees != st.loading_axis_deg:
            with self._change(self.MATERIAL):
                st.loading_axis_deg = degrees
                self._material_changed()

    def _material_changed(self) -> None:
        st = self.state
        if st.done(Step.LOAD):
            # Material parameters feed measures.csv. Remove that derived file rather than leaving
            # a stale stress table beside a manifest containing the new specimen dimensions.
            self._wipe_artifacts(st.root, ["measures.csv"])
            try:
                project_io.save_manifest(st)  # persisted, but NOT a Step: tracking stays valid
            except OSError as exc:
                self.ctx.status(f"Could not save material parameters: {exc}")

    # ================================================================== commands: post-processing
    @command
    def apply_ransac(self, *, sample_size: int = 6, reproj: float = 3.0, max_iters: int = 2000,
                     confidence: float = 0.99) -> int:
        """Fit one affine map reference → last frame across all active points and drop the
        outliers through the core's undoable active set. Returns how many points were dropped."""
        outliers, info = self.ransac_outliers(sample_size=sample_size, reproj=reproj,
                                              max_iters=max_iters, confidence=confidence)
        if outliers is None:
            raise SessionError(f"{info} Nothing applied.")
        dropped = int(outliers.sum())
        if dropped:
            self.ctx.apply_keep_mask(~outliers)
            self._mask_changed()  # our own mask change: persist it like anyone else's
        return dropped

    @command
    def export_aligned(self) -> List[str]:
        """Write the tracked coordinates (active points valid on every frame) with the per-frame
        interpolated, zeroed displacement and force into a new export generation of the project
        folder. Returns the written paths."""
        st, ctx = self._require_tracked()
        self._require_own_folder()
        coords = ctx.coords(active_only=True)
        if coords is None or coords.shape[1] == 0:
            raise SessionError("There are no active points to export.")
        status = ctx.track_status(active_only=True)
        fully_valid = np.all(status == 1, axis=0) if status is not None else np.ones(coords.shape[1], dtype=bool)
        if not fully_valid.any():
            raise SessionError("There are no active points valid for every frame.")
        coords = coords[:, fully_valid, :]
        point_ids = ctx.point_indices()[fully_valid]
        disp_img, force_img, in_range = self.aligned_force_displacement()
        log = st.image_log
        # Zero against the actual current reference frame, so the reference always exports as
        # (0, 0) no matter how the range was set — and keep the recorded zero in sync.
        ref = ctx.reference_index
        rows = []
        zero_disp, zero_force = float(disp_img[ref]), float(force_img[ref])
        for t in range(ctx.frame_count):
            g = ref + t
            rows.append([g, float(log.time_ms[g]), float(disp_img[g] - zero_disp),
                         float(force_img[g] - zero_force), bool(in_range[g])])
        with self._change(self.TRACKING):
            st.zero_disp, st.zero_force = zero_disp, zero_force
            paths = project_io.save_export(st, coords, point_ids, rows)
        ctx.status(f"Exported {coords.shape[1]} points × {ctx.frame_count} frames to the project folder.")
        return paths

    @command
    def export_measures(self, columns: Optional[Sequence[str]] = None) -> str:
        """Write ``measures.csv`` (one row per tracked frame) into the project folder; returns its
        path. ``columns`` selects from :attr:`OPTIONAL_MEASURES` (default: all, Cauchy stress only
        for an incompressible material); ``frame_global``, ``time_s`` and ``in_range`` are always
        written, followed by the fit diagnostics."""
        st, ctx = self._require_tracked()
        self._require_own_folder()
        if columns is None:
            selected = set(self.default_measures())
        else:
            selected = set(columns)
            unknown = sorted(selected - set(OPTIONAL_MEASURES))
            if unknown:
                raise ValueError(f"Unknown measure column(s): {', '.join(unknown)}. Valid: {', '.join(OPTIONAL_MEASURES)}")
            if CAUCHY in selected and not st.incompressible:
                raise SessionError("Cauchy stress needs an incompressible material (set_incompressible(True)).")
        series = self.kinematics()
        if series is None:
            raise SessionError("No active points / kinematics to export.")
        disp_img, _force_img, in_range = self.aligned_force_displacement()
        ref = ctx.reference_index
        zero_disp = float(disp_img[ref])
        a0 = st.reference_area_mm2
        keys = [key for key, _h, always in MEASURE_COLUMNS if always or key in selected]
        header = [h for key, h, _a in MEASURE_COLUMNS if key in keys]
        header += ["force_basis", "loading_axis_deg", "fit_reason", "fit_rms_px", "axial_lambda"]
        rows = []
        stress_force = self.per_frame_force_N()
        for t in range(ctx.frame_count):
            g = ref + t
            pk = stress_force[t] / a0 if a0 > 0 else float("nan")
            values = {
                "frame_global": g,
                "time_s": series.time_s[t],
                "lambda_1": series.lambda_1[t],
                "lambda_2": series.lambda_2[t],
                "eps_1": series.eps_1[t],
                "eps_2": series.eps_2[t],
                "eps_2_ico": series.eps_2_ico[t],
                "pk_stress_MPa": pk,
                "cauchy_stress_MPa": series.axial_lambda[t] * pk,
                "force_N": stress_force[t],
                "displacement_mm": disp_img[g] - zero_disp,
                "angle_deg": series.angle_deg[t],
                "n_points": int(series.n_points[t]),
                "in_range": int(bool(in_range[g])),
            }
            rows.append([_fmt_cell(k, values[k]) for k in keys] +
                        [st.force_basis,
                         st.loading_axis_deg if st.loading_axis_deg is not None else "major_tensile_assumption",
                         series.fit_reason[t], series.residual_rms[t], series.axial_lambda[t]])
        with self._change(self.TRACKING):
            path = project_io.save_measures(st, header, rows)
        ctx.status(f"Exported measures CSV ({len(header)} columns).")
        return path

    # ================================================================== projects
    def project_state(self) -> Optional[dict]:
        """The experiment for the app's project (inputs, sync, crop, reference, specimen and
        progress through tracking); None before an experiment is loaded."""
        st = self.state
        return project_io.project_record(st) if st.done(Step.LOAD) else None

    def restore_project_state(self, state) -> None:
        """Take back the experiment saved with the project. Its sensor and log files are parsed
        again and must match the saved ones and these images; the experiment folder is the
        images' folder (the project may have moved), else the saved location. The project
        folder's files are not touched."""
        if not isinstance(state, dict):
            raise ValueError("The saved MTS Uniaxial experiment is invalid.")
        ctx = self.ctx
        saved_range = (state.get("ref_image_global"), state.get("last_image_global"))
        tracked = ctx.has_result and saved_range == (ctx.reference_index, ctx.last_index)
        frames = [_path_key(p) for p in ctx.frame_paths]
        roots = [r for r in (ctx.source_dir, state.get("root")) if isinstance(r, str) and os.path.isdir(r)]
        st = None
        for root in dict.fromkeys(roots):
            candidate = project_io.restore_record(state, root, tracked=tracked)
            if candidate is not None and [_path_key(p) for p in candidate.ordered_paths] == frames:
                st = candidate
                break
        if st is None:
            raise ResumeError(
                "The MTS Uniaxial experiment saved with this project could not be restored: its "
                "sensor or image-log files were not found, changed since, or no longer list these "
                "images. Load the experiment again in the MTS Uniaxial window.")
        if st.done(Step.REFERENCE) and (st.ref_image_global, st.last_image_global) != (
                ctx.reference_index, ctx.last_index):
            st.invalidate_from(Step.REFERENCE)  # the tracked range no longer is the reference's
        st.trackers_persisted = not st.done(Step.TRACK)  # the project holds the tracking
        # The folder may hold another state of the experiment (e.g. newer work saved only there):
        # this analysis then must not overwrite or delete any of it.
        st.folder_foreign = project_io.folder_holds_other_state(state, st.root)
        with self._change(self.PROJECT):
            self._set_state(st)
        ctx.status("Restored the MTS Uniaxial experiment saved with this project.")
        if st.folder_foreign:
            ctx.warn(_FOREIGN_FOLDER_TEXT.format(folder=project_io.project_dir(st.root)))

    # ================================================================== host changes
    def on_session_changed(self, kinds) -> None:
        st = self.state
        session = self.ctx.session
        if Change.SEQUENCE in kinds:
            if st.done(Step.LOAD):  # File → Open replaced the experiment's images: detach
                detached = MtsProjectState()
                detached.material_width, detached.material_thickness = st.material_width, st.material_thickness
                detached.incompressible, detached.force_basis = st.incompressible, st.force_basis
                detached.loading_axis_deg = st.loading_axis_deg
                with self._change(self.PROJECT):
                    self._set_state(detached)
                self.ctx.status("MTS Uniaxial detached: the image sequence was changed outside the plugin.")
            return
        if Change.RANGE in kinds and st.done(Step.REFERENCE):
            if (st.ref_image_global, st.last_image_global) != (session.reference_index, session.last_index):
                with self._change(self.REFERENCE, self.TRACKING):
                    files = st.invalidate_from(Step.REFERENCE)
                    self._wipe_artifacts(st.root, files)
                    try:
                        project_io.save_manifest(st)
                    except OSError as exc:
                        self.ctx.status(f"Could not persist changed frame range: {exc}", 8000)
        if Change.RESULT in kinds:
            if st.done(Step.REFERENCE):
                with self._change(self.TRACKING):
                    if session.has_result:
                        # A new result voids any export; persist it as the reloadable TRACK artifact.
                        self._wipe_artifacts(st.root, st.invalidate_from(Step.EXPORT))
                        self._persist_trackers()
                    else:
                        # Result cleared: drop the saved trackers + the now-orphaned export.
                        self._wipe_artifacts(st.root, st.invalidate_from(Step.TRACK))
                        try:
                            project_io.save_manifest(st)
                        except OSError as exc:
                            self.ctx.status(f"Could not update the MTS project manifest: {exc}")
        elif Change.MASK in kinds:
            self._mask_changed()

    def _mask_changed(self) -> None:
        """The active set changed (RANSAC here, or the main window's Cleanup). It is part of the
        reloadable tracking artifact, and any previous export now contains the wrong point set."""
        st = self.state
        if st.done(Step.REFERENCE) and self.ctx.has_result:
            with self._change(self.TRACKING):
                self._wipe_artifacts(st.root, st.invalidate_from(Step.EXPORT))
                self._persist_trackers()

    # ================================================================== persistence helpers
    def _persist_trackers(self) -> None:
        """Atomically persist the live core result/mask or degrade to REFERENCE on failure."""
        st = self.state
        if st.folder_foreign:  # the analysis's project holds the tracking; the folder is not ours
            st.completed_through = int(Step.TRACK)
            return
        path = os.path.join(project_io.project_dir(st.root), "trackers.npz")
        try:
            with self.ctx.session.save_trackers_transaction(path):
                st.completed_through = int(Step.TRACK)
                st.trackers_persisted = True
                project_io.save_manifest(st)
        except (OSError, ValueError) as exc:
            # Keep the atomic snapshot available for manual recovery, but never advertise
            # it as resumable until the manifest has committed. The live session stays dirty.
            st.completed_through = int(Step.REFERENCE)
            try:
                project_io.save_manifest(st)
            except OSError:
                pass
            self.ctx.status(f"Could not save trackers: {exc}")

    def _wipe_artifacts(self, root, filenames) -> None:
        if not root:
            return
        if root == self.state.root:
            if self.state.folder_foreign:
                return  # another state of the experiment: nothing there is this analysis's
            if not self.state.trackers_persisted:  # the folder's trackers.npz is not this tracking
                filenames = [name for name in filenames if name != "trackers.npz"]
        # Commit invalidation first: failed deletion must never revive stale progress.
        if root == self.state.root:
            try:
                project_io.save_manifest(self.state)
            except OSError as exc:
                self.ctx.status(f"Could not persist project change; previous on-disk artifacts retained: {exc}", 8000)
                return
        failures = project_io.wipe_files(project_io.project_dir(root), list(filenames))
        if failures:
            self.ctx.status("Could not remove stale artifact(s): " + "; ".join(failures), 8000)

    # ================================================================== guards
    _REQUIREMENTS = {
        Step.LOAD: "Load an experiment first (load_experiment).",
        Step.CROP: "Load an experiment first (load_experiment).",
        Step.REFERENCE: "Set a reference first (detect_reference / set_reference).",
        Step.TRACK: "Track in the core after setting the reference (session.track()).",
    }

    def _require(self, step: Step) -> MtsProjectState:
        if not self.state.done(step):
            raise SessionError(self._REQUIREMENTS[step])
        return self.state

    def _require_own_folder(self) -> None:
        """SessionError while the experiment folder holds another state of the experiment
        (``MtsProjectState.folder_foreign``): steps and exports write there."""
        if self.state.folder_foreign:
            raise SessionError(_FOREIGN_FOLDER_TEXT.format(
                folder=project_io.project_dir(self.state.root)))

    def _require_tracked(self):
        st = self._require(Step.REFERENCE)
        if not self.ctx.has_result or not st.done(Step.TRACK):
            raise SessionError(self._REQUIREMENTS[Step.TRACK])
        return st, self.ctx
