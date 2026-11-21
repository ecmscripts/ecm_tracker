import math
from collections import OrderedDict
from typing import Optional

import numpy as np

from app.core import settings, trackers
from app.core.feature_detection import DEFAULT_GRID, DEFAULT_SHI_TOMASI
from app.core.image_sequence import ImageSequence
from app.core.normalization import UNKNOWN, NormalizedFrames, Normalization, RegionHistograms
from app.core.roi import ROI

# Marker-rendering preferences (display-only, persisted under the "display" settings section).
DEFAULT_DISPLAY = dict(
    show_markers=True,
    marker_size=3,        # marker radius in screen px (~ the previous hardcoded 2.5)
    marker_opacity=100,   # percent, 0-100 (100 preserves the original look)
    show_window_box=False,
    show_roi=True,
    color_by="uniform",   # tracked-marker color: one color, or a scale by a per-point quantity
    trail="previous",     # motion trail: "none", the step from the previous frame, or "full"
    show_vectors=False,   # an arrow from each point's reference position to its current one
    vector_scale=1.0,     # arrow length magnification (sub-pixel motion is invisible at 1x)
    strain_radius=0.0,    # strain-window radius in px for the strain color modes (0 = automatic)
    strain_map=False,     # fill the area between the points with the strain color
)
# "Color by" modes that show a local strain quantity (app.core.strain) on a diverging scale.
STRAIN_COLOR_MODES = ("exx", "eyy", "exy", "e1", "e2")
DISPLAY_CHOICES = {
    "color_by": ("uniform", "fb_error", "displacement") + STRAIN_COLOR_MODES,
    "trail": ("none", "previous", "full"),
}


def _validated(defaults: dict, values, ranges: dict, choices: Optional[dict] = None) -> dict:
    """Merge known, correctly typed finite values; replace invalid persisted input with defaults.
    String parameters must be one of their ``choices``."""
    values = values if isinstance(values, dict) else {}
    result = dict(defaults)
    for key, default in defaults.items():
        if key not in values:
            continue
        value = values[key]
        if isinstance(default, str):
            if isinstance(value, str) and value in (choices or {}).get(key, ()):
                result[key] = value
            continue
        if isinstance(default, bool):
            if isinstance(value, bool):
                result[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if not math.isfinite(number):
            continue
        if isinstance(default, int) and not number.is_integer():
            continue
        low, high = ranges.get(key, (None, None))
        if (low is not None and number < low) or (high is not None and number > high):
            continue
        result[key] = int(value) if isinstance(default, int) else number
    return result


def validate_shi_tomasi(values) -> dict:
    return _validated(
        DEFAULT_SHI_TOMASI,
        values,
        {
            "maxCorners": (1, 1_000_000),
            "qualityLevel": (0.0001, 1.0),
            "minDistance": (0.0, 1000.0),
            "blockSize": (1, 99),
            "k": (0.0, 1.0),
        },
    )


def validate_grid(values) -> dict:
    return _validated(DEFAULT_GRID, values, {"spacing_x": (1, 1000), "spacing_y": (1, 1000)})


def validate_lk(values) -> dict:
    return trackers.get("lk").validate(values)


def validate_tracking_method(value) -> str:
    """A registered algorithm id; anything else (e.g. a since-removed one) falls back to LK."""
    return value if trackers.is_registered(value) else trackers.DEFAULT_METHOD


MAX_TRACKING_WORKERS = 64


def validate_tracking_workers(value) -> int:
    """Worker processes for parallel tracking algorithms: 0 (automatic) .. MAX_TRACKING_WORKERS;
    anything else falls back to automatic."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_TRACKING_WORKERS:
        return 0
    return value


def validate_display(values) -> dict:
    return _validated(
        DEFAULT_DISPLAY,
        values,
        {"marker_size": (1, 15), "marker_opacity": (0, 100), "vector_scale": (0.1, 100.0),
         "strain_radius": (0.0, 10000.0)},
        DISPLAY_CHOICES,
    )


class ProjectState:
    """Mutable per-session state. Holds the loaded sequence and the global frame indices.

    Index vocabulary:
      - global index: position in the full folder sequence (0 .. total_images-1)
      - cut index:    position within the reference..last range (0 .. n_cut-1), cut 0 = reference
    Invariant enforced by the setters: 0 <= reference_index <= last_index < total_images.
    """

    def __init__(self, use_saved_defaults: bool = True) -> None:
        """``use_saved_defaults=False`` ignores the per-user parameter defaults in settings.json
        and starts from the built-in ones, so headless scripts behave the same on every machine."""
        self.revision = 0
        # Advanced by parameter (and pair editor) changes and by changes of the plugins' project
        # state, which do not touch `revision`: with it, (revision, settings_revision) identifies
        # everything a project file stores.
        self.settings_revision = 0
        self.sequence: Optional[ImageSequence] = None
        self.source_dir: Optional[str] = None
        self.pair_setup_path: Optional[str] = None
        # The .ecmproj file this session was opened from / last saved to (None: untitled), and the
        # revisions at the last save or load (None: never), behind has_unsaved_changes.
        self.project_path: Optional[str] = None
        self.saved_revision: Optional[int] = None
        self.saved_settings_revision: Optional[int] = None
        self._has_document_work = False
        self.reference_index: int = 0
        self.last_index: int = 0
        self.current_index: int = 0
        self.roi: Optional[ROI] = None

        # Built-in defaults merged with any persisted user defaults.
        self._use_saved_defaults = use_saved_defaults
        saved = self._saved_section

        self.shi_tomasi_params: dict = validate_shi_tomasi(saved("shi_tomasi"))
        self.grid_params: dict = validate_grid(saved("grid"))
        self.tracking_method: str = validate_tracking_method((saved("tracking") or {}).get("method"))
        # A preference of this machine (how many processes share the work), not of the project:
        # it never changes a result and is not stored in project files.
        self.tracking_workers: int = validate_tracking_workers((saved("tracking") or {}).get("workers"))
        # Algorithm id -> its flat parameters. Each algorithm keeps its own set, so switching
        # back and forth loses nothing; algorithms registered later are added on first use.
        self.tracking_param_sets: dict = {}
        for algorithm in trackers.available():
            self.tracking_params_for(algorithm.id)
        self.display_params: dict = validate_display(saved("display"))
        self.features: Optional[np.ndarray] = None  # (N, 2) reference-frame seed points
        self.result = None  # TrackerResult, set after tracking
        self.active_mask: Optional[np.ndarray] = None  # (P,) bool, aligned to result points
        self.undo_stack: list = []  # previous active_mask snapshots for cleanup undo
        # Intensity normalization (app.core.normalization): settings only, applied on the fly
        # by `frames`; None = the tracker and the display read the original images.
        self.normalization: Optional[Normalization] = None
        # What `result` was tracked with: a Normalization, None (original images) or UNKNOWN.
        self.tracked_normalization = UNKNOWN
        self._frames: Optional[NormalizedFrames] = None
        self._region_histograms: "OrderedDict[tuple, RegionHistograms]" = OrderedDict()

    def touch(self) -> None:
        """Advance scientific state; display-only navigation does not change this revision."""
        self._has_document_work |= self._has_work
        self.revision += 1

    def touch_settings(self) -> None:
        """Detection / tracking parameters or a plugin's project state changed (they are saved
        in projects)."""
        self.settings_revision += 1

    def touch_plugin_state(self) -> None:
        """A plugin's project state changed. It is saved in projects like the parameters, but
        it is also work worth keeping before there are seeds (affine zones, a loaded pressure
        file), so from now on a change of the document is unsaved work."""
        self.touch_settings()
        self._has_document_work = True

    @property
    def _has_work(self) -> bool:
        return (self.features is not None and len(self.features) > 0) or self.result is not None

    @property
    def content_changed(self) -> bool:
        return (self.revision, self.settings_revision) != (self.saved_revision, self.saved_settings_revision)

    def mark_saved(self) -> None:
        """Remember the complete persisted state, including a deliberately empty document."""
        self.saved_revision = self.revision
        self.saved_settings_revision = self.settings_revision
        self._has_document_work = True

    def mark_unsaved(self, *, has_work: bool = True) -> None:
        """Restore dirty state from a recovery/workspace copy, even after all seeds were deleted."""
        self.saved_revision = self.saved_settings_revision = None
        self._has_document_work = has_work

    @property
    def has_unsaved_changes(self) -> bool:
        """Protect changed documents, including parameters and deletion of their last points.

        A fresh sequence with only an ROI does not prompt until it has held seeds or was saved.
        """
        return self.has_sequence and (self._has_document_work or self._has_work) and self.content_changed

    def _saved_section(self, section: str):
        return settings.get_section(section) if self._use_saved_defaults else None

    # ---- tracking parameters ---------------------------------------------
    def tracking_params_for(self, method: str) -> dict:
        """The (live) parameter dict of tracking algorithm ``method``; ValueError if unknown."""
        if method not in self.tracking_param_sets:
            algorithm = trackers.get(method)
            self.tracking_param_sets[method] = algorithm.validate(
                self._saved_section(algorithm.settings_section)
            )
        return self.tracking_param_sets[method]

    @property
    def tracking_params(self) -> dict:
        """Parameters of the selected algorithm (:attr:`tracking_method`)."""
        return self.tracking_params_for(self.tracking_method)

    @property
    def lk_params(self) -> dict:
        return self.tracking_params_for("lk")

    @lk_params.setter
    def lk_params(self, params: dict) -> None:
        self.tracking_param_sets["lk"] = params

    # ---- sequence -------------------------------------------------------
    def load_sequence(self, sequence: ImageSequence, source_dir: Optional[str]) -> None:
        self.touch()
        self.sequence = sequence
        self.source_dir = source_dir
        self.pair_setup_path = None
        self.project_path = None
        self.mark_unsaved(has_work=False)
        self.reference_index = 0
        self.last_index = len(sequence) - 1
        self.current_index = 0
        self.roi = None
        self.features = None
        self.result = None
        self.active_mask = None
        self.undo_stack = []
        self._reset_normalization()

    def unload(self) -> None:
        """Back to no sequence at all (the last open analysis was closed); parameters stay."""
        self.touch()
        self.sequence = None
        self.source_dir = self.pair_setup_path = self.project_path = None
        self.mark_unsaved(has_work=False)
        self.reference_index = self.last_index = self.current_index = 0
        self.roi = None
        self.features = None
        self.result = None
        self.active_mask = None
        self.undo_stack = []
        self._reset_normalization()

    # ---- intensity normalization ------------------------------------------
    def _reset_normalization(self) -> None:
        """A new sequence starts without a normalization (its region belongs to the images)."""
        self.normalization = None
        self.tracked_normalization = UNKNOWN
        self._frames = None
        self._region_histograms.clear()

    def region_histograms(self, region) -> RegionHistograms:
        """The per-frame histograms of ``region`` of the loaded sequence. The last few regions
        are kept, so the applied normalization and one being tried out share what was computed."""
        key = tuple(int(v) for v in region)
        histograms = self._region_histograms.get(key)
        if histograms is None or histograms.sequence is not self.sequence:
            histograms = self._region_histograms[key] = RegionHistograms(self.sequence, key)
        self._region_histograms.move_to_end(key)
        while len(self._region_histograms) > 3:
            self._region_histograms.popitem(last=False)
        return histograms

    def normalized_frames(self, normalization: Normalization) -> NormalizedFrames:
        """The loaded sequence seen through ``normalization`` (matched to the reference frame)."""
        return NormalizedFrames(self.sequence, normalization, self.reference_index,
                                self.region_histograms(normalization.region))

    @property
    def frames(self):
        """What the tracker and the display read frames from: the sequence itself, or its
        intensity-normalized view while a normalization is set. Never changes the sequence."""
        if self.sequence is None or self.normalization is None:
            self._frames = None
            return self.sequence
        view = self._frames
        if (view is None or view.sequence is not self.sequence
                or view.normalization != self.normalization
                or view.reference_index != self.reference_index):
            view = self._frames = self.normalized_frames(self.normalization)
        return view

    @property
    def normalization_stale(self) -> bool:
        """True when the tracking result is known to come from other normalization settings
        than the current ones (tracking again brings it up to date)."""
        return (self.result is not None and self.tracked_normalization != UNKNOWN
                and self.tracked_normalization != self.normalization)

    def image_size(self):
        """Return (height, width) of the sequence frames, or None if no sequence."""
        if self.sequence is None:
            return None
        h, w = self.sequence.load_bgr(0).shape[:2]
        return h, w

    @property
    def total_images(self) -> int:
        return len(self.sequence) if self.sequence is not None else 0

    @property
    def has_sequence(self) -> bool:
        return self.sequence is not None

    # ---- index helpers --------------------------------------------------
    @property
    def n_cut(self) -> int:
        """Number of frames in the reference..last range (both endpoints inclusive)."""
        return self.last_index - self.reference_index + 1

    def global_to_cut(self, global_index: int) -> int:
        return global_index - self.reference_index

    def cut_to_global(self, cut_index: int) -> int:
        return self.reference_index + cut_index

    @property
    def current_in_range(self) -> bool:
        return self.reference_index <= self.current_index <= self.last_index

    @property
    def on_reference_frame(self) -> bool:
        return self.has_sequence and self.current_index == self.reference_index

    # ---- validated setters ---------------------------------------------
    def set_current(self, index: int) -> None:
        self.current_index = max(0, min(index, self.total_images - 1))

    def set_reference(self, index: int) -> None:
        index = max(0, min(index, self.last_index))
        self.reference_index = index

    def set_last(self, index: int) -> None:
        index = max(self.reference_index, min(index, self.total_images - 1))
        self.last_index = index
