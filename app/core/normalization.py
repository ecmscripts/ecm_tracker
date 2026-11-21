"""Non-destructive intensity normalization (Qt-free).

Lighting that flickers or drifts during an experiment changes the gray values of the same
material point from frame to frame, which Lucas-Kanade in particular takes for motion. A
:class:`Normalization` evens that out: the gray-value histogram of one rectangular *region* is
compared, frame by frame, with the same region on the reference frame, and every frame gets
the intensity mapping that makes them agree.

Nothing is ever baked into the images. A normalization is five numbers of settings; from them
each frame gets a 256-entry lookup table, built from two histograms when the frame is first
needed and applied on the fly by :class:`NormalizedFrames`, the view the tracker and the display
read from. The image files, the loaded :class:`~app.core.image_sequence.ImageSequence` and its
content fingerprint stay as they are, so a normalization can be changed or removed at any time.

The reference frame is the target and always keeps its own pixels (the identity table): ROI and
seed points defined there never see a different image.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

#: ``gain`` scales and ``offset`` shifts the brightness so the region's mean matches the
#: reference; ``linear`` matches mean and standard deviation (brightness and contrast);
#: ``percentile`` maps the ``low``/``high`` percentiles onto the reference's (robust against
#: highlights and dust); ``histogram`` matches the whole distribution (not linear).
METHODS = ("gain", "offset", "linear", "percentile", "histogram")
DEFAULT_METHOD = "linear"
#: Smallest region side in px: below it a histogram says little about the lighting.
MIN_REGION = 4
#: ``tracked_normalization`` of a result whose normalization is not known (e.g. a tracker file).
UNKNOWN = "unknown"

LEVELS = np.arange(256, dtype=np.float64)
IDENTITY = np.arange(256, dtype=np.uint8)
IDENTITY.setflags(write=False)
# A contrast or brightness factor beyond these is not lighting any more (an empty or saturated
# region): keep the mapping sane instead of amplifying noise without bound.
_MAX_FACTOR = 8.0
_HISTOGRAM_BLOCK = 1 << 22  # pixels per calcHist call: its float32 counts stay exact


def _number(value, name: str) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Normalization:
    """The settings of an intensity normalization.

    ``region`` is ``(x, y, width, height)`` in image pixels, ``method`` one of :data:`METHODS`,
    ``strength`` blends from the original (0) to the full correction (1), ``low`` / ``high`` are
    the percentiles of the ``"percentile"`` method. Invalid values raise ``ValueError``.
    """

    region: Tuple[int, int, int, int]
    method: str = DEFAULT_METHOD
    strength: float = 1.0
    low: float = 1.0
    high: float = 99.0

    def __post_init__(self):
        try:
            region = tuple(self.region)
        except TypeError:
            region = ()
        if len(region) != 4:
            raise ValueError("The normalization region must be (x, y, width, height)")
        values = []
        for value in region:
            number = _number(value, "The normalization region")
            if not number.is_integer():
                raise ValueError("The normalization region must be whole pixels")
            values.append(int(number))
        x, y, width, height = values
        if x < 0 or y < 0 or width < MIN_REGION or height < MIN_REGION:
            raise ValueError(
                f"The normalization region must lie inside the image and be at least "
                f"{MIN_REGION} x {MIN_REGION} px, got {tuple(values)}")
        if self.method not in METHODS:
            raise ValueError(f"Unknown normalization method {self.method!r}. "
                             f"Valid: {', '.join(METHODS)}")
        strength = _number(self.strength, "strength")
        low, high = _number(self.low, "low"), _number(self.high, "high")
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must be between 0 and 1, got {strength!r}")
        if not 0.0 <= low < high <= 100.0:
            raise ValueError(f"The percentiles must satisfy 0 <= low < high <= 100, "
                             f"got low={low!r}, high={high!r}")
        for name, value in (("region", tuple(values)), ("strength", strength), ("low", low),
                            ("high", high)):
            object.__setattr__(self, name, value)

    def check_fits(self, height: int, width: int) -> None:
        """ValueError unless the region lies inside a ``width`` x ``height`` image."""
        x, y, w, h = self.region
        if x + w > width or y + h > height:
            raise ValueError(f"The normalization region {self.region} does not fit in the "
                             f"{width} x {height} image")

    def to_dict(self) -> dict:
        """Plain JSON data (what a project file stores and what scripts read)."""
        data = asdict(self)
        data["region"] = list(self.region)
        return data

    @classmethod
    def from_dict(cls, values) -> "Normalization":
        if not isinstance(values, dict) or "region" not in values:
            raise ValueError("Invalid intensity normalization settings")
        unknown = sorted(set(values) - {"region", "method", "strength", "low", "high"})
        if unknown:
            raise ValueError(f"Unknown normalization setting(s): {', '.join(unknown)}")
        return cls(**values)


def clip_region(x0: float, y0: float, x1: float, y1: float, height: int, width: int):
    """The whole-pixel region ``(x, y, width, height)`` spanned by two opposite corners (image
    coordinates), cut to a ``width`` x ``height`` image; None if less than the minimum is left."""
    left, right = sorted((int(round(x0)), int(round(x1))))
    top, bottom = sorted((int(round(y0)), int(round(y1))))
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right - left < MIN_REGION or bottom - top < MIN_REGION:
        return None
    return left, top, right - left, bottom - top


# ------------------------------------------------------------------------------ histograms
def region_histogram(bgr: np.ndarray, region) -> np.ndarray:
    """Counts of the 256 gray levels inside ``region`` of a BGR frame, as ``(256,)`` int64."""
    x, y, w, h = region
    gray = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    if gray.shape[:2] != (h, w):
        raise ValueError(f"The normalization region {tuple(region)} does not fit in the "
                         f"{bgr.shape[1]} x {bgr.shape[0]} image")
    counts = np.zeros(256, dtype=np.int64)
    rows = max(1, _HISTOGRAM_BLOCK // w)
    for start in range(0, h, rows):
        block = np.ascontiguousarray(gray[start:start + rows])
        counts += np.rint(cv2.calcHist([block], [0], None, [256], [0, 256]).ravel()).astype(np.int64)
    return counts


def histogram_stats(hist) -> Tuple[float, float]:
    """``(mean, standard deviation)`` of the gray values a histogram counts."""
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0, 0.0
    mean = float((hist * LEVELS).sum() / total)
    variance = float((hist * (LEVELS - mean) ** 2).sum() / total)
    return mean, float(np.sqrt(max(0.0, variance)))


def histogram_percentile(hist, percent: float) -> float:
    """The gray value below which ``percent`` % of a histogram's pixels lie. Level ``v`` counts
    as the interval ``v - 0.5 .. v + 0.5``, so the value moves smoothly with the lighting
    instead of jumping by whole levels."""
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    cumulative = np.cumsum(hist)
    wanted = min(max(percent, 0.0), 100.0) / 100.0 * total
    if wanted <= 0:
        return float(max(0.0, np.flatnonzero(hist)[0] - 0.5))  # the darkest level's lower edge
    # The first level whose cumulative count reaches `wanted`: it holds pixels, by construction.
    level = int(min(np.searchsorted(cumulative, wanted, side="left"), 255))
    below = cumulative[level - 1] if level else 0.0
    inside = (wanted - below) / hist[level] if hist[level] > 0 else 0.5
    return float(np.clip(level - 0.5 + inside, 0.0, 255.0))


def _factor(numerator: float, denominator: float, smallest: float = 1e-9) -> Optional[float]:
    """``numerator / denominator`` within sane bounds; None when the frame's own spread
    (``denominator``) is below ``smallest``: there is nothing to scale then."""
    if denominator < smallest or numerator <= 1e-9:
        return None
    return float(np.clip(numerator / denominator, 1.0 / _MAX_FACTOR, _MAX_FACTOR))


def _match_histogram(hist: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The monotonic mapping that gives ``hist`` the distribution of ``target``.

    Each gray level present in the region goes to the target level of the same rank (mid-rank
    quantiles, so equal histograms give exactly the identity). Levels between those are
    interpolated; levels outside the region's range (they occur elsewhere in the image)
    continue with the mapping's overall slope instead of saturating."""
    present, wanted = np.flatnonzero(hist), np.flatnonzero(target)
    if present.size == 0 or wanted.size == 0:
        return LEVELS.copy()
    rank = (np.cumsum(hist) - 0.5 * hist)[present] / hist.sum()
    target_rank = (np.cumsum(target) - 0.5 * target)[wanted] / target.sum()
    knots = np.interp(rank, target_rank, LEVELS[wanted])
    mapping = np.interp(LEVELS, present, knots)
    first, last = present[0], present[-1]
    slope = _factor(knots[-1] - knots[0], float(last - first)) or 1.0
    mapping[:first] = knots[0] + (LEVELS[:first] - first) * slope
    mapping[last + 1:] = knots[-1] + (LEVELS[last + 1:] - last) * slope
    return mapping


def _mapping(hist: np.ndarray, target: np.ndarray, normalization: Normalization) -> np.ndarray:
    """Gray level -> corrected gray value (float, not yet blended or rounded)."""
    hist = np.asarray(hist, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if hist.sum() <= 0 or target.sum() <= 0:
        return LEVELS.copy()
    method = normalization.method
    mean, std = histogram_stats(hist)
    target_mean, target_std = histogram_stats(target)
    if method == "histogram":
        return _match_histogram(hist, target)
    if method == "percentile":
        low, high = (histogram_percentile(hist, p) for p in (normalization.low, normalization.high))
        target_low, target_high = (histogram_percentile(target, p)
                                   for p in (normalization.low, normalization.high))
        # Percentiles less than one gray level apart are one level's width, not a range.
        scale = _factor(target_high - target_low, high - low, smallest=1.0)
        if scale is not None:
            return (LEVELS - low) * scale + target_low
        method = "offset"  # a flat region has no range to stretch: only move it
    if method == "linear":
        scale = _factor(target_std, std)
        if scale is not None:
            return (LEVELS - mean) * scale + target_mean
        method = "offset"
    if method == "gain":
        scale = _factor(target_mean, mean)
        return LEVELS * scale if scale is not None else LEVELS.copy()
    return LEVELS + (target_mean - mean)


def build_lut(hist, target, normalization: Normalization) -> np.ndarray:
    """The ``(256,)`` uint8 lookup table that normalizes a frame whose region has histogram
    ``hist`` to the reference region's histogram ``target``."""
    mapping = _mapping(hist, target, normalization)
    blended = LEVELS + normalization.strength * (mapping - LEVELS)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def apply_lut(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """``image`` (uint8, any channel count) through a lookup table."""
    return cv2.LUT(image, lut)


def map_histogram(hist, lut) -> np.ndarray:
    """The histogram a region has after its pixels went through ``lut``."""
    return np.rint(np.bincount(lut, weights=np.asarray(hist, dtype=np.float64),
                               minlength=256)).astype(np.int64)


class RegionHistograms:
    """The gray-value histogram of one region for every frame of a sequence, computed when
    first asked for and kept (a histogram depends on the region only, not on the method, so
    changing the method costs nothing)."""

    def __init__(self, sequence, region):
        self.sequence = sequence
        self.region = tuple(int(v) for v in region)
        self._histograms: dict = {}

    def __contains__(self, index: int) -> bool:
        return index in self._histograms

    def __len__(self) -> int:
        return len(self._histograms)

    def known(self, index: int) -> Optional[np.ndarray]:
        """The histogram of frame ``index`` if it was computed already, else None."""
        return self._histograms.get(index)

    def put(self, index: int, hist) -> None:
        """Store a histogram that was computed elsewhere (a background scan)."""
        hist = np.asarray(hist, dtype=np.int64)
        hist.setflags(write=False)
        self._histograms[int(index)] = hist

    def get(self, index: int) -> np.ndarray:
        hist = self._histograms.get(index)
        if hist is None:
            self.put(index, region_histogram(self.sequence.load_bgr(index), self.region))
            hist = self._histograms[index]
        return hist


class NormalizedFrames:
    """The frames of ``sequence`` with ``normalization`` applied on the fly.

    Offers the reading part of :class:`~app.core.image_sequence.ImageSequence` (``len``,
    ``load_bgr``, ``load_gray``), so the tracker and the display take it in place of the
    sequence. Frame ``reference_index`` is the target and is returned unchanged.
    """

    CACHE_FRAMES = 2  # normalized frames kept (the displayed one, and one to flip back to)

    def __init__(self, sequence, normalization: Normalization, reference_index: int,
                 histograms: Optional[RegionHistograms] = None, target=None):
        self.sequence = sequence
        self.normalization = normalization
        self.reference_index = int(reference_index)
        if histograms is None or histograms.region != normalization.region:
            histograms = RegionHistograms(sequence, normalization.region)
        self.histograms = histograms
        self._target = None if target is None else np.asarray(target, dtype=np.int64)
        self._luts: dict = {}
        self._frames: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.sequence)

    @property
    def target(self) -> np.ndarray:
        """The reference frame's region histogram, which every frame is matched to."""
        if self._target is None:
            self._target = self.histograms.get(self.reference_index)
        return self._target

    def lut(self, index: int) -> np.ndarray:
        """The lookup table of frame ``index`` (the identity for the reference frame)."""
        if index == self.reference_index:
            return IDENTITY
        lut = self._luts.get(index)
        if lut is None:
            lut = build_lut(self.histograms.get(index), self.target, self.normalization)
            lut.setflags(write=False)
            self._luts[index] = lut
        return lut

    def load_bgr(self, index: int) -> np.ndarray:
        raw = self.sequence.load_bgr(index)  # also notices a file that changed on disk
        frame = self._frames.get(index)
        if frame is not None:
            self._frames.move_to_end(index)
            return frame
        lut = self.lut(index)
        if np.array_equal(lut, IDENTITY):
            return raw
        frame = apply_lut(raw, lut)
        frame.setflags(write=False)
        self._frames[index] = frame
        if len(self._frames) > self.CACHE_FRAMES:
            self._frames.popitem(last=False)
        return frame

    def load_gray(self, index: int) -> np.ndarray:
        return cv2.cvtColor(self.load_bgr(index), cv2.COLOR_BGR2GRAY)

    def release_frames(self) -> None:
        """Drop the normalized frames kept in memory (the lookup tables stay)."""
        self._frames.clear()

    def spec(self) -> dict:
        """What another process needs to normalize the same frames identically (picklable)."""
        return {"normalization": self.normalization.to_dict(),
                "reference_index": self.reference_index,
                "target": np.array(self.target, dtype=np.int64)}

    @classmethod
    def from_spec(cls, sequence, spec: dict) -> "NormalizedFrames":
        return cls(sequence, Normalization.from_dict(spec["normalization"]),
                   spec["reference_index"], target=spec["target"])
