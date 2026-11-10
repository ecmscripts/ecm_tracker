"""Fast drawing of many tracked-point trails and displacement arrows for the canvas.

QPainter costs one Python call per line, which is too slow for thousands of multi-frame
trajectories. Here every line of one color is drawn in a single anti-aliased OpenCV call into a
transparent screen-sized layer, which the canvas then paints over the frame.

Also holds the color scales of the "color points by" display modes: for a magnitude one hue
(blue), light for small values to dark for large; for a signed quantity (strain) two hues around
a neutral gray, blue for negative and red for positive.
"""
import math

import cv2
import numpy as np
from PySide6.QtGui import QColor, QImage, QTransform

# Sequential blue ramp, steps 250..700 (light -> dark). Step 250 is the lightest that still
# reads as a color against light image regions.
_RAMP_STOPS = ("#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
               "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
RAMP_BINS = 32
_SHIFT = 4  # fractional bits of the fixed-point coordinates passed to OpenCV (1/16 px)
_LIMIT = 1e6  # screen coordinates are clipped to this before the fixed-point conversion


def _ramp():
    stops = np.array([QColor(c).getRgb()[:3] for c in _RAMP_STOPS], dtype=float)
    at = np.linspace(0, len(stops) - 1, RAMP_BINS)
    low = np.floor(at).astype(int)
    high = np.minimum(low + 1, len(stops) - 1)
    frac = (at - low)[:, None]
    return [tuple(int(round(v)) for v in rgb) for rgb in stops[low] * (1 - frac) + stops[high] * frac]


RAMP = _ramp()  # RAMP_BINS (r, g, b) tuples, light -> dark

# Diverging scale for signed values: the blue ramp's dark end (most negative) through a neutral
# gray (zero) to dark red (most positive), with the same number of steps on either side.
_DIVERGING_STOPS = ("#104281", "#1c5cab", "#2a78d6", "#5598e7", "#9ec5f4", "#f0efec",
                    "#f2aaa5", "#e66767", "#d03b3b", "#a82a2c", "#7c1c20")
DIVERGING_BINS = 33  # odd: the middle bin is zero
NO_VALUE_RGB = (140, 140, 136)  # a point without a value (e.g. too few neighbours for a strain)


def _diverging():
    stops = np.array([QColor(c).getRgb()[:3] for c in _DIVERGING_STOPS], dtype=float)
    at = np.linspace(0, len(stops) - 1, DIVERGING_BINS)
    low = np.floor(at).astype(int)
    high = np.minimum(low + 1, len(stops) - 1)
    frac = (at - low)[:, None]
    return [tuple(int(round(v)) for v in rgb) for rgb in stops[low] * (1 - frac) + stops[high] * frac]


DIVERGING = _diverging()  # DIVERGING_BINS (r, g, b) tuples, most negative -> most positive


def diverging_bins(values: np.ndarray, scale: float) -> np.ndarray:
    """Bin of each value on ``-scale .. +scale`` of :data:`DIVERGING` (values beyond the ends
    take the end colors); -1 for NaN or infinite values."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    t = np.clip(np.where(finite, values, 0.0) / scale if scale > 0 else 0.0, -1.0, 1.0)
    bins = np.round((t + 1.0) * 0.5 * (DIVERGING_BINS - 1)).astype(int)
    return np.where(finite, bins, -1)


def ramp_bins(values: np.ndarray, scale: float) -> np.ndarray:
    """Ramp bin of each value on ``0 .. scale`` (larger, infinite or NaN values: the darkest)."""
    values = np.asarray(values, dtype=float)
    t = np.where(np.isfinite(values), values / scale if scale > 0 else 1.0, 1.0)
    return np.clip(np.round(t * (RAMP_BINS - 1)), 0, RAMP_BINS - 1).astype(int)


def to_screen(transform: QTransform, xy: np.ndarray) -> np.ndarray:
    """Map image-space points ``(..., 2)`` through ``transform`` (affine part) to screen space."""
    x, y = xy[..., 0], xy[..., 1]
    sx = transform.m11() * x + transform.m21() * y + transform.dx()
    sy = transform.m12() * x + transform.m22() * y + transform.dy()
    return np.stack([sx, sy], axis=-1)


class LineLayer:
    """A transparent layer of anti-aliased polylines in screen space, at device resolution."""

    def __init__(self, width: int, height: int, device_pixel_ratio: float):
        self._dpr = device_pixel_ratio
        self._w = max(1, int(math.ceil(width * device_pixel_ratio)))
        self._h = max(1, int(math.ceil(height * device_pixel_ratio)))
        self._buffer = None
        self._thickness = max(1, int(round(device_pixel_ratio)))

    def polylines(self, screen_points: np.ndarray, rgb) -> None:
        """Draw ``(n, k, 2)`` screen-space polylines (``k >= 2`` vertices each) in one color."""
        if screen_points.size == 0:
            return
        if self._buffer is None:
            self._buffer = np.zeros((self._h, self._w, 4), np.uint8)
        fixed = np.clip(screen_points, -_LIMIT, _LIMIT) * (self._dpr * (1 << _SHIFT))
        fixed = np.ascontiguousarray(np.round(fixed), dtype=np.int32)
        # Opaque premultiplied color: anti-aliased edges blend toward transparent black, which is
        # exactly premultiplied alpha. Translucency is applied when the layer is painted.
        cv2.polylines(self._buffer, fixed, False, (*rgb, 255), self._thickness, cv2.LINE_AA, _SHIFT)

    def polygons(self, screen_points: np.ndarray, rgb) -> None:
        """Fill ``(n, k, 2)`` screen-space polygons in one color. Not anti-aliased: polygons
        that share an edge (a triangle mesh) then tile without seams."""
        if screen_points.size == 0:
            return
        if self._buffer is None:
            self._buffer = np.zeros((self._h, self._w, 4), np.uint8)
        fixed = np.clip(screen_points, -_LIMIT, _LIMIT) * (self._dpr * (1 << _SHIFT))
        fixed = np.ascontiguousarray(np.round(fixed), dtype=np.int32)
        cv2.fillPoly(self._buffer, fixed, (*rgb, 255), cv2.LINE_8, _SHIFT)

    def image(self):
        """The layer as a QImage (None if nothing was drawn). The image shares the buffer, so
        keep this layer alive until it has been painted."""
        if self._buffer is None:
            return None
        image = QImage(self._buffer.data, self._w, self._h, 4 * self._w,
                       QImage.Format.Format_RGBA8888_Premultiplied)
        image.setDevicePixelRatio(self._dpr)
        return image


def arrow_polylines(base: np.ndarray, tip: np.ndarray, head: float = 7.0):
    """Screen-space shafts ``(n, 2, 2)`` and heads ``(n, 3, 2)`` of arrows ``base -> tip``.

    Arrows shorter than a pixel are dropped; a head never exceeds 40% of its arrow."""
    delta = tip - base
    length = np.hypot(delta[:, 0], delta[:, 1])
    keep = length >= 1.0
    base, tip, delta, length = base[keep], tip[keep], delta[keep], length[keep]
    if not len(length):
        empty = np.zeros((0, 2, 2))
        return empty, np.zeros((0, 3, 2))
    unit = delta / length[:, None]
    size = np.minimum(head, 0.4 * length)[:, None]
    cos, sin = math.cos(math.radians(25)), math.sin(math.radians(25))
    back = -unit
    left = np.stack([back[:, 0] * cos - back[:, 1] * sin, back[:, 0] * sin + back[:, 1] * cos], axis=1)
    right = np.stack([back[:, 0] * cos + back[:, 1] * sin, -back[:, 0] * sin + back[:, 1] * cos], axis=1)
    shafts = np.stack([base, tip], axis=1)
    heads = np.stack([tip + left * size, tip, tip + right * size], axis=1)
    return shafts, heads
