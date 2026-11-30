"""Building blocks of inverse-compositional Gauss-Newton (IC-GN) window matching, shared by the
DIC and affine Lucas-Kanade trackers: sub-pixel sampling, gradients and warp updates.

A window is a square grid of integer offsets (dx, dy) around a reference centre pixel. Its warp
is a (k, 2, 3) affine map of those offsets into the current frame, centre included; the update
parameters are (u, ux, uy, v, vx, vy) for an affine warp or (u, v) for a translation.

Positions are float64 so large coordinates keep their sub-pixel part exactly; pixel values are
float32. OpenCV's ``remap`` is deliberately not used: it quantizes positions to 1/32 px.
"""
import weakref

import cv2
import numpy as np

# Fourth-order central difference, the usual DIC gradient operator (needs 2 px of margin).
DERIVATIVE = np.array([[1.0, -8.0, 0.0, 8.0, -1.0]], dtype=np.float32) / 12.0
GRADIENT_MARGIN = 2

EPS = 1e-9

# Cubic B-spline interpolation, the DIC standard: on real specimen texture it has about a quarter
# of the sub-pixel bias of cubic convolution (Catmull-Rom). Its prefilter, which turns pixel values
# into spline coefficients, is the inverse of [1, 4, 1] / 6: sqrt(3) * z^|k| with pole
# z = sqrt(3) - 2. Truncated at |k| <= 12 it is exact to ~1e-7, so one separable OpenCV filter
# per frame replaces the usual recursive filter.
_POLE = np.sqrt(3.0) - 2.0
_PREFILTER = (np.sqrt(3.0) * _POLE ** np.abs(np.arange(-12, 13))).astype(np.float32)


def gradients(image):
    """d/dx and d/dy (float32) of a float32 frame."""
    return cv2.filter2D(image, -1, DERIVATIVE), cv2.filter2D(image, -1, DERIVATIVE.T)


# Whole-frame products of the most recent frame, per kind. The pipeline tracks the points in
# chunks, one step per chunk, and hands every step the same frame object: the steps then share
# one read-only copy instead of each filtering (and holding) the whole frame again. An entry
# goes away with its frame.
_frame_products = {}


def _per_frame(kind: str, gray, compute):
    entry = _frame_products.get(kind)
    if entry is not None and entry[0]() is gray:
        return entry[1]
    value = compute(gray)
    for array in value if isinstance(value, tuple) else (value,):
        array.setflags(write=False)
    def forget(ref, kind=kind):
        entry = _frame_products.get(kind)
        if entry is not None and entry[0] is ref:  # not the entry of a newer frame
            del _frame_products[kind]

    try:
        key = weakref.ref(gray, forget)
    except TypeError:  # not a weak-referenceable array type: nothing to share safely
        return value
    _frame_products[kind] = (key, value)
    return value


def _spline_coefficients(gray) -> np.ndarray:
    image = np.asarray(gray, dtype=np.float32)
    return cv2.sepFilter2D(image, cv2.CV_32F, _PREFILTER, _PREFILTER,
                           borderType=cv2.BORDER_REFLECT_101).ravel()


def _reference_images(gray) -> tuple:
    image = np.array(gray, dtype=np.float32)
    gx, gy = gradients(image)
    return image.ravel(), gx.ravel(), gy.ravel()


def _pixels(gray) -> np.ndarray:
    return np.array(gray, dtype=np.float32).ravel()


def spline_coefficients(gray) -> np.ndarray:
    """Flattened float32 cubic B-spline coefficients of a grayscale frame (read-only)."""
    return _per_frame("spline", gray, _spline_coefficients)


def reference_images(gray) -> tuple:
    """Flattened float32 ``(pixels, d/dx, d/dy)`` of a grayscale frame (read-only), from which
    reference windows are cut."""
    return _per_frame("reference", gray, _reference_images)


def pixels(gray) -> np.ndarray:
    """Flattened float32 pixels of a grayscale frame (read-only)."""
    return _per_frame("pixels", gray, _pixels)


def _bspline_weights(t):
    """Cubic B-spline weights of the coefficients at offsets -1, 0, 1, 2 for fractional t."""
    s = 1.0 - t
    t2 = t * t
    w0 = s * s * s * np.float32(1.0 / 6.0)  # products, not ``** 3``: a quarter of the time
    w1 = t2 * (0.5 * t - 1.0) + np.float32(2.0 / 3.0)
    w3 = t2 * t * np.float32(1.0 / 6.0)
    return w0, w1, 1.0 - w0 - w1 - w3, w3


def sample_spline(flat, width, xs, ys):
    """Cubic B-spline interpolation (float32) at (xs, ys) from the row-major coefficients ``flat``
    (see :func:`spline_coefficients`).

    Callers check that every needed sample lies in [1, width-3] x [1, height-3]; positions
    outside are clamped there (meaningless values, but no out-of-bounds access).
    """
    height = flat.size // width
    xs = np.clip(xs, 1.0, width - 3.0)
    ys = np.clip(ys, 1.0, height - 3.0)
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    wx = _bspline_weights((xs - x0).astype(np.float32))
    wy = _bspline_weights((ys - y0).astype(np.float32))
    base = (y0.astype(np.intp) - 1) * width + (x0.astype(np.intp) - 1)
    out = None
    for j in range(4):
        row = base + j * width
        line = (wx[0] * flat.take(row) + wx[1] * flat.take(row + 1)
                + wx[2] * flat.take(row + 2) + wx[3] * flat.take(row + 3))
        out = wy[j] * line if out is None else out + wy[j] * line
    return out


def sample_bilinear(flat, width, xs, ys):
    """Bilinear interpolation (float32) at (xs, ys) from the row-major pixels ``flat``.

    Positions outside [0, width-1] x [0, height-1] are clamped to the border, which extends the
    image by replication.
    """
    height = flat.size // width
    xs = np.clip(xs, 0.0, width - 1.0 - 1e-6)
    ys = np.clip(ys, 0.0, height - 1.0 - 1e-6)
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    ax = (xs - x0).astype(np.float32)
    ay = (ys - y0).astype(np.float32)
    base = y0.astype(np.intp) * width + x0.astype(np.intp)
    top = flat.take(base)
    top += ax * (flat.take(base + 1) - top)
    bottom = flat.take(base + width)
    bottom += ax * (flat.take(base + width + 1) - bottom)
    return top + ay * (bottom - top)


def steepest_descent(fx, fy, dx, dy, affine: bool):
    """(k, n, m) steepest-descent images of the reference windows: m = 6 affine, 2 translation."""
    if affine:
        return np.stack([fx, fx * dx, fx * dy, fy, fy * dx, fy * dy], axis=2)
    return np.stack([fx, fy], axis=2)


def _row_dots(matrix, vector):
    """``matrix @ vector`` for a (k, n) matrix, without BLAS (see :func:`gradient`)."""
    return np.einsum("pn,n->p", matrix, vector)


def gradient(rx, ry, dx32, dy32, affine: bool):
    """Sum over each window of the steepest-descent images times the residual, from the residual
    already multiplied by the reference gradients (``rx = fx * r``, ``ry = fy * r``).

    The products are ``einsum``, deliberately not ``rx @ dx32``: that is a BLAS call, and a
    threaded BLAS (OpenBLAS in the macOS and Linux numpy wheels) wakes its whole thread pool for
    every one of these small products. In one process that costs several times the product
    itself; in tracking worker processes the pools of all workers fight over the cores, which
    made tracking about ten times slower than a single process on an Apple M4.
    """
    if affine:
        return np.stack([rx.sum(axis=1), _row_dots(rx, dx32), _row_dots(rx, dy32),
                         ry.sum(axis=1), _row_dots(ry, dx32), _row_dots(ry, dy32)], axis=1)
    return np.stack([rx.sum(axis=1), ry.sum(axis=1)], axis=1)


def inverse_delta(dp):
    """3x3 inverses of the incremental warps ``dp`` ((k, 6) affine or (k, 2) translation) and
    whether each is invertible."""
    k = len(dp)
    if dp.shape[1] == 6:
        a, b, tu, c, d, tv = 1.0 + dp[:, 1], dp[:, 2], dp[:, 0], dp[:, 4], 1.0 + dp[:, 5], dp[:, 3]
    else:
        a, d, b, c = np.ones(k), np.ones(k), np.zeros(k), np.zeros(k)
        tu, tv = dp[:, 0], dp[:, 1]
    det = a * d - b * c
    ok = np.abs(det) > EPS
    det = np.where(ok, det, 1.0)
    inv = np.zeros((k, 3, 3))
    inv[:, 0, 0], inv[:, 0, 1] = d / det, -b / det
    inv[:, 1, 0], inv[:, 1, 1] = -c / det, a / det
    inv[:, 0, 2] = -(inv[:, 0, 0] * tu + inv[:, 0, 1] * tv)
    inv[:, 1, 2] = -(inv[:, 1, 0] * tu + inv[:, 1, 1] * tv)
    inv[:, 2, 2] = 1.0
    return inv, ok


def compose(warp, inverse):
    """(k, 2, 3) warps followed (in window coordinates) by the (k, 3, 3) inverse updates."""
    full = np.concatenate([warp, np.broadcast_to([[[0.0, 0.0, 1.0]]], (len(warp), 1, 3))], axis=1)
    return np.einsum("pij,pjk->pik", full, inverse)[:, :2]


def step_size(dp, radius):
    """Largest displacement change (px) the update causes inside the window, approximately."""
    if dp.shape[1] == 6:
        shape = dp[:, [1, 2, 4, 5]] * radius
        return np.sqrt(dp[:, 0] ** 2 + dp[:, 3] ** 2 + np.einsum("pi,pi->p", shape, shape))
    return np.hypot(dp[:, 0], dp[:, 1])


def near_border(points, width: int, height: int, reach: float):
    """Which of ``points`` (k, 2) lie within ``reach`` px of the image border (or outside)."""
    points = np.asarray(points, dtype=np.float64)
    return ((points[:, 0] < reach) | (points[:, 0] > width - 1 - reach)
            | (points[:, 1] < reach) | (points[:, 1] > height - 1 - reach))


def window_points(centre, warp, dx, dy):
    """Current-frame (xs, ys), each (k, n), of windows around ``centre`` under ``warp``."""
    xs = centre[:, :1] + warp[:, 0, :1] * dx + warp[:, 0, 1:2] * dy + warp[:, 0, 2:]
    ys = centre[:, 1:] + warp[:, 1, :1] * dx + warp[:, 1, 1:2] * dy + warp[:, 1, 2:]
    return xs, ys
