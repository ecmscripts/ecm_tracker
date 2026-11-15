"""Checks of pair_transform geometry."""
import cv2
import numpy as np

from app.core.pair_transform import PairAlignment, alignment_crop, largest_valid_rectangle

rng = np.random.default_rng(0)
mismatch = 0
for trial in range(300):
    angle = float(rng.uniform(-45, 45))
    s = float(rng.uniform(0.7, 1.4))
    stretch = np.array([[s * rng.uniform(0.9, 1.1), rng.uniform(-0.05, 0.05)], [0, s * rng.uniform(0.9, 1.1)]])
    stretch[1, 0] = stretch[0, 1]
    tx, ty = float(rng.uniform(-30, 30)), float(rng.uniform(-30, 30))
    a = PairAlignment(translation=(tx, ty), mode="affine", affine_stretch=tuple(map(tuple, stretch)),
                      rotation_enabled=True, angle_degrees=angle)
    dh, dw = int(rng.integers(60, 200)), int(rng.integers(60, 200))
    rh, rw = int(rng.integers(60, 200)), int(rng.integers(60, 200))
    support = cv2.warpAffine(np.ones((dh, dw), np.float32), a.matrix((dh, dw)), (rw, rh),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    exact = support == 1.0
    loose = support >= 1.0 - 1e-6
    if (exact != loose).any():
        mismatch += 1
    # Verify the crop: every pixel of the crop must have all bilinear taps inside the destination
    x, y, w, h = alignment_crop((rh, rw), (dh, dw), a)
    if w == 0 or h == 0:
        continue
    inv = cv2.invertAffineTransform(a.matrix((dh, dw)))
    ys, xs = np.mgrid[y:y + h, x:x + w]
    src = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    mapped = inv @ src
    outside = ((mapped[0] < -1e-3) | (mapped[0] > dw - 1 + 1e-3) | (mapped[1] < -1e-3) | (mapped[1] > dh - 1 + 1e-3))
    if outside.any():
        print("trial", trial, "crop samples outside destination by",
              max(-mapped[0].min(), mapped[0].max() - (dw - 1), -mapped[1].min(), mapped[1].max() - (dh - 1)))
print("interior support values not exactly 1.0 in", mismatch, "of 300 trials")
