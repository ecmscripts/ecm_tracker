"""ROI mask (truncated corners) vs ROI.contains: seeds outside the polygon, flagged 'left ROI'."""
import numpy as np
import cv2

from app.core.roi import ROI
from app.core.feature_detection import shi_tomasi, DEFAULT_SHI_TOMASI
from app.core.result import TrackerResult
from app.core.cleanup import compute_metrics, build_mask, thresholds_from_filters

rng = np.random.default_rng(0)
gray = (rng.random((200, 200)) * 255).astype(np.uint8)
gray = cv2.GaussianBlur(gray, (3, 3), 0)

# ROI with corners as a mouse would give them (snapped to 0.01 px)
roi = ROI([(20.7, 20.7), (120.6, 20.7), (120.6, 120.6), (20.7, 120.6)])
mask = roi.mask(200, 200)
print("polygon_int:", roi.polygon_int().tolist())
cols = np.flatnonzero(mask.any(axis=0))
rows = np.flatnonzero(mask.any(axis=1))
print("mask covers columns", cols.min(), "..", cols.max(), " rows", rows.min(), "..", rows.max())
print("contains(20, 50)?", roi.contains(20.0, 50.0), " contains(120.5, 50)?", roi.contains(120.5, 50.0))

params = dict(DEFAULT_SHI_TOMASI, maxCorners=5000, minDistance=1.0, qualityLevel=0.001)
pts = shi_tomasi(gray, mask, params)
inside = roi.contains_many(pts)
print(f"detected {len(pts)} seeds, {int((~inside).sum())} of them outside the ROI polygon:",
      pts[~inside][:5].tolist())

# A result where nothing moves: 3 frames, every point valid, zero error.
n, p = 3, len(pts)
coords = np.repeat(pts[None], n, axis=0)
result = TrackerResult(0, n - 1, coords, np.ones((n, p), np.uint8), np.zeros((n, p), np.float32),
                       coords, np.ones((n, p), np.uint8), np.zeros((n, p), np.float32),
                       np.zeros(p, np.float32), np.zeros(p, np.float32))
metrics = compute_metrics(result, roi, (200, 200))
print("static points flagged left_roi:", int(metrics.left_roi.sum()))
keep = build_mask(metrics, thresholds_from_filters(drop_left_roi=True))
print("drop_left_roi removes", int((~keep).sum()), "points that never moved")
