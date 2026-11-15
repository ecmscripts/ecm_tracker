"""cleanup / quality edge cases and timing."""
import time

import numpy as np

from app.core.roi import ROI
from app.core.result import TrackerResult
from app.core.cleanup import (compute_metrics, build_mask, thresholds_from_filters, Thresholds, BandFilter,
                              thresholds_from_dict, thresholds_to_dict, filters_from_thresholds)
from app.core.quality import frame_quality, robust_cutoff, color_scale, max_displacement


def result_from(coords_fw, status_fw, err_fw, coords_bw=None, status_bw=None, fb=None, error_kind="photometric"):
    n, p = status_fw.shape
    coords_bw = coords_fw if coords_bw is None else coords_bw
    status_bw = status_fw if status_bw is None else status_bw
    fb = np.zeros(p, np.float32) if fb is None else fb
    return TrackerResult(0, n - 1, coords_fw, status_fw, err_fw, coords_bw, status_bw,
                         np.zeros((n, p), np.float32), fb, fb, error_kind=error_kind)


# 4 frames, 3 points. point 1 fails at frame 2 (frozen), point 2 never tracks.
n, p = 4, 3
c = np.zeros((n, p, 2), np.float32)
c[:, 0] = [[10, 10], [11, 10], [12, 10], [13, 10]]
c[:, 1] = [[20, 20], [25, 20], [25, 20], [25, 20]]
c[:, 2] = [[30, 30]] * 4
s = np.ones((n, p), np.uint8)
s[2:, 1] = 0
s[1:, 2] = 0
e = np.zeros((n, p), np.float32)
e[1:, 0] = [1, 2, 3]
e[1, 1] = 4
e[2:, 1] = np.inf
e[1:, 2] = np.inf
fb = np.array([0.1, np.inf, np.inf], np.float32)
r = result_from(c, s, e, fb=fb)
m = compute_metrics(r, None, (100, 100))
print("fail_fw", m.fail_count_fw, "max_err", m.max_err_fw, "mean_err", m.mean_err_fw, "max_step", m.max_step)
print("all disabled keeps", build_mask(m, Thresholds()))
print("fb_mean<=1 keeps", build_mask(m, thresholds_from_filters(fb_mean=1.0)))
print("distance<=1 keeps", build_mask(m, thresholds_from_filters(distance=1.0)))
print("complete tracks", build_mask(m, thresholds_from_filters(fw_failures=0, bw_failures=0)))

# float32 vs float64 comparison at the threshold
fb = np.array([0.1, 0.3, 0.7], np.float32)
r = result_from(np.zeros((2, 3, 2), np.float32), np.ones((2, 3), np.uint8), np.zeros((2, 3), np.float32), fb=fb)
m = compute_metrics(r, None, (10, 10))
print("fb values (float32 shown as %.6f):", [f"{v:.6f}" for v in m.fb_mean], " fb_mean<=0.1 keeps", build_mask(m, thresholds_from_filters(fb_mean=0.1)),
      " fb_mean<=0.3 keeps", build_mask(m, thresholds_from_filters(fb_mean=0.3)))

# Round-trips
thr = thresholds_from_filters(fb_mean=0.5, drop_left_roi=True, min_eigenvalue=0.001)
assert thresholds_from_dict(thresholds_to_dict(thr)) == thr
print("filters roundtrip", filters_from_thresholds(thr))

# quality
print("robust_cutoff all inf:", robust_cutoff(np.array([np.inf, np.nan])))
print("robust_cutoff [0,0,0,1]:", robust_cutoff(np.array([0, 0, 0, 1.0])))
print("robust_cutoff const:", robust_cutoff(np.array([2.0] * 5)))
print("color_scale empty:", color_scale(np.array([])), "zeros:", color_scale(np.zeros(4)), "neg:", color_scale(np.array([-1.0, -2.0])))
q = frame_quality(result_from(c, s, e, fb=np.array([0.1, np.inf, np.inf], np.float32)), None)
print("frame_quality n_valid", q.n_valid, "fb_median", q.fb_median)
print("max_displacement", max_displacement(result_from(c, s, e, fb=np.zeros(3, np.float32))))

# Timing on a dense DIC-like grid
P, N = 20000, 100
rng = np.random.default_rng(0)
base = rng.uniform(100, 900, (P, 2)).astype(np.float32)
coords = (base[None] + np.linspace(0, 5, N)[:, None, None]).astype(np.float32)
st = np.ones((N, P), np.uint8)
er = rng.random((N, P)).astype(np.float32)
big = TrackerResult(0, N - 1, coords, st, er, coords, st, er, np.zeros(P, np.float32), np.zeros(P, np.float32))
roi = ROI([(50, 50), (950, 50), (950, 950), (50, 950)])
t = time.perf_counter()
compute_metrics(big, None, (1000, 1000))
t1 = time.perf_counter() - t
t = time.perf_counter()
compute_metrics(big, roi, (1000, 1000))
t2 = time.perf_counter() - t
print(f"compute_metrics {P} points x {N} frames: no ROI {t1:.2f} s, with ROI {t2:.2f} s")
