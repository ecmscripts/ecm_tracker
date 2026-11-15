"""Cost of a large strain window on a dense grid (what the Display dialog allows: up to 10000 px)."""
import sys
import time
import tracemalloc

import numpy as np

from app.core.strain import StrainWindow

radius = float(sys.argv[1])
nx = ny = 141  # ~20,000 points, 10 px apart
xs, ys = np.meshgrid(np.arange(nx) * 10.0, np.arange(ny) * 10.0)
pts = np.column_stack([xs.ravel(), ys.ravel()])
tracemalloc.start()
t = time.perf_counter()
w = StrainWindow(pts, radius)
t_build = time.perf_counter() - t
_, peak_build = tracemalloc.get_traced_memory()
tracemalloc.reset_peak()
t = time.perf_counter()
F, n = w.deformation_gradients(pts * 1.01)
t_frame = time.perf_counter() - t
_, peak_frame = tracemalloc.get_traced_memory()
print(f"P={len(pts)} radius={radius:g}: mean window {n.mean():.0f} points, build {t_build:.1f} s "
      f"(peak {peak_build / 1e9:.2f} GB), one frame {t_frame:.2f} s (peak {peak_frame / 1e9:.2f} GB)")
