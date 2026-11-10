"""Full-field strain: track a grid with affine Lucas-Kanade, show the strain map, export it.

Needs a loaded sequence with an ROI (open a folder, define the ROI), then run this in the Script
Editor. Local strain compares neighbouring points, so it needs the accurate trackers
("lk_affine" or "dic"); they share large jobs among worker processes automatically.
"""
import os

import numpy as np

from ecm_tracker import get_session

session = get_session()
if session.roi is None:
    raise SystemExit("Open a sequence and define an ROI first.")

session.detect_grid(spacing_x=12, spacing_y=12)
session.track(method="lk_affine", win_size=31)
session.cleanup(fw_failures=0, fb_max=0.5)  # complete, consistent tracks only

field = session.strain()  # strain window: 2.5 x the grid spacing; session.strain(radius=40) to set it
last = field.exx[-1]  # (points,) Green-Lagrange strain along x on the last frame
print(f"{session.n_active} points, strain window radius {field.radius:.1f} px")
print(f"last frame Exx: median {np.nanmedian(last):.4f}, "
      f"5-95 % range {np.nanpercentile(last, 5):.4f} .. {np.nanpercentile(last, 95):.4f}")
print(f"largest principal strain e1 anywhere: {np.nanmax(field.e1):.4f}")

# Show it on the canvas (blue = shortening, gray = none, red = stretching) ...
session.set_display_params(color_by="exx", strain_map=True)
session.set_current_frame(session.last_index)
# ... and write every frame's field next to the images.
path = session.export_strain(os.path.join(session.source_dir, "strain.npz"))
print("wrote", path)
