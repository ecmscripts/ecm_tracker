"""Parameter sweep: compare the LK window size on a few probe points, then track with the best.

Needs a sequence with seed points (open a folder, define an ROI, detect corners), then run
this in the Script Editor. Each size is tried with ``session.preview_track`` on a couple of
dozen probe points (the same tracker on the same frames, but only those points, so it takes
seconds and changes nothing); only the best size is used for the full run at the end. The
Tracker Lab window does the same interactively.
"""
import numpy as np

from ecm_tracker import get_session

session = get_session()
if session.n_seeds == 0:
    raise SystemExit("Detect or add seed points first.")

probes = session.probe_points(24)  # spread over the seeds
best = None
for win in (11, 15, 21, 31, 41):
    preview = session.preview_track(probes, win_size=win)
    lost = int((preview.status_fw[-1] == 0).sum())  # not valid on the last frame
    fb = preview.fb_mean_error[np.isfinite(preview.fb_mean_error)]
    median = float(np.median(fb)) if fb.size else float("inf")
    print(f"win_size {win:3d}: median FB error {median:.4f} px, lost {lost}/{len(probes)} probes")
    if best is None or (lost, median) < best[1:]:
        best = (win, lost, median)

print(f"best: win_size={best[0]}")
session.track(win_size=best[0])
