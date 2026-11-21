"""Even out flickering or drifting light before tracking, without changing any image.

Needs a loaded sequence with an ROI and seed points (open a folder, define the ROI, detect
points), then run this in the Script Editor. The normalization is only a setting: the tracker
and the display read the frames through it, and `session.clear_normalization()` removes it.
"""
import numpy as np

from ecm_tracker import get_session

session = get_session()
if not session.n_seeds:
    raise SystemExit("Open a sequence, define an ROI and detect points first.")

# The region whose brightness should stay the same in every frame: here the whole image.
height, width = session.image_size()
region = (0, 0, width, height)


def region_means(raw):
    x, y, w, h = region
    frames = range(session.reference_index, session.last_index + 1)
    return np.array([session.frame_gray(i, raw=raw)[y:y + h, x:x + w].mean() for i in frames])


# "linear" matches brightness and contrast to the reference frame. Others: "gain", "offset",
# "percentile" (with low=, high=) and "histogram"; strength=0.5 applies half the correction.
session.set_normalization(region, "linear")
before, after = region_means(raw=True), region_means(raw=False)
print(f"mean brightness of the region over the range: {before.min():.1f} .. {before.max():.1f} "
      f"originally, {after.min():.1f} .. {after.max():.1f} normalized")

session.track()
print(f"tracked {session.n_points} points on the normalized frames; "
      f"the images on disk are unchanged")
