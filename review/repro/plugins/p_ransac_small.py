"""ransac_affine with n <= sample_size: a plain least-squares fit (pulled by the outlier) decides,
so good points can be classified as outliers while the docstring of affine_zones._ransac_affine
promises 'every point is an inlier (nothing to clean)'."""
import numpy as np
from app.plugins.analysis import ransac_affine
src = np.array([[0, 0], [40, 0], [0, 40], [40, 40], [20, 20], [10, 30]], float)
dst = src * [1.1, 1.0]
dst[4] += [25, -25]          # one gross outlier among 6 points
for s in (6, 3):
    M, inl = ransac_affine(src, dst, sample_size=s, reproj=3.0)
    print(f"sample_size={s}: model found={M is not None}, inliers={inl.astype(int).tolist()}")
print("scan of outlier size (n=6 <= sample_size=6):")
for off in (4, 6, 8, 10, 12, 15):
    d = src * [1.1, 1.0]
    d[4] += [off, -off]
    M, inl = ransac_affine(src, d, sample_size=6, reproj=3.0)
    print(f"  offset {off:>2}px: model={M is not None} inliers={inl.astype(int).tolist()}")
