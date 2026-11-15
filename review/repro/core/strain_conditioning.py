"""Thin (nearly 1-D) point sets pass the 1e4 condition limit and amplify tracking noise."""
import numpy as np

from app.core.strain import strain_field

rng = np.random.default_rng(0)
# A 2 px wide band of points along x (e.g. corners along a fibre), 300 points over 600 px.
x = np.sort(rng.uniform(0, 600, 300))
y = rng.uniform(-1.0, 1.0, 300)
ref = np.column_stack([x, y])
F = np.diag([1.02, 0.99])  # true exx = 0.0202, eyy = -0.00995
noise = 0.01  # px, a good tracker
cur = ref @ F.T + rng.normal(0, noise, ref.shape)
field = strain_field(np.stack([ref, cur]), radius=25.0)
ok = field.defined[1]
true_eyy = 0.5 * (0.99 ** 2 - 1)
print(f"defined: {ok.mean():.2f}; eyy true {true_eyy:.4f}; fitted eyy median {np.nanmedian(field.eyy[1]):.4f}, "
      f"5..95 % [{np.nanpercentile(field.eyy[1], 5):.3f}, {np.nanpercentile(field.eyy[1], 95):.3f}]")
true_exx = 0.5 * (1.02 ** 2 - 1)
print(f"exx true {true_exx:.4f}; fitted exx 5..95 % [{np.nanpercentile(field.exx[1], 5):.4f}, {np.nanpercentile(field.exx[1], 95):.4f}]")
