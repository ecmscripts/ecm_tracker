"""Analytic checks of app.core.strain."""
import numpy as np

from app.core.strain import StrainWindow, strain_field, component, principal_stretches, green_lagrange, auto_radius

np.set_printoptions(precision=6, suppress=False)


def grid(nx, ny, spacing, origin=(50.0, 50.0), jitter=0.0, seed=0):
    xs, ys = np.meshgrid(np.arange(nx) * spacing, np.arange(ny) * spacing)
    p = np.column_stack([xs.ravel(), ys.ravel()]) + np.asarray(origin)
    if jitter:
        p = p + np.random.default_rng(seed).normal(0, jitter, p.shape)
    return p


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def check(name, F, points, radius=None, translation=(0.0, 0.0)):
    cur = points @ F.T + np.asarray(translation)
    field = strain_field(np.stack([points, cur]), radius=radius)
    C = F.T @ F
    lam = np.sqrt(np.linalg.eigvalsh(C))[::-1]
    expected = dict(exx=(C[0, 0] - 1) / 2, eyy=(C[1, 1] - 1) / 2, exy=C[0, 1] / 2, e1=lam[0] - 1,
                    e2=lam[1] - 1, max_shear=(lam[0] - lam[1]) / 2, area_change=np.linalg.det(F) - 1)
    # polar decomposition rotation
    U, S, Vt = np.linalg.svd(F)
    R = U @ Vt
    expected["rotation_deg"] = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    worst = {}
    for k, v in expected.items():
        got = field.component(k)[1]
        d = np.nanmax(np.abs(got - v))
        worst[k] = d
    print(f"{name:40s} defined={field.defined[1].mean():.3f} maxerr=" +
          ", ".join(f"{k}:{v:.1e}" for k, v in worst.items()))
    return field


pts = grid(15, 12, 10.0, jitter=1.0)
check("identity", np.eye(2), pts, translation=(123.4, -56.7))
check("rotation 30", rot(30), pts)
check("rotation 170", rot(170), pts)
check("rotation -120", rot(-120), pts)
check("stretch 1.3 x 0.9", np.diag([1.3, 0.9]), pts)
check("simple shear g=0.2 (x += g y)", np.array([[1, 0.2], [0, 1]]), pts)
check("simple shear g=0.2 (y += g x)", np.array([[1, 0], [0.2, 1]]), pts)
check("R(40) @ U", rot(40) @ np.array([[1.25, 0.1], [0.1, 0.85]]), pts)
check("large strain 2.5x", np.diag([2.5, 0.6]), pts)
check("tiny strain 1e-6", np.diag([1 + 1e-6, 1 - 1e-6]), pts)

# Large image coordinates, windows far from the centroid
big = grid(400, 6, 12.5, origin=(10.0, 10.0))  # x up to 5000 px
print("big extent", big.min(0), big.max(0))
check("big image, strain 1e-4, transl 300", np.diag([1 + 1e-4, 1 - 5e-5]), big, radius=30.0, translation=(300.25, -150.5))
check("big image float64 1e-6", np.diag([1 + 1e-6, 1]), big, radius=30.0, translation=(300.25, -150.5))

# float32 storage (as TrackerResult) at large coords
F = np.diag([1 + 1e-4, 1 - 5e-5])
cur = (big @ F.T + [300.25, -150.5]).astype(np.float32)
f32 = strain_field(np.stack([big.astype(np.float32), cur]), radius=30.0)
print("float32 storage, big image: max |exx err| =", np.nanmax(np.abs(f32.exx[1] - ((F.T @ F)[0, 0] - 1) / 2)))

# Non-homogeneous field: u = a x^2/2 => dux/dx = a x ; compare to analytic at interior points
p = grid(30, 30, 8.0, origin=(0, 0))
a = 1e-3
cur = p.copy()
cur[:, 0] = p[:, 0] + 0.5 * a * p[:, 0] ** 2
field = strain_field(np.stack([p, cur]), radius=20.0)
Fxx = field.F[1][:, 0, 0]
interior = (p[:, 0] > 30) & (p[:, 0] < 200) & (p[:, 1] > 30) & (p[:, 1] < 200)
print("quadratic field interior max |Fxx - (1 + a x)| =", np.abs(Fxx[interior] - (1 + a * p[interior, 0])).max())
edge = p[:, 0] == 0
print("quadratic field left edge Fxx vs analytic (bias expected):", Fxx[edge][:3], 1 + a * p[edge, 0][:3])

# Collinear window: points on a line -> NaN
line = np.column_stack([np.arange(20) * 5.0, np.zeros(20)])
fl = strain_field(np.stack([line, line * 1.1]), radius=20.0)
print("collinear: any defined?", fl.defined.any())

# nearly collinear with tiny scatter
nl = line + np.column_stack([np.zeros(20), np.random.default_rng(1).normal(0, 1e-5, 20)])
fl = strain_field(np.stack([nl, nl * 1.1]), radius=20.0)
print("nearly collinear (1e-5 px scatter): any defined?", fl.defined.any(), np.nanmax(np.abs(fl.exx[1])) if fl.defined.any() else None)
nl = line + np.column_stack([np.zeros(20), np.random.default_rng(1).normal(0, 1e-2, 20)])
fl = strain_field(np.stack([nl, nl @ np.diag([1.1, 1.0]).T]), radius=20.0)
print("nearly collinear (1e-2 px scatter) defined frac:", fl.defined[1].mean(), "max eyy:", np.nanmax(np.abs(fl.eyy[1])) if fl.defined.any() else None)

# Reflection: det F < 0 -> NaN
fr = strain_field(np.stack([pts, pts @ np.diag([-1.0, 1.0]).T]), radius=25.0)
print("reflection defined?", fr.defined[1].any())

# Invalid points: displaced garbage that is marked invalid must not leak
cur = pts @ np.diag([1.1, 1.0]).T
bad = cur.copy()
rng = np.random.default_rng(3)
idx = rng.choice(len(pts), 20, replace=False)
bad[idx] += 50.0
valid = np.ones((2, len(pts)), bool)
valid[1, idx] = False
fv = strain_field(np.stack([pts, bad]), valid=valid, radius=25.0)
ok = fv.defined[1]
print("invalid-leak test: max |exx - 0.105| =", np.nanmax(np.abs(fv.exx[1][ok] - 0.105)), "undefined at invalid:", (~fv.defined[1][idx]).all())

# Invalid at reference
valid0 = np.ones((2, len(pts)), bool)
valid0[0, idx] = False
fv0 = strain_field(np.stack([pts, bad]), valid=valid0, radius=25.0)
print("invalid at ref -> undefined at those:", (~fv0.defined[:, idx]).all(), "others exx err", np.nanmax(np.abs(fv0.exx[1][~np.isin(np.arange(len(pts)), idx)] - 0.105)))

# Counting: n_points counts self
w = StrainWindow(pts, 25.0)
print("window sizes min/max", w.window_sizes.min(), w.window_sizes.max())

# auto radius on duplicate points
dup = np.concatenate([pts, pts])
try:
    print("auto radius with all points duplicated:", auto_radius(dup))
except ValueError as e:
    print("auto radius with all points duplicated raises:", e)
