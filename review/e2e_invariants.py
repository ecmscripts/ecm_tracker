"""End-to-end invariant check on synthetic data (review, November 2026).

Runs the complete pipeline headless on generated image sequences with known motion and checks
the invariants listed in REVIEW/ARCHITECTURE.md:

    uv run python review/e2e_invariants.py

Everything happens in a temporary folder with a temporary TRACKER_CONFIG_DIR; no user data or
settings are read or written. Exits non-zero on the first violated invariant.
"""
import csv
import os
import shutil
import sys
import tempfile

TEMP = tempfile.mkdtemp(prefix="ecm_e2e_")
os.environ["TRACKER_CONFIG_DIR"] = os.path.join(TEMP, "config")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.core.project_io import read_manifest  # noqa: E402
from app.plugins.testing import make_sequence, replay  # noqa: E402
from app.scripting import Session  # noqa: E402

DX, DY = 1.5, -0.75  # px per frame of the translation sequence
REFERENCE, LAST = 1, 7  # a non-zero reference exercises the global/cut offset
checks = 0


def check(condition, message):
    global checks
    checks += 1
    if not condition:
        print(f"FAILED: {message}")
        sys.exit(1)


def stretch_sequence(folder, n_frames=6, w=360, h=280, rate=0.02):
    """Speckle frames under a homogeneous x stretch of ``1 + rate * t`` about the image centre."""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 1.5)
    cx = (w - 1) / 2.0
    for t in range(n_frames):
        s = 1.0 + rate * t
        # frame(x) = base(cx + (x - cx) / s): a material point at X sits at cx + s (X - cx).
        m = np.float32([[1.0 / s, 0, cx - cx / s], [0, 1, 0]])
        frame = cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT)
        cv2.imwrite(os.path.join(folder, f"s_{t:02d}.png"), frame)
    return rate


def result_invariants(session, label):
    r = session.result
    n, p = r.n_frames, r.n_points
    check(r.reference_index == session.reference_index and r.last_index == session.last_index,
          f"{label}: result range equals the session range")
    check(n == r.last_index - r.reference_index + 1, f"{label}: frame axis matches the range")
    check(np.array_equal(r.coords_fw[0], session.seeds), f"{label}: coords_fw[0] == seeds")
    check(np.array_equal(r.coords_bw[-1], r.coords_fw[-1]), f"{label}: backward seeds = forward ends")
    for name in ("coords_fw", "coords_bw"):
        check(np.isfinite(getattr(r, name)).all(), f"{label}: {name} finite")
    sf, sb = r.status_fw.astype(int), r.status_bw.astype(int)
    check(sf[0].all(), f"{label}: every seed starts valid")
    check((np.diff(sf, axis=0) <= 0).all(), f"{label}: forward validity is cumulative")
    check((np.diff(sb, axis=0) >= 0).all(), f"{label}: backward validity is cumulative")
    check((sb[-1] <= sf[-1]).all(), f"{label}: backward starts only forward survivors")
    for xy, st in ((r.coords_fw, sf), (r.coords_bw[::-1], sb[::-1])):
        dead = st[1:] == 0
        check(np.array_equal(xy[1:][dead], xy[:-1][dead]), f"{label}: dead points are frozen")
    for name in ("err_fw", "err_bw", "fb_mean_error", "fb_max_error"):
        a = getattr(r, name)
        check(not np.isnan(a).any() and (a >= 0).all(), f"{label}: {name} is non-negative, no NaN")
    # FB error recomputed from the raw arrays.
    diff = np.linalg.norm(r.coords_fw.astype(np.float64) - r.coords_bw, axis=2)
    valid = (sf == 1) & (sb == 1)
    if n > 1:
        valid[-1] = False
    for j in range(p):
        values = diff[valid[:, j], j]
        if n == 1:
            expected = (0.0, 0.0)
        elif values.size:
            expected = (values.mean(), values.max())
        else:
            expected = (np.inf, np.inf)
        check(np.allclose([r.fb_mean_error[j], r.fb_max_error[j]], expected, rtol=1e-5, atol=1e-5),
              f"{label}: FB summary of point {j}")
    for name in ("coords_fw", "status_fw", "err_fw", "fb_mean_error"):
        check(not getattr(r, name).flags.writeable, f"{label}: {name} is read-only")


def export_invariants(session, folder, label):
    r = session.result
    exportable = session.active_mask & r.status_fw.all(axis=0).astype(bool)
    coords_path, sequence_path, shape = session.export_npy(os.path.join(folder, "coords.npy"))
    data = np.load(coords_path)
    bundle = np.load(os.path.splitext(coords_path)[0] + ".bundle.npz")
    ids = np.flatnonzero(exportable)
    check(np.array_equal(bundle["point_ids"], ids), f"{label}: export point ids = exportable points")
    check(np.array_equal(bundle["frame_indices"], np.arange(r.reference_index, r.last_index + 1)),
          f"{label}: export frame indices = reference..last (global)")
    check(np.array_equal(data, r.coords_fw[:, ids]) and np.array_equal(bundle["coords"], data),
          f"{label}: exported coordinates equal the tracked ones")
    with open(sequence_path, encoding="utf-8") as handle:
        check(handle.read().split() == [str(r.reference_index), str(r.last_index)],
              f"{label}: sequence.txt holds the global range")
    csv_path, _ = session.export_csv(os.path.join(folder, "coords.csv"))
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    names = [os.path.basename(session.frame_paths[g]) for g in range(r.reference_index, r.last_index + 1)]
    check([row[0] for row in rows[1:]] == names, f"{label}: CSV rows are the range's frames in order")
    values = np.array([[float(v) for v in row[1:]] for row in rows[1:]]).reshape(len(names), -1, 2)
    check(np.allclose(values, r.coords_fw[:, ids], atol=1e-6), f"{label}: CSV values = tracked coords")
    strain_path = session.export_strain(os.path.join(folder, "strain.npz"))
    field = np.load(strain_path)
    active = np.flatnonzero(session.active_mask)
    check(np.array_equal(field["point_ids"], active), f"{label}: strain point ids = active points")
    check(np.array_equal(field["valid"], r.status_fw[:, active].astype(bool)), f"{label}: strain validity")
    check(np.isnan(field["exx"][~field["valid"]]).all(), f"{label}: no strain where a track is invalid")
    return coords_path


def main():
    # ------------------------------------------------------------ translation, every algorithm
    translation = os.path.join(TEMP, "translation")
    make_sequence(translation, n_frames=9, w=320, h=240, dx=DX, dy=DY, seed=5)
    for method in ("lk", "lk_affine", "dic"):
        label = method
        results = []
        for workers in (1, 3):
            session = Session()
            session.open_directory(translation)
            session.set_frame_range(REFERENCE, LAST)
            session.set_roi_rectangle(40, 40, 280, 200)
            session.detect_grid(spacing_x=6, spacing_y=6)
            session.set_tracking_workers(workers)
            session.track(method=method)
            results.append(session)
        a, b = results[0].result, results[1].result
        for name in ("coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
                     "fb_mean_error", "fb_max_error"):
            check(np.array_equal(getattr(a, name), getattr(b, name)),
                  f"{label}: {name} identical with 1 and 3 workers")
        session = results[0]
        result_invariants(session, label)
        r = session.result
        ok = r.status_fw.all(axis=0).astype(bool)
        check(ok.mean() > 0.8, f"{label}: most points track ({ok.mean():.2f})")
        t = np.arange(r.n_frames)[:, None]
        truth = np.stack([r.coords_fw[0, ok, 0] + DX * t, r.coords_fw[0, ok, 1] + DY * t], axis=2)
        error = np.linalg.norm(r.coords_fw[:, ok] - truth, axis=2)
        check(np.median(error) < 0.05, f"{label}: median position error {np.median(error):.4f} px")

        # Cleanup only shrinks the active set; undo restores it exactly.
        before = session.active_mask.copy()
        session.cleanup(fb_mean=float(np.median(r.fb_mean_error[np.isfinite(r.fb_mean_error)])))
        after = session.active_mask.copy()
        check(not (after & ~before).any() and after.sum() < before.sum(), f"{label}: cleanup shrinks")
        session.undo_cleanup()
        check(np.array_equal(session.active_mask, before), f"{label}: undo restores the mask")
        session.cleanup(fb_mean=float(np.percentile(r.fb_mean_error[ok], 90)))
        out = os.path.join(TEMP, f"export_{method}")
        os.makedirs(out)
        export_invariants(session, out, label)

        # Project round trip: the reopened analysis is identical.
        project = session.save_project(os.path.join(translation, f"{method}.ecmproj"))
        check(read_manifest(project)["frames"]["reference"] == REFERENCE, f"{label}: manifest range")
        reopened = Session()
        reopened.open_project(project)
        for name in ("coords_fw", "status_fw", "err_fw", "coords_bw", "status_bw", "err_bw",
                     "fb_mean_error", "fb_max_error"):
            check(np.array_equal(getattr(reopened.result, name), getattr(r, name)),
                  f"{label}: project round trip keeps {name}")
        check(np.array_equal(reopened.active_mask, session.active_mask), f"{label}: mask round trip")
        check(reopened.result.tracking_method == method, f"{label}: producing method kept")
        check(not reopened.has_unsaved_changes, f"{label}: a just-opened project is saved")
        reopened.remove_points([int(np.flatnonzero(reopened.active_mask)[0])])
        check(reopened.has_unsaved_changes, f"{label}: removing a point is unsaved work")

    # ------------------------------------------------------- macro replays bit-identically
    session = Session()
    recorder = session.start_recording()
    session.open_directory(translation)
    session.set_frame_range(REFERENCE, LAST)
    session.set_roi_rectangle(40, 40, 280, 200)
    session.detect_corners(maxCorners=120)
    session.track(method="lk")
    session.cleanup(fb_mean=0.05)
    session.stop_recording()
    replayed = Session()
    replay(recorder.script(), replayed)
    check(np.array_equal(replayed.result.coords_fw, session.result.coords_fw)
          and np.array_equal(replayed.active_mask, session.active_mask), "macro replays identically")

    # ------------------------------------------------------- strain of a homogeneous stretch
    stretched = os.path.join(TEMP, "stretch")
    rate = stretch_sequence(stretched)
    session = Session()
    session.open_directory(stretched)
    session.set_roi_rectangle(60, 50, 300, 230)
    session.detect_grid(spacing_x=8, spacing_y=8)
    session.track(method="lk_affine")
    field = session.strain()
    r = session.result
    for t in range(1, r.n_frames):
        s = 1.0 + rate * t
        exx = np.nanmedian(field.exx[t])
        check(abs(exx - (s * s - 1) / 2) < 2e-3, f"stretch: frame {t} exx {exx:.5f} vs {(s * s - 1) / 2:.5f}")
        check(abs(np.nanmedian(field.eyy[t])) < 2e-3 and abs(np.nanmedian(field.exy[t])) < 2e-3,
              f"stretch: frame {t} eyy/exy ~ 0")

    # ------------------------------------------------------- workspace attribution
    other = os.path.join(TEMP, "other")
    make_sequence(other, n_frames=5, dx=0.5, dy=0.5, seed=9)
    session = Session()
    session.open_analysis(translation, without_project=True)
    session.set_roi_rectangle(40, 40, 280, 200)
    session.detect_grid(spacing_x=20, spacing_y=20)
    seeds_a = session.seeds.copy()
    session.open_analysis(other)
    check(session.n_images == 5 and session.seeds is None, "workspace: second analysis is fresh")
    session.set_roi_rectangle(50, 50, 200, 150)
    session.detect_grid(spacing_x=25, spacing_y=25)
    seeds_b = session.seeds.copy()
    session.switch_analysis(translation)
    check(session.n_images == 9 and np.array_equal(session.seeds, seeds_a), "workspace: A restored")
    session.switch_analysis(other)
    check(session.n_images == 5 and np.array_equal(session.seeds, seeds_b), "workspace: B restored")
    saved = session.save_all_projects()
    check(len(saved) == 2, "workspace: save all writes both analyses")
    for path in saved:
        manifest = read_manifest(path)
        folder = os.path.dirname(path)
        check(len(manifest["sequence"]["images"]["absolute"]) == (9 if folder == translation else 5),
              f"workspace: {os.path.basename(path)} describes its own folder")

    print(f"All {checks} end-to-end invariant checks passed.")
    shutil.rmtree(TEMP, ignore_errors=True)  # kept for inspection when a check fails


if __name__ == "__main__":
    main()
