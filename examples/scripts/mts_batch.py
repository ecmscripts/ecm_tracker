"""MTS Uniaxial batch: run the plugin's whole workflow on every experiment below a root folder.

Each sub-folder of ROOT that holds an MTS experiment (veddac/ images + VDCCam.log, and
mts/specimen.dat) gets a fresh headless Session: the experiment is loaded in acquisition-log
order, the reference is found by the pre-force threshold, the points are tracked, RANSAC drops
points that do not follow the homogeneous deformation, and the aligned data + per-frame measures
are exported into <experiment>/mts_uniaxial_project/. Existing projects are overwritten.

Headless:  tracker --run examples/scripts/mts_batch.py <root folder>
In the app: run it from the Script Editor; it asks for the root folder (the open project is not
            touched, every experiment gets its own session).
Tip: record one experiment in the app (Record, then work through the MTS window) to get the
exact commands and parameters of your recipe, and paste them below.
"""
import os
import sys

from ecm_tracker import Session, SessionError

root = sys.argv[1] if len(sys.argv) > 1 else input("Root folder with one sub-folder per experiment:")

for name in sorted(os.listdir(root)):
    folder = os.path.join(root, name)
    if not os.path.isdir(os.path.join(folder, "veddac")):
        continue
    session = Session()
    mts = session.plugin("mts_uniaxial")
    try:
        mts.set_specimen(10.0, 0.5)  # width, thickness (mm)
        mts.load_experiment(folder, resume=False)
        mts.detect_reference("Set preforce", preforce=0.1)
        h, w = session.image_size()
        session.set_roi_rectangle(0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h)
        session.detect_corners(maxCorners=400)
        session.track(win_size=31)
        session.cleanup(fb_max=1.0, drop_left_image=True)
        dropped = mts.apply_ransac(reproj=3.0)
        mts.export_aligned()
        mts.export_measures()
    except (SessionError, OSError, ValueError) as exc:
        print(f"skip {name}: {exc}")
        continue
    print(f"{name}: reference frame {session.reference_index}, {session.n_active} points "
          f"({dropped} RANSAC outliers dropped)")
