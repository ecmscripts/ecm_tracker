"""A folder chosen in the Open Directory dialog whose path has non-ASCII characters (e.g. a
"10µm" or "Müller" folder) cannot be opened on Windows: cv2.imread gets the path in the ANSI
code page. (Core issue, surfaced through the GUI's open dialogs.)"""
import os
import shutil

from common import APP, tmpdir

import cv2
import numpy as np

from app.scripting import Session

for name in ("plain_ascii", "Müller_10µm", "細胞"):
    folder = tmpdir(name)
    for i in range(3):
        ok, buf = cv2.imencode(".png", np.full((40, 50, 3), 30 * i, np.uint8))
        buf.tofile(os.path.join(folder, f"img_{i}.png"))  # write without cv2.imwrite's path issue
    s = Session()
    try:
        n = s.open_directory(folder)
        print(f"{name!r}: opened {n} frames")
    except Exception as exc:
        print(f"{name!r}: {type(exc).__name__}: {exc}")
