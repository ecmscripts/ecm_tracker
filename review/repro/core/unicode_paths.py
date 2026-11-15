import os, tempfile, pathlib
os.environ["TRACKER_CONFIG_DIR"] = tempfile.mkdtemp()
import cv2, numpy as np
from app.scripting import Session
root = pathlib.Path(tempfile.mkdtemp()) / "München" / "测试"
root.mkdir(parents=True)
for i in range(2):
    (root / f"img_{i}.png").write_bytes(cv2.imencode(".png", np.full((20, 20, 3), 100 + i, np.uint8))[1].tobytes())
s = Session()
try:
    print("frames:", s.open_directory(str(root)))
except Exception as exc:
    print("ERROR:", type(exc).__name__, exc)
