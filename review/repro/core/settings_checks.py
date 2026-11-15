"""A settings file that fails to parse is silently replaced by the next update_section."""
import json
import os
import tempfile

cfg = tempfile.mkdtemp(prefix="cfg_")
os.environ["TRACKER_CONFIG_DIR"] = cfg

from app.core import settings

path = os.path.join(cfg, "settings.json")
# One non-finite value (pre-hardening versions wrote json.dump with allow_nan=True) or any
# hand-edit typo makes the whole file unreadable.
with open(path, "w", encoding="utf-8") as f:
    f.write('{"recent": {"files": ["C:/data/exp1.ecmproj"]}, "plugins": {"disabled": ["x"]},\n'
            ' "cleanup": {"fb_mean": {"enabled": true, "hi": Infinity, "cap": 1000000.0}}}\n')
print("load_settings ->", settings.load_settings())
settings.update_section("display", {"marker_size": 4})
print("file after update_section('display'):", open(path, encoding="utf-8").read().strip())
print("backup kept?", [n for n in os.listdir(cfg)])
