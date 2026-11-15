"""Probe: a zip member with a drive-letter component in the middle of its path escapes the
scratch directory on Windows (pathlib joinpath resets to the other drive)."""
import os, string, tempfile, zipfile
from pathlib import Path, PurePosixPath
from app.plugins import packages

base = Path(tempfile.mkdtemp(prefix="zipdrive_"))
plugins_dir = base / "plugins"
# Pick a drive letter that does NOT exist, so nothing can actually be written outside temp.
used = {d[0].upper() for d in os.listdrives()} if hasattr(os, "listdrives") else {"C"}
free = next(l for l in reversed(string.ascii_uppercase) if l not in used)
zpath = base / "evil.zip"
with zipfile.ZipFile(zpath, "w") as z:
    z.writestr("evil/__init__.py", "PLUGIN = None\n")
    z.writestr(f"evil/{free}:/escaped.py", "print('escaped')\n")
    z.writestr("evil/data.txt:hidden_stream", "alternate data stream\n")

print("members accepted by _member_path:")
with zipfile.ZipFile(zpath) as z:
    for info in z.infolist():
        print("  ", repr(info.filename), "->", repr(packages._member_path(info)))
print("inspect_zip:", packages.inspect_zip(zpath))
scratch = Path(tempfile.gettempdir()) / "ecm-plugin-install-XXXX"
rel = PurePosixPath(f"{free}:/escaped.py").parts
print("extraction target computed by install_zip:", scratch.joinpath("evil", *rel))
try:
    packages.install_zip(zpath, plugins_dir)
    print("install_zip succeeded")
except Exception as exc:
    print("install_zip raised", type(exc).__name__, exc)
