"""Does a ".. " (dot-dot-space) or "..." path component climb out on Windows?"""
import os, tempfile, zipfile
from pathlib import Path
from app.plugins import packages

root = Path(tempfile.mkdtemp(prefix="dotspace_"))
deep = root / "a" / "b"
deep.mkdir(parents=True)
for comp in [".. ", "..."," ..", ". .", "..\t"]:
    target = deep.joinpath(comp, "probe.txt")
    try:
        with open(target, "w") as f:
            f.write("x")
        found = [str(p.relative_to(root)) for p in root.rglob("probe.txt")]
        print(repr(comp), "->", target, "wrote; files now:", found)
        for p in root.rglob("probe.txt"):
            p.unlink()
    except OSError as exc:
        print(repr(comp), "->", type(exc).__name__, exc)

# And through install_zip into a temp plugins folder:
base = Path(tempfile.mkdtemp(prefix="zipds_"))
plugins_dir = base / "plugins"
z = base / "ds.zip"
with zipfile.ZipFile(z, "w") as zf:
    zf.writestr("ds/__init__.py", "PLUGIN = None\n")
    zf.writestr("ds/.. /escaped_from_plugin.txt", "x")
print("member ->", packages._member_path(zipfile.ZipInfo("ds/.. /escaped_from_plugin.txt")))
try:
    print("installed", packages.install_zip(z, plugins_dir))
except Exception as exc:
    print("install raised", type(exc).__name__, exc)
print("files under plugins dir:", [str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()])
