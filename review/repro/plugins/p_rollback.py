"""install_zip replacing two plugins: if placing the 2nd fails and removing the 1st new copy also
fails (e.g. a file locked by Dropbox/antivirus), _roll_back stops at the first OSError and the
previous versions of BOTH plugins stay hidden as dot-folders (discovery ignores them)."""
import shutil, tempfile, zipfile
from pathlib import Path
from app.plugins import packages

base = Path(tempfile.mkdtemp(prefix="rollback_"))
plugins = base / "plugins"
for pid in ("alpha", "beta"):
    (plugins / pid).mkdir(parents=True)
    (plugins / pid / "__init__.py").write_text("# old version\n")
z = base / "both.zip"
with zipfile.ZipFile(z, "w") as zf:
    zf.writestr("alpha/__init__.py", "# new\n")
    zf.writestr("beta/__init__.py", "# new\n")

real_move, real_rmtree = shutil.move, shutil.rmtree
def move(src, dst, *a, **k):
    if dst.endswith("beta"):
        raise OSError("simulated: cross-device copy failed")
    return real_move(src, dst, *a, **k)
def rmtree(path, *a, **k):
    if str(path).endswith("alpha") and "plugins" in str(path):
        raise OSError("simulated: file in use")
    return real_rmtree(path, *a, **k)
packages.shutil.move, packages.shutil.rmtree = move, rmtree
try:
    packages.install_zip(z, plugins, overwrite=True)
except OSError as exc:
    print("install raised:", exc)
finally:
    packages.shutil.move, packages.shutil.rmtree = real_move, real_rmtree
print("plugin ids discovered now:", packages.plugin_ids(plugins))
print("folders:", sorted(p.name for p in plugins.iterdir()))
