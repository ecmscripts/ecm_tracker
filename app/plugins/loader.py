"""Where plugins live and how one is imported (Qt-free).

Shared by the GUI's :class:`~app.plugins.manager.PluginManager` and by headless sessions, which
import a plugin on demand when a script asks for ``session.plugin("<id>")``. Every plugin is a
package folder in ONE directory, ``plugins/`` next to the application (the repo root in a source
checkout, the executable's directory in a frozen build), imported as ``plugins.<folder>``.
"""
from __future__ import annotations

import importlib
import inspect
import sys
import types
from pathlib import Path
from typing import Iterable, List, Optional, Set

from app.core import settings
from app.plugins import packages
from app.plugins.base import SUPPORTED_API_VERSIONS, PluginEngine, TrackerPlugin

SETTINGS_SECTION = "plugins"  # settings.json: {"disabled": [plugin_id, ...]}


def _project_root() -> Path:
    """Locate the directory that holds the ``plugins/`` folder.

    In a source checkout that's the repo root, two levels up from this file
    (.../tracker/app/plugins/loader.py -> .../tracker). In a Nuitka-standalone
    build the source tree is gone and ``plugins/`` ships next to the executable,
    so anchor on the compiled binary's directory (``__compiled__.containing_dir``)
    — a compiled module's ``__file__`` points inside the baked-in package tree,
    not the dist folder. Nuitka does not set ``sys.frozen``, hence the
    ``__compiled__`` probe.
    """
    compiled = globals().get("__compiled__")
    if compiled is not None:
        return Path(compiled.containing_dir)
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = _project_root()
PLUGINS_DIR = PROJECT_ROOT / "plugins"  # the one and only plugin folder


def plugin_ids(plugins_dir: Optional[Path] = None) -> List[str]:
    """Sorted ids (folder names) of the plugin packages in the plugins folder."""
    return packages.plugin_ids(PLUGINS_DIR if plugins_dir is None else plugins_dir)


def ensure_package(project_root: Optional[Path] = None, plugins_dir: Optional[Path] = None) -> None:
    """Make ``plugins`` an importable package rooted at the plugins folder.

    Standalone Nuitka wipes ``sys.path`` and ignores ``PYTHONPATH``, and the folder may lack
    an ``__init__.py``, so the package module is created when the import fails; its
    ``__path__`` is pinned to the plugins folder either way."""
    project_root = PROJECT_ROOT if project_root is None else project_root
    plugins_dir = PLUGINS_DIR if plugins_dir is None else plugins_dir
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    importlib.invalidate_caches()
    try:
        package = importlib.import_module("plugins")
    except ModuleNotFoundError as exc:
        if exc.name != "plugins":
            raise
        package = types.ModuleType("plugins")
        package.__package__ = "plugins"
        sys.modules["plugins"] = package
    package.__path__ = [str(plugins_dir)]


def find_plugin_class(module) -> Optional[type]:
    """The module's ``PLUGIN`` class, else its single TrackerPlugin subclass, else None."""
    explicit = getattr(module, "PLUGIN", None)
    if explicit is not None:
        if inspect.isclass(explicit) and explicit is not TrackerPlugin and issubclass(explicit, TrackerPlugin):
            return explicit
        raise TypeError("PLUGIN must name a TrackerPlugin subclass")
    candidates = set()
    for obj in vars(module).values():
        if (
            inspect.isclass(obj)
            and issubclass(obj, TrackerPlugin)
            and obj is not TrackerPlugin
            and obj.__module__.startswith(module.__name__)
        ):
            candidates.add(obj)
    if len(candidates) > 1:
        raise ValueError("Ambiguous plugin classes; expose PLUGIN = YourClass.")
    return next(iter(candidates), None)


def validate_plugin_class(cls) -> None:
    """Raise TypeError/ValueError if the plugin class's metadata breaks the contract."""
    if type(cls.ORDER) is not int:
        raise TypeError("ORDER must be an integer")
    if not isinstance(cls.NAME, str) or not cls.NAME.strip():
        raise TypeError("NAME must be a nonempty string")
    if not isinstance(cls.DESCRIPTION, str):
        raise TypeError("DESCRIPTION must be a string")
    if type(cls.API_VERSION) is not int or cls.API_VERSION not in SUPPORTED_API_VERSIONS:
        raise ValueError(
            f"Unsupported API_VERSION {cls.API_VERSION!r}; this host supports "
            f"{', '.join(map(str, SUPPORTED_API_VERSIONS))}"
        )
    engine = cls.ENGINE
    if engine is not None and not (inspect.isclass(engine) and issubclass(engine, PluginEngine)):
        raise TypeError("ENGINE must be a PluginEngine subclass (or None)")


def load_plugin_class(plugin_id: str, *, project_root: Optional[Path] = None,
                      plugins_dir: Optional[Path] = None) -> type:
    """Import ``plugins.<plugin_id>`` and return its validated plugin class.

    Raises ``LookupError`` if there is no such plugin folder; import errors and contract
    violations propagate."""
    plugins_dir = PLUGINS_DIR if plugins_dir is None else plugins_dir
    if plugin_id not in plugin_ids(plugins_dir):
        raise LookupError(plugin_id)
    ensure_package(project_root, plugins_dir)
    module = importlib.import_module(f"plugins.{plugin_id}")
    cls = find_plugin_class(module)
    if cls is None:
        raise TypeError("No TrackerPlugin subclass found (expose PLUGIN = YourClass).")
    validate_plugin_class(cls)
    return cls


def purge_modules(plugin_id: str) -> None:
    """Drop a plugin's cached modules so its next import reads the files on disk."""
    prefix = f"plugins.{plugin_id}"
    for name in [m for m in sys.modules if m == prefix or m.startswith(prefix + ".")]:
        del sys.modules[name]


def disabled_ids() -> Set[str]:
    """Plugins the user disabled in the Plugin Manager (a GUI preference)."""
    ids = (settings.get_section(SETTINGS_SECTION) or {}).get("disabled", [])
    return {i for i in ids if isinstance(i, str)} if isinstance(ids, list) else set()


def save_disabled_ids(ids: Iterable[str]) -> None:
    section = settings.get_section(SETTINGS_SECTION) or {}
    section["disabled"] = sorted(set(ids))
    settings.update_section(SETTINGS_SECTION, section)
