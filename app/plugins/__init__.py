"""ECM Tracker plugin SDK.

Public API for plugin authors::

    from app.plugins import TrackerPlugin, PluginEngine, command, Change     # Qt-free
    from app.plugins import PluginContext, CanvasInteraction                   # PySide6

The Qt-free half (:mod:`app.plugins.base`: plugin class, scripting engine, engine context) is
importable without PySide6, so a plugin's engine also runs in headless scripts
(``tracker --run``). Names are imported on first access: ``from app.plugins import PluginEngine``
never loads Qt; ``PluginContext`` / ``CanvasInteraction`` / ``PluginSignals`` do.

See ``plugins/PLUGIN_CONTRACT.md`` for the author's contract and the example plugins.
"""
import importlib

_SOURCES = {
    "API_VERSION": "app.plugins.base",
    "SUPPORTED_API_VERSIONS": "app.plugins.base",
    "Change": "app.plugins.base",
    "EngineContext": "app.plugins.base",
    "OperationCancelled": "app.plugins.base",
    "PluginEngine": "app.plugins.base",
    "SessionError": "app.plugins.base",
    "StaleResultError": "app.plugins.base",
    "TrackerPlugin": "app.plugins.base",
    "TrackingSnapshot": "app.plugins.base",
    "command": "app.plugins.base",
    "require_float": "app.plugins.base",
    "require_int": "app.plugins.base",
    "CanvasInteraction": "app.plugins.api",
    "PluginContext": "app.plugins.api",
    "PluginSignals": "app.plugins.api",
}

__all__ = sorted(_SOURCES)


def __getattr__(name):
    module = _SOURCES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
