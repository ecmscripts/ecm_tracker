"""``session.plugins``: the scripting engines of the installed plugins (Qt-free).

A plugin may define an *engine* (:class:`~app.plugins.base.PluginEngine`): a Qt-free object that
owns the plugin's workflow state and exposes every action as a ``@command`` method. A session
creates a plugin's engine on first use — ``session.plugin("mts_uniaxial")`` — and keeps it for
its lifetime, so the plugin window, the Python console, scripts and headless runs all drive the
same object, and the macro recorder writes each top-level engine command as
``session.plugin('mts_uniaxial').set_crop(0, 120)``.

Where plugin classes come from is pluggable (:meth:`PluginRegistry.set_source`): headless, they
are imported from the ``plugins/`` folder on demand (:mod:`app.plugins.loader`); in the GUI the
plugin manager installs its own source, so scripts see exactly the enabled, loaded plugins.

Notifications: the session calls the registry before its own listeners, so every engine reacts
to a session change (:meth:`~app.plugins.base.PluginEngine.on_session_changed`, which only hears
about changes made by *others*) before the GUI and the plugin windows refresh. Afterwards the
engines' own events reach their listeners (the plugin windows). Failures in plugin hooks or
listeners are reported (logged, and shown in the GUI's status bar) — a broken plugin never
breaks a session command.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List

from app.scripting.session import SessionError

logger = logging.getLogger(__name__)

Resolver = Callable[[str], type]  # plugin id -> TrackerPlugin subclass (raises if unavailable)
Lister = Callable[[], List[str]]  # ids of the plugins that may be resolved


def _import_plugin_class(plugin_id: str) -> type:
    from app.plugins import loader

    try:
        return loader.load_plugin_class(plugin_id)
    except LookupError:
        raise SessionError(f"No plugin {plugin_id!r} in {loader.PLUGINS_DIR}.") from None
    except Exception as exc:
        raise SessionError(f"Plugin {plugin_id!r} failed to load: {exc}") from exc


def _plugin_folder_ids() -> List[str]:
    from app.plugins import loader

    return loader.plugin_ids()


class PluginRegistry:
    """The engines of one session's plugins (``session.plugins``).

    ``session.plugins.get("id")`` (= ``session.plugin("id")``, the form macros record),
    ``session.plugins["id"]`` and ``session.plugins.id`` all return the plugin's engine, creating
    it on first use. ``ids()`` lists the plugins that have one; ``loaded()`` the engines in use.
    """

    def __init__(self, session):
        self._session = session
        self._engines: Dict[str, object] = {}
        self._imported: Dict[str, object] = {}  # default source: plugin id -> class or error message
        self._resolve: Resolver = self._import_once
        self._available: Lister = _plugin_folder_ids
        self._status_handler = None
        self._warning_handler = None

    def _import_once(self, plugin_id: str) -> type:
        """The default (headless) source: import from the plugins folder, once per session —
        a plugin's code does not change under a running script."""
        if plugin_id not in self._imported:
            try:
                self._imported[plugin_id] = _import_plugin_class(plugin_id)
            except SessionError as exc:
                self._imported[plugin_id] = str(exc)  # a fresh error per lookup, same message
        outcome = self._imported[plugin_id]
        if isinstance(outcome, str):
            raise SessionError(outcome)
        return outcome

    # ---- configuration (front ends) ---------------------------------------------------------
    def set_source(self, resolve: Resolver, available: Lister) -> None:
        """Use ``resolve(plugin_id) -> plugin class`` (raising :class:`SessionError` when a plugin
        is unknown, disabled or broken) and ``available() -> [plugin_id, ...]`` to find plugins.
        The GUI installs the plugin manager's records here."""
        self._resolve, self._available = resolve, available

    def set_handlers(self, *, status=None, warning=None) -> None:
        """Route engine messages: ``status(message, timeout_ms)`` and ``warning(plugin_id, message)``.
        Without handlers both are logged."""
        self._status_handler, self._warning_handler = status, warning

    # ---- lookup ------------------------------------------------------------------------------
    def plugin_class(self, plugin_id: str) -> type:
        """The plugin class of ``plugin_id`` (imported / looked up, not instantiated)."""
        if not isinstance(plugin_id, str) or not plugin_id:
            raise TypeError(f"A plugin id is a folder name string, got {plugin_id!r}")
        return self._resolve(plugin_id)

    def engine_class(self, plugin_id: str) -> type:
        """The :class:`~app.plugins.base.PluginEngine` subclass of ``plugin_id``."""
        cls = self.plugin_class(plugin_id)
        if cls.ENGINE is None:
            raise SessionError(
                f"Plugin {plugin_id!r} ({cls.NAME}) has no scripting engine, so it cannot be "
                f"controlled from scripts. Scriptable plugins: {', '.join(self.ids()) or 'none'}.")
        return cls.ENGINE

    def get(self, plugin_id: str):
        """The engine of ``plugin_id``, created on first use (see ``Session.plugin``)."""
        engine = self._engines.get(plugin_id)
        if engine is not None:  # front ends unload an engine whenever its plugin's code goes away
            return engine
        return self._attach(plugin_id, self.engine_class(plugin_id))

    def ids(self) -> List[str]:
        """Ids of the available plugins that have a scripting engine."""
        out = []
        for plugin_id in self._available():
            try:
                if self._resolve(plugin_id).ENGINE is not None:
                    out.append(plugin_id)
            except Exception:  # unavailable plugins are simply not listed
                continue
        return out

    def loaded(self) -> List[str]:
        """Ids of the plugins whose engine exists in this session."""
        return list(self._engines)

    def __getitem__(self, plugin_id: str):
        return self.get(plugin_id)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self.get(name)
        except SessionError as exc:
            raise AttributeError(str(exc)) from None

    def __contains__(self, plugin_id) -> bool:
        return plugin_id in self.ids()

    def __iter__(self):
        return iter(self.ids())

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.ids()))

    def __repr__(self) -> str:
        return f"<Plugins: {', '.join(self.ids()) or 'none with a scripting engine'}>"

    # ---- lifecycle -----------------------------------------------------------------------------
    def _attach(self, plugin_id: str, engine_cls: type):
        """The engine of ``plugin_id`` if it is an ``engine_cls``; otherwise a new one (a stale
        engine of an older version of the plugin's code is unloaded first)."""
        engine = self._engines.get(plugin_id)
        if engine is not None:
            if type(engine) is engine_cls:
                return engine
            self.unload(plugin_id)
        return self._create(plugin_id, engine_cls)

    def _create(self, plugin_id: str, engine_cls: type):
        from app.plugins.base import EngineContext, PluginEngine

        if not (isinstance(engine_cls, type) and issubclass(engine_cls, PluginEngine)):
            raise TypeError(f"Plugin {plugin_id!r}: ENGINE must be a PluginEngine subclass")
        engine = engine_cls(EngineContext(self._session, plugin_id))
        if not engine._engine_initialized():
            raise TypeError(f"{engine_cls.__name__}.__init__ must call super().__init__(ctx)")
        self._engines[plugin_id] = engine
        return engine

    def unload(self, plugin_id: str) -> bool:
        """Discard the engine of ``plugin_id`` (its state is lost); False if there was none.
        The plugin manager calls this whenever a plugin's code is unloaded."""
        engine = self._engines.pop(plugin_id, None)
        if engine is None:
            return False
        try:
            engine._unload()
        except Exception as exc:
            self._report(plugin_id, "on_unload", exc)
        return True

    def unload_all(self) -> None:
        for plugin_id in list(self._engines):
            self.unload(plugin_id)

    # ---- notifications (called by the session) ---------------------------------------------
    def _call_hook(self, plugin_id: str, engine, hook: str, kinds: frozenset) -> None:
        session = self._session
        previous, session._origin = session._origin, engine  # its changes in there are its own
        try:
            getattr(engine, hook)(kinds)
        except Exception as exc:
            self._report(plugin_id, hook, exc)
        finally:
            session._origin = previous

    def _call_listener(self, plugin_id: str, listener, kinds: frozenset) -> None:
        try:
            listener(kinds)
        except Exception as exc:
            self._report(plugin_id, "an engine listener", exc)

    def _session_changing(self, kinds: frozenset, origin) -> None:
        for plugin_id, engine in list(self._engines.items()):
            if engine is not origin:
                self._call_hook(plugin_id, engine, "on_session_changing", kinds)

    def _session_changed(self, pending: dict) -> None:
        for plugin_id, engine in list(self._engines.items()):
            if self._engines.get(plugin_id) is not engine:
                continue  # unloaded by an earlier hook
            own = id(engine)
            kinds = frozenset(kind for kind, origins in pending.items() if origins - {own})
            if kinds:
                self._call_hook(plugin_id, engine, "on_session_changed", kinds)

    def _has_pending(self) -> bool:
        return any(engine._has_pending() for engine in self._engines.values())

    def _discard_pending(self) -> None:
        for engine in self._engines.values():
            engine._take_pending()

    def _flush_engine_events(self) -> None:
        for plugin_id, engine in list(self._engines.items()):
            kinds = engine._take_pending()
            if kinds:
                for listener in engine._after_listeners():
                    self._call_listener(plugin_id, listener, kinds)

    # ---- messages ---------------------------------------------------------------------------
    def _status(self, message: str, timeout: int = 4000) -> None:
        if self._status_handler is not None:
            self._status_handler(message, timeout)
        else:
            logger.info(message)

    def _warn(self, plugin_id: str, message: str) -> None:
        if self._warning_handler is not None:
            self._warning_handler(plugin_id, message)
        else:
            logger.warning("%s: %s", plugin_id, message)

    def _report(self, plugin_id: str, where: str, exc: BaseException) -> None:
        logger.error("Plugin %s failed in %s", plugin_id, where, exc_info=exc)
        try:
            self._status(f"Plugin {plugin_id} failed in {where}: {exc}", 8000)
        except Exception:
            pass
