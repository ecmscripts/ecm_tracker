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

Project state: an engine's :meth:`~app.plugins.base.PluginEngine.project_state` is saved with
the analysis (the project file's ``plugins`` entry, also in the workspace's parked copies) and
given back to :meth:`~app.plugins.base.PluginEngine.restore_project_state` when that analysis is
opened again: after the engines reacted to the new sequence, or when an engine is created later.
The registry compares each engine's project state after its events and reports a change to the
session, so the analysis gets unsaved changes like after a parameter change.
"""
from __future__ import annotations

import copy
import json
import logging
from typing import Callable, Dict, List

from app.scripting.session import SessionError

logger = logging.getLogger(__name__)

_FAILED = object()  # an engine's project state could not be read (reported)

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
        # plugin id -> JSON text of the engine's project state as the active analysis has it
        # (restored, or reported to the session); a difference is an unsaved change.
        self._known: Dict[str, object] = {}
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
        self._known.pop(plugin_id, None)
        session = self._session
        # The active analysis's saved state for this plugin. Right after new content was
        # installed, the coming notification restores it instead (after the SEQUENCE reset).
        state = None if session._plugins_reinstalled else session._plugin_states.pop(plugin_id, None)
        if state is not None:
            self._restore(plugin_id, engine, state)
        self._known[plugin_id] = self._state_text(plugin_id, engine)
        return engine

    def unload(self, plugin_id: str) -> bool:
        """Discard the engine of ``plugin_id``; False if there was none. Its project state is
        kept for the active analysis (saved with it, restored if the plugin loads again); the
        rest is lost. The plugin manager calls this whenever a plugin's code is unloaded."""
        engine = self._engines.get(plugin_id)
        if engine is None:
            return False
        session = self._session
        if not session._plugins_reinstalled:  # else the state belongs to the replaced content
            try:
                state = self._json_state(engine)
            except Exception as exc:
                self._report(plugin_id, "project_state", exc)
            else:
                if state is not None:
                    session._plugin_states[plugin_id] = state
        del self._engines[plugin_id]
        self._known.pop(plugin_id, None)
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

    def _session_changed(self, pending: dict, restore: bool = False) -> None:
        """Run the engines' ``on_session_changed`` hooks; with ``restore`` (new content was
        installed) the engines then restore the states it brought."""
        for plugin_id, engine in list(self._engines.items()):
            if self._engines.get(plugin_id) is not engine:
                continue  # unloaded by an earlier hook
            own = id(engine)
            kinds = frozenset(kind for kind, origins in pending.items() if origins - {own})
            if kinds:
                self._call_hook(plugin_id, engine, "on_session_changed", kinds)
        if restore:
            states = self._session._plugin_states
            for plugin_id, engine in list(self._engines.items()):
                state = states.pop(plugin_id, None)
                if state is not None and self._engines.get(plugin_id) is engine:
                    self._restore(plugin_id, engine, state)
            self._rebase()  # the new content's saved states

    def _has_pending(self) -> bool:
        return any(engine._has_pending() for engine in self._engines.values())

    def _discard_pending(self) -> None:
        for engine in self._engines.values():
            engine._take_pending()

    def _flush_engine_events(self) -> None:
        for plugin_id, engine in list(self._engines.items()):
            if self._engines.get(plugin_id) is not engine:
                continue  # unloaded by a listener
            kinds = engine._take_pending()
            if kinds:
                self._check_project_state(plugin_id, engine)
                for listener in engine._after_listeners():
                    self._call_listener(plugin_id, listener, kinds)

    # ---- project state ----------------------------------------------------------------------
    @staticmethod
    def _json_state(engine):
        """A detached copy of ``engine.project_state()`` (None, or a JSON object). Raises if it
        is anything else."""
        state = engine.project_state()
        if state is None:
            return None
        if not isinstance(state, dict):
            raise TypeError(f"project_state() must return a dict or None, got {type(state).__name__}")
        return json.loads(json.dumps(state, allow_nan=False))

    def _project_states(self) -> dict:
        """Every engine's project state (engines without one are left out)."""
        out = {}
        for plugin_id, engine in self._engines.items():
            try:
                state = self._json_state(engine)
            except Exception as exc:
                raise SessionError(f"Plugin {plugin_id!r} could not provide its project state: "
                                   f"{exc}") from exc
            if state is not None:
                out[plugin_id] = state
        return out

    def _state_text(self, plugin_id: str, engine):
        """Canonical JSON text of the engine's project state (``_FAILED`` if it cannot be read)."""
        try:
            return json.dumps(engine.project_state(), sort_keys=True, allow_nan=False)
        except Exception as exc:
            self._report(plugin_id, "project_state", exc)
            return _FAILED

    def _restore(self, plugin_id: str, engine, state: dict) -> None:
        """Hand ``engine`` the analysis's saved state. If it cannot take it, the user is warned
        and the state is kept for saving until the engine has state of its own."""
        session = self._session
        previous, session._origin = session._origin, engine
        try:
            engine.restore_project_state(copy.deepcopy(state))
        except Exception as exc:
            session._plugin_states[plugin_id] = state
            # Refusing (ValueError/SessionError) is the documented answer; anything else is a bug.
            logger.warning("Plugin %s could not restore its project state: %s", plugin_id, exc,
                           exc_info=None if isinstance(exc, ValueError) else exc)
            self._warn(plugin_id, f"The settings saved for this plugin in the project could not "
                                  f"be restored:\n\n{exc}")
        finally:
            session._origin = previous

    def _rebase(self) -> None:
        """The engines' current project states are the analysis's saved ones."""
        for plugin_id, engine in self._engines.items():
            self._known[plugin_id] = self._state_text(plugin_id, engine)

    def _check_project_state(self, plugin_id: str, engine) -> None:
        """After the engine's events: a changed project state is an unsaved change."""
        text = self._state_text(plugin_id, engine)
        if plugin_id not in self._known:  # created and restoring right now
            self._known[plugin_id] = text
            return
        if text is _FAILED or text == self._known[plugin_id]:
            return
        self._known[plugin_id] = text
        self._session._plugin_states.pop(plugin_id, None)  # its own state replaces an unrestored one
        self._session._plugin_state_changed(engine)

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
