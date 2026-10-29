"""Checks for plugin scripting engines: ``session.plugin(id)``, recording, events, lifecycle.

Run with:  QT_QPA_PLATFORM=offscreen uv run python -m tests.test_plugin_engines
The registry/command checks use a synthetic plugin and are Qt-free; the manager checks build a
real MainWindow.
"""
import logging
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

import numpy as np

from app.plugins import Change, PluginEngine, SessionError, TrackerPlugin, command
from app.scripting import Recorder, Session
from tests.synthetic import make_sequence

_APP = None


class DemoEngine(PluginEngine):
    """A synthetic engine: a list of labels plus commands that touch the session."""

    LABELS = "labels"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.labels = []
        self.seen = []  # kinds delivered to on_session_changed
        self.unloaded = False

    @command
    def add_label(self, text, *, upper=False) -> int:
        with self._change(self.LABELS):
            self.labels.append(text.upper() if upper else text)
        return len(self.labels)

    @command(coalesce=True)
    def set_label(self, index, text) -> None:
        with self._change(self.LABELS):
            self.labels[index] = text

    @command(record=False)
    def tint(self, color) -> None:
        self._notify("tint")

    @command
    def fail(self) -> None:
        with self._change(self.LABELS):
            self.labels.append("partial")
        raise ValueError("boom")

    @command
    def roi_and_label(self) -> None:
        """Changes the session itself: its own change must not come back to on_session_changed."""
        self.ctx.session.set_roi_rectangle(10, 10, 100, 80)
        self.add_label("roi")

    @command
    def with_object(self, value) -> None:
        pass

    def on_session_changed(self, kinds):
        self.seen.append(kinds)
        if Change.SEQUENCE in kinds and self.labels:
            with self._change(self.LABELS):
                self.labels.clear()

    def on_unload(self):
        self.unloaded = True


class OtherEngine(PluginEngine):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.seen = []

    def on_session_changed(self, kinds):
        self.seen.append(kinds)


class DemoPlugin(TrackerPlugin):
    API_VERSION = 2
    NAME = "Demo"
    ENGINE = DemoEngine


class OtherPlugin(TrackerPlugin):
    API_VERSION = 2
    NAME = "Other"
    ENGINE = OtherEngine


class WindowOnlyPlugin(TrackerPlugin):
    NAME = "Window only"


PLUGINS = {"demo": DemoPlugin, "other": OtherPlugin, "window_only": WindowOnlyPlugin}


def _session(with_sequence=True) -> Session:
    session = Session()

    def resolve(plugin_id):
        try:
            return PLUGINS[plugin_id]
        except KeyError:
            raise SessionError(f"No plugin {plugin_id!r}") from None

    session.plugins.set_source(resolve, lambda: list(PLUGINS))
    if with_sequence:
        folder = tempfile.mkdtemp(prefix="engine_seq_")
        make_sequence(folder, n_frames=4)
        session.open_directory(folder)
    return session


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"{fn} did not raise {exc_type.__name__}")


# ---------------------------------------------------------------------- registry
def test_registry_lookup():
    session = _session(with_sequence=False)
    demo = session.plugin("demo")
    assert session.plugin("demo") is demo is session.plugins.demo is session.plugins["demo"]
    assert session.plugins.ids() == ["demo", "other"]  # only plugins with an engine
    assert "demo" in session.plugins and "window_only" not in session.plugins
    assert "demo" in dir(session.plugins)
    assert repr(session.plugins) == "<Plugins: demo, other>"
    assert repr(demo) == "<DemoEngine: session.plugin('demo')>"
    assert "no scripting engine" in str(_raises(SessionError, session.plugin, "window_only"))
    _raises(SessionError, session.plugin, "missing")
    _raises(AttributeError, getattr, session.plugins, "missing")
    _raises(TypeError, session.plugin, 3)
    assert session.plugins.loaded() == ["demo"]
    assert "demo (engines in use)" in session.summary()


def test_engine_must_call_base_init():
    class Broken(PluginEngine):
        def __init__(self, ctx):
            self.ctx = ctx

    session = _session(with_sequence=False)
    _raises(TypeError, session.plugins._attach, "broken", Broken)
    assert session.plugins.loaded() == []


# ---------------------------------------------------------------------- recording
def test_engine_commands_are_recorded_like_session_commands():
    session = _session()
    demo = session.plugin("demo")
    recorder = session.start_recording(Recorder())
    demo.add_label("a")
    demo.add_label("b", upper=True)
    demo.add_label("c", upper=False)  # a keyword equal to its default is left out
    demo.set_label(0, "x")
    demo.set_label(0, "y")  # coalesces with the previous call
    demo.tint("red")  # record=False
    _raises(ValueError, demo.fail)  # a failed command is not recorded
    demo.roi_and_label()  # nested session + engine commands are part of this one
    demo.with_object(object())
    target = "session.plugin('demo')"
    assert recorder.entries[:5] == [
        f"{target}.add_label('a')",
        f"{target}.add_label('b', upper=True)",
        f"{target}.add_label('c')",
        f"{target}.set_label(0, 'y')",
        f"{target}.roi_and_label()",
    ], recorder.entries
    # An argument that is not a Python literal is flagged, never written as broken code.
    assert len(recorder.entries) == 6
    assert recorder.entries[5].startswith(f"# Not replayable (an argument is a object): {target}.with_object(")
    assert "from ecm_tracker import get_session\n" in recorder.script()  # no GUI-only `app` needed
    # Replaying the recorded commands on a fresh session reproduces the engine state.
    replay = _session()
    namespace = {"session": replay}
    exec("\n".join(e for e in recorder.entries if not e.startswith("#")), namespace)
    assert replay.plugin("demo").labels == ["y", "B", "c", "roi"]
    assert replay.roi_corners == session.roi_corners


def test_mask_changes_outside_commands_are_still_recorded():
    """Only a running *command* makes a call nested; an engine's bare change block does not, so
    a keep-mask applied there is still a top-level action the macro must contain."""
    from app.plugins.testing import synthetic_session

    session = synthetic_session(n_frames=4)
    session.plugins.set_source(lambda pid: PLUGINS[pid], lambda: list(PLUGINS))
    demo = session.plugin("demo")
    recorder = session.start_recording(Recorder())
    with demo._change(demo.LABELS):
        session.apply_keep_mask(np.arange(session.n_points) != 0)
    assert recorder.entries == ["session.remove_points([0])"]


def test_ransac_parameters_are_validated_identically():
    from app.plugins.analysis import ransac_parameters

    assert ransac_parameters(reproj=0) == dict(sample_size=6, reproj=0.0, max_iters=2000, confidence=0.99)
    for bad in (dict(sample_size=2), dict(sample_size=3.0), dict(reproj=-1), dict(reproj=float("nan")),
                dict(max_iters=0), dict(confidence=1.0), dict(confidence=True)):
        _raises(ValueError, ransac_parameters, **bad)


def test_engine_events_are_batched_and_listener_errors_isolated(caplog=None):
    session = _session()
    demo = session.plugin("demo")
    events = []
    demo.add_listener(events.append)

    def broken(_kinds):
        raise RuntimeError("window bug")

    remove_broken = demo.add_listener(broken)
    logging.disable(logging.CRITICAL)
    try:
        demo.roi_and_label()  # the broken listener must not fail the command
    finally:
        logging.disable(logging.NOTSET)
        remove_broken()
    assert events == [frozenset({demo.LABELS})] and demo.labels == ["roi"]
    demo.tint("blue")
    assert events[-1] == frozenset({"tint"})


# ---------------------------------------------------------------------- host changes
def test_engines_hear_only_changes_made_by_others():
    session = _session()
    demo, other = session.plugin("demo"), session.plugin("other")
    order = []
    session.add_listener(lambda kinds: order.append(("listener", kinds)))
    demo.seen.clear()
    other.seen.clear()

    demo.roi_and_label()  # the ROI change is demo's own
    assert demo.seen == []
    assert other.seen == [frozenset({Change.ROI})]

    session.set_roi_rectangle(20, 20, 120, 90)  # the user's change reaches every engine
    assert demo.seen == [frozenset({Change.ROI})] and other.seen[-1] == frozenset({Change.ROI})
    # Engines react before the session's listeners (the GUI) are notified.
    other.seen.clear()
    order.clear()
    session.add_listener(lambda kinds: order.append(("seen-by-other", len(other.seen))))
    session.clear_roi()
    assert ("seen-by-other", 1) in order


def test_hook_failures_are_isolated_and_engine_changes_in_hooks_are_delivered():
    session = _session()
    demo = session.plugin("demo")
    demo.add_label("keep?")
    events = []
    demo.add_listener(events.append)

    folder = tempfile.mkdtemp(prefix="engine_seq2_")
    make_sequence(folder, n_frames=3)
    session.open_directory(folder)  # demo clears its labels in its hook
    assert demo.labels == [] and events == [frozenset({demo.LABELS})]

    def explode(kinds):
        raise RuntimeError("hook bug")

    demo.on_session_changed = explode
    logging.disable(logging.CRITICAL)
    try:
        session.set_roi_rectangle(10, 10, 60, 60)  # a broken plugin never breaks a core command
    finally:
        logging.disable(logging.NOTSET)
    assert session.roi_corners


def test_runaway_notifications_are_stopped():
    session = _session()
    demo = session.plugin("demo")

    def feedback(_kinds):
        demo._notify("again")  # an engine that keeps announcing changes to itself

    remove = demo.add_listener(feedback)
    _raises(RuntimeError, demo.add_label, "x")
    remove()
    assert not session.plugins._has_pending()  # nothing left over to spin on the next command
    assert demo.add_label("y") == 2


def test_api_reference_lists_plugin_commands():
    from app.scripting.reference import api_reference

    text = api_reference(_session(with_sequence=False))
    assert "session.plugin('demo').add_label(text, *, upper=False) -> int" in text
    assert "session.plugin('demo').tint(color) -> None\n    (Not recorded in macros.)" in text
    assert "# ---- Plugin: Demo — session.plugin('demo')" in text
    assert "session.plugin('other')" in text and "window_only" not in text


# ---------------------------------------------------------------------- lifecycle
def test_unload_discards_state_and_stale_references_fail():
    session = _session()
    demo = session.plugin("demo")
    demo.add_label("x")
    assert session.plugins.unload("demo") and demo.unloaded
    assert not session.plugins.unload("demo")
    exc = _raises(SessionError, demo.add_label, "y")
    assert "unloaded" in str(exc)
    fresh = session.plugin("demo")
    assert fresh is not demo and fresh.labels == []

    class NewDemoEngine(DemoEngine):  # the plugin's code was reloaded
        pass

    newer = session.plugins._attach("demo", NewDemoEngine)
    assert newer is not fresh and fresh.unloaded and type(newer) is NewDemoEngine


# ---------------------------------------------------------------------- conformance
def test_conformance_finds_qt_imported_with_the_package():
    from pathlib import Path

    from app.plugins.conformance import qt_import_chain

    root = Path(tempfile.mkdtemp(prefix="qt_chain_"))
    (root / "__init__.py").write_text("from .engine import Engine\n\ndef launch():\n    from .window import W\n")
    (root / "engine.py").write_text("import numpy\nfrom app.plugins import PluginEngine, command\n")
    (root / "window.py").write_text("from PySide6.QtWidgets import QWidget\n")
    assert qt_import_chain(root) is None  # the window is imported lazily: fine

    (root / "engine.py").write_text("from . import helpers\n")
    (root / "helpers.py").write_text("try:\n    from app.plugins import PluginContext\nexcept ImportError:\n    pass\n")
    assert qt_import_chain(root) == "__init__.py -> engine.py -> helpers.py: app.plugins.PluginContext"

    (root / "helpers.py").write_text("import PySide6.QtCore\n")
    assert qt_import_chain(root).endswith("helpers.py: PySide6.QtCore")

    # Type-only imports never run; absolute imports of the plugin's own modules are followed.
    (root / "helpers.py").write_text("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                                     "    from PySide6.QtWidgets import QWidget\n")
    assert qt_import_chain(root) is None
    (root / "engine.py").write_text(f"from plugins.{root.name}.window import W\n")
    assert qt_import_chain(root) == "__init__.py -> engine.py -> window.py: PySide6.QtWidgets"
    (root / "engine.py").write_text(f"from plugins.{root.name} import window\n")
    assert qt_import_chain(root) == "__init__.py -> engine.py -> window.py: PySide6.QtWidgets"
    for plugin in ("affine_zones", "mts_uniaxial", "pressure_strain", "_sdk/example"):
        assert qt_import_chain(Path(__file__).resolve().parents[1] / "plugins" / plugin) is None, plugin


# ---------------------------------------------------------------------- GUI manager
def _window():
    global _APP
    from PySide6.QtWidgets import QApplication

    _APP = QApplication.instance() or QApplication([])
    from app.gui.main_window import MainWindow

    window = MainWindow()
    window.show()
    return window


def test_manager_owns_engine_lifecycle_and_locks_plugin_windows():
    w = _window()
    manager = w.plugin_manager
    engine = w.session.plugin("affine_zones")
    assert set(w.session.plugins.ids()) >= {"affine_zones", "mts_uniaxial", "pressure_strain"}

    manager.launch("affine_zones")
    record = manager._records["affine_zones"]
    assert record.instance.engine is engine  # window and scripts share one engine
    record.window.close()
    manager.launch("affine_zones")  # closing/reopening the window keeps the engine
    assert w.session.plugin("affine_zones") is engine

    w.set_scripts_running(True)
    assert not record.window.isEnabled()
    manager.launch("pressure_strain")  # e.g. app.launch_plugin(...) inside the running script
    assert not manager._records["pressure_strain"].window.isEnabled()
    w.set_scripts_running(False)
    assert record.window.isEnabled() and manager._records["pressure_strain"].window.isEnabled()

    manager.set_enabled("affine_zones", False)  # code unloaded: engine discarded, scripts refused
    assert "affine_zones" not in w.session.plugins.loaded()
    assert "disabled" in str(_raises(SessionError, w.session.plugin, "affine_zones"))
    manager.set_enabled("affine_zones", True)
    assert w.session.plugin("affine_zones") is not engine

    pressure = w.session.plugin("pressure_strain")
    manager.reload()
    assert w.session.plugins.loaded() == [] and pressure.ctx._disposed
    w.close()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
