"""Plugin state saved with projects: ``PluginEngine.project_state`` / ``restore_project_state``.

Run with:  uv run python -m tests.test_plugin_project_state
Qt-free: synthetic engines on headless sessions.
"""
import math
import os
import shutil
import tempfile

os.environ.setdefault("TRACKER_CONFIG_DIR", tempfile.mkdtemp(prefix="cfg_"))

from app.core import project_io
from app.plugins import Change, PluginEngine, SessionError, TrackerPlugin, command
from app.scripting import Session
from tests.synthetic import make_sequence


class NotesEngine(PluginEngine):
    """A list of notes that belongs to the analysis (saved with its project)."""

    NOTES = "notes"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.notes = []

    @command
    def add(self, text) -> None:
        with self._change(self.NOTES):
            self.notes.append(text)

    @command
    def clear(self) -> None:
        with self._change(self.NOTES):
            self.notes = []

    def project_state(self):
        return {"version": 1, "notes": list(self.notes)} if self.notes else None

    def restore_project_state(self, state):
        if state.get("version") != 1:
            raise ValueError("unknown notes format")
        with self._change(self.NOTES):
            self.notes = list(state["notes"])

    def on_session_changed(self, kinds):
        if Change.SEQUENCE in kinds and self.notes:
            with self._change(self.NOTES):
                self.notes = []


class StubbornEngine(NotesEngine):
    """Cannot take its saved state back."""

    def restore_project_state(self, state):
        raise ValueError("the data moved")


class NanEngine(NotesEngine):
    def project_state(self):
        return {"value": math.nan} if self.notes else None


def _plugin(engine):
    return type(engine.__name__ + "Plugin", (TrackerPlugin,), {"API_VERSION": 2, "ENGINE": engine})


PLUGINS = {"notes": _plugin(NotesEngine)}


def _session(plugins=None, folder=None) -> Session:
    plugins = PLUGINS if plugins is None else plugins
    session = Session()

    def resolve(plugin_id):
        try:
            return plugins[plugin_id]
        except KeyError:
            raise SessionError(f"No plugin {plugin_id!r}") from None

    session.plugins.set_source(resolve, lambda: list(plugins))
    if folder is not None:
        session.open_directory(folder)
    return session


def _folder(n_frames=4) -> str:
    folder = tempfile.mkdtemp(prefix="plugin_state_")
    make_sequence(folder, n_frames=n_frames)
    return folder


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"{fn} did not raise {exc_type.__name__}")


def test_project_saves_and_restores_engine_state():
    folder = _folder()
    session = _session(folder=folder)
    notes = session.plugin("notes")
    notes.add("first")
    path = session.save_project(os.path.join(folder, "p.ecmproj"))
    assert project_io.read_manifest(path)["plugins"] == {"notes": {"version": 1, "notes": ["first"]}}
    assert not session.has_unsaved_changes
    notes.add("second")
    assert session.has_unsaved_changes  # a plugin change is a change of the analysis
    session.save_project(path)
    assert project_io.read_manifest(path)["plugins"]["notes"]["notes"] == ["first", "second"]

    # A session whose engine exists already restores it after the engine's SEQUENCE reset.
    other = _session()
    engine = other.plugin("notes")
    events = []
    engine.add_listener(events.append)
    other.open_project(path)
    assert engine.notes == ["first", "second"] and events == [frozenset({NotesEngine.NOTES})]
    assert not other.has_unsaved_changes  # restoring is not a change

    # An engine created after the project was opened takes it then.
    third = _session()
    third.open_project(path)
    assert third.plugin("notes").notes == ["first", "second"] and not third.has_unsaved_changes

    # A project without state for the plugin leaves the reset engine empty and the project clean.
    engine.clear()
    bare = os.path.join(folder, "bare.ecmproj")
    other.save_project(bare)
    assert "plugins" not in project_io.read_manifest(bare)
    other.open_project(path)
    other.open_project(bare)
    assert engine.notes == [] and not other.has_unsaved_changes


def test_states_without_an_engine_pass_through():
    """Plugins not loaded in this session (never used, disabled, removed) keep their saved state."""
    folder = _folder()
    session = _session(folder=folder)
    session.plugin("notes").add("kept")
    path = session.save_project(os.path.join(folder, "p.ecmproj"))

    headless = Session()  # no plugin is ever loaded
    headless.open_project(path)
    headless.set_frame_range(0, 2)  # an unrelated change, then saved elsewhere
    copy = headless.save_project(os.path.join(folder, "copy.ecmproj"))
    assert project_io.read_manifest(copy)["plugins"] == {"notes": {"version": 1, "notes": ["kept"]}}

    # Unloading an engine (plugin reload / disable) keeps its state for the analysis too.
    session.plugins.unload("notes")
    assert "notes" not in session.plugins.loaded()
    assert session.plugin("notes").notes == ["kept"]


def test_each_analysis_of_the_workspace_keeps_its_own_state():
    a, b = _folder(), _folder(n_frames=3)
    session = _session()
    notes = session.plugin("notes")
    session.open_analysis(a)
    notes.add("in a")
    project_a = session.save_project(os.path.join(a, "a.ecmproj"))
    notes.add("unsaved in a")  # parked in a scratch copy: the saved file no longer is the state
    session.open_analysis(b)
    assert notes.notes == []
    notes.add("in b")
    session.switch_analysis(project_a)
    assert notes.notes == ["in a", "unsaved in a"] and session.has_unsaved_changes
    session.switch_analysis(b)
    assert notes.notes == ["in b"]
    session.switch_analysis(project_a)
    notes.clear()
    session.close_analysis()  # discards a's unsaved changes; b becomes active again
    assert notes.notes == ["in b"]
    session.open_analysis(project_a)
    assert notes.notes == ["in a"] and not session.has_unsaved_changes


def test_a_state_that_cannot_be_restored_is_warned_about_and_kept():
    folder = _folder()
    session = _session(folder=folder)
    session.plugin("notes").add("precious")
    path = session.save_project(os.path.join(folder, "p.ecmproj"))

    stubborn = _session({"notes": _plugin(StubbornEngine)})
    warnings = []
    stubborn.plugins.set_handlers(warning=lambda plugin_id, message: warnings.append((plugin_id, message)))
    engine = stubborn.plugin("notes")
    stubborn.open_project(path)
    assert engine.notes == [] and warnings and warnings[0][0] == "notes"
    assert "the data moved" in warnings[0][1]
    kept = stubborn.save_project(os.path.join(folder, "kept.ecmproj"))
    assert project_io.read_manifest(kept)["plugins"]["notes"]["notes"] == ["precious"]
    engine.add("new")  # its own state replaces the one it could not take
    engine.clear()
    assert "plugins" not in project_io.read_manifest(stubborn.save_project(kept))


def test_a_state_that_is_not_json_fails_the_save():
    folder = _folder()
    session = _session({"notes": _plugin(NanEngine)}, folder=folder)
    session.plugin("notes").add("x")
    path = os.path.join(folder, "p.ecmproj")
    message = str(_raises(SessionError, session.save_project, path))
    assert "'notes'" in message and not os.path.exists(path)


def test_moved_projects_and_invalid_entries():
    folder = _folder()
    session = _session(folder=folder)
    session.plugin("notes").add("travels")
    path = session.save_project(os.path.join(folder, "p.ecmproj"))
    moved = tempfile.mkdtemp(prefix="moved_")
    shutil.copytree(folder, os.path.join(moved, "data"))
    other = _session()
    other.open_project(os.path.join(moved, "data", "p.ecmproj"))
    assert other.plugin("notes").notes == ["travels"]

    manifest = project_io.read_manifest(path)
    for bad in ([], {"notes": []}, {"": {}}):
        _raises(ValueError, project_io._check_manifest, dict(manifest, plugins=bad))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} checks passed.")
