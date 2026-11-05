# Writing ECM Tracker plugins

Start with [PLUGIN_CONTRACT.md](PLUGIN_CONTRACT.md). It defines the complete supported
workflow: the scriptable engine, data shapes and validity, frame/point identity, mutations,
events, Qt ownership, math conventions, installation, and tests.

This folder is the app's one plugin folder: every subfolder with an `__init__.py` is a plugin
(folders starting with `_` or `.` are not). Copy [_sdk/example](_sdk/example/__init__.py) here
under a new name (**Plugins → Open Plugins Folder**), then **Reload Plugins**.
The example uses only the public SDK; you do not need to read the host source.

Every plugin has two halves: a Qt-free **engine** (`engine.py`) holding its state and its
actions as `@command` methods, and a **window** (`window.py`) that is only a view over it. That
is what makes a plugin scriptable — `session.plugin("<folder name>")` in the Python console,
the Script Editor and headless runs (`tracker --run`) — and makes every click land in a
recorded macro as `session.plugin('<folder name>').<command>(...)`.

**Plugins → Manage Plugins…** lists every plugin: check/uncheck to enable or disable it
(disabled plugins are not loaded and have no side-pane button), **Install from Zip…** to add
one, **Remove…** to move one to the trash. To share a plugin, zip its folder.

[Offline API reference](plugin-api.html) is generated from the same contract and Python
signatures/docstrings. [API_REFERENCE.txt](_sdk/API_REFERENCE.txt) is the plain-text version.
Exact host dependency versions are pinned in the app's `uv.lock` (summarized in
[_sdk/host_dependencies.json](_sdk/host_dependencies.json)).

From the app folder:

    uv run tracker --check-plugin plugins/_sdk/example --report plugin-check.json
    uv run python -m unittest discover -s plugins/_sdk/example -p test_*.py

The smoke test executes trusted plugin code; it is not a sandbox or a physics validator.
Use only PySide6 and the app's dependencies. To use another package, add it to the app with
`uv add <package>` so `uv sync` installs it on every machine.

Updating the app replaces the files of the plugins it includes and leaves every other
plugin folder alone; to customize an included plugin, copy it under a new folder name.
