"""Explicit, trusted-code plugin smoke test: ``uv run tracker --check-plugin DIR``."""
from __future__ import annotations
import ast
import importlib.util
import inspect
import json
import sys
import uuid
from pathlib import Path
from PySide6.QtWidgets import QApplication
from app.gui.main_window import MainWindow
from app.plugins.api import SUPPORTED_API_VERSIONS, Change, PluginContext, PluginEngine
from app.plugins import loader
from app.plugins.manager import PluginManager, PluginRecord
from app.scripting.session import is_command

#: Host modules a plugin may import; everything else under ``app.`` is private.
SUPPORTED_HOST_MODULES = ("app.plugins", "app.plugins.api", "app.plugins.base",
                          "app.plugins.analysis", "app.plugins.testing")
#: Imports that pull Qt (or a Qt backend) into the importing process.
_QT_MODULES = ("PySide6", "PyQt5", "PyQt6", "shiboken6", "matplotlib.backends.backend_qt",
               "matplotlib.backends.backend_qtagg", "app.plugins.api")
_QT_NAMES = {"PluginContext", "CanvasInteraction", "PluginSignals"}  # lazily resolved from app.plugins.api
_ALL_CHANGES = frozenset(v for k, v in vars(Change).items() if k.isupper())


def _is_type_checking(test) -> bool:
    """``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:`` (never true at run time)."""
    return ((isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
            or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"))


def _module_level_imports(tree):
    """Import statements executed when the module is imported (not inside functions/classes,
    not under ``if TYPE_CHECKING:``)."""
    pending = list(tree.body)
    while pending:
        node = pending.pop(0)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            pending.extend(node.orelse)
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                for child in getattr(node, field, []):
                    pending.extend(child.body if isinstance(child, ast.ExceptHandler) else [child])


def _package_files(package: Path, base: Path, parts, names) -> list:
    """The plugin's own files run by importing ``parts`` relative to ``base`` (and, for
    ``from ... import name``, a submodule ``name`` of it)."""
    candidates = [base.joinpath(*parts)] if parts else []
    candidates += [base.joinpath(*parts, name) for name in names]
    return [path for candidate in candidates
            for path in (candidate.with_suffix(".py"), candidate / "__init__.py")
            if path.is_file() and path.resolve().is_relative_to(package)]


def _own_files(package: Path, module_file: Path, node) -> list:
    """Plugin files an import of the plugin's own modules executes: relative imports
    (``from .x import y``, ``from . import x``) and absolute ones (``plugins.<folder>.x``)."""
    if isinstance(node, ast.ImportFrom) and node.level:
        base = module_file.parent
        for _ in range(node.level - 1):
            base = base.parent
        parts = node.module.split(".") if node.module else []
        return _package_files(package, base, parts, [alias.name for alias in node.names])
    prefix = ["plugins", package.name]
    modules = ([(node.module or "", [a.name for a in node.names])] if isinstance(node, ast.ImportFrom)
               else [(a.name, []) for a in node.names])
    files = []
    for module, names in modules:
        parts = module.split(".")
        if parts[:2] == prefix:
            files += _package_files(package, package, parts[2:], names) or (
                [package / "__init__.py"] if len(parts) == 2 else [])
    return files


def qt_import_chain(package) -> str | None:
    """How importing the plugin package imports Qt (``"__init__.py -> zones.py: PySide6"``), or
    None when it is Qt-free. Follows module-level imports between the plugin's own files; imports
    inside functions (e.g. the window in ``launch()``) do not count."""
    package = Path(package).resolve()
    start = package / "__init__.py"
    seen, queue = {start}, [(start, start.name)]
    while queue:
        path, chain = queue.pop(0)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in _module_level_imports(tree):
            own = _own_files(package, path, node)
            for target in own:
                if target not in seen:
                    seen.add(target)
                    queue.append((target, f"{chain} -> {target.relative_to(package).as_posix()}"))
            if own or (isinstance(node, ast.ImportFrom) and node.level):
                continue
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            for module in modules:
                if any(module == qt or module.startswith(qt + ".") for qt in _QT_MODULES):
                    return f"{chain}: {module}"
                if module == "app.plugins" and isinstance(node, ast.ImportFrom):
                    names = {alias.name for alias in node.names} & _QT_NAMES
                    if names:
                        return f"{chain}: app.plugins.{sorted(names)[0]}"
    return None


def engine_report(engine_cls) -> dict:
    """Commands and docstring problems of an engine class."""
    commands, undocumented = [], []
    for name, member in inspect.getmembers(engine_cls):
        if not name.startswith("_") and is_command(member):
            commands.append(name)
            if not (member.__doc__ or "").strip():
                undocumented.append(name)
    return {"engine": engine_cls.__name__, "commands": sorted(commands), "undocumented_commands": undocumented}


def check_plugin(path):
    """Run a trusted plugin through import, engine, empty-session launch, close, relaunch and unload.

    This executes arbitrary plugin code; it is NOT a sandbox or a scientific correctness test.
    Interactive/file-dependent operations need the author's own tests.
    """
    path = Path(path).resolve()
    if not (path / "__init__.py").is_file():
        raise ValueError("Expected a plugin folder containing __init__.py")
    for source in path.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                       else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            if any(m.startswith("app.") and m not in SUPPORTED_HOST_MODULES for m in modules):
                raise ValueError(f"Unsupported host import in {source.name}; use app.plugins")
    name = "_ecm_check_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py",
                                                 submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    app = QApplication.instance() or QApplication([])
    host = MainWindow()
    ctx = PluginContext(host, name)
    record = None
    report = {}
    try:
        spec.loader.exec_module(module)
        cls = loader.find_plugin_class(module)
        if cls is None:
            raise ValueError("Expose PLUGIN = YourPlugin")
        if type(cls.ORDER) is not int or not isinstance(cls.NAME, str) or not cls.NAME.strip():
            raise ValueError("NAME and ORDER metadata are invalid")
        if type(cls.API_VERSION) is not int or cls.API_VERSION not in SUPPORTED_API_VERSIONS or not isinstance(cls.DESCRIPTION, str):
            raise ValueError("Unsupported API_VERSION or DESCRIPTION")
        report = {"plugin": cls.NAME, "api_version": cls.API_VERSION, "engine": None}
        if cls.ENGINE is not None:
            report.update(_check_engine(path, name, cls.ENGINE))
        elif cls.API_VERSION >= 2:
            report["warnings"] = ["No ENGINE: the plugin's actions cannot be scripted or recorded."]
        record = PluginRecord(name, cls.NAME, cls=cls, context=ctx)
        record.instance = cls(ctx)
        if cls.ENGINE is not None and record.instance.engine is not host.session.plugin(name):
            raise ValueError("The plugin's engine is not the session's engine for this plugin")
        for _ in range(2):
            record.window = record.instance.launch()
            app.processEvents()
            host.signals.sequence_changed.emit()
            host.signals.result_changed.emit()
            host.signals.mask_changed.emit()
            host.signals.range_changed.emit()
            host.signals.seeds_changed.emit()
            host.signals.frame_changed.emit(0)
            if record.window is not None:
                record.window.close()
            app.processEvents()
        report["smoke_test"] = "passed"
        return report
    finally:
        if record is not None:
            PluginManager._unload(record)
        host.session.plugins.unload(name)
        ctx.dispose()
        host.close()
        host.deleteLater()
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]


def _check_engine(path: Path, name: str, engine_cls) -> dict:
    """The engine contract: a Qt-free PluginEngine that survives host changes on an empty,
    headless session."""
    if not (inspect.isclass(engine_cls) and issubclass(engine_cls, PluginEngine)):
        raise ValueError("ENGINE must be a PluginEngine subclass")
    chain = qt_import_chain(path)
    if chain is not None:
        raise ValueError(f"Importing the plugin imports Qt ({chain}). Keep the package and its engine "
                         "Qt-free and import the window inside launch(), so scripts run headless.")
    report = engine_report(engine_cls)
    warnings = []
    if not report["commands"]:
        warnings.append("The engine has no @command: nothing the plugin does can be scripted or recorded.")
    if report["undocumented_commands"]:
        warnings.append("Commands without a docstring (shown in the API reference): "
                        + ", ".join(report["undocumented_commands"]))
    from app.scripting import Session

    headless = Session()
    engine = headless.plugins._attach(name, engine_cls)
    try:
        engine.on_session_changing(_ALL_CHANGES)
        engine.on_session_changed(_ALL_CHANGES)
        try:
            headless.plugins._json_state(engine)
        except Exception as exc:
            raise ValueError(f"project_state() must return a JSON object or None: {exc}") from exc
    finally:
        headless.plugins.unload(name)
    if warnings:
        report["warnings"] = warnings
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin_dir")
    parser.add_argument("--report", help="Optional JSON report file")
    args = parser.parse_args(argv)
    try:
        report = check_plugin(args.plugin_dir)
        code = 0
    except Exception as exc:
        report = {"error": str(exc)}
        code = 1
    if args.report:
        from app.core.atomic_io import atomic_open
        with atomic_open(args.report) as handle:
            json.dump(report, handle, indent=2)
    if sys.stdout is not None:
        print(json.dumps(report))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
