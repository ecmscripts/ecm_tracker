"""Plain-text reference of the scripting API, generated from the live docstrings."""
import inspect
from typing import List

from app.scripting.session import Session, is_command

SECTIONS = [
    ("Loading images", ["open_directory", "open_files", "load_sequence", "open_image_pair",
                        "set_pair_alignment", "open_pair_setup", "save_pair_setup", "adopt_sequence",
                        "validate_sequence"]),
    ("Frames", ["set_frame_range", "set_current_frame"]),
    ("Region of interest", ["set_roi", "set_roi_rectangle", "set_roi_circle", "clear_roi"]),
    ("Parameters", ["set_corner_params", "set_grid_params", "set_tracking_method",
                    "set_tracking_params", "set_lk_params", "set_tracking_workers",
                    "set_display_params"]),
    ("Intensity normalization", ["set_normalization", "clear_normalization", "normalization_lut"]),
    ("Seed points", ["detect_corners", "detect_grid", "set_seeds", "add_seed", "add_seeds",
                     "remove_seeds", "clear_seeds"]),
    ("Tracking", ["track", "clear_tracking", "probe_points", "preview_track"]),
    ("Cleanup", ["cleanup", "cleanup_mask", "remove_points", "apply_keep_mask", "undo_cleanup",
                 "metrics"]),
    ("Results", ["coords", "valid", "recovered", "point_ids", "frame_indices", "exportable_mask",
                 "strain"]),
    ("Projects", ["save_project", "open_project", "save_project_copy"]),
    ("Several analyses (the workspace)", [
        "add_analyses", "open_analysis", "switch_analysis", "close_analysis", "save_analysis",
        "set_analysis_flag", "rename_analysis", "rename_analyses", "check_rename",
        "save_all_projects", "find_analysis", "default_project_path",
        "recover_analyses", "checkpoint"]),
    ("Meta projects (saved lists of analyses)", [
        "save_meta_project", "open_meta_project", "meta_project_closes"]),
    ("Export / save", ["export_npy", "export_csv", "export_strain", "save_trackers", "load_trackers"]),
    ("Plugins", ["plugin"]),
    ("Recording", ["start_recording", "stop_recording", "suspend_recording", "record_command"]),
    ("Events", ["add_listener"]),
]


def _doc(obj) -> str:
    return inspect.cleandoc(obj.__doc__ or "").strip()


def _signature(member) -> str:
    return str(inspect.signature(member)).replace("(self, ", "(").replace("(self)", "()")


def _engine_members(engine_cls):
    """``(name, member)`` of an engine class's public API in definition order (the
    :class:`~app.plugins.base.PluginEngine` base's plumbing excluded)."""
    from app.plugins.base import PluginEngine

    base_names = set(dir(PluginEngine))
    seen, members = set(), []
    for klass in reversed([k for k in engine_cls.__mro__ if issubclass(k, PluginEngine) and k is not PluginEngine]):
        for name, member in vars(klass).items():
            if name.startswith("_") or name in base_names or name in seen or inspect.isclass(member):
                continue
            if not (callable(member) or isinstance(member, property)):
                continue
            seen.add(name)
            members.append((name, getattr(engine_cls, name)))
    return members


def plugin_reference(session) -> List[str]:
    """Reference lines for the scripting engines of ``session``'s plugins."""
    out = []
    try:
        plugin_ids = session.plugins.ids()
    except Exception as exc:  # the reference must render even if plugin discovery fails
        return [f"# (plugins unavailable: {exc})", ""]
    for plugin_id in plugin_ids:
        try:
            plugin_cls = session.plugins.plugin_class(plugin_id)
            engine_cls = plugin_cls.ENGINE
        except Exception:
            continue
        target = f"session.plugin({plugin_id!r})"
        title = f"{plugin_cls.NAME} — {target}"
        out.append(f"# ---- Plugin: {title} " + "-" * max(4, 66 - len(title)))
        out.extend(f"# {line}" if line else "#" for line in _doc(engine_cls).splitlines())
        out.append("")
        members = _engine_members(engine_cls)
        for name, member in members:
            if is_command(member):
                out.append(f"{target}.{name}{_signature(member)}")
                out.extend(f"    {line}" if line else "" for line in _doc(member).splitlines())
                if not getattr(member, "__ecm_recorded__", True):
                    out.append("    (Not recorded in macros.)")
                out.append("")
        reads = [(n, m) for n, m in members if not is_command(m)]
        if reads:
            out.append(f"# reads (not recorded) — {target}.<name>")
            for name, member in reads:
                first = _doc(member).split("\n")[0]
                call = name if isinstance(member, property) else f"{name}{_signature(member)}"
                out.append(f"{target}.{call}" + (f"  # {first}" if first else ""))
            out.append("")
    return out


def api_reference(session=None) -> str:
    """Every documented Session command and property, grouped by workflow step, then the
    commands of every scriptable plugin (those of ``session``, a headless session by default)."""
    out = [
        '"""ECM Tracker scripting API (read-only reference; generated from the docstrings).',
        "",
        "`session` is the open project; every call below is also what the macro recorder writes.",
        "Frame indices are global (position in the loaded sequence); tracked arrays are indexed",
        "by cut index on axis 0 (row 0 = reference frame).",
        '"""',
        "",
    ]
    for title, names in SECTIONS:
        out.append(f"# ---- {title} " + "-" * max(4, 80 - len(title)))
        for name in names:
            member = getattr(Session, name)
            out.append(f"session.{name}{_signature(member)}")
            out.extend(f"    {line}" if line else "" for line in _doc(member).splitlines())
            out.append("")
    properties = sorted(n for n, v in vars(Session).items() if isinstance(v, property))
    out.append("# ---- Read-only properties " + "-" * 56)
    for name in properties:
        first = _doc(getattr(Session, name)).split("\n")[0]
        out.append(f"session.{name}" + (f"  # {first}" if first else ""))
    out.append("")
    out.extend(plugin_reference(session if session is not None else Session()))
    out.append("# ---- GUI only (`app`) " + "-" * 60)
    out.append("app.launch_plugin(plugin_id) / app.plugin(plugin_id) / app.plugins()")
    out.append("app.fit_view() / app.zoom_in() / app.zoom_out() / app.save_view(path)")
    out.append("app.message(text) / app.process_events() / app.window / app.canvas")
    return "\n".join(out) + "\n"
