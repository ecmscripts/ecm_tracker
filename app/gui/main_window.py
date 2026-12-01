import functools
import os
import sys
from contextlib import contextmanager

import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core import folder_scan, meta_project, project_io, settings, trackers
from app.gui.icon_loader import ACCENT, load_icon
from app.core.cleanup import (
    COMPLETE_TRACK_FILTERS,
    build_mask,
    filters_from_thresholds,
    thresholds_from_dict,
)
from app.core.image_sequence import discover
from app.core.image_pair import SETUP_SUFFIX, AlignedImagePairSequence
from app.core.pair_transform import PairAlignment
from app.core.quality import frame_quality
from app.core.roi import ROI
from app.gui import autosave
from app.gui.analyses_panel import AnalysesPanel, folder_name
from app.gui.canvas_view import EMPTY_HINT, CanvasView
from app.gui.folders_dialog import OpenFoldersDialog
from app.gui.normalization_dialog import METHOD_LABELS, NormalizationDialog
from app.gui.point_tools import AddPointsTool, DeletePointsTool, snap
from app.gui.pair_alignment import ImagePairDialog, PairAlignmentDialog
from app.gui.point_manager import PointManagerDialog, PointSelectInteraction
from app.gui.roi_tools import CircleTool, NGonTool, RectangleTool
from app.gui.cleanup_dialog import CleanupDialog
from app.gui.dialogs import CornerDetectionDialog, DisplayDialog, GridDialog, TrackerDialog
from app.gui.scripting.host import ScriptingHost
from app.gui.ribbon import RibbonBar
from app.gui.scripting.quick_scripts import QuickScriptBar
from app.gui.timeline import TimelinePanel
from app.gui.tracker_lab import TrackerLabDialog
from app.models.project_state import ProjectState
from app.plugins.api import PluginSignals
from app.plugins.manager import PluginManager
from app.scripting.session import (
    DISPLAY,
    FRAME,
    MASK,
    NORMALIZATION,
    PAIR,
    PARAMS,
    PROJECT,
    RANGE,
    RESULT,
    ROI_KIND,
    SEEDS,
    SEQUENCE,
    WORKSPACE,
    OperationCancelled,
    Session,
    StaleResultError,
)

MAX_RECENT = 10  # File -> Open Recent entries
MAX_RECENT_META = 10  # File -> Recent Meta Projects entries
MAX_LISTED = 12  # analyses named in an unsaved-work question


def _listed(items, more: int = None) -> str:
    """The first :data:`MAX_LISTED` of ``items`` as bulleted lines, followed by "and N more"
    for the rest (``more``: how many there are when ``items`` holds only the listed ones)."""
    lines = [f"•  {item}" for item in items[:MAX_LISTED]]
    if more is None:
        more = len(items) - MAX_LISTED
    if more > 0:
        lines.append(f"   and {more} more")
    return "\n".join(lines)
SELECT_HINT = "Select an analysis in the list on the left to open it."
# What File -> Open Recent / drag-and-drop can open, by kind.
RECENT_KINDS = ("project", "folder", "pair_setup")

# Plugin signals emitted after a session change, in this order (``frame_changed`` comes last).
_KIND_SIGNALS = (
    (RANGE, "range_changed"),
    (SEEDS, "seeds_changed"),
    (ROI_KIND, "roi_changed"),
    (RESULT, "result_changed"),
    (MASK, "mask_changed"),
)


def _alignment_kwargs(alignment: PairAlignment) -> dict:
    """The non-default fields of ``alignment``: the keywords that rebuild it in a script."""
    default = PairAlignment().metadata()
    return {k: v for k, v in alignment.metadata().items() if v != default[k] or k == "translation"}


def _is_project_file(path) -> bool:
    return path.lower().endswith(project_io.SUFFIX) and os.path.isfile(path)


def classify_drop(paths):
    """What a list of dropped local paths opens: ``(kind, payload)`` or ``None``.

    One folder, project, pair setup or tracker file opens that; several folders and/or projects
    open as analyses; one or more images open as a sequence. Anything else (mixed files) is
    refused."""
    if len(paths) == 1:
        path = paths[0]
        lower = path.lower()
        if os.path.isdir(path):
            return "folder", path
        if lower.endswith(project_io.SUFFIX):
            return "project", path
        if lower.endswith(meta_project.SUFFIX):
            return "meta_project", path
        if lower.endswith(SETUP_SUFFIX):
            return "pair_setup", path
        if lower.endswith(".npz"):
            return "trackers", path
    if len(paths) > 1 and all(os.path.isdir(p) or _is_project_file(p) for p in paths):
        return "analyses", list(paths)
    files = [p for p in paths if os.path.isfile(p)]
    if files and len(files) == len(paths) and len(discover(files)) == len(files):
        return "files", files
    return None


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ECM Tracker")
        self.resize(1400, 850)

        self.state = ProjectState()
        # Every state change goes through the scripting kernel, so toolbar actions, plugins and
        # Python scripts share one code path (and the macro recorder sees all of them). The two
        # listeners tear down editors bound to old state and refresh the UI afterwards.
        self.session = Session(self.state)
        self.session.progress_handler = self._progress_dialog
        self.session.add_listener(self._on_session_changed, before=self._on_session_changing)
        # Plugin engines (session.plugin("id")) report through the status bar / a warning box.
        self.session.plugins.set_handlers(
            status=lambda message, timeout: self.statusBar().showMessage(message, timeout),
            warning=self._plugin_warning,
        )
        self.canvas = CanvasView(self.state)
        self.signals = PluginSignals()  # state-change hub broadcast to plugins
        self._status_label = QLabel()
        self.statusBar().addPermanentWidget(self._status_label)

        self._cleanup_dialog = None
        self._cleanup_metrics = None
        self._preview_keep = None
        self._point_manager = None
        self._normalization_dialog = None
        self._tracker_lab = None
        self.tracker_lab_memory = {}  # the Lab's setup B, probe count and order between openings
        self._scripts_running = False  # console/editor code is running: controls are locked
        self._progress_depth = 0  # open progress dialogs: plugin windows are locked

        # ---- timeline under the canvas: scrub, range, playback, quality --------
        self.timeline = TimelinePanel()
        self.timeline.frameRequested.connect(self._on_timeline_frame)
        self.timeline.rangeEdited.connect(self._on_range_edited)
        self.timeline.playToggled.connect(self._toggle_playback)
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._play_step)

        # ---- left pane: titled cards --------------------------------------
        # The open analyses (one per experiment); the list takes the pane's spare height.
        analyses_card = self.analyses_card = QGroupBox("Analyses")
        analyses_layout = QVBoxLayout(analyses_card)
        analyses_layout.setContentsMargins(10, 8, 10, 10)
        self.analyses_panel = AnalysesPanel()
        self.analyses_panel.switchRequested.connect(self._switch_analysis)
        self.analyses_panel.openImagesRequested.connect(
            lambda index: self._switch_analysis(index, without_project=True))
        self.analyses_panel.saveRequested.connect(self._save_analysis)
        self.analyses_panel.saveAsRequested.connect(self._save_analysis_as)
        self.analyses_panel.closeRequested.connect(self._close_analysis)
        self.analyses_panel.flagRequested.connect(self._set_analysis_flag)
        self.analyses_panel.renameRequested.connect(self._rename_analysis)
        self.analyses_panel.batchRenameRequested.connect(self._batch_rename)
        self.analyses_panel.viewChanged.connect(self._update_analysis_steps)
        self.analyses_panel.openFoldersRequested.connect(self._open_folders)
        self.analyses_panel.saveAllRequested.connect(self._save_all)
        analyses_layout.addWidget(self.analyses_panel)

        plugins_card = QGroupBox("Plugins")
        plugins_layout = QVBoxLayout(plugins_card)
        plugins_layout.setContentsMargins(10, 8, 10, 10)
        plugins_layout.setSpacing(6)  # populated with launch buttons after plugin discovery

        self.side_pane = QWidget()
        pane_layout = QVBoxLayout(self.side_pane)
        pane_layout.setContentsMargins(8, 8, 8, 8)
        pane_layout.setSpacing(10)
        pane_layout.addWidget(analyses_card, stretch=1)
        pane_layout.addWidget(plugins_card)

        # ---- splitter as central widget: [pane | canvas over timeline] -------
        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.canvas, stretch=1)
        workspace_layout.addWidget(self.timeline)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.side_pane)
        self.splitter.addWidget(workspace)
        self.splitter.setStretchFactor(0, 0)   # pane keeps its size on window resize
        self.splitter.setStretchFactor(1, 1)   # canvas absorbs extra space
        self.splitter.setCollapsible(0, True)  # pane can be dragged shut
        self.splitter.setCollapsible(1, False)  # never collapse the canvas
        self.setCentralWidget(self.splitter)

        self._restore_pane_width()

        self._activating_point_tool = False  # reentrancy guard for Add/Delete mutual exclusivity
        self._roi_before_definition = None  # complete ROI to restore if a redefinition is cancelled

        self.scripting = ScriptingHost(self)  # console dock, Script Editor, macro recorder
        self._recording_label = QLabel("● REC")
        self._recording_label.setObjectName("recordingIndicator")
        self._recording_label.setToolTip("A macro is being recorded")
        self._recording_label.hide()
        self.statusBar().insertPermanentWidget(0, self._recording_label)  # stays visible over messages
        self.scripting.recording_changed.connect(self._recording_label.setVisible)
        # Quick scripts (Ctrl+1..3): their buttons sit beside the play controls.
        self.quick_scripts_bar = QuickScriptBar(self.scripting.quick_scripts)
        self.timeline.add_tool(self.quick_scripts_bar)

        self._build_menus()
        self._build_toolbar()

        # Esc cancels an in-progress ROI definition (the menu-only Define button has no
        # toggle-off affordance).
        self._roi_escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._roi_escape.activated.connect(self._cancel_roi_definition)

        # ←/→ step the Current frame, scoped to the canvas (WidgetWithChildrenShortcut) so
        # they don't hijack arrow keys from the sliders/spin boxes or from plugin windows
        # (a window-wide shortcut on these navigation keys conflicts widely and is unstable).
        self._prev_frame_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Left), self.canvas)
        self._prev_frame_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._prev_frame_shortcut.activated.connect(
            lambda: self._go_to_frame(self.state.current_index - 1)
        )
        self._next_frame_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Right), self.canvas)
        self._next_frame_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._next_frame_shortcut.activated.connect(
            lambda: self._go_to_frame(self.state.current_index + 1)
        )

        # n/r/c: jump to the reference frame and start an N-Gon / Rectangle / Circle ROI.
        # Window-scoped (letters don't conflict with the slider/spin-box widgets the way ←/→ do).
        self._roi_shape_shortcuts = []
        for key, shape in ((Qt.Key.Key_N, "ngon"),
                           (Qt.Key.Key_R, "rectangle"),
                           (Qt.Key.Key_C, "circle")):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda shape=shape: self._begin_roi_on_reference(shape))
            self._roi_shape_shortcuts.append(sc)
        # p: play / pause the sequence (window-scoped, like n/r/c).
        self._play_shortcut = QShortcut(QKeySequence(Qt.Key.Key_P), self)
        self._play_shortcut.activated.connect(self._toggle_playback)

        # Folders, images, projects, pair setups and tracker files can be dropped on the window.
        self.setAcceptDrops(True)
        # Crash recovery and the storage of inactive analyses: this window's recovery folder.
        # The active analysis's copy is refreshed every minute (never while a command or script
        # runs: the state may be mid-change then).
        self.autosave = autosave.Autosave(
            self.session, self._can_autosave, parent=self)
        self.autosave.failed.connect(lambda message: self.statusBar().showMessage(message, 8000))
        self.autosave.start()

        # Discover installed plugins; populate the pane launch buttons + the utility menu.
        self.plugin_manager = PluginManager(self)
        self.plugin_manager.discover()
        self.plugin_manager.build_menu(self._plugins_menu)
        self.plugin_manager.build_panel(plugins_layout)

        self._update_status()
        self._update_tool_states()
        self._update_window_title()
        self._refresh_analyses()

    # ---- menus ----------------------------------------------------------
    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_project = file_menu.addAction("Open P&roject...")
        open_project.setShortcut("Ctrl+Shift+O")
        open_project.triggered.connect(self._open_project)
        self._recent_menu = file_menu.addMenu("Open &Recent")
        self._recent_menu.setToolTipsVisible(True)
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        file_menu.addSeparator()
        open_dir = file_menu.addAction("Open &Directory...")
        open_dir.setShortcut("Ctrl+O")
        open_dir.setStatusTip("Open a folder of images as a new analysis (or choose among its "
                              "subfolders)")
        open_dir.triggered.connect(self._open_directory)
        open_folders = file_menu.addAction("Open &Multiple Folders...")
        open_folders.setShortcut("Ctrl+Alt+O")
        open_folders.setStatusTip("Open several experiment folders at once, one analysis each")
        open_folders.triggered.connect(self._open_folders)
        open_files = file_menu.addAction("Open &Files...")
        open_files.triggered.connect(self._open_files)
        file_menu.addAction("Open Image &Pair...").triggered.connect(self._open_image_pair)
        file_menu.addAction("Open Pair Setup...").triggered.connect(self._open_pair_setup)
        self.save_pair_setup_action = file_menu.addAction("Save Pair Setup...")
        self.save_pair_setup_action.triggered.connect(self._save_pair_setup)
        file_menu.addSeparator()
        open_meta = file_menu.addAction("Open Meta Pro&ject...")
        open_meta.setStatusTip("Open a saved list of analyses together, continuing with the one "
                               "that was active")
        open_meta.triggered.connect(self._open_meta_project)
        self._recent_meta_menu = file_menu.addMenu("Rece&nt Meta Projects")
        self._recent_meta_menu.setToolTipsVisible(True)
        self._recent_meta_menu.aboutToShow.connect(self._rebuild_recent_meta_menu)
        self.save_meta_action = file_menu.addAction("Save Meta Pr&oject")
        self.save_meta_action.setStatusTip("Save the list of open analyses, so they open together "
                                           "again")
        self.save_meta_action.triggered.connect(self._save_meta_project)
        self.save_meta_as_action = file_menu.addAction("Save Meta Project As...")
        self.save_meta_as_action.triggered.connect(self._save_meta_project_as)
        file_menu.addSeparator()
        self.save_project_action = file_menu.addAction("&Save Project")
        self.save_project_action.setShortcut("Ctrl+S")
        self.save_project_action.triggered.connect(self._save_project)
        self.save_project_as_action = file_menu.addAction("Save Project &As...")
        self.save_project_as_action.setShortcut("Ctrl+Shift+S")
        self.save_project_as_action.triggered.connect(self._save_project_as)
        self.save_all_action = file_menu.addAction("Save A&ll Projects")
        self.save_all_action.setShortcut("Ctrl+Alt+S")
        self.save_all_action.setStatusTip("Save every analysis with unsaved changes (new projects "
                                          "are saved next to their images)")
        self.save_all_action.triggered.connect(self._save_all)
        file_menu.addSeparator()
        self.close_analysis_action = file_menu.addAction("&Close Analysis")
        self.close_analysis_action.setShortcut("Ctrl+W")
        self.close_analysis_action.triggered.connect(lambda: self._close_analysis())
        self.next_analysis_action = file_menu.addAction("Ne&xt Analysis")
        self.next_analysis_action.setShortcut(QKeySequence(Qt.Modifier.CTRL | Qt.Key.Key_PageDown))
        self.next_analysis_action.triggered.connect(lambda: self._step_analysis(1))
        self.previous_analysis_action = file_menu.addAction("Pre&vious Analysis")
        self.previous_analysis_action.setShortcut(QKeySequence(Qt.Modifier.CTRL | Qt.Key.Key_PageUp))
        self.previous_analysis_action.triggered.connect(lambda: self._step_analysis(-1))
        self.rename_analyses_action = file_menu.addAction("&Rename Folders…")
        self.rename_analyses_action.setShortcut("F2")
        self.rename_analyses_action.setStatusTip(
            "Rename the image folder of the selected analysis, or of several at once")
        self.rename_analyses_action.triggered.connect(self._rename_selected)
        file_menu.addSeparator()
        self.save_trackers_action = file_menu.addAction("Save &Trackers...")
        self.save_trackers_action.triggered.connect(self._save_trackers)
        self.load_trackers_action = file_menu.addAction("&Load Trackers...")
        self.load_trackers_action.setShortcut("Ctrl+L")
        self.load_trackers_action.triggered.connect(self._load_trackers)
        file_menu.addSeparator()
        self.export_action = file_menu.addAction("&Export...")
        self.export_action.setShortcut("Ctrl+E")
        self.export_action.triggered.connect(self._export)
        self.export_strain_action = file_menu.addAction("Export Strain &Field...")
        self.export_strain_action.triggered.connect(self._export_strain)
        file_menu.addSeparator()
        quit_action = file_menu.addAction("&Quit")
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)

        params_menu = self.menuBar().addMenu("&Parameters")
        params_menu.addAction("Corner Detection...").triggered.connect(
            self._open_corner_dialog
        )
        params_menu.addAction("Grid...").triggered.connect(self._open_grid_dialog)
        params_menu.addAction("Tracker...").triggered.connect(self._open_tracker_dialog)
        self.tracker_lab_menu_action = params_menu.addAction("Tracker &Lab...")
        self.tracker_lab_menu_action.setStatusTip(
            "Try tracker settings on a few points and see why points get lost")
        self.tracker_lab_menu_action.triggered.connect(self._open_tracker_lab)
        params_menu.addSeparator()
        self.normalize_menu_action = params_menu.addAction("Normalize &Intensity...")
        self.normalize_menu_action.setStatusTip(
            "Even out brightness changes between frames, without changing the images")
        self.normalize_menu_action.triggered.connect(self._open_normalization)
        self.adjust_pair_action = params_menu.addAction("Adjust Pair Alignment...")
        self.adjust_pair_action.triggered.connect(self._adjust_pair_alignment)

        # Populated by the PluginManager after construction.
        self._plugins_menu = self.menuBar().addMenu("&Plugins")

        scripting = self.scripting
        script_menu = self.menuBar().addMenu("&Scripting")
        script_menu.addAction(scripting.console_action)
        script_menu.addAction(scripting.editor_action)
        script_menu.addSeparator()
        script_menu.addAction(scripting.record_action)
        script_menu.addSeparator()
        script_menu.addAction(scripting.run_file_action)
        script_menu.addAction(scripting.stop_action)
        script_menu.addSeparator()
        quick_menu = script_menu.addMenu("&Quick Scripts")
        quick_menu.setToolTipsVisible(True)
        for action in scripting.quick_scripts.actions:
            quick_menu.addAction(action)

        help_menu = self.menuBar().addMenu("&Help")
        view_help = help_menu.addAction("View &Help")
        view_help.setShortcut("F1")
        view_help.triggered.connect(self._open_help)
        help_menu.addAction("&About...").triggered.connect(self._open_about)

    def _build_toolbar(self) -> None:
        toolbar = self.addToolBar("Tools")
        toolbar.setMovable(False)

        # Each action keeps its original slot / enable-disable wiring; we only attach
        # an icon and host it inside a QToolButton, so _update_tool_states is unchanged.
        # Button labels are kept short because the group caption carries the context.
        # Checkable only for the active-while-defining highlight; the button is an
        # instant-popup menu (below), so it is never toggled by a click.
        self.define_roi_action = QAction(load_icon("frame"), "Define", self)
        self.define_roi_action.setCheckable(True)
        self.define_roi_action.setToolTip("Define an ROI — Rectangle, Circle, or N-Gon")

        self._roi_menu = QMenu(self)
        self._roi_menu.addAction("Rectangle", lambda: self._begin_roi_definition("rectangle"))
        self._roi_menu.addAction("Circle", lambda: self._begin_roi_definition("circle"))
        self._roi_menu.addAction("N-Gon", lambda: self._begin_roi_definition("ngon"))

        # Checked while a normalization is applied (a state highlight: a click opens the tool).
        self.normalize_action = QAction(load_icon("contrast"), "Normalize", self)
        self.normalize_action.setCheckable(True)
        self.normalize_action.setToolTip(
            "Even out brightness changes between frames.\n"
            "The images are not changed: adjust or remove it at any time.")
        self.normalize_action.triggered.connect(self._open_normalization)

        self.clear_roi_action = QAction(load_icon("square-x"), "Clear", self)
        self.clear_roi_action.setToolTip("Remove the current ROI")
        self.clear_roi_action.triggered.connect(self._clear_roi)

        self.detect_corners_action = QAction(load_icon("scan"), "Corners", self)
        self.detect_corners_action.setToolTip("Shi-Tomasi corners inside the ROI")
        self.detect_corners_action.triggered.connect(self._detect_shi_tomasi)

        self.detect_grid_action = QAction(load_icon("grid"), "Grid", self)
        self.detect_grid_action.setToolTip("Regular grid of points inside the ROI")
        self.detect_grid_action.triggered.connect(self._detect_grid)

        self.add_points_action = QAction(load_icon("circle-plus"), "Add", self)
        self.add_points_action.setCheckable(True)
        self.add_points_action.setToolTip("Click the image to add seed points")
        self.add_points_action.toggled.connect(self._on_add_points_toggled)

        self.delete_points_action = QAction(load_icon("circle-minus"), "Delete", self)
        self.delete_points_action.setCheckable(True)
        self.delete_points_action.setToolTip(
            "Click a point to remove it (a seed point, or a tracked point after tracking)"
        )
        self.delete_points_action.toggled.connect(self._on_delete_points_toggled)

        self.point_manager_action = QAction(load_icon("list"), "Manage", self)
        self.point_manager_action.setToolTip(
            "Open the Point Manager: list, select, and delete points"
        )
        self.point_manager_action.triggered.connect(self._open_point_manager)

        self.tracker_lab_action = QAction(load_icon("flask"), "Lab", self)
        self.tracker_lab_action.setToolTip(
            "Tracker Lab: try tracker settings on a few points before a full run")
        self.tracker_lab_action.triggered.connect(self._open_tracker_lab)

        self.run_tracking_action = QAction(load_icon("play", ACCENT), "Run", self)
        self.run_tracking_action.setToolTip("Track features forward and backward")
        self.run_tracking_action.triggered.connect(self._run_tracking)

        self.clear_tracking_action = QAction(load_icon("trash"), "Clear", self)
        self.clear_tracking_action.setToolTip("Discard the tracking result")
        self.clear_tracking_action.triggered.connect(self._on_clear_tracking_clicked)

        self.cleanup_action = QAction(load_icon("sliders"), "Cleanup", self)
        self.cleanup_action.setToolTip("Filter out low-quality tracks")
        self.cleanup_action.triggered.connect(self._open_cleanup)

        self.export_toolbar_action = QAction(load_icon("download"), "Export", self)
        self.export_toolbar_action.setToolTip("Export surviving coordinates")

        self._export_menu = QMenu(self)
        self._export_menu.setToolTipsVisible(True)
        self._export_menu.addAction("Save as NumPy array (.npy)", self._export)
        self._export_menu.addAction("Save as CSV (.csv)", self._export_csv)
        self.export_incomplete_action = QAction("Include incomplete tracks", self)
        self.export_incomplete_action.setCheckable(True)
        self.export_incomplete_action.setToolTip(
            "Also write the points that have no valid position on some frames (lost partway, "
            "or hidden for a while and recovered).\nTheir missing positions are NaN in the "
            "NumPy array and empty cells in the CSV.")
        self.export_incomplete_action.toggled.connect(lambda _on: self._update_tool_states())
        self._export_menu.addAction(self.export_incomplete_action)
        self._export_menu.addSeparator()
        self._export_menu.addAction("Save strain field (.npz)", self._export_strain)

        self.zoom_in_action = QAction(load_icon("zoom-in"), "Zoom In", self)
        self.zoom_in_action.setShortcut("Ctrl++")
        self.zoom_in_action.setToolTip("Zoom in (Cmd+=)")
        self.zoom_in_action.triggered.connect(self.canvas.zoom_in)

        self.zoom_out_action = QAction(load_icon("zoom-out"), "Zoom Out", self)
        self.zoom_out_action.setShortcut("Ctrl+-")
        self.zoom_out_action.setToolTip("Zoom out (Cmd+-)")
        self.zoom_out_action.triggered.connect(self.canvas.zoom_out)

        self.reset_view_action = QAction(load_icon("maximize"), "&Fit to Window", self)
        self.reset_view_action.setIconText("Fit")
        self.reset_view_action.setShortcut("Ctrl+0")
        self.reset_view_action.setToolTip("Fit the image to the window (Cmd+0)")
        self.reset_view_action.triggered.connect(self.canvas.reset_view)

        self.pan_tool_action = QAction(load_icon("hand"), "&Pan Tool", self)
        self.pan_tool_action.setIconText("Pan")
        self.pan_tool_action.setCheckable(True)
        self.pan_tool_action.setToolTip(
            "Hand tool: drag to pan. Or hold Spacebar and drag at any time."
        )
        self.pan_tool_action.toggled.connect(self._on_pan_tool_toggled)

        self.display_action = QAction(load_icon("eye"), "&Display Options...", self)
        self.display_action.setIconText("Display")
        self.display_action.setToolTip(
            "Marker size, opacity, visibility, and the window-size box"
        )
        self.display_action.triggered.connect(self._open_display_dialog)

        # Navigation: convenience jumps for the Current frame. Lambdas read live
        # state at click time so a later reference/last change is honored.
        self.go_reference_action = QAction(load_icon("skip-back"), "Go to &Reference Frame", self)
        self.go_reference_action.setIconText("Reference")
        self.go_reference_action.setToolTip("Jump to the reference frame")
        self.go_reference_action.triggered.connect(
            lambda: self._go_to_frame(self.state.reference_index)
        )

        self.prev_frame_action = QAction(load_icon("chevron-left"), "Pre&vious Frame", self)
        self.prev_frame_action.setIconText("Prev")
        self.prev_frame_action.setToolTip("Previous frame (←)")
        self.prev_frame_action.triggered.connect(
            lambda: self._go_to_frame(self.state.current_index - 1)
        )

        self.next_frame_action = QAction(load_icon("chevron-right"), "&Next Frame", self)
        self.next_frame_action.setIconText("Next")
        self.next_frame_action.setToolTip("Next frame (→)")
        self.next_frame_action.triggered.connect(
            lambda: self._go_to_frame(self.state.current_index + 1)
        )

        self.go_last_action = QAction(load_icon("skip-forward"), "Go to &Last Frame", self)
        self.go_last_action.setIconText("Last")
        self.go_last_action.setToolTip("Jump to the last frame")
        self.go_last_action.triggered.connect(
            lambda: self._go_to_frame(self.state.last_index)
        )

        # The View menu: the canvas view and frame jumps, reachable (with their shortcuts)
        # however much of the ribbon fits. Frame stepping lives on the timeline and ←/→.
        view_menu = QMenu("&View", self)
        self.menuBar().insertMenu(self._plugins_menu.menuAction(), view_menu)
        view_menu.addActions([self.zoom_in_action, self.zoom_out_action, self.reset_view_action,
                              self.pan_tool_action, self.display_action])
        view_menu.addSeparator()
        view_menu.addActions([self.go_reference_action, self.prev_frame_action,
                              self.next_frame_action, self.go_last_action])

        # The ribbon fits itself to the width (labels, then icons only, then a More menu).
        ribbon = RibbonBar()
        ribbon.add_group("IMAGE", [self.normalize_action])
        ribbon.add_group("ROI", [self.define_roi_action, self.clear_roi_action],
                         menus={self.define_roi_action: self._roi_menu})
        ribbon.add_group("DETECT", [self.detect_corners_action, self.detect_grid_action])
        ribbon.add_group("POINTS", [self.add_points_action, self.delete_points_action,
                                    self.point_manager_action])
        ribbon.add_group(
            "TRACK",
            [self.tracker_lab_action, self.run_tracking_action, self.clear_tracking_action,
             self.cleanup_action, self.export_toolbar_action],
            primary=self.run_tracking_action,
            menus={self.export_toolbar_action: self._export_menu},
            menu_icons={self.run_tracking_action: load_icon("play")},
        )
        ribbon.add_group("VIEW", [self.zoom_in_action, self.zoom_out_action, self.reset_view_action,
                                  self.pan_tool_action, self.display_action])
        ribbon.add_group("SCRIPT", [self.scripting.console_action, self.scripting.editor_action,
                                    self.scripting.record_action])
        toolbar.addWidget(ribbon)
        self.ribbon = ribbon
        self._toolbar = toolbar

    # ---- projects & unsaved work ------------------------------------------
    def _confirm_unsaved(self, action: str) -> bool:
        """Before replacing or closing the session: True to go ahead. With unsaved work, asks
        Save / Discard / Cancel (Save runs Save Project and goes ahead only if it succeeded)."""
        if not self.session.has_unsaved_changes:
            return True
        name = os.path.basename(self.state.project_path) if self.state.project_path else "this session"
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            f"Save the changes to {name} before {action}?\n\n"
            "Seed points, tracking and cleanup that are not saved will be lost.",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self._save_project()
        return answer == QMessageBox.StandardButton.Discard

    def _confirm_quit(self) -> bool:
        """Before the window closes: True to go ahead. With unsaved analyses, asks Save (all of
        them) / Discard / Cancel."""
        unsaved = [info for info in self.session.analyses if info.unsaved]
        if not unsaved:
            return True
        if len(unsaved) == 1:
            text = f"Save the changes to {unsaved[0].label} before quitting?"
            save = QMessageBox.StandardButton.Save
        else:
            names = _listed([info.label for info in unsaved])
            text = f"{len(unsaved)} analyses have unsaved changes:\n\n{names}\n\nSave them before quitting?"
            save = QMessageBox.StandardButton.SaveAll
        answer = QMessageBox.question(
            self, "Unsaved changes",
            text + "\n\nSeed points, tracking and cleanup that are not saved will be lost. "
            "Analyses that were never saved are saved next to their images.",
            save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, save)
        if answer in (QMessageBox.StandardButton.Save, QMessageBox.StandardButton.SaveAll):
            return self._save_all()
        return answer == QMessageBox.StandardButton.Discard

    def _can_autosave(self) -> bool:
        """The state is consistent: no command or script runs, and no ROI is half drawn (it
        temporarily replaces the real ROI in the state)."""
        return not (self.session.busy or self.scripting.busy or self.define_roi_action.isChecked())

    def _open_project(self) -> None:
        start = os.path.dirname(self.state.project_path or "") or self.state.source_dir or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", start, f"ECM Tracker project (*{project_io.SUFFIX})")
        if path:
            self._open_project_file(path)

    def _open_project_file(self, path) -> bool:
        """Open a project as an analysis (or switch to it when it is open already)."""
        if self._open_analysis(path):
            self._remember_recent("project", self.state.project_path or path)
            self.statusBar().showMessage(f"Opened {os.path.basename(path)}", 5000)
            return True
        return False

    def _save_project(self) -> bool:
        """Save the active analysis to its project file or, never saved before, as a new project
        next to its images (``<folder>/<folder>.ecmproj``). True if saved."""
        if not self.state.has_sequence:
            return False
        if self._write_project(self.session.default_project_path()):
            return True
        # The image folder may be read-only: let the user choose another place.
        return self.state.project_path is None and self._save_project_as()

    def _save_project_as(self) -> bool:
        if not self.state.has_sequence:
            return False
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", self.session.default_project_path(),
            f"ECM Tracker project (*{project_io.SUFFIX})")
        return bool(path) and self._write_project(path)

    def _write_project(self, path) -> bool:
        # A half-drawn ROI temporarily replaces the real one in the state: never save that.
        self._cancel_roi_definition()
        try:
            written = self.session.save_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._remember_recent("project", written)
        self.statusBar().showMessage(f"Saved project {written}", 6000)
        return True

    def offer_recovery(self) -> None:
        """At startup: offer the unsaved work of instances that did not close normally."""
        orphans = autosave.find_orphans()
        files = [path for orphan in orphans for path in orphan.files]
        if not files:
            for orphan in orphans:
                autosave.discard_orphan(orphan)  # nothing unsaved (or unreadable) was left
            return
        lines = []
        for path in files[:MAX_LISTED]:
            try:
                manifest = project_io.read_manifest(path)
                spec = manifest["sequence"]
                if spec["kind"] == "pair":
                    what = "image pair " + " ↔ ".join(os.path.basename(p) for p in spec["sources"]["absolute"])
                else:
                    what = spec["source_dir"]["absolute"][0]
                origin = manifest.get("copy_of")
            except ValueError:
                continue
            lines.append(what + (f"\n    (changes to {os.path.basename(origin)})" if origin else ""))
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(orphans[0].modified))
        answer = self._ask_recovery(
            f"ECM Tracker did not close normally. Unsaved work from {when} was kept:\n\n"
            + _listed(lines, len(files) - MAX_LISTED) + "\n\nRestore it?")
        if answer == "discard":
            for orphan in orphans:
                autosave.discard_orphan(orphan)
            return
        if answer != "restore":
            return  # keep it for the next launch
        try:
            indices = self.session.recover_analyses(files)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Recovery failed", f"The unsaved work could not be restored:\n{exc}"
                                 "\n\nIt is kept for the next launch.")
            return
        for orphan in orphans:  # copied into this window's own recovery folder
            autosave.discard_orphan(orphan)
        if self.session.active_analysis is None and indices:
            self._switch_analysis(indices[0])
        self.statusBar().showMessage(
            f"Recovered {len(indices)} unsaved {'analysis' if len(indices) == 1 else 'analyses'}. "
            "Save with File → Save All Projects.", 8000)

    def _ask_recovery(self, text: str) -> str:
        """"restore", "discard" or "later" (keep the copy for the next launch)."""
        box = QMessageBox(QMessageBox.Icon.Question, "Recover unsaved work", text, parent=self)
        restore = box.addButton("Restore", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(restore)
        box.exec()
        clicked = box.clickedButton()
        return "restore" if clicked is restore else "discard" if clicked is discard else "later"

    # ---- analyses (the workspace) ------------------------------------------
    def _refresh_analyses(self) -> None:
        """Show the session's analyses in the side pane and enable the workspace actions."""
        infos = self.session.analyses
        self.analyses_panel.set_analyses(infos)
        active = self.session.active_analysis
        self.save_all_action.setEnabled(any(info.unsaved for info in infos))
        self.close_analysis_action.setEnabled(active is not None)
        if hasattr(self, "save_meta_action"):  # the panel exists before the menus
            self.save_meta_action.setEnabled(bool(infos))
            self.save_meta_as_action.setEnabled(bool(infos))
        meta = self.session.meta_project_path
        self.analyses_card.setTitle(
            f"Analyses — {os.path.splitext(os.path.basename(meta))[0]}" if meta else "Analyses")
        self.analyses_card.setToolTip(f"Meta project {meta}" if meta else "")
        if hasattr(self, "rename_analyses_action"):  # the panel exists before the menus
            self.rename_analyses_action.setEnabled(any(not info.pair for info in infos))
        self._update_analysis_steps()
        self.canvas.set_empty_hint(SELECT_HINT if infos and active is None else EMPTY_HINT)

    def _run_workspace(self, command, *args, **kwargs):
        """Run a workspace command under a wait cursor: ``(result, None)``, or ``(None, error)``
        for a failure (a cancelled image check is also reported in the status bar)."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return command(*args, **kwargs), None
        except OperationCancelled as exc:
            self.statusBar().showMessage("Opening cancelled.", 4000)
            return None, exc
        except (OSError, ValueError, RuntimeError, IndexError, cv2.error) as exc:
            # RuntimeError: another load is still validating images (its dialog pumps events).
            return None, exc
        finally:
            QApplication.restoreOverrideCursor()

    def _analysis_ref(self, index: int):
        """How commands name analysis ``index``: the folder or project it was opened as (so a
        recorded macro finds it again), else its index."""
        return self.session.analyses[index].key or index

    def _workspace_ready(self) -> bool:
        """No command or script runs, and a half-drawn ROI is cancelled (it must not be kept)."""
        if self.session.busy or self.scripting.busy:
            return False
        self._stop_playback()
        self._cancel_roi_definition()
        return True

    def _switch_analysis(self, index: int, *, without_project: bool = False) -> bool:
        """Make analysis ``index`` the active one, reporting failures; True on success."""
        if not self._workspace_ready():
            return False
        _, error = self._run_workspace(self.session.switch_analysis, self._analysis_ref(index),
                                       without_project=without_project)
        if error is None:
            return True
        if isinstance(error, OperationCancelled):
            return False
        info = self.session.analyses[index]
        if not without_project and self._can_open_without_project(info.opened, info.recovered,
                                                                   info.folder, info.project_path):
            if self._ask_open_images(info.project_path, error):
                return self._switch_analysis(index, without_project=True)
            return False
        QMessageBox.critical(self, "Could not open the analysis", f"{info.label}\n\n{error}")
        return False

    def _open_analysis(self, path, *, without_project: bool = False) -> bool:
        """Open a folder or project as a new analysis (or switch to it when it is open);
        reports failures. True on success."""
        if not self._workspace_ready():
            return False
        _, error = self._run_workspace(self.session.open_analysis, path,
                                       without_project=without_project)
        if error is None:
            return True
        if isinstance(error, OperationCancelled):
            return False
        project = project_io.find_project(path) if os.path.isdir(path) else None
        if not without_project and project is not None and not isinstance(error, RuntimeError):
            if self._ask_open_images(project, error):
                return self._open_analysis(path, without_project=True)
            return False
        QMessageBox.critical(self, "Could not open", f"{path}\n\n{error}")
        return False

    @staticmethod
    def _can_open_without_project(opened, recovered, folder, project) -> bool:
        return not opened and not recovered and bool(folder) and bool(project)

    def _ask_open_images(self, project: str, error) -> bool:
        """A folder's project could not be opened: True to open its images without it."""
        box = QMessageBox(
            QMessageBox.Icon.Warning, "Could not open the project",
            f"The project {os.path.basename(project)} kept in this folder could not be opened:\n\n"
            f"{error}\n\nOpen the folder's images without it? The project file is not changed; "
            "saving creates a new project next to it.", parent=self)
        images = box.addButton("Open Images", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(images)
        box.exec()
        return box.clickedButton() is images

    def _update_analysis_steps(self) -> None:
        if hasattr(self, "next_analysis_action"):  # the panel exists before the menus
            self.next_analysis_action.setEnabled(self._adjacent_analysis(1) is not None)
            self.previous_analysis_action.setEnabled(self._adjacent_analysis(-1) is not None)

    def _adjacent_analysis(self, step: int):
        """The analysis ``step`` rows after (-1: before) the active one, as the Analyses list
        shows them (sorted, filtered rows skipped); None at either end."""
        shown = self.analyses_panel.visible_indices()
        active = self.session.active_analysis
        if active not in shown:  # nothing active, or it is filtered out: start at an end
            return (shown[0] if step > 0 else shown[-1]) if shown else None
        position = shown.index(active) + step
        return shown[position] if 0 <= position < len(shown) else None

    def _step_analysis(self, step: int) -> None:
        """Ctrl+PgDown / Ctrl+PgUp: the next / previous analysis of the list as shown."""
        target = self._adjacent_analysis(step)
        if target is not None:
            self._switch_analysis(target)

    def _set_analysis_flag(self, index: int, flag) -> None:
        """Set the quality flag of analysis ``index`` (kept in its image folder at once)."""
        if self.session.busy or self.scripting.busy:
            return
        try:
            self.session.set_analysis_flag(self._analysis_ref(index), flag)
        except (OSError, ValueError, IndexError) as exc:
            QMessageBox.warning(self, "Could not set the quality flag", str(exc))

    # ---- renaming analysis folders -----------------------------------------
    def _rename_selected(self) -> None:
        """F2 / File → Rename Folders: rename the selected analyses' folders (one in place in
        the Analyses list, several in the batch rename dialog)."""
        if self.session.busy or self.scripting.busy:
            return
        self.analyses_panel.rename_selected()

    def _rename_analysis(self, index: int, name: str) -> bool:
        """Rename analysis ``index``'s folder to ``name`` (typed in the Analyses list). A failure
        is reported and the list's editor opens again with the typed name. True on success."""
        if not self._workspace_ready():
            self.statusBar().showMessage("Could not rename now: another operation is running.", 5000)
            return False
        info = self.session.analyses[index]
        new_folder, error = self._run_workspace(self.session.rename_analysis,
                                                self._analysis_ref(index), name)
        if error is not None:
            QMessageBox.warning(self, "Could not rename the folder", self._rename_error_text(error))
            QTimer.singleShot(0, lambda: self.analyses_panel.start_rename(index, name))
            return False
        self._folders_renamed([(info.folder, new_folder)])
        return True

    def _batch_rename(self, indices) -> bool:
        """Rename the folders of the analyses ``indices`` with the batch rename dialog."""
        from app.gui.rename_dialog import RenameFoldersDialog, RenameItem
        if not self._workspace_ready():
            return False
        infos = self.session.analyses
        items = [RenameItem(ref=self._analysis_ref(i), name=folder_name(infos[i]), folder=infos[i].folder,
                            problem="An image pair has no folder of its own." if infos[i].pair else None)
                 for i in indices if 0 <= i < len(infos)]
        if not items:
            return False
        dialog = RenameFoldersDialog(items, self.session.check_rename, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.renames():
                return False
            renames, rename_projects = dialog.renames(), dialog.rename_projects
        finally:
            dialog.deleteLater()
        folders = {item.ref: item.folder for item in items}
        new_folders, error = self._run_workspace(self.session.rename_analyses, dict(renames),
                                                 rename_projects=rename_projects)
        if error is not None:
            QMessageBox.warning(self, "Could not rename the folders", self._rename_error_text(error))
            return False
        self._folders_renamed([(folders[ref], new) for (ref, _), new in zip(renames, new_folders)])
        return True

    @staticmethod
    def _rename_error_text(error) -> str:
        text = str(error)
        if isinstance(error.__cause__, PermissionError) or "denied" in text.lower() or "in use" in text.lower() \
                or "used by another process" in text.lower():
            text += ("\n\nA program may be using a file in the folder (an Explorer or Finder window "
                     "showing it, an image viewer, a sync client). Close it and try again.")
        return text

    def _folders_renamed(self, moves) -> None:
        """After a rename: the recent list follows the folders, and the status bar says what
        happened."""
        from app.core.renaming import PathMap, renamed_project_name
        moves = [(old, new) for old, new in moves if old and new and old != new]
        if not moves:
            return
        paths = PathMap(moves)

        def follow(path: str) -> str:
            path = os.fspath(paths(path))
            for old, new in moves:  # a project named after its folder was renamed with it
                if os.path.normcase(os.path.dirname(path)) == os.path.normcase(new):
                    name = renamed_project_name(os.path.basename(path), os.path.basename(old),
                                                os.path.basename(new))
                    if name is not None and os.path.isfile(os.path.join(new, name)):
                        return os.path.join(new, name)
            return path

        entries = self._recent()
        moved = [dict(entry, path=follow(entry["path"])) for entry in entries]
        if moved != entries:
            try:
                settings.update_section("recent", {"items": moved})
            except OSError:
                pass  # the recent list is a convenience
        if len(moves) == 1:
            old, new = moves[0]
            message = f"Renamed {os.path.basename(old)} to {os.path.basename(new)}."
        else:
            message = f"Renamed {len(moves)} folders."
        self.statusBar().showMessage(message, 6000)

    def _open_folders(self) -> None:
        """File → Open Multiple Folders: choose a folder, then the image folders in it to open."""
        start = os.path.dirname(self.state.source_dir) if self.state.source_dir else ""
        root = QFileDialog.getExistingDirectory(
            self, "Choose the folder that contains the experiment folders", start)
        if root:
            self._choose_folders(root)

    def _choose_folders(self, root) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            folders, truncated = folder_scan.scan(root)
        finally:
            QApplication.restoreOverrideCursor()
        if not folders:
            QMessageBox.warning(self, "No images", f"No folders with supported images were found in\n{root}")
            return
        open_folders = [f.path for f in folders if self.session.find_analysis(f.path) is not None]
        dialog = OpenFoldersDialog(root, folders, open_folders, truncated, self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            chosen = dialog.selected()
        finally:
            dialog.deleteLater()
        if chosen and self._add_analyses(chosen):
            self._remember_recent("folder", root)

    def _add_analyses(self, paths) -> bool:
        """Add folders / projects as analyses (nothing is decoded) and open the first new one."""
        if not self._workspace_ready():
            return False
        before = len(self.session.analyses)
        indices, error = self._run_workspace(self.session.add_analyses, list(paths))
        if error is not None:
            QMessageBox.critical(self, "Could not add the folders", str(error))
            return False
        added = sum(1 for index in indices if index >= before)
        self.statusBar().showMessage(
            f"Added {added} {'analysis' if added == 1 else 'analyses'}." if added
            else "Those analyses are open already.", 5000)
        if indices[0] != self.session.active_analysis:
            self._switch_analysis(indices[0])
        return True

    def _save_analysis(self, index: int) -> bool:
        """Save one analysis (the active one, or another without switching to it)."""
        if index == self.session.active_analysis:
            return self._save_project()
        try:
            written = self.session.save_analysis(self._analysis_ref(index))
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self.statusBar().showMessage(f"Saved project {written}", 6000)
        return True

    def _save_analysis_as(self, index: int) -> bool:
        if index == self.session.active_analysis:
            return self._save_project_as()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", self.session.default_project_path(index),
            f"ECM Tracker project (*{project_io.SUFFIX})")
        if not path:
            return False
        try:
            written = self.session.save_analysis(self._analysis_ref(index), path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._remember_recent("project", written)
        self.statusBar().showMessage(f"Saved project {written}", 6000)
        return True

    def _save_all(self) -> bool:
        """Save every analysis with unsaved changes; True if all of them were saved."""
        if self.scripting.busy or self.session.busy:
            return False
        self._cancel_roi_definition()  # a half-drawn ROI must not be saved
        try:
            written = self.session.save_all_projects()
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self.statusBar().showMessage(
            f"Saved {len(written)} {'project' if len(written) == 1 else 'projects'}." if written
            else "Nothing to save.", 5000)
        return True

    def _close_analysis(self, index=None) -> bool:
        """Close an analysis (default: the active one), asking about its unsaved changes."""
        active = self.session.active_analysis
        index = active if index is None else index
        if index is None or not self._workspace_ready():
            return False
        info = self.session.analyses[index]
        if info.unsaved:
            answer = QMessageBox.question(
                self, "Unsaved changes",
                f"Save the changes to {info.label} before closing it?\n\n"
                "Seed points, tracking and cleanup that are not saved will be lost.",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save)
            if answer == QMessageBox.StandardButton.Save:
                if not self._save_analysis(index):
                    return False
            elif answer != QMessageBox.StandardButton.Discard:
                return False
        _, error = self._run_workspace(self.session.close_analysis, self._analysis_ref(index))
        if error is not None and not isinstance(error, OperationCancelled):
            QMessageBox.critical(self, "Could not close the analysis", str(error))
            return False
        return error is None

    # ---- meta projects: saved lists of analyses -----------------------------
    def _open_meta_project(self) -> None:
        current = self.session.meta_project_path
        start = os.path.dirname(current) if current else self._default_meta_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Meta Project", start, f"ECM Tracker meta project (*{meta_project.SUFFIX})")
        if path:
            self._open_meta_project_file(path)

    def _open_meta_project_file(self, path) -> bool:
        """Open a meta project: its analyses are listed and the one that was active opens.
        Analyses that are not part of it are closed (asking about unsaved changes) or kept open,
        as the user chooses. True on success."""
        if not self._workspace_ready():
            return False
        try:
            closes = self.session.meta_project_closes(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could not open the meta project", f"{path}\n\n{exc}")
            return False
        keep_open = False
        if closes:
            choice = self._ask_close_others(path, closes)
            if choice is None:
                return False
            keep_open = choice == "keep"
            if not keep_open and not self._confirm_close_unsaved(closes):
                return False
        indices, error = self._run_workspace(self.session.open_meta_project, path,
                                             keep_open=keep_open)
        if error is not None:
            if not isinstance(error, OperationCancelled):
                QMessageBox.critical(self, "Could not open the meta project", f"{path}\n\n{error}")
            return False
        self._remember_recent_meta(path)
        name = os.path.basename(path)
        missing = self.session.meta_project_missing
        if missing:
            QMessageBox.warning(
                self, "Analyses not found",
                f"{len(missing)} of the analyses listed in {name} were not found:\n\n"
                + _listed(missing) + "\n\nThey stay in the meta project in case they come back (a disconnected drive).")
        if self.session.active_analysis is None:
            # The active one could not be opened: say why, offering its images without its project.
            failed = next((i for i in indices if self.session.analyses[i].error), None)
            if failed is not None:
                self._switch_analysis(failed)
        self.statusBar().showMessage(
            f"Opened meta project {name}: {len(indices)} "
            f"{'analysis' if len(indices) == 1 else 'analyses'}.", 6000)
        return True

    def _ask_close_others(self, path, indices):
        """Opening a meta project: the open analyses ``indices`` are not part of it. "close",
        "keep" (open next to its analyses) or None (cancel)."""
        infos = self.session.analyses
        count = "1 open analysis is" if len(indices) == 1 else f"{len(indices)} open analyses are"
        box = QMessageBox(
            QMessageBox.Icon.Question, "Open meta project",
            f"{count} not part of {os.path.basename(path)}:\n\n"
            + _listed([infos[i].label for i in indices])
            + "\n\nClose them, or keep them open next to the meta project's analyses?", parent=self)
        close = box.addButton("Close Them", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Keep Them Open", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(close)
        box.exec()
        clicked = box.clickedButton()
        return "close" if clicked is close else "keep" if clicked is keep else None

    def _confirm_close_unsaved(self, indices) -> bool:
        """Before analyses ``indices`` are closed: True to go ahead. With unsaved changes, asks
        Save / Discard / Cancel."""
        infos = self.session.analyses
        unsaved = [i for i in indices if infos[i].unsaved]
        if not unsaved:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes",
            "These analyses have unsaved changes:\n\n" + _listed([infos[i].label for i in unsaved])
            + "\n\nSave them before they are closed? Seed points, tracking and cleanup that are "
            "not saved will be lost.",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if answer == QMessageBox.StandardButton.Save:
            return all(self._save_analysis(i) for i in unsaved)
        return answer == QMessageBox.StandardButton.Discard

    def _save_meta_project(self) -> bool:
        """Save the list of open analyses to the current meta project (or ask where)."""
        path = self.session.meta_project_path
        return self._write_meta_project(path) if path else self._save_meta_project_as()

    def _save_meta_project_as(self) -> bool:
        if not self.session.analyses:
            return False
        default = self.session.meta_project_path or os.path.join(
            self._default_meta_dir(), self._default_meta_name() + meta_project.SUFFIX)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Meta Project As", default, f"ECM Tracker meta project (*{meta_project.SUFFIX})")
        return bool(path) and self._write_meta_project(path)

    def _default_meta_dir(self) -> str:
        """Where a new meta project goes: the folder that holds the analyses' folders."""
        folders = [os.path.abspath(info.folder) for info in self.session.analyses if info.folder]
        if not folders:
            return ""
        try:
            common = os.path.commonpath(folders)
        except ValueError:  # different drives
            common = folders[0]
        if any(os.path.normcase(common) == os.path.normcase(f) for f in folders):
            common = os.path.dirname(common)  # one folder (or one inside another): its parent
        return common

    def _default_meta_name(self) -> str:
        directory = self._default_meta_dir()
        return os.path.basename(os.path.normpath(directory)) if directory else "analyses"

    def _write_meta_project(self, path) -> bool:
        if not self._workspace_ready():
            return False
        unsaved = [info for info in self.session.analyses if info.unsaved]
        if unsaved:
            count = "1 analysis has" if len(unsaved) == 1 else f"{len(unsaved)} analyses have"
            answer = QMessageBox.question(
                self, "Unsaved changes",
                f"{count} unsaved changes. Save them too, so the meta project opens them as they "
                "are now?\n\nThe meta project only lists the analyses; each one keeps its work in "
                "its own project file.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer == QMessageBox.StandardButton.Yes and not self._save_all():
                return False
        try:
            written = self.session.save_meta_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self._remember_recent_meta(written)
        left_out = sum(1 for info in self.session.analyses if info.pair and not info.project_path)
        self.statusBar().showMessage(
            f"Saved meta project {written}"
            + (f" ({left_out} unsaved image {'pair' if left_out == 1 else 'pairs'} left out)"
               if left_out else ""), 6000)
        return True

    def _update_meta_project_on_quit(self) -> bool:
        """When the window closes: the current meta project remembers the active analysis (so
        it continues there) and, if the user agrees, analyses added or closed since. False to
        cancel closing."""
        path = self.session.meta_project_path
        if path is None or not self.session.analyses or not os.path.isfile(path):
            return True
        if self.session.meta_project_changed:
            answer = QMessageBox.question(
                self, "Meta project",
                f"Analyses were added or closed since {os.path.basename(path)} was opened.\n\n"
                "Update the meta project to list the analyses open now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer != QMessageBox.StandardButton.Yes:
                return True
        try:
            self.session.save_meta_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could not update the meta project", f"{path}\n\n{exc}")
        return True

    def _recent_meta(self) -> list:
        entries = (settings.get_section("recent_meta_projects") or {}).get("items", [])
        return [p for p in entries if isinstance(p, str)]

    def _set_recent_meta(self, entries) -> None:
        try:
            settings.update_section("recent_meta_projects", {"items": entries[:MAX_RECENT_META]})
        except OSError:
            pass  # the list is a convenience; never fail an open/save over it

    def _remember_recent_meta(self, path) -> None:
        path = os.path.abspath(path)
        self._set_recent_meta([path] + [p for p in self._recent_meta()
                                        if os.path.normcase(p) != os.path.normcase(path)])

    def _rebuild_recent_meta_menu(self) -> None:
        menu = self._recent_meta_menu
        menu.clear()
        entries = self._recent_meta()
        for number, path in enumerate(entries, start=1):
            name = os.path.splitext(os.path.basename(path))[0] or path
            action = menu.addAction(f"&{number % 10}  {name}")
            action.setToolTip(path)
            action.setStatusTip(path)
            action.triggered.connect(lambda _=False, p=path: self._open_recent_meta(p))
        if not entries:
            menu.addAction("No recent meta projects").setEnabled(False)
        else:
            menu.addSeparator()
            menu.addAction("Clear Recent Meta Projects", lambda: self._set_recent_meta([]))

    def _open_recent_meta(self, path) -> None:
        if not os.path.isfile(path):
            QMessageBox.warning(self, "Not found", f"{path}\n\nno longer exists. It was removed "
                                "from the recent meta projects.")
            self._set_recent_meta([p for p in self._recent_meta() if p != path])
            return
        self._open_meta_project_file(path)

    # ---- recent files & drag-and-drop -------------------------------------
    def _recent(self) -> list:
        entries = (settings.get_section("recent") or {}).get("items", [])
        return [e for e in entries if isinstance(e, dict) and e.get("kind") in RECENT_KINDS
                and isinstance(e.get("path"), str)]

    def _remember_recent(self, kind: str, path) -> None:
        if not path:
            return
        path = os.path.abspath(path)
        entries = [e for e in self._recent() if os.path.normcase(e["path"]) != os.path.normcase(path)]
        entries.insert(0, {"kind": kind, "path": path})
        try:
            settings.update_section("recent", {"items": entries[:MAX_RECENT]})
        except OSError:
            pass  # the list is a convenience; never fail an open/save over it

    def _rebuild_recent_menu(self) -> None:
        menu = self._recent_menu
        menu.clear()
        entries = self._recent()
        labels = {"project": "", "folder": "Folder: ", "pair_setup": "Pair: "}
        for number, entry in enumerate(entries, start=1):
            path = entry["path"]
            name = os.path.basename(os.path.normpath(path)) or path
            action = menu.addAction(f"&{number % 10}  {labels[entry['kind']]}{name}")
            action.setToolTip(path)
            action.setStatusTip(path)
            action.triggered.connect(lambda _=False, e=entry: self._open_recent(e["kind"], e["path"]))
        if not entries:
            menu.addAction("No recent items").setEnabled(False)
        else:
            menu.addSeparator()
            menu.addAction("Clear Recent", self._clear_recent)

    def _clear_recent(self) -> None:
        try:
            settings.update_section("recent", {"items": []})
        except OSError as exc:
            self.statusBar().showMessage(f"Could not clear the recent list: {exc}", 5000)

    def _open_recent(self, kind: str, path: str) -> None:
        if not os.path.exists(path):
            QMessageBox.warning(self, "Not found", f"{path}\n\nno longer exists. It was removed "
                                "from the recent list.")
            entries = [e for e in self._recent() if e["path"] != path]
            try:
                settings.update_section("recent", {"items": entries})
            except OSError:
                pass
            return
        self._open_path(kind, path)

    def _open_path(self, kind: str, payload) -> None:
        """Open what File → Open Recent or a drop names; everything but a tracker file opens as
        a new analysis (the open ones stay open)."""
        if kind == "trackers":
            self._load_trackers_file(payload)
        elif kind == "project":
            self._open_project_file(payload)
        elif kind == "folder":
            self._open_directory_path(payload)
        elif kind == "pair_setup":
            self._open_pair_setup_file(payload)
        elif kind == "meta_project":
            self._open_meta_project_file(payload)
        elif kind == "files":
            self._run_load(self.session.open_files, payload, new_analysis=True)
        elif kind == "analyses":
            usable = [p for p in payload if not os.path.isdir(p) or self._has_images(p)]
            if not usable:
                QMessageBox.warning(self, "No images", "None of the dropped folders contains supported images.")
            elif self._add_analyses(usable) and len(usable) < len(payload):
                skipped = len(payload) - len(usable)
                self.statusBar().showMessage(
                    f"Skipped {skipped} {'folder' if skipped == 1 else 'folders'} without images.", 6000)

    @staticmethod
    def _has_images(folder) -> bool:
        try:
            return bool(discover(folder))
        except OSError:
            return False

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        if paths and len(paths) == len(urls) and classify_drop(paths) is not None \
                and not self.scripting.busy:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        target = classify_drop(paths)
        if target is None or self.scripting.busy:
            event.ignore()
            return
        event.acceptProposedAction()
        # Leave the drag-and-drop event loop before any dialog opens.
        QTimer.singleShot(0, lambda: self._open_path(*target))

    # ---- sequence loading ----------------------------------------------
    def _open_directory(self) -> None:
        start = self.state.source_dir or ""
        directory = QFileDialog.getExistingDirectory(self, "Open Image Directory", start)
        if directory:
            self._open_directory_path(directory)

    def _open_directory_path(self, directory) -> None:
        """Open a folder of images as an analysis (with the project kept in it, if any). A
        folder without images of its own lists its image subfolders to choose from."""
        if self._has_images(directory):
            if self._open_analysis(directory):
                self._remember_recent("folder", directory)
        elif os.path.isdir(directory):
            self._choose_folders(directory)
        else:
            QMessageBox.warning(self, "Not found", f"{directory}\n\nis not a folder.")

    def _open_files(self) -> None:
        start = self.state.source_dir or ""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Images",
            start,
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not files:
            return
        if not discover(files):
            QMessageBox.warning(self, "No images", "No supported images were found.")
            return
        self._run_load(self.session.open_files, files, new_analysis=True)

    def _run_load(self, command, *args, **kwargs) -> bool:
        """Run a session loading command with the GUI's error reporting; True on success."""
        try:
            command(*args, **kwargs)
        except OperationCancelled:
            self.statusBar().showMessage("Image loading cancelled.", 4000)
            return False
        except (IOError, ValueError, RuntimeError, cv2.error) as exc:
            # RuntimeError: a second load was requested while the first is still validating
            # (the progress dialog only appears after a short delay, so the menu is reachable).
            QMessageBox.critical(self, "Load failed", str(exc))
            return False
        return True

    def load_sequence_from_paths(self, paths, source_dir) -> bool:
        """Public entry to load an explicit, pre-ordered image-path list.

        Order is preserved verbatim (``ImageSequence`` does not re-sort). The images replace the
        active analysis's (all downstream state is reset and ``sequence_changed`` emitted), so
        its unsaved work is asked about first (False if the user cancels). Used by loader plugins
        that order frames by an acquisition log rather than by filename."""
        if not self._confirm_unsaved("loading other images"):
            return False
        return self._load_paths(paths, source_dir)

    def _load_paths(self, paths, source_dir) -> bool:
        if not paths:
            QMessageBox.warning(self, "No images", "No supported images were found.")
            return False
        return self._run_load(self.session.load_sequence, list(paths), source_dir)

    def _validate_sequence(self, sequence) -> bool:
        """Decode/fingerprint a candidate sequence with GUI error reporting (no state change)."""
        return self._run_load(self.session.validate_sequence, sequence)

    def _load_sequence_candidate(self, sequence, source_dir, *, setup_path=None) -> bool:
        if not self._validate_sequence(sequence):
            return False
        self._commit_sequence(sequence, source_dir, setup_path=setup_path)
        return True

    def _commit_sequence(self, sequence, source_dir, *, setup_path=None, new_analysis=False) -> None:
        # Commit only after every frame has decoded and passed the common-shape check. A failed
        # candidate therefore leaves the existing project completely untouched.
        self.session.adopt_sequence(sequence, source_dir, setup_path=setup_path,
                                    new_analysis=new_analysis)

    @contextmanager
    def _progress_dialog(self, label: str, total: int, delay_ms: int):
        """Session progress handler: a cancellable, window-modal progress dialog. A script's
        Stop request cancels the operation too. Plugin windows not owned by the main window
        (e.g. the Affine Zone Tool) are outside the modality, so they are disabled for the run:
        a click there would change the state under the running command."""
        dialog = QProgressDialog(label, "Cancel", 0, total, self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(delay_ms)
        if delay_ms == 0:
            dialog.setValue(0)
        self._progress_depth += 1
        self.plugin_manager.set_windows_enabled(False)
        self._pause_tracker_lab()

        def progress(done, _total):
            dialog.setValue(done)
            QApplication.processEvents()
            return dialog.wasCanceled() or self.scripting.stop_requested

        try:
            yield progress
        finally:
            dialog.close()
            dialog.deleteLater()
            self._progress_depth -= 1
            if not self._progress_depth:
                self.plugin_manager.set_windows_enabled(not self._scripts_running)
                self._resume_tracker_lab()

    # ---- session change notifications -----------------------------------
    def _on_session_changing(self, kinds) -> None:
        """Before a session change: release UI bound to the state that is about to change."""
        if SEQUENCE in kinds:
            self._stop_playback()
            if self._normalization_dialog is not None:
                self._normalization_dialog.close()  # its region belongs to the old images
            if self._tracker_lab is not None:
                self._tracker_lab.close()  # its probes belong to the old images
        if self._tracker_lab is not None:
            self._tracker_lab.note_changing(kinds)
        if kinds & {SEQUENCE, RANGE}:
            self._teardown_session_ui()
            return
        if kinds - {FRAME, PARAMS, DISPLAY, PAIR, PROJECT, WORKSPACE, NORMALIZATION}:
            self._cancel_roi_definition(silent=True)
        if RESULT in kinds:
            if self._cleanup_dialog is not None:
                self._cleanup_dialog.close()  # bound to the old result's metrics
            self._preview_keep = None
            self.canvas.set_preview_mask(None)

    def _on_session_changed(self, kinds) -> None:
        """After a session command: refresh widgets, then notify plugins."""
        if SEQUENCE in kinds:
            self.canvas.reset_view()
        if kinds & {SEQUENCE, RANGE, FRAME}:
            self._sync_timeline()
        if kinds & {SEQUENCE, RANGE, RESULT, MASK}:
            self._update_timeline_quality()
        if self._normalization_dialog is not None:
            self._normalization_dialog.sync(kinds)  # its preview first: the canvas follows
        # A different image is shown: another frame, or the same one normalized differently
        # (the settings changed, or the reference frame they match to).
        if kinds & {SEQUENCE, FRAME, NORMALIZATION, RANGE}:
            self.canvas.refresh()
        else:
            self.canvas.update()  # overlays only
        self._update_window_title()  # project name and the unsaved-changes marker
        self._update_status()
        self._update_tool_states()
        if self._tracker_lab is not None:
            self._tracker_lab.sync(kinds)
        if kinds - {FRAME, DISPLAY}:
            self._refresh_analyses()  # the list, and the active row's counts and unsaved marker
        if SEQUENCE in kinds:
            self.signals.sequence_changed.emit()
        else:
            for kind, name in _KIND_SIGNALS:
                if kind in kinds:
                    getattr(self.signals, name).emit()
            if FRAME in kinds:
                self.signals.frame_changed.emit(self.state.current_index)
        if MASK in kinds:
            self._cleanup_preview()  # keep an open Cleanup dialog's counts current

    def set_scripts_running(self, running: bool) -> None:
        """Lock the window's controls — and the plugin windows — while console/editor code runs
        (it pumps events, and a click must not change state under the script)."""
        self._scripts_running = running
        if running:
            self._deactivate_point_tools()
            self._stop_playback()
        for widget in (self.menuBar(), self._toolbar, self.side_pane, self.canvas):
            widget.setEnabled(not running)
        self.timeline.set_frames_enabled(not running)  # its quick-script buttons follow the host
        for dialog in (self._cleanup_dialog, self._point_manager, self._normalization_dialog,
                       self._tracker_lab):
            if dialog is not None:
                dialog.setEnabled(not running)
        if running:
            self._pause_tracker_lab()
        else:
            self._resume_tracker_lab()
        for shortcut in (self._roi_escape, *self._roi_shape_shortcuts, self._play_shortcut):
            shortcut.setEnabled(not running)
        if not running:
            self._update_tool_states()  # e.g. the timeline stays disabled without a sequence
            self._update_window_title()
        self.plugin_manager.set_windows_enabled(not running and not self._progress_depth)

    def _plugin_warning(self, plugin_id: str, message: str) -> None:
        """A plugin engine reports a problem that did not stop its command."""
        record = next((r for r in self.plugin_manager.records() if r.plugin_id == plugin_id), None)
        title = record.name if record is not None else plugin_id
        if self.scripting.busy:  # never block a running script with a dialog: print to its output
            print(f"Warning ({title}): {message}", file=sys.stderr)
            return
        box = QMessageBox(QMessageBox.Icon.Warning, title, message, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setModal(False)
        box.show()

    def _open_image_pair(self) -> None:
        chooser = ImagePairDialog(self.state.source_dir or "", self)
        try:
            if chooser.exec() != QDialog.DialogCode.Accepted:
                return
            sequence = AlignedImagePairSequence(chooser.paths)
        finally:
            chooser.deleteLater()
        if self._validate_sequence(sequence):
            self._align_pair(sequence, editing=False)

    def _adjust_pair_alignment(self) -> None:
        sequence = self.state.sequence
        if isinstance(sequence, AlignedImagePairSequence):
            self._align_pair(sequence, editing=True)

    def _align_pair(self, sequence, *, editing) -> None:
        revision = self.state.revision
        try:
            dialog = PairAlignmentDialog(sequence, self)
            try:
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                alignment = dialog.alignment
            finally:
                dialog.deleteLater()  # Release the full-resolution preview images after closing.
            if self.state.revision != revision:
                self.statusBar().showMessage("Session changed while aligning. Reopen alignment to try again.", 5000)
                return
            if editing and alignment.same_geometry(sequence.alignment):
                if alignment != sequence.alignment:
                    self.session.set_pair_alignment(**_alignment_kwargs(alignment))
                return
            candidate = sequence.with_alignment(alignment)
            if not self._validate_sequence(candidate):
                return
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.critical(self, "Alignment failed", str(exc))
            return
        if self.state.revision != revision:
            self.statusBar().showMessage("Session changed while aligning. Reopen alignment to try again.", 5000)
            return
        if editing and (self.state.roi is not None or self.state.features is not None
                        or self.state.result is not None):
            answer = QMessageBox.question(
                self, "Apply changed alignment?",
                "Changing alignment clears the ROI, reference points, tracking, and cleanup history. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        # Confirmation runs a nested Qt event loop. Check again before discarding current work.
        if self.state.revision != revision:
            self.statusBar().showMessage("Session changed while aligning. Reopen alignment to try again.", 5000)
            return
        try:
            candidate.source_bgr(0)
            candidate.source_bgr(1)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.critical(self, "Alignment failed", str(exc))
            return
        setup_path = self.state.pair_setup_path if editing else None
        if self.session.busy:
            return  # another load runs (its progress dialog pumps events)
        try:
            self._commit_sequence(candidate, os.path.dirname(sequence.paths[0]), setup_path=setup_path,
                                  new_analysis=not editing)
        except (OSError, ValueError) as exc:  # the current analysis could not be stored
            QMessageBox.critical(self, "Alignment failed", str(exc))
            return
        if editing:
            self.session.record_command("session", "set_pair_alignment", **_alignment_kwargs(alignment))
        else:
            self.session.record_command("session", "open_image_pair", *candidate.paths,
                                        new_analysis=True, **_alignment_kwargs(alignment))
        self.statusBar().showMessage("Aligned pair loaded. Use File → Save Pair Setup to save this alignment.", 6000)

    def _open_pair_setup(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Pair Setup", self.state.source_dir or "",
            "Image pair setup (*.ecmpair.json)",
        )
        if path:
            self._open_pair_setup_file(path)

    def _open_pair_setup_file(self, path) -> None:
        try:
            self.session.open_pair_setup(path, new_analysis=True)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.critical(self, "Open pair setup failed", str(exc))
            return
        self._remember_recent("pair_setup", path)

    def _save_pair_setup(self) -> None:
        if not isinstance(self.state.sequence, AlignedImagePairSequence):
            return
        default = self.state.pair_setup_path or os.path.join(self.state.source_dir or "", "pair.ecmpair.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Pair Setup", default, "Image pair setup (*.ecmpair.json)",
        )
        if not path:
            return
        try:
            self.session.save_pair_setup(path)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.critical(self, "Save pair setup failed", str(exc))
            return
        self._remember_recent("pair_setup", self.state.pair_setup_path)
        self.statusBar().showMessage(f"Saved pair setup to {self.state.pair_setup_path}", 6000)

    def _update_window_title(self) -> None:
        """The project file (if any) and the loaded folder's full path; ``*`` marks unsaved work."""
        name = os.path.abspath(self.state.source_dir) if self.state.source_dir else None
        if isinstance(self.state.sequence, AlignedImagePairSequence):
            name = "Image Pair — " + " → ".join(os.path.basename(p) for p in self.state.sequence.paths)
        if name and self.state.project_path:
            name = f"{os.path.basename(self.state.project_path)} ({name})"
        # "[*]" is where Qt shows the modified marker.
        self.setWindowTitle(f"ECM Tracker - {name}[*]" if name else "ECM Tracker[*]")
        self.setWindowModified(self.session.has_unsaved_changes)

    # ---- left pane ------------------------------------------------------
    def _restore_pane_width(self) -> None:
        ui = settings.get_section("ui") or {}
        try:
            width = max(0, int(ui.get("left_pane_width", 280)))
        except (TypeError, ValueError):
            width = 280
        total = max(self.width(), width + 100)  # window not yet shown -> sane fallback
        self.splitter.setSizes([width, total - width])

    def closeEvent(self, event) -> None:
        if self.scripting.busy:
            self.scripting.request_stop()
            event.ignore()
            return
        if self.session.busy:
            # A command runs (its progress dialog pumps events, and an application-level quit,
            # e.g. Cmd+Q on macOS, is not blocked by it): cancel it there first.
            self.statusBar().showMessage("Cancel the running operation before closing.", 5000)
            event.ignore()
            return
        if (not self._confirm_quit() or not self._update_meta_project_on_quit()
                or not self.scripting.confirm_quit()):
            event.ignore()
            return
        self._stop_playback()
        if self._tracker_lab is not None:
            self._tracker_lab.close()  # ends its background run
        self.autosave.stop()  # a normal close: no recovery copy needed
        self.scripting.shutdown()
        sizes = self.splitter.sizes()
        if sizes:
            try:
                settings.update_section("ui", {"left_pane_width": int(sizes[0])})
            except OSError as exc:
                self.statusBar().showMessage(f"Could not save UI settings: {exc}", 5000)
        self.plugin_manager.shutdown()
        super().closeEvent(event)

    def _teardown_session_ui(self) -> None:
        """Release old-state UI before committing a replacement."""
        self._cancel_roi_definition(silent=True)
        self._deactivate_point_tools()
        self.canvas.clear_interaction()
        if self._cleanup_dialog is not None:
            self._cleanup_dialog.close()
        if self._point_manager is not None:
            self._point_manager.close()
        self._preview_keep = None
        self.canvas.set_preview_mask(None)

    # ---- timeline -------------------------------------------------------
    def _sync_timeline(self) -> None:
        """Show the session's frames on the timeline (its boxes enforce 0 <= ref <= last < total)."""
        s = self.state
        self.timeline.set_frames(s.total_images, s.reference_index, s.last_index, s.current_index)

    def _update_timeline_quality(self) -> None:
        result = self.state.result
        quality = None if result is None else frame_quality(result, self.state.active_mask)
        self.timeline.set_quality(quality)

    def _on_timeline_frame(self, value: int) -> None:
        """The user scrubbed the timeline or typed a frame: that pauses playback."""
        self._stop_playback()
        if self.state.has_sequence and value != self.state.current_index:
            self._on_current_changed(value)

    def _on_range_edited(self, reference: int, last: int) -> None:
        """The user moved a range bracket or typed a bound: confirm what it discards, then apply."""
        self._stop_playback()
        s = self.state
        if not s.has_sequence or (reference, last) == (s.reference_index, s.last_index):
            self._sync_timeline()
            return
        if self._confirm_range_change(reference != s.reference_index):
            self.set_frame_range(reference, last)
        self._sync_timeline()  # show the session's range, also when cancelled or clamped

    def _confirm_range_change(self, reference_moves: bool) -> bool:
        """Ask before a range change discards work: the tracking result (any change) and, when the
        reference moves, the ROI and seed points (they are defined on the reference frame)."""
        s = self.state
        losses = []
        if s.result is not None:
            losses.append("the tracking result and its cleanup")
        if reference_moves:
            n_seeds = 0 if s.features is None else len(s.features)
            if s.roi is not None and n_seeds:
                losses.append(f"the ROI and {n_seeds} seed points (they belong to the reference frame)")
            elif s.roi is not None:
                losses.append("the ROI (it belongs to the reference frame)")
            elif n_seeds:
                losses.append(f"{n_seeds} seed points (they belong to the reference frame)")
        if not losses:
            return True
        answer = QMessageBox.question(
            self, "Change the frame range?",
            "Changing the frame range discards " + " and ".join(losses) + ". Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _toggle_playback(self) -> None:
        if self._play_timer.isActive():
            self._stop_playback()
        elif self.state.has_sequence and self.state.total_images > 1:
            low, high = self._playback_bounds()
            if not low <= self.state.current_index < high:
                self._go_to_frame(low)  # start over from the beginning
            self.timeline.set_playing(True)
            self._play_timer.start(self._play_interval())

    def _stop_playback(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        self.timeline.set_playing(False)

    def _playback_bounds(self):
        """Play the tracked range when the current frame is in it, else the whole sequence."""
        s = self.state
        if s.current_in_range and s.reference_index < s.last_index:
            return s.reference_index, s.last_index
        return 0, s.total_images - 1

    def _play_interval(self) -> int:
        return max(1, round(1000 / self.timeline.frames_per_second()))

    def _play_step(self) -> None:
        if not self.state.has_sequence:
            self._stop_playback()
            return
        low, high = self._playback_bounds()
        target = self.state.current_index + 1
        if target > high:
            if not self.timeline.loops():
                self._stop_playback()
                return
            target = low
        self._go_to_frame(target)
        if self.state.current_index == target:  # a frame that fails to load stops playback
            self._play_timer.start(self._play_interval())

    # ---- frame navigation -----------------------------------------------
    def _on_current_changed(self, value: int) -> None:
        previous = self.state.current_index
        try:
            self.session.set_current_frame(value)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            # The canvas could not decode the frame; it still shows `previous`.
            self._stop_playback()
            self.state.set_current(previous)
            self._sync_timeline()
            self._update_status()
            self._update_tool_states()
            QMessageBox.critical(self, "Frame load failed", str(exc))

    def set_frame_range(self, reference: int, last: int) -> None:
        """Commit the final range once. Component notifications observe the complete change."""
        if not self.state.has_sequence:
            return
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (reference, last)):
            raise ValueError("Frame indices must be integers")
        reference = max(0, min(int(reference), self.state.total_images - 1))
        last = max(reference, min(int(last), self.state.total_images - 1))
        self.session.set_frame_range(reference, last)  # no-op if unchanged

    def _go_to_frame(self, global_index: int) -> None:
        """Move Current to ``global_index`` (clamped), driving the same refresh
        path as the timeline."""
        if not self.state.has_sequence:
            return
        target = max(0, min(global_index, self.state.total_images - 1))
        self._on_current_changed(target)  # session -> timeline + canvas + status + tools + signal

    def _set_reference_frame(self, global_index: int) -> None:
        self.set_frame_range(min(global_index, self.state.last_index), self.state.last_index)

    def _set_last_frame(self, global_index: int) -> None:
        self.set_frame_range(self.state.reference_index, global_index)

    # ---- ROI ------------------------------------------------------------
    def _on_pan_tool_toggled(self, checked: bool) -> None:
        self.canvas.set_pan_tool(checked)
        if checked:
            self._deactivate_point_tools()
            self._cancel_roi_definition()

    # ---- point editing tools -------------------------------------------
    def _on_add_points_toggled(self, checked: bool) -> None:
        self._on_point_tool_toggled(self.add_points_action, AddPointsTool, checked)

    def _on_delete_points_toggled(self, checked: bool) -> None:
        self._on_point_tool_toggled(self.delete_points_action, DeletePointsTool, checked)

    def _on_point_tool_toggled(self, action, tool_cls, checked: bool) -> None:
        """Drive a point tool from its QAction's checked state (the single source of truth).

        On activate, deactivate every competing tool (the other point tool, Pan, an in-progress ROI
        definition) under a reentrancy guard, then install the canvas interaction. On deactivate,
        drop the interaction. Cascaded ``setChecked(False)`` calls re-enter the point-tool handlers,
        but only ever on the deactivate path, so this cannot recurse.
        """
        if checked:
            self._stop_playback()  # the tools work on one frame; playing on would drop them
            if not self._activating_point_tool:
                self._activating_point_tool = True
                try:
                    sibling = (
                        self.delete_points_action
                        if action is self.add_points_action
                        else self.add_points_action
                    )
                    sibling.setChecked(False)            # tears down its interaction first
                    self.pan_tool_action.setChecked(False)
                    self._cancel_roi_definition()        # no-op unless mid-definition
                finally:
                    self._activating_point_tool = False
            self.canvas.set_interaction(tool_cls(self))
            self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        else:
            # Only clear if THIS family owns the current interaction (guards a foreign handler, e.g.
            # an ROI tool or plugin, that may have replaced ours).
            if isinstance(self.canvas._interaction, (AddPointsTool, DeletePointsTool)):
                self.canvas.clear_interaction()
                self._restore_point_manager_interaction()
            self.canvas.unsetCursor()

    def _restore_point_manager_interaction(self) -> None:
        """Hand the canvas back to an open Point Manager once a tool has released it, so clicking
        points keeps selecting rows after an ROI definition or Add/Delete session."""
        dialog = self._point_manager
        if dialog is not None and self.canvas._interaction is None:
            self.canvas.set_interaction(PointSelectInteraction(dialog))
        elif self._normalization_dialog is not None:
            self._normalization_dialog.arm()  # its region tool, if the canvas is free now

    def release_canvas_tools(self) -> None:
        """Stand down the window's own canvas modes (Add / Delete points, Pan, an ROI being
        defined), so another tool can have the mouse."""
        self._deactivate_point_tools()
        if self.pan_tool_action.isChecked():
            self.pan_tool_action.setChecked(False)
        self._cancel_roi_definition()

    def _deactivate_point_tool(self, action) -> None:
        """Uncheck one point tool (its toggled handler clears the interaction). Guarded so the
        cascade stays pure teardown."""
        self._activating_point_tool = True
        try:
            action.setChecked(False)
        finally:
            self._activating_point_tool = False

    def _deactivate_point_tools(self) -> None:
        self._deactivate_point_tool(self.add_points_action)
        self._deactivate_point_tool(self.delete_points_action)

    def _begin_roi_on_reference(self, shape: str) -> None:
        """Jump to the reference frame, then start defining an ROI of ``shape``.

        Bound to the n/r/c window shortcuts (n-gon / rectangle / circle)."""
        if not self.state.has_sequence:
            return
        self._stop_playback()
        self._go_to_frame(self.state.reference_index)
        self._begin_roi_definition(shape)

    def _begin_roi_definition(self, shape: str) -> None:
        """Start defining an ROI of the given shape on the reference frame."""
        self._stop_playback()  # playing on would leave the reference frame and cancel it
        if not (self.state.has_sequence and self.state.on_reference_frame):
            return
        if self.pan_tool_action.isChecked():
            self.pan_tool_action.setChecked(False)
        self._deactivate_point_tools()
        if not self._confirm_discard_tracking():
            return
        self._cancel_roi_definition(silent=True)
        self._roi_before_definition = self.state.roi
        self.state.roi = ROI()
        self.define_roi_action.setChecked(True)
        if shape == "ngon":
            self.canvas.set_interaction(NGonTool(self))
            message = "Left-click to add points; right-click to close the ROI (Esc to cancel)."
        elif shape == "rectangle":
            self.canvas.set_interaction(RectangleTool(self))
            message = "Drag a rectangle from corner to corner (Esc to cancel)."
        else:  # circle
            self.canvas.set_interaction(CircleTool(self))
            message = "Press the center and drag out the radius (Esc to cancel)."
        self.statusBar().showMessage(message, 6000)
        self.canvas.update()
        self._update_tool_states()

    def _commit_interactive_roi(self, shape: str, args) -> None:
        """Finalize an ROI built by a drag tool: ``shape`` is "rectangle" (x0, y0, x1, y1) or
        "circle" (cx, cy, radius), in image coordinates."""
        command = self.session.set_roi_rectangle if shape == "rectangle" else self.session.set_roi_circle
        self._finish_roi_definition(command, *(snap(v) for v in args))

    def _finish_roi_definition(self, command=None, *args) -> None:
        """Shared completion for every ROI tool: drop the interaction, then commit the shape
        through the session (one recorded command). Without ``command`` (the N-Gon tool), the
        closed polygon in ``state.roi`` is committed."""
        if command is None:
            command, args = self.session.set_roi, ([(snap(x), snap(y)) for x, y in self.state.roi.corners],)
        previous = self._roi_before_definition
        self._roi_before_definition = None
        self.define_roi_action.setChecked(False)
        self.canvas.clear_interaction()
        self._restore_point_manager_interaction()
        try:
            command(*args)
        except ValueError as exc:
            self.state.roi = previous
            self.canvas.update()
            self._update_tool_states()
            QMessageBox.warning(self, "Invalid ROI", str(exc))
            return
        self.statusBar().showMessage("ROI complete.", 4000)

    def _cancel_roi_definition(self, silent: bool = False) -> None:
        """Abort an in-progress ROI definition (Esc, pan tool, or starting a new shape).

        No-op unless *we* are mid-definition. ``define_roi_action`` is checked only while an
        ROI is being defined, and ``begin_canvas_interaction`` unchecks it when a plugin takes
        over the canvas — so this never tears down a plugin's interaction. (Esc while a plugin
        is capturing canvas clicks must leave its handler intact.)
        """
        if not self.define_roi_action.isChecked():
            return
        self.canvas.clear_interaction()
        self._restore_point_manager_interaction()
        self.define_roi_action.setChecked(False)
        if self.state.roi is None or not self.state.roi.is_complete:
            # Nothing new was committed: keep the ROI that existed before this definition began.
            self.state.roi = self._roi_before_definition
        self._roi_before_definition = None
        self.canvas.update()
        if not silent:
            self.canvas.refresh()
            self._update_tool_states()

    def _clear_roi(self) -> None:
        if not self._confirm_discard_tracking():
            return
        self.canvas.clear_interaction()
        self._roi_before_definition = None
        if self.define_roi_action.isChecked():
            self.define_roi_action.setChecked(False)
        self._restore_point_manager_interaction()
        self.session.clear_roi()

    # ---- feature detection ---------------------------------------------
    def _apply_params(self, command, values: dict) -> None:
        """Commit a parameter dialog's values through the session (validated, observable by
        plugins/scripts, recorded) instead of poking ProjectState directly."""
        try:
            command(**values)
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid parameters", str(exc))

    def _open_corner_dialog(self) -> None:
        dialog = CornerDetectionDialog(self.state.shi_tomasi_params, self)
        if dialog.exec():
            self._apply_params(self.session.set_corner_params, dialog.values())
        dialog.deleteLater()

    def _open_grid_dialog(self) -> None:
        dialog = GridDialog(self.state.grid_params, self)
        if dialog.exec():
            self._apply_params(self.session.set_grid_params, dialog.values())
        dialog.deleteLater()

    def _open_tracker_dialog(self) -> None:
        param_sets = {a.id: self.state.tracking_params_for(a.id) for a in trackers.available()}
        dialog = TrackerDialog(self.state.tracking_method, param_sets, self,
                               workers=self.state.tracking_workers)
        if dialog.exec():
            method, values = dialog.values()
            self._apply_params(functools.partial(self.session.set_tracking_method, method), values)
            self.session.set_tracking_workers(dialog.workers.value())
        dialog.deleteLater()

    # ---- tracker lab ------------------------------------------------------
    def _open_tracker_lab(self) -> None:
        """Open the Tracker Lab tool window (or bring it to the front)."""
        if not self.state.has_sequence:
            return
        if self._tracker_lab is not None:
            self._tracker_lab.raise_()
            self._tracker_lab.activateWindow()
            return
        self._stop_playback()
        try:
            dialog = TrackerLabDialog(self)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            QMessageBox.critical(self, "Tracker Lab", str(exc))
            return
        dialog.applyRequested.connect(self._tracker_lab_apply)
        dialog.runRequested.connect(self._run_tracking)
        dialog.frameRequested.connect(self._on_timeline_frame)
        dialog.finished.connect(self._tracker_lab_closed)
        dialog.finished.connect(dialog.deleteLater)
        self._tracker_lab = dialog
        dialog.setEnabled(not self._scripts_running)
        if self._scripts_running or self._progress_depth:
            dialog.pause()
        dialog.show()

    def _tracker_lab_apply(self, method: str, params: dict) -> None:
        if self._scripts_running:
            return
        # Recorded as session.set_tracking_method('dic', subset_radius=15, ...).
        self._apply_params(functools.partial(self.session.set_tracking_method, method), params)

    def _tracker_lab_closed(self, _result=None) -> None:
        self._tracker_lab = None
        self._restore_point_manager_interaction()
        self.canvas.update()

    def _pause_tracker_lab(self) -> None:
        """No probes are tracked while the session itself works (a run, a script)."""
        if self._tracker_lab is not None:
            self._tracker_lab.pause()

    def _resume_tracker_lab(self) -> None:
        if (self._tracker_lab is not None and not self._scripts_running
                and not self._progress_depth):
            self._tracker_lab.resume()

    def _open_display_dialog(self) -> None:
        snapshot = dict(self.state.display_params)

        def _apply(values: dict) -> None:
            self._apply_params(self.session.set_display_params, values)  # DISPLAY -> repaint

        dialog = DisplayDialog(snapshot, _apply, self)
        if dialog.exec():
            self._apply_params(self.session.set_display_params, dialog.values())
        else:
            self._apply_params(self.session.set_display_params, snapshot)
        dialog.deleteLater()
        self.canvas.update()

    # ---- help -----------------------------------------------------------
    def _open_help(self) -> None:
        help_path = os.path.join(os.path.dirname(__file__), "help.html")
        QDesktopServices.openUrl(QUrl.fromLocalFile(help_path))

    def _open_about(self) -> None:
        QMessageBox.about(
            self,
            "About ECM Tracker",
            "<h3>ECM Tracker</h3>"
            "<p>Version 0.1</p>"
            "<p>Image-feature tracking for frame sequences.</p>"
            "<p>&copy; 2026 Senecell AG</p>"
            "<p>Licensed under the "
            "<a href=\"https://polyformproject.org/licenses/noncommercial/1.0.0/\">"
            "PolyForm Noncommercial License 1.0.0</a>.</p>",
        )

    def _detect_shi_tomasi(self) -> None:
        if not self._roi_ready() or not self._confirm_discard_tracking():
            return
        # Pass every parameter explicitly so a recorded macro replays without saved preferences.
        self._run_detection(self.session.detect_corners, self.state.shi_tomasi_params)

    def _detect_grid(self) -> None:
        if not self._roi_ready() or not self._confirm_discard_tracking():
            return
        self._run_detection(self.session.detect_grid, self.state.grid_params)

    def _run_detection(self, command, params) -> None:
        try:
            n = command(**params)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            QMessageBox.critical(self, "Detection failed", str(exc))
            return
        self.statusBar().showMessage(f"Detected {n} feature points.", 4000)

    def _roi_ready(self) -> bool:
        return (
            self.state.has_sequence
            and self.state.roi is not None
            and self.state.roi.is_complete
        )

    # ---- tracking -------------------------------------------------------
    def _run_tracking(self) -> None:
        feats = self.state.features
        if feats is None or len(feats) == 0:
            return
        # The session discards a result whose inputs changed during tracking, and its RESULT
        # change closes a Cleanup dialog / undo history bound to the previous result.
        try:
            result = self.session.track(method=self.state.tracking_method, **self.state.tracking_params)
        except StaleResultError:
            self.statusBar().showMessage("Tracking inputs changed; discarded the stale result.", 5000)
            return
        except OperationCancelled:
            self.statusBar().showMessage("Tracking cancelled.", 4000)
            return
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            QMessageBox.critical(self, "Tracking failed", str(exc))
            return
        message = f"Tracked {result.n_points} points over {result.n_frames} frames."
        found = int(result.recovered_fw.sum())
        if found:
            points = int(result.recovered_fw.any(axis=0).sum())
            message += (f" Recovered {found} position{'s' if found != 1 else ''} of "
                        f"{points} lost point{'s' if points != 1 else ''}.")
        self.statusBar().showMessage(message, 6000 if found else 4000)

    def _on_clear_tracking_clicked(self) -> None:
        self._confirm_discard_tracking()

    def _confirm_discard_tracking(self) -> bool:
        """True if there is no result, or the user agrees to discard it (which clears it)."""
        if self.state.result is None:
            return True
        resp = QMessageBox.question(
            self,
            "Discard tracking?",
            "This will discard the existing tracking result. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if resp == QMessageBox.StandardButton.Yes:
            self._clear_tracking()
            return True
        return False

    def _clear_tracking(self) -> None:
        self.session.clear_tracking()

    # ---- intensity normalization ----------------------------------------
    def _open_normalization(self) -> None:
        """Open the Normalize Intensity tool window (or bring it to the front)."""
        self._update_tool_states()  # the toolbar button shows the applied state, not the click
        if not self.state.has_sequence:
            return
        if self._normalization_dialog is not None:
            self._normalization_dialog.raise_()
            self._normalization_dialog.activateWindow()
            return
        self._stop_playback()
        try:
            dialog = NormalizationDialog(self)
        except (OSError, ValueError, IndexError, cv2.error) as exc:
            QMessageBox.critical(self, "Normalize Intensity", str(exc))
            return
        dialog.applyRequested.connect(self._normalization_apply)
        dialog.removeRequested.connect(self._normalization_remove)
        dialog.frameRequested.connect(self._on_timeline_frame)
        dialog.finished.connect(self._normalization_closed)
        dialog.finished.connect(dialog.deleteLater)
        self._normalization_dialog = dialog
        dialog.setEnabled(not self._scripts_running)
        dialog.show()
        if self.state.normalization is None:
            self.statusBar().showMessage(
                "Drag a rectangle over the area whose brightness should stay constant.", 8000)

    def _normalization_apply(self, normalization) -> None:
        if self._scripts_running:
            return
        try:
            # Recorded as session.set_normalization((x, y, w, h), 'linear', ...).
            self.session.set_normalization(
                normalization.region, normalization.method, strength=normalization.strength,
                low=normalization.low, high=normalization.high)
        except (OSError, TypeError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "Normalize Intensity", str(exc))
            return
        message = "Intensity normalization applied."
        if self.state.normalization_stale:
            message += " Run the tracking again to track with it."
        self.statusBar().showMessage(message, 8000)

    def _normalization_remove(self) -> None:
        if self._scripts_running:
            return
        try:
            self.session.clear_normalization()
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "Normalize Intensity", str(exc))
            return
        if self._normalization_dialog is not None:
            self._normalization_dialog.close()
        self.statusBar().showMessage(
            "Intensity normalization removed: the original images are used.", 8000)

    def _normalization_closed(self, _result=None) -> None:
        self._normalization_dialog = None
        self._restore_point_manager_interaction()
        self.canvas.update()
        self._update_tool_states()

    # ---- cleanup --------------------------------------------------------
    def _open_cleanup(self) -> None:
        if self.state.result is None:
            return
        if self._cleanup_dialog is not None:
            self._cleanup_dialog.raise_()
            self._cleanup_dialog.activateWindow()
            return
        self._cleanup_metrics = self.session.metrics()
        saved = settings.get_section("cleanup")
        defaults = thresholds_from_dict(saved) if saved else None
        dialog = CleanupDialog(self._cleanup_metrics, defaults, self)
        dialog.thresholdsChanged.connect(self._cleanup_preview)
        dialog.applyRequested.connect(self._cleanup_apply)
        dialog.removeIncompleteRequested.connect(self._cleanup_remove_incomplete)
        dialog.undoRequested.connect(self._cleanup_undo)
        dialog.finished.connect(self._cleanup_closed)
        dialog.finished.connect(dialog.deleteLater)
        self._cleanup_dialog = dialog
        self._cleanup_preview()
        dialog.setEnabled(not self._scripts_running)
        dialog.show()

    def _cleanup_preview(self) -> None:
        if self._cleanup_dialog is None or self.state.active_mask is None:
            return
        keep = build_mask(self._cleanup_metrics, self._cleanup_dialog.thresholds())
        self._preview_keep = keep
        self.canvas.set_preview_mask(keep)
        self._cleanup_dialog.update_preview(self.state.active_mask, keep, bool(self.state.undo_stack))

    def apply_keep_mask(self, keep) -> None:
        """Filter the active point set by a full-length ``(P,)`` bool keep-mask, undoably.

        Shared by the Cleanup dialog and the plugin API (``PluginContext.apply_keep_mask``):
        snapshots the current mask onto the undo stack, ANDs in ``keep`` (so points only ever
        leave the active set), refreshes, and emits ``mask_changed``. No-op without a result."""
        self.session.apply_keep_mask(keep)

    def _cleanup_apply(self) -> None:
        if self._scripts_running:
            return
        self._cleanup_preview()  # Apply current controls, never a cached preview.
        if self._preview_keep is None or self._cleanup_dialog is None:
            return
        # Recorded as e.g. session.cleanup(fb_mean=0.5, drop_left_image=True).
        self.session.cleanup(**filters_from_thresholds(self._cleanup_dialog.thresholds()))

    def _cleanup_remove_incomplete(self) -> None:
        if self._scripts_running:
            return
        # Recorded as session.cleanup(fw_failures=0, bw_failures=0).
        self.session.cleanup(**COMPLETE_TRACK_FILTERS)

    def _cleanup_undo(self) -> None:
        if self._scripts_running or not self.state.undo_stack:
            return
        self.session.undo_cleanup()

    def _cleanup_closed(self, _result=None) -> None:
        self._cleanup_dialog = None
        self._cleanup_metrics = None
        self._preview_keep = None
        self.canvas.set_preview_mask(None)
        self.canvas.refresh()
        self._update_tool_states()

    # ---- point manager --------------------------------------------------
    def _open_point_manager(self) -> None:
        has_seed = self.state.features is not None and len(self.state.features) > 0
        if not (has_seed or self.state.result is not None):
            return
        if self._point_manager is not None:
            self._point_manager.raise_()
            self._point_manager.activateWindow()
            return
        # Stand down conflicting canvas modes so our selection interaction owns the slot.
        self.release_canvas_tools()
        if self._normalization_dialog is not None:
            self._normalization_dialog.disarm()
        if self._tracker_lab is not None:
            self._tracker_lab.disarm(restore=False)  # the Point Manager takes the canvas now
        dialog = PointManagerDialog(self)
        dialog.deleteRequested.connect(self._point_manager_delete)
        dialog.finished.connect(self._point_manager_closed)
        dialog.finished.connect(dialog.deleteLater)
        # Reactive refresh: rebuild on any change to the point set or result mode.
        self.signals.mask_changed.connect(dialog.rebuild)
        self.signals.result_changed.connect(dialog.rebuild)
        self.signals.sequence_changed.connect(dialog.rebuild)
        self.signals.seeds_changed.connect(dialog.rebuild)
        self._point_manager = dialog
        self.canvas.add_overlay(dialog._paint_selected)
        self.canvas.set_interaction(PointSelectInteraction(dialog))
        dialog.rebuild()
        dialog.setEnabled(not self._scripts_running)
        dialog.show()

    def _point_manager_delete(self) -> None:
        dialog = self._point_manager
        if self._scripts_running or dialog is None:
            return
        indices = dialog.selected_point_indices()
        if not indices:
            return
        if self.state.result is not None:
            self.session.remove_points(indices)  # emits mask_changed -> dialog.rebuild
        elif self.state.features is not None:
            self.session.remove_seeds(indices)  # emits seeds_changed -> dialog.rebuild

    def _point_manager_closed(self, _result=None) -> None:
        dialog = self._point_manager
        self._point_manager = None
        if dialog is not None:
            for sig in (
                self.signals.mask_changed,
                self.signals.result_changed,
                self.signals.sequence_changed,
                self.signals.seeds_changed,
            ):
                try:
                    sig.disconnect(dialog.rebuild)
                except TypeError:
                    pass
            self.canvas.remove_overlay(dialog._paint_selected)
        # Only release the slot if we still own it (a tool may have reclaimed it while open).
        if isinstance(self.canvas._interaction, PointSelectInteraction):
            self.canvas.clear_interaction()
        self.canvas.update()

    # ---- export ---------------------------------------------------------
    def _export_target(self, default_name: str, caption: str, file_filter: str):
        """Shared export precondition + save dialog. Returns the chosen path, or ``None`` if
        there is nothing to export or the user cancelled."""
        if self.state.result is None or self.state.active_mask is None:
            return None
        if not self._can_export():
            QMessageBox.warning(
                self,
                "Nothing to export",
                "No active tracked points remain to export." if self._export_incomplete()
                else "No fully valid tracked points remain to export.",
            )
            return None
        default_path = os.path.join(self.state.source_dir or "", default_name)
        path, _ = QFileDialog.getSaveFileName(self, caption, default_path, file_filter)
        return path or None

    def _exportable_mask(self):
        """Active points that remained valid for every frame in the tracked range."""
        return self.session.exportable_mask()

    def _export_incomplete(self) -> bool:
        """Whether the coordinate exports also write points with invalid frames (as gaps)."""
        return self.export_incomplete_action.isChecked()

    def _can_export(self) -> bool:
        if self.state.result is None or self.state.active_mask is None:
            return False
        if self._export_incomplete():
            return bool(self.state.active_mask.any())
        mask = self._exportable_mask()
        return mask is not None and bool(mask.any())

    def _export_options(self) -> dict:
        """Keyword arguments of the coordinate exports (the default stays out of a macro)."""
        return {"complete_only": False} if self._export_incomplete() else {}

    def _export(self) -> None:
        path = self._export_target("coords.npy", "Export coordinates", "NumPy array (*.npy)")
        if path is None:
            return
        try:
            coords_path, seq_path, shape = self.session.export_npy(path, **self._export_options())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(
            f"Exported {shape[1]} points x {shape[0]} frames to "
            f"{os.path.basename(coords_path)} + {os.path.basename(seq_path)}",
            6000,
        )

    def _export_csv(self) -> None:
        path = self._export_target("coords.csv", "Export coordinates as CSV", "CSV file (*.csv)")
        if path is None:
            return
        try:
            csv_path, shape = self.session.export_csv(path, **self._export_options())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(
            f"Exported {shape[1]} points x {shape[0]} frames to "
            f"{os.path.basename(csv_path)}",
            6000,
        )

    def _export_strain(self) -> None:
        """Write the local strain of the active points, with the strain window of the Display
        dialog (automatic unless a radius is set there)."""
        if self.state.result is None or self.session.n_active < 2:
            return
        default_path = os.path.join(self.state.source_dir or "", "strain.npz")
        path, _ = QFileDialog.getSaveFileName(self, "Export strain field", default_path,
                                              "NumPy archive (*.npz)")
        if not path:
            return
        radius = self.state.display_params["strain_radius"] or None
        try:
            # An automatic radius is the command's default, so the macro stays short.
            written = (self.session.export_strain(path) if radius is None
                       else self.session.export_strain(path, radius=radius))
            field = self.session.strain(radius)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        frames, points = field.n_points.shape
        self.statusBar().showMessage(
            f"Exported the strain of {points} points x {frames} frames "
            f"(window radius {field.radius:.1f} px) to {os.path.basename(written)}",
            6000,
        )

    # ---- save / load trackers ------------------------------------------
    def save_trackers_to(self, path) -> str:
        """Write the current seeds + (optional) tracking result to ``path`` (a ``.npz``).

        The dialog-free save path shared by ``File -> Save Trackers`` and the plugin API
        (``PluginContext.save_trackers``). Raises ``ValueError`` if there are no reference
        points; lets ``OSError`` from the write propagate. Returns the written path."""
        return self.session.save_trackers(path)

    def load_trackers_from(self, path, *, expected_range=None):
        """Load a tracker ``.npz`` and overlay it onto the open sequence; return the bundle.

        The dialog-free load path shared by ``File -> Load Trackers`` and the plugin API
        (``PluginContext.load_trackers``). Raises ``ValueError`` if no sequence is open, the
        file can't be read, or its frame count doesn't match the open sequence."""
        if not self.state.has_sequence:
            raise ValueError("Open an image sequence before loading trackers.")
        bundle = self.session.load_trackers(path, expected_range=expected_range)
        s = self.state
        if bundle["has_result"]:
            msg = f"Loaded {s.result.n_points} points, tracked over {s.result.n_frames} frames."
        else:
            msg = f"Loaded {len(s.features)} reference points."
        if bundle.get("sequence_fingerprint") is None:
            msg += " Legacy v1 file: sequence identity could not be verified."
        self.statusBar().showMessage(msg, 6000)
        return bundle

    def _save_trackers(self) -> None:
        """Save the reference seed points and (if tracked) the full result to one .npz."""
        self._cancel_roi_definition()  # never save a half-drawn ROI in place of the real one
        s = self.state
        if not s.has_sequence or s.features is None or len(s.features) == 0:
            QMessageBox.warning(self, "Nothing to save", "Seed some reference points first.")
            return
        default_path = os.path.join(s.source_dir or "", "trackers.npz")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Trackers", default_path, "Tracker file (*.npz)"
        )
        if not path:
            return
        try:
            self.save_trackers_to(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        where = "with tracking" if s.result is not None else "reference points only"
        self.statusBar().showMessage(
            f"Saved trackers ({where}) to {os.path.basename(path)}", 6000
        )

    def _load_trackers(self) -> None:
        """Overlay a saved tracker file onto the open sequence (frame counts must match)."""
        if not self.state.has_sequence:
            QMessageBox.warning(
                self, "No sequence", "Open the image folder first, then load trackers onto it."
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Trackers", self.state.source_dir or "", "Tracker file (*.npz)"
        )
        if path:
            self._load_trackers_file(path)

    def _load_trackers_file(self, path) -> None:
        if not self.state.has_sequence:
            QMessageBox.warning(
                self, "No sequence", "Open the image folder first, then load trackers onto it."
            )
            return
        if self.state.features is not None or self.state.result is not None:
            resp = QMessageBox.question(
                self,
                "Replace current trackers?",
                "This will replace the current points and tracking with the loaded file. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if resp != QMessageBox.StandardButton.Yes:
                return
        try:
            self.load_trackers_from(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Load failed", str(exc))

    # ---- tool enablement ------------------------------------------------
    def _update_tool_states(self) -> None:
        if self.define_roi_action.isChecked() and not self.state.on_reference_frame:
            # Leaving the reference frame mid-definition: discard the partial ROI too, or the
            # half-placed N-Gon polyline is orphaned (kept painting, detection silently blocked
            # until the user Clears). silent=True avoids recursing back into _update_tool_states.
            # Done first so the enable states below reflect the restored ROI.
            self._cancel_roi_definition(silent=True)
        has = self.state.has_sequence
        is_pair = isinstance(self.state.sequence, AlignedImagePairSequence)
        self.save_pair_setup_action.setEnabled(is_pair)
        self.adjust_pair_action.setEnabled(is_pair)
        on_ref = self.state.on_reference_frame
        roi_ready = self._roi_ready()
        has_features = self.state.features is not None and len(self.state.features) > 0
        has_result = self.state.result is not None

        for action in (self.normalize_action, self.normalize_menu_action):
            action.setEnabled(has)
        self.normalize_action.setChecked(self.state.normalization is not None)
        self.define_roi_action.setEnabled(has and on_ref)
        self.clear_roi_action.setEnabled(has and self.state.roi is not None)
        self.detect_corners_action.setEnabled(roi_ready)
        self.detect_grid_action.setEnabled(roi_ready)
        # Add edits seed points (reference frame, pre-track); Delete also removes individual tracked
        # points once a result exists (current frame must be in the tracked range).
        pre_track_edit = has and on_ref and not has_result
        post_track_delete = has_result and self.state.current_in_range
        self.add_points_action.setEnabled(pre_track_edit)
        self.delete_points_action.setEnabled(pre_track_edit or post_track_delete)
        self.point_manager_action.setEnabled(has_features or has_result)
        for act in (self.add_points_action, self.delete_points_action):
            if act.isChecked() and not act.isEnabled():
                self._deactivate_point_tool(act)
        self.run_tracking_action.setEnabled(has_features)
        self.clear_tracking_action.setEnabled(has_result)
        self.cleanup_action.setEnabled(has_result)
        can_export = self._can_export()
        for action in (self.tracker_lab_action, self.tracker_lab_menu_action):
            action.setEnabled(has)
        self.export_action.setEnabled(can_export)
        self.export_toolbar_action.setEnabled(can_export)
        self.export_strain_action.setEnabled(has_result and self.session.n_active >= 2)
        # Save needs seed points; Load overlays onto any open sequence.
        self.save_trackers_action.setEnabled(has_features)
        self.load_trackers_action.setEnabled(has)

        # The range stays editable with a result: the timeline asks before discarding it. While
        # a script runs the whole timeline stays locked (set_scripts_running).
        self.timeline.set_frames_enabled(has and not self._scripts_running)
        self.save_project_action.setEnabled(has)
        self.save_project_as_action.setEnabled(has)

        self.go_reference_action.setEnabled(has)
        self.go_last_action.setEnabled(has)
        self.prev_frame_action.setEnabled(has and self.state.current_index > 0)
        self.next_frame_action.setEnabled(
            has and self.state.current_index < self.state.total_images - 1
        )

    # ---- status ---------------------------------------------------------
    def _update_status(self) -> None:
        if not self.state.has_sequence:
            self._status_label.setText("No sequence loaded — File → Open Directory or Open Image Pair.")
            return
        s = self.state
        if s.current_in_range:
            cut = f"cut {s.global_to_cut(s.current_index)}"
        else:
            cut = "out of range"
        pair_status = ""
        if isinstance(s.sequence, AlignedImagePairSequence):
            dx, dy = s.sequence.translation
            # Dimensions are already validated/cached; do not reread source files just for status.
            h, w = s.sequence.frame_shape[:2]
            alignment = s.sequence.alignment
            mode = {"translation": "translation", "scale": "uniform scale", "affine": "affine"}[alignment.mode]
            rotation = f" · {alignment.angle_degrees:+.2f}°" if alignment.rotation_enabled else ""
            pair_status = (f"  |  Pair {mode} ({dx:+g}, {dy:+g}) px{rotation} · "
                           f"{w} × {h} px · aligned coordinates")
        normalized = ""
        if s.normalization is not None:
            normalized = f"  |  normalized: {METHOD_LABELS[s.normalization.method].lower()}"
            if s.normalization_stale:
                normalized += " (tracked before it)"
        self._status_label.setText(
            f"Frame {s.current_index + 1}/{s.total_images} ({cut})  |  "
            f"reference {s.reference_index}  last {s.last_index}  "
            f"({s.n_cut} frames in range){pair_status}{normalized}"
        )
