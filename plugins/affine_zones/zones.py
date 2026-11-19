"""Affine Zone Tool window: drawing and editing zones, the zone table, RANSAC cleaning and plots.

A view over :class:`~.engine.AffineZonesEngine` (``session.plugin("affine_zones")``): every action
(add / reshape / delete / recolor zones, RANSAC, export) is an engine command, so it is scriptable
and recorded in macros; the window only draws, collects mouse and keyboard input and holds view
choices (the "include alignment" checkbox and the RANSAC parameters, remembered as preferences
and passed explicitly to the engine).

Two canvas modes, both on the reference frame (zones are defined there):

* **Draw** (D): click vertices, or drag a rectangle. Enter, a right-click or a click on the first
  vertex closes the shape and drawing goes on with the next zone; Backspace removes the last
  vertex, Esc drops the shape (a second Esc stops drawing).
* **Edit** (E): click a zone to select it, drag a vertex or the whole zone, drag an edge's middle
  handle to add a vertex, right-click a vertex to remove it, Delete removes the zone.

Zone edits made in the window are undoable (Ctrl+Z / Ctrl+Y): an undo issues the inverse engine
commands, so a recorded macro holds exactly what happened. Away from the reference frame each
zone's outline is carried along by its own affine fit, so it follows the material.

The Qt-free math (``Zone``, ``fit_zone_deformation``, ``fit_zone_affine`` …) lives in
:mod:`.engine` and is re-exported here.
"""
import math
import os
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.plugins import CanvasInteraction
from app.plugins.analysis import principal_stretches

from .engine import (  # noqa: F401 -- re-exported: the Qt-free helpers used to live here
    MIN_ZONE_POINTS,
    PALETTE,
    Zone,
    _ransac_affine,
    default_zone_color,
    fit_zone_affine,
    fit_zone_deformation,
    next_zone_color,
    points_in_polygon,
)
from .icons import icon

OUTLIER_COLOR = QColor(255, 60, 60)
HIT_RADIUS = 8.0        # screen px: how close a click must be to a vertex / handle
DRAG_THRESHOLD = 4.0    # screen px: a press that moves less than this is a click
MAX_UNDO = 100

# Table columns (λ1 stays column 3: other tools and tests read it there)
COL_ZONE, COL_COLOR, COL_PTS, COL_L1, COL_L2, COL_ANGLE, COL_AREA = range(7)

_QSS = """
QToolButton#azTool {
    padding: 4px 8px; border: 1px solid #d6dade; border-radius: 6px; background: #ffffff;
}
QToolButton#azTool:hover { background: #f3f6fb; border-color: #c3cad3; }
QToolButton#azTool:checked { background: #e8f0fe; border-color: #2563eb; color: #1d4ed8; }
QToolButton#azTool:disabled { color: #b3b9c0; border-color: #e3e6ea; }
QLabel#azCaption { color: #9aa1aa; font-size: 10px; font-weight: 700; letter-spacing: 1px; }
QLabel#azHint { color: #6b727a; }
QFrame#azBanner { background: #fff8e6; border: 1px solid #f1d58a; border-radius: 6px; }
QFrame#azBanner QLabel { color: #5c4500; background: transparent; }
"""


def _snap(value: float) -> float:
    """Round a mouse coordinate to 0.01 px *before* it is applied, so a recorded macro holds
    exactly the value the window used."""
    return round(float(value), 2)


def _snap_polygon(vertices):
    return [(_snap(x), _snap(y)) for x, y in vertices]


def _polygon_area(polygon) -> float:
    a = np.asarray(polygon, dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _contains(polygon, x: float, y: float) -> bool:
    """Even-odd point-in-polygon test (a handful of vertices: plain Python is fastest)."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _qpolygon(points) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def _cosmetic(color, width, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(QColor(color), width)
    pen.setCosmetic(True)  # width in screen px whatever the zoom
    pen.setStyle(style)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _image_transform(ctx) -> QTransform:
    """The canvas's image → screen map (a scale and a translation), for painting in image space."""
    o = ctx.image_to_screen(0.0, 0.0)
    ex = ctx.image_to_screen(1.0, 0.0)
    ey = ctx.image_to_screen(0.0, 1.0)
    return QTransform(ex.x() - o.x(), ex.y() - o.y(), ey.x() - o.x(), ey.y() - o.y(), o.x(), o.y())


def _axis_angle(v) -> float:
    """Direction of an axis (±v) in degrees from the image +x axis, in (-90, 90]; NaN if undefined."""
    if not np.all(np.isfinite(v)):
        return float("nan")
    angle = math.degrees(math.atan2(float(v[1]), float(v[0])))
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return angle


_swatches: dict = {}


def _swatch(color: str) -> QIcon:
    if color not in _swatches:
        pixmap = QPixmap(28, 16)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(0, 0, 0, 60), 1))
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(QRectF(1.5, 1.5, 25, 13), 4, 4)
        painter.end()
        _swatches[color] = QIcon(pixmap)
    return _swatches[color]


# ---------------------------------------------------------------------------------- canvas tools
class _ZoneTool(CanvasInteraction):
    """Shared base: zones are drawn and edited on the reference frame only."""

    def __init__(self, window):
        self.window = window

    def _on_reference(self) -> bool:
        ctx = self.window.ctx
        if ctx.current_index == ctx.reference_index:
            return True
        # Zone membership is tested against reference-frame positions (coords[0]); a vertex
        # placed while viewing another frame would enclose the wrong points, or none.
        ctx.set_current_frame(ctx.reference_index)
        ctx.status("Zones are drawn on the reference frame — jumped back to it; click again.")
        return False

    def on_cancel(self):
        # Another tool, a range change or a new sequence took the canvas.
        self.window._on_tool_cancelled(self)


class ZoneDrawTool(_ZoneTool):
    """Collects polygon vertices from canvas clicks, or a rectangle from a drag."""

    def __init__(self, window):
        super().__init__(window)
        self.vertices = []
        self.hover = None       # image (x, y) under the mouse
        self.rect = None        # (x0, y0, x1, y1) while a rectangle is dragged
        self._anchor = None     # image (x, y) of a first-vertex press that may become a rectangle

    def reset(self):
        self.vertices.clear()
        self.rect = None
        self._anchor = None

    def near_first(self, x, y) -> bool:
        """True when (x, y) is on the first vertex of a shape that can be closed."""
        return (len(self.vertices) >= MIN_ZONE_POINTS
                and self.window.screen_distance(self.vertices[0], (x, y)) <= HIT_RADIUS)

    def on_press(self, image_pt, event):
        if not self._on_reference():
            return
        x, y = image_pt.x(), image_pt.y()
        if self.near_first(x, y):
            self.window._finish_zone(continue_drawing=True)
            return
        self.vertices.append((x, y))
        self._anchor = (x, y) if len(self.vertices) == 1 else None
        self.window.on_draw_progress()

    def _spans_rectangle(self, anchor, x, y) -> bool:
        """True when a press at ``anchor`` dragged to (x, y) spans a rectangle on screen."""
        a = self.window.ctx.image_to_screen(*anchor)
        b = self.window.ctx.image_to_screen(x, y)
        return abs(b.x() - a.x()) >= DRAG_THRESHOLD and abs(b.y() - a.y()) >= DRAG_THRESHOLD

    def on_move(self, image_pt, event):
        x, y = image_pt.x(), image_pt.y()
        self.hover = (x, y)
        held = event is not None and bool(event.buttons() & Qt.MouseButton.LeftButton)
        if held and self._anchor is not None and len(self.vertices) == 1:
            # Only the preview: the release position decides the rectangle (on_release).
            self.rect = (*self._anchor, x, y) if self._spans_rectangle(self._anchor, x, y) else None
        self.window.ctx.request_redraw()  # the banner follows the vertices, not the mouse

    def on_release(self, image_pt, event):
        anchor, self.rect, self._anchor = self._anchor, None, None
        if anchor is None or len(self.vertices) != 1:
            return
        x, y = image_pt.x(), image_pt.y()
        if not self._spans_rectangle(anchor, x, y):
            self.window.on_draw_progress()  # a click (or dragged back): the press stays a vertex
            return
        x0, y0 = anchor
        self.vertices[:] = [(x0, y0), (x, y0), (x, y), (x0, y)]
        self.window._finish_zone(continue_drawing=True)

    def on_right_press(self, image_pt, event):
        self.window._finish_zone(continue_drawing=True)


class ZoneEditTool(_ZoneTool):
    """Selects zones and drags their vertices, edge handles (new vertices) or whole bodies."""

    def __init__(self, window):
        super().__init__(window)
        self.drag = None

    def on_press(self, image_pt, event):
        if not self._on_reference():
            return
        x, y = image_pt.x(), image_pt.y()
        hit = self.window.hit_test(x, y)
        if hit is None:
            self.window.select_zone(None)
            return
        kind, z, index = hit
        self.window.select_zone(z)
        self.drag = dict(kind=kind, zone=z, index=index, start=(x, y), moved=False,
                         polygon=list(self.window.engine.zones[z].polygon))

    def on_move(self, image_pt, event):
        x, y = image_pt.x(), image_pt.y()
        drag = self.drag
        held = event is None or bool(event.buttons() & Qt.MouseButton.LeftButton)
        if drag is None or not held:
            self.drag = None
            self.window.update_edit_cursor(x, y)
            return
        if not self._moved(drag, x, y):
            return
        self.window.set_edit_preview(drag["zone"], self._dragged(drag, x, y))

    def on_release(self, image_pt, event):
        drag, self.drag = self.drag, None
        self.window.take_edit_preview()  # the moves only previewed; the release decides
        x, y = image_pt.x(), image_pt.y()
        if drag is not None and self._moved(drag, x, y):
            self.window._commit_polygon(drag["zone"], self._dragged(drag, x, y))

    def cancel_drag(self):
        """Forget a drag whose zone list changed under it (its index may now be another zone)."""
        self.drag = None

    def _moved(self, drag, x, y) -> bool:
        if not drag["moved"] and self.window.screen_distance(drag["start"], (x, y)) >= DRAG_THRESHOLD:
            drag["moved"] = True
        return drag["moved"]

    @staticmethod
    def _dragged(drag, x, y):
        """The zone's polygon with the drag to image (x, y) applied. Only the coordinates the
        gesture produces are snapped to 0.01 px; untouched vertices stay exactly as they were
        (e.g. an All points zone's hull vertices are sub-pixel track positions)."""
        sx, sy = drag["start"]
        polygon = list(drag["polygon"])
        i = drag["index"]
        if drag["kind"] == "vertex":
            px, py = polygon[i]
            polygon[i] = (_snap(px + x - sx), _snap(py + y - sy))
        elif drag["kind"] == "edge":
            (ax, ay), (bx, by) = polygon[i], polygon[(i + 1) % len(polygon)]
            polygon.insert(i + 1, (_snap((ax + bx) / 2 + x - sx), _snap((ay + by) / 2 + y - sy)))
        else:
            dx, dy = _snap(x - sx), _snap(y - sy)  # the whole zone moves by one snapped offset
            polygon = [(px + dx, py + dy) for px, py in polygon]
        return polygon

    def on_right_press(self, image_pt, event):
        if not self._on_reference():
            return
        hit = self.window.hit_test(image_pt.x(), image_pt.y())
        if hit is not None and hit[0] == "vertex":
            self.window._delete_vertex(hit[1], hit[2])


class _CanvasKeys(QObject):
    """Event filter on the canvas while a zone mode is active: Esc / Enter / Backspace / Delete
    go to the zone tool (claimed before the main window's shortcuts, e.g. Esc)."""

    KEYS = (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Backspace,
            Qt.Key.Key_Delete)
    MODIFIERS = (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                 | Qt.KeyboardModifier.MetaModifier)  # Ctrl+Z etc. stay the main window's

    def __init__(self, window):
        super().__init__(window)
        self.window = window

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and event.key() in self.KEYS \
                and not event.modifiers() & self.MODIFIERS and self.window._tool is not None:
            event.accept()
            if kind == QEvent.Type.KeyPress:
                self.window._handle_key(event.key())
            return True
        return super().eventFilter(watched, event)


# ---------------------------------------------------------------------------------- the window
class AffineZonesWindow(QWidget):
    def __init__(self, ctx, engine):
        # Deliberately not parented to the main window: an owned window always stays above its
        # owner (Windows), so Draw / Edit could not send this one behind the canvas. The plugin
        # manager closes it on unload and when the main window closes.
        super().__init__()
        self.ctx = ctx
        self.engine = engine
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("Affine Zone Tool")
        self.setObjectName("azWindow")
        self.setStyleSheet(_QSS)
        self.setMinimumWidth(600)
        self.resize(720, 480)
        main = ctx.window.frameGeometry()  # first shown over the main window, as before
        self.move(main.center().x() - self.width() // 2, main.center().y() - self.height() // 2)
        self._tool = None
        self._edit_preview = None   # (zone index, polygon) while a zone is dragged in edit mode
        self._ransac_dialog = None
        # (zone index, local_idx, inliers) while previewing; zone None = all zones, concatenated
        self._ransac_preview = None
        self._plot_window = None
        self._gauge_window = None
        self._fits_cache = None     # per-zone fits for the current state; invalidated in _refresh
        self._view_cache = None     # outlines + point polygons for the overlay (same lifetime)
        self._alignment = False     # the sequence carries alignment affines (image pairs)
        self._undo, self._redo = [], []
        self._editing = False
        self._history_state = engine.zones
        self._history_reference = ctx.reference_index if ctx.has_sequence else None
        self._key_filter = _CanvasKeys(self)

        # ---- zone tools
        self.new_btn = self._tool_button("Draw", "draw", "Draw zones on the reference frame (D)\n"
                                         "Click vertices or drag a rectangle; Enter, right-click or a "
                                         "click on the first vertex closes the shape.", checkable=True)
        self.edit_btn = self._tool_button("Edit", "edit", "Select, move and reshape zones (E)\n"
                                          "Drag vertices or a zone; drag an edge handle to add a vertex; "
                                          "right-click a vertex to remove it.", checkable=True)
        self.all_points_btn = self._tool_button("All points", "all",
                                                "Add a zone around every active tracked point (convex hull)")
        self.delete_btn = self._tool_button("Delete", "delete", "Delete the selected zones (Del)")
        self.clear_btn = self._tool_button("Clear", "clear", "Delete every zone")
        self.undo_btn = self._tool_button("", "undo", "Undo the last zone change (Ctrl+Z)")
        self.redo_btn = self._tool_button("", "redo", "Redo (Ctrl+Y)")
        self.new_btn.toggled.connect(self._on_draw_toggled)
        self.edit_btn.toggled.connect(self._on_edit_toggled)
        self.all_points_btn.clicked.connect(self._add_all_points_zone)
        self.delete_btn.clicked.connect(self._delete_selected)
        self.clear_btn.clicked.connect(self._clear_zones)
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn.clicked.connect(self.redo)

        # ---- the mode banner (instructions + the active mode's buttons)
        self.banner = QFrame()
        self.banner.setObjectName("azBanner")
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setTextFormat(Qt.TextFormat.RichText)
        self.finish_btn = QPushButton("Close shape")
        self.finish_btn.setToolTip("Close the current shape as a zone and draw the next (Enter)")
        self.finish_btn.clicked.connect(lambda: self._finish_zone(continue_drawing=True))
        self.done_btn = QPushButton("Done")
        self.done_btn.setToolTip("Leave the mode (Esc); a shape with 3+ vertices is kept")
        self.done_btn.clicked.connect(self._done)
        for b in (self.finish_btn, self.done_btn):
            b.setAutoDefault(False)
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(10, 6, 6, 6)
        banner.addWidget(self.banner_text, 1)
        banner.addWidget(self.finish_btn)
        banner.addWidget(self.done_btn)
        self.banner.hide()

        # ---- the zone table
        self.table = QTableWidget(0, 7)
        headers = [("Zone", "Zone number (the 'zone' column of the CSV export)"),
                   ("", "Zone color; click to change it"),
                   ("Points", "Active points inside the zone that are valid on this frame"),
                   ("λ1", "Major principal stretch, reference → current frame"),
                   ("λ2", "Minor principal stretch, reference → current frame"),
                   ("θ1", "Direction of λ1 in degrees from the image +x axis "
                          "(clockwise on screen: image y points down); λ2 is perpendicular"),
                   ("J", "Area ratio J = λ1·λ2 = det F")]
        for col, (text, tip) in enumerate(headers):
            item = QTableWidgetItem(text)
            item.setToolTip(tip)
            self.table.setHorizontalHeaderItem(col, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_ZONE, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_COLOR, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(COL_COLOR, 44)
        self.table.verticalHeader().hide()
        self.table.setIconSize(QSize(28, 16))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self.hint = QLabel()
        self.hint.setObjectName("azHint")
        self.hint.setWordWrap(True)

        # ---- analysis
        self.ransac_btn = self._tool_button("RANSAC…", "ransac",
                                            "Remove points that do not follow their zone's affine motion")
        self.plot_btn = self._tool_button("Plot", "plot", "λ1 / λ2 of every zone over the frames")
        self.gauge_btn = self._tool_button("Directions", "gauge",
                                           "Principal directions of every zone, frame by frame")
        self.export_btn = self._tool_button("Export CSV…", "export",
                                            "Every zone's stretches for every tracked frame")
        self.ransac_btn.clicked.connect(self._open_ransac)
        self.plot_btn.clicked.connect(self._open_plot)
        self.gauge_btn.clicked.connect(self._open_gauge)
        self.export_btn.clicked.connect(self._export)
        self.include_alignment = QCheckBox("Include alignment scale/shear")
        self.include_alignment.setChecked(ctx.get_settings().get("include_alignment_affines", True) is not False)
        self.include_alignment.setToolTip(
            "Image pairs: restore the alignment's scale/shear in all reported stretches and "
            "directions. Alignment translation and rigid rotation remain excluded; tracking and "
            "RANSAC use aligned pixels.")
        self.include_alignment.toggled.connect(self._alignment_toggled)

        tools = QHBoxLayout()
        tools.setSpacing(4)
        for b in (self.new_btn, self.edit_btn, self.all_points_btn):
            tools.addWidget(b)
        tools.addSpacing(10)
        for b in (self.delete_btn, self.clear_btn):
            tools.addWidget(b)
        tools.addStretch(1)
        tools.addWidget(self.undo_btn)
        tools.addWidget(self.redo_btn)
        analysis = QHBoxLayout()
        analysis.setSpacing(4)
        for b in (self.ransac_btn, self.plot_btn, self.gauge_btn, self.export_btn):
            analysis.addWidget(b)
        analysis.addStretch(1)
        analysis.addWidget(self.include_alignment)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.addWidget(self._caption("ZONES"))
        layout.addLayout(tools)
        layout.addWidget(self.banner)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.hint)
        layout.addSpacing(4)
        layout.addWidget(self._caption("ANALYSIS"))
        layout.addLayout(analysis)

        # ---- shortcuts (while this window has focus; the canvas gets Esc/Enter/Del in a mode)
        self._shortcut("D", lambda: self.new_btn.setChecked(not self.new_btn.isChecked())
                       if self.new_btn.isEnabled() else None)
        self._shortcut("E", lambda: self.edit_btn.setChecked(not self.edit_btn.isChecked())
                       if self.edit_btn.isEnabled() else None)
        self._shortcut(QKeySequence.keyBindings(QKeySequence.StandardKey.Undo), self.undo)
        self._shortcut(QKeySequence.keyBindings(QKeySequence.StandardKey.Redo) + [QKeySequence("Ctrl+Y")],
                       self.redo)
        self.key_actions = {key: self._shortcut(QKeySequence(key), lambda key=key: self._handle_key(key))
                            for key in _CanvasKeys.KEYS}

        signals = ctx.signals
        self._unsubscribe = [
            ctx.subscribe(engine, self._on_engine_changed),
            ctx.subscribe(signals.frame_changed, self._on_frame_changed),
            # A new sequence emits only sequence_changed (and the engine reports nothing when it
            # had no zones to clear): the buttons and hint still need the new state.
            ctx.subscribe(signals.sequence_changed, self._on_sequence_changed),
            ctx.subscribe(signals.range_changed, self._on_range_changed),
            ctx.subscribe(signals.result_changed, self._refresh),
            ctx.subscribe(signals.mask_changed, self._refresh),
        ]
        self._alignment = self._alignment_present()
        self._refresh()  # also refreshes button-enable state (see _refresh's tail)

    # ---- small builders --------------------------------------------------
    def _tool_button(self, text, glyph, tip, *, checkable=False):
        button = QToolButton()
        button.setObjectName("azTool")
        button.setIcon(icon(glyph))
        if text:
            button.setText(text)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setToolTip(tip)
        button.setCheckable(checkable)
        button.setAutoRaise(False)
        return button

    @staticmethod
    def _caption(text):
        label = QLabel(text)
        label.setObjectName("azCaption")
        return label

    def _shortcut(self, keys, slot):
        """A window-wide shortcut (``keys``: a key string, a QKeySequence or a list of them)."""
        action = QAction(self)
        unique = []
        for key in keys if isinstance(keys, list) else [keys]:
            key = QKeySequence(key)
            if key not in unique:
                unique.append(key)
        action.setShortcuts(unique)
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        # triggered(bool) would fill the slot's first parameter (e.g. a lambda's key=key default)
        # with the checked flag: call every slot without arguments.
        action.triggered.connect(lambda _checked=False: slot())
        self.addAction(action)
        return action

    @property
    def zones(self):
        """The engine's zones (read-only)."""
        return self.engine.zones

    def include_alignment_enabled(self) -> bool:
        return self.include_alignment.isChecked()

    # ---- lifecycle ------------------------------------------------------
    def showEvent(self, event):
        # Re-register the overlay on every show (not just construction): closeEvent removes
        # it, and the window is reused — relaunching only calls show(), so __init__ won't run
        # again. add_overlay is idempotent, so the initial show is harmless.
        super().showEvent(event)
        self.ctx.add_overlay(self._paint)
        self.ctx.request_redraw()

    def closeEvent(self, event):
        self._end_mode()
        if self._ransac_dialog is not None:
            self._ransac_dialog.close()
            self._ransac_dialog = None
        if self._plot_window is not None:
            self._plot_window.close()
            self._plot_window = None
        if self._gauge_window is not None:
            self._gauge_window.close()
            self._gauge_window = None
        self._ransac_preview = None
        self.ctx.remove_overlay(self._paint)
        super().closeEvent(event)

    def dispose(self):
        """Final teardown for plugin unload; ordinary closes keep the cached view current."""
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = []

    def _on_engine_changed(self, kinds):
        if self.engine.ZONES not in kinds:
            return
        if not self._editing and self.engine.zones != self._history_state:
            self._clear_history()  # changed elsewhere (console, script, project): undo can't follow
        self._ransac_preview = None  # its zone index may be gone or renumbered
        self._edit_preview = None
        editing = self._editing_tool()
        if editing is not None:
            # A held drag captured the zone's index and polygon: releasing it now would write a
            # stale (or deleted) shape over whatever zone holds that index. Its own commit runs
            # after on_release has already dropped the drag, so this never cancels that.
            editing.cancel_drag()
        self._refresh()
        if self._ransac_dialog is not None:
            if self.engine.zones:
                self._ransac_dialog.preview()
            else:
                self._ransac_dialog.close()

    def _on_sequence_changed(self):
        self._clear_history()
        self._alignment = self._alignment_present()
        self._refresh()

    def _on_range_changed(self):
        if self.ctx.has_sequence and self.ctx.reference_index != self._history_reference:
            self._clear_history()  # the zones belonged to the old reference frame
        self._alignment = self._alignment_present()
        self._refresh()

    # ---- modes -----------------------------------------------------------
    def _drawing(self):
        return self._tool if isinstance(self._tool, ZoneDrawTool) else None

    def _editing_tool(self):
        return self._tool if isinstance(self._tool, ZoneEditTool) else None

    def _begin_mode(self, tool, cursor):
        self._end_mode()
        self.ctx.set_current_frame(self.ctx.reference_index)
        self._tool = tool
        self.ctx.begin_canvas_interaction(tool)
        canvas = self.ctx.canvas
        canvas.installEventFilter(self._key_filter)
        canvas.setCursor(cursor)
        main = self.ctx.window  # bring the canvas to the front: this window goes behind it
        if main.isMinimized():
            main.showNormal()
        main.raise_()
        main.activateWindow()
        canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_buttons()
        self.ctx.request_redraw()

    def _end_mode(self):
        """Leave draw/edit mode (an unfinished shape is dropped)."""
        tool, self._tool = self._tool, None
        self._edit_preview = None
        if tool is not None:
            self.ctx.end_canvas_interaction()  # its on_cancel finds _tool already cleared
            self._release_canvas()
            self._update_buttons()
            self.ctx.request_redraw()

    def _bring_to_front(self):
        """Back in front of the main window once the user leaves Draw / Edit from the keyboard
        (which sent this window behind the canvas)."""
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _release_canvas(self):
        canvas = self.ctx.canvas
        canvas.removeEventFilter(self._key_filter)
        canvas.unsetCursor()

    def _on_tool_cancelled(self, tool):
        if self._tool is not tool:
            return
        self._tool = None
        self._edit_preview = None
        self._release_canvas()
        self._update_buttons()
        self.ctx.request_redraw()

    _on_draw_cancelled = _on_tool_cancelled  # the name older callers used

    def _on_draw_toggled(self, checked):
        if checked:
            self._start_zone()
        elif self._drawing() is not None:
            self._finish_zone()
        self._update_buttons()  # re-syncs the button if drawing was refused or kept

    def _on_edit_toggled(self, checked):
        if checked:
            self._start_edit()
        elif self._editing_tool() is not None:
            self._end_mode()
        self._update_buttons()

    def _done(self):
        if self._drawing() is not None:
            tool = self._drawing()
            if len(tool.vertices) < MIN_ZONE_POINTS:
                tool.reset()  # Done drops an unfinished 1-2 vertex shape
            self._finish_zone()
        else:
            self._end_mode()

    def _handle_key(self, key):
        """Esc / Enter / Backspace / Delete, from this window or the canvas."""
        drawing, editing = self._drawing(), self._editing_tool()
        if key == Qt.Key.Key_Escape:
            if drawing is not None and drawing.vertices:
                drawing.reset()
                self.on_draw_progress()
                self.ctx.status("Shape dropped. Esc again stops drawing.")
            elif drawing is not None or editing is not None:
                self._end_mode()
                self._bring_to_front()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if drawing is not None:
                self._finish_zone(continue_drawing=True)
            elif editing is not None:
                self._end_mode()
                self._bring_to_front()
        elif key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            if drawing is not None:
                if drawing.vertices:
                    drawing.vertices.pop()
                    self.on_draw_progress()
            else:
                self._delete_selected()

    # ---- drawing zones ---------------------------------------------------
    def _start_zone(self):
        if not self.ctx.has_sequence or self._drawing() is not None:
            self._update_buttons()
            return
        self._begin_mode(ZoneDrawTool(self), Qt.CursorShape.CrossCursor)
        self.ctx.status("Click vertices or drag a rectangle; Enter or right-click closes the shape.")

    def on_draw_progress(self):
        self._update_banner()
        self.ctx.request_redraw()

    def _finish_zone(self, *, continue_drawing=False):
        tool = self._drawing()
        if continue_drawing and tool is None:
            return
        if tool is not None and len(tool.vertices) < MIN_ZONE_POINTS and (
            continue_drawing or tool.vertices
        ):
            # Too few vertices for a polygon: keep drawing rather than silently discarding them.
            # (Leaving with *no* vertices simply stops drawing.)
            self.ctx.status("Add at least 3 vertices to finish the zone.")
            return
        if tool is not None and len(tool.vertices) >= MIN_ZONE_POINTS:
            try:
                z = self._edit(self.engine.add_zone, _snap_polygon(tool.vertices))
            except (ValueError, IndexError) as exc:  # SessionError is a ValueError
                self.ctx.status(str(exc))
                return
            self.select_zone(z)
            self.ctx.status(f"Zone {z + 1} added." + (" Draw the next one, or press Esc to stop."
                                                     if continue_drawing else ""))
        if continue_drawing:
            tool.reset()
        else:
            self._end_mode()
        self._refresh()  # rebuilds the table and refreshes button-enable state

    def _add_all_points_zone(self):
        """Add one zone — the convex hull of all active reference-frame points."""
        try:
            z = self._edit(self.engine.add_all_points_zone)
        except ValueError as exc:  # SessionError: too few / collinear points
            self.ctx.status(str(exc))
            return
        self.select_zone(z)

    # ---- editing zones ---------------------------------------------------
    def _start_edit(self):
        if not self.ctx.has_sequence or not self.engine.zones or self._editing_tool() is not None:
            self._update_buttons()
            return
        self._begin_mode(ZoneEditTool(self), Qt.CursorShape.ArrowCursor)
        if self.selected_zone_index() is None:
            self.select_zone(0)
        self.ctx.status("Drag vertices or zones; drag an edge handle to add a vertex.")

    def screen_distance(self, a, b) -> float:
        p, q = self.ctx.image_to_screen(*a), self.ctx.image_to_screen(*b)
        return math.hypot(p.x() - q.x(), p.y() - q.y())

    def hit_test(self, x, y):
        """What an edit-mode click at image (x, y) grabs: ``("vertex", zone, i)``, ``("edge",
        zone, i)`` (the handle in the middle of edge i → i+1 of the selected zone), ``("body",
        zone, None)`` (the smallest zone containing the point) or None."""
        zones = self.engine.zones
        if not zones:
            return None
        selected = self.selected_zone_index()

        def nearest_vertex(z):
            best = None
            for i, vertex in enumerate(zones[z].polygon):
                d = self.screen_distance(vertex, (x, y))
                if d <= HIT_RADIUS and (best is None or d < best[0]):
                    best = (d, i)
            return best

        if selected is not None:
            hit = nearest_vertex(selected)
            if hit is not None:
                return "vertex", selected, hit[1]
            polygon = zones[selected].polygon
            for i, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1])):
                middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if self.screen_distance(middle, (x, y)) <= HIT_RADIUS:
                    return "edge", selected, i
        best = None
        for z in range(len(zones)):
            hit = nearest_vertex(z)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = (hit[0], z, hit[1])
        if best is not None:
            return "vertex", best[1], best[2]
        inside = [z for z, zone in enumerate(zones) if _contains(zone.polygon, x, y)]
        if inside:
            return "body", min(inside, key=lambda z: _polygon_area(zones[z].polygon)), None
        return None

    def update_edit_cursor(self, x, y):
        if self._editing_tool() is None:
            return
        hit = self.hit_test(x, y)
        shape = (Qt.CursorShape.ArrowCursor if hit is None
                 else Qt.CursorShape.PointingHandCursor if hit[0] == "edge"
                 else Qt.CursorShape.SizeAllCursor)
        canvas = self.ctx.canvas
        if canvas.cursor().shape() != shape:
            canvas.setCursor(shape)

    def set_edit_preview(self, zone, polygon):
        self._edit_preview = (zone, polygon)
        self.ctx.request_redraw()

    def take_edit_preview(self):
        preview, self._edit_preview = self._edit_preview, None
        return preview

    def _commit_polygon(self, z, polygon):
        """Apply an edited polygon as given: the gesture already snapped what it produced."""
        try:
            self._edit(self.engine.set_zone_polygon, z, list(polygon))
        except (ValueError, IndexError) as exc:
            self.ctx.status(str(exc))
        self.ctx.request_redraw()

    def _delete_vertex(self, z, i):
        polygon = list(self.engine.zones[z].polygon)
        if len(polygon) <= MIN_ZONE_POINTS:
            self.ctx.status(f"A zone needs at least {MIN_ZONE_POINTS} vertices.")
            return
        del polygon[i]
        self._commit_polygon(z, polygon)

    # ---- deleting zones --------------------------------------------------
    def _delete_selected(self):
        rows = self.selected_rows()
        if not rows:
            if self.engine.zones:
                self.ctx.status("Select the zones to delete in the table (or click one in Edit mode).")
            return
        if len(rows) == 1:
            self._edit(self.engine.remove_zone, rows[0])
        else:
            self._edit(self.engine.remove_zones, rows)
        names = ", ".join(str(r + 1) for r in rows)
        self.ctx.status(f"Deleted zone{'s' if len(rows) > 1 else ''} {names}. Ctrl+Z restores.")
        if self.engine.zones:
            self.select_zone(min(rows[0], len(self.engine.zones) - 1))  # ready for the next Del
        else:
            self._end_mode()

    def _clear_zones(self):
        count = len(self.engine.zones)
        self._edit(self.engine.clear_zones)
        if count:
            self.ctx.status(f"Deleted all {count} zone(s). Ctrl+Z restores them.")

    # ---- undo / redo -----------------------------------------------------
    def _edit(self, command, *args, **kwargs):
        """Run an engine command as one undoable zone edit."""
        before = self.engine.zones
        self._editing = True
        try:
            result = command(*args, **kwargs)
        finally:
            self._editing = False
        if self.engine.zones != before:
            self._undo.append(before)
            del self._undo[:-MAX_UNDO]
            self._redo.clear()
            self._mark_history()
        self._update_buttons()
        return result

    def undo(self):
        self._step_history(self._undo, self._redo, "Undid")

    def redo(self):
        self._step_history(self._redo, self._undo, "Redid")

    def _step_history(self, source, target, verb):
        drawing = self._drawing()
        if not source or (drawing is not None and drawing.vertices):
            return  # an unfinished shape first: Backspace / Esc handle it
        state = source.pop()
        target.append(self.engine.zones)
        self._editing = True
        try:
            self._apply_zones(state)
        except (ValueError, IndexError) as exc:
            self._clear_history()
            self.ctx.status(f"Could not restore the zones: {exc}")
            return
        finally:
            self._editing = False
        self._mark_history()
        self._refresh()
        self.ctx.status(f"{verb} the last zone change.")

    def _apply_zones(self, target):
        """Bring the engine's zones to ``target`` with the fewest plain commands (each recorded)."""
        engine = self.engine
        current, target = list(engine.zones), list(target)
        if current == target:
            return
        if len(target) == len(current):
            for i, (now, then) in enumerate(zip(current, target)):
                if now.polygon != then.polygon:
                    engine.set_zone_polygon(i, list(then.polygon))
                if now.color != then.color:
                    engine.set_zone_color(i, then.color)
            return
        if len(target) < len(current):
            removed = _gaps(target, current)
            if removed is not None:
                if len(removed) == 1:
                    engine.remove_zone(removed[0])
                else:
                    engine.remove_zones(removed)
                return
        else:
            added = _gaps(current, target)
            if added is not None:
                for i in added:
                    engine.add_zone(list(target[i].polygon), target[i].color, index=i)
                return
        engine.clear_zones()
        for zone in target:
            engine.add_zone(list(zone.polygon), zone.color)

    def _mark_history(self):
        self._history_state = self.engine.zones
        self._history_reference = self.ctx.reference_index if self.ctx.has_sequence else None

    def _clear_history(self):
        self._undo.clear()
        self._redo.clear()
        self._mark_history()
        self._update_buttons()

    # ---- selection -------------------------------------------------------
    def selected_rows(self):
        model = self.table.selectionModel()
        n = len(self.engine.zones)
        return sorted({index.row() for index in model.selectedRows() if index.row() < n})

    def selected_zone_index(self):
        rows = self.selected_rows()
        if not rows:
            return None
        row = self.table.currentRow()
        return row if row in rows else rows[0]

    def select_zone(self, z):
        if z is None or not 0 <= z < self.table.rowCount():
            self.table.clearSelection()
            return
        flags = QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
        self.table.setCurrentCell(z, COL_ZONE, flags)

    def _on_selection_changed(self):
        self._update_buttons()
        self.ctx.request_redraw()

    def _on_cell_clicked(self, row, col):
        if col == COL_COLOR:
            self._pick_color(row)

    def _on_cell_double_clicked(self, row, col):
        if col != COL_COLOR and self.ctx.has_sequence:
            self.select_zone(row)
            if self._editing_tool() is None:
                self.edit_btn.setChecked(True)

    def _table_menu(self, pos):
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        if row not in self.selected_rows():
            self.select_zone(row)
        rows = self.selected_rows()
        menu = QMenu(self)
        edit = menu.addAction(icon("edit"), "Edit shape")
        color = menu.addAction("Change color…")
        ransac = menu.addAction(icon("ransac"), "RANSAC cleaning…")
        menu.addSeparator()
        delete = menu.addAction(icon("delete"), f"Delete {'zones' if len(rows) > 1 else 'zone'}")
        delete.setShortcut(QKeySequence(Qt.Key.Key_Delete))
        edit.setEnabled(len(rows) == 1)
        color.setEnabled(len(rows) == 1)
        ransac.setEnabled(self.ransac_btn.isEnabled())
        chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
        if chosen is edit:
            self._on_cell_double_clicked(row, COL_ZONE)
        elif chosen is color:
            self._pick_color(row)
        elif chosen is ransac:
            self._open_ransac()
        elif chosen is delete:
            self._delete_selected()

    # ---- buttons and hints -----------------------------------------------
    def _update_buttons(self):
        drawing, editing = self._drawing(), self._editing_tool()
        has_sequence, has_result = self.ctx.has_sequence, self.ctx.has_result
        has = bool(self.engine.zones)
        for button, checked in ((self.new_btn, drawing is not None), (self.edit_btn, editing is not None)):
            if button.isChecked() != checked:
                button.blockSignals(True)
                button.setChecked(checked)
                button.blockSignals(False)
        self.new_btn.setEnabled(has_sequence)
        self.edit_btn.setEnabled(has_sequence and (has or editing is not None))
        self.all_points_btn.setEnabled(drawing is None and has_result)
        self.delete_btn.setEnabled(drawing is None and bool(self.selected_rows()))
        self.clear_btn.setEnabled(has)
        self.undo_btn.setEnabled(bool(self._undo))
        self.redo_btn.setEnabled(bool(self._redo))
        self.finish_btn.setEnabled(drawing is not None and len(drawing.vertices) >= MIN_ZONE_POINTS)
        self.export_btn.setEnabled(has and has_result)
        self.plot_btn.setEnabled(has and has_result)
        self.gauge_btn.setEnabled(has and has_result)
        self.ransac_btn.setEnabled(has and has_result)
        self.include_alignment.setVisible(self._alignment)
        self._update_banner()

    def _update_banner(self):
        drawing, editing = self._drawing(), self._editing_tool()
        if drawing is not None:
            n = len(drawing.vertices)
            state = (f"{n} vertices — Enter, right-click or the first vertex closes it" if n >= 3
                     else f"{n} vert{'ex' if n == 1 else 'ices'}" if n else "click to start a shape")
            self.banner_text.setText(
                f"<b>Drawing</b> · {state}<br><span style='font-size:11px'>Click vertices or drag a "
                "rectangle · Backspace removes the last vertex · Esc drops the shape</span>")
            self.finish_btn.setVisible(True)
            self.finish_btn.setEnabled(n >= MIN_ZONE_POINTS)
        elif editing is not None:
            self.banner_text.setText(
                "<b>Editing</b> · click a zone to select it, drag a vertex or the whole zone"
                "<br><span style='font-size:11px'>Drag an edge's middle handle to add a vertex · "
                "right-click a vertex to remove it · Del deletes the zone · Esc stops</span>")
            self.finish_btn.setVisible(False)
        self.banner.setVisible(drawing is not None or editing is not None)

    # ---- compute --------------------------------------------------------
    def _alignment_toggled(self):
        settings = self.ctx.get_settings()
        settings["include_alignment_affines"] = self.include_alignment.isChecked()
        self.ctx.save_settings(settings)
        self._refresh()

    def _alignment_present(self) -> bool:
        """True when the sequence carries alignment affines (an aligned image pair)."""
        ctx = self.ctx
        if not ctx.has_sequence:
            return False
        try:
            return any(not np.allclose(ctx.alignment_affine(g), np.eye(2))
                       for g in range(ctx.reference_index, ctx.last_index + 1))
        except (IndexError, RuntimeError, ValueError):
            return False

    def correction_at(self, cut):
        return self.engine.correction_at(cut, self.include_alignment_enabled())

    def analysis_label(self):
        return self.engine.analysis_label(self.include_alignment_enabled())

    def _get_fits(self):
        """Per-zone fits for the current frame, cached so a refresh and the paint it triggers
        (plus incidental repaints from zoom/pan) don't each redo the least-squares fits. The
        cache is invalidated in _refresh, which every state-change signal funnels through."""
        if self._fits_cache is None:
            self._fits_cache = self.engine.fits(include_alignment=self.include_alignment_enabled())
        return self._fits_cache

    def _frame_view(self):
        """What the overlay draws for the current frame: per zone, its outline (carried along by
        its pixel-space fit; None = no fit) and its points (a QPolygonF in image coordinates)."""
        if self._view_cache is None:
            zones = self.engine.zones
            fits = self._get_fits()
            coords = self.ctx.coords(active_only=True)
            cut = self.ctx.current_cut
            if self.ctx.has_result:
                outlines = self.engine.outlines()
            else:
                outlines = [np.asarray(zone.polygon) for zone in zones]
            points = []
            for fit in fits:
                if fit is None or coords is None or cut is None:
                    points.append(None)
                else:
                    points.append(_qpolygon(coords[cut][fit[0]].tolist()))
            self._view_cache = SimpleNamespace(outlines=outlines, points=points)
        return self._view_cache

    def _on_frame_changed(self, _global_index=None):
        # Only the current-frame fits/table/overlay depend on the frame; the plot (all frames) and
        # the gauge (its own slider) do not, and replotting them per slider tick stalls scrubbing.
        self._refresh(data_changed=False)
        if self._plot_window is not None and self._plot_window.isVisible():
            self._plot_window.show_current_frame()

    def _refresh(self, *, data_changed=True):
        self._fits_cache = None  # state changed: recompute fits once, then reuse in _paint
        self._view_cache = None
        if self._ransac_dialog is not None and not self.ctx.has_result:
            self._ransac_dialog.close()  # bound to the discarded result (its finished() clears us)
        zones = self.engine.zones
        fits = self._get_fits()
        self.table.setRowCount(len(zones))
        for z, (zone, fit) in enumerate(zip(zones, fits)):
            self._set_cell(z, COL_ZONE, f"Zone {z + 1}", align=Qt.AlignmentFlag.AlignLeft)
            swatch = self._set_cell(z, COL_COLOR, "")
            swatch.setIcon(_swatch(zone.color))
            swatch.setToolTip(f"{zone.color} — click to change")
            if fit is None:
                for col in (COL_PTS, COL_L1, COL_L2, COL_ANGLE, COL_AREA):
                    self._set_cell(z, col, "—")
                # Items are reused across frames: drop the directions of the last frame with a fit.
                self.table.item(z, COL_ANGLE).setToolTip("No valid fit on this frame")
                continue
            local_idx, F = fit
            lam1, lam2, v1, v2 = principal_stretches(F)
            angle = _axis_angle(v1)
            self._set_cell(z, COL_PTS, str(local_idx.size))
            self._set_cell(z, COL_L1, f"{lam1:.4f}")
            self._set_cell(z, COL_L2, f"{lam2:.4f}")
            item = self._set_cell(z, COL_ANGLE, "—" if math.isnan(angle) else f"{angle:.1f}°")
            item.setToolTip("Equal stretches: no principal direction" if math.isnan(angle) else
                            f"v1 = ({v1[0]:.3f}, {v1[1]:.3f})\nv2 = ({v2[0]:.3f}, {v2[1]:.3f})")
            self._set_cell(z, COL_AREA, f"{lam1 * lam2:.4f}")
        self.hint.setText(self._hint_text(zones))
        self._update_buttons()
        if data_changed:
            if self._gauge_window is not None and self._gauge_window.isVisible():
                self._gauge_window.refresh()  # propagate zone add/clear/recolor + RANSAC edits
            self._refresh_plot()
        self.ctx.request_redraw()

    def _hint_text(self, zones):
        ctx = self.ctx
        if not ctx.has_sequence:
            return "Load an image sequence to draw zones."
        if not ctx.has_result:
            return ("No tracking result yet — run tracking first. Zones can already be drawn "
                    "on the reference frame.")
        if not zones:
            return ("No zones yet. Press Draw (D) and click on the image, or drag a rectangle; "
                    "All points adds one zone around every tracked point.")
        if ctx.current_cut is None:
            return "The current frame lies outside the tracked range."
        if ctx.current_cut == 0:
            return "Reference frame: F = I (λ1 = λ2 = 1). Move to another frame to see the stretches."
        text = f"Frame {ctx.current_index}: stretches map the reference frame {ctx.reference_index} → this frame."
        return f"{text} {self.analysis_label()}" if self._alignment else text

    def _set_cell(self, row, col, text, align=Qt.AlignmentFlag.AlignRight):
        item = self.table.item(row, col)
        if item is None:
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(row, col, item)
        if item.text() != text:
            item.setText(text)
        return item

    def _pick_color(self, row):
        zones = self.engine.zones
        if not (0 <= row < len(zones)):
            return
        color = QColorDialog.getColor(QColor(zones[row].color), self, f"Color of zone {row + 1}")
        if color.isValid():
            self._edit(self.engine.set_zone_color, row, color.name())  # -> engine event -> _refresh

    # ---- RANSAC ---------------------------------------------------------
    def _open_ransac(self):
        if not (self.engine.zones and self.ctx.has_result):
            return
        self._end_mode()  # the dialog moves through the frames; zones are edited on the reference
        if self.selected_zone_index() is None:
            self.select_zone(0)
        if self._ransac_dialog is None:
            self._ransac_dialog = RansacDialog(self)
        self._ransac_dialog.sync_frame_range()  # set range + jump to last frame
        self._ransac_dialog.show()
        self._ransac_dialog.raise_()
        self._ransac_dialog.preview()

    def set_ransac_preview(self, preview):
        """``(zone, local_idx, inliers)`` (zone None: several zones) or None; outliers turn red."""
        self._ransac_preview = preview
        self.ctx.request_redraw()

    def on_ransac_closed(self):
        self._ransac_dialog = None
        self._ransac_preview = None
        self.ctx.request_redraw()

    # ---- plotting -------------------------------------------------------
    def _open_plot(self):
        if not (self.engine.zones and self.ctx.has_result):
            return
        if self._plot_window is None:
            try:
                mpl = _load_matplotlib()  # before constructing the widget, so nothing leaks
            except Exception:
                QMessageBox.critical(
                    self, "matplotlib unavailable",
                    "matplotlib with a working Qt backend is required for plotting. "
                    "Run `uv sync` and try again.",
                )
                return
            self._plot_window = StretchPlotWindow(self, mpl)
        self._plot_window.show()
        self._plot_window.raise_()
        self._plot_window.replot()

    def _refresh_plot(self):
        if self._plot_window is not None and self._plot_window.isVisible():
            self._plot_window.replot()

    def on_plot_closed(self):
        self._plot_window = None

    # ---- direction gauge ------------------------------------------------
    def _open_gauge(self):
        if not (self.engine.zones and self.ctx.has_result):
            return
        if self._gauge_window is None:
            from .gauge import ZoneDirectionGaugeWindow
            self._gauge_window = ZoneDirectionGaugeWindow(self)
        self._gauge_window.show()
        self._gauge_window.raise_()
        self._gauge_window.refresh()

    def on_gauge_closed(self):
        self._gauge_window = None

    # ---- export ---------------------------------------------------------
    def _export(self):
        include = self.include_alignment_enabled()
        corrected = include and self._alignment_present()
        filename = "zone_stretches_with_alignment.csv" if corrected else "zone_stretches.csv"
        folder = self.export_folder()
        default_path = os.path.join(folder, filename) if folder else filename
        path, _ = QFileDialog.getSaveFileName(
            self, "Export per-frame stretches — " + self.analysis_label(), default_path, "CSV (*.csv)"
        )
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            self.engine.export_csv(path, include_alignment=include)
        except (OSError, ValueError) as exc:  # SessionError is a ValueError
            QMessageBox.critical(self, "Export failed", str(exc))
            return

    def export_folder(self):
        """Where the export dialog starts: the folder of the active analysis's project file, else
        its image folder. Always the active analysis, never a folder remembered from an earlier
        export (that pointed every analysis at whichever one was exported last)."""
        project = self.ctx.session.project_path
        for folder in (os.path.dirname(project) if project else None, self.ctx.source_dir):
            if folder and os.path.isdir(folder):
                return folder
        return None

    # ---- overlay --------------------------------------------------------
    def _paint(self, painter, ctx):
        zones = self.engine.zones
        view = self._frame_view()
        selected = set(self.selected_rows())
        editing = self._editing_tool() is not None
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setTransform(_image_transform(ctx))
        shown = []
        for z, zone in enumerate(zones):
            outline, dashed = view.outlines[z] if z < len(view.outlines) else None, False
            if self._edit_preview is not None and self._edit_preview[0] == z:
                outline = self._edit_preview[1]
            elif outline is None:
                outline, dashed = zone.polygon, True  # no fit on this frame: the drawn polygon
            shown.append(outline)
            color = QColor(zone.color)
            fill = QColor(color)
            fill.setAlpha(60 if z in selected else 26)
            painter.setPen(_cosmetic(color, 3 if z in selected else 2,
                                     Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(_qpolygon(outline))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for z, zone in enumerate(zones):
            points = view.points[z] if z < len(view.points) else None
            if points is not None and not points.isEmpty():
                painter.setPen(_cosmetic(zone.color, 5))
                painter.drawPoints(points)
        outliers = self._outlier_points()
        if outliers is not None:
            painter.setPen(_cosmetic(OUTLIER_COLOR, 7))
            painter.drawPoints(outliers)
        painter.restore()

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for z, (zone, outline) in enumerate(zip(zones, shown)):
            center = np.asarray(outline, dtype=np.float64).mean(axis=0)
            self._paint_badge(painter, ctx.image_to_screen(*center), str(z + 1), QColor(zone.color))
        if editing:
            z = self.selected_zone_index()
            if z is not None and z < len(zones):
                polygon = (self._edit_preview[1] if self._edit_preview is not None
                           and self._edit_preview[0] == z else zones[z].polygon)
                self._paint_handles(painter, ctx, polygon, QColor(zones[z].color))
        self._paint_draft(painter, ctx)
        painter.restore()

    def _outlier_points(self):
        if self._ransac_preview is None:
            return None
        coords = self.ctx.coords(active_only=True)
        cut = self.ctx.current_cut
        if coords is None or cut is None:
            return None
        _zone, local_idx, inliers = self._ransac_preview
        ids = local_idx[~inliers]
        if ids.size == 0 or ids.max() >= coords.shape[1]:
            return None
        return _qpolygon(coords[cut][ids].tolist())

    @staticmethod
    def _paint_badge(painter, center, text, color):
        font = QFont(painter.font())
        font.setPointSizeF(8.5)
        font.setBold(True)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        w = max(metrics.horizontalAdvance(text) + 10, metrics.height() + 2)
        h = metrics.height() + 2
        rect = QRectF(center.x() - w / 2, center.y() - h / 2, w, h)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 1.2))
        painter.setBrush(color)
        painter.drawRoundedRect(rect, h / 2, h / 2)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _paint_handles(painter, ctx, polygon, color):
        screen = [ctx.image_to_screen(x, y) for x, y in polygon]
        painter.setPen(QPen(color, 1.5))
        painter.setBrush(QColor(255, 255, 255, 230))
        for a, b in zip(screen, screen[1:] + screen[:1]):
            painter.drawEllipse(QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2), 3.5, 3.5)
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(color, 2))
        for p in screen:
            painter.drawRect(QRectF(p.x() - 4.5, p.y() - 4.5, 9, 9))

    def _paint_draft(self, painter, ctx):
        tool = self._drawing()
        if tool is None:
            return
        # The color the zone will get, so the shape is never mistaken for the (yellow) ROI.
        draft = QColor(next_zone_color(zone.color for zone in self.engine.zones))
        pen = QPen(draft, 2)
        dashed = QPen(draft, 1.5, Qt.PenStyle.DashLine)
        if tool.rect is not None:
            x0, y0, x1, y1 = tool.rect
            corners = [ctx.image_to_screen(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            fill = QColor(draft)
            fill.setAlpha(40)
            painter.setPen(pen)
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF(corners))
            return
        if not tool.vertices:
            return
        pts = [ctx.image_to_screen(x, y) for x, y in tool.vertices]
        hover = ctx.image_to_screen(*tool.hover) if tool.hover is not None else None
        if len(pts) >= 2:
            fill = QColor(draft)
            fill.setAlpha(30)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF(pts + ([hover] if hover is not None else [])))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        if len(pts) >= 2:
            painter.drawPolyline(QPolygonF(pts))
        if hover is not None:
            painter.setPen(dashed)
            painter.drawLine(pts[-1], hover)
            if len(pts) >= 2:
                painter.drawLine(hover, pts[0])
        painter.setPen(QPen(draft, 1.5))
        painter.setBrush(QColor("#ffffff"))
        for p in pts:
            painter.drawEllipse(p, 3.5, 3.5)
        if tool.hover is not None and tool.near_first(*tool.hover):
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(draft, 2.5))
            painter.drawEllipse(pts[0], 8, 8)  # "click to close"


def _gaps(short, long):
    """Indices of ``long`` that are not part of ``short`` read as an ordered subsequence of it
    (None if ``short`` is not one)."""
    gaps, j = [], 0
    for i, item in enumerate(long):
        if j < len(short) and short[j] == item:
            j += 1
        else:
            gaps.append(i)
    return gaps if j == len(short) else None


class RansacDialog(QDialog):
    """Tune RANSAC parameters and clean the selected zone's (or every zone's) points."""

    DEFAULTS = dict(sample_size=6, reproj=3.0, max_iters=2000, confidence=0.99)

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.ctx = owner.ctx
        self.engine = owner.engine
        self.setWindowTitle("RANSAC zone cleaning")
        self.setWindowFlags(Qt.WindowType.Window)
        self.setMinimumWidth(340)
        saved = dict(self.DEFAULTS)
        stored = self.ctx.get_settings().get("ransac")
        if isinstance(stored, dict):
            saved.update({k: v for k, v in stored.items() if k in saved or k == "all_zones"})

        self.zone_label = QLabel()
        self.all_zones = QCheckBox("All zones")
        self.all_zones.setToolTip("Preview and clean every zone with the same parameters")
        self.all_zones.setChecked(saved.get("all_zones") is True)
        self.frame_spin = QSpinBox()  # range/value set per-open by sync_frame_range()
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.setToolTip("The frame the zone's motion is judged at (default: the last tracked frame)")
        self.sample_size = QSpinBox()
        self.sample_size.setRange(MIN_ZONE_POINTS, 50)
        self.sample_size.setToolTip("Points per hypothesis fit: 3 = minimal exact sample, more = averaging")
        self.reproj = QDoubleSpinBox()
        self.reproj.setRange(0.1, 50.0)
        self.reproj.setSingleStep(0.5)
        self.reproj.setDecimals(2)
        self.reproj.setSuffix(" px")
        self.reproj.setToolTip("Points farther than this from the zone's affine motion are outliers")
        self.max_iters = QSpinBox()
        self.max_iters.setRange(10, 100000)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.50, 0.99999)
        self.confidence.setDecimals(5)
        self.confidence.setSingleStep(0.001)
        for spin in (self.sample_size, self.reproj, self.max_iters, self.confidence):
            spin.setKeyboardTracking(False)
        try:
            self.sample_size.setValue(int(saved["sample_size"]))
            self.reproj.setValue(float(saved["reproj"]))
            self.max_iters.setValue(int(saved["max_iters"]))
            self.confidence.setValue(float(saved["confidence"]))
        except (TypeError, ValueError):
            pass

        zones_row = QHBoxLayout()
        zones_row.addWidget(self.zone_label, 1)
        zones_row.addWidget(self.all_zones)
        form = QFormLayout()
        form.addRow("Zones", zones_row)
        form.addRow("Frame", self.frame_spin)
        form.addRow("Reprojection threshold", self.reproj)
        form.addRow("Points per fit", self.sample_size)
        form.addRow("Max iterations", self.max_iters)
        form.addRow("Confidence", self.confidence)

        self.count_label = QLabel("—")
        self.count_label.setWordWrap(True)
        self.apply_btn = QPushButton("Remove outliers")
        self.apply_btn.setObjectName("primaryButton")
        self.apply_btn.setAutoDefault(False)
        self.apply_btn.setToolTip("Remove the red points from the active set (undo in the Cleanup dialog)")
        self.apply_btn.clicked.connect(self._apply)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        for button in buttons.buttons():
            button.setAutoDefault(False)
        buttons.rejected.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(self.apply_btn)
        bottom.addStretch(1)
        bottom.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.count_label)
        layout.addLayout(bottom)

        for w in (self.reproj, self.confidence):
            w.valueChanged.connect(self.preview)
        self.max_iters.valueChanged.connect(self.preview)
        self.sample_size.valueChanged.connect(self.preview)
        self.all_zones.toggled.connect(self.preview)
        self.frame_spin.valueChanged.connect(self._on_frame_spin)
        self.ctx.signals.frame_changed.connect(self._on_frame_changed)
        self.ctx.signals.mask_changed.connect(self.preview)
        # Follow the zone table: clicking another row re-previews that zone with the current
        # parameters, so the user can tune once and run through all zones without reopening.
        self.owner.table.itemSelectionChanged.connect(self.preview)
        # finished fires for Esc (reject), the Close button and close(); closeEvent does not run
        # for Esc, which would leave the preview and signal connections alive while hidden.
        self.finished.connect(self._on_finished)

    def params(self) -> dict:
        """The RANSAC parameters as the engine's keyword arguments."""
        return dict(sample_size=self.sample_size.value(), reproj=self.reproj.value(),
                    max_iters=self.max_iters.value(), confidence=self.confidence.value())

    def _targets(self):
        if self.all_zones.isChecked():
            return list(range(len(self.engine.zones)))
        z = self.owner.selected_zone_index()
        return [] if z is None else [z]

    def _judge(self, targets):
        """``(previews, outliers)`` of :meth:`engine.ransac_outliers` at the current frame: what
        Apply removes, judged against one snapshot of the active points."""
        if self.ctx.current_cut is None:
            return {}, np.zeros(0, dtype=np.int64)
        try:
            return self.engine.ransac_outliers(targets, frame=self.ctx.current_index, **self.params())
        except (ValueError, IndexError):
            return {}, np.zeros(0, dtype=np.int64)

    def _on_frame_spin(self, value):
        self.ctx.set_current_frame(value)  # → frame_changed → _on_frame_changed → preview

    def _on_frame_changed(self):
        self._sync_frame_spin()
        self.preview()

    def _sync_frame_spin(self):
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(self.ctx.current_index)  # QSpinBox clamps to its range
        self.frame_spin.blockSignals(False)

    def sync_frame_range(self):
        """Set the spinbox to the tracked range and jump to the last frame. Called on every open."""
        self.frame_spin.blockSignals(True)
        self.frame_spin.setRange(self.ctx.reference_index, self.ctx.last_index)
        self.frame_spin.blockSignals(False)
        self.ctx.set_current_frame(self.ctx.last_index)  # drives main slider + emits frame_changed
        self._sync_frame_spin()

    def preview(self):
        targets = self._targets()
        self.zone_label.setText(f"{len(targets)} zones" if self.all_zones.isChecked()
                                else f"Zone {targets[0] + 1} (the table's selection)" if targets
                                else "none selected")
        if not targets:
            self.count_label.setText("Select a zone in the table, or tick All zones.")
            self.apply_btn.setEnabled(False)
            self.owner.set_ransac_preview(None)
            return
        previews, outliers = self._judge(targets)
        if not previews:
            self.count_label.setText("No valid fit at this frame (fewer than 3 valid points or no consensus).")
            self.apply_btn.setEnabled(False)
            self.owner.set_ransac_preview(None)
            return
        # Unique points: a point in two overlapping zones is counted (and removed) once.
        members = np.unique(np.concatenate([idx for idx, _inliers in previews.values()]))
        inliers = ~np.isin(members, outliers)
        n_in, n_out = int(inliers.sum()), int(outliers.size)
        if len(targets) == 1:
            text = f"Zone {targets[0] + 1}: {n_in} inliers, <b>{n_out} outliers</b> (red)."
        else:
            text = f"{len(previews)} zones: {n_in} inliers, <b>{n_out} outliers</b> (red)."
            missing = len(targets) - len(previews)
            if missing:
                text += f" {missing} zone(s) without a valid fit are skipped."
        self.count_label.setText(text)
        self.apply_btn.setEnabled(n_out > 0)
        zone = targets[0] if len(targets) == 1 else None
        self.owner.set_ransac_preview((zone, members, inliers))

    def _apply(self):
        frame, params = self.ctx.current_index, self.params()
        try:
            # Every parameter explicitly, so the recorded macro judges exactly this frame. All
            # zones go through one command: judged on one snapshot, removed in one step, so
            # exactly the red points go (overlapping zones can't change each other's consensus).
            if self.all_zones.isChecked():
                self.engine.apply_ransac_zones(frame=frame, **params)
            else:
                z = self.owner.selected_zone_index()
                if z is None:
                    return
                self.engine.apply_ransac(z, frame=frame, **params)
        except (ValueError, IndexError) as exc:  # SessionError is a ValueError
            QMessageBox.warning(self, "RANSAC", str(exc))
            return
        finally:
            settings = self.ctx.get_settings()
            settings["ransac"] = dict(params, all_zones=self.all_zones.isChecked())
            self.ctx.save_settings(settings)
        self.preview()

    def _on_finished(self, _result=None):
        for signal, slot in (
            (self.ctx.signals.frame_changed, self._on_frame_changed),
            (self.ctx.signals.mask_changed, self.preview),
            (self.owner.table.itemSelectionChanged, self.preview),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self.owner.on_ransac_closed()
        self.deleteLater()


def _load_matplotlib():
    """Lazily import the matplotlib Qt backend, returning ``(FigureCanvasQTAgg, Figure)``.

    Deferred (not module-level) so the plugin's mere import doesn't pull in matplotlib at app
    startup. Raises on *any* failure — a missing package (ImportError) or a backend that fails to
    initialize (e.g. a Qt-binding mismatch, which raises non-ImportError) — so the caller can show
    a message and skip constructing the plot widget entirely.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    return FigureCanvasQTAgg, NavigationToolbar2QT, Figure


class StretchPlotWindow(QWidget):
    """Embedded matplotlib plot of λ1 (solid) / λ2 (dashed) over frames, per zone color.

    A gray line marks the main window's current frame; clicking the plot jumps there."""

    def __init__(self, owner, mpl):
        super().__init__(owner)
        self.owner = owner
        self.ctx = owner.ctx
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("Principal stretches over frames")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)  # owner drops its reference on close
        self.resize(720, 480)

        FigureCanvasQTAgg, NavigationToolbar2QT, Figure = mpl

        self.figure = Figure(tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self._marker = None
        self.canvas.mpl_connect("button_press_event", self._on_click)
        hint = QLabel("Click the plot to jump to a frame.")
        hint.setStyleSheet("color: #6b727a;")

        layout = QVBoxLayout(self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        layout.addWidget(hint)

        self.ctx.signals.result_changed.connect(self.replot)
        self.ctx.signals.mask_changed.connect(self.replot)

    def replot(self):
        self.ax.clear()
        self._marker = None
        include = self.owner.include_alignment_enabled()
        series = self.owner.engine.series(include_alignment=include)
        curves = 0
        if series is not None:
            for z, zone in enumerate(self.owner.engine.zones):
                self.ax.plot(series.frame_indices, series.lambda_1[z], "-", color=zone.color, label=f"Zone {z + 1}")
                self.ax.plot(series.frame_indices, series.lambda_2[z], "--", color=zone.color, label="_λ2")
                curves += 1
        self.ax.set_xlabel("frame (global index)")
        self.ax.set_ylabel("principal stretch λ")
        title = "solid λ1 · dashed λ2"
        if self.owner._alignment:
            title += " · " + ("including alignment scale/shear" if include else "residual deformation")
        self.ax.set_title(title, fontsize="small")
        self.ax.grid(True, alpha=0.3)
        if curves:  # a legend without artists only produces a matplotlib warning
            self.ax.legend(fontsize="small", ncol=2 if curves > 6 else 1)
            self._update_marker()
        self.canvas.draw_idle()

    def show_current_frame(self):
        """Move the current-frame marker (cheap: nothing is recomputed)."""
        if self._update_marker():
            self.canvas.draw_idle()

    def _update_marker(self) -> bool:
        ctx = self.ctx
        if not ctx.has_result or not self.ax.lines:
            return False
        frame = ctx.current_index
        visible = ctx.reference_index <= frame <= ctx.last_index
        if self._marker is None:
            if not visible:
                return False
            self._marker = self.ax.axvline(frame, color="#6b727a", linewidth=1, alpha=0.7, zorder=0)
        else:
            self._marker.set_xdata([frame, frame])
        self._marker.set_visible(visible)
        return True

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.button != 1 or event.xdata is None:
            return
        if self.toolbar.mode:  # zoom / pan is active: the click belongs to it
            return
        ctx = self.ctx
        if not ctx.has_result:
            return
        frame = min(max(int(round(event.xdata)), ctx.reference_index), ctx.last_index)
        ctx.set_current_frame(frame)

    def closeEvent(self, event):
        try:
            self.ctx.signals.result_changed.disconnect(self.replot)
            self.ctx.signals.mask_changed.disconnect(self.replot)
        except (TypeError, RuntimeError):
            pass
        self.owner.on_plot_closed()
        super().closeEvent(event)
