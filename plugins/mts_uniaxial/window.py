"""The MTS Uniaxial workflow window: a view over :class:`~.engine.MtsUniaxialEngine`.

A guided, step-by-step layout: a sidebar stepper (Experiment → Sync & crop → Reference → Track
→ Analyze → Export) with a live status line per step, one page per step, and Back / Next in
the footer. A step unlocks when the engine's dependency chain allows it; a change upstream
locks the steps it invalidates again.

The window holds no workflow state: every button and field calls one engine command (so the same
action is scriptable and recorded as ``session.plugin('mts_uniaxial').<command>(...)``), and the
widgets follow the engine's change events — whether the change came from this window, the
Python console, a script or a host change. View-only state stays here: the root candidate and
path fields before Load, the reference search window and RANSAC parameters (passed to the engine
explicitly), the outlier preview, the charts and the pop-out plot windows.

The charts are :class:`~.signal_plot.SignalPlot` (QPainter, decimated), so they follow the range
sliders live; matplotlib is loaded only for a pop-out window.
"""
from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QByteArray, QEvent, QLocale, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QDoubleValidator,
    QIcon,
    QKeySequence,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.plugins import OperationCancelled, SessionError

from . import kinematics, parsers, project_io, style, sync
from .engine import (
    CAUCHY,
    DEFAULT_IMAGES_SUBDIR,
    DEFAULT_PREFORCE_N,
    DEFAULT_SENSOR_REL,
    MEASURE_COLUMNS,
    ResumeError,
)
from .reference_algorithms import ELASTIC_ENERGY, PREFORCE, REGISTRY
from .signal_plot import SignalPlot
from .state import Step
from .widgets import (
    Banner,
    Card,
    ElidedLabel,
    RangeSlider,
    SegmentedControl,
    StatusGlyph,
    StepNav,
    clear_widget,
    divider,
    info_tip,
    muted,
    pill,
    repolish,
    set_tone,
)

_OUTLIER_COLOR = QColor(255, 60, 60)  # red — RANSAC outlier preview on the main canvas

# ---- steps -----------------------------------------------------------------------------------
EXPERIMENT, SYNC_CROP, REFERENCE, TRACK, ANALYZE, EXPORT = range(6)
STEP_TITLES = ("Experiment", "Sync & crop", "Reference", "Track", "Analyze", "Export")
STEP_SUBTITLES = (
    "Pick the experiment folder and describe the specimen.",
    "Choose the force signal, align the two clocks and cut out the part of the test to analyze.",
    "Find the zero-stress frame. Tracking runs from it to the end of the experiment window.",
    "Track points in the main window over the range set by the reference.",
    "Principal strains and stress of the tracked region, with a homogeneous-motion outlier filter.",
    "Write coordinates, aligned sensor data and derived measures into the project folder.",
)
_LOCK_HINTS = {
    SYNC_CROP: "Load an experiment first.",
    REFERENCE: "Load an experiment first.",
    TRACK: "Set a reference frame first.",
    ANALYZE: "Track points in the main window first.",
    EXPORT: "Track points in the main window first.",
}
_PROGRESS_WORDS = {-1: "nothing saved", 0: "loaded", 1: "loaded", 2: "cropped",
                   3: "reference set", 4: "tracked", 5: "exported"}

# Friendly names for the measure columns (the CSV header stays the column key).
_MEASURE_LABELS = {
    "lambda_1": "λ₁  major stretch",
    "lambda_2": "λ₂  minor stretch",
    "eps_1": "ε₁  major strain",
    "eps_2": "ε₂  minor strain",
    "eps_2_ico": "ε₂  incompressible prediction",
    "pk_stress_MPa": "Nominal stress P (MPa)",
    "cauchy_stress_MPa": "True stress σ (MPa)",
    "force_N": "Force (N)",
    "displacement_mm": "Displacement (mm)",
    "angle_deg": "Principal direction (°)",
    "n_points": "Points in the fit",
}

_RESULT_VIEWS = (("strain_time", "Strains"), ("strain_strain", "ε₂ vs ε₁"),
                 ("pk", "Nominal stress"), ("cauchy", "True stress"))

_WINDOW_SIZE = QSize(1120, 820)
_MIN_SIZE = QSize(900, 600)
_RECENT_MAX = 6


def _ok(text: str) -> str:
    return f"<span style='color:{style.SUCCESS}; font-weight:700'>✓</span>&nbsp; {text}"


def _bad(text: str) -> str:
    return f"<span style='color:{style.DANGER}; font-weight:700'>✕</span>&nbsp; {text}"


def _seconds(t_s: float, span_s: float = 10.0) -> str:
    return f"{t_s:.2f} s" if span_s < 20 else f"{t_s:.1f} s"


def _size_text(path: str) -> str:
    try:
        size = os.path.getsize(path)
    except OSError:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return ""


_ALGORITHM_HINTS = {
    "Force onset (5x baseline noise)":
        "The first sample where the force rises above five times the noise of the window's start.",
    "Force-displacement knee (max curvature)":
        "The point of strongest curvature of the force–displacement curve (toe to linear region).",
    PREFORCE: "The first sample whose force exceeds the threshold.",
    ELASTIC_ENERGY:
        "Fits a spring-hinge model and takes its minimum stored elastic energy: the start of the "
        "clean tensile branch. Needs at least 20 samples in the search window.",
}


def _algorithm_hint(name: str) -> str:
    """One line on what a reference method picks (its docstring for methods added later)."""
    if name in _ALGORITHM_HINTS:
        return _ALGORITHM_HINTS[name]
    fn = REGISTRY.get(name)
    doc = inspect.getdoc(fn) if fn is not None else ""
    return (doc or "").split("\n\n")[0].replace("\n", " ").replace("``", "")


def _same_path(a, b) -> bool:
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class _StatTile(QFrame):
    """A caption over a large value (the reference frames, the result read-outs)."""

    def __init__(self, caption: str, compact: bool = False):
        super().__init__()
        self.setObjectName("statTile")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(1)
        # Upper-case the Latin letters only: an upper-cased ε would read as a capital E.
        self.caption = QLabel("".join(c.upper() if c.isascii() else c for c in caption))
        self.caption.setObjectName("bigCaption")
        self.value = QLabel("—")
        self.value.setObjectName("midValue" if compact else "bigValue")
        self.detail = QLabel("")
        self.detail.setObjectName("muted")
        layout.addWidget(self.caption)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)

    def set(self, value: str, detail: str = "") -> None:
        self.value.setText(value)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))


class _ChecklistRow(QWidget):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("clear")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(12)
        self.glyph = StatusGlyph()
        layout.addWidget(self.glyph, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: 600;")
        self.detail = muted()
        text.addWidget(self.title)
        text.addWidget(self.detail)
        layout.addLayout(text, 1)

    def set_state(self, state: str, detail: str) -> None:
        self.glyph.set_state(state)
        self.detail.setText(detail)


class MtsUniaxialWindow(QWidget):
    def __init__(self, ctx, engine):
        super().__init__(ctx.window)
        self.ctx = ctx
        self.engine = engine
        self._syncing = False     # True while pushing engine state -> widgets (suppresses handlers)
        self._root_candidate = None
        self._unsubscribe = []
        self._page = EXPERIMENT
        self._navigate_on_load = False
        self._signal_key = None
        self._signal_data = None
        self._crop_base_key = None
        self._results_dirty = True
        self._export_dir = None
        self._log_cache = {}
        self._settings = dict(ctx.get_settings() or {})

        # Post-processing child windows (created on demand, cached, nulled on their close).
        self._kin_plot = None
        self._pk_plot = None
        self._cauchy_plot = None
        self._gauge = None

        # "Preview outliers": a bool mask over active points (True = RANSAC would drop it) drawn
        # red on the main canvas, plus whether our canvas overlay is currently registered.
        self._outlier_mask = None
        self._outlier_overlay_on = False

        self.setObjectName("mtsWindow")
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("MTS Uniaxial")
        self.setStyleSheet(style.window_qss())
        self.setAcceptDrops(True)
        self.setMinimumSize(_MIN_SIZE)

        self._preview_timer = self._timer(150, self._refresh_outlier_preview)
        self._inputs_timer = self._timer(250, self._validate_inputs)
        self._toast_timer = self._timer(7000, lambda: self.toast.hide())

        self._build()

        # A wheel turned to scroll a page must not change the fields it passes over (a reference,
        # an offset or a force channel each discard results): they take the wheel only once they
        # have keyboard focus, otherwise the page scrolls. The range sliders never take it.
        for kind in (QAbstractSpinBox, QComboBox):
            for widget in self.findChildren(kind):
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self)

        QShortcut(QKeySequence("Ctrl+PgDown"), self, self._go_next)
        QShortcut(QKeySequence("Ctrl+PgUp"), self, self._go_back)

        self._restore_view_settings()
        last_root = self._settings.get("last_root")
        if last_root and os.path.isdir(last_root):
            self._set_root_candidate(last_root)
        else:
            self._validate_inputs()
        self._rebuild_recent()

        self._connect()
        self._sync_widgets_from_state()  # the engine may already hold a project (script, earlier window)
        self._update_gating()
        self._go_to_step(self._furthest_step())

    @property
    def state(self):
        """The engine's project state (read-only)."""
        return self.engine.state

    def _timer(self, interval: int, slot) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(interval)
        timer.timeout.connect(slot)
        return timer

    def eventFilter(self, watched, event) -> bool:
        if (event.type() == QEvent.Type.Wheel and not watched.hasFocus()
                and isinstance(watched, (QAbstractSpinBox, QComboBox))):
            event.ignore()  # passed on to the scroll area, which scrolls the page
            return True
        return super().eventFilter(watched, event)

    # ================================================================== layout
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_header())
        self.stack = QStackedWidget()
        builders = (self._build_experiment_page, self._build_sync_page, self._build_reference_page,
                    self._build_track_page, self._build_analyze_page, self._build_export_page)
        for build in builders:
            self.stack.addWidget(self._scroll_page(build()))
        right.addWidget(self.stack, 1)
        right.addWidget(self._build_footer())
        root.addLayout(right, 1)

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("mtsSidebar")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        side.setFixedWidth(236)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 22, 0, 16)
        v.setSpacing(0)
        head = QVBoxLayout()
        head.setContentsMargins(22, 0, 18, 18)
        head.setSpacing(3)
        caption = QLabel("UNIAXIAL TENSILE TEST")
        caption.setObjectName("sidebarCaption")
        title = QLabel("MTS Uniaxial")
        title.setObjectName("sidebarTitle")
        self.sidebar_experiment = ElidedLabel("No experiment loaded", Qt.TextElideMode.ElideRight)
        self.sidebar_experiment.setObjectName("sidebarExperiment")
        head.addWidget(caption)
        head.addWidget(title)
        head.addWidget(self.sidebar_experiment)
        v.addLayout(head)
        self.nav = StepNav(STEP_TITLES)
        self.nav.stepSelected.connect(self._go_to_step)
        v.addWidget(self.nav)
        v.addStretch(1)
        note = QLabel("Every step is saved in the experiment folder as you go. Changing a step "
                      "clears the steps after it.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        note.setContentsMargins(22, 0, 18, 0)
        v.addWidget(note)
        return side

    def _build_header(self) -> QWidget:
        head = QWidget()
        v = QVBoxLayout(head)
        v.setContentsMargins(30, 22, 30, 8)
        v.setSpacing(4)
        self.page_title = QLabel()
        self.page_title.setObjectName("pageTitle")
        self.page_subtitle = QLabel()
        self.page_subtitle.setObjectName("pageSubtitle")
        self.page_subtitle.setWordWrap(True)
        v.addWidget(self.page_title)
        v.addWidget(self.page_subtitle)
        self.foreign_banner = Banner("warn")
        self.foreign_banner.hide()
        self.toast = Banner("info")
        close = QPushButton("Dismiss")
        close.setObjectName("ghostButton")
        close.clicked.connect(lambda: self.toast.hide())
        self.toast.add_action(close)
        self.toast.hide()
        v.addSpacing(6)
        v.addWidget(self.foreign_banner)
        v.addWidget(self.toast)
        return head

    def _build_footer(self) -> QFrame:
        foot = QFrame()
        foot.setObjectName("footer")
        h = QHBoxLayout(foot)
        h.setContentsMargins(24, 10, 24, 10)
        h.setSpacing(10)
        self.back_btn = QPushButton("←  Back")
        self.back_btn.setObjectName("ghostButton")
        self.back_btn.clicked.connect(self._go_back)
        self.footer_hint = QLabel()
        self.next_btn = QPushButton()
        self.next_btn.clicked.connect(self._go_next)
        h.addWidget(self.back_btn)
        h.addStretch(1)
        h.addWidget(self.footer_hint)
        h.addWidget(self.next_btn)
        return foot

    def _scroll_page(self, cards) -> QScrollArea:
        column = QWidget()
        column.setObjectName("pageBody")
        column.setMaximumWidth(1080)
        v = QVBoxLayout(column)
        v.setContentsMargins(30, 6, 30, 26)
        v.setSpacing(14)
        for card in cards:
            v.addWidget(card)
        v.addStretch(1)
        body = QWidget()
        body.setObjectName("pageBody")
        h = QHBoxLayout(body)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(column, 1)
        scroll = QScrollArea()
        scroll.setObjectName("pageScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        return scroll

    @staticmethod
    def _field(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    # ------------------------------------------------------------------ 1 · Experiment
    def _build_experiment_page(self):
        box = Card("Experiment folder")
        self.sec_load = box

        # Empty state: a drop zone with the folder picker and the recent experiments.
        self.drop_zone = QFrame()
        self.drop_zone.setObjectName("dropZone")
        dz = QVBoxLayout(self.drop_zone)
        dz.setContentsMargins(24, 22, 24, 20)
        dz.setSpacing(6)
        dz_title = QLabel("Choose the experiment folder")
        dz_title.setObjectName("dropTitle")
        dz_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dz_hint = muted("It holds the camera frames with their log (veddac/ + VDCCam.log) and the "
                        "MTS sensor file (mts/specimen.dat). You can also drop the folder here.")
        dz_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        choose = QPushButton("Choose folder…")
        choose.setObjectName("primaryButton")
        choose.clicked.connect(self._on_open_root)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(choose)
        row.addStretch(1)
        dz.addWidget(dz_title)
        dz.addWidget(dz_hint)
        dz.addSpacing(6)
        dz.addLayout(row)
        self.recent_title = QLabel("RECENT")
        self.recent_title.setObjectName("bigCaption")
        self.recent_list = QVBoxLayout()
        self.recent_list.setSpacing(0)
        dz.addSpacing(8)
        dz.addWidget(self.recent_title, 0, Qt.AlignmentFlag.AlignHCenter)
        dz.addLayout(self.recent_list)
        box.body.addWidget(self.drop_zone)

        # Chosen folder: name + path + Change.
        self.folder_row = QFrame()
        self.folder_row.setObjectName("folderRow")
        fr = QHBoxLayout(self.folder_row)
        fr.setContentsMargins(14, 10, 12, 10)
        fr.setSpacing(12)
        glyph = QLabel()
        icon = QIcon(os.path.join(style.ICON_DIR, "folder-open.svg"))
        if icon.isNull():  # the icon is decoration only
            glyph.setText("▤")
            glyph.setObjectName("folderGlyph")
        else:
            glyph.setPixmap(icon.pixmap(26, 26))
        fr.addWidget(glyph)
        names = QVBoxLayout()
        names.setSpacing(0)
        self.folder_name = ElidedLabel("", Qt.TextElideMode.ElideRight)
        self.folder_name.setObjectName("folderName")
        self.root_edit = ElidedLabel("")
        self.root_edit.setObjectName("muted")
        names.addWidget(self.folder_name)
        names.addWidget(self.root_edit)
        fr.addLayout(names, 1)
        change = QPushButton("Change…")
        change.clicked.connect(self._on_open_root)
        fr.addWidget(change)
        box.body.addWidget(self.folder_row)

        # The two inputs, resolved below the folder and checked as they are typed.
        self.inputs_box = clear_widget()
        grid = QGridLayout(self.inputs_box)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        self.images_edit = QLineEdit(DEFAULT_IMAGES_SUBDIR)
        self.sensor_edit = QLineEdit(DEFAULT_SENSOR_REL)
        self.images_status = QLabel()
        self.sensor_status = QLabel()
        for edit, status in ((self.images_edit, self.images_status), (self.sensor_edit, self.sensor_status)):
            edit.setPlaceholderText("relative to the folder, or an absolute path")
            edit.textEdited.connect(lambda *_: self._inputs_timer.start())
            status.setObjectName("readout")
            status.setTextFormat(Qt.TextFormat.RichText)
            status.setWordWrap(True)
        img_browse = QPushButton("Browse…")
        img_browse.clicked.connect(self._on_browse_images)
        sen_browse = QPushButton("Browse…")
        sen_browse.clicked.connect(self._on_browse_sensor)
        grid.addWidget(self._field("Images"), 0, 0)
        grid.addWidget(self.images_edit, 0, 1)
        grid.addWidget(img_browse, 0, 2)
        grid.addWidget(self.images_status, 1, 1, 1, 2)
        grid.setRowMinimumHeight(2, 6)
        grid.addWidget(self._field("Sensor data"), 3, 0)
        grid.addWidget(self.sensor_edit, 3, 1)
        grid.addWidget(sen_browse, 3, 2)
        grid.addWidget(self.sensor_status, 4, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        box.body.addWidget(self.inputs_box)

        self.project_banner = Banner("info")
        box.body.addWidget(self.project_banner)
        self.loaded_banner = Banner("success")
        box.body.addWidget(self.loaded_banner)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.load_summary = muted("", wrap=True)
        self.fresh_btn = QPushButton("Start fresh…")
        self.fresh_btn.setObjectName("dangerButton")
        self.fresh_btn.clicked.connect(self._on_start_fresh)
        self.resume_btn = QPushButton("Resume project")
        self.resume_btn.setObjectName("primaryButton")
        self.resume_btn.clicked.connect(lambda: self._on_load(resume=True))
        self.load_btn = QPushButton("Load experiment")
        self.load_btn.setObjectName("primaryButton")
        self.load_btn.clicked.connect(lambda: self._on_load())
        actions.addWidget(self.load_summary, 1)
        actions.addWidget(self.fresh_btn)
        actions.addWidget(self.resume_btn)
        actions.addWidget(self.load_btn)
        box.body.addLayout(actions)

        spec = Card("Specimen", "The reference cross-section and the material model. They feed the "
                                "stress curves and the measures only: changing them never "
                                "discards tracking.")
        self.sec_specimen = spec
        st = self.engine.state
        row = QHBoxLayout()
        row.setSpacing(8)
        self.width_edit = QLineEdit(f"{st.material_width:g}")
        self.thickness_edit = QLineEdit(f"{st.material_thickness:g}")
        for label, edit in (("Width", self.width_edit), ("Thickness", self.thickness_edit)):
            edit.setValidator(self._mm_validator())
            edit.setFixedWidth(84)
            edit.setAlignment(Qt.AlignmentFlag.AlignRight)
            edit.editingFinished.connect(self._on_material_param_changed)
            row.addWidget(self._field(label))
            row.addWidget(edit)
            row.addWidget(muted("mm", wrap=False))
            row.addSpacing(14)
        self.a0_label = pill("", "accent")
        row.addWidget(self.a0_label)
        row.addStretch(1)
        spec.body.addLayout(row)
        self.incompressible_chk = QCheckBox("Incompressible material")
        self.incompressible_chk.setChecked(st.incompressible)
        self.incompressible_chk.toggled.connect(self._on_material_param_changed)
        inc_row = QHBoxLayout()
        inc_row.addWidget(self.incompressible_chk)
        inc_row.addWidget(muted("enables true (Cauchy) stress and the incompressible strain "
                                "prediction", wrap=True), 1)
        spec.body.addLayout(inc_row)
        return [box, spec]

    # ------------------------------------------------------------------ 2 · Sync & crop
    def _build_sync_page(self):
        box = Card("Signals")
        self.sec_channel = box
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        self.force_box = SegmentedControl()
        self._populate_force_box(("Clamp A", "Clamp B"))
        self.force_box.currentIndexChanged.connect(self._on_force_channel_changed)
        grid.addWidget(self._field("Force"), 0, 0)
        grid.addWidget(self.force_box, 0, 1, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self._field("Displacement"), 1, 0)
        grid.addWidget(muted("clamp A + clamp B (always the sum)", wrap=False), 1, 1)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-60000.0, 60000.0)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setSingleStep(1.0)
        self.offset_spin.setSuffix(" ms")
        self.offset_spin.setFixedWidth(130)
        self.offset_spin.setKeyboardTracking(False)  # apply on Enter/focus-out, not per keystroke
        self.offset_spin.valueChanged.connect(self._on_offset_changed)
        offset_row = QHBoxLayout()
        offset_row.setSpacing(8)
        offset_row.addWidget(self.offset_spin)
        offset_row.addWidget(info_tip(sync.OFFSET_CONVENTION))
        offset_row.addWidget(muted("positive = the sensor recorded later than the camera"), 1)
        grid.addWidget(self._field("Time offset"), 2, 0)
        grid.addLayout(offset_row, 2, 1)
        grid.setColumnStretch(1, 1)
        box.body.addLayout(grid)

        crop = Card("Experiment window", "Drag the shaded window on the plot, or the slider "
                                         "below it. The tracked frames are the images inside.")
        self.sec_crop = crop
        self.show_images_chk = QPushButton("Image frames")
        self.show_images_chk.setObjectName("chip")
        self.show_images_chk.setCheckable(True)
        self.show_images_chk.setChecked(True)
        self.show_images_chk.setToolTip("Show where the camera frames fall on the sensor signal.")
        self.show_images_chk.toggled.connect(self._on_show_images_toggled)
        crop.add_header_widget(self.show_images_chk)

        self.crop_plot = SignalPlot(x_label="time (s)", y_label="force (N)", min_height=230)
        self.crop_plot.set_placeholder("Load an experiment to see its force signal.")
        self.crop_plot.spanMoved.connect(self._on_crop_span_moved)
        self.crop_plot.spanEdited.connect(self._on_crop_span_edited)
        crop.body.addWidget(self.crop_plot, 3)
        self.crop_range = RangeSlider()
        self.crop_range.valuesMoved.connect(self._on_crop_moved)
        self.crop_range.valuesChanged.connect(self._on_crop_changed)
        crop.body.addWidget(self.crop_range)
        read = QHBoxLayout()
        self.crop_label = QLabel("—")
        self.crop_label.setObjectName("readout")
        self.crop_label.setTextFormat(Qt.TextFormat.RichText)
        self.crop_full_btn = QPushButton("Whole recording")
        self.crop_full_btn.setObjectName("ghostButton")
        self.crop_full_btn.clicked.connect(self._on_crop_full)
        read.addWidget(self.crop_label, 1)
        read.addWidget(self.crop_full_btn)
        crop.body.addLayout(read)
        crop.body.addWidget(divider())
        self.fd_plot = SignalPlot(x_label="displacement (mm)", y_label="force (N)", min_height=200)
        self.fd_plot.set_placeholder("Force against displacement appears here.")
        crop.body.addWidget(self.fd_plot, 2)
        return [box, crop]

    # ------------------------------------------------------------------ 3 · Reference
    def _build_reference_page(self):
        box = Card("Search window", "The reference is searched only inside this part of the "
                                    "experiment window: keep it on the start of the loading ramp.")
        self.sec_reference = box
        self.ref_time_plot = SignalPlot(x_label="time (s)", y_label="force (N)", min_height=200)
        self.ref_time_plot.set_placeholder("The experiment window appears here.")
        self.ref_time_plot.spanMoved.connect(self._on_search_span_moved)
        self.ref_time_plot.spanEdited.connect(self._on_search_span_edited)
        box.body.addWidget(self.ref_time_plot, 3)
        self.search_range = RangeSlider()
        self.search_range.valuesMoved.connect(self._on_ref_window_changed)
        box.body.addWidget(self.search_range)
        read = QHBoxLayout()
        self.search_label = QLabel("—")
        self.search_label.setObjectName("readout")
        self.search_label.setTextFormat(Qt.TextFormat.RichText)
        whole = QPushButton("Whole window")
        whole.setObjectName("ghostButton")
        whole.clicked.connect(self._on_search_full)
        read.addWidget(self.search_label, 1)
        read.addWidget(whole)
        box.body.addLayout(read)
        box.body.addWidget(divider())
        self.ref_plot = SignalPlot(x_label="displacement (mm)", y_label="force (N)", min_height=200)
        self.ref_plot.set_placeholder("Force against displacement in the search window.")
        box.body.addWidget(self.ref_plot, 2)

        method = Card("Method")
        self.sec_method = method
        row = QHBoxLayout()
        row.setSpacing(8)
        self.algo_box = QComboBox()
        for name in REGISTRY:
            self.algo_box.addItem(name)
        self.algo_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.algo_box.setMinimumContentsLength(18)
        self.algo_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.algo_box.currentTextChanged.connect(self._on_algorithm_changed)
        # Pre-force threshold (N) for the "Set preforce" algorithm; a parameter, not a step input,
        # so it is read only at detect time and never invalidates downstream state.
        self.preforce_label = self._field("Threshold")
        self.preforce_spin = QDoubleSpinBox()
        self.preforce_spin.setRange(0.0, 1e6)
        self.preforce_spin.setDecimals(3)
        self.preforce_spin.setSingleStep(0.1)
        self.preforce_spin.setSuffix(" N")
        self.preforce_spin.setValue(DEFAULT_PREFORCE_N)
        self.preforce_spin.setFixedWidth(110)
        self.detect_btn = QPushButton("Find reference")
        self.detect_btn.setObjectName("primaryButton")
        self.detect_btn.clicked.connect(self._on_detect_reference)
        row.addWidget(self.algo_box, 1)
        row.addWidget(self.preforce_label)
        row.addWidget(self.preforce_spin)
        row.addWidget(self.detect_btn)
        method.body.addLayout(row)
        self.algo_hint = muted()
        method.body.addWidget(self.algo_hint)
        self.method_error = Banner("error")
        self.method_error.hide()
        method.body.addWidget(self.method_error)

        result = Card("Reference frame")
        self.sec_result = result
        self.ref_tiles = clear_widget()
        tiles = QHBoxLayout(self.ref_tiles)
        tiles.setContentsMargins(0, 0, 0, 0)
        tiles.setSpacing(10)
        self.tile_ref = _StatTile("Reference")
        self.tile_last = _StatTile("Last frame")
        self.tile_frames = _StatTile("Tracked frames")
        arrow = QLabel("→")
        arrow.setObjectName("arrow")
        tiles.addWidget(self.tile_ref, 1)
        tiles.addWidget(arrow)
        tiles.addWidget(self.tile_last, 1)
        tiles.addWidget(self.tile_frames, 1)
        result.body.addWidget(self.ref_tiles)
        self.ref_label = muted("No reference yet. Pick a method and press Find reference, or type "
                               "a frame below.")
        result.body.addWidget(self.ref_label)
        adjust = QHBoxLayout()
        adjust.setSpacing(8)
        self.ref_spin = QSpinBox()
        # Each applied value re-scopes the core range (discarding tracking); never apply the
        # intermediate numbers of a multi-digit entry.
        self.ref_spin.setKeyboardTracking(False)
        self.ref_spin.setFixedWidth(110)
        self.ref_spin.setPrefix("frame ")
        self.ref_spin.valueChanged.connect(self._on_ref_override)
        self.show_ref_btn = QPushButton("Show in main window")
        self.show_ref_btn.setObjectName("ghostButton")
        self.show_ref_btn.clicked.connect(self._show_reference_frame)
        adjust.addWidget(self._field("Set by hand"))
        adjust.addWidget(self.ref_spin)
        adjust.addWidget(info_tip("Type a frame and press Enter, or use the arrows, to move the "
                                  "reference by hand. The last frame stays at the end of the "
                                  "experiment window."))
        adjust.addStretch(1)
        adjust.addWidget(self.show_ref_btn)
        result.body.addLayout(adjust)
        return [method, result, box]

    # ------------------------------------------------------------------ 4 · Track
    def _build_track_page(self):
        box = Card("Track in the main window", "The tracked range is set from the reference. Use "
                                               "the main window's toolbar for the rest; this list "
                                               "follows along.")
        self.sec_handoff = box
        self.row_range = _ChecklistRow("Tracked range")
        self.row_roi = _ChecklistRow("Region of interest")
        self.row_seeds = _ChecklistRow("Seed points")
        self.row_track = _ChecklistRow("Tracking")
        self.row_cleanup = _ChecklistRow("Cleanup  (optional)")
        for i, row in enumerate((self.row_range, self.row_roi, self.row_seeds, self.row_track,
                                 self.row_cleanup)):
            if i:
                box.body.addWidget(divider())
            box.body.addWidget(row)
        actions = QHBoxLayout()
        go = QPushButton("Show reference frame in the main window")
        go.clicked.connect(self._show_reference_frame)
        actions.addWidget(go)
        actions.addStretch(1)
        box.body.addSpacing(4)
        box.body.addLayout(actions)
        self.track_banner = Banner("success", "Tracking is saved in the experiment folder. "
                                              "Continue to <b>Analyze</b>.")
        box.body.addWidget(self.track_banner)
        return [box]

    # ------------------------------------------------------------------ 5 · Analyze
    def _build_analyze_page(self):
        results = Card("Results")
        self.sec_plot = results
        self.results_tabs = SegmentedControl()
        for key, label in _RESULT_VIEWS:
            self.results_tabs.addItem(label, key)
        self.results_tabs.currentIndexChanged.connect(self._on_results_tab)
        results.body.addWidget(self.results_tabs, 0, Qt.AlignmentFlag.AlignLeft)
        self.results_plot = SignalPlot(min_height=280)
        self.results_plot.set_placeholder("Track points in the main window to see the strains.")
        results.body.addWidget(self.results_plot, 1)
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tile_e1 = _StatTile("Final ε₁", compact=True)
        self.tile_e2 = _StatTile("Final ε₂", compact=True)
        self.tile_stress = _StatTile("Peak stress", compact=True)
        self.tile_points = _StatTile("Points", compact=True)
        for tile, tip in ((self.tile_e1, "Major principal strain at the last tracked frame."),
                          (self.tile_e2, "Minor principal strain at the last tracked frame."),
                          (self.tile_stress, "Highest nominal (first Piola–Kirchhoff) stress."),
                          (self.tile_points, "Active points in the homogeneous fit.")):
            tile.setToolTip(tip)
            tiles.addWidget(tile, 1)
        results.body.addLayout(tiles)
        buttons = QHBoxLayout()
        self.popout_btn = QPushButton("Open as figure…")
        self.popout_btn.setToolTip("Open this chart in a matplotlib window (zoom, pan, save as image).")
        self.popout_btn.clicked.connect(self._open_current_plot)
        self.gauge_btn = QPushButton("Direction gauge")
        self.gauge_btn.setToolTip("Step through the frames with the principal strain axes drawn on them.")
        self.gauge_btn.clicked.connect(self._open_gauge)
        buttons.addWidget(self.popout_btn)
        buttons.addWidget(self.gauge_btn)
        buttons.addStretch(1)
        results.body.addLayout(buttons)

        ransac = Card("Outlier filter (RANSAC)",
                      "Fits one homogeneous affine motion (reference → last frame) to all active "
                      "points and removes the points that do not follow it. Undo it in the main "
                      "window's Cleanup.")
        self.sec_ransac = ransac
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.ransac_sample = QSpinBox()
        self.ransac_sample.setRange(kinematics.MIN_FIT_POINTS, 50)
        self.ransac_sample.setValue(6)
        self.ransac_reproj = QDoubleSpinBox()
        self.ransac_reproj.setRange(0.1, 50.0)
        self.ransac_reproj.setSingleStep(0.5)
        self.ransac_reproj.setDecimals(2)
        self.ransac_reproj.setSuffix(" px")
        self.ransac_reproj.setValue(3.0)
        self.ransac_iters = QSpinBox()
        self.ransac_iters.setRange(10, 100000)
        self.ransac_iters.setValue(2000)
        self.ransac_conf = QDoubleSpinBox()
        self.ransac_conf.setRange(0.50, 0.99999)
        self.ransac_conf.setDecimals(5)
        self.ransac_conf.setSingleStep(0.001)
        self.ransac_conf.setValue(0.99)
        for i, (label, widget) in enumerate((("Threshold", self.ransac_reproj),
                                             ("Points per fit", self.ransac_sample),
                                             ("Max iterations", self.ransac_iters),
                                             ("Confidence", self.ransac_conf))):
            widget.setMinimumWidth(110)
            grid.addWidget(self._field(label), i // 2, (i % 2) * 2)
            grid.addWidget(widget, i // 2, (i % 2) * 2 + 1)
            # Recompute the red outlier preview as any parameter changes (a no-op while the
            # preview is off), after a short pause so typing stays responsive.
            widget.valueChanged.connect(lambda *_: self._preview_timer.start())
        grid.setColumnStretch(4, 1)
        grid.setColumnMinimumWidth(2, 0)
        ransac.body.addLayout(grid)
        row = QHBoxLayout()
        self.show_outliers_chk = QCheckBox("Preview outliers on the canvas")
        self.show_outliers_chk.setToolTip(
            "Color the points RANSAC would drop in red on the main canvas, live, without applying.")
        self.show_outliers_chk.toggled.connect(self._on_show_outliers_toggled)
        self.ransac_status = muted("")
        self.ransac_btn = QPushButton("Remove outliers")
        self.ransac_btn.setObjectName("primaryButton")
        self.ransac_btn.clicked.connect(self._on_apply_ransac)
        row.addWidget(self.show_outliers_chk)
        row.addWidget(self.ransac_status, 1)
        row.addWidget(self.ransac_btn)
        ransac.body.addLayout(row)

        mech = Card("Mechanics")
        self.sec_mechanics = mech
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        self.force_basis_box = SegmentedControl()
        self.force_basis_box.addItem("Change from reference", "reference_change",
                                     "Stress from the force change since the reference frame.")
        self.force_basis_box.addItem("Absolute force", "absolute",
                                     "Stress from the measured force, including the preload.")
        self.force_basis_box.currentIndexChanged.connect(self._on_material_param_changed)
        grid.addWidget(self._field("Stress from"), 0, 0)
        grid.addWidget(self.force_basis_box, 0, 1, Qt.AlignmentFlag.AlignLeft)
        self.axis_enabled = QCheckBox("Measured")
        self.axis_angle = QDoubleSpinBox()
        self.axis_angle.setRange(-180, 180)
        self.axis_angle.setDecimals(1)
        self.axis_angle.setKeyboardTracking(False)  # apply on Enter/focus-out, not per keystroke
        self.axis_angle.setSuffix("°")
        self.axis_angle.setFixedWidth(100)
        self.axis_enabled.toggled.connect(self._on_material_param_changed)
        self.axis_enabled.toggled.connect(lambda on: self.axis_angle.setEnabled(on))
        self.axis_angle.valueChanged.connect(self._on_material_param_changed)
        axis_row = QHBoxLayout()
        axis_row.setSpacing(8)
        axis_row.addWidget(self.axis_enabled)
        axis_row.addWidget(self.axis_angle)
        axis_row.addWidget(muted("clockwise from the image +x axis, in the reference image"), 1)
        grid.addWidget(self._field("Loading axis"), 1, 0)
        grid.addLayout(axis_row, 1, 1)
        grid.setColumnStretch(1, 1)
        mech.body.addLayout(grid)
        mech.body.addWidget(muted(
            "Without a measured axis the major principal stretch is taken as axial (tensile tests "
            "only). True stress assumes incompressible uniaxial deformation; the lateral "
            "prediction also assumes equal transverse stretches."))
        return [results, ransac, mech]

    # ------------------------------------------------------------------ 6 · Export
    def _build_export_page(self):
        box = Card("Coordinates and aligned sensor data",
                   "tracked_coords.npy (frames × points × 2, the active points valid on every "
                   "frame), point_indices.npy and aligned_data.csv (per frame: time, displacement "
                   "and force zeroed at the reference), in a new export folder.")
        self.sec_export = box
        row = QHBoxLayout()
        self.export_info = muted("—")
        self.open_export_btn = QPushButton("Open folder")
        self.open_export_btn.setObjectName("ghostButton")
        self.open_export_btn.clicked.connect(self._open_export_folder)
        self.open_export_btn.hide()
        self.export_btn = QPushButton("Export data")
        self.export_btn.setObjectName("primaryButton")
        self.export_btn.clicked.connect(self._on_export)
        row.addWidget(self.export_info, 1)
        row.addWidget(self.open_export_btn)
        row.addWidget(self.export_btn)
        box.body.addLayout(row)

        measures = Card("Derived measures (CSV)",
                        "One row per tracked frame in measures.csv. frame_global, time_s and "
                        "in_range are always written. Stresses are in MPa (N/mm²); the force sign "
                        "is as recorded.")
        self.sec_measures = measures
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(6)
        self.measure_checks = {}
        optional = [key for key, _header, always in MEASURE_COLUMNS if not always]
        rows = (len(optional) + 1) // 2
        for i, key in enumerate(optional):
            chk = QCheckBox(_MEASURE_LABELS.get(key, key))
            chk.setToolTip(f"CSV column: {key}")
            chk.setChecked(True)
            self.measure_checks[key] = chk
            grid.addWidget(chk, i % rows, i // rows)
        grid.setColumnStretch(2, 1)
        measures.body.addLayout(grid)
        pick = QHBoxLayout()
        pick.setSpacing(14)
        for text, value in (("Select all", True), ("Select none", False)):
            link = QPushButton(text)
            link.setObjectName("linkButton")
            link.setCursor(Qt.CursorShape.PointingHandCursor)
            link.clicked.connect(lambda _=False, v=value: self._check_all_measures(v))
            pick.addWidget(link)
        pick.addStretch(1)
        measures.body.addLayout(pick)
        measures.body.addWidget(divider())
        mrow = QHBoxLayout()
        self.measures_info = muted("—")
        self.open_measures_btn = QPushButton("Open folder")
        self.open_measures_btn.setObjectName("ghostButton")
        self.open_measures_btn.clicked.connect(self._open_project_folder)
        self.open_measures_btn.hide()
        self.measures_btn = QPushButton("Export measures")
        self.measures_btn.setObjectName("primaryButton")
        self.measures_btn.clicked.connect(self._on_export_measures)
        mrow.addWidget(self.measures_info, 1)
        mrow.addWidget(self.open_measures_btn)
        mrow.addWidget(self.measures_btn)
        measures.body.addLayout(mrow)
        return [box, measures]

    # ================================================================== navigation
    def _locked(self, step: int) -> bool:
        st = self.engine.state
        if step in (SYNC_CROP, REFERENCE):
            return not st.done(Step.LOAD)
        if step == TRACK:
            return not st.done(Step.REFERENCE)
        if step in (ANALYZE, EXPORT):
            return not self.engine.ready
        return False

    def _furthest_step(self) -> int:
        st = self.engine.state
        if self.engine.ready:
            return ANALYZE
        if st.done(Step.REFERENCE):
            return TRACK
        if st.done(Step.LOAD):
            return SYNC_CROP
        return EXPERIMENT

    def _go_to_step(self, step: int) -> None:
        if not 0 <= step < len(STEP_TITLES) or self._locked(step):
            return
        self._page = step
        self.stack.setCurrentIndex(step)
        self.nav.set_current(step)
        self.page_title.setText(STEP_TITLES[step])
        self.page_subtitle.setText(STEP_SUBTITLES[step])
        if step == ANALYZE and self._results_dirty:
            self._refresh_results()
        self._update_footer()

    def _go_next(self) -> None:
        self._go_to_step(self._page + 1)

    def _go_back(self) -> None:
        self._go_to_step(self._page - 1)

    def _step_done(self, step: int) -> bool:
        st = self.engine.state
        return {EXPERIMENT: st.done(Step.LOAD), SYNC_CROP: st.done(Step.CROP),
                REFERENCE: st.done(Step.REFERENCE), TRACK: self.engine.ready,
                ANALYZE: self.engine.ready, EXPORT: st.done(Step.EXPORT)}[step]

    def _update_footer(self) -> None:
        page = self._page
        self.back_btn.setEnabled(page > 0)
        nxt = page + 1
        if nxt >= len(STEP_TITLES):
            self.next_btn.hide()
            self.footer_hint.setText("")
            return
        self.next_btn.show()
        self.next_btn.setText(f"Next: {STEP_TITLES[nxt]}  →".replace("&", "&&"))
        locked = self._locked(nxt)
        self.next_btn.setEnabled(not locked)
        self.footer_hint.setText(_LOCK_HINTS.get(nxt, "") if locked else "")
        name = "primaryButton" if not locked and self._step_done(page) else ""
        if self.next_btn.objectName() != name:
            self.next_btn.setObjectName(name)
            repolish(self.next_btn)

    def _update_nav(self) -> None:
        st, ctx = self.engine.state, self.ctx
        loaded = st.done(Step.LOAD)
        name = os.path.basename(os.path.normpath(st.root)) if loaded and st.root else ""
        self.sidebar_experiment.setText(name or "No experiment loaded")
        statuses = []
        if loaded:
            statuses.append(("done", f"{st.image_log.n_images} images · {st.sensor.n_samples:,} samples"))
        else:
            cand = os.path.basename(os.path.normpath(self._root_candidate)) if self._root_candidate else ""
            statuses.append(("open", f"{cand} — not loaded" if cand else "Choose a folder"))
        if loaded:
            channel = {"A": "clamp A", "B": "clamp B"}.get(st.force_channel, st.force_channel)
            t = st.sensor.time_s
            window = t[st.crop_end] - t[st.crop_start] if st.crop_end is not None else 0.0
            statuses.append(("done", f"{channel} · {st.offset_ms:g} ms · {window:.1f} s"))
        else:
            statuses.append(("locked", "Channels, offset, window"))
        if st.done(Step.REFERENCE):
            statuses.append(("done", f"Frame {st.ref_image_global} → {st.last_image_global}"))
        else:
            statuses.append(("open" if loaded else "locked", "Find the zero-stress frame"))
        if self.engine.ready:
            statuses.append(("done", f"{ctx.n_active} points × {ctx.frame_count} frames"))
        else:
            statuses.append(("open" if st.done(Step.REFERENCE) else "locked", "ROI, seeds, tracking"))
        statuses.append(("done" if self.engine.ready else "locked", "Strains, stress, outliers"))
        if st.done(Step.EXPORT):
            statuses.append(("done", "Exported"))
        else:
            statuses.append(("open" if self.engine.ready else "locked", "Coordinates & measures"))
        for i, (state, subtitle) in enumerate(statuses):
            if self._locked(i):
                state = "locked"
            self.nav.set_status(i, state, subtitle, _LOCK_HINTS.get(i, ""))

    # ================================================================== feedback
    def _notify(self, text: str, kind: str = "info") -> None:
        """A dismissible message under the page title (also in the main status bar)."""
        self.toast.set_message(text.replace("\n", "<br>"), kind)
        self.toast.show()
        self._toast_timer.start()
        self.ctx.status(text.replace("\n", " "), 8000)

    @contextmanager
    def _busy(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()

    def _run(self, command, *args, **kwargs):
        """Call an engine command; report its refusal in the window and put the widgets back."""
        try:
            return command(*args, **kwargs)
        except SessionError as exc:
            self._notify(str(exc), "warn")
        except (OSError, ValueError, IndexError) as exc:
            QMessageBox.critical(self, "MTS Uniaxial", str(exc))
        self._sync_widgets_from_state()
        return None

    # ================================================================== 1 · load
    def _set_root_candidate(self, root: str) -> None:
        self._root_candidate = root
        self.root_edit.setText(root)
        self.folder_name.setText(os.path.basename(os.path.normpath(root)) if root else "")
        # A folder holding a project shows the files resuming it uses (the engine refuses other
        # files for a resume); otherwise the default locations.
        saved = self.engine.saved_inputs(root) if root else None
        self.images_edit.setText(self._rel(saved[0]) if saved else DEFAULT_IMAGES_SUBDIR)
        self.sensor_edit.setText(self._rel(saved[1]) if saved else DEFAULT_SENSOR_REL)
        self._validate_inputs()

    def _rel(self, path: str) -> str:
        """Show a picked path relative to the current root; fall back to absolute if impossible."""
        root = self._root_candidate
        if not root:
            return path
        try:
            return os.path.relpath(path, root)
        except ValueError:  # different drive on Windows — no relative form exists
            return path

    def _image_count(self, log_path: str):
        """Frames listed in an image log (cached by file signature), or an error message."""
        try:
            stat = os.stat(log_path)
        except OSError as exc:
            return None, str(exc)
        key = (log_path, stat.st_mtime_ns, stat.st_size)
        if key not in self._log_cache:
            try:
                self._log_cache = {key: (parsers.parse_image_log(log_path).n_images, None)}
            except Exception as exc:  # shown as the field's problem; Load reports it in full
                self._log_cache = {key: (None, str(exc).splitlines()[0] if str(exc) else type(exc).__name__)}
        return self._log_cache[key]

    def _validate_inputs(self) -> None:
        """Check the two inputs below the chosen folder and show what a load would do."""
        self._inputs_timer.stop()
        root = self._root_candidate
        has_root = bool(root)
        self.drop_zone.setVisible(not has_root)
        for widget in (self.folder_row, self.inputs_box):
            widget.setVisible(has_root)
        if not has_root:
            for widget in (self.project_banner, self.loaded_banner, self.fresh_btn,
                           self.resume_btn, self.load_btn):
                widget.hide()
            self.load_summary.setText("")
            self._update_nav()
            return
        check = self.engine.check_inputs(root, self.images_edit.text(), self.sensor_edit.text())
        ok = True
        if check["images"] is not None:
            images_dir, log_path = check["images"]
            count, problem = self._image_count(log_path)
            if problem is None:
                self.images_status.setText(_ok(f"{os.path.basename(log_path)} lists {count} frames"))
            else:
                ok = False
                self.images_status.setText(_bad(f"{os.path.basename(log_path)} cannot be read: {problem}"))
        else:
            ok = False
            self.images_status.setText(_bad(check["images_error"].replace("\n", " — ")))
        if check["sensor"] is not None:
            path = check["sensor"]
            self.sensor_status.setText(_ok(f"{os.path.basename(path)} · {_size_text(path)}"))
        else:
            ok = False
            self.sensor_status.setText(_bad(check["sensor_error"].replace("\n", " — ")))
        for edit, valid in ((self.images_edit, check["images"] is not None),
                            (self.sensor_edit, check["sensor"] is not None)):
            if edit.property("invalid") != (not valid):
                edit.setProperty("invalid", not valid)
                repolish(edit)

        st = self.engine.state
        loaded_here = st.done(Step.LOAD) and _same_path(st.root, root)
        saved = project_io.saved_progress(root) if not loaded_here else None
        if loaded_here:
            self.loaded_banner.set_message(self._loaded_text(), "success")
            self.project_banner.hide()
        elif saved is not None:
            words = _PROGRESS_WORDS.get(saved["step"], "saved")
            n = f", {saved['n_images']} images" if saved["n_images"] else ""
            self.project_banner.set_message(
                f"This folder has a saved MTS project (<b>{words}</b>{n}). <b>Resume</b> restores "
                "the channel, crop, reference and tracking; <b>Start fresh</b> overwrites it.")
        self.loaded_banner.setVisible(loaded_here)
        self.project_banner.setVisible(saved is not None)
        self.load_btn.setVisible(not loaded_here and saved is None)
        self.resume_btn.setVisible(not loaded_here and saved is not None)
        self.fresh_btn.setVisible(loaded_here or saved is not None)
        self.fresh_btn.setText("Start over…" if loaded_here else "Start fresh…")
        for button in (self.load_btn, self.resume_btn, self.fresh_btn):
            button.setEnabled(ok)
        self.load_summary.setText("" if ok else "Fix the inputs above to load the experiment.")
        self._update_nav()

    def _loaded_text(self) -> str:
        st = self.engine.state
        sen, log = st.sensor, st.image_log
        extra = f" ({sen.n_skipped} unreadable rows skipped)" if sen.n_skipped else ""
        return (f"Loaded <b>{log.n_images} images</b> ({log.time_ms[0] / 1000:.2f}–"
                f"{log.time_ms[-1] / 1000:.2f} s) and <b>{sen.n_samples:,} sensor samples</b> "
                f"({sen.time_s[0]:.2f}–{sen.time_s[-1]:.2f} s){extra}.")

    def _on_open_root(self) -> None:
        start = self._root_candidate or ""
        directory = QFileDialog.getExistingDirectory(self, "Open experiment folder", start)
        if directory:
            self._set_root_candidate(directory)

    def _on_browse_images(self) -> None:
        start = self._root_candidate or ""
        directory = QFileDialog.getExistingDirectory(self, "Select images folder", start)
        if directory:
            self.images_edit.setText(self._rel(directory))
            self._validate_inputs()

    def _on_browse_sensor(self) -> None:
        start = self._root_candidate or ""
        path, _ = QFileDialog.getOpenFileName(self, "Select sensor file", start,
                                              "Sensor data (*.dat *.txt);;All files (*)")
        if path:
            self.sensor_edit.setText(self._rel(path))
            self._validate_inputs()

    def _on_start_fresh(self) -> None:
        root = self._root_candidate
        if root and self.engine.has_project(root):
            answer = QMessageBox.question(
                self, "Start fresh?",
                "This overwrites the MTS project saved in this folder: its reference, tracking "
                "and exports are deleted.\n\nStart fresh?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._on_load(resume=False)

    def _on_load(self, resume=None) -> None:
        """Load the chosen folder. ``resume`` None: ask when a saved project exists (Esc keeps it);
        True / False: resume it or start fresh (the buttons, which already said which)."""
        root = self._root_candidate
        if not root:
            QMessageBox.warning(self, "No folder", "Choose an experiment folder first.")
            return
        if not self.ctx.confirm_unsaved("loading the experiment"):  # it replaces the images
            return
        if not self.engine.has_project(root):
            resume = False
        elif resume is None:  # offer to resume an existing project rather than overwrite it
            # Cancel is the Esc / close-button answer: dismissing the question must never mean
            # "start fresh", which deletes the saved reference and tracking.
            choice = QMessageBox.question(
                self, "Resume project?",
                "An MTS Uniaxial project already exists in this folder.\n\n"
                "Yes: resume it (restore channel, crop, reference and tracking).\n"
                "No: start fresh and overwrite it, including any saved tracking.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes,
            )
            if choice not in (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No):
                self.ctx.status("Load cancelled; the saved MTS project was left untouched.", 8000)
                return
            resume = choice == QMessageBox.StandardButton.Yes
        try:
            self._load(root, resume)
        except ResumeError:
            # The user asked to keep their work. A fresh load wipes reference.json and
            # trackers.npz, so never fall through to it without an explicit second consent:
            # a changed sensor/log file (fingerprint mismatch) or a damaged manifest must not
            # silently destroy the saved tracking.
            overwrite = QMessageBox.question(
                self, "Resume failed",
                "The saved project could not be resumed (its raw sensor/log files changed, "
                "or its manifest is unreadable).\n\n"
                "Start fresh and overwrite the saved project, including any saved tracking?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if overwrite != QMessageBox.StandardButton.Yes:
                self.ctx.status("Load cancelled; the saved MTS project was left untouched.", 8000)
                return
            self._load(root, False)

    def _load(self, root: str, resume: bool) -> None:
        """Run ``load_experiment`` with the GUI's error reporting (a ResumeError propagates)."""
        self._navigate_on_load = True
        try:
            with self._busy():
                self.engine.load_experiment(root, images=self.images_edit.text(),
                                            sensor=self.sensor_edit.text(), resume=resume)
        except ResumeError:
            raise
        except OperationCancelled:
            self.ctx.status("Image loading cancelled; the existing MTS project was left untouched.")
        except (SessionError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
        finally:
            self._navigate_on_load = False

    # drag and drop of an experiment folder anywhere on the window
    @staticmethod
    def _dropped_folder(event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        return paths[0] if len(paths) == 1 and os.path.isdir(paths[0]) else None

    def _set_drop_active(self, active: bool) -> None:
        if self.drop_zone.property("active") != active:
            self.drop_zone.setProperty("active", active)
            repolish(self.drop_zone)

    def dragEnterEvent(self, event) -> None:
        if self._dropped_folder(event):
            event.acceptProposedAction()
            self._set_drop_active(True)

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drop_active(False)
        folder = self._dropped_folder(event)
        if folder:
            event.acceptProposedAction()
            self._set_root_candidate(folder)
            self._go_to_step(EXPERIMENT)

    def _rebuild_recent(self) -> None:
        while self.recent_list.count():
            item = self.recent_list.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        recent = [p for p in self._settings.get("recent", []) if isinstance(p, str) and os.path.isdir(p)]
        for path in recent[:_RECENT_MAX]:
            link = QPushButton(os.path.basename(os.path.normpath(path)) or path)
            link.setObjectName("linkButton")
            link.setToolTip(path)
            link.setCursor(Qt.CursorShape.PointingHandCursor)
            link.clicked.connect(lambda _=False, p=path: self._set_root_candidate(p))
            self.recent_list.addWidget(link, 0, Qt.AlignmentFlag.AlignHCenter)
        self.recent_title.setVisible(bool(recent))

    # ================================================================== 2 · sync & crop
    def _on_force_channel_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        self._run(self.engine.set_force_channel, self.force_box.currentData())

    def _on_offset_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        self._run(self.engine.set_offset, float(self.offset_spin.value()))

    def _on_crop_moved(self, lo: int, hi: int) -> None:
        """Live: the crop slider is being dragged (the value commits on release)."""
        self._show_crop_window(lo, hi)

    def _on_crop_changed(self, lo: int, hi: int) -> None:
        # A crop change invalidates the reference, deletes artifacts and rewrites project files
        # (often on a cloud-synced drive): it is committed once, when the drag ends.
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        self._run(self.engine.set_crop, int(lo), int(hi))

    def _on_crop_full(self) -> None:
        self.crop_range.applyValues(self.crop_range.minimum(), self.crop_range.maximum())

    def _sample_at(self, x: float) -> int:
        t = self._signals().t
        i = int(np.clip(np.searchsorted(t, x), 0, t.size - 1))
        if i > 0 and abs(t[i - 1] - x) <= abs(t[i] - x):
            i -= 1
        return i

    def _on_crop_span_moved(self, x0: float, x1: float) -> None:
        if self._signals() is None:
            return
        lo, hi = self._sample_at(x0), self._sample_at(x1)
        self.crop_range.preview(lo, hi)
        self._show_crop_window(lo, hi, move_span=False)

    def _on_crop_span_edited(self, x0: float, x1: float) -> None:
        if self._signals() is None:
            return
        self.crop_range.applyValues(self._sample_at(x0), self._sample_at(x1))

    def _on_show_images_toggled(self, *_) -> None:
        self._settings["show_images"] = self.show_images_chk.isChecked()
        self._crop_base_key = None
        self._refresh_crop_plot()
        self._refresh_reference_plot()

    # ================================================================== 3 · reference
    def _on_ref_window_changed(self, *_) -> None:
        """Live: the search window moved (it is a detection parameter, not a step)."""
        if self.engine.state.sensor is None:
            return
        self._update_ref_labels()
        self._refresh_reference_plot(base=False)

    def _on_search_full(self) -> None:
        self.search_range.applyValues(self.search_range.minimum(), self.search_range.maximum())

    def _on_search_span_moved(self, x0: float, x1: float) -> None:
        if self._signals() is None:
            return
        self.search_range.preview(self._sample_at(x0), self._sample_at(x1))
        self._update_ref_labels()
        self._refresh_reference_plot(base=False, move_span=False)

    def _on_search_span_edited(self, x0: float, x1: float) -> None:
        if self._signals() is None:
            return
        self.search_range.applyValues(self._sample_at(x0), self._sample_at(x1))

    def _on_algorithm_changed(self, name: str) -> None:
        is_preforce = name == PREFORCE
        self.preforce_label.setVisible(is_preforce)
        self.preforce_spin.setVisible(is_preforce)
        self.algo_hint.setText(_algorithm_hint(name))

    def _on_detect_reference(self) -> None:
        if not self.engine.state.done(Step.CROP):
            return
        self.method_error.hide()
        with self._busy():  # some fits (spring-hinge) block for ~1-3 s
            self._reference_command(
                self.engine.detect_reference, self.algo_box.currentText(),
                search=self.search_range.values(), preforce=self.preforce_spin.value())

    def _on_ref_override(self, value: int) -> None:
        if self._syncing or not self.engine.state.done(Step.CROP):
            return
        self.method_error.hide()
        self._reference_command(self.engine.set_reference, int(value))

    def _reference_command(self, command, *args, **kwargs) -> None:
        try:
            command(*args, **kwargs)
        except SessionError as exc:  # no reference found / outside the sensor coverage
            self.method_error.set_message(str(exc).replace("\n", "<br>"), "error")
            self.method_error.show()
            self.ctx.status(str(exc), 8000)
            self._sync_reference_widgets()  # put the spin box back on the reference that stands
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def _show_reference_frame(self) -> None:
        st = self.engine.state
        if st.ref_image_global is not None:
            self.ctx.set_current_frame(int(st.ref_image_global))
        main = self.ctx.window
        main.raise_()
        main.activateWindow()

    # ================================================================== material parameters
    def _on_material_param_changed(self, *_) -> None:
        """Apply the specimen widgets; each changed concept is one engine command."""
        if self._syncing:
            return
        st = self.engine.state
        # Read every widget BEFORE issuing a command: each command's change event re-syncs all
        # material widgets from the engine, which would overwrite a value not yet applied.
        width = self._read_float(self.width_edit, st.material_width)
        thickness = self._read_float(self.thickness_edit, st.material_thickness)
        incompressible = self.incompressible_chk.isChecked()
        basis = self.force_basis_box.currentData()
        axis = self.axis_angle.value() if self.axis_enabled.isChecked() else None
        # editingFinished also fires on a plain focus change; an unchanged value must not issue
        # (or record) a command.
        if (width, thickness) != (st.material_width, st.material_thickness):
            self.engine.set_specimen(width, thickness)
        if incompressible != st.incompressible:
            self.engine.set_incompressible(incompressible)
        if basis != st.force_basis:
            self.engine.set_force_basis(basis)
        if axis != st.loading_axis_deg:
            self.engine.set_loading_axis(axis)

    def _read_float(self, edit, default):
        """Parse a positive float from a line edit; revert to ``default`` (rewritten) on bad input."""
        try:
            val = float(edit.text().strip())
            if not np.isfinite(val) or val <= 0:
                raise ValueError
        except ValueError:
            edit.setText(f"{default:g}")
            return default
        edit.setText(f"{val:g}")
        return val

    def _update_a0_label(self) -> None:
        self.a0_label.setText(f"A₀ = {self.engine.state.reference_area_mm2:.4g} mm²")

    @staticmethod
    def _mm_validator() -> QDoubleValidator:
        """A positive-millimetre validator with C-locale '.' decimals (independent of system locale)."""
        validator = QDoubleValidator(1e-6, 1e6, 4)
        validator.setLocale(QLocale(QLocale.Language.C))
        return validator

    # ================================================================== RANSAC
    def _ransac_params(self) -> dict:
        return dict(sample_size=self.ransac_sample.value(), reproj=self.ransac_reproj.value(),
                    max_iters=self.ransac_iters.value(), confidence=self.ransac_conf.value())

    def _on_apply_ransac(self) -> None:
        before = self.ctx.n_active
        try:
            # → mask change → plots, preview and gating refresh through the change notifications.
            dropped = self.engine.apply_ransac(**self._ransac_params())
        except SessionError as exc:
            QMessageBox.warning(self, "RANSAC", str(exc))
            return
        if dropped == 0:
            self.ransac_status.setText(f"No outliers: all {before} points kept.")
        else:
            self.ransac_status.setText(
                f"Removed {dropped} outlier(s); {before - dropped} of {before} points kept. "
                "Undo in the main window's Cleanup.")

    def _on_show_outliers_toggled(self, checked: bool) -> None:
        if checked:
            if not self._outlier_overlay_on:
                self.ctx.add_overlay(self._paint_outliers)
                self._outlier_overlay_on = True
            self._refresh_outlier_preview()
        else:
            self._outlier_mask = None
            if self._outlier_overlay_on:
                self.ctx.remove_overlay(self._paint_outliers)
                self._outlier_overlay_on = False
            self.ransac_status.setText("")
            self.ctx.request_redraw()

    def _refresh_outlier_preview(self, *_) -> None:
        """Recompute the red outlier mask and redraw. No-op unless the preview is on."""
        self._preview_timer.stop()
        if not self.show_outliers_chk.isChecked():
            return
        try:
            outliers, info = self.engine.ransac_outliers(**self._ransac_params())
        except ValueError as exc:
            outliers, info = None, str(exc)
        self._outlier_mask = outliers
        if outliers is None:
            self.ransac_status.setText(info)
        else:
            self.ransac_status.setText(
                f"<b>{int(outliers.sum())}</b> of {outliers.size} points would be removed "
                "(red on the canvas).")
        self.ctx.request_redraw()

    def _paint_outliers(self, painter, ctx) -> None:
        """Canvas overlay: draw the previewed RANSAC outliers as red dots at the current frame."""
        mask = self._outlier_mask
        if mask is None:
            return
        coords = ctx.coords(active_only=True)
        cut = ctx.current_cut
        if coords is None or cut is None or coords.shape[1] != mask.size:
            return
        pts = coords[cut]
        painter.setPen(QPen(_OUTLIER_COLOR, 1))
        painter.setBrush(QBrush(_OUTLIER_COLOR))
        for i in np.nonzero(mask)[0]:
            painter.drawEllipse(ctx.image_to_screen(float(pts[i][0]), float(pts[i][1])), 4, 4)

    # ================================================================== results
    def _on_results_tab(self, *_) -> None:
        self._settings["results_view"] = self.results_tabs.currentData()
        self._refresh_results()

    def _refresh_results(self) -> None:
        """Redraw the Analyze chart and read-outs (only while that page shows; else later)."""
        if self._page != ANALYZE or not self.isVisible():
            self._results_dirty = True
            return
        self._results_dirty = False
        engine, plot = self.engine, self.results_plot
        plot.clear()
        incompressible = engine.state.incompressible
        self.results_tabs.setItemEnabled(self.results_tabs.findData("cauchy"), incompressible)
        series = engine.kinematics()
        force = engine.per_frame_force_N()
        a0 = engine.state.reference_area_mm2
        if series is None or force is None:
            for tile in (self.tile_e1, self.tile_e2, self.tile_stress, self.tile_points):
                tile.set("—")
            return
        pk = force / a0 if a0 > 0 else np.full_like(force, np.nan)
        view = self.results_tabs.currentData()
        if view == "cauchy" and not incompressible:
            self.results_tabs.setCurrentIndex(self.results_tabs.findData("pk"))
            return  # the tab change redraws
        if view == "strain_time":
            plot.set_labels("time (s)", "linear strain (%)")
            plot.set_series("e1", series.time_s, series.eps_1 * 100, color=style.E1, width=1.8,
                            label="ε₁  major", z=2)
            plot.set_series("e2", series.time_s, series.eps_2 * 100, color=style.E2, width=1.8,
                            label="ε₂  minor", z=1)
            if incompressible:
                plot.set_series("ico", series.time_s, series.eps_2_ico * 100,
                                color=style.PREDICTION, width=1.4, dash=True,
                                label="ε₂  incompressible prediction")
            plot.set_hover("e1", lambda x, y: f"t {x:.2f} s   ε₁ {y:+.3f} %")
        elif view == "strain_strain":
            plot.set_labels("ε₁  major principal strain (%)", "ε₂  minor principal strain (%)")
            plot.set_series("e2", series.eps_1 * 100, series.eps_2 * 100, color=style.E2,
                            width=1.8, label="measured", z=1)
            if incompressible and engine.state.loading_axis_deg is None:
                plot.set_series("ico", series.eps_1 * 100, series.eps_2_ico * 100,
                                color=style.PREDICTION, width=1.4, dash=True,
                                label="incompressible prediction")
            plot.set_hover("e2", lambda x, y: f"ε₁ {x:+.3f} %   ε₂ {y:+.3f} %")
        else:
            true = view == "cauchy"
            y = series.axial_lambda * pk if true else pk
            plot.set_labels("axial engineering strain λ − 1 (%)",
                            "true stress σ (MPa)" if true else "nominal stress P (MPa)")
            plot.set_series("stress", (series.axial_lambda - 1) * 100, y,
                            color=style.TRUE_STRESS if true else style.STRESS, width=2.0)
            plot.set_hover("stress", lambda x, y: f"strain {x:.3f} %   {y:.4g} MPa")
        plot.legend_corner = "top-left" if view != "strain_strain" else "bottom-left"

        def last(values):
            finite = np.flatnonzero(np.isfinite(values))
            return float(values[finite[-1]]) if finite.size else float("nan")
        e1, e2 = last(series.eps_1), last(series.eps_2)
        self.tile_e1.set("—" if not np.isfinite(e1) else f"{e1 * 100:+.3g} %")
        self.tile_e2.set("—" if not np.isfinite(e2) else f"{e2 * 100:+.3g} %")
        peak = np.nanmax(pk) if np.isfinite(pk).any() else float("nan")
        self.tile_stress.set("—" if not np.isfinite(peak) else f"{peak:.3g} MPa",
                             engine.state.force_basis.replace("_", " "))
        self.tile_points.set(f"{self.ctx.n_active:,}", f"of {self.ctx.point_count:,} tracked")

    # ================================================================== plot windows
    def _ensure_matplotlib(self) -> bool:
        from .plots import matplotlib_available
        if not matplotlib_available():
            QMessageBox.critical(
                self, "matplotlib unavailable",
                "matplotlib with a working Qt backend is required for the figure windows. "
                "Run `uv sync` and try again.")
            return False
        return True

    def _open_current_plot(self) -> None:
        view = self.results_tabs.currentData()
        if view in ("strain_time", "strain_strain"):
            self._open_kinematics_plot()
        elif view == "cauchy":
            self._open_cauchy_plot()
        else:
            self._open_pk_plot()

    def _show_child(self, win) -> None:
        win.show()
        win.raise_()
        win.activateWindow()

    def _open_kinematics_plot(self) -> None:
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        with self._busy():
            if self._kin_plot is None:
                from .plots import KinematicsPlotWindow
                self._kin_plot = KinematicsPlotWindow(self)
            self._show_child(self._kin_plot)
            self._kin_plot.replot()

    def _open_pk_plot(self) -> None:
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        with self._busy():
            if self._pk_plot is None:
                from .plots import StressPlotWindow
                self._pk_plot = StressPlotWindow(self, "pk")
            self._show_child(self._pk_plot)
            self._pk_plot.replot()

    def _open_cauchy_plot(self) -> None:
        if not self.engine.state.incompressible:
            return
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        with self._busy():
            if self._cauchy_plot is None:
                from .plots import StressPlotWindow
                self._cauchy_plot = StressPlotWindow(self, "cauchy")
            self._show_child(self._cauchy_plot)
            self._cauchy_plot.replot()

    def _open_gauge(self) -> None:
        if self.engine.kinematics() is None:
            return
        if self._gauge is None:
            from .gauge import DirectionGaugeWindow
            self._gauge = DirectionGaugeWindow(self)
        self._show_child(self._gauge)
        self._gauge.refresh()

    def on_plot_closed(self, win) -> None:
        if win is self._kin_plot:
            self._kin_plot = None
        elif win is self._pk_plot:
            self._pk_plot = None
        elif win is self._cauchy_plot:
            self._cauchy_plot = None

    def on_gauge_closed(self) -> None:
        self._gauge = None

    def _refresh_open_plots(self) -> None:
        for win in (self._kin_plot, self._pk_plot, self._cauchy_plot):
            if win is not None and win.isVisible():
                win.replot()
        if self._gauge is not None and self._gauge.isVisible():
            self._gauge.refresh()

    def _close_child_windows(self) -> None:
        for attr in ("_kin_plot", "_pk_plot", "_cauchy_plot", "_gauge"):
            win = getattr(self, attr, None)
            if win is not None:
                win.close()
                setattr(self, attr, None)

    # ================================================================== export
    def _on_export(self) -> None:
        try:
            with self._busy():
                paths = self.engine.export_aligned()
        except SessionError as exc:
            QMessageBox.warning(self, "Nothing to export", str(exc))
            return
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        points = int(np.all(self.ctx.track_status(active_only=True) == 1, axis=0).sum())  # = exported
        folder = os.path.dirname(paths[0])
        self._export_dir = folder
        self.export_info.setText(f"Exported {points} points × {self.ctx.frame_count} frames.")
        self.export_info.setToolTip(folder)
        self.open_export_btn.show()

    def _selected_measures(self):
        """The checked measure columns, or None when they are the engine's default selection."""
        selected = [key for key, chk in self.measure_checks.items() if chk.isChecked() and chk.isEnabled()]
        return None if tuple(selected) == self.engine.default_measures() else selected

    def _check_all_measures(self, value: bool) -> None:
        for chk in self.measure_checks.values():
            if chk.isEnabled():
                chk.setChecked(value)

    def _on_export_measures(self) -> None:
        try:
            with self._busy():
                path = self.engine.export_measures(self._selected_measures())
        except SessionError as exc:
            QMessageBox.warning(self, "Nothing to export", str(exc))
            return
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        with open(path, encoding="utf-8") as handle:
            header = handle.readline().strip().split(",")
        self.measures_info.setText(
            f"Exported {self.ctx.frame_count} frames × {len(header)} columns to measures.csv.")
        self.measures_info.setToolTip(path)
        self.open_measures_btn.show()

    def _open_export_folder(self) -> None:
        folder = getattr(self, "_export_dir", None)
        if folder and os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
        else:
            self._open_project_folder()

    def _open_project_folder(self) -> None:
        root = self.engine.state.root
        if root:
            folder = project_io.project_dir(root)
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder if os.path.isdir(folder) else root))

    # ================================================================== engine / host changes
    def _on_engine_changed(self, kinds) -> None:
        engine = self.engine
        st = engine.state
        if engine.PROJECT in kinds:  # loaded, resumed or detached: everything is new
            self._close_child_windows()
            self._outlier_mask = None
            self._export_dir = None
            self.open_export_btn.hide()
            self.open_measures_btn.hide()
            self.export_info.setText("—")
            self.measures_info.setText("—")
            self._sync_widgets_from_state()
            if st.root:
                self._remember_root(st.root)
            self._validate_inputs()
        else:
            if kinds & {engine.SYNC, engine.CROP}:
                self._close_child_windows()
                self._sync_channel_widgets()
                self._sync_crop_widgets(reset_search=engine.CROP in kinds)
                self._refresh_crop_plot()
                self._refresh_reference_plot()
            if engine.REFERENCE in kinds:
                if not st.done(Step.REFERENCE):
                    self._close_child_windows()
                self._sync_reference_widgets()
                self._crop_base_key = None
                self._refresh_crop_plot()       # the reference marker on the two global plots
                self._refresh_reference_plot()  # and on the search-window plots
            if engine.MATERIAL in kinds:
                self._sync_material_widgets()
                if st.done(Step.LOAD) and self.measures_info.text() != "—":
                    self.measures_info.setText("Material parameters changed; export the measures again.")
                    self.open_measures_btn.hide()
                # The Cauchy (true-stress) curve σ=λ₁·P is valid only under incompressibility.
                if not st.incompressible and self._cauchy_plot is not None:
                    self._cauchy_plot.close()
                    self._cauchy_plot = None
            if engine.TRACKING in kinds and not st.done(Step.EXPORT) and self._export_dir is not None:
                self._export_dir = None  # the export no longer matches the tracking
                self.open_export_btn.hide()
        self._on_tracking_data_changed()
        if engine.PROJECT in kinds and self._navigate_on_load and st.done(Step.LOAD):
            self._go_to_step(self._furthest_step())

    def _on_tracking_data_changed(self, *_) -> None:
        self._refresh_open_plots()
        if self.show_outliers_chk.isChecked():
            self._refresh_outlier_preview()  # re-judge the preview on the new active set
        self._results_dirty = True
        self._update_gating()
        if self._page == ANALYZE:
            self._refresh_results()

    def _remember_root(self, root: str) -> None:
        recent = [p for p in self._settings.get("recent", []) if isinstance(p, str)
                  and not _same_path(p, root)]
        self._settings["recent"] = [root] + recent[:_RECENT_MAX - 1]
        self._settings["last_root"] = root
        self._save_settings()
        self._rebuild_recent()

    def _save_settings(self) -> None:
        try:
            self.ctx.save_settings(dict(self._settings))
        except OSError as exc:
            self.ctx.status(f"Could not save the MTS window preferences: {exc}")

    def _restore_view_settings(self) -> None:
        self.show_images_chk.blockSignals(True)
        self.show_images_chk.setChecked(bool(self._settings.get("show_images", True)))
        self.show_images_chk.blockSignals(False)
        view = self.results_tabs.findData(self._settings.get("results_view"))
        if view >= 0:
            self.results_tabs.blockSignals(True)
            self.results_tabs.setCurrentIndex(view)
            self.results_tabs.blockSignals(False)
        geometry = self._settings.get("geometry")
        restored = False
        if isinstance(geometry, str):
            try:
                restored = self.restoreGeometry(QByteArray.fromHex(geometry.encode("ascii")))
            except (ValueError, UnicodeEncodeError):
                restored = False
        if not restored:
            screen = self.ctx.window.screen() if self.ctx.window is not None else None
            screen = screen or QApplication.primaryScreen()
            avail = screen.availableGeometry() if screen is not None else None
            w, h = _WINDOW_SIZE.width(), _WINDOW_SIZE.height()
            if avail is not None:
                w, h = min(w, int(avail.width() * 0.92)), min(h, int(avail.height() * 0.9))
            self.resize(max(w, _MIN_SIZE.width()), max(h, _MIN_SIZE.height()))

    # ================================================================== widget sync
    def _populate_force_box(self, labels) -> None:
        """The three force choices; the clamps' channel names (from the sensor file) are tooltips."""
        tips = (f"Clamp A: {labels[0]}", f"Clamp B: {labels[1]}", "The mean of both clamps' force.")
        if self.force_box.count() == 3:
            for i, tip in enumerate(tips):
                self.force_box.setItemToolTip(i, tip)
            return
        self.force_box.clear()
        for (text, data), tip in zip((("Clamp A", "A"), ("Clamp B", "B"), ("Average", "average")), tips):
            self.force_box.addItem(text, data, tip)

    def _sync_widgets_from_state(self) -> None:
        st = self.engine.state
        self._syncing = True
        try:
            self._sync_material_widgets()
            if st.root and not _same_path(self._root_candidate, st.root):
                self._set_root_candidate(st.root)  # the experiment shown is the one loaded
            if st.sensor is not None:
                self._populate_force_box(st.sensor.clamp_labels)
                self._sync_channel_widgets()
                self._sync_crop_widgets(reset_search=False)
                self.ref_spin.setRange(0, st.image_log.n_images - 1)
                self._crop_base_key = None
                self._refresh_crop_plot()
                self._refresh_reference_plot()
            else:
                self._signal_key = self._signal_data = self._crop_base_key = None
                for plot in (self.crop_plot, self.fd_plot, self.ref_time_plot, self.ref_plot):
                    plot.clear()
                self.crop_label.setText("—")
                self.search_label.setText("—")
            self._sync_reference_widgets()
            self.foreign_banner.setVisible(st.folder_foreign)
            if st.folder_foreign:
                self.foreign_banner.set_message(
                    "This analysis was restored from a project file, and the experiment folder "
                    "now holds a different state of it. Its sync, crop and reference steps and "
                    "the exports are read-only here; load the experiment to continue the "
                    "folder's work.", "warn")
        finally:
            self._syncing = False
        self._on_algorithm_changed(self.algo_box.currentText())

    def _sync_material_widgets(self) -> None:
        st = self.engine.state
        was, self._syncing = self._syncing, True
        try:
            self.width_edit.setText(f"{st.material_width:g}")
            self.thickness_edit.setText(f"{st.material_thickness:g}")
            self.incompressible_chk.setChecked(st.incompressible)
            self.force_basis_box.setCurrentIndex(self.force_basis_box.findData(st.force_basis))
            self.axis_enabled.setChecked(st.loading_axis_deg is not None)
            self.axis_angle.setValue(st.loading_axis_deg or 0.0)
            self.axis_angle.setEnabled(st.loading_axis_deg is not None)
            self.measure_checks[CAUCHY].setEnabled(st.incompressible)
            self._update_a0_label()
        finally:
            self._syncing = was

    def _sync_channel_widgets(self) -> None:
        st = self.engine.state
        if st.sensor is None:
            return
        was, self._syncing = self._syncing, True
        try:
            self.force_box.setCurrentIndex(max(0, self.force_box.findData(st.force_channel)))
            self.offset_spin.setValue(st.offset_ms)
        finally:
            self._syncing = was

    def _sync_crop_widgets(self, *, reset_search: bool) -> None:
        """Crop slider from the engine; the search window from the saved reference parameters
        (or the whole crop)."""
        st = self.engine.state
        if st.sensor is None:
            return
        was, self._syncing = self._syncing, True
        try:
            n = st.sensor.n_samples
            cs = st.crop_start or 0
            ce = st.crop_end if st.crop_end is not None else n - 1
            self.crop_range.setRange(0, max(0, n - 1))
            self.crop_range.setValues(cs, ce)
            self.search_range.setRange(cs, ce)
            rp = {} if reset_search else st.reference_parameters
            lo = max(cs, min(ce, int(rp.get("search_start", cs))))
            hi = max(lo, min(ce, int(rp.get("search_end", ce))))
            self.search_range.setValues(lo, hi)
            if "preforce" in rp:
                self.preforce_spin.setValue(float(rp["preforce"]))
            self._update_crop_labels()
            self._update_ref_labels()
        finally:
            self._syncing = was

    def _sync_reference_widgets(self) -> None:
        st = self.engine.state
        was, self._syncing = self._syncing, True
        try:
            if st.ref_algorithm and st.ref_image_global is not None:
                if st.ref_algorithm in REGISTRY:
                    self.algo_box.setCurrentText(st.ref_algorithm)
                self.ref_spin.setValue(int(st.ref_image_global))
                t = st.image_log.time_ms
                ref, last = int(st.ref_image_global), int(st.last_image_global)
                self.tile_ref.set(f"Frame {ref}", f"t = {t[ref] / 1000:.2f} s")
                self.tile_last.set(f"Frame {last}", f"t = {t[last] / 1000:.2f} s")
                self.tile_frames.set(f"{last - ref + 1}", f"{(t[last] - t[ref]) / 1000:.2f} s")
                self.ref_label.setText(
                    f"Zeroed at displacement {st.zero_disp:.4g} mm and force {st.zero_force:.4g} N "
                    f"· method: {st.ref_algorithm}.")
                self.ref_tiles.show()
            else:
                # No reference: park the spin box at 0 so re-entering the frame it last showed
                # (now invalidated by a crop/channel change) still emits valueChanged.
                self.ref_spin.setValue(0)
                self.ref_tiles.hide()
                self.ref_label.setText("No reference yet. Pick a method and press Find reference, "
                                       "or set a frame by hand.")
            self.show_ref_btn.setEnabled(st.ref_image_global is not None)
        finally:
            self._syncing = was

    # ---- read-outs
    def _signals(self):
        """The sensor and image signals on the image timeline (seconds), cached per sync."""
        st = self.engine.state
        if st.sensor is None or st.image_log is None:
            return None
        key = (id(st.sensor), id(st.image_log), st.offset_ms, st.force_channel)
        if key != self._signal_key:
            sen, log = st.sensor, st.image_log
            img_disp, img_force, in_range = self.engine.aligned_force_displacement()
            t = (sync.sensor_time_ms(sen) + st.offset_ms) / 1000.0
            img_t = np.asarray(log.time_ms, dtype=float) / 1000.0
            self._signal_data = SimpleNamespace(
                t=t, disp=sync.composite_displacement(sen), force=sync.composite_force(sen, st.force_channel),
                img_t=img_t, img_disp=img_disp, img_force=img_force,
                covered=(img_t >= t[0]) & (img_t <= t[-1]))
            self._signal_key = key
            self._crop_base_key = None
        return self._signal_data

    def _frames_between(self, s, lo: int, hi: int) -> int:
        return int(np.count_nonzero((s.img_t >= s.t[lo]) & (s.img_t <= s.t[hi])))

    def _update_crop_labels(self, lo=None, hi=None) -> None:
        s = self._signals()
        if s is None:
            return
        if lo is None:
            lo, hi = self.crop_range.values()
        span = s.t[-1] - s.t[0]
        self.crop_label.setText(
            f"<b>{_seconds(s.t[lo], span)} – {_seconds(s.t[hi], span)}</b>"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{s.t[hi] - s.t[lo]:.2f} s"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{self._frames_between(s, lo, hi)} images"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;samples {lo:,} – {hi:,}")

    def _update_ref_labels(self) -> None:
        s = self._signals()
        if s is None:
            return
        lo, hi = self.search_range.values()
        span = s.t[-1] - s.t[0]
        self.search_label.setText(
            f"<b>{_seconds(s.t[lo], span)} – {_seconds(s.t[hi], span)}</b>"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{hi - lo + 1:,} samples"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{self._frames_between(s, lo, hi)} images")

    # ---- charts
    def _refresh_crop_plot(self) -> None:
        s = self._signals()
        if s is None:
            return
        st = self.engine.state
        show = self.show_images_chk.isChecked()
        key = (self._signal_key, show, st.ref_image_global)
        if key != self._crop_base_key:
            self._crop_base_key = key
            for plot, x in ((self.crop_plot, s.t), (self.fd_plot, s.disp)):
                plot.clear()
                plot.set_series("all", x, s.force, color=style.CURVE_DIM, width=1.2, z=0)
            self.crop_plot.set_limits(xlim=(float(s.t[0]), float(s.t[-1])))
            self.crop_plot.set_hover("all", lambda x, y: f"t {x:.3f} s   F {y:.4g} N")
            self.fd_plot.set_hover("all", lambda x, y: f"u {x:.4g} mm   F {y:.4g} N")
            if show and s.covered.any():
                m = s.covered
                self.crop_plot.set_series("frames", s.img_t[m], s.img_force[m], color=style.FRAMES,
                                          kind="scatter", size=6, z=3, label="image frames")
                self.fd_plot.set_series("frames", s.img_disp[m], s.img_force[m], color=style.FRAMES,
                                        kind="scatter", size=6, z=3)
            r = st.ref_image_global
            if r is not None:
                self.crop_plot.set_marker("ref", s.img_t[r], s.img_force[r], color=style.REFERENCE,
                                          label="reference")
                self.fd_plot.set_marker("ref", s.img_disp[r], s.img_force[r], color=style.REFERENCE)
        self._show_crop_window(*self.crop_range.values())

    def _show_crop_window(self, lo: int, hi: int, *, move_span: bool = True) -> None:
        s = self._signals()
        if s is None:
            return
        sl = slice(lo, hi + 1)
        for plot, x in ((self.crop_plot, s.t), (self.fd_plot, s.disp)):
            plot.set_series("window", x[sl], s.force[sl], color=style.CURVE, width=1.8, z=1,
                            dynamic=True)
        if move_span:
            self.crop_plot.set_span(s.t[lo], s.t[hi], editable=True,
                                    limits=(float(s.t[0]), float(s.t[-1])))
        self._update_crop_labels(lo, hi)

    def _refresh_reference_plot(self, *, base: bool = True, move_span: bool = True) -> None:
        s = self._signals()
        st = self.engine.state
        if s is None or st.crop_start is None:
            return
        cs, ce = st.crop_start, st.crop_end
        lo, hi = self.search_range.values()
        tp, fp = self.ref_time_plot, self.ref_plot
        if base:
            tp.clear()
            crop = slice(cs, ce + 1)
            tp.set_series("crop", s.t[crop], s.force[crop], color=style.CURVE_DIM, width=1.2, z=0)
            tp.set_limits(xlim=(float(s.t[cs]), float(s.t[ce])) if ce > cs else None)
            tp.set_hover("crop", lambda x, y: f"t {x:.3f} s   F {y:.4g} N")
            fp.set_hover("search", lambda x, y: f"u {x:.4g} mm   F {y:.4g} N")
            r, last = st.ref_image_global, st.last_image_global
            fp.remove_marker("ref")
            if r is not None:
                tp.set_vline("ref", s.img_t[r], color=style.REFERENCE)
                tp.set_marker("ref", s.img_t[r], s.img_force[r], color=style.REFERENCE,
                              label=f"frame {r}")
                fp.set_marker("ref", s.img_disp[r], s.img_force[r], color=style.REFERENCE,
                              label=f"frame {r}")
            if last is not None:
                tp.set_vline("last", s.img_t[last], color=style.LAST)
        sl = slice(lo, hi + 1)
        for plot, x in ((tp, s.t), (fp, s.disp)):
            plot.set_series("search", x[sl], s.force[sl], color=style.CURVE, width=1.8, z=1,
                            dynamic=True)
        if move_span:
            tp.set_span(s.t[lo], s.t[hi], editable=True, limits=(float(s.t[cs]), float(s.t[ce])))

    # ---- gating
    def _update_gating(self, *_) -> None:
        st, ctx = self.engine.state, self.ctx
        has_result = ctx.has_result
        own = not st.folder_foreign
        self.sec_channel.setEnabled(st.done(Step.LOAD) and own)
        self.sec_crop.setEnabled(st.done(Step.CHANNEL) and own)
        for card in (self.sec_reference, self.sec_method, self.sec_result):
            card.setEnabled(st.done(Step.CROP) and own)
        self.sec_handoff.setEnabled(st.done(Step.REFERENCE))
        self.sec_export.setEnabled(st.done(Step.REFERENCE))
        self.sec_measures.setEnabled(st.done(Step.REFERENCE))
        self.export_btn.setEnabled(st.done(Step.TRACK) and has_result and own)

        # Post-processing needs a reference + a tracking result; Cauchy also needs the flag.
        ready = self.engine.ready
        self.sec_ransac.setEnabled(ready)
        self.sec_plot.setEnabled(ready)
        self.popout_btn.setEnabled(ready)
        self.gauge_btn.setEnabled(ready)
        self.measures_btn.setEnabled(st.done(Step.TRACK) and has_result and own)
        self.measure_checks[CAUCHY].setEnabled(st.incompressible)

        if self._export_dir is None:  # else it shows what the last export wrote
            if not st.done(Step.REFERENCE):
                text = "Set a reference frame, then track in the main window."
            elif not has_result:
                text = "No tracking result yet: track in the main window."
            else:
                text = f"{ctx.n_active:,} points × {ctx.frame_count} frames ready to export."
            self.export_info.setText(text)

        self._refresh_track_page()
        self._update_nav()
        if self._locked(self._page):  # an upstream change locked the open step again
            self._go_to_step(self._furthest_step())
        else:
            self._update_footer()

    def _refresh_track_page(self) -> None:
        st, ctx = self.engine.state, self.ctx
        session = ctx.session
        has_ref = st.done(Step.REFERENCE)
        has_result = ctx.has_result and has_ref
        has_roi = has_ref and (session.roi is not None or has_result)
        n_seeds = session.n_seeds if has_ref else 0
        has_seeds = n_seeds > 0 or has_result
        steps = [has_ref, has_roi, has_seeds, has_result]
        active = steps.index(False) if False in steps else None

        def state(i):
            return "done" if steps[i] else "active" if i == active else "todo"
        if has_ref:
            ref, last = int(st.ref_image_global), int(st.last_image_global)
            self.row_range.set_state(state(0), f"Frames {ref} → {last} ({last - ref + 1} frames), "
                                               "set by the reference.")
        else:
            self.row_range.set_state(state(0), "Set a reference frame first.")
        self.row_roi.set_state(state(1), "Defined on the reference frame." if has_roi else
                               "Draw it on the reference frame with the ROI tool.")
        self.row_seeds.set_state(state(2), f"{(n_seeds or ctx.point_count):,} points." if has_seeds
                                 else "Detect corners or a grid inside the region.")
        self.row_track.set_state(state(3), f"{ctx.point_count:,} points over {ctx.frame_count} frames."
                                 if has_result else "Run tracking (forward and backward).")
        if has_result:
            removed = ctx.point_count - ctx.n_active
            self.row_cleanup.set_state("done" if removed else "todo",
                                       f"{ctx.n_active:,} of {ctx.point_count:,} points active." if removed
                                       else "Remove poor tracks with Cleanup, or with the RANSAC "
                                            "filter in Analyze.")
        else:
            self.row_cleanup.set_state("todo", "After tracking: remove poor tracks with Cleanup.")
        self.track_banner.setVisible(has_result)

    # ================================================================== lifecycle
    def _connect(self) -> None:
        """Follow the engine and the host for the cached window's full lifetime (idempotent)."""
        if self._unsubscribe:
            return
        signals = self.ctx.signals
        self._unsubscribe = [
            self.ctx.subscribe(self.engine, self._on_engine_changed),
            self.ctx.subscribe(signals.sequence_changed, self._update_gating),
            self.ctx.subscribe(signals.range_changed, self._update_gating),
            self.ctx.subscribe(signals.roi_changed, self._update_gating),
            self.ctx.subscribe(signals.seeds_changed, self._update_gating),
            self.ctx.subscribe(signals.result_changed, self._on_tracking_data_changed),
            self.ctx.subscribe(signals.mask_changed, self._on_tracking_data_changed),
        ]

    def dispose(self) -> None:
        """Final teardown used on plugin reload; ordinary window closes keep observing."""
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = []
        self._close_child_windows()
        if self._outlier_overlay_on:
            self.ctx.remove_overlay(self._paint_outliers)
            self._outlier_overlay_on = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._connect()
        # Window is cached and reused: re-register the outlier overlay if it was left checked.
        if self.show_outliers_chk.isChecked() and not self._outlier_overlay_on:
            self.ctx.add_overlay(self._paint_outliers)
            self._outlier_overlay_on = True
            self._refresh_outlier_preview()
        self._update_gating()
        if self._page == ANALYZE and self._results_dirty:
            self._refresh_results()

    def closeEvent(self, event) -> None:
        self._close_child_windows()
        if self._outlier_overlay_on:
            self.ctx.remove_overlay(self._paint_outliers)
            self._outlier_overlay_on = False  # checkbox state kept, so reopen restores the preview
        self._settings["geometry"] = bytes(self.saveGeometry().toHex()).decode("ascii")
        self._save_settings()
        super().closeEvent(event)
