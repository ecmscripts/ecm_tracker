"""The MTS Uniaxial workflow window: a view over :class:`~.engine.MtsUniaxialEngine`.

A top-to-bottom column of sections, one per step of the dependency chain (Load -> Channels &
offset -> Crop -> Find reference -> Handoff -> RANSAC -> Plotting -> Export). Each section is
disabled until its upstream step is satisfied.

The window holds no workflow state: every button and field calls one engine command (so the same
action is scriptable and recorded as ``session.plugin('mts_uniaxial').<command>(...)``), and the
widgets follow the engine's change events — whether the change came from this window, the
Python console, a script or a host change. View-only state stays here: the root candidate and
path fields before Load, the reference search window and RANSAC parameters (passed to the engine
explicitly), the outlier preview, and the plot windows.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QEvent, QLocale, Qt
from PySide6.QtGui import QBrush, QColor, QDoubleValidator, QPen
from PySide6.QtWidgets import (
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.plugins import OperationCancelled, SessionError

from . import kinematics, sync
from .crop_plot import CropPlotWidget, ReferencePlotWidget, matplotlib_available
from .engine import (
    CAUCHY,
    DEFAULT_IMAGES_SUBDIR,
    DEFAULT_PREFORCE_N,
    DEFAULT_SENSOR_REL,
    MEASURE_COLUMNS,
    ResumeError,
)
from .reference_algorithms import REGISTRY
from .state import Step

_OUTLIER_COLOR = QColor(255, 60, 60)  # red — RANSAC outlier preview on the main canvas


class MtsUniaxialWindow(QWidget):
    def __init__(self, ctx, engine):
        super().__init__(ctx.window)
        self.ctx = ctx
        self.engine = engine
        self._syncing = False     # True while pushing engine state -> widgets (suppresses handlers)
        self._root_candidate = None
        self._unsubscribe = []

        # Post-processing child windows (created on demand, cached, nulled on their close).
        self._kin_plot = None
        self._pk_plot = None
        self._cauchy_plot = None
        self._gauge = None

        # "Show outliers" preview: a bool mask over active points (True = RANSAC would drop it) drawn
        # red on the main canvas, plus whether our canvas overlay is currently registered.
        self._outlier_mask = None
        self._outlier_overlay_on = False

        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("MTS Uniaxial")
        self.resize(560, 820)

        content = QWidget()
        outer = QVBoxLayout(content)
        outer.addWidget(self._build_load_section())
        outer.addWidget(self._build_channel_section())
        outer.addWidget(self._build_crop_section())
        outer.addWidget(self._build_reference_section())
        outer.addWidget(self._build_handoff_section())
        outer.addWidget(self._build_ransac_section())
        outer.addWidget(self._build_plot_section())
        outer.addWidget(self._build_export_section())
        outer.addStretch(1)

        # A wheel turned to scroll this long panel must not change the fields it passes over (a
        # reference, crop bound or force channel each discard results): they take the wheel only
        # once they have keyboard focus, otherwise the panel scrolls.
        for kind in (QAbstractSpinBox, QAbstractSlider, QComboBox):
            for widget in content.findChildren(kind):
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(scroll)

        # Prefill the last-used root for convenience (no auto-load / no dialog on open).
        last_root = ctx.get_settings().get("last_root")
        if last_root and os.path.isdir(last_root):
            self._set_root_candidate(last_root)

        self._connect()
        self._sync_widgets_from_state()  # the engine may already hold a project (script, earlier window)
        self._update_gating()

    @property
    def state(self):
        """The engine's project state (read-only)."""
        return self.engine.state

    def eventFilter(self, watched, event) -> bool:
        if (event.type() == QEvent.Type.Wheel and not watched.hasFocus()
                and isinstance(watched, (QAbstractSpinBox, QAbstractSlider, QComboBox))):
            event.ignore()  # passed on to the scroll area, which scrolls the panel
            return True
        return super().eventFilter(watched, event)

    # ----------------------------------------------------------------- section builders
    def _build_load_section(self) -> QGroupBox:
        box = QGroupBox("1 · Load experiment")
        self.sec_load = box
        v = QVBoxLayout(box)

        open_row = QHBoxLayout()
        self.root_edit = QLineEdit()
        self.root_edit.setReadOnly(True)
        self.root_edit.setPlaceholderText("Experiment root folder…")
        open_btn = QPushButton("Open…")
        open_btn.clicked.connect(self._on_open_root)
        open_row.addWidget(QLabel("Root:"))
        open_row.addWidget(self.root_edit, 1)
        open_row.addWidget(open_btn)
        v.addLayout(open_row)

        form = QFormLayout()
        self.images_edit = QLineEdit(DEFAULT_IMAGES_SUBDIR)
        img_browse = QPushButton("...")
        img_browse.clicked.connect(self._on_browse_images)
        img_row = QHBoxLayout()
        img_row.addWidget(self.images_edit, 1)
        img_row.addWidget(img_browse)
        form.addRow("Images folder:", img_row)

        self.sensor_edit = QLineEdit(DEFAULT_SENSOR_REL)
        sen_browse = QPushButton("...")
        sen_browse.clicked.connect(self._on_browse_sensor)
        sen_row = QHBoxLayout()
        sen_row.addWidget(self.sensor_edit, 1)
        sen_row.addWidget(sen_browse)
        form.addRow("Sensor file:", sen_row)

        # Reference cross-section of the specimen (always millimetres) + constitutive flag. These
        # are parameters, not a workflow step — editing them never invalidates tracking.
        st = self.engine.state
        self.width_edit = QLineEdit(f"{st.material_width:g}")
        self.width_edit.setValidator(self._mm_validator())
        self.width_edit.editingFinished.connect(self._on_material_param_changed)
        form.addRow("Width (mm):", self.width_edit)
        self.thickness_edit = QLineEdit(f"{st.material_thickness:g}")
        self.thickness_edit.setValidator(self._mm_validator())
        self.thickness_edit.editingFinished.connect(self._on_material_param_changed)
        form.addRow("Thickness (mm):", self.thickness_edit)
        self.force_basis_box = QComboBox()
        self.force_basis_box.addItem("Change from reference (legacy)", "reference_change")
        self.force_basis_box.addItem("Absolute measured force (includes preload)", "absolute")
        self.force_basis_box.currentIndexChanged.connect(self._on_material_param_changed)
        form.addRow("Stress force basis:", self.force_basis_box)
        self.axis_enabled = QCheckBox("Use measured loading axis (reference image)")
        self.axis_angle = QDoubleSpinBox()
        self.axis_angle.setRange(-180, 180)
        self.axis_angle.setKeyboardTracking(False)  # apply on Enter/focus-out, not per keystroke
        self.axis_angle.setSuffix("° clockwise from image +x")
        self.axis_enabled.toggled.connect(self._on_material_param_changed)
        self.axis_angle.valueChanged.connect(self._on_material_param_changed)
        form.addRow(self.axis_enabled, self.axis_angle)
        scope = QLabel("Without an axis: assumes major stretch is axial (tensile tests only).\n"
                       "Cauchy conversion assumes incompressible uniaxial deformation;\n"
                       "lateral prediction additionally assumes equal transverse stretches.")
        scope.setWordWrap(True)
        form.addRow(scope)
        v.addLayout(form)

        self.incompressible_chk = QCheckBox("Incompressible material")
        self.incompressible_chk.setChecked(st.incompressible)
        self.incompressible_chk.toggled.connect(self._on_material_param_changed)
        v.addWidget(self.incompressible_chk)
        self.a0_label = QLabel()
        self.a0_label.setStyleSheet("color: #555;")
        v.addWidget(self.a0_label)

        load_row = QHBoxLayout()
        self.load_btn = QPushButton("Load")
        self.load_btn.clicked.connect(self._on_load)
        load_row.addStretch(1)
        load_row.addWidget(self.load_btn)
        v.addLayout(load_row)

        self.load_summary = QLabel("No experiment loaded.")
        self.load_summary.setWordWrap(True)
        v.addWidget(self.load_summary)
        return box

    def _build_channel_section(self) -> QGroupBox:
        box = QGroupBox("2 · Channels & temporal offset")
        self.sec_channel = box
        v = QVBoxLayout(box)
        v.addWidget(QLabel("Displacement = clamp A + clamp B (sum, always)."))

        form = QFormLayout()
        self.force_box = QComboBox()
        self._populate_force_box(("Clamp A", "Clamp B"))
        self.force_box.currentIndexChanged.connect(self._on_force_channel_changed)
        form.addRow("Force channel:", self.force_box)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-60000.0, 60000.0)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setSingleStep(1.0)
        self.offset_spin.setSuffix(" ms")
        self.offset_spin.setKeyboardTracking(False)  # apply on Enter/focus-out, not per keystroke
        self.offset_spin.valueChanged.connect(self._on_offset_changed)
        form.addRow("Temporal offset:", self.offset_spin)
        v.addLayout(form)

        note = QLabel(sync.OFFSET_CONVENTION)
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        v.addWidget(note)
        return box

    def _build_crop_section(self) -> QGroupBox:
        box = QGroupBox("3 · Crop experiment window")
        self.sec_crop = box
        v = QVBoxLayout(box)

        self.crop_plot = CropPlotWidget()
        v.addWidget(self.crop_plot)

        self.show_images_chk = QCheckBox("Show image frames")
        self.show_images_chk.setChecked(True)
        self.show_images_chk.toggled.connect(lambda *_: self._refresh_crop_plot())
        v.addWidget(self.show_images_chk)

        self.crop_lo = QSlider(Qt.Orientation.Horizontal)
        self.crop_hi = QSlider(Qt.Orientation.Horizontal)
        for slider in (self.crop_lo, self.crop_hi):
            # A crop change invalidates the reference, deletes artifacts and rewrites project
            # files (often on a cloud-synced drive): commit once on release, not on every tick.
            # The labels still follow the handle live.
            slider.setTracking(False)
            slider.sliderMoved.connect(self._on_crop_slider_moved)
        self.crop_lo.valueChanged.connect(self._on_crop_changed)
        self.crop_hi.valueChanged.connect(self._on_crop_changed)
        self.crop_lo_label = QLabel("—")
        self.crop_hi_label = QLabel("—")
        for slider, label, name in (
            (self.crop_lo, self.crop_lo_label, "First sample:"),
            (self.crop_hi, self.crop_hi_label, "Last sample:"),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(name))
            row.addWidget(slider, 1)
            row.addWidget(label)
            v.addLayout(row)
        return box

    def _build_reference_section(self) -> QGroupBox:
        box = QGroupBox("4 · Find reference")
        self.sec_reference = box
        v = QVBoxLayout(box)

        # A force-vs-displacement view of the search sub-window (set by the two sliders below).
        self.ref_plot = ReferencePlotWidget()
        v.addWidget(self.ref_plot)

        # The two sliders bound a search sub-window inside the crop; reference finding runs on it.
        self.ref_lo = QSlider(Qt.Orientation.Horizontal)
        self.ref_hi = QSlider(Qt.Orientation.Horizontal)
        self.ref_lo.valueChanged.connect(self._on_ref_window_changed)
        self.ref_hi.valueChanged.connect(self._on_ref_window_changed)
        self.ref_lo_label = QLabel("—")
        self.ref_hi_label = QLabel("—")
        for slider, label, name in (
            (self.ref_lo, self.ref_lo_label, "Search from:"),
            (self.ref_hi, self.ref_hi_label, "Search to:"),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(name))
            row.addWidget(slider, 1)
            row.addWidget(label)
            v.addLayout(row)

        row = QHBoxLayout()
        self.algo_box = QComboBox()
        for name in REGISTRY:
            self.algo_box.addItem(name)
        self.detect_btn = QPushButton("Detect reference")
        self.detect_btn.clicked.connect(self._on_detect_reference)
        row.addWidget(self.algo_box, 1)
        row.addWidget(self.detect_btn)
        v.addLayout(row)

        # Pre-force threshold (N) for the "Set preforce" algorithm; a parameter, not a step input,
        # so it is read only at detect time and never invalidates downstream state.
        pf = QHBoxLayout()
        pf.addWidget(QLabel("Pre-force threshold:"))
        self.preforce_spin = QDoubleSpinBox()
        self.preforce_spin.setRange(0.0, 1e6)
        self.preforce_spin.setDecimals(3)
        self.preforce_spin.setSingleStep(0.1)
        self.preforce_spin.setSuffix(" N")
        self.preforce_spin.setValue(DEFAULT_PREFORCE_N)
        pf.addWidget(self.preforce_spin)
        pf.addStretch(1)
        v.addLayout(pf)

        override = QHBoxLayout()
        override.addWidget(QLabel("Reference frame (override):"))
        self.ref_spin = QSpinBox()
        # Each applied value re-scopes the core range (discarding tracking); never apply the
        # intermediate numbers of a multi-digit entry.
        self.ref_spin.setKeyboardTracking(False)
        self.ref_spin.valueChanged.connect(self._on_ref_override)
        override.addWidget(self.ref_spin)
        override.addStretch(1)
        v.addLayout(override)

        self.ref_label = QLabel("No reference set.")
        self.ref_label.setWordWrap(True)
        v.addWidget(self.ref_label)
        return box

    def _build_handoff_section(self) -> QGroupBox:
        box = QGroupBox("5 · Track in the main window")
        self.sec_handoff = box
        v = QVBoxLayout(box)
        msg = QLabel(
            "Reference and last frame are set. Now define the ROI, seed points, run tracking, "
            "and filter in the main window. Export enables once a tracking result exists."
        )
        msg.setWordWrap(True)
        v.addWidget(msg)
        return box

    def _build_ransac_section(self) -> QGroupBox:
        box = QGroupBox("6 · Homogeneous RANSAC filtering")
        self.sec_ransac = box
        v = QVBoxLayout(box)
        intro = QLabel(
            "Fit one affine map reference → last frame across all active points and drop the "
            "outliers (points not moving with the homogeneous deformation). Filtering uses the "
            "app's undoable active set, so the kinematics plots refresh and you can undo it in the "
            "main window's Cleanup."
        )
        intro.setWordWrap(True)
        v.addWidget(intro)

        form = QFormLayout()
        self.ransac_sample = QSpinBox()
        self.ransac_sample.setRange(kinematics.MIN_FIT_POINTS, 50)
        self.ransac_sample.setValue(6)
        form.addRow("Points per fit:", self.ransac_sample)
        self.ransac_reproj = QDoubleSpinBox()
        self.ransac_reproj.setRange(0.1, 50.0)
        self.ransac_reproj.setSingleStep(0.5)
        self.ransac_reproj.setDecimals(2)
        self.ransac_reproj.setValue(3.0)
        form.addRow("Reproj threshold (px):", self.ransac_reproj)
        self.ransac_iters = QSpinBox()
        self.ransac_iters.setRange(10, 100000)
        self.ransac_iters.setValue(2000)
        form.addRow("Max iterations:", self.ransac_iters)
        self.ransac_conf = QDoubleSpinBox()
        self.ransac_conf.setRange(0.50, 0.99999)
        self.ransac_conf.setDecimals(5)
        self.ransac_conf.setSingleStep(0.001)
        self.ransac_conf.setValue(0.99)
        form.addRow("Confidence:", self.ransac_conf)
        v.addLayout(form)

        # Recompute the red outlier preview live as any RANSAC parameter changes (a no-op while the
        # "Show outliers" box is unchecked).
        for w in (self.ransac_sample, self.ransac_reproj, self.ransac_iters, self.ransac_conf):
            w.valueChanged.connect(self._refresh_outlier_preview)

        self.show_outliers_chk = QCheckBox("Show outliers")
        self.show_outliers_chk.setToolTip(
            "Color the points RANSAC would drop in red on the main canvas, live, without applying.")
        self.show_outliers_chk.toggled.connect(self._on_show_outliers_toggled)
        v.addWidget(self.show_outliers_chk)

        row = QHBoxLayout()
        self.ransac_status = QLabel("—")
        self.ransac_status.setWordWrap(True)
        self.ransac_btn = QPushButton("Apply RANSAC")
        self.ransac_btn.clicked.connect(self._on_apply_ransac)
        row.addWidget(self.ransac_status, 1)
        row.addWidget(self.ransac_btn)
        v.addLayout(row)
        return box

    def _build_plot_section(self) -> QGroupBox:
        box = QGroupBox("7 · Plotting")
        self.sec_plot = box
        v = QVBoxLayout(box)
        v.addWidget(QLabel("Open a window per view (refresh live as the active set changes)."))
        grid = QGridLayout()
        self.plot_kinematics_btn = QPushButton("Kinematics")
        self.plot_kinematics_btn.clicked.connect(self._open_kinematics_plot)
        self.plot_pk_btn = QPushButton("Piola–Kirchhoff stress")
        self.plot_pk_btn.clicked.connect(self._open_pk_plot)
        self.plot_cauchy_btn = QPushButton("Cauchy stress")
        self.plot_cauchy_btn.clicked.connect(self._open_cauchy_plot)
        self.gauge_btn = QPushButton("Direction gauge")
        self.gauge_btn.clicked.connect(self._open_gauge)
        grid.addWidget(self.plot_kinematics_btn, 0, 0)
        grid.addWidget(self.plot_pk_btn, 0, 1)
        grid.addWidget(self.plot_cauchy_btn, 1, 0)
        grid.addWidget(self.gauge_btn, 1, 1)
        v.addLayout(grid)
        return box

    def _build_export_section(self) -> QGroupBox:
        box = QGroupBox("8 · Export aligned data & measures")
        self.sec_export = box
        v = QVBoxLayout(box)
        self.export_info = QLabel("—")
        self.export_info.setWordWrap(True)
        v.addWidget(self.export_info)
        row = QHBoxLayout()
        self.export_btn = QPushButton("Export aligned data")
        self.export_btn.clicked.connect(self._on_export)
        row.addStretch(1)
        row.addWidget(self.export_btn)
        v.addLayout(row)

        # Per-frame derived-measures CSV with a checkbox column picker.
        measures_box = QGroupBox("Derived measures (one row per frame)")
        mv = QVBoxLayout(measures_box)
        grid = QGridLayout()
        self.measure_checks = {}
        col = rowi = 0
        for key, header, always in MEASURE_COLUMNS:
            if always:
                continue
            chk = QCheckBox(header)
            chk.setChecked(True)
            self.measure_checks[key] = chk
            grid.addWidget(chk, rowi, col)
            col += 1
            if col == 3:
                col, rowi = 0, rowi + 1
        mv.addLayout(grid)
        note = QLabel("frame_global + time_s are always included. Force sign is as recorded; "
                      "stresses are in MPa (N/mm²). Cauchy needs the incompressible flag.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        mv.addWidget(note)
        mrow = QHBoxLayout()
        self.measures_info = QLabel("—")
        self.measures_info.setWordWrap(True)
        self.measures_btn = QPushButton("Export measures (CSV)")
        self.measures_btn.clicked.connect(self._on_export_measures)
        mrow.addWidget(self.measures_info, 1)
        mrow.addWidget(self.measures_btn)
        mv.addLayout(mrow)
        v.addWidget(measures_box)
        return box

    # ----------------------------------------------------------------- load
    def _set_root_candidate(self, root: str) -> None:
        self._root_candidate = root
        self.root_edit.setText(root)
        # A folder holding a project shows the files resuming it uses (the engine refuses other
        # files for a resume); otherwise the default locations.
        saved = self.engine.saved_inputs(root) if root else None
        self.images_edit.setText(self._rel(saved[0]) if saved else DEFAULT_IMAGES_SUBDIR)
        self.sensor_edit.setText(self._rel(saved[1]) if saved else DEFAULT_SENSOR_REL)

    def _rel(self, path: str) -> str:
        """Show a picked path relative to the current root; fall back to absolute if impossible."""
        root = self._root_candidate
        if not root:
            return path
        try:
            return os.path.relpath(path, root)
        except ValueError:  # different drive on Windows — no relative form exists
            return path

    def _on_open_root(self) -> None:
        start = self._root_candidate or ""
        directory = QFileDialog.getExistingDirectory(self, "Open experiment root", start)
        if directory:
            self._set_root_candidate(directory)

    def _on_browse_images(self) -> None:
        start = self._root_candidate or ""
        directory = QFileDialog.getExistingDirectory(self, "Select images folder", start)
        if directory:
            self.images_edit.setText(self._rel(directory))

    def _on_browse_sensor(self) -> None:
        start = self._root_candidate or ""
        path, _ = QFileDialog.getOpenFileName(self, "Select sensor file", start, "Sensor data (*.dat *.txt);;All files (*)")
        if path:
            self.sensor_edit.setText(self._rel(path))

    def _on_load(self) -> None:
        root = self._root_candidate
        if not root:
            QMessageBox.warning(self, "No root", "Open an experiment root folder first.")
            return
        if not self.ctx.confirm_unsaved("loading the experiment"):  # it replaces the images
            return
        resume = False
        if self.engine.has_project(root):  # offer to resume an existing project rather than overwrite it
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
        try:
            self.engine.load_experiment(root, images=self.images_edit.text(),
                                        sensor=self.sensor_edit.text(), resume=resume)
        except ResumeError:
            raise
        except OperationCancelled:
            self.ctx.status("Image loading cancelled; the existing MTS project was left untouched.")
        except (SessionError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    # ----------------------------------------------------------------- step handlers
    def _on_force_channel_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        self.engine.set_force_channel(self.force_box.currentData())

    def _on_offset_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        self.engine.set_offset(float(self.offset_spin.value()))

    def _on_crop_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.LOAD):
            return
        lo, hi = self.crop_lo.value(), self.crop_hi.value()
        if lo > hi:  # keep the two handles ordered
            if self.sender() is self.crop_lo:
                hi = lo
                self._set_slider(self.crop_hi, hi)
            else:
                lo = hi
                self._set_slider(self.crop_lo, lo)
        self.engine.set_crop(lo, hi)

    def _on_ref_window_changed(self, *_) -> None:
        if self._syncing or not self.engine.state.done(Step.CROP):
            return
        lo, hi = self.ref_lo.value(), self.ref_hi.value()
        if lo > hi:  # keep the two handles ordered
            if self.sender() is self.ref_lo:
                hi = lo
                self._set_slider(self.ref_hi, hi)
            else:
                lo = hi
                self._set_slider(self.ref_lo, lo)
        self._update_ref_labels()
        self._refresh_reference_plot()

    def _on_detect_reference(self) -> None:
        if not self.engine.state.done(Step.CROP):
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # some fits (spring-hinge) block for ~1-3 s
        try:
            self._reference_command(
                self.engine.detect_reference, self.algo_box.currentText(),
                search=(self.ref_lo.value(), self.ref_hi.value()), preforce=self.preforce_spin.value())
        finally:
            QApplication.restoreOverrideCursor()

    def _on_ref_override(self, value: int) -> None:
        if self._syncing or not self.engine.state.done(Step.CROP):
            return
        self._reference_command(self.engine.set_reference, int(value))

    def _reference_command(self, command, *args, **kwargs) -> None:
        try:
            command(*args, **kwargs)
        except SessionError as exc:  # no reference found / outside the sensor coverage
            self.ctx.status(str(exc), 8000)
            self._sync_reference_widgets()  # put the spin box back on the reference that stands
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    # ----------------------------------------------------------------- material parameters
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
        self.a0_label.setText(f"Reference cross-section A₀ = {self.engine.state.reference_area_mm2:.4g} mm²")

    @staticmethod
    def _mm_validator() -> QDoubleValidator:
        """A positive-millimetre validator with C-locale '.' decimals (independent of system locale)."""
        validator = QDoubleValidator(1e-6, 1e6, 4)
        validator.setLocale(QLocale(QLocale.Language.C))
        return validator

    # ----------------------------------------------------------------- RANSAC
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
            self.ransac_status.setText(f"No outliers — kept all {before} points.")
        else:
            self.ransac_status.setText(
                f"Dropped {dropped} outlier(s); kept {before - dropped} of {before}. "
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
            self.ctx.request_redraw()

    def _refresh_outlier_preview(self, *_) -> None:
        """Recompute the red outlier mask and redraw. No-op unless "Show outliers" is checked."""
        if not self.show_outliers_chk.isChecked():
            return
        outliers, info = self.engine.ransac_outliers(**self._ransac_params())
        self._outlier_mask = outliers
        if outliers is None:
            self.ransac_status.setText(info)
        else:
            self.ransac_status.setText(
                f"Preview: {int(outliers.sum())} outlier(s) shown in red of {outliers.size} points.")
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

    # ----------------------------------------------------------------- plot windows
    def _ensure_matplotlib(self) -> bool:
        if not matplotlib_available():
            QMessageBox.critical(
                self, "matplotlib unavailable",
                "matplotlib with a working Qt backend is required for plotting. "
                "Run `uv sync` and try again.")
            return False
        return True

    def _open_kinematics_plot(self) -> None:
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        if self._kin_plot is None:
            from .plots import KinematicsPlotWindow
            self._kin_plot = KinematicsPlotWindow(self)
        self._kin_plot.show()
        self._kin_plot.raise_()
        self._kin_plot.replot()

    def _open_pk_plot(self) -> None:
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        if self._pk_plot is None:
            from .plots import StressPlotWindow
            self._pk_plot = StressPlotWindow(self, "pk")
        self._pk_plot.show()
        self._pk_plot.raise_()
        self._pk_plot.replot()

    def _open_cauchy_plot(self) -> None:
        if not self.engine.state.incompressible:
            return
        if self.engine.kinematics() is None or not self._ensure_matplotlib():
            return
        if self._cauchy_plot is None:
            from .plots import StressPlotWindow
            self._cauchy_plot = StressPlotWindow(self, "cauchy")
        self._cauchy_plot.show()
        self._cauchy_plot.raise_()
        self._cauchy_plot.replot()

    def _open_gauge(self) -> None:
        if self.engine.kinematics() is None:
            return
        if self._gauge is None:
            from .gauge import DirectionGaugeWindow
            self._gauge = DirectionGaugeWindow(self)
        self._gauge.show()
        self._gauge.raise_()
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

    # ----------------------------------------------------------------- export
    def _on_export(self) -> None:
        try:
            paths = self.engine.export_aligned()
        except SessionError as exc:
            QMessageBox.warning(self, "Nothing to export", str(exc))
            return
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        points = int(np.all(self.ctx.track_status(active_only=True) == 1, axis=0).sum())  # = exported
        names = ", ".join(os.path.basename(p) for p in paths)
        self.export_info.setText(f"Exported {points} points × {self.ctx.frame_count} frames "
                                 f"→ {os.path.dirname(paths[0])} ({names}).")

    def _selected_measures(self):
        """The checked measure columns, or None when they are the engine's default selection."""
        selected = [key for key, chk in self.measure_checks.items() if chk.isChecked() and chk.isEnabled()]
        return None if tuple(selected) == self.engine.default_measures() else selected

    def _on_export_measures(self) -> None:
        try:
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
            f"Exported {self.ctx.frame_count} frames × {len(header)} columns → {os.path.basename(path)}.")

    # ----------------------------------------------------------------- engine / host changes
    def _on_engine_changed(self, kinds) -> None:
        engine = self.engine
        st = engine.state
        if engine.PROJECT in kinds:  # loaded, resumed or detached: everything is new
            self._close_child_windows()
            self._outlier_mask = None
            self._sync_widgets_from_state()
            if st.root:
                self._remember_root(st.root)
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
                self._refresh_crop_plot()       # the reference marker on the two global plots
                self._refresh_reference_plot()  # and on the sub-window plot
            if engine.MATERIAL in kinds:
                self._sync_material_widgets()
                if st.done(Step.LOAD):
                    self.measures_info.setText("Material parameters changed; re-export measures.")
                # The Cauchy (true-stress) curve σ=λ₁·P is valid only under incompressibility.
                if not st.incompressible and self._cauchy_plot is not None:
                    self._cauchy_plot.close()
                    self._cauchy_plot = None
        self._on_tracking_data_changed()

    def _on_tracking_data_changed(self, *_) -> None:
        self._refresh_open_plots()
        self._refresh_outlier_preview()  # re-judge the preview on the new active set
        self._update_gating()

    def _remember_root(self, root: str) -> None:
        self._root_candidate = root
        try:
            self.ctx.save_settings({"last_root": root})
        except OSError as exc:
            self.ctx.status(f"Could not remember the experiment folder: {exc}")

    # ----------------------------------------------------------------- widget sync
    def _populate_force_box(self, labels) -> None:
        self.force_box.clear()
        self.force_box.addItem(f"Clamp A ({labels[0]})", "A")
        self.force_box.addItem(f"Clamp B ({labels[1]})", "B")
        self.force_box.addItem("Average (A+B)/2", "average")

    def _set_slider(self, slider: QSlider, value: int) -> None:
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)

    def _sync_widgets_from_state(self) -> None:
        st = self.engine.state
        self._syncing = True
        try:
            self._sync_material_widgets()
            if st.root:
                self._root_candidate = st.root
                self.root_edit.setText(st.root)
            if st.sensor is not None:
                self._populate_force_box(st.sensor.clamp_labels)
                self._sync_channel_widgets()
                self._sync_crop_widgets(reset_search=False)
                self.ref_spin.setRange(0, st.image_log.n_images - 1)
                self._load_summary_text()
                self._refresh_crop_plot()
                self._refresh_reference_plot()
            else:
                self.load_summary.setText("No experiment loaded.")
                self.crop_plot.clear()
                self.ref_plot.clear()
            self._sync_reference_widgets()
        finally:
            self._syncing = False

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
        """Crop sliders from the engine; the search window from the saved reference parameters
        (or the whole crop)."""
        st = self.engine.state
        if st.sensor is None:
            return
        was, self._syncing = self._syncing, True
        try:
            n = st.sensor.n_samples
            for slider in (self.crop_lo, self.crop_hi):
                slider.blockSignals(True)
                slider.setRange(0, max(0, n - 1))
                slider.blockSignals(False)
            cs = st.crop_start or 0
            ce = st.crop_end if st.crop_end is not None else n - 1
            self._set_slider(self.crop_lo, cs)
            self._set_slider(self.crop_hi, ce)
            self._update_crop_labels()
            for slider in (self.ref_lo, self.ref_hi):
                slider.blockSignals(True)
                slider.setRange(cs, ce)
                slider.blockSignals(False)
            rp = {} if reset_search else st.reference_parameters
            self._set_slider(self.ref_lo, max(cs, min(ce, int(rp.get("search_start", cs)))))
            self._set_slider(self.ref_hi, max(self.ref_lo.value(), min(ce, int(rp.get("search_end", ce)))))
            if "preforce" in rp:
                self.preforce_spin.setValue(float(rp["preforce"]))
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
                self.ref_label.setText(
                    f"Reference frame {st.ref_image_global} (t={st.image_log.time_ms[st.ref_image_global]:.0f} ms), "
                    f"last frame {st.last_image_global}. "
                    f"Zero: displacement={st.zero_disp:.4g}, force={st.zero_force:.4g} [{st.ref_algorithm}]."
                )
            else:
                # No reference: park the spin box at 0 so re-entering the frame it last showed
                # (now invalidated by a crop/channel change) still emits valueChanged.
                self.ref_spin.setValue(0)
                self.ref_label.setText("No reference set.")
        finally:
            self._syncing = was

    def _load_summary_text(self) -> None:
        st = self.engine.state
        sen, log = st.sensor, st.image_log
        img_span = f"{log.time_ms[0]:.0f}–{log.time_ms[-1]:.0f} ms"
        sen_span = f"{sen.time_s[0] * 1000:.0f}–{sen.time_s[-1] * 1000:.0f} ms"
        extra = f", {sen.n_skipped} rows skipped" if sen.n_skipped else ""
        self.load_summary.setText(
            f"{log.n_images} images ({img_span}) · {sen.n_samples} sensor samples ({sen_span}){extra}."
        )

    def _on_crop_slider_moved(self, position: int) -> None:
        """Live label read-out while a crop handle is dragged (the value commits on release)."""
        st = self.engine.state
        if st.sensor is None:
            return
        t = st.sensor.time_s * 1000.0
        label = self.crop_lo_label if self.sender() is self.crop_lo else self.crop_hi_label
        position = max(0, min(int(position), len(t) - 1))
        label.setText(f"{position} ({t[position]:.0f} ms)")

    def _update_crop_labels(self) -> None:
        st = self.engine.state
        if st.sensor is None:
            return
        t = st.sensor.time_s * 1000.0
        lo, hi = self.crop_lo.value(), self.crop_hi.value()
        self.crop_lo_label.setText(f"{lo} ({t[lo]:.0f} ms)")
        self.crop_hi_label.setText(f"{hi} ({t[hi]:.0f} ms)")

    def _update_ref_labels(self) -> None:
        st = self.engine.state
        if st.sensor is None:
            return
        t = st.sensor.time_s * 1000.0
        lo, hi = self.ref_lo.value(), self.ref_hi.value()
        self.ref_lo_label.setText(f"{lo} ({t[lo]:.0f} ms)")
        self.ref_hi_label.setText(f"{hi} ({t[hi]:.0f} ms)")

    def _refresh_crop_plot(self) -> None:
        st = self.engine.state
        if st.sensor is None or not self.crop_plot.available:
            return
        sen, log = st.sensor, st.image_log
        stms = sync.sensor_time_ms(sen)
        disp = sync.composite_displacement(sen)
        force = sync.composite_force(sen, st.force_channel)
        img_disp, img_force, _in_range = self.engine.aligned_force_displacement()
        self.crop_plot.update_data(stms + st.offset_ms, disp, force, st.crop_start or 0,
                                   st.crop_end if st.crop_end is not None else sen.n_samples - 1,
                                   log.time_ms, img_disp, img_force,
                                   show_images=self.show_images_chk.isChecked(),
                                   ref=st.ref_image_global)

    def _refresh_reference_plot(self) -> None:
        st = self.engine.state
        if st.sensor is None or not self.ref_plot.available:
            return
        disp = sync.composite_displacement(st.sensor)
        force = sync.composite_force(st.sensor, st.force_channel)
        ref_disp = ref_force = None
        if st.ref_image_global is not None:  # mark the reference at its image-interpolated position
            img_disp, img_force, _in_range = self.engine.aligned_force_displacement()
            r = st.ref_image_global
            ref_disp, ref_force = float(img_disp[r]), float(img_force[r])
        self.ref_plot.update_data(disp, force, self.ref_lo.value(), self.ref_hi.value(),
                                  ref_disp, ref_force)

    def _update_gating(self, *_) -> None:
        st = self.engine.state
        has_result = self.ctx.has_result
        self.sec_channel.setEnabled(st.done(Step.LOAD))
        self.sec_crop.setEnabled(st.done(Step.CHANNEL))
        self.sec_reference.setEnabled(st.done(Step.CROP))
        self.sec_handoff.setEnabled(st.done(Step.REFERENCE))
        self.sec_export.setEnabled(st.done(Step.REFERENCE))
        self.export_btn.setEnabled(st.done(Step.TRACK) and has_result)

        # Post-processing panels need a reference + a tracking result; Cauchy also needs the flag.
        ready = self.engine.ready
        self.sec_ransac.setEnabled(ready)
        self.sec_plot.setEnabled(ready)
        incompressible = st.incompressible
        self.plot_cauchy_btn.setEnabled(ready and incompressible)
        self.measures_btn.setEnabled(st.done(Step.TRACK) and has_result)
        self.measure_checks[CAUCHY].setEnabled(incompressible)

        if not st.done(Step.REFERENCE):
            self.export_info.setText("Set a reference frame, then track in the main window.")
        elif not has_result:
            self.export_info.setText("No tracking result yet — run tracking in the main window.")
        else:
            self.export_info.setText(f"{self.ctx.n_active} points × {self.ctx.frame_count} frames ready.")

    # ----------------------------------------------------------------- lifecycle
    def _connect(self) -> None:
        """Follow the engine and the host for the cached window's full lifetime (idempotent)."""
        if self._unsubscribe:
            return
        signals = self.ctx.signals
        self._unsubscribe = [
            self.ctx.subscribe(self.engine, self._on_engine_changed),
            self.ctx.subscribe(signals.sequence_changed, self._update_gating),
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

    def closeEvent(self, event) -> None:
        self._close_child_windows()
        if self._outlier_overlay_on:
            self.ctx.remove_overlay(self._paint_outliers)
            self._outlier_overlay_on = False  # checkbox state kept, so reopen restores the preview
        super().closeEvent(event)
