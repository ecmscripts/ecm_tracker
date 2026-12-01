from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSlider,
    QSpinBox,
    QWidget,
)

from app.core import settings, trackers
from app.core.trackers import Param
from app.core.tracking import default_workers
from app.models.project_state import MAX_TRACKING_WORKERS, STRAIN_COLOR_MODES


def _add_buttons(dialog, form, section_getter=None, section_name=None, *, save=None):
    """Add OK / Cancel plus a 'Save as defaults' action that persists the dialog's values
    (``section_getter()`` into settings section ``section_name``, or by calling ``save()``)
    with a brief non-blocking confirmation on the button itself."""
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    save_btn = buttons.addButton("Save as defaults", QDialogButtonBox.ButtonRole.ActionRole)

    def _save():
        try:
            if save is not None:
                save()
            else:
                settings.update_section(section_name, section_getter())
        except OSError as exc:
            QMessageBox.critical(dialog, "Save failed", str(exc))
            return
        save_btn.setText("Saved ✓")
        # Context-object form: the timer is dropped if the dialog is deleted first.
        QTimer.singleShot(1500, save_btn, lambda: save_btn.setText("Save as defaults"))

    save_btn.clicked.connect(_save)
    form.addRow(buttons)


class CornerDetectionDialog(QDialog):
    """Edit Shi-Tomasi / Harris parameters for cv2.goodFeaturesToTrack."""

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Corner Detection")

        self.max_corners = QSpinBox()
        self.max_corners.setRange(1, 1_000_000)
        self.max_corners.setValue(int(params["maxCorners"]))

        self.quality_level = QDoubleSpinBox()
        self.quality_level.setDecimals(4)
        self.quality_level.setRange(0.0001, 1.0)
        self.quality_level.setSingleStep(0.001)
        self.quality_level.setValue(float(params["qualityLevel"]))

        self.min_distance = QDoubleSpinBox()
        self.min_distance.setRange(0.0, 1000.0)
        self.min_distance.setSingleStep(1.0)
        self.min_distance.setValue(float(params["minDistance"]))

        self.block_size = QSpinBox()
        self.block_size.setRange(1, 99)
        self.block_size.setValue(int(params["blockSize"]))

        self.use_harris = QCheckBox()
        self.use_harris.setChecked(bool(params["useHarrisDetector"]))

        self.k = QDoubleSpinBox()
        self.k.setDecimals(4)
        self.k.setRange(0.0, 1.0)
        self.k.setSingleStep(0.01)
        self.k.setValue(float(params["k"]))

        form = QFormLayout(self)
        form.addRow("maxCorners", self.max_corners)
        form.addRow("qualityLevel", self.quality_level)
        form.addRow("minDistance", self.min_distance)
        form.addRow("blockSize", self.block_size)
        form.addRow("useHarrisDetector", self.use_harris)
        form.addRow("k (Harris)", self.k)

        _add_buttons(self, form, self.values, "shi_tomasi")

    def values(self) -> dict:
        return dict(
            maxCorners=self.max_corners.value(),
            qualityLevel=self.quality_level.value(),
            minDistance=self.min_distance.value(),
            blockSize=self.block_size.value(),
            useHarrisDetector=self.use_harris.isChecked(),
            k=self.k.value(),
        )


def _param_widget(param: Param, value) -> QWidget:
    """An editor for one tracking-algorithm parameter, showing ``value``."""
    if param.choices:
        widget = QComboBox()
        for label, choice in param.choices:
            widget.addItem(label, choice)
        widget.setCurrentIndex(max(0, widget.findData(value)))
    elif isinstance(param.default, bool):
        widget = QCheckBox()
        widget.setChecked(bool(value))
    elif isinstance(param.default, int):
        widget = QSpinBox()
        widget.setRange(
            int(param.low) if param.low is not None else -1_000_000_000,
            int(param.high) if param.high is not None else 1_000_000_000,
        )
        if param.step is not None:
            widget.setSingleStep(int(param.step))
        widget.setValue(int(value))
    else:
        widget = QDoubleSpinBox()
        if param.decimals is not None:
            widget.setDecimals(param.decimals)
        widget.setRange(
            param.low if param.low is not None else -1e12,
            param.high if param.high is not None else 1e12,
        )
        if param.step is not None:
            widget.setSingleStep(param.step)
        widget.setValue(float(value))
    if param.help:
        widget.setToolTip(param.help)
    return widget


def _param_value(param: Param, widget: QWidget):
    if param.choices:
        return widget.currentData()
    if isinstance(param.default, bool):
        return widget.isChecked()
    return widget.value()


def _connect_changed(param: Param, widget: QWidget, slot) -> None:
    """Call ``slot()`` whenever the user changes the value of a parameter editor."""
    if param.choices:
        widget.currentIndexChanged.connect(lambda *_: slot())
    elif isinstance(param.default, bool):
        widget.toggled.connect(lambda *_: slot())
    else:
        widget.valueChanged.connect(lambda *_: slot())


def _set_param_value(param: Param, widget: QWidget, value) -> None:
    if param.choices:
        widget.setCurrentIndex(max(0, widget.findData(value)))
    elif isinstance(param.default, bool):
        widget.setChecked(bool(value))
    elif isinstance(param.default, int):
        widget.setValue(int(value))
    else:
        widget.setValue(float(value))


class TrackerForm:
    """The algorithm selector and the parameter rows of every registered algorithm
    (:mod:`app.core.trackers`), generated from their schemas into a ``QFormLayout``; only the
    selected algorithm's rows are shown. Shared by the Tracker dialog and the Tracker Lab.

    ``on_change`` is called whenever the user changes the algorithm or a value."""

    def __init__(self, form: QFormLayout, method: str, param_sets: dict, on_change=None):
        self._form = form
        self._fields = {}  # algorithm id -> {param name: widget}
        self._rows = {}  # algorithm id -> its form row widgets (shown only while selected)
        self._on_change = on_change
        self._quiet = False  # set_values is loading: not a change by the user
        self.method = QComboBox()
        form.addRow("Algorithm", self.method)
        for algorithm in trackers.available():
            rows, fields = [], {}
            if algorithm.description:
                description = QLabel(algorithm.description)
                description.setObjectName("algorithmDescription")
                description.setWordWrap(True)
                form.addRow(description)
                rows.append(description)
            values = param_sets.get(algorithm.id, {})
            for param in algorithm.params:
                fields[param.name] = _param_widget(param, values.get(param.name, param.default))
                form.addRow(param.label or param.name, fields[param.name])
                rows.append(fields[param.name])
                _connect_changed(param, fields[param.name], self._changed)
            self._fields[algorithm.id] = fields
            self._rows[algorithm.id] = rows
            self.method.addItem(algorithm.label or algorithm.id, algorithm.id)
        self.method.setCurrentIndex(max(0, self.method.findData(method)))
        self.method.currentIndexChanged.connect(self._method_changed)
        self.show_selected()

    def _changed(self) -> None:
        if not self._quiet and self._on_change is not None:
            self._on_change()

    def _method_changed(self, *_args) -> None:
        self.show_selected()
        self._changed()

    def show_selected(self) -> None:
        selected = self.method.currentData()
        for method, rows in self._rows.items():
            for widget in rows:
                self._form.setRowVisible(widget, method == selected)

    def field(self, name: str, method: str = None) -> QWidget:
        """The editor of parameter ``name`` (of ``method``, default: the selected algorithm)."""
        return self._fields[method or self.method.currentData()][name]

    def label(self, name: str, method: str = None):
        """The row label of parameter ``name`` (of ``method``, default: the selected algorithm)."""
        return self._form.labelForField(self.field(name, method))

    def values(self):
        """``(method, params)`` of the selected algorithm."""
        method = self.method.currentData()
        return method, self.values_of(method)

    def values_of(self, method: str) -> dict:
        """The shown parameters of algorithm ``method``."""
        fields = self._fields[method]
        return {param.name: _param_value(param, fields[param.name])
                for param in trackers.get(method).params}

    def values_over(self, method: str, stored: dict) -> dict:
        """The shown parameters of algorithm ``method``, but with ``stored``'s own value
        wherever the editor still shows it. A number box rounds to its decimals, so a stored
        value with more of them is shown rounded: that is not a change by the user, and taking
        the rounded number for one would quietly alter the setting."""
        fields = self._fields[method]
        values = {}
        for param in trackers.get(method).params:
            widget = fields[param.name]
            value = _param_value(param, widget)
            if param.name in stored:
                kept = stored[param.name]
                if isinstance(widget, QDoubleSpinBox) and not isinstance(kept, bool):
                    shown = min(max(float(kept), widget.minimum()), widget.maximum())
                    if abs(value - shown) <= 0.5000001 * 10.0 ** -widget.decimals():
                        value = kept
                elif value == kept and isinstance(value, bool) == isinstance(kept, bool):
                    value = kept
            values[param.name] = value
        return values

    def set_values(self, method: str, param_sets: dict) -> None:
        """Show ``method`` and the given parameters (``{algorithm id: params}``; algorithms and
        parameters that are not listed keep what they show). Not reported as a change."""
        self._quiet = True
        try:
            for algorithm in trackers.available():
                values = param_sets.get(algorithm.id, {})
                fields = self._fields.get(algorithm.id, {})
                for param in algorithm.params:
                    if param.name in values and param.name in fields:
                        _set_param_value(param, fields[param.name], values[param.name])
            self.method.setCurrentIndex(max(0, self.method.findData(method)))
        finally:
            self._quiet = False
        self.show_selected()


class TrackerDialog(QDialog):
    """Choose the tracking algorithm and edit its parameters.

    Every registered algorithm (:mod:`app.core.trackers`) gets form rows generated from its
    parameter schema (:class:`TrackerForm`); only the selected algorithm's rows are shown. OK
    applies the selected algorithm with its values.
    """

    def __init__(self, method: str, param_sets: dict, parent=None, *, workers: int = 0):
        """``param_sets`` maps each algorithm id to its current parameters; ``workers`` is the
        worker-process preference (0 = automatic)."""
        super().__init__(parent)
        self.setWindowTitle("Tracker")
        self._form = form = QFormLayout(self)
        self.form = TrackerForm(form, method, param_sets)
        self.method = self.form.method
        self.workers = QSpinBox()
        self.workers.setRange(0, MAX_TRACKING_WORKERS)
        self.workers.setSpecialValueText(f"Automatic ({default_workers()})")
        self.workers.setValue(int(workers))
        self.workers.setToolTip(
            "Processes that share the tracking work of this algorithm, for large jobs. "
            "Automatic uses half the CPU cores, at most 8; 1 uses none. "
            "The result is the same with any number.")
        form.addRow("Worker processes", self.workers)
        self.method.currentIndexChanged.connect(self._show_selected)
        self._show_selected()

        _add_buttons(self, form, save=self._save_defaults)

    def _show_selected(self, *_args) -> None:
        # Only algorithms that track every point independently can share the work.
        self._form.setRowVisible(self.workers, bool(trackers.get(self.method.currentData()).parallel))
        self.adjustSize()

    def field(self, name: str, method: str = None) -> QWidget:
        """The editor of parameter ``name`` (of ``method``, default: the selected algorithm)."""
        return self.form.field(name, method)

    def values(self):
        """``(method, params)`` of the selected algorithm."""
        return self.form.values()

    def _save_defaults(self) -> None:
        method, params = self.values()
        settings.update_section(trackers.get(method).settings_section, params)
        settings.update_section("tracking", {"method": method, "workers": self.workers.value()})


COLOR_MODES = (("One color (green)", "uniform"), ("FB error", "fb_error"),
               ("Displacement from reference", "displacement"),
               ("Strain Exx (horizontal)", "exx"), ("Strain Eyy (vertical)", "eyy"),
               ("Shear strain Exy", "exy"),
               ("Major principal strain e1", "e1"), ("Minor principal strain e2", "e2"))
TRAIL_MODES = (("None", "none"), ("From the previous frame", "previous"),
               ("Full trajectory", "full"))


def _choice_box(choices, value) -> QComboBox:
    box = QComboBox()
    for label, choice in choices:
        box.addItem(label, choice)
    box.setCurrentIndex(max(0, box.findData(value)))
    return box


class DisplayDialog(QDialog):
    """Adjust how tracker markers are drawn: visibility, size, opacity, color (one color or a
    scale by FB error / displacement / a local strain, optionally as a filled strain map),
    motion trails, displacement arrows, and an optional green box showing the tracking window
    around each tracked point.

    Changes are applied live via the ``on_change`` callback (called with ``values()`` on every
    edit); the caller restores its snapshot if the dialog is cancelled.
    """

    def __init__(self, params: dict, on_change, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Display")
        self._on_change = on_change

        self.show_markers = QCheckBox()
        self.show_markers.setChecked(bool(params["show_markers"]))

        self.marker_size = QSlider(Qt.Orientation.Horizontal)
        self.marker_size.setRange(1, 15)
        self.marker_size.setValue(int(params["marker_size"]))

        self.marker_opacity = QSlider(Qt.Orientation.Horizontal)
        self.marker_opacity.setRange(0, 100)
        self.marker_opacity.setValue(int(params["marker_opacity"]))

        self.show_window_box = QCheckBox()
        self.show_window_box.setChecked(bool(params["show_window_box"]))

        self.show_roi = QCheckBox()
        self.show_roi.setChecked(bool(params["show_roi"]))
        self.show_roi.setToolTip("Draw the ROI on the reference frame. Unchecked, it is still "
                                 "shown until seed points are detected or defined.")

        self.color_by = _choice_box(COLOR_MODES, params["color_by"])
        self.color_by.setToolTip("Color tracked points by a per-point quantity, with a key in the "
                                 "image's corner: FB error and displacement light (small) to dark "
                                 "(large); a strain blue (negative) through gray (zero) to red "
                                 "(positive). The scale is fixed over the tracked range.")
        self.strain_radius = QDoubleSpinBox()
        self.strain_radius.setRange(0.0, 10000.0)
        self.strain_radius.setDecimals(1)
        self.strain_radius.setSingleStep(5.0)
        self.strain_radius.setSuffix(" px")
        self.strain_radius.setSpecialValueText("Automatic")
        self.strain_radius.setValue(float(params["strain_radius"]))
        self.strain_radius.setToolTip(
            "Radius of the strain window: the strain at a point is fitted to the points whose "
            "reference position lies within this distance. Larger is smoother but resolves less "
            "detail. Automatic is 2.5 times the typical point spacing.")
        self.strain_map = QCheckBox()
        self.strain_map.setChecked(bool(params["strain_map"]))
        self.strain_map.setToolTip("Fill the area between the points with the strain color")
        self.trail = _choice_box(TRAIL_MODES, params["trail"])
        self.trail.setToolTip("Draw each point's path: the step from the previous frame, or "
                              "its whole trajectory from the reference frame")
        self.show_vectors = QCheckBox()
        self.show_vectors.setChecked(bool(params["show_vectors"]))
        self.show_vectors.setToolTip("An arrow from each point's reference position toward its "
                                     "current one")
        self.vector_scale = QDoubleSpinBox()
        self.vector_scale.setRange(0.1, 100.0)
        self.vector_scale.setDecimals(2)
        self.vector_scale.setSingleStep(1.0)
        self.vector_scale.setSuffix(" ×")
        self.vector_scale.setValue(float(params["vector_scale"]))
        self.vector_scale.setToolTip("Arrow length magnification: small motions are invisible "
                                     "at 1 ×")
        self.vector_scale.setEnabled(self.show_vectors.isChecked())
        self.show_vectors.toggled.connect(self.vector_scale.setEnabled)

        form = QFormLayout(self)
        form.addRow("Show trackers", self.show_markers)
        form.addRow("Marker size", self._with_value_label(self.marker_size, "px"))
        form.addRow("Opacity", self._with_value_label(self.marker_opacity, "%"))
        form.addRow("Color points by", self.color_by)
        form.addRow("Strain window radius", self.strain_radius)
        form.addRow("Filled strain map", self.strain_map)
        form.addRow("Trails", self.trail)
        form.addRow("Displacement arrows", self.show_vectors)
        form.addRow("Arrow scale", self.vector_scale)
        form.addRow("Show window-size box", self.show_window_box)
        form.addRow("Show ROI", self.show_roi)

        self._enable_strain_options()
        self.color_by.currentIndexChanged.connect(self._enable_strain_options)
        for widget in (self.show_markers, self.show_window_box, self.show_roi, self.show_vectors,
                       self.strain_map):
            widget.toggled.connect(self._emit)
        self.strain_radius.valueChanged.connect(self._emit)
        for slider in (self.marker_size, self.marker_opacity):
            slider.valueChanged.connect(self._emit)
        for box in (self.color_by, self.trail):
            box.currentIndexChanged.connect(self._emit)
        self.vector_scale.valueChanged.connect(self._emit)

        _add_buttons(self, form, self.values, "display")

    def _with_value_label(self, slider: QSlider, suffix: str) -> QWidget:
        """Wrap a slider with a live numeric read-out so the current value is visible."""
        box = QWidget()
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(f"{slider.value()}{suffix}")
        label.setMinimumWidth(36)
        slider.valueChanged.connect(lambda v: label.setText(f"{v}{suffix}"))
        layout.addWidget(slider, stretch=1)
        layout.addWidget(label)
        return box

    def _enable_strain_options(self) -> None:
        strain = self.color_by.currentData() in STRAIN_COLOR_MODES
        self.strain_radius.setEnabled(strain)
        self.strain_map.setEnabled(strain)

    def _emit(self) -> None:
        self._on_change(self.values())

    def values(self) -> dict:
        return dict(
            show_markers=self.show_markers.isChecked(),
            marker_size=self.marker_size.value(),
            marker_opacity=self.marker_opacity.value(),
            show_window_box=self.show_window_box.isChecked(),
            show_roi=self.show_roi.isChecked(),
            color_by=self.color_by.currentData(),
            trail=self.trail.currentData(),
            show_vectors=self.show_vectors.isChecked(),
            vector_scale=round(self.vector_scale.value(), 2),
            strain_radius=round(self.strain_radius.value(), 1),
            strain_map=self.strain_map.isChecked(),
        )


class GridDialog(QDialog):
    """Edit regular-grid spacing."""

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Regular Grid")

        self.spacing_x = QSpinBox()
        self.spacing_x.setRange(1, 1000)
        self.spacing_x.setValue(int(params["spacing_x"]))

        self.spacing_y = QSpinBox()
        self.spacing_y.setRange(1, 1000)
        self.spacing_y.setValue(int(params["spacing_y"]))

        form = QFormLayout(self)
        form.addRow("spacing_x", self.spacing_x)
        form.addRow("spacing_y", self.spacing_y)

        _add_buttons(self, form, self.values, "grid")

    def values(self) -> dict:
        return dict(spacing_x=self.spacing_x.value(), spacing_y=self.spacing_y.value())
