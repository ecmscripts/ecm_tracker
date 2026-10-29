"""Pressure–strain plugin window: a view over :class:`~.engine.PressureStrainEngine`.

Every action goes through an engine command (so it is scriptable and recorded); the window only
holds view choices — the strain mode and zero-pressure toggle, remembered as preferences and
passed explicitly to the engine's ``export_csv`` / ``plot_series``.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .engine import MIN_POINTS


_MODE_LABELS = (
    ("ε₁ — major principal strain", "epsilon_1"),
    ("ε₂ — minor principal strain", "epsilon_2"),
    ("Mean — (ε₁ + ε₂) / 2", "mean"),
)


class PressureStrainWindow(QWidget):
    def __init__(self, ctx, engine):
        super().__init__(ctx.window)
        self.ctx = ctx
        self.engine = engine
        self._plot_window = None
        self._unsubscribe = []

        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("Pressure–Strain")
        self.resize(560, 390)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        root.addWidget(self._build_pressure_section())
        root.addWidget(self._build_plot_section())
        root.addStretch(1)

        saved = self.ctx.get_settings()
        saved_mode = saved.get("strain_mode", "epsilon_1")
        index = next(
            (i for i in range(self.strain_combo.count())
             if self.strain_combo.itemData(i) == saved_mode),
            0,
        )
        self.strain_combo.setCurrentIndex(index)
        self.zero_check.setChecked(bool(saved.get("zero_pressure", False)))

        self._connect()
        self._sync_pressure()

    def _build_pressure_section(self) -> QGroupBox:
        box = QGroupBox("1 · Pressure data")
        layout = QVBoxLayout(box)

        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("Load a pressure logger CSV…")
        self.load_button = QPushButton("Load CSV…")
        self.load_button.clicked.connect(self._choose_pressure)
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.load_button)
        layout.addLayout(row)

        self.pressure_info = QLabel()
        self.pressure_info.setWordWrap(True)
        self.pressure_info.setStyleSheet("color: #6b727a;")
        layout.addWidget(self.pressure_info)
        return box

    def _build_plot_section(self) -> QGroupBox:
        box = QGroupBox("2 · Plot and export")
        layout = QVBoxLayout(box)

        form = QFormLayout()
        self.strain_combo = QComboBox()
        for label, mode in _MODE_LABELS:
            self.strain_combo.addItem(label, mode)
        self.strain_combo.currentIndexChanged.connect(self._on_controls_changed)
        form.addRow("Strain:", self.strain_combo)
        layout.addLayout(form)

        self.zero_check = QCheckBox("Shift pressure at first plotted frame to zero")
        self.zero_check.toggled.connect(self._on_controls_changed)
        layout.addWidget(self.zero_check)

        self.tracking_info = QLabel("Run tracking in the main window to calculate strain.")
        self.tracking_info.setWordWrap(True)
        self.tracking_info.setStyleSheet("color: #6b727a;")
        layout.addWidget(self.tracking_info)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.plot_button = QPushButton("Plot")
        self.plot_button.setDefault(True)
        self.plot_button.clicked.connect(self._open_plot)
        self.export_button = QPushButton("Export CSV…")
        self.export_button.clicked.connect(self._export)
        buttons.addWidget(self.plot_button)
        buttons.addWidget(self.export_button)
        layout.addLayout(buttons)
        return box

    # --------------------------------------------------------------- pressure loading
    def _picker_start_directory(self) -> str:
        source = self.ctx.source_dir
        return os.path.dirname(os.path.abspath(source)) if source else ""

    def _choose_pressure(self) -> None:
        if not self.ctx.has_sequence:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load pressure data",
            self._picker_start_directory(),
            "Pressure CSV (*.csv);;All files (*)",
        )
        if path:
            self.load_pressure_file(path)

    def load_pressure_file(self, path: str) -> bool:
        """Load ``path`` through the engine, reporting a failure in a message box."""
        try:
            self.engine.load_pressure(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Pressure load failed", str(exc))
            return False
        return True

    # --------------------------------------------------------------- derived data
    def strain_mode(self) -> str:
        return self.strain_combo.currentData()

    def zero_pressure(self) -> bool:
        return self.zero_check.isChecked()

    def current_plot_series(self):
        series, _reason = self.plot_series_or_reason()
        return series

    def plot_series_or_reason(self):
        """Return ``(series, "")``, or ``(None, reason)`` explaining why nothing can be plotted."""
        return self.engine.plot_series_or_reason(self.strain_mode(), self.zero_pressure())

    # --------------------------------------------------------------- plotting/export
    def _open_plot(self) -> None:
        series, reason = self.plot_series_or_reason()
        if series is None:
            QMessageBox.warning(self, "Plot unavailable", reason)
            return
        if self._plot_window is None:
            try:
                from .plot import PressureStrainPlotWindow

                self._plot_window = PressureStrainPlotWindow(self)
            except Exception as exc:
                self._plot_window = None
                QMessageBox.critical(
                    self,
                    "matplotlib unavailable",
                    "A working matplotlib Qt backend is required for plotting.\n\n" + str(exc),
                )
                return
        self._plot_window.show()
        self._plot_window.raise_()
        self._plot_window.replot()

    def _refresh_plot(self) -> None:
        if self._plot_window is not None and self._plot_window.isVisible():
            self._plot_window.replot()

    def _close_plot(self) -> None:
        if self._plot_window is not None:
            self._plot_window.close()
            self._plot_window = None

    def on_plot_closed(self, window) -> None:
        if window is self._plot_window:
            self._plot_window = None

    def _export(self) -> None:
        series, reason = self.plot_series_or_reason()
        if series is None:
            QMessageBox.warning(self, "Export unavailable", reason)
            return
        pressure = self.engine.pressure
        start = os.path.dirname(pressure.source_path) if pressure is not None else ""
        default_path = os.path.join(start, "pressure_strain.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export pressure–strain data", default_path, "CSV (*.csv)"
        )
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            self.engine.export_csv(path, strain_mode=self.strain_mode(), zero_pressure=self.zero_pressure())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    # --------------------------------------------------------------- reactive state
    def _on_controls_changed(self, *_) -> None:
        if not hasattr(self, "zero_check"):
            return
        self.ctx.save_settings({"strain_mode": self.strain_mode(), "zero_pressure": self.zero_pressure()})
        self._refresh_plot()

    def _on_engine_changed(self, kinds) -> None:
        if self.engine.PRESSURE in kinds:
            self._sync_pressure()

    def _sync_pressure(self) -> None:
        """Show the engine's pressure data (loaded, replaced, or dropped with its sequence)."""
        pressure = self.engine.pressure
        if pressure is None:
            self.path_edit.clear()
            self.path_edit.setToolTip("")
            self.pressure_info.setText(
                "Choose a pressure CSV for the loaded image sequence." if self.ctx.has_sequence else
                "Load images first; the file picker opens one directory above the image folder."
            )
            self._close_plot()  # it showed data of the dropped pressure log
        else:
            self.path_edit.setText(pressure.source_path)
            self.path_edit.setToolTip(pressure.source_path)
            self.pressure_info.setText(self.engine.summary())
            self._refresh_plot()
        self._update_gating()

    def _on_tracking_changed(self, *_) -> None:
        self._update_gating()
        self._refresh_plot()

    def _update_gating(self) -> None:
        has_result, n_active = self.ctx.has_result, self.ctx.n_active
        self.load_button.setEnabled(self.ctx.has_sequence)
        ready = self.engine.has_pressure and has_result and n_active >= MIN_POINTS
        self.plot_button.setEnabled(ready)
        self.export_button.setEnabled(ready)
        self.strain_combo.setEnabled(has_result)
        self.zero_check.setEnabled(self.engine.has_pressure)

        if not has_result:
            self.tracking_info.setText("Run tracking in the main window to calculate strain.")
        elif n_active < MIN_POINTS:
            self.tracking_info.setText("At least three active tracked points are required.")
        else:
            self.tracking_info.setText(
                f"{n_active:,} active points × {self.ctx.frame_count:,} tracked frames."
            )

    def _connect(self) -> None:
        signals = self.ctx.signals
        self._unsubscribe = [
            self.ctx.subscribe(self.engine, self._on_engine_changed),
            self.ctx.subscribe(signals.sequence_changed, self._update_gating),
            self.ctx.subscribe(signals.result_changed, self._on_tracking_changed),
            self.ctx.subscribe(signals.mask_changed, self._on_tracking_changed),
        ]

    def dispose(self) -> None:
        """Final teardown on plugin unload (ordinary closes keep the cached view current)."""
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = []
        self._close_plot()

    def showEvent(self, event):
        super().showEvent(event)
        self._update_gating()

    def closeEvent(self, event):
        self._close_plot()
        super().closeEvent(event)
