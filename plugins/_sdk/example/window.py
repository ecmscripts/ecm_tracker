"""The example plugin's window: a view over its engine (PySide6 lives only here).

Rules: never change plugin state here — call an engine command (that is what makes the click
scriptable and recordable); redraw from the engine's events and the host's signals; keep only
view choices (none here) in the window.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.plugins import SessionError


class StrainSummaryWindow(QWidget):
    def __init__(self, ctx, engine):
        super().__init__(ctx.window)
        self.ctx = ctx
        self.engine = engine
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("Strain summary")

        self.value = QLabel()
        self.list = QListWidget()
        remember = QPushButton("Remember…")
        remember.clicked.connect(self._remember)
        export = QPushButton("Export CSV…")
        export.clicked.connect(self._export)
        buttons = QHBoxLayout()
        buttons.addWidget(remember)
        buttons.addWidget(export)
        layout = QVBoxLayout(self)
        layout.addWidget(self.value)
        layout.addWidget(self.list)
        layout.addLayout(buttons)

        # ctx.subscribe releases every subscription when the plugin unloads; dispose() earlier.
        signals = ctx.signals
        self._unsubscribe = [
            ctx.subscribe(engine, self._refresh_list),  # engine state (from any caller)
            *(ctx.subscribe(signal, self._refresh_value)  # host data the read depends on
              for signal in (signals.result_changed, signals.mask_changed, signals.sequence_changed)),
        ]
        self._refresh_value()
        self._refresh_list()

    def _remember(self) -> None:
        label, ok = QInputDialog.getText(self, "Remember", "Label:",
                                         text=f"value {len(self.engine.snapshots) + 1}")
        if not ok:
            return
        try:
            self.engine.remember(label)  # recorded as session.plugin('<id>').remember('...')
        except SessionError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export", "strain_summary.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.engine.export_csv(path)
        except (SessionError, OSError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _refresh_value(self, *_) -> None:
        value = self.engine.mean_major_strain()
        self.value.setText("Track points first." if value is None else f"Mean major strain: {value:.4g}")

    def _refresh_list(self, *_) -> None:
        self.list.clear()
        for label, value in self.engine.snapshots:
            self.list.addItem(f"{label}: {value:.4g}")

    def dispose(self) -> None:
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = []
