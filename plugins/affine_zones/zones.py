"""Affine Zone Tool window: zone drawing, the zone table, RANSAC cleaning dialog and stretch plot.

A view over :class:`~.engine.AffineZonesEngine` (``session.plugin("affine_zones")``): every action
(add / clear zones, recolor, RANSAC, export) is an engine command, so it is scriptable and
recorded in macros; the window only draws, collects mouse input and holds view choices (the
"include alignment" checkbox, remembered as a preference and passed explicitly to the engine).
The Qt-free math (``Zone``, ``fit_zone_deformation``, ``fit_zone_affine`` …) lives in
:mod:`.engine` and is re-exported here.
"""
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.plugins import CanvasInteraction
from app.plugins.analysis import principal_stretches  # noqa: F401 -- re-exported for the gauge/tests

from .engine import (  # noqa: F401 -- re-exported: the Qt-free helpers used to live here
    MIN_ZONE_POINTS,
    PALETTE,
    Zone,
    _ransac_affine,
    default_zone_color,
    fit_zone_affine,
    fit_zone_deformation,
    points_in_polygon,
)

OUTLIER_COLOR = QColor(255, 60, 60)


def _snap(value: float) -> float:
    """Round a mouse coordinate to 0.01 px *before* it is applied, so a recorded macro holds
    exactly the value the window used."""
    return round(float(value), 2)


class ZoneDrawTool(CanvasInteraction):
    """Collects polygon vertices from canvas clicks while the user draws a zone."""

    def __init__(self, window):
        self.window = window
        self.vertices = []

    def on_press(self, image_pt, event):
        ctx = self.window.ctx
        if ctx.current_index != ctx.reference_index:
            # Zone membership is tested against reference-frame positions (coords[0]); a vertex
            # placed while viewing another frame would enclose the wrong points, or none.
            ctx.status("Zones are drawn on the reference frame — jump back to it to add vertices.")
            return
        self.vertices.append((image_pt.x(), image_pt.y()))
        self.window.on_draw_progress()

    def on_right_press(self, image_pt, event):
        self.window._finish_zone(continue_drawing=True)

    def on_cancel(self):
        # Another tool, a range change or a new sequence took the canvas: drop the unfinished zone.
        self.window._on_draw_cancelled(self)


# Table columns
COL_ZONE, COL_COLOR, COL_PTS, COL_L1, COL_L2, COL_V1, COL_V2 = range(7)


class AffineZonesWindow(QWidget):
    def __init__(self, ctx, engine):
        super().__init__(ctx.window)
        self.ctx = ctx
        self.engine = engine
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle("Affine Zone Tool")
        self.setMinimumWidth(640)
        self._tool = None
        self._ransac_dialog = None
        self._ransac_preview = None  # (zone_idx, local_idx, inliers) while previewing
        self._plot_window = None
        self._gauge_window = None
        self._fits_cache = None  # per-zone fits for the current state; invalidated in _refresh

        self.new_btn = QPushButton("New Zone")
        self.finish_btn = QPushButton("Finish Zone")
        self.finish_btn.setToolTip(
            "Finish the current zone and stop drawing. Right-click on the image to finish "
            "a zone and keep drawing more zones."
        )
        self.all_points_btn = QPushButton("All Points Zone")
        self.clear_btn = QPushButton("Clear Zones")
        self.ransac_btn = QPushButton("RANSAC…")
        self.plot_btn = QPushButton("Plot Curves")
        self.gauge_btn = QPushButton("Direction Gauge")
        self.export_btn = QPushButton("Export CSV…")
        self.new_btn.clicked.connect(self._start_zone)
        self.finish_btn.clicked.connect(self._finish_zone)
        self.all_points_btn.clicked.connect(self._add_all_points_zone)
        self.clear_btn.clicked.connect(self._clear_zones)
        self.ransac_btn.clicked.connect(self._open_ransac)
        self.plot_btn.clicked.connect(self._open_plot)
        self.gauge_btn.clicked.connect(self._open_gauge)
        self.export_btn.clicked.connect(self._export)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Zone", "Color", "Pts", "λ1", "λ2", "v1 (x,y)", "v2 (x,y)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.include_alignment = QCheckBox("Include alignment affine maps if present")
        self.include_alignment.setChecked(ctx.get_settings().get("include_alignment_affines", True) is not False)
        self.include_alignment.setToolTip(
            "Restore alignment scale/shear in all reported stretches and directions. "
            "Alignment translation and rigid rotation remain excluded; tracking and RANSAC use aligned pixels.")
        self.include_alignment.toggled.connect(self._alignment_toggled)

        top = QHBoxLayout()
        for b in (self.new_btn, self.finish_btn, self.all_points_btn, self.clear_btn):
            top.addWidget(b)
        analysis = QHBoxLayout()
        for b in (self.ransac_btn, self.plot_btn, self.gauge_btn, self.export_btn):
            analysis.addWidget(b)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(analysis)
        layout.addWidget(self.include_alignment)
        layout.addWidget(self.hint)
        layout.addWidget(self.table)

        signals = ctx.signals
        self._unsubscribe = [
            ctx.subscribe(engine, self._on_engine_changed),
            ctx.subscribe(signals.frame_changed, self._on_frame_changed),
            # A new sequence emits only sequence_changed (and the engine reports nothing when it
            # had no zones to clear): the buttons and hint still need the new state.
            ctx.subscribe(signals.sequence_changed, self._refresh),
            ctx.subscribe(signals.range_changed, self._refresh),
            ctx.subscribe(signals.result_changed, self._refresh),
            ctx.subscribe(signals.mask_changed, self._refresh),
        ]
        self._refresh()  # also refreshes button-enable state (see _refresh's tail)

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
        if self._tool is not None:
            self.ctx.end_canvas_interaction()
            self._tool = None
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
        self._ransac_preview = None  # its zone index may be gone or renumbered
        self._refresh()
        if self._ransac_dialog is not None:
            if self.engine.zones:
                self._ransac_dialog.preview()
            else:
                self._ransac_dialog.close()

    # ---- drawing zones --------------------------------------------------
    def _start_zone(self):
        if not self.ctx.has_sequence:
            return
        self.ctx.set_current_frame(self.ctx.reference_index)
        self._tool = ZoneDrawTool(self)
        self.ctx.begin_canvas_interaction(self._tool)
        self.ctx.status(
            "Left-click to add vertices; right-click to finish a zone and start another. "
            "Press “Finish Zone” to finish and stop drawing."
        )
        self._update_buttons()

    def on_draw_progress(self):
        self.ctx.request_redraw()

    def _on_draw_cancelled(self, tool):
        if self._tool is not tool:
            return
        self._tool = None
        self._update_buttons()
        self.ctx.request_redraw()

    def _finish_zone(self, *, continue_drawing=False):
        if continue_drawing and self._tool is None:
            return
        tool = self._tool
        if tool is not None and len(tool.vertices) < MIN_ZONE_POINTS and (
            continue_drawing or tool.vertices
        ):
            # Too few vertices for a polygon: keep drawing rather than silently discarding them.
            # (The button with *no* vertices simply leaves drawing mode.)
            self.ctx.status("Add at least 3 vertices to finish the zone.")
            return
        if tool is not None and len(tool.vertices) >= MIN_ZONE_POINTS:
            try:
                self.engine.add_zone([(_snap(x), _snap(y)) for x, y in tool.vertices])
            except (ValueError, IndexError) as exc:  # SessionError is a ValueError
                self.ctx.status(str(exc))
                return
        if continue_drawing:
            tool.vertices.clear()
        else:
            self.ctx.end_canvas_interaction()
            self._tool = None
        self._refresh()  # rebuilds the table and refreshes button-enable state
        if continue_drawing:
            self.ctx.status(
                "Zone finished. Left-click to start another; press “Finish Zone” to stop drawing."
            )

    def _add_all_points_zone(self):
        """Add one zone — the convex hull of all active reference-frame points."""
        try:
            self.engine.add_all_points_zone()
        except ValueError as exc:  # SessionError: too few / collinear points
            self.ctx.status(str(exc))

    def _clear_zones(self):
        self.engine.clear_zones()

    def _update_buttons(self):
        drawing = self._tool is not None
        self.new_btn.setEnabled(not drawing and self.ctx.has_sequence)
        self.finish_btn.setEnabled(drawing)
        self.all_points_btn.setEnabled(not drawing and self.ctx.has_result)
        has = bool(self.engine.zones)
        self.clear_btn.setEnabled(has)
        self.export_btn.setEnabled(has and self.ctx.has_result)
        self.plot_btn.setEnabled(has and self.ctx.has_result)
        self.gauge_btn.setEnabled(has and self.ctx.has_result)
        self.ransac_btn.setEnabled(
            not drawing and self.ctx.has_result and self.table.currentRow() >= 0
        )

    # ---- compute --------------------------------------------------------
    def _alignment_toggled(self):
        settings = self.ctx.get_settings()
        settings["include_alignment_affines"] = self.include_alignment.isChecked()
        self.ctx.save_settings(settings)
        self._refresh()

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

    def _on_frame_changed(self, _global_index=None):
        # Only the current-frame fits/table/overlay depend on the frame; the plot (all frames) and
        # the gauge (its own slider) do not, and replotting them per slider tick stalls scrubbing.
        self._refresh(data_changed=False)

    def _refresh(self, *, data_changed=True):
        self._fits_cache = None  # state changed: recompute fits once, then reuse in _paint
        if self._ransac_dialog is not None and not self.ctx.has_result:
            self._ransac_dialog.close()  # bound to the discarded result (its finished() clears us)
        zones = self.engine.zones
        fits = self._get_fits()
        self.table.setRowCount(len(zones))
        for z, (zone, fit) in enumerate(zip(zones, fits)):
            self._set_cell(z, COL_ZONE, str(z + 1))
            button = self.table.cellWidget(z, COL_COLOR)
            if button is None:
                self._install_color_button(z)  # only build it once per row, not every refresh
            else:
                self._style_color_button(button, zone.color)  # rows shift when a zone is removed
            if fit is None:
                for col in (COL_PTS, COL_L1, COL_L2, COL_V1, COL_V2):
                    self._set_cell(z, col, "—")
                continue
            local_idx, F = fit
            lam1, lam2, v1, v2 = principal_stretches(F)
            self._set_cell(z, COL_PTS, str(local_idx.size))
            self._set_cell(z, COL_L1, f"{lam1:.4f}")
            self._set_cell(z, COL_L2, f"{lam2:.4f}")
            self._set_cell(z, COL_V1, f"{v1[0]:.3f}, {v1[1]:.3f}")
            self._set_cell(z, COL_V2, f"{v2[0]:.3f}, {v2[1]:.3f}")
        if not self.ctx.has_result:
            self.hint.setText("No tracking result yet — run tracking first.")
        elif self.ctx.current_cut == 0:
            self.hint.setText("On the reference frame F = I (λ1 = λ2 = 1); move the slider.")
        else:
            self.hint.setText(
                f"{len(zones)} zone(s). Stretches map reference → current frame. {self.analysis_label()}"
            )
        self._update_buttons()
        if data_changed:
            if self._gauge_window is not None and self._gauge_window.isVisible():
                self._gauge_window.refresh()  # propagate zone add/clear/recolor + RANSAC edits
            self._refresh_plot()
        self.ctx.request_redraw()

    def _set_cell(self, row, col, text):
        self.table.setItem(row, col, QTableWidgetItem(text))

    def _install_color_button(self, row):
        btn = QPushButton()
        btn.setFixedHeight(20)
        self._style_color_button(btn, self.engine.zones[row].color)
        btn.clicked.connect(lambda _=False, r=row: self._pick_color(r))
        self.table.setCellWidget(row, COL_COLOR, btn)

    @staticmethod
    def _style_color_button(btn, color):
        btn.setStyleSheet(
            f"background-color: {QColor(color).name()}; border: 1px solid #888; border-radius: 3px;"
        )

    def _pick_color(self, row):
        zones = self.engine.zones
        if not (0 <= row < len(zones)):
            return
        color = QColorDialog.getColor(QColor(zones[row].color), self, "Zone color")
        if color.isValid():
            self.engine.set_zone_color(row, color.name())  # -> engine event -> _refresh

    # ---- RANSAC ---------------------------------------------------------
    def selected_zone_index(self):
        row = self.table.currentRow()
        return row if 0 <= row < len(self.engine.zones) else None

    def _open_ransac(self):
        if self.selected_zone_index() is None:
            return
        if self._ransac_dialog is None:
            self._ransac_dialog = RansacDialog(self)
        self._ransac_dialog.sync_frame_range()  # set range + jump to last frame
        self._ransac_dialog.show()
        self._ransac_dialog.raise_()
        self._ransac_dialog.preview()

    def set_ransac_preview(self, preview):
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
        corrected = self.ctx.has_sequence and include and any(
            not np.array_equal(self.correction_at(cut), np.eye(2)) for cut in range(self.ctx.frame_count))
        filename = "zone_stretches_with_alignment.csv" if corrected else "zone_stretches.csv"
        default_path = os.path.join(self.ctx.source_dir, filename) if self.ctx.source_dir else filename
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

    # ---- overlay --------------------------------------------------------
    def _paint(self, painter, ctx):
        fits = self._get_fits()
        coords = ctx.coords(active_only=True)
        cut = ctx.current_cut
        cur_pts = coords[cut] if (coords is not None and cut is not None) else None
        for z, (zone, fit) in enumerate(zip(self.engine.zones, fits)):
            color = QColor(zone.color)
            screen = QPolygonF([ctx.image_to_screen(x, y) for x, y in zone.polygon])
            painter.setPen(QPen(color, 2))
            fill = QColor(color)
            fill.setAlpha(30)
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(screen)
            if fit is None or cur_pts is None:
                continue
            local_idx, _F = fit
            # RANSAC outliers (red) for the zone being previewed; everything else in zone color.
            outlier_set = set()
            if self._ransac_preview is not None and self._ransac_preview[0] == z:
                _zi, prev_idx, prev_inliers = self._ransac_preview
                outlier_set = set(int(i) for i in prev_idx[~prev_inliers])
            for j in local_idx:
                pt_color = OUTLIER_COLOR if int(j) in outlier_set else color
                painter.setPen(QPen(pt_color, 1))
                painter.setBrush(QBrush(pt_color))
                painter.drawEllipse(ctx.image_to_screen(*cur_pts[j]), 3, 3)

        # in-progress polygon being drawn
        if self._tool is not None and self._tool.vertices:
            pts = [ctx.image_to_screen(x, y) for x, y in self._tool.vertices]
            painter.setPen(QPen(QColor(255, 215, 0), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(pts) >= 2:
                painter.drawPolyline(QPolygonF(pts))
            for p in pts:
                painter.drawEllipse(p, 4, 4)


class RansacDialog(QDialog):
    """Tune RANSAC parameters and clean the selected zone's points (current frame)."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.ctx = owner.ctx
        self.engine = owner.engine
        self.setWindowTitle("RANSAC zone cleaning")
        self.setWindowFlags(Qt.WindowType.Window)

        self.frame_spin = QSpinBox()  # range/value set per-open by sync_frame_range()
        self.sample_size = QSpinBox()
        self.sample_size.setRange(MIN_ZONE_POINTS, 50)
        self.sample_size.setValue(6)
        self.reproj = QDoubleSpinBox()
        self.reproj.setRange(0.1, 50.0)
        self.reproj.setSingleStep(0.5)
        self.reproj.setValue(3.0)
        self.reproj.setDecimals(2)
        self.max_iters = QSpinBox()
        self.max_iters.setRange(10, 100000)
        self.max_iters.setValue(2000)
        self.confidence = QDoubleSpinBox()
        self.confidence.setRange(0.50, 0.99999)
        self.confidence.setDecimals(5)
        self.confidence.setSingleStep(0.001)
        self.confidence.setValue(0.99)

        form = QFormLayout()
        form.addRow("Frame", self.frame_spin)
        form.addRow("Points per fit", self.sample_size)
        form.addRow("Reproj threshold (px)", self.reproj)
        form.addRow("Max iterations", self.max_iters)
        form.addRow("Confidence", self.confidence)

        self.count_label = QLabel("—")
        self.apply_btn = QPushButton("Apply Cleaning")
        self.apply_btn.clicked.connect(self._apply)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.count_label)
        layout.addWidget(self.apply_btn)
        layout.addWidget(buttons)

        for w in (self.reproj, self.confidence):
            w.valueChanged.connect(self.preview)
        self.max_iters.valueChanged.connect(self.preview)
        self.sample_size.valueChanged.connect(self.preview)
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

    def _fit(self):
        """``(zone index, (local_idx, inliers) or None)`` at the current frame."""
        z = self.owner.selected_zone_index()
        if z is None or self.ctx.current_cut is None:
            return z, None
        try:
            return z, self.engine.ransac_preview(z, frame=self.ctx.current_index, **self.params())
        except (ValueError, IndexError):
            return z, None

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

    def preview(self):
        z, fit = self._fit()
        if fit is None:
            self.count_label.setText("Selected zone has no valid fit at this frame.")
            self.apply_btn.setEnabled(False)
            self.owner.set_ransac_preview(None)
            return
        local_idx, inliers = fit
        n_out = int((~inliers).sum())
        self.count_label.setText(
            f"Zone {z + 1}: {int(inliers.sum())} inliers / {n_out} outliers (red)."
        )
        self.apply_btn.setEnabled(n_out > 0)
        self.owner.set_ransac_preview((z, local_idx, inliers))

    def _apply(self):
        z, fit = self._fit()
        if fit is None:
            return
        try:
            # Every parameter explicitly, so the recorded macro judges exactly this frame.
            self.engine.apply_ransac(z, frame=self.ctx.current_index, **self.params())
        except (ValueError, IndexError) as exc:  # SessionError is a ValueError
            QMessageBox.warning(self, "RANSAC", str(exc))
            return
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
    """Embedded matplotlib plot of λ1 (solid) / λ2 (dashed) over frames, per zone color."""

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
        toolbar = NavigationToolbar2QT(self.canvas, self)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.replot)

        layout = QVBoxLayout(self)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas)
        layout.addWidget(self.refresh_btn)

        self.ctx.signals.result_changed.connect(self.replot)
        self.ctx.signals.mask_changed.connect(self.replot)

    def replot(self):
        self.ax.clear()
        include = self.owner.include_alignment_enabled()
        series = self.owner.engine.series(include_alignment=include)
        if series is not None:
            for z, zone in enumerate(self.owner.engine.zones):
                self.ax.plot(series.frame_indices, series.lambda_1[z], "-", color=zone.color, label=f"Zone {z + 1} λ1")
                self.ax.plot(series.frame_indices, series.lambda_2[z], "--", color=zone.color, label=f"Zone {z + 1} λ2")
        self.ax.set_xlabel("frame (global index)")
        self.ax.set_ylabel("principal stretch λ")
        self.ax.set_title("Including alignment scale/shear" if include else "Residual deformation",
                          fontsize="small")
        self.ax.grid(True, alpha=0.3)
        if self.ax.lines:  # a legend without artists only produces a matplotlib warning
            self.ax.legend(fontsize="small", ncol=2)
        self.canvas.draw_idle()

    def closeEvent(self, event):
        try:
            self.ctx.signals.result_changed.disconnect(self.replot)
            self.ctx.signals.mask_changed.disconnect(self.replot)
        except (TypeError, RuntimeError):
            pass
        self.owner.on_plot_closed()
        super().closeEvent(event)
