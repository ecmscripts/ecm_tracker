"""Pop-out matplotlib windows for the kinematics / stress curves (zoom, pan, save as image).

The MTS window shows these curves live in its own fast charts (:mod:`.signal_plot`); these
windows are for a closer look and for publication figures. Each embeds a ``FigureCanvasQTAgg``
in a top-level ``QWidget`` (never ``plt.show()``, which would fight the app's Qt event loop) and
pulls the owner's cached :class:`KinematicsSeries` at replot time, so RANSAC apply/undo
(``mask_changed``) and new results (``result_changed``) refresh them. matplotlib is imported
only when a window opens, so the plugin and its window open without it.

The owner (``MtsUniaxialWindow``) supplies the data through its engine: ``kinematics()`` (the
cached series), ``per_frame_force_N()`` (per-frame force in N) and ``state`` (the reference
cross-section and the incompressible flag).
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from . import style


def _load_matplotlib():
    """Import the matplotlib Qt backend, returning ``(FigureCanvas, Toolbar, Figure)``. Raises on
    failure so the caller can show a message and skip building the window."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    return FigureCanvasQTAgg, NavigationToolbar2QT, Figure


def matplotlib_available() -> bool:
    try:
        _load_matplotlib()
        return True
    except Exception:
        return False


def _style_axes(ax) -> None:
    """The app's quiet look: no top/right spines, light grid, muted ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9ced6")
    ax.tick_params(colors=style.MUTED, labelsize=9)
    ax.xaxis.label.set_color(style.TEXT_SOFT)
    ax.yaxis.label.set_color(style.TEXT_SOFT)
    ax.grid(True, color=style.GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax) -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small", loc="best", frameon=True, framealpha=0.9, edgecolor="#e3e7ec")


class _PlotWindow(QWidget):
    """Shared shell: toolbar + canvas, live refresh, owner notified on close."""

    def __init__(self, owner, title: str, size, subplots: int):
        super().__init__(owner)
        self.owner = owner
        self.ctx = owner.ctx
        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)  # owner drops its reference on close
        self.resize(*size)

        FigureCanvas, Toolbar, Figure = _load_matplotlib()
        self.figure = Figure(tight_layout=True, facecolor="#ffffff")
        self.canvas = FigureCanvas(self.figure)
        self.axes = [self.figure.add_subplot(1, subplots, i + 1) for i in range(subplots)]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(Toolbar(self.canvas, self))
        layout.addWidget(self.canvas, 1)

        self.ctx.signals.result_changed.connect(self.replot)
        self.ctx.signals.mask_changed.connect(self.replot)

    def replot(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def closeEvent(self, event):
        try:
            self.ctx.signals.result_changed.disconnect(self.replot)
            self.ctx.signals.mask_changed.disconnect(self.replot)
        except (TypeError, RuntimeError):
            pass
        self.owner.on_plot_closed(self)
        super().closeEvent(event)


class KinematicsPlotWindow(_PlotWindow):
    """Linear strains: ε₁/ε₂ over time (left) and ε₂ vs ε₁ (right), with the incompressible
    prediction overlaid on both when the material is flagged incompressible."""

    def __init__(self, owner):
        super().__init__(owner, "Kinematics — principal strains", (900, 460), 2)
        self.ax_t, self.ax_c = self.axes

    def replot(self):
        self.ax_t.clear()
        self.ax_c.clear()
        engine = self.owner.engine
        series = engine.kinematics()
        if series is not None:
            t = series.time_s
            self.ax_t.plot(t, series.eps_1, "-", color=style.E1, lw=1.6, label=r"$\varepsilon_1$ major")
            self.ax_t.plot(t, series.eps_2, "-", color=style.E2, lw=1.6, label=r"$\varepsilon_2$ minor")
            self.ax_c.plot(series.eps_1, series.eps_2, "-", color=style.E2, lw=1.6,
                           label=r"$\varepsilon_2$ measured")
            if engine.state.incompressible:
                self.ax_t.plot(t, series.eps_2_ico, "--", color=style.PREDICTION, lw=1.3,
                               label="incompressible prediction")
                if engine.state.loading_axis_deg is None:
                    self.ax_c.plot(series.eps_1, series.eps_2_ico, "--", color=style.PREDICTION,
                                   lw=1.3, label="incompressible prediction")
        self.ax_t.set_xlabel("time (s)")
        self.ax_t.set_ylabel(r"linear strain $\varepsilon$")
        self.ax_c.set_xlabel(r"$\varepsilon_1$ (major principal)")
        self.ax_c.set_ylabel(r"$\varepsilon_2$ (minor principal)")
        for ax in (self.ax_t, self.ax_c):
            _style_axes(ax)
            _legend(ax)
        self.canvas.draw_idle()


class StressPlotWindow(_PlotWindow):
    """First Piola–Kirchhoff (``mode='pk'``) or Cauchy (``mode='cauchy'``) stress vs axial strain.

    One parameterized class — the two differ only in the y-array and label:
      • PK (nominal):  P = force / A₀                       (MPa)
      • Cauchy (true): σ = λ₁ · P   (incompressible only)   (MPa)
    """

    def __init__(self, owner, mode):
        is_pk = mode == "pk"
        super().__init__(owner, "Nominal stress (first Piola–Kirchhoff)" if is_pk
                         else "True stress (Cauchy)", (680, 500), 1)
        self.mode = mode
        self.ax = self.axes[0]
        self._ylabel = "nominal stress P (MPa)" if is_pk else r"true stress $\sigma$ (MPa)"

    def replot(self):
        self.ax.clear()
        engine = self.owner.engine
        series = engine.kinematics()
        force_N = engine.per_frame_force_N()
        a0 = engine.state.reference_area_mm2
        if series is not None and force_N is not None and a0 > 0:
            pk = force_N / a0  # N/mm² = MPa
            y = pk if self.mode == "pk" else series.axial_lambda * pk
            self.ax.plot(series.axial_lambda - 1, y, "-", lw=1.8,
                         color=style.STRESS if self.mode == "pk" else style.TRUE_STRESS)
        self.ax.set_title("force basis: " + engine.state.force_basis.replace("_", " "),
                          fontsize=9, color=style.MUTED, loc="right")
        self.ax.set_xlabel("axial engineering strain (λ − 1)")
        self.ax.set_ylabel(self._ylabel)
        _style_axes(self.ax)
        self.canvas.draw_idle()
