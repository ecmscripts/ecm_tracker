"""Interactive homogeneous-motion (principal-stretch) zone tool.

Lets you draw polygon or rectangle zones on the canvas and edit them afterwards (drag vertices or
whole zones, add and remove vertices, delete zones, undo/redo); for each zone the tracked points
inside it are fit (least squares, reference → current frame) with an affine map whose linear part
is the homogenized deformation gradient ``F``. From the left Cauchy–Green tensor ``B = F Fᵀ`` the
tool reports the principal stretches ``λ1, λ2`` and their principal directions in the current
(deformed) configuration, live with the frame slider, while each zone's outline follows the
material. Each zone gets a unique color; a RANSAC dialog cleans one zone's or every zone's
points; a plot window shows λ1 (solid) / λ2 (dashed) over frames in the zone color; and the
per-frame stretches export to CSV. Demonstrates: canvas mouse capture and keys, overlays,
per-frame compute, embedded matplotlib, and ``ctx.apply_keep_mask``.

Scriptable: ``session.plugin("affine_zones")`` is the plugin's engine
(:class:`~plugins.affine_zones.engine.AffineZonesEngine`); the window is a view over it.
"""
from app.plugins import TrackerPlugin

from .engine import AffineZonesEngine


class AffineZonesPlugin(TrackerPlugin):
    API_VERSION = 2
    NAME = "Affine Zone Tool"
    DESCRIPTION = "Draw and edit zones; fit a RANSAC-cleaned affine deformation per zone."
    ORDER = 20  # pinned second, after MTS Uniaxial
    ENGINE = AffineZonesEngine

    def __init__(self, ctx):
        super().__init__(ctx)
        self._window = None

    def launch(self):
        if self._window is None:
            from .zones import AffineZonesWindow  # Qt: imported only when the window opens

            self._window = AffineZonesWindow(self.ctx, self.engine)
        self._window.show()
        return self._window

    def on_unload(self):
        if self._window is not None:
            self._window.dispose()
            self._window.close()
            self._window = None


PLUGIN = AffineZonesPlugin
