"""Pressure–strain analysis synchronized to image capture times from the file names.

Scriptable: ``session.plugin("pressure_strain")`` is the plugin's engine
(:class:`~plugins.pressure_strain.engine.PressureStrainEngine`); the window is a view over it.
"""
from app.plugins import TrackerPlugin

from .engine import PressureStrainEngine


class PressureStrainPlugin(TrackerPlugin):
    API_VERSION = 2
    NAME = "Pressure–Strain"
    DESCRIPTION = "Synchronize pressure data to frames and plot principal strain over pressure."
    ORDER = 30
    ENGINE = PressureStrainEngine

    def __init__(self, ctx):
        super().__init__(ctx)
        self._window = None

    def launch(self):
        if self._window is None:
            from .window import PressureStrainWindow  # Qt: imported only when the window opens

            self._window = PressureStrainWindow(self.ctx, self.engine)
        self._window.show()
        self._window.raise_()
        return self._window

    def on_unload(self):
        if self._window is not None:
            self._window.dispose()
            self._window.close()
            self._window = None


PLUGIN = PressureStrainPlugin
