"""MTS Uniaxial — synchronize MTS force/displacement sensor data with the image sequence.

Loads an experiment (images in acquisition-log order + the MTS ``.dat`` sensor stream),
interpolates the sensor onto the image timeline (with a user temporal offset), lets the user crop
the experiment window and pick a zero-stress reference frame, zeroes the channels, and sets the
core app's tracked range. After the user tracks in the main window, it exports per-frame tracked
coordinates aligned with the interpolated, zeroed force & displacement.

Scriptable: ``session.plugin("mts_uniaxial")`` is the plugin's engine
(:class:`~plugins.mts_uniaxial.engine.MtsUniaxialEngine`); the window is a view over it. See
``plugins/mts_uniaxial/README.md`` for the workflow, the project-folder file set, and resume
behaviour.
"""
from app.plugins import TrackerPlugin

from .engine import MtsUniaxialEngine


class MtsUniaxialPlugin(TrackerPlugin):
    API_VERSION = 2
    NAME = "MTS Uniaxial"
    DESCRIPTION = "Sync MTS force/displacement with the image sequence and set the tracked range."
    ORDER = 10  # pinned first in the Plugins menu / side-pane
    ENGINE = MtsUniaxialEngine

    def __init__(self, ctx):
        super().__init__(ctx)
        self._window = None

    def launch(self):
        if self._window is None:
            from .window import MtsUniaxialWindow  # Qt: imported only when the window opens
            self._window = MtsUniaxialWindow(self.ctx, self.engine)
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()
        return self._window

    def on_unload(self):
        if self._window is not None:
            self._window.dispose()
            self._window.close()
            self._window = None


PLUGIN = MtsUniaxialPlugin
