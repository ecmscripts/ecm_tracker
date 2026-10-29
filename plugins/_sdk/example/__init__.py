"""Copy this folder into the plugins folder (Plugins → Open Plugins Folder), rename it, Reload.

Three files, three roles (see plugins/PLUGIN_CONTRACT.md):

* ``engine.py`` — Qt-free state + ``@command`` actions; scripts use ``session.plugin("<folder>")``.
* ``window.py`` — the PySide6 view over the engine; imported lazily in ``launch()`` so the
  package, and with it the engine, also imports in headless scripts.
* ``__init__.py`` — metadata, ``ENGINE`` and ``launch()``.
"""
from app.plugins import TrackerPlugin

from .engine import StrainSummaryEngine


class StrainSummary(TrackerPlugin):
    API_VERSION = 2
    NAME = "Strain summary"
    DESCRIPTION = "Example: a scriptable engine with a window over it."
    ORDER = 100
    ENGINE = StrainSummaryEngine

    def __init__(self, ctx):
        super().__init__(ctx)
        self._window = None

    def launch(self):
        if self._window is None:
            from .window import StrainSummaryWindow  # Qt: imported only when the window opens

            self._window = StrainSummaryWindow(self.ctx, self.engine)
        self._window.show()
        self._window.raise_()
        return self._window

    def on_unload(self):
        if self._window is not None:
            self._window.dispose()
            self._window.close()
            self._window = None


PLUGIN = StrainSummary
