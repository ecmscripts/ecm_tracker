"""The example plugin's engine: its state and its commands (Qt-free — never import PySide6 here).

Everything the plugin can *do* is a ``@command`` on this class, so the same action runs from the
window's buttons, the Python console (``session.plugin("<folder name>")``), scripts and headless
runs (``tracker --run``), and is written into recorded macros. Reads are plain methods.
This module uses absolute imports only, so its test can import it directly.
"""
import csv
import os
from typing import Optional, Tuple

import numpy as np

from app.plugins import Change, PluginEngine, SessionError, command
from app.plugins.analysis import atomic_open, compute_series


def mean_major_strain(snapshot) -> Optional[float]:
    """Pure calculation: ignore failed tracks; use only the documented SDK."""
    if snapshot is None:
        return None
    # These artificial monotonic times are ONLY for a time-independent strain summary.
    # For time derivatives, supply independently calibrated acquisition timestamps.
    series = compute_series(snapshot.coords, np.arange(len(snapshot.frame_indices)), snapshot.valid)
    finite = series.eps_1[np.isfinite(series.eps_1)]
    return float(finite.mean()) if finite.size else None


class StrainSummaryEngine(PluginEngine):
    """Mean major principal strain of the tracked points, with labelled snapshots.

    ``session.plugin("<folder name>")``::

        summary = session.plugin("strain_summary")
        summary.mean_major_strain()          # a read: never recorded
        summary.remember("after preload")    # a command: recorded in macros
        summary.export_csv(r"C:/data/strain_summary.csv")

    Loading another image sequence drops the snapshots (they described the old images). They are
    saved with the project and come back when it is opened again.
    """

    #: This engine's change kind (what the window's listener receives).
    SNAPSHOTS = "snapshots"
    #: Version of the project_state() format: bump it when the format changes.
    STATE_VERSION = 1

    def __init__(self, ctx):
        super().__init__(ctx)  # required: sets up the engine's events
        self._snapshots = []  # workflow state lives in the engine, never in the window

    # ---- reads ------------------------------------------------------------------------------
    @property
    def snapshots(self) -> Tuple[Tuple[str, float], ...]:
        """The remembered ``(label, value)`` pairs, oldest first."""
        return tuple(self._snapshots)

    def mean_major_strain(self) -> Optional[float]:
        """Mean major principal strain of the active points, or None without tracking."""
        return mean_major_strain(self.ctx.tracks())

    # ---- commands -----------------------------------------------------------------------------
    @command
    def remember(self, label: str) -> float:
        """Store the current mean major strain under ``label``; returns the value."""
        value = self.mean_major_strain()
        if value is None:
            raise SessionError("Track points first.")
        with self._change(self.SNAPSHOTS):
            self._snapshots.append((str(label), value))
        return value

    @command
    def clear_snapshots(self) -> None:
        """Forget every remembered value."""
        if self._snapshots:
            with self._change(self.SNAPSHOTS):
                self._snapshots.clear()

    @command
    def export_csv(self, path) -> str:
        """Write the remembered values as CSV (``label``, ``mean_major_strain``); returns the path."""
        if not self._snapshots:
            raise SessionError("Remember a value first.")
        path = os.fspath(path)
        with atomic_open(path, newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["label", "mean_major_strain"])
            writer.writerows((label, f"{value:.9g}") for label, value in self._snapshots)
        self.ctx.status(f"Exported {len(self._snapshots)} value(s) to {path}")
        return path

    # ---- the project: saved with the analysis, restored when it is opened again -----------------
    def project_state(self):
        """The remembered values as JSON data, or None when there is nothing to save."""
        if not self._snapshots:
            return None
        return {"version": self.STATE_VERSION,
                "snapshots": [[label, value] for label, value in self._snapshots]}

    def restore_project_state(self, state) -> None:
        """Take the saved values back (validated first; raising changes nothing)."""
        if state.get("version") != self.STATE_VERSION:
            raise ValueError("The saved snapshots have an unknown format.")
        snapshots = [(str(label), float(value)) for label, value in state["snapshots"]]
        with self._change(self.SNAPSHOTS):
            self._snapshots = snapshots

    # ---- host changes made by others ------------------------------------------------------------
    def on_session_changed(self, kinds) -> None:
        if Change.SEQUENCE in kinds and self._snapshots:
            with self._change(self.SNAPSHOTS):
                self._snapshots.clear()
