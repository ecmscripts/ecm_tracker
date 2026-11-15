"""The Pressure–Strain engine: pressure data, its frame alignment and the export (Qt-free)."""
from __future__ import annotations

import os
from typing import Optional, Tuple

from app.plugins import Change, PluginEngine, SessionError, command

from . import analysis
from .analysis import STRAIN_MODES

#: Fewer active points cannot define a homogeneous affine strain fit.
MIN_POINTS = 3


class PressureStrainEngine(PluginEngine):
    """Principal strain against pressure, synchronized by image capture time.

    ``session.plugin("pressure_strain")``. Load a pressure logger CSV for the loaded image
    sequence (pressure is interpolated at each frame's capture time, read from its file name),
    then read or export strain against pressure over the tracked reference..last range::

        ps = session.plugin("pressure_strain")
        ps.load_pressure(r"C:/data/pressure.csv")
        series = ps.plot_series(strain_mode="mean", zero_pressure=True)
        ps.export_csv(r"C:/data/pressure_strain.csv", strain_mode="mean", zero_pressure=True)

    ``strain_mode`` is one of ``STRAIN_MODES`` (``"epsilon_1"``, ``"epsilon_2"``, ``"mean"``);
    ``zero_pressure`` subtracts the pressure at the reference frame. Loading another image
    sequence drops the pressure data (it was aligned to the old frames). The pressure file is
    saved with the project and loaded again when it is opened.
    """

    #: Change kind: pressure data loaded or dropped.
    PRESSURE = "pressure"
    STRAIN_MODES = STRAIN_MODES
    #: Version of the :meth:`project_state` format.
    STATE_VERSION = 1

    def __init__(self, ctx):
        super().__init__(ctx)
        self._pressure: Optional[analysis.PressureData] = None
        self._aligned: Optional[analysis.AlignedPressure] = None
        self._strain_cache = None  # (session revision, StrainSeries)

    # ---- reads ------------------------------------------------------------------------------
    @property
    def pressure(self) -> Optional[analysis.PressureData]:
        """The parsed pressure log (``source_path``, ``time_s``, ``pressure_mbar`` …), or None."""
        return self._pressure

    @property
    def aligned(self) -> Optional[analysis.AlignedPressure]:
        """Pressure interpolated at every global frame (NaN outside the log), or None."""
        return self._aligned

    @property
    def has_pressure(self) -> bool:
        return self._aligned is not None

    def summary(self) -> str:
        """One line describing the loaded pressure data and its alignment."""
        pressure, aligned = self._pressure, self._aligned
        if aligned is None:
            return "No pressure data loaded."
        covered = aligned.covered.nonzero()[0]
        coverage = (
            "all frames inside the log"
            if covered.size == aligned.pressure_mbar.size
            else f"only frames {covered[0]}–{covered[-1]} inside the log"
        )
        return (
            f"Capture-time alignment: {pressure.source_rows:,} CSV rows to "
            f"{aligned.pressure_mbar.size:,} frames, {coverage} · "
            f"logger clock residual ≤ {pressure.clock_residual_s * 1000:.0f} ms"
        )

    def strains(self) -> Optional[analysis.StrainSeries]:
        """Principal strains of every tracked frame (cut-indexed), or None without a tracking
        result with at least three active points. Cached until the tracking data changes."""
        ctx = self.ctx
        if not ctx.has_result or ctx.n_active < MIN_POINTS:
            return None
        revision = ctx.revision
        if self._strain_cache is None or self._strain_cache[0] != revision:
            coords, status = ctx.coords(active_only=True), ctx.track_status(active_only=True)
            corrections = [ctx.alignment_affine(ctx.cut_to_global(i)) for i in range(len(coords))]
            self._strain_cache = (revision, analysis.compute_principal_strains(
                coords, status, alignment_affines=corrections))
        return self._strain_cache[1]

    def plot_series_or_reason(self, strain_mode: str = "epsilon_1",
                              zero_pressure: bool = False) -> Tuple[Optional[analysis.PlotSeries], str]:
        """``(series, "")``, or ``(None, reason)`` explaining why nothing can be plotted."""
        if strain_mode not in STRAIN_MODES:
            raise ValueError(f"Unknown strain mode {strain_mode!r}; use one of {', '.join(STRAIN_MODES)}")
        strains = self.strains()
        if self._aligned is None or strains is None:
            return None, "Load pressure data and calculate tracking with at least three active points."
        ctx = self.ctx
        try:
            return analysis.build_plot_series(
                self._aligned, strains, ctx.reference_index, ctx.last_index,
                strain_mode, bool(zero_pressure),
            ), ""
        except ValueError as exc:
            return None, str(exc)

    def plot_series(self, strain_mode: str = "epsilon_1", zero_pressure: bool = False) -> analysis.PlotSeries:
        """The pressure/strain rows of the tracked range (exactly what is plotted and exported).
        Raises :class:`SessionError` with the reason when they cannot be computed."""
        series, reason = self.plot_series_or_reason(strain_mode, zero_pressure)
        if series is None:
            raise SessionError(reason)
        return series

    # ---- commands -----------------------------------------------------------------------------
    @command
    def load_pressure(self, path) -> int:
        """Load a pressure logger CSV (``Timestamp``, ``Arduino_ms``, ``Raw_mbar``) and align it to
        the loaded frames by capture time. Returns how many frames lie inside the log.

        Frame names must carry the capture time (``Image_<epoch ms>.<ext>`` or
        ``Image_YYYYMMDDHHMMSSmmm.<ext>``). Raises ``ValueError`` for an unreadable or
        mismatching file; the previously loaded data is then kept."""
        ctx = self.ctx
        if not ctx.has_sequence:
            raise SessionError("Load an image sequence before loading pressure data")
        path = os.fspath(path)
        pressure = analysis.parse_pressure_csv(path)
        aligned = analysis.align_pressure_to_images(pressure, analysis.image_capture_times(ctx.frame_paths))
        with self._change(self.PRESSURE):
            self._pressure, self._aligned = pressure, aligned
        ctx.status(f"Loaded pressure data from {os.path.basename(path)}")
        return int(aligned.covered.sum())

    @command
    def clear_pressure(self) -> None:
        """Drop the loaded pressure data."""
        if self._aligned is not None:
            with self._change(self.PRESSURE):
                self._pressure = self._aligned = None

    @command
    def export_csv(self, path, *, strain_mode: str = "epsilon_1", zero_pressure: bool = False) -> str:
        """Write one CSV row per tracked frame (pressure, strain, provenance); returns the path.

        The rows are exactly :meth:`plot_series` for the same arguments."""
        series = self.plot_series(strain_mode, zero_pressure)
        path = os.fspath(path)
        analysis.export_plot_csv(path, series, self.ctx.frame_paths)
        self.ctx.status(f"Exported pressure–strain data to {path}")
        return path

    # ---- projects -------------------------------------------------------------------------------
    def project_state(self) -> Optional[dict]:
        """The loaded pressure file (absolute, and relative to the images' folder), its content
        hash and how its clock lined up with the frames; None without pressure data."""
        if self._pressure is None:
            return None
        path = os.path.abspath(self._pressure.source_path)
        state = {"version": self.STATE_VERSION, "path": path,
                 "sha256": self._pressure.source_sha256,
                 "alignment_offset_s": self._alignment_offset(self._pressure, self._aligned)}
        if self.ctx.source_dir:
            try:
                state["relative_path"] = os.path.relpath(path, self.ctx.source_dir)
            except ValueError:  # another Windows drive: only the absolute path is meaningful
                pass
        return state

    @staticmethod
    def _alignment_offset(pressure, aligned) -> float:
        """Where the pressure log's clock sits relative to the frames' capture times (s). The
        logger's Timestamp is local time, read in this computer's time zone; frame names in
        epoch milliseconds are not, so this changes with the time zone of the computer."""
        return float(pressure.clock_offset_s - aligned.image_time_s[0])

    def restore_project_state(self, state) -> None:
        """Load the pressure file saved with the project again (looked up next to the images
        first, as the project may have moved). Refused (the state is kept) when the file's
        content changed or its local timestamps now land elsewhere on the frames' clock (a
        different time zone), as the frames' pressures would silently differ."""
        if not isinstance(state, dict) or state.get("version") != self.STATE_VERSION:
            raise ValueError("The saved pressure data has an unknown format.")
        candidates = []
        relative = state.get("relative_path")
        if isinstance(relative, str) and self.ctx.source_dir:
            candidates.append(os.path.normpath(os.path.join(self.ctx.source_dir, relative)))
        if isinstance(state.get("path"), str):
            candidates.append(state["path"])
        path = next((p for p in candidates if os.path.isfile(p)), None)
        if path is None:
            raise SessionError(f"The pressure file was not found: {candidates[-1] if candidates else '?'}")
        pressure = analysis.parse_pressure_csv(path)
        aligned = analysis.align_pressure_to_images(pressure, analysis.image_capture_times(self.ctx.frame_paths))
        # Projects saved before these were recorded restore as before.
        expected = state.get("sha256")
        if isinstance(expected, str) and expected != pressure.source_sha256:
            raise SessionError(
                f"The pressure file changed since the project was saved: {path}\n"
                "Load it again in the Pressure–Strain window to use its current content.")
        saved = state.get("alignment_offset_s")
        if isinstance(saved, (int, float)) and not isinstance(saved, bool):
            shift = self._alignment_offset(pressure, aligned) - float(saved)
            if not abs(shift) <= 1e-3:
                raise SessionError(
                    "The pressure log's local timestamps are read in this computer's time zone, "
                    "which differs from the one the project was saved in: every frame's pressure "
                    f"would move by {shift / 3600:+.2f} h. Open the project on a computer set to "
                    "the original time zone, or load the pressure file again deliberately.")
        with self._change(self.PRESSURE):
            self._pressure, self._aligned = pressure, aligned

    # ---- host changes ---------------------------------------------------------------------------
    def on_session_changed(self, kinds) -> None:
        if Change.SEQUENCE in kinds and self._aligned is not None:
            with self._change(self.PRESSURE):  # aligned to the frames of the old sequence
                self._pressure = self._aligned = None
