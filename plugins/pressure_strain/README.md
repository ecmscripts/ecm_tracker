# Pressure–Strain

Loads a pressure logger CSV containing `Timestamp`, `Arduino_ms` and `Raw_mbar`, matches it to
the loaded image sequence by real capture time, and plots homogeneous principal linear strain
against pressure after tracking.

For aligned image pairs, strain includes the scale and shear removed by alignment. Alignment
translation and rotation remain excluded. The CSV provenance records the restoration matrices
used for the tracked frames; plots and exports use the same corrected strains.

Each frame's capture time is read from its file name: `Image_<epoch ms>.<ext>` (13 digits, may be zero-padded to 16) or
`Image_YYYYMMDDHHMMSSmmm.<ext>` (local time). Other names are rejected; file modification time
is not used because it is the save or copy time, not the capture time. Pressure sample times come
from the logger's own `Arduino_ms` clock, shifted onto the PC clock by the median of
`Timestamp - Arduino_ms` (the PC `Timestamp` alone jitters because serial rows arrive in bursts).
Pressure is linearly interpolated at each frame's capture time. The logger may start before and
stop after the camera; frames outside the log's time range get no pressure, and a tracked
Reference-to-Last range that includes such frames cannot be plotted or exported.

Both clocks must belong to the same computer (or to synchronized computers), and the CSV's local
`Timestamp` and local-time image names are interpreted in this computer's time zone. Logger clock
drift is not modelled; on real logs it stayed below ~0.1 s over 8.5 minutes.

A project remembers the pressure file's content hash and where its clock sat relative to the
frames. Reopening it does not restore the pressure data (with a warning) if the file changed since,
or if this computer's time zone would move the log relative to `Image_<epoch ms>` frame names.

Tracking arrays begin at the main window's reference frame, so the plugin first aligns pressure
globally and only then slices the reference-to-last range; choosing a later reference therefore
uses the corresponding later pressure value.

The strain selector offers ε₁, ε₂, and their arithmetic mean. The optional zero-pressure setting
subtracts pressure at the current reference frame. Export writes one row per tracked frame and
always reflects the selected strain and zero-pressure setting shown by the current plot.

## Scripting and macros

The plugin's state lives in its engine (`engine.py`, Qt-free); the window is a view over it.
`session.plugin("pressure_strain")` exposes the same actions to the Python console, scripts and
headless runs, and the window's actions are recorded in macros as these commands:

| Window | Command |
|---|---|
| Load CSV… | `load_pressure(path)` (returns the number of frames inside the log) |
| Export CSV… (with the strain and zero-pressure choices) | `export_csv(path, strain_mode="epsilon_1", zero_pressure=False)` |

`clear_pressure()` drops the data. Reads (not recorded): `plot_series(strain_mode, zero_pressure)`
(exactly the plotted and exported rows), `strains()`, `pressure`, `aligned`, `summary()`.
The strain selector and the zero-pressure checkbox are view choices remembered by the window;
they reach the engine as explicit arguments, so a recorded export replays identically anywhere.
