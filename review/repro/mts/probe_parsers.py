"""Probe parser edge cases on synthetic files."""
import common  # noqa: F401
import os
import tempfile

import numpy as np

from plugins.mts_uniaxial import parsers

d = tempfile.mkdtemp(prefix="mts_parse_")
HDR = ("MTS793|MPT|ENU|1|2|.|/|:|1|0|0|A\n\n"
       "Data Acquisition\t\t\t\t\t\tTime:\t10.0\tSec\t3/29/2016 1:54:32 PM\n")


def write(name, header_names, units, cols):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(HDR)
        f.write("\t".join(header_names) + "\n")
        if units is not None:
            f.write("\t".join(units) + "\n")
        for row in zip(*cols):
            f.write("\t".join(f"{v:.6g}" for v in row) + "\n")
    return p


t = np.linspace(0, 1, 5)
# 1) Two displacement channels per clamp (measured + command/setpoint): the last one wins, silently.
p = write("dup.dat",
          ["Time", "Achse-2 Weg", "Achse-2 Weg Sollwert", "Achse-2 Kraft Filter",
           "Achse-4 Weg", "Achse-4 Weg Sollwert", "Achse-4 Kraft Filter"],
          ["Sec", "mm", "mm", "N", "mm", "mm", "N"],
          [t, np.full(5, 1.0), np.full(5, 99.0), np.full(5, 2.0),
           np.full(5, 3.0), np.full(5, 77.0), np.full(5, 4.0)])
s = parsers.parse_sensor(p)
print("1) dup columns: disp_a =", s.disp_a[0], "(measured 1.0, setpoint 99.0) disp_b =", s.disp_b[0],
      "| warnings:", s.warnings)

# 2) Blank line between the header and the units row: units become data (skipped) and are
#    assumed s/mm/N; the real units (ms, kN) are silently not applied.
p = os.path.join(d, "blank_units.dat")
with open(p, "w") as f:
    f.write(HDR)
    f.write("Time\tAchse-2 Weg\tAchse-2 Kraft\tAchse-4 Weg\tAchse-4 Kraft\n\n")
    f.write("ms\tmm\tkN\tmm\tkN\n")
    for i in range(5):
        f.write(f"{i * 10}\t{i * .1}\t{i * .5}\t{i * .1}\t{i * .5}\n")
s = parsers.parse_sensor(p)
print("2) blank line before units: time_s =", s.time_s.tolist(), "force_a =", s.force_a.tolist(),
      "| n_skipped =", s.n_skipped, "| warnings:", s.warnings)

# 3) Image log whose header is not recognised ('Datei' / 'Filename') and has only one header row:
#    the positional fallback skips the first 3 rows outright, dropping two real frames silently.
lp = os.path.join(d, "VDCCam.log")
with open(lp, "w") as f:
    f.write("Filename\tTime [ms]\n")
    for i in range(6):
        f.write(f"img_{i}.bmp\t{i * 100}\n")
log = parsers.parse_image_log(lp)
print("3) one-row unrecognised log header: filenames =", log.filenames, "| skipped_rows =", log.skipped_rows)

# 4) 'MN' (meganewton) lower-cased to 'mn' -> millinewton
p = write("mn.dat", ["Time", "Achse-2 Weg", "Achse-2 Kraft", "Achse-4 Weg", "Achse-4 Kraft"],
          ["s", "mm", "MN", "mm", "MN"], [t, t, np.ones(5), t, np.ones(5)])
print("4) 1 MN parsed as", parsers.parse_sensor(p).force_a[0], "N")

# 5) A log with an exposure column in ms before 'Time [ms]': the first '*ms*' column is taken as
#    the timestamp; constant timestamps pass the monotonic check -> every frame at t = 12 ms.
lp = os.path.join(d, "VDCCam_exposure.log")
with open(lp, "w") as f:
    f.write("Start\t2016-03-29\t14:02:51\t203\n\tAbsolute\t\tSequence\n")
    f.write("File\tDate\tTime\tExposure [ms]\tTime [hh:mm:ss]\tTime [ms]\n")
    for i in range(6):
        f.write(f"img_{i}.bmp\t2016-03-29\t14:02:51\t12\t00:00:00\t{15 + i * 500}\n")
log = parsers.parse_image_log(lp)
print("5) exposure column before 'Time [ms]': time_ms =", log.time_ms.tolist())
