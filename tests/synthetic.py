"""Generate a synthetic image sequence with known per-frame translation.

A feature visible at frame position (px, py) in frame 0 appears at (px + dx, py + dy) in
frame 1, etc. This gives a ground-truth motion to validate tracking against. The generator is
part of the plugin SDK's test helpers (:mod:`app.plugins.testing`), re-exported here.
"""
from app.plugins.testing import make_sequence

__all__ = ["make_sequence"]


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tracker_synth"
    p = make_sequence(out)
    print(f"wrote {len(p)} frames to {out}")
