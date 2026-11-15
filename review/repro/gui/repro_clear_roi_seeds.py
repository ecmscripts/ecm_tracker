"""The ROI group's "Clear" button (tooltip: "Remove the current ROI") also deletes every seed
point, hand-placed ones included, without a question and without undo. Detect Corners / Grid
likewise replace hand-placed seeds silently. Only an existing tracking result is asked about."""
from unittest.mock import patch

from common import APP, close, make_window

from PySide6.QtWidgets import QMessageBox

window, folder = make_window()
s = window.session
s.set_roi_rectangle(60, 50, 240, 180)
s.detect_corners(maxCorners=30)
s.add_seeds([(100.5, 90.25), (150.0, 120.0)])  # two hand-placed seeds
APP.processEvents()
print("tooltip:", repr(window.clear_roi_action.toolTip()), "| seeds before:", s.n_seeds)
with patch.object(QMessageBox, "question") as asked:
    window.clear_roi_action.trigger()
    APP.processEvents()
print("question asked:", asked.called, "| seeds after Clear ROI:", s.n_seeds,
      "| undo possible:", s.can_undo_cleanup)

s.set_roi_rectangle(60, 50, 240, 180)
s.add_seeds([(100.5, 90.25), (150.0, 120.0)])
with patch.object(QMessageBox, "question") as asked:
    window.detect_corners_action.trigger()
    APP.processEvents()
print("Detect Corners after 2 hand seeds: question asked:", asked.called,
      "| hand seed (100.5, 90.25) still there:",
      bool(((s.seeds - [100.5, 90.25]) ** 2).sum(axis=1).min() < 1e-6))
close(window)
