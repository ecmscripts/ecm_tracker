"""Opening a parameter dialog and pressing OK without editing anything silently changes
parameters that a script, macro or project set with more precision than the widget shows."""
from unittest.mock import patch

from common import APP, close, make_window

from PySide6.QtWidgets import QDialog

from app.gui.dialogs import CornerDetectionDialog, TrackerDialog

window, folder = make_window()
s = window.session
s.set_corner_params(minDistance=7.125, qualityLevel=0.00015)  # e.g. from a lab-protocol script
s.set_tracking_method("lk", epsilon=0.00015)
s.set_tracking_method("dic", update_zncc=0.9125)
s.set_tracking_method("lk")
print("before:", {k: s.corner_params[k] for k in ("minDistance", "qualityLevel")},
      "lk epsilon", s.state.tracking_params_for("lk")["epsilon"],
      "dic update_zncc", s.state.tracking_params_for("dic")["update_zncc"])
saved_rev = s.state.settings_revision

with patch.object(CornerDetectionDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
        patch.object(TrackerDialog, "exec", return_value=QDialog.DialogCode.Accepted):
    window._open_corner_dialog()  # the user only looks, then presses OK
    window._open_tracker_dialog()

print("after OK :", {k: s.corner_params[k] for k in ("minDistance", "qualityLevel")},
      "lk epsilon", s.state.tracking_params_for("lk")["epsilon"],
      "| settings revision", saved_rev, "->", s.state.settings_revision)
close(window)
