"""Closing test windows that hold unsaved work.

A ``MainWindow`` with unsaved seed points or tracking asks Save / Discard / Cancel when it
closes, and a modal question would block a headless run. Tests close such windows with
:func:`close_discarding`, which answers "Discard".
"""
from unittest.mock import patch

from PySide6.QtWidgets import QMessageBox


def close_discarding(window) -> None:
    """Close ``window``, discarding unsaved work if it asks."""
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
        window.close()
