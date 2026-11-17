"""Colours and the stylesheet of the MTS Uniaxial window (Qt-free constants + one QSS string).

The window sets :data:`WINDOW_QSS` on itself only, so nothing here reaches the rest of the app.
It builds on the app's light theme (``app/gui/theme.py``): same palette and accent, plus the
plugin's own pieces (sidebar, cards, segmented controls, banners, chips, drop zone). Every rule
is scoped by an object name, so plain widgets inside the window keep the app's look.
"""
from __future__ import annotations

import os

# ---- palette (kept in step with app/gui/theme.py) -------------------------------------------
ACCENT = "#2563eb"
ACCENT_DARK = "#1d4ed8"
ACCENT_SOFT = "#e8f0fe"
TEXT = "#1f2328"
TEXT_SOFT = "#4b5563"
MUTED = "#6b727a"
FAINT = "#9aa1aa"
BORDER = "#d6dade"
HAIRLINE = "#e3e7ec"
SURFACE = "#ffffff"
WINDOW = "#f4f5f7"
GRID = "#eef0f3"
SUCCESS = "#16a34a"
WARNING = "#d97706"
DANGER = "#dc2626"

# ---- data colours (plots, overlays) ---------------------------------------------------------
CURVE_DIM = "#c9ced6"      # the whole signal, behind the selected window
CURVE = ACCENT             # the selected window of the signal
FRAMES = "#ef4444"         # image frames on the sensor timeline
REFERENCE = SUCCESS        # the reference frame
LAST = "#7c3aed"           # the last tracked frame
E1 = "#dc2626"             # major principal strain
E2 = "#2563eb"             # minor principal strain
PREDICTION = "#16a34a"     # incompressible prediction
STRESS = "#0f766e"         # nominal stress
TRUE_STRESS = "#b45309"    # Cauchy stress


#: The plugin's own icons (Lucide, MIT — the set the app ships): plugins import only app.plugins.
ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")


def _icon_dir() -> str:
    """The icon folder as a QSS url() path (forward slashes, also on Windows)."""
    return ICON_DIR.replace("\\", "/")


_QSS = """
QWidget#mtsWindow { background: @WINDOW@; }

/* ---- sidebar ------------------------------------------------------------------------- */
QWidget#mtsSidebar { background: @SURFACE@; border-right: 1px solid @HAIRLINE@; }
QWidget#mtsSidebar QLabel { background: transparent; }
QLabel#sidebarTitle { font-size: 16px; font-weight: 700; color: @TEXT@; }
QLabel#sidebarCaption {
    color: @FAINT@; font-size: 10px; font-weight: 700; letter-spacing: 1px;
}
QLabel#sidebarExperiment { color: @MUTED@; font-size: 12px; }

/* ---- page header + footer ----------------------------------------------------------- */
QLabel#pageTitle { font-size: 20px; font-weight: 600; color: @TEXT@; background: transparent; }
QLabel#pageSubtitle { font-size: 13px; color: @MUTED@; background: transparent; }
QFrame#footer { background: @SURFACE@; border-top: 1px solid @HAIRLINE@; }
QFrame#footer QLabel { background: transparent; color: @MUTED@; font-size: 12px; }
QScrollArea#pageScroll { background: @WINDOW@; border: none; }
QScrollArea#pageScroll QScrollBar:vertical {
    background: transparent; width: 12px; margin: 6px 3px 6px 0; border: none;
}
QScrollArea#pageScroll QScrollBar::handle:vertical {
    background: #cdd3da; border-radius: 4px; min-height: 36px;
}
QScrollArea#pageScroll QScrollBar::handle:vertical:hover { background: #b3bbc5; }
QScrollArea#pageScroll QScrollBar::add-line:vertical,
QScrollArea#pageScroll QScrollBar::sub-line:vertical { height: 0; border: none; }
QScrollArea#pageScroll QScrollBar::add-page:vertical,
QScrollArea#pageScroll QScrollBar::sub-page:vertical { background: transparent; }
QWidget#pageBody { background: @WINDOW@; }

/* ---- cards --------------------------------------------------------------------------- */
QFrame#card { background: @SURFACE@; border: 1px solid @HAIRLINE@; border-radius: 10px; }
QFrame#card QLabel, QFrame#card QCheckBox, QWidget#clear { background: transparent; }
QLabel#cardTitle { font-size: 14px; font-weight: 600; color: @TEXT@; }
QLabel#cardHint, QLabel#muted { font-size: 12px; color: @MUTED@; }
QLabel#fieldLabel { color: @TEXT_SOFT@; }
QLabel#readout { font-size: 12px; color: @TEXT_SOFT@; }
QLabel#bigValue { font-size: 22px; font-weight: 600; color: @TEXT@; }
QLabel#midValue { font-size: 17px; font-weight: 600; color: @TEXT@; }
QLabel#bigCaption { font-size: 10px; font-weight: 700; color: @FAINT@; letter-spacing: 1px; }
QLabel#arrow { font-size: 18px; color: @FAINT@; }
QLabel#infoTip {
    color: @MUTED@; font-weight: 700; font-size: 11px;
    border: 1px solid @BORDER@; border-radius: 8px; min-width: 14px; max-width: 14px;
    min-height: 14px; max-height: 14px; qproperty-alignment: AlignCenter;
}
QLabel#infoTip:hover { color: @ACCENT@; border-color: @ACCENT@; }

/* ---- inputs inside the window -------------------------------------------------------- */
QComboBox {
    background: @SURFACE@; border: 1px solid @BORDER@; border-radius: 6px; padding: 3px 8px;
    min-height: 20px;
}
QComboBox:focus { border-color: @ACCENT@; }
QComboBox:disabled { color: #b3b9c0; background: #f7f8fa; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow { image: url(@ICONS@/chevron-down.svg); width: 10px; height: 10px; }
QComboBox QAbstractItemView {
    background: @SURFACE@; border: 1px solid @BORDER@; selection-background-color: @ACCENT_SOFT@;
    selection-color: @TEXT@; outline: none;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: #b3b9c0; background: #f7f8fa; }
QLineEdit[invalid="true"] { border-color: @DANGER@; }

/* ---- buttons ------------------------------------------------------------------------- */
QPushButton { min-height: 20px; }
QPushButton#ghostButton {
    background: transparent; border: 1px solid transparent; color: @ACCENT@; padding: 5px 10px;
}
QPushButton#ghostButton:hover { background: @ACCENT_SOFT@; }
QPushButton#ghostButton:disabled { color: #b3b9c0; background: transparent; }
QPushButton#linkButton {
    background: transparent; border: none; color: @ACCENT@; padding: 2px 0; text-align: left;
}
QPushButton#linkButton:hover { color: @ACCENT_DARK@; text-decoration: underline; }
QPushButton#dangerButton { color: @DANGER@; }
QPushButton#dangerButton:hover { background: #fef2f2; border-color: #fecaca; }
QPushButton#chip {
    background: @SURFACE@; border: 1px solid @BORDER@; border-radius: 12px; padding: 3px 11px;
    font-size: 12px; color: @TEXT_SOFT@; min-height: 16px;
}
QPushButton#chip:hover { background: #f3f5f8; }
QPushButton#chip:checked { background: @ACCENT_SOFT@; border-color: #b9d2ff; color: @ACCENT_DARK@; }

/* ---- segmented control --------------------------------------------------------------- */
QFrame#segmented { background: #eef1f5; border: 1px solid #e1e5ea; border-radius: 8px; }
QFrame#segmented QPushButton#segment {
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    padding: 4px 12px; color: @TEXT_SOFT@; min-height: 18px;
}
QFrame#segmented QPushButton#segment:hover { color: @TEXT@; background: #e4e8ee; }
QFrame#segmented QPushButton#segment:checked {
    background: @SURFACE@; color: @ACCENT_DARK@; border-color: @BORDER@;
}
QFrame#segmented QPushButton#segment:disabled { color: #b3b9c0; background: transparent; }

/* ---- banners, pills, drop zone ------------------------------------------------------- */
QFrame#banner { border-radius: 8px; border: 1px solid #bfdbfe; background: #eff6ff; }
QFrame#banner[kind="warn"] { border-color: #fde68a; background: #fffbeb; }
QFrame#banner[kind="success"] { border-color: #bbf7d0; background: #f0fdf4; }
QFrame#banner[kind="error"] { border-color: #fecaca; background: #fef2f2; }
QFrame#banner QLabel { background: transparent; color: #1e3a8a; }
QFrame#banner[kind="warn"] QLabel { color: #78350f; }
QFrame#banner[kind="success"] QLabel { color: #14532d; }
QFrame#banner[kind="error"] QLabel { color: #7f1d1d; }
QLabel#bannerIcon { font-weight: 700; font-size: 14px; }

QLabel#pill {
    border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600;
    background: #eef1f5; color: @TEXT_SOFT@;
}
QLabel#pill[tone="ok"] { background: #dcfce7; color: #166534; }
QLabel#pill[tone="accent"] { background: @ACCENT_SOFT@; color: @ACCENT_DARK@; }
QLabel#pill[tone="warn"] { background: #fef3c7; color: #92400e; }

QFrame#dropZone {
    border: 2px dashed #c9d3e0; border-radius: 12px; background: #fafbfd;
}
QFrame#dropZone[active="true"] { border-color: @ACCENT@; background: #eff6ff; }
QFrame#dropZone QLabel { background: transparent; }
QLabel#dropTitle { font-size: 15px; font-weight: 600; color: @TEXT@; }

QFrame#folderRow { background: #f8f9fb; border: 1px solid @HAIRLINE@; border-radius: 8px; }
QFrame#folderRow QLabel { background: transparent; }
QLabel#folderName { font-size: 14px; font-weight: 600; color: @TEXT@; }
QLabel#folderGlyph { font-size: 20px; color: @ACCENT@; }

QFrame#statTile { background: #f8f9fb; border: 1px solid @HAIRLINE@; border-radius: 8px; }
QFrame#statTile QLabel { background: transparent; }
QFrame#divider { background: @HAIRLINE@; max-height: 1px; min-height: 1px; border: none; }
"""


def window_qss() -> str:
    """The window's stylesheet with the palette and icon folder filled in."""
    qss = _QSS
    for name, value in (("ACCENT_SOFT", ACCENT_SOFT), ("ACCENT_DARK", ACCENT_DARK),
                        ("ACCENT", ACCENT), ("TEXT_SOFT", TEXT_SOFT), ("TEXT", TEXT),
                        ("MUTED", MUTED), ("FAINT", FAINT), ("BORDER", BORDER),
                        ("HAIRLINE", HAIRLINE), ("SURFACE", SURFACE), ("WINDOW", WINDOW),
                        ("DANGER", DANGER)):
        qss = qss.replace(f"@{name}@", value)
    return qss.replace("@ICONS@", _icon_dir())

