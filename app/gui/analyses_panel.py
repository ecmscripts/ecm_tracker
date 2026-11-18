"""The Analyses card of the side pane: every analysis of the session's workspace, one row each.

A row shows the analysis's quality flag (a green, yellow or red dot set by hand; a faint ring
when it has none), its name (its image folder) and a status line (frames, seeds, tracked and
kept points, or that it has not been opened yet); the active analysis has an accent bar, and a
dot marks unsaved changes. Clicking a row (or Enter) asks to switch to it; clicking its flag
(or the keys 1, 2, 3 and 0) sets the flag. Ctrl- and Shift-clicks select several rows without
switching: flags then apply to every selected row, and F2 (or Rename in the context menu) renames
one row's folder in place or opens the batch rename for several. The window owns every action
and refreshes the panel from ``Session.analyses``; the selection survives refreshes.

Above the list, a search box, a sort menu and a filter popup (flags, progress and saved *name
filters*: words the analysis's name must, or with ``!`` must not, contain) choose which rows are
shown and in what order. That view is remembered in the settings (``"analyses_list"``); it only
changes what the panel shows, never the session's list. Requests carry the analysis's index in
``Session.analyses``, whatever row it is shown in.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core import settings
from app.core.analysis_flags import FLAGS
from app.core.image_sequence import natural_sort_key
from app.gui.icon_loader import load_icon
from app.scripting.workspace import AnalysisInfo

INFO_ROLE = Qt.ItemDataRole.UserRole
LABEL_ROLE = Qt.ItemDataRole.UserRole + 1
INDEX_ROLE = Qt.ItemDataRole.UserRole + 2  # the analysis's index in Session.analyses
SETTINGS_SECTION = "analyses_list"

TEXT = QColor("#2b2f33")
MUTED = QColor("#6b727a")
ACCENT = QColor("#2563eb")
ERROR = QColor("#b42318")
NO_FLAG_RING = QColor("#c3c8ce")
FLAG_COLORS = {"green": QColor("#16a34a"), "yellow": QColor("#e5a50a"), "red": QColor("#dc2626")}
FLAG_TITLES = {"green": "Green: good", "yellow": "Yellow: questionable", "red": "Red: bad",
               None: "No flag"}
FLAG_KEYS = {Qt.Key.Key_1: "green", Qt.Key.Key_2: "yellow", Qt.Key.Key_3: "red", Qt.Key.Key_0: None}
FLAG_SHORTCUTS = {"green": "1", "yellow": "2", "red": "3", None: "0"}
FLAG_COLUMN = 26  # px at a row's left that hold its flag dot (a click there sets the flag)
NO_FLAG = "none"  # the unflagged analyses, in ListView.flags

SORT_TITLES = {"order": "Order opened", "name": "Name", "flag": "Quality flag", "progress": "Progress"}
PROGRESS_TITLES = {"all": "All analyses", "tracked": "Tracked", "untracked": "Not tracked yet",
                   "unsaved": "Unsaved changes"}
ALL_FLAGS: FrozenSet[str] = frozenset(FLAGS + (NO_FLAG,))


def status_text(info: AnalysisInfo) -> str:
    """The second line of a row."""
    if info.error:
        return "Could not open: " + info.error.splitlines()[0]
    parts = []
    if info.recovered:
        parts.append("Recovered")
    if not info.opened:
        parts.append("Not opened" if not parts else "not opened")
    if info.n_frames is not None:
        noun = "frames" if info.opened or info.project_path or info.recovered else "images"
        parts.append(f"{info.n_frames:,} {noun}")
    if info.n_points:
        kept = f", {info.n_active:,} kept" if info.n_active is not None and info.n_active < info.n_points else ""
        parts.append(f"{info.n_points:,} tracked{kept}")
    elif info.n_seeds:
        parts.append(f"{info.n_seeds:,} seeds")
    elif not info.opened and info.project_path and not info.recovered:
        parts.append("project")
    return " · ".join(parts)


def tooltip_text(info: AnalysisInfo) -> str:
    lines = []
    if info.folder:
        lines.append(f"Images: {info.folder}")
    if info.project_path:
        lines.append(f"Project: {info.project_path}")
    elif info.opened or info.recovered:
        lines.append("Not saved as a project yet")
    if info.flag:
        lines.append(f"Quality flag: {FLAG_TITLES[info.flag]}")
    if info.unsaved:
        lines.append("Unsaved changes")
    if info.error:
        lines.append(f"\nCould not open it:\n{info.error}")
    return "\n".join(lines)


def display_labels(infos: List[AnalysisInfo]) -> List[str]:
    """Row titles: the label, with its parent folder's name where labels repeat."""
    counts = {}
    for info in infos:
        counts[info.label] = counts.get(info.label, 0) + 1
    labels = []
    for info in infos:
        if counts[info.label] > 1 and info.folder:
            parent = os.path.basename(os.path.dirname(os.path.normpath(info.folder)))
            labels.append(f"{parent}/{info.label}" if parent else info.label)
        else:
            labels.append(info.label)
    return labels


# ---- the view: which rows are shown, in which order (Qt-free logic) ----------
@dataclass
class NameFilter:
    """A saved name filter: the name must contain ``text`` (``!text``: must not); ``*`` stands
    for any characters, ``?`` for one. Case is ignored."""

    text: str
    enabled: bool = True

    @property
    def excludes(self) -> bool:
        return self.text.startswith("!")

    @property
    def pattern(self) -> str:
        return self.text[1:].strip() if self.excludes else self.text.strip()

    def matches(self, name: str) -> bool:
        regex = ".*".join(".".join(re.escape(piece) for piece in part.split("?"))
                          for part in self.pattern.split("*"))
        return re.search(regex, name, re.IGNORECASE) is not None


@dataclass
class ListView:
    sort: str = "order"  # a SORT_TITLES key
    descending: bool = False
    flags: FrozenSet[str] = ALL_FLAGS  # the flags shown (NO_FLAG: the unflagged analyses)
    progress: str = "all"  # a PROGRESS_TITLES key
    name_filters: List[NameFilter] = field(default_factory=list)
    match_all: bool = False  # the enabled name filters (without "!") must all match, not one

    @property
    def filtering(self) -> bool:
        """True if any filter can hide rows (the search box aside)."""
        return (self.flags != ALL_FLAGS or self.progress != "all"
                or any(f.enabled and f.pattern for f in self.name_filters))

    def to_dict(self) -> dict:
        return {"sort": self.sort, "descending": self.descending,
                "flags": [f for f in FLAGS + (NO_FLAG,) if f in self.flags],
                "progress": self.progress, "match_all": self.match_all,
                "name_filters": [{"text": f.text, "enabled": f.enabled} for f in self.name_filters]}

    @classmethod
    def from_dict(cls, data) -> "ListView":
        """A view from the settings, ignoring whatever is not valid."""
        view = cls()
        if not isinstance(data, dict):
            return view
        if data.get("sort") in SORT_TITLES:
            view.sort = data["sort"]
        view.descending = data.get("descending") is True
        if isinstance(data.get("flags"), list):
            view.flags = frozenset(f for f in data["flags"] if f in ALL_FLAGS)
        if data.get("progress") in PROGRESS_TITLES:
            view.progress = data["progress"]
        view.match_all = data.get("match_all") is True
        for entry in data.get("name_filters") or []:
            if isinstance(entry, dict) and isinstance(entry.get("text"), str) and entry["text"].strip():
                view.name_filters.append(NameFilter(entry["text"].strip(), entry.get("enabled") is not False))
        return view


def row_name(info: AnalysisInfo, label: str) -> str:
    """What name filters and sorting read: the row's title and its project file's name."""
    if info.project_path:
        return f"{label} {os.path.basename(info.project_path)}"
    return label


def passes_name_filters(name: str, filters: List[NameFilter], match_all: bool) -> bool:
    active = [f for f in filters if f.enabled and f.pattern]
    if any(f.matches(name) for f in active if f.excludes):
        return False
    wanted = [f.matches(name) for f in active if not f.excludes]
    if not wanted:
        return True
    return all(wanted) if match_all else any(wanted)


def is_tracked(info: AnalysisInfo) -> bool:
    return bool(info.n_points)


def row_visible(info: AnalysisInfo, label: str, view: ListView, search: str = "") -> bool:
    if (info.flag or NO_FLAG) not in view.flags:
        return False
    if view.progress == "tracked" and not is_tracked(info):
        return False
    if view.progress == "untracked" and is_tracked(info):
        return False
    if view.progress == "unsaved" and not info.unsaved:
        return False
    if not passes_name_filters(row_name(info, label), view.name_filters, view.match_all):
        return False
    needle = search.strip().lower()
    if needle:
        haystack = f"{label} {info.folder or ''} {info.project_path or ''}".lower()
        return needle in haystack
    return True


def progress_rank(info: AnalysisInfo) -> int:
    """0 not opened, 1 opened, 2 seeded, 3 tracked."""
    if info.n_points:
        return 3
    if info.n_seeds:
        return 2
    return 1 if info.opened or info.active else 0


def display_order(infos: List[AnalysisInfo], labels: List[str], view: ListView) -> List[int]:
    """The indices of ``infos`` in the order the view shows them (ties keep the list order;
    unflagged analyses come last in either direction of the flag sort)."""
    order = list(range(len(infos)))
    if view.sort == "name":
        order.sort(key=lambda i: natural_sort_key(labels[i].lower()), reverse=view.descending)
    elif view.sort == "progress":
        order.sort(key=lambda i: progress_rank(infos[i]), reverse=view.descending)
    elif view.sort == "flag":
        flagged = [i for i in order if infos[i].flag in FLAGS]
        flagged.sort(key=lambda i: FLAGS.index(infos[i].flag), reverse=view.descending)
        order = flagged + [i for i in order if infos[i].flag not in FLAGS]
    elif view.descending:
        order.reverse()
    return order


def flag_icon(flag: Optional[str], size: int = 14) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    paint_flag(painter, QRect(0, 0, size, size).adjusted(2, 2, -2, -2), flag)
    painter.end()
    return QIcon(pixmap)


def paint_flag(painter: QPainter, rect: QRect, flag: Optional[str]) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if flag in FLAG_COLORS:
        painter.setPen(FLAG_COLORS[flag].darker(115))
        painter.setBrush(FLAG_COLORS[flag])
    else:
        painter.setPen(NO_FLAG_RING)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(rect)
    painter.restore()


def folder_name(info: AnalysisInfo) -> str:
    """The name a rename of the analysis changes: its image folder's name."""
    return os.path.basename(os.path.normpath(info.folder)) if info.folder else info.label


def _uid(info: AnalysisInfo, index: int):
    """What identifies a row across refreshes: the analysis's uid (its list index without one)."""
    return info.uid if info.uid is not None else ("index", index)


def _item_uid(item: Optional[QListWidgetItem]):
    if item is None or item.data(INFO_ROLE) is None:
        return None
    return _uid(item.data(INFO_ROLE), item.data(INDEX_ROLE))


class _AnalysisDelegate(QStyledItemDelegate):
    """Paints a row; its editor renames the row's folder in place (see AnalysesPanel.start_rename)."""

    ROW_HEIGHT = 44
    FLAG_SIZE = 11

    def __init__(self, parent=None):
        super().__init__(parent)
        self.initial_text: Optional[str] = None  # the next editor's text (else the folder name)
        self.on_rename = None  # called with (info, new name) when an edit is committed

    def sizeHint(self, option, index) -> QSize:
        return QSize(max(0, option.rect.width()), self.ROW_HEIGHT)

    # ---- the in-place rename editor --------------------------------------------------
    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setObjectName("analysisRenameEditor")
        editor.setToolTip("New folder name: Enter renames the folder, Esc cancels")
        return editor

    def setEditorData(self, editor, index) -> None:
        info: AnalysisInfo = index.data(INFO_ROLE)
        text = self.initial_text if self.initial_text is not None else folder_name(info)
        self.initial_text = None
        editor.setText(text)
        editor.selectAll()

    def updateEditorGeometry(self, editor, option, index) -> None:
        rect = option.rect
        height = max(editor.sizeHint().height(), 22)
        editor.setGeometry(QRect(rect.left() + FLAG_COLUMN - 4, rect.top() + 2,
                                 max(40, rect.width() - FLAG_COLUMN - 2), height))

    def setModelData(self, editor, model, index) -> None:
        # The list is never written: the window renames the folder and refreshes the panel.
        info: AnalysisInfo = index.data(INFO_ROLE)
        if info is not None and self.on_rename is not None:
            self.on_rename(info, editor.text())

    @classmethod
    def flag_rect(cls, row_rect: QRect) -> QRect:
        size = cls.FLAG_SIZE
        return QRect(row_rect.left() + 9, row_rect.center().y() - size // 2, size, size)

    def paint(self, painter: QPainter, option, index) -> None:
        info: AnalysisInfo = index.data(INFO_ROLE)
        item_option = QStyleOptionViewItem(option)
        self.initStyleOption(item_option, index)
        item_option.text = ""
        widget = item_option.widget
        style = widget.style() if widget is not None else None
        if style is not None:  # background, hover and selection as the style sheet says
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, item_option, painter, widget)
        if info is None:
            return
        painter.save()
        rect = option.rect
        if info.active:
            painter.fillRect(QRect(rect.left() + 1, rect.top() + 6, 3, rect.height() - 12), ACCENT)
        paint_flag(painter, self.flag_rect(rect), info.flag)
        inner = rect.adjusted(FLAG_COLUMN, 5, -10, -5)
        dot_width = 14 if info.unsaved else 0

        title_font = QFont(option.font)
        title_font.setWeight(QFont.Weight.DemiBold if info.active else QFont.Weight.Normal)
        painter.setFont(title_font)
        metrics = painter.fontMetrics()
        title_rect = QRect(inner.left(), inner.top(), inner.width() - dot_width, metrics.height())
        title = metrics.elidedText(index.data(LABEL_ROLE) or info.label,
                                   Qt.TextElideMode.ElideMiddle, title_rect.width())
        painter.setPen(TEXT if info.opened or info.active else MUTED)
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        if info.unsaved:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ACCENT)
            center_y = title_rect.center().y() + 1
            painter.drawEllipse(inner.right() - 7, center_y - 3, 7, 7)

        status_font = QFont(option.font)  # one step smaller than the title
        if status_font.pixelSize() > 0:
            status_font.setPixelSize(max(9, status_font.pixelSize() - 2))
        elif status_font.pointSizeF() > 0:
            status_font.setPointSizeF(max(6.0, status_font.pointSizeF() - 1.5))
        painter.setFont(status_font)
        status_metrics = painter.fontMetrics()
        status_rect = QRect(inner.left(), inner.bottom() - status_metrics.height() + 1,
                            inner.width(), status_metrics.height())
        painter.setPen(ERROR if info.error else MUTED)
        painter.drawText(status_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         status_metrics.elidedText(status_text(info), Qt.TextElideMode.ElideRight,
                                                   status_rect.width()))
        painter.restore()


class FilterPopup(QFrame):
    """The filter button's popup: flags, progress and the saved name filters. Every edit
    changes the panel's view at once."""

    def __init__(self, panel: "AnalysesPanel"):
        super().__init__(panel, Qt.WindowType.Popup)
        self.setObjectName("analysisFilterPopup")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._panel = panel
        self._updating = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(6)

        layout.addWidget(self._heading("Quality flag"))
        flags = QGridLayout()
        flags.setHorizontalSpacing(12)
        flags.setVerticalSpacing(2)
        self.flag_boxes: Dict[str, QCheckBox] = {}
        for n, flag in enumerate(FLAGS + (NO_FLAG,)):
            box = QCheckBox(FLAG_TITLES[None if flag == NO_FLAG else flag].split(":")[0])
            box.setIcon(flag_icon(None if flag == NO_FLAG else flag))
            box.toggled.connect(self._changed)
            self.flag_boxes[flag] = box
            flags.addWidget(box, n // 2, n % 2)
        layout.addLayout(flags)

        layout.addSpacing(4)
        layout.addWidget(self._heading("Progress"))
        self.progress = QComboBox()
        for key, title in PROGRESS_TITLES.items():
            self.progress.addItem(title, key)
        self.progress.currentIndexChanged.connect(self._changed)
        layout.addWidget(self.progress)

        layout.addSpacing(4)
        layout.addWidget(self._heading("Name filters"))
        hint = QLabel("Show only analyses whose name contains a checked word. "
                      "Start a word with ! to hide names that contain it; * matches anything.")
        hint.setWordWrap(True)
        hint.setObjectName("analysisFilterHint")
        layout.addWidget(hint)
        self.names = QListWidget()
        self.names.setObjectName("nameFilterList")
        self.names.setMaximumHeight(120)
        self.names.itemChanged.connect(self._changed)
        self.names.installEventFilter(self)
        layout.addWidget(self.names)
        add_row = QHBoxLayout()
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText("Add a name filter, e.g. 0deg")
        self.new_name.returnPressed.connect(self._add_name)
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(self._add_name)
        add_row.addWidget(self.new_name, stretch=1)
        add_row.addWidget(self.add_button)
        layout.addLayout(add_row)
        options = QHBoxLayout()
        self.match = QComboBox()
        self.match.addItem("Match any checked word", False)
        self.match.addItem("Match all checked words", True)
        self.match.currentIndexChanged.connect(self._changed)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Remove the selected name filter")
        self.remove_button.clicked.connect(self._remove_name)
        options.addWidget(self.match, stretch=1)
        options.addWidget(self.remove_button)
        layout.addLayout(options)

        layout.addSpacing(4)
        self.reset_button = QPushButton("Show All Analyses")
        self.reset_button.setToolTip("Turn every filter off (the saved name filters are kept)")
        self.reset_button.clicked.connect(self._reset)
        layout.addWidget(self.reset_button)
        self.setMinimumWidth(270)
        self.load()

    @staticmethod
    def _heading(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("analysisFilterHeading")
        return label

    def load(self) -> None:
        """Show the panel's view."""
        view = self._panel.view
        self._updating = True
        try:
            for flag, box in self.flag_boxes.items():
                box.setChecked(flag in view.flags)
            self.progress.setCurrentIndex(list(PROGRESS_TITLES).index(view.progress))
            self.match.setCurrentIndex(1 if view.match_all else 0)
            self.names.clear()
            for name_filter in view.name_filters:
                item = QListWidgetItem(name_filter.text)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
                item.setCheckState(Qt.CheckState.Checked if name_filter.enabled else Qt.CheckState.Unchecked)
                self.names.addItem(item)
            self.remove_button.setEnabled(bool(view.name_filters))
        finally:
            self._updating = False

    def _changed(self, *_args) -> None:
        if self._updating:
            return
        filters = []
        for row in range(self.names.count()):
            item = self.names.item(row)
            text = item.text().strip()
            if text:
                filters.append(NameFilter(text, item.checkState() == Qt.CheckState.Checked))
        view = ListView(
            sort=self._panel.view.sort, descending=self._panel.view.descending,
            flags=frozenset(flag for flag, box in self.flag_boxes.items() if box.isChecked()),
            progress=self.progress.currentData(), name_filters=filters,
            match_all=bool(self.match.currentData()))
        self._panel.set_view(view)
        if len(filters) != self.names.count():  # an emptied entry is dropped
            self.load()
        self.remove_button.setEnabled(bool(filters))

    def _add_name(self) -> None:
        text = self.new_name.text().strip()
        if not text:
            return
        self.new_name.clear()
        existing = [self.names.item(row) for row in range(self.names.count())]
        match = next((item for item in existing if item.text().strip().lower() == text.lower()), None)
        if match is not None:
            match.setCheckState(Qt.CheckState.Checked)  # already saved: just turn it on
            return
        self._updating = True
        item = QListWidgetItem(text)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
        item.setCheckState(Qt.CheckState.Checked)
        self.names.addItem(item)
        self._updating = False
        self._changed()

    def _remove_name(self) -> None:
        row = self.names.currentRow()
        if row < 0 and self.names.count():
            row = self.names.count() - 1
        if row >= 0:
            self.names.takeItem(row)
            self._changed()

    def _reset(self) -> None:
        self._panel.clear_filters()
        self.load()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.names and event.type() == QEvent.Type.KeyPress \
                and event.matches(QKeySequence.StandardKey.Delete) and self.names.state() \
                != QAbstractItemView.State.EditingState:
            self._remove_name()
            return True
        return super().eventFilter(watched, event)


class AnalysesPanel(QWidget):
    """Contents of the side pane's Analyses card. Emits requests with the analysis index (in
    ``Session.analyses``); :meth:`set_analyses` shows the session's list."""

    switchRequested = Signal(int)
    openImagesRequested = Signal(int)  # open a listed folder's images without its project
    saveRequested = Signal(int)
    saveAsRequested = Signal(int)
    closeRequested = Signal(int)
    flagRequested = Signal(int, object)  # index, "green" / "yellow" / "red" / None
    renameRequested = Signal(int, str)  # index, the folder's new name (typed in place)
    batchRenameRequested = Signal(object)  # [index, ...] in the order shown
    viewChanged = Signal()  # the rows shown or their order changed (sort, filters, search)
    openFoldersRequested = Signal()
    saveAllRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._infos: List[AnalysisInfo] = []
        self._labels: List[str] = []
        self._row_keys = None
        self._active_uid = None  # the active analysis the selection last followed
        self._press_modifiers = Qt.KeyboardModifier.NoModifier
        self._popup: Optional[FilterPopup] = None
        self.view = ListView.from_dict(settings.get_section(SETTINGS_SECTION))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.header = QWidget()
        self.header.setObjectName("analysisHeader")
        header = QHBoxLayout(self.header)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        self.filter = QLineEdit()  # the search box
        self.filter.setPlaceholderText("Search analyses")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        header.addWidget(self.filter, stretch=1)
        self.sort_button = QToolButton()
        self.sort_button.setObjectName("listToolButton")
        self.sort_button.setIcon(load_icon("arrow-up-down", size=16))
        self.sort_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.sort_menu = QMenu(self.sort_button)
        self.sort_menu.aboutToShow.connect(self._fill_sort_menu)
        self.sort_button.setMenu(self.sort_menu)
        header.addWidget(self.sort_button)
        self.filter_button = QToolButton()
        self.filter_button.setObjectName("listToolButton")
        self.filter_button.clicked.connect(self.show_filter_popup)
        header.addWidget(self.filter_button)
        layout.addWidget(self.header)

        self.summary = QLabel()
        self.summary.setObjectName("analysisSummary")
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.linkActivated.connect(lambda _link: self.clear_filters())
        layout.addWidget(self.summary)

        self.list = QListWidget()
        self.list.setObjectName("analysisList")
        self.delegate = _AnalysisDelegate(self.list)
        self.delegate.on_rename = self._commit_rename
        self.list.setItemDelegate(self.delegate)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Double-click opens a row; the in-place rename starts with F2 or the context menu.
        self.list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._show_menu)
        self.list.itemClicked.connect(self._on_item_clicked)
        self.list.itemActivated.connect(self._on_item_chosen)
        self.list.installEventFilter(self)
        self.list.viewport().installEventFilter(self)
        layout.addWidget(self.list, stretch=1)

        self.empty = QLabel("No analyses open.\n\nOpen a folder of images, or several\n"
                            "experiment folders at once.")
        self.empty.setObjectName("analysisEmpty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty, stretch=1)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.open_button = QPushButton("Open Folders…")
        self.open_button.setToolTip("Open several experiment folders at once (each one becomes an analysis)")
        self.open_button.clicked.connect(lambda _=False: self.openFoldersRequested.emit())
        self.save_all_button = QPushButton("Save All")
        self.save_all_button.setToolTip("Save every analysis with unsaved changes "
                                        "(new projects are saved next to their images)")
        self.save_all_button.clicked.connect(lambda _=False: self.saveAllRequested.emit())
        buttons.addWidget(self.open_button, stretch=1)
        buttons.addWidget(self.save_all_button, stretch=1)
        layout.addLayout(buttons)
        self._update_buttons()
        self.set_analyses([])

    # ---- contents -------------------------------------------------------
    def set_analyses(self, infos: List[AnalysisInfo]) -> None:
        """Show the session's analyses (cheap; updates rows in place when the rows are the same)."""
        self._infos = list(infos)
        self._labels = display_labels(self._infos)
        self._fill()

    def _fill(self) -> None:
        infos, labels = self._infos, self._labels
        order = display_order(infos, labels, self.view)
        row_keys = [(_uid(infos[index], index), labels[index], infos[index].folder) for index in order]
        selected = {_item_uid(item) for item in self.list.selectedItems()}
        current_uid = _item_uid(self.list.currentItem())
        active_uid = next((_uid(info, i) for i, info in enumerate(infos) if info.active), None)
        self.list.blockSignals(True)
        try:
            rebuilt = row_keys != self._row_keys
            if rebuilt:
                scroll = self.list.verticalScrollBar().value()
                self.list.clear()
                for _ in order:
                    self.list.addItem(QListWidgetItem())
                self.list.verticalScrollBar().setValue(scroll)
                self._row_keys = row_keys
            active_row = None
            for row, index in enumerate(order):
                info, label = infos[index], labels[index]
                item = self.list.item(row)
                item.setText(label)  # what accessibility reads
                item.setData(LABEL_ROLE, label)
                item.setData(INFO_ROLE, info)
                item.setData(INDEX_ROLE, index)
                item.setToolTip(tooltip_text(info))
                flags = item.flags() | Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags if not info.pair else flags & ~Qt.ItemFlag.ItemIsEditable)
                if info.active:
                    active_row = row
            if active_uid != self._active_uid or (rebuilt and not selected):
                # Another analysis became active: the selection follows it.
                if active_row is not None:
                    self.list.setCurrentRow(active_row, QItemSelectionModel.SelectionFlag.ClearAndSelect)
                else:
                    self.list.clearSelection()
            elif rebuilt:  # the same rows in a new order (sorted, renamed, one closed): kept
                selection = self.list.selectionModel()
                for row in range(self.list.count()):
                    item = self.list.item(row)
                    uid = _item_uid(item)
                    if uid == current_uid:
                        self.list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
                    item.setSelected(uid in selected)
                if not selection.hasSelection() and active_row is not None:
                    self.list.setCurrentRow(active_row, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self._active_uid = active_uid
        finally:
            self.list.blockSignals(False)
        self.list.viewport().update()
        self._apply_filter()
        self.header.setVisible(bool(infos))
        self.list.setVisible(bool(infos))
        self.empty.setVisible(not infos)
        self.save_all_button.setEnabled(any(info.unsaved for info in infos))

    def _apply_filter(self) -> None:
        search = self.filter.text()
        shown = 0
        for row in range(self.list.count()):
            item = self.list.item(row)
            visible = row_visible(item.data(INFO_ROLE), item.data(LABEL_ROLE), self.view, search)
            item.setHidden(not visible)
            shown += visible
        total = len(self._infos)
        if total and (shown < total or self.view.filtering):
            text = "No analysis matches the filters" if not shown else f"Showing {shown} of {total}"
            self.summary.setText(f'{text} · <a href="clear">Show all</a>')
            self.summary.show()
        else:
            self.summary.hide()
        self.viewChanged.emit()

    def visible_indices(self) -> List[int]:
        """The analyses' indices (in ``Session.analyses``) in the order shown, filtered rows
        left out."""
        return [self.list.item(row).data(INDEX_ROLE) for row in range(self.list.count())
                if not self.list.item(row).isHidden()]

    # ---- the view -------------------------------------------------------
    def set_view(self, view: ListView) -> None:
        """Sort and filter the rows as ``view`` says, and remember it."""
        self.view = view
        try:
            settings.update_section(SETTINGS_SECTION, view.to_dict())
        except OSError:
            pass  # a preference: not worth an error
        self._update_buttons()
        self._fill()

    def clear_filters(self) -> None:
        """Show every analysis: the search box is cleared, every flag and progress shown and the
        name filters turned off (but kept). The sort order stays."""
        view = self.view
        filters = [NameFilter(f.text, False) for f in view.name_filters]
        self.filter.clear()
        self.set_view(ListView(sort=view.sort, descending=view.descending, name_filters=filters,
                               match_all=view.match_all))
        if self._popup is not None and self._popup.isVisible():
            self._popup.load()

    def _update_buttons(self) -> None:
        view = self.view
        direction = "descending" if view.descending else "ascending"
        self.sort_button.setToolTip(f"Sort: {SORT_TITLES[view.sort]} ({direction})")
        color = ACCENT.name() if view.filtering else None
        self.filter_button.setIcon(load_icon("filter", color, 16) if color else load_icon("filter", size=16))
        self.filter_button.setToolTip("Filter analyses by quality flag, progress and name"
                                      + (" (filters are on)" if view.filtering else ""))

    def _fill_sort_menu(self) -> None:
        menu = self.sort_menu
        menu.clear()
        for key, title in SORT_TITLES.items():
            action = menu.addAction(title, lambda key=key: self._set_sort(key, self.view.descending))
            action.setCheckable(True)
            action.setChecked(self.view.sort == key)
        menu.addSeparator()
        action = menu.addAction("Reverse Order", lambda: self._set_sort(self.view.sort, not self.view.descending))
        action.setCheckable(True)
        action.setChecked(self.view.descending)

    def _set_sort(self, key: str, descending: bool) -> None:
        view = self.view
        self.set_view(ListView(sort=key, descending=descending, flags=view.flags,
                               progress=view.progress, name_filters=list(view.name_filters),
                               match_all=view.match_all))

    def show_filter_popup(self) -> None:
        if self._popup is None:
            self._popup = FilterPopup(self)
        self._popup.load()
        self._popup.adjustSize()
        self._popup.move(self.filter_button.mapToGlobal(QPoint(0, self.filter_button.height() + 2)))
        self._popup.show()
        self._popup.new_name.setFocus()

    def selected_indices(self) -> List[int]:
        """The selected analyses' indices (in ``Session.analyses``) in the order shown; rows
        hidden by the filters are left out."""
        items = (self.list.item(row) for row in range(self.list.count()))
        return [item.data(INDEX_ROLE) for item in items
                if item.isSelected() and not item.isHidden() and self._index(item) is not None]

    # ---- interaction ----------------------------------------------------
    def _index(self, item: Optional[QListWidgetItem]) -> Optional[int]:
        index = None if item is None else item.data(INDEX_ROLE)
        return index if index is not None and 0 <= index < len(self._infos) else None

    def _targets(self, index: int) -> List[int]:
        """The rows an action on row ``index`` applies to: the selection when ``index`` is part
        of it, else ``index`` alone."""
        selected = self.selected_indices()
        return selected if index in selected else [index]

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        # Ctrl / Shift (Cmd / Shift on macOS) clicks only select.
        if self._press_modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
                                    | Qt.KeyboardModifier.MetaModifier):
            return
        self._on_item_chosen(item)

    def _on_item_chosen(self, item: QListWidgetItem) -> None:
        index = self._index(item)
        if index is not None and not self._infos[index].active:
            self.switchRequested.emit(index)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if watched is self.list and kind == QEvent.Type.KeyPress:
            index = self._index(self.list.currentItem())
            if index is not None and self.list.state() != QAbstractItemView.State.EditingState:
                if event.matches(QKeySequence.StandardKey.Delete):
                    self.closeRequested.emit(index)
                    return True
                if event.key() in FLAG_KEYS and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
                    self._request_flags(self._targets(index), FLAG_KEYS[event.key()])
                    return True
        elif watched is self.list.viewport() and kind in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick) \
                and event.button() == Qt.MouseButton.LeftButton:
            self._press_modifiers = event.modifiers()
            position = event.position().toPoint()
            item = self.list.itemAt(position)
            index = self._index(item)
            if index is not None and position.x() - self.list.visualItemRect(item).left() < FLAG_COLUMN:
                if kind == QEvent.Type.MouseButtonPress:  # the flag, not the row: no switch
                    self._show_flag_menu(index, self.list.viewport().mapToGlobal(position))
                return True
        return super().eventFilter(watched, event)

    def _request_flag(self, index: int, flag: Optional[str]) -> None:
        self._request_flags([index], flag)

    def _request_flags(self, indices: List[int], flag: Optional[str]) -> None:
        for index in indices:
            if self._infos[index].flag != flag:
                self.flagRequested.emit(index, flag)

    def _flag_menu(self, index: int, parent) -> QMenu:
        indices = self._targets(index)
        title = "Quality Flag" if len(indices) == 1 else f"Quality Flag ({len(indices)} Analyses)"
        menu = QMenu(title, parent)
        flags = {self._infos[i].flag for i in indices}
        for flag in FLAGS + (None,):
            if flag is None:
                menu.addSeparator()
            action = menu.addAction(flag_icon(flag), f"{FLAG_TITLES[flag]}\t{FLAG_SHORTCUTS[flag]}",
                                    lambda flag=flag: self._request_flags(indices, flag))
            action.setCheckable(True)
            action.setChecked(flags == {flag})
        return menu

    def _show_flag_menu(self, index: int, global_position) -> None:
        self._flag_menu(index, self).exec(global_position)

    # ---- renaming -------------------------------------------------------
    def rename_selected(self) -> None:
        """F2: rename the selected row's folder in place, or open the batch rename for several
        selected rows (with none selected: the active analysis)."""
        indices = self.selected_indices()
        if not indices:
            indices = [i for i, info in enumerate(self._infos) if info.active]
        if len(indices) > 1:
            if any(not self._infos[i].pair for i in indices):
                self.batchRenameRequested.emit(indices)
        elif indices and not self._infos[indices[0]].pair:
            self.start_rename(indices[0])

    def start_rename(self, index: int, text: Optional[str] = None) -> bool:
        """Open the in-place editor on analysis ``index``'s row, with ``text`` (default: the
        folder's name) selected. False when the row is not shown or cannot be renamed."""
        item = next((self.list.item(row) for row in range(self.list.count())
                     if self.list.item(row).data(INDEX_ROLE) == index), None)
        if (item is None or item.isHidden() or not item.flags() & Qt.ItemFlag.ItemIsEditable
                or self.list.state() == QAbstractItemView.State.EditingState):
            return False
        # Selects only it (only a click opens a row).
        self.list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self.list.scrollToItem(item)
        self.delegate.initial_text = text
        self.list.setFocus(Qt.FocusReason.OtherFocusReason)
        self.list.editItem(item)
        return True

    def _commit_rename(self, info: AnalysisInfo, text: str) -> None:
        """The in-place editor was committed (Enter, or the focus moved away)."""
        uid = info.uid
        if text == folder_name(info) or uid is None:
            return

        def request():  # once the editor has closed: the rename rebuilds the rows
            index = next((i for i, other in enumerate(self._infos) if other.uid == uid), None)
            if index is not None:
                self.renameRequested.emit(index, text)

        QTimer.singleShot(0, request)

    def _show_menu(self, position) -> None:
        item = self.list.itemAt(position)
        index = self._index(item)
        if index is None:
            return
        indices = self._targets(index)
        if len(indices) > 1:
            self._show_selection_menu(indices, index, position)
            return
        info = self._infos[index]
        menu = QMenu(self)
        if not info.active:
            menu.addAction("Open", lambda: self.switchRequested.emit(index))
        if not info.opened and info.project_path and info.folder and not info.recovered:
            menu.addAction("Open Images Without the Project", lambda: self.openImagesRequested.emit(index))
        menu.addSeparator()
        flags = self._flag_menu(index, menu)
        flags.setIcon(flag_icon(info.flag))
        menu.addMenu(flags)
        rename = menu.addAction("Rename Folder…\tF2", lambda: self.start_rename(index))
        rename.setEnabled(not info.pair)
        menu.addSeparator()
        can_save = info.active or info.opened or info.recovered
        save = menu.addAction("Save", lambda: self.saveRequested.emit(index))
        save.setEnabled(info.active or info.unsaved)
        menu.addAction("Save As…", lambda: self.saveAsRequested.emit(index)).setEnabled(can_save)
        menu.addSeparator()
        if info.folder:
            menu.addAction("Show Images Folder", lambda: self._show_folder(info.folder))
        menu.addSeparator()
        menu.addAction("Close", lambda: self.closeRequested.emit(index))
        menu.exec(self.list.viewport().mapToGlobal(position))

    def _show_selection_menu(self, indices: List[int], index: int, position) -> None:
        """The context menu of several selected rows."""
        menu = QMenu(self)
        rename = menu.addAction(f"Rename {len(indices)} Folders…\tF2",
                                lambda: self.batchRenameRequested.emit(indices))
        rename.setEnabled(any(not self._infos[i].pair for i in indices))
        flags = self._flag_menu(index, menu)
        shown = {self._infos[i].flag for i in indices}
        flags.setIcon(flag_icon(shown.pop() if len(shown) == 1 else None))
        menu.addMenu(flags)
        menu.exec(self.list.viewport().mapToGlobal(position))

    @staticmethod
    def _show_folder(folder: Optional[str]) -> None:
        if folder and os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
