"""The Analyses card of the side pane: every analysis of the session's workspace, one row each.

A row shows the analysis's name (its image folder) and a status line (frames, seeds, tracked
and kept points, or that it has not been opened yet); the active analysis has an accent bar,
and a dot marks unsaved changes. Clicking a row (or Enter) asks to switch to it; the window
owns every action and refreshes the panel from ``Session.analyses``.
"""
import os
from typing import List, Optional

from PySide6.QtCore import QRect, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QVBoxLayout,
    QWidget,
)

from app.scripting.workspace import AnalysisInfo

INFO_ROLE = Qt.ItemDataRole.UserRole
LABEL_ROLE = Qt.ItemDataRole.UserRole + 1
FILTER_MIN_ROWS = 8  # the filter box appears for lists at least this long

TEXT = QColor("#2b2f33")
MUTED = QColor("#6b727a")
ACCENT = QColor("#2563eb")
ERROR = QColor("#b42318")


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


class _AnalysisDelegate(QStyledItemDelegate):
    ROW_HEIGHT = 44

    def sizeHint(self, option, index) -> QSize:
        return QSize(max(0, option.rect.width()), self.ROW_HEIGHT)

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
        inner = rect.adjusted(12, 5, -10, -5)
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


class AnalysesPanel(QWidget):
    """Contents of the side pane's Analyses card. Emits requests with the analysis index;
    :meth:`set_analyses` shows the session's list."""

    switchRequested = Signal(int)
    openImagesRequested = Signal(int)  # open a listed folder's images without its project
    saveRequested = Signal(int)
    saveAsRequested = Signal(int)
    closeRequested = Signal(int)
    openFoldersRequested = Signal()
    saveAllRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._infos: List[AnalysisInfo] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter analyses")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.filter.hide()
        layout.addWidget(self.filter)

        self.list = QListWidget()
        self.list.setObjectName("analysisList")
        self.list.setItemDelegate(_AnalysisDelegate(self.list))
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._show_menu)
        self.list.itemClicked.connect(self._on_item_chosen)
        self.list.itemActivated.connect(self._on_item_chosen)
        self.list.installEventFilter(self)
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
        self.set_analyses([])

    # ---- contents -------------------------------------------------------
    def set_analyses(self, infos: List[AnalysisInfo]) -> None:
        """Show the session's analyses (cheap; updates rows in place when the list is the same)."""
        infos = list(infos)
        labels = display_labels(infos)
        same_rows = (len(infos) == self.list.count() and all(
            self.list.item(i).data(INFO_ROLE).folder == info.folder
            and self.list.item(i).data(LABEL_ROLE) == labels[i] for i, info in enumerate(infos)))
        self._infos = infos
        self.list.blockSignals(True)
        try:
            if not same_rows:
                self.list.clear()
                for _ in infos:
                    self.list.addItem(QListWidgetItem())
            active_row = None
            for row, (info, label) in enumerate(zip(infos, labels)):
                item = self.list.item(row)
                item.setText(label)  # what the filter and accessibility read
                item.setData(LABEL_ROLE, label)
                item.setData(INFO_ROLE, info)
                item.setToolTip(tooltip_text(info))
                if info.active:
                    active_row = row
            if active_row is not None:
                self.list.setCurrentRow(active_row)
            else:
                self.list.clearSelection()
        finally:
            self.list.blockSignals(False)
        self.list.viewport().update()
        self.filter.setVisible(len(infos) >= FILTER_MIN_ROWS or bool(self.filter.text()))
        self._apply_filter()
        self.list.setVisible(bool(infos))
        self.empty.setVisible(not infos)
        self.save_all_button.setEnabled(any(info.unsaved for info in infos))

    def _apply_filter(self) -> None:
        needle = self.filter.text().strip().lower()
        for row, info in enumerate(self._infos):
            item = self.list.item(row)
            haystack = f"{item.text()} {info.folder or ''} {info.project_path or ''}".lower()
            item.setHidden(bool(needle) and needle not in haystack)

    # ---- interaction ----------------------------------------------------
    def _on_item_chosen(self, item: QListWidgetItem) -> None:
        row = self.list.row(item)
        if 0 <= row < len(self._infos) and not self._infos[row].active:
            self.switchRequested.emit(row)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.list and event.type() == event.Type.KeyPress \
                and event.matches(QKeySequence.StandardKey.Delete):
            row = self.list.currentRow()
            if 0 <= row < len(self._infos):
                self.closeRequested.emit(row)
                return True
        return super().eventFilter(watched, event)

    def _show_menu(self, position) -> None:
        item = self.list.itemAt(position)
        if item is None:
            return
        row = self.list.row(item)
        info = self._infos[row]
        menu = QMenu(self)
        if not info.active:
            menu.addAction("Open", lambda: self.switchRequested.emit(row))
        if not info.opened and info.project_path and info.folder and not info.recovered:
            menu.addAction("Open Images Without the Project", lambda: self.openImagesRequested.emit(row))
        menu.addSeparator()
        can_save = info.active or info.opened or info.recovered
        save = menu.addAction("Save", lambda: self.saveRequested.emit(row))
        save.setEnabled(info.active or info.unsaved)
        menu.addAction("Save As…", lambda: self.saveAsRequested.emit(row)).setEnabled(can_save)
        menu.addSeparator()
        if info.folder:
            menu.addAction("Show Images Folder", lambda: self._show_folder(info.folder))
        menu.addSeparator()
        menu.addAction("Close", lambda: self.closeRequested.emit(row))
        menu.exec(self.list.viewport().mapToGlobal(position))

    @staticmethod
    def _show_folder(folder: Optional[str]) -> None:
        if folder and os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
