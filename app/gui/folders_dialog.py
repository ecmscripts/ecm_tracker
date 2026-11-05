"""Choose experiment folders to open at once: the image folders found in and below a folder."""
import os
from typing import Iterable, List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from app.core import project_io
from app.core.folder_scan import ImageFolder

FILTER_MIN_ROWS = 10
PATH_ROLE = Qt.ItemDataRole.UserRole


def project_text(folder: ImageFolder) -> str:
    """The Project column: the project kept in the folder and what it holds."""
    if folder.project is None:
        return "—"
    name = os.path.basename(folder.project)
    try:
        summary = project_io.manifest_summary(project_io.read_manifest(folder.project))
    except ValueError:
        return f"{name} (unreadable)"
    if summary.get("points"):
        return f"{name} · {summary['points']:,} tracked"
    if summary.get("seeds"):
        return f"{name} · {summary['seeds']:,} seeds"
    return name


class OpenFoldersDialog(QDialog):
    """A checklist of image folders; :meth:`selected` lists the checked ones. Folders that are
    already open are shown but cannot be checked."""

    def __init__(self, root: str, folders: List[ImageFolder], open_folders: Iterable[str] = (),
                 truncated: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Open Folders")
        self.resize(640, 480)
        already = {os.path.normcase(os.path.abspath(p)) for p in open_folders}
        layout = QVBoxLayout(self)

        heading = QLabel(f"{len(folders)} folder{'s' if len(folders) != 1 else ''} with images in "
                         f"<b>{root}</b>. Each one you open becomes an analysis; a folder that "
                         "keeps a project opens with its tracking and settings.")
        heading.setWordWrap(True)
        heading.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(heading)
        if truncated:
            note = QLabel("The search stopped early (too many folders). Choose a folder further "
                          "down to see the rest.")
            note.setWordWrap(True)
            note.setObjectName("pluginHint")
            layout.addWidget(note)

        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter folders")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.filter.setVisible(len(folders) >= FILTER_MIN_ROWS)
        layout.addWidget(self.filter)

        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.setHeaderLabels(["Folder", "Images", "Project"])
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        for folder in folders:
            relative = os.path.relpath(folder.path, root)
            name = os.path.basename(os.path.normpath(root)) or root if relative == "." else relative
            item = QTreeWidgetItem([name, f"{folder.n_images:,}", project_text(folder)])
            item.setData(0, PATH_ROLE, folder.path)
            item.setToolTip(0, folder.path)
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if folder.project:
                item.setToolTip(2, folder.project)
            if os.path.normcase(folder.path) in already:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(0, Qt.CheckState.Unchecked)
                item.setText(2, "Already open")
            else:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, Qt.CheckState.Checked)
            self.tree.addTopLevelItem(item)
        self.tree.itemChanged.connect(lambda *_: self._update_open_button())
        self.tree.itemClicked.connect(self._toggle_row)
        layout.addWidget(self.tree, stretch=1)

        buttons = QHBoxLayout()
        all_button = QPushButton("Select All")
        all_button.setAutoDefault(False)
        all_button.clicked.connect(lambda _=False: self._check_all(True))
        none_button = QPushButton("Select None")
        none_button.setAutoDefault(False)
        none_button.clicked.connect(lambda _=False: self._check_all(False))
        buttons.addWidget(all_button)
        buttons.addWidget(none_button)
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        self.open_button = QPushButton()
        self.open_button.setObjectName("primaryButton")
        self.open_button.setAutoDefault(False)
        self.open_button.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.open_button)
        layout.addLayout(buttons)
        self._update_open_button()

    def _items(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    @staticmethod
    def _checkable(item) -> bool:
        return bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def _toggle_row(self, item, column) -> None:
        """A click anywhere on a row (not just its box) toggles it."""
        if column != 0 and self._checkable(item):
            checked = item.checkState(0) == Qt.CheckState.Checked
            item.setCheckState(0, Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for item in self._items():
            if self._checkable(item) and not item.isHidden():
                item.setCheckState(0, state)

    def _apply_filter(self) -> None:
        needle = self.filter.text().strip().lower()
        for item in self._items():
            item.setHidden(bool(needle) and needle not in item.data(0, PATH_ROLE).lower())
        self._update_open_button()

    def _update_open_button(self) -> None:
        count = len(self.selected())
        self.open_button.setText(f"Open {count} Folder{'s' if count != 1 else ''}" if count else "Open")
        self.open_button.setEnabled(count > 0)

    def selected(self) -> List[str]:
        """The checked folders the filter shows, in list order."""
        return [item.data(0, PATH_ROLE) for item in self._items()
                if self._checkable(item) and not item.isHidden()
                and item.checkState(0) == Qt.CheckState.Checked]
