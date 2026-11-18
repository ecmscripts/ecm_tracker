"""The batch rename of analysis folders: a rule (find and replace, prefix and suffix, case,
``{n}`` numbering) applied to several folder names, with a live preview that checks every new
name before anything is renamed.

The dialog only collects the names; the window renames them with
``Session.rename_analyses``. The rule's options (not its texts) are remembered in the settings
(``"batch_rename"``).
"""
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from app.core import settings
from app.core.renaming import CASES, NUMBER_TOKEN, RenameRule

SETTINGS_SECTION = "batch_rename"
MUTED = QColor("#8a9098")
ERROR = QColor("#b42318")
CHANGED = QColor("#1d4ed8")


@dataclass(frozen=True)
class RenameItem:
    """One analysis offered for renaming."""

    ref: object  # how the session names it (a path, else its index)
    name: str  # its folder's current name
    folder: Optional[str]  # the folder (shown as a tooltip)
    problem: Optional[str] = None  # why it can never be renamed here (e.g. an image pair)


class RenameFoldersDialog(QDialog):
    """Choose new names for several analysis folders.

    ``check(pairs)`` returns the problem of each ``(ref, new name)`` (None: fine), as
    ``Session.check_rename`` does. After ``exec()`` accepted, :meth:`renames` holds the folders
    to rename and :attr:`rename_projects` whether their project files follow."""

    def __init__(self, items: Sequence[RenameItem], check: Callable[[List[Tuple[object, str]]], List[Optional[str]]],
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rename Folders")
        self._items = list(items)
        self._check = check
        self._new_names: List[str] = [item.name for item in self._items]
        self._problems: List[Optional[str]] = [item.problem for item in self._items]
        self._updating = False
        options = settings.get_section(SETTINGS_SECTION) or {}

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        intro = QLabel(f"Rename the image folders of {len(self._items)} analyses on disk. Every open "
                       "analysis and its project file follow the folders; nothing is lost.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        find_box = QGroupBox("Find and replace")
        find_form = QFormLayout(find_box)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Text to find in each name")
        self.replace = QLineEdit()
        self.replace.setPlaceholderText("Replace it with (empty: remove it)")
        find_form.addRow("Find:", self.find)
        find_form.addRow("Replace with:", self.replace)
        flags = QHBoxLayout()
        self.match_case = QCheckBox("Match case")
        self.match_case.setChecked(options.get("match_case") is True)
        self.regex = QCheckBox("Regular expression")
        self.regex.setToolTip("Find a regular expression; the replacement may use groups as \\1 or \\g<name>")
        self.regex.setChecked(options.get("regex") is True)
        flags.addWidget(self.match_case)
        flags.addWidget(self.regex)
        flags.addStretch(1)
        find_form.addRow("", flags)
        layout.addWidget(find_box)

        add_box = QGroupBox("Add and change")
        add_form = QFormLayout(add_box)
        affixes = QHBoxLayout()
        self.prefix = QLineEdit()
        self.prefix.setPlaceholderText("Before the name")
        self.suffix = QLineEdit()
        self.suffix.setPlaceholderText("After the name")
        affixes.addWidget(self.prefix, stretch=1)
        affixes.addWidget(QLabel("Suffix:"))
        affixes.addWidget(self.suffix, stretch=1)
        add_form.addRow("Prefix:", affixes)
        self.case = QComboBox()
        for key, title in CASES.items():
            self.case.addItem(title, key)
        case = options.get("case")
        self.case.setCurrentIndex(list(CASES).index(case) if case in CASES else 0)
        add_form.addRow("Case:", self.case)
        numbers = QHBoxLayout()
        self.start = QSpinBox()
        self.start.setRange(0, 999999)
        self.start.setValue(1)
        self.digits = QSpinBox()
        self.digits.setRange(1, 6)
        self.digits.setValue(2)
        numbers.addWidget(QLabel("start at"))
        numbers.addWidget(self.start)
        numbers.addWidget(QLabel("with at least"))
        numbers.addWidget(self.digits)
        numbers.addWidget(QLabel("digits"))
        numbers.addStretch(1)
        add_form.addRow("Numbering:", numbers)
        hint = QLabel(f"Type {NUMBER_TOKEN} in Replace with, Prefix or Suffix to number the "
                      "folders in the order listed below.")
        hint.setObjectName("renameHint")
        hint.setWordWrap(True)
        add_form.addRow("", hint)
        layout.addWidget(add_box)

        self.rule_error = QLabel()
        self.rule_error.setObjectName("renameError")
        self.rule_error.setWordWrap(True)
        self.rule_error.hide()
        layout.addWidget(self.rule_error)

        self.preview = QTreeWidget()
        self.preview.setObjectName("renamePreview")
        self.preview.setColumnCount(3)
        self.preview.setHeaderLabels(["Folder", "New name", ""])
        self.preview.setRootIsDecorated(False)
        self.preview.setUniformRowHeights(True)
        self.preview.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        header = self.preview.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        for item in self._items:
            row = QTreeWidgetItem([item.name, item.name, ""])
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(0, Qt.CheckState.Unchecked if item.problem else Qt.CheckState.Checked)
            if item.problem:
                row.setDisabled(True)
            row.setToolTip(0, item.folder or item.name)
            self.preview.addTopLevelItem(row)
        self.preview.itemChanged.connect(self._on_row_changed)
        layout.addWidget(self.preview, stretch=1)

        self.rename_projects = options.get("rename_projects") is not False
        self.projects_box = QCheckBox("Also rename the project files named after their folder")
        self.projects_box.setToolTip("e.g. exp_1/exp_1.ecmproj becomes new_name/new_name.ecmproj; "
                                     "other project files keep their names")
        self.projects_box.setChecked(self.rename_projects)
        layout.addWidget(self.projects_box)

        bottom = QHBoxLayout()
        self.summary = QLabel()
        self.summary.setObjectName("renameSummary")
        self.summary.setWordWrap(True)
        bottom.addWidget(self.summary, stretch=1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        self.rename_button = QPushButton("Rename")
        self.rename_button.setObjectName("primaryButton")
        self.rename_button.setDefault(True)  # Enter renames what the preview shows
        self.rename_button.clicked.connect(self.accept)
        bottom.addWidget(self.cancel_button)
        bottom.addWidget(self.rename_button)
        layout.addLayout(bottom)

        for edit in (self.find, self.replace, self.prefix, self.suffix):
            edit.textChanged.connect(self._update)
        for box in (self.match_case, self.regex):
            box.toggled.connect(self._update)
        self.case.currentIndexChanged.connect(self._update)
        self.start.valueChanged.connect(self._update)
        self.digits.valueChanged.connect(self._update)
        self.resize(640, 640)
        self._update()
        self.preview.resizeColumnToContents(0)
        self.preview.setColumnWidth(0, min(260, max(140, self.preview.columnWidth(0) + 24)))
        self.preview.setColumnWidth(1, 220)
        self.find.setFocus()

    # ---- the rule and its preview --------------------------------------------------
    def rule(self) -> RenameRule:
        return RenameRule(find=self.find.text(), replace=self.replace.text(),
                          match_case=self.match_case.isChecked(), regex=self.regex.isChecked(),
                          prefix=self.prefix.text(), suffix=self.suffix.text(),
                          case=self.case.currentData(), start=self.start.value(),
                          digits=self.digits.value())

    def _row(self, i: int) -> QTreeWidgetItem:
        return self.preview.topLevelItem(i)

    def _included(self, i: int) -> bool:
        return self._items[i].problem is None and self._row(i).checkState(0) == Qt.CheckState.Checked

    def _on_row_changed(self, _item, column: int) -> None:
        if column == 0 and not self._updating:
            self._update()

    def _update(self) -> None:
        rule = self.rule()
        numbering = rule.uses_numbers
        self.start.setEnabled(numbering)
        self.digits.setEnabled(numbering)
        included = [i for i in range(len(self._items)) if self._included(i)]
        new_names = [item.name for item in self._items]
        error = None
        try:
            for i, name in zip(included, rule.apply_all([self._items[i].name for i in included])):
                new_names[i] = name
        except ValueError as exc:
            error = str(exc)
        self.rule_error.setText(error or "")
        self.rule_error.setVisible(error is not None)
        self._new_names = new_names
        # Rows left out keep their names, and so are checked as unchanged.
        problems = list(self._check([(item.ref, new_names[i]) for i, item in enumerate(self._items)
                                     if item.problem is None]))
        self._problems = [item.problem if item.problem else problems.pop(0) for item in self._items]
        self._show_preview(error is not None)

    def _show_preview(self, rule_failed: bool) -> None:
        self._updating = True
        try:
            for i, item in enumerate(self._items):
                row = self._row(i)
                new, problem = self._new_names[i], self._problems[i]
                changed = new != item.name
                row.setText(1, new if not rule_failed else item.name)
                font = QFont(row.font(1))
                font.setWeight(QFont.Weight.DemiBold if changed and not problem else QFont.Weight.Normal)
                row.setFont(1, font)
                if problem:
                    row.setText(2, problem)
                    row.setForeground(1, QBrush(ERROR))
                    row.setForeground(2, QBrush(ERROR))
                    row.setToolTip(1, problem)
                    row.setToolTip(2, problem)
                else:
                    row.setText(2, "" if changed or not self._included(i) else "unchanged")
                    row.setForeground(1, QBrush(CHANGED if changed else MUTED))
                    row.setForeground(2, QBrush(MUTED))
                    row.setToolTip(1, new)
                    row.setToolTip(2, "")
        finally:
            self._updating = False
        included = [i for i in range(len(self._items)) if self._included(i)]
        blocked = [i for i in included if self._problems[i]]
        count = len(self.renames())
        noun = "folder" if count == 1 else "folders"
        self.rename_button.setText(f"Rename {count} {noun.title()}" if count else "Rename")
        self.rename_button.setEnabled(bool(count) and not blocked and not rule_failed)
        if rule_failed:
            text = "Fix the rule to see the new names."
        elif blocked:
            text = (f"{len(blocked)} new {'name has a problem' if len(blocked) == 1 else 'names have problems'}: "
                    "change the rule, or uncheck those folders.")
        elif count:
            text = f"{count} of {len(self._items)} {'folder' if len(self._items) == 1 else 'folders'} will be renamed."
        else:
            text = "Find and replace text, or add some, to see the new names."
        self.summary.setText(text)
        self.summary.setProperty("problem", bool(blocked or rule_failed))
        self.summary.style().unpolish(self.summary)
        self.summary.style().polish(self.summary)

    # ---- the result ----------------------------------------------------------------
    def renames(self) -> List[Tuple[object, str]]:
        """``[(ref, new name), ...]`` of the checked folders whose name changes."""
        return [(item.ref, self._new_names[i]) for i, item in enumerate(self._items)
                if self._included(i) and self._new_names[i] != item.name]

    def accept(self) -> None:
        if not self.rename_button.isEnabled():
            return
        self.rename_projects = self.projects_box.isChecked()
        try:
            settings.update_section(SETTINGS_SECTION, {
                "match_case": self.match_case.isChecked(), "regex": self.regex.isChecked(),
                "case": self.case.currentData(), "rename_projects": self.rename_projects})
        except OSError:
            pass  # preferences: not worth an error
        super().accept()

