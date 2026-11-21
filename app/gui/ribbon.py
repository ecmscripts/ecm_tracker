"""The main window's ribbon: captioned groups of tool buttons that adapt to the window width.

The ribbon degrades in steps, so every tool stays reachable at any width:

1. Wide: every button shows its icon with the label under it.
2. Narrower: every button shows only its icon (the group captions and the tooltips still name
   them), which roughly halves the width.
3. Narrower still: the groups that do not fit move, from the right, into the menu of a "More"
   button (») at the end, one section per group.

``QToolBar`` has its own overflow, but it drops whole groups behind a 12 px button that the
theme's padding leaves without a glyph, so the ribbon is a single widget that does its own
fitting: it asks the toolbar for no more than the More button, and expands to the full width.

Every button proxies a ``QAction`` (``setDefaultAction``) and the More menu lists the same
actions, so enabled and checked states follow the actions everywhere.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from app.gui.icon_loader import load_icon

_FULL = Qt.ToolButtonStyle.ToolButtonTextUnderIcon
_COMPACT = Qt.ToolButtonStyle.ToolButtonIconOnly
_SEPARATOR_WIDTH = 21  # a 1 px rule with 10 px either side (QSS margin)


class RibbonGroup(QWidget):
    """A captioned row of QToolButtons hosting the given actions.

    ``primary`` marks one action's button as the accent button (objectName for QSS). ``menus``
    maps an action to a QMenu, turning that button into an instant-popup dropdown.
    """

    MARGIN = 4
    SPACING = 2

    def __init__(self, title: str, actions, primary=None, menus=None, parent=None):
        super().__init__(parent)
        # A QWidget subclass paints its QSS background only with this (the theme's group look).
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.title = title
        self.tool_actions = list(actions)
        self.primary = primary
        self.menus = dict(menus or {})
        self.buttons: list[QToolButton] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(self.MARGIN, 2, self.MARGIN, 2)
        outer.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(self.SPACING)
        for action in self.tool_actions:
            button = QToolButton()
            button.setDefaultAction(action)
            button.setToolButtonStyle(_FULL)
            button.setAutoRaise(True)
            if action is primary:
                button.setObjectName("primaryAction")
            if action in self.menus:
                button.setMenu(self.menus[action])
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                button.setObjectName("menuButton")
            row.addWidget(button)
            self.buttons.append(button)
        outer.addLayout(row)

        self.caption = QLabel(title)
        self.caption.setObjectName("toolGroupCaption")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        outer.addWidget(self.caption)

    def set_compact(self, compact: bool) -> None:
        style = _COMPACT if compact else _FULL
        for button in self.buttons:
            if button.toolButtonStyle() != style:
                button.setToolButtonStyle(style)

    def is_compact(self) -> bool:
        return bool(self.buttons) and self.buttons[0].toolButtonStyle() == _COMPACT

    def natural_width(self) -> int:
        """The width the group needs in its current style (computed from the buttons, so it
        never depends on a layout's cached size)."""
        buttons = sum(button.sizeHint().width() for button in self.buttons)
        buttons += self.SPACING * max(0, len(self.buttons) - 1)
        return max(buttons, self.caption.sizeHint().width()) + 2 * self.MARGIN


class RibbonBar(QWidget):
    """Groups separated by thin rules, plus the More button that collects what does not fit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ribbon")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.groups: list[RibbonGroup] = []
        self._separators: list[QFrame] = []  # _separators[i] follows groups[i]
        self._menu_icons: dict = {}
        self._widths: Optional[dict] = None  # {compact: [group widths]}, measured lazily
        self._shown = 0
        self._menu_entries: list = []  # headers, proxies and submenus the More menu owns

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self.more_menu = QMenu(self)
        self.more_menu.aboutToShow.connect(self._fill_more_menu)
        self.more_action = QAction(load_icon("chevrons-right"), "More", self)
        self.more_action.setMenu(self.more_menu)
        self._more_separator = self._separator()
        self.more_group = RibbonGroup("MORE", [self.more_action], menus={self.more_action: self.more_menu})
        self.more_group.set_compact(True)
        self._layout.addWidget(self._more_separator)
        self._layout.addWidget(self.more_group)
        self._layout.addStretch(1)
        self._more_separator.hide()
        self.more_group.hide()

    # ---- building ---------------------------------------------------------
    def add_group(self, title: str, actions, primary=None, menus=None, menu_icons=None) -> RibbonGroup:
        """Append a group. ``menu_icons`` maps an action to the icon its More-menu entry shows
        instead of its own (the accent button's white glyph is invisible on a white menu)."""
        group = RibbonGroup(title, actions, primary=primary, menus=menus)
        index = self._layout.indexOf(self._more_separator)
        if self.groups:
            separator = self._separator()
            self._layout.insertWidget(index, separator)
            self._separators.append(separator)
            index += 1
        self._layout.insertWidget(index, group)
        self.groups.append(group)
        self._menu_icons.update(menu_icons or {})
        self._widths = None
        self._shown = len(self.groups)
        self._fit()
        return group

    @staticmethod
    def _separator() -> QFrame:
        separator = QFrame()
        separator.setObjectName("ribbonSeparator")
        separator.setFixedWidth(_SEPARATOR_WIDTH)
        return separator

    # ---- fitting ----------------------------------------------------------
    def _measure(self) -> dict:
        if self._widths is None:
            compact = self.is_compact()
            widths = {}
            for mode in (False, True):
                for group in self.groups:
                    group.set_compact(mode)
                widths[mode] = [group.natural_width() for group in self.groups]
            for group in self.groups:
                group.set_compact(compact)
            self._widths = widths
        return self._widths

    def _more_width(self) -> int:
        return _SEPARATOR_WIDTH + self.more_group.natural_width()

    @staticmethod
    def _total(widths, count: int) -> int:
        return sum(widths[:count]) + _SEPARATOR_WIDTH * max(0, count - 1)

    def layout_for(self, width: int) -> tuple[bool, int]:
        """(compact, number of groups shown) for an available ``width``."""
        widths = self._measure()
        count = len(self.groups)
        if self._total(widths[False], count) <= width:
            return False, count
        if self._total(widths[True], count) <= width:
            return True, count
        shown = count
        while shown > 0 and self._total(widths[True], shown) + self._more_width() > width:
            shown -= 1
        return True, shown

    def _fit(self) -> None:
        if not self.groups:
            return
        compact, shown = self.layout_for(self.width())
        changed = compact != self.is_compact() or shown != self._shown
        for index, group in enumerate(self.groups):
            group.set_compact(compact)
            group.setVisible(index < shown)
        for index, separator in enumerate(self._separators):
            separator.setVisible(index + 1 < shown)
        overflow = shown < len(self.groups)
        self._more_separator.setVisible(overflow and shown > 0)
        self.more_group.setVisible(overflow)
        if overflow:
            hidden = ", ".join(group.title.title() for group in self.groups[shown:])
            self.more_action.setToolTip(f"More tools: {hidden}")
        self._shown = shown
        if changed:
            self.updateGeometry()  # the height changes with the button style

    def hidden_groups(self) -> list[RibbonGroup]:
        return self.groups[self._shown:]

    def is_compact(self) -> bool:
        return bool(self.groups) and self.groups[0].is_compact()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (event.Type.FontChange, event.Type.StyleChange):
            self._widths = None
            self._fit()

    # The toolbar is asked for no more than the More button, so it never overflows itself (its
    # own overflow would hide the ribbon whole); the Expanding policy gives the ribbon the rest.
    def minimumSizeHint(self) -> QSize:
        return QSize(self.more_group.natural_width(), super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(self.more_group.natural_width(), super().sizeHint().height())

    # ---- the More menu ------------------------------------------------------
    def _fill_more_menu(self) -> None:
        menu = self.more_menu
        # Not menu.clear(): PySide invalidates the Python wrappers of every action in the menu,
        # the shared ones (e.g. a dock's toggle action) included.
        for action in menu.actions():
            menu.removeAction(action)
        for entry in self._menu_entries:
            entry.deleteLater()
        self._menu_entries = []
        for group in self.hidden_groups():
            header = QWidgetAction(menu)
            label = QLabel(group.title)
            label.setObjectName("ribbonMenuHeader")
            header.setDefaultWidget(label)
            header.setEnabled(False)
            menu.addAction(header)
            self._menu_entries.append(header)
            for action in group.tool_actions:
                if action in group.menus:
                    submenu = QMenu(action.iconText(), menu)
                    submenu.setIcon(action.icon())
                    submenu.addActions(group.menus[action].actions())
                    submenu.menuAction().setEnabled(action.isEnabled())
                    menu.addMenu(submenu)
                    self._menu_entries.append(submenu)
                elif action in self._menu_icons:
                    proxy = QAction(self._menu_icons[action], action.text(), menu)
                    proxy.setEnabled(action.isEnabled())
                    proxy.triggered.connect(action.trigger)
                    menu.addAction(proxy)
                    self._menu_entries.append(proxy)
                else:
                    menu.addAction(action)

