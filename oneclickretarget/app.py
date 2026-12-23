"""The One Click Retarget window."""
from __future__ import annotations

import math
import os
import sys
import queue
import threading
import time
import traceback
from dataclasses import fields

import numpy as np
from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QObject,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QMainWindow,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyleOptionSlider,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__, bar_icons, studio_link, theme
from .characterizer import MANUAL_BONE_LABELS, ManualBones, manual_bones_from_definition
from .formats import FILE_FILTER, READ_EXTENSIONS, WRITE_FORMATS, default_write_format, load_character
from .history import History
from .io_fbx import fbx_is_cached, find_blender
from .retarget import Options
from .session import Session, add_animation_file, read_animation_file, rest_height, sibling_files
from .skeleton import Animation, Character, forward_kinematics
from .viewport import LAYOUTS as VIEW_LAYOUTS
from .viewport import Viewport, configure_surface_format

NONE_LABEL = "(none)"
# distance between the two characters, in source heights
SPACING = 1.25


class DragFilter(QObject):
    """Watches the text field of a number box and turns a sideways drag into a change of its value."""

    DRAG_START = 3  # pixels the mouse has to travel before a press counts as a drag

    def __init__(self, spin: QDoubleSpinBox, per_pixel: float) -> None:
        super().__init__(spin)
        self.spin = spin
        self.per_pixel = per_pixel
        self.press_x: float | None = None
        self.last_x = 0.0
        self.dragging = False

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self.press_x = self.last_x = event.globalPosition().x()
            self.dragging = False
        elif kind == QEvent.Type.MouseMove and self.press_x is not None:
            x = event.globalPosition().x()
            if not self.dragging and abs(x - self.press_x) >= self.DRAG_START:
                self.dragging = True
                self.last_x = self.press_x
            if self.dragging:
                fine = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                self.spin.setValue(self.spin.value() + (x - self.last_x) * self.per_pixel * (0.1 if fine else 1.0))
                self.last_x = x
                return True
        elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            was_dragging, self.press_x, self.dragging = self.dragging, None, False
            if was_dragging:
                self.spin.lineEdit().deselect()
                return True
        return False


class DragSpinBox(QDoubleSpinBox):
    """A number field that also changes when it is dragged left or right, as in the Unreal details panel.
    A plain click still puts the text cursor in it for typing. Hold Ctrl while dragging for fine steps."""

    def __init__(self, per_pixel: float) -> None:
        super().__init__()
        self.drag_filter = DragFilter(self, per_pixel)
        self.lineEdit().setCursor(Qt.CursorShape.SizeHorCursor)
        self.lineEdit().installEventFilter(self.drag_filter)


def bar_icon(kind: str, primary: bool = False) -> QIcon:
    """One of the top bar's icons (bar_icons.py), the same in every program."""
    icon = QIcon()
    for mode, colour in ((QIcon.Mode.Normal, "#ffffff" if primary else "#d8d8d8"),
                         (QIcon.Mode.Disabled, "#7c8794" if primary else "#5a5a5a")):
        for scale in (1, 1.25, 1.5, 1.75, 2, 3):
            pixmap = QPixmap()
            pixmap.loadFromData(bar_icons.png(kind, round(18 * scale), colour, gap=round(4 * scale)))
            pixmap.setDevicePixelRatio(scale)
            icon.addPixmap(pixmap, mode)
    return icon


SPEEDS = [("0.1x", 0.1), ("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)]


def transport_icon(kind: str, size: int = 32) -> QIcon:
    """White playback icons drawn as shapes (the ⏮ ⏭ characters come out as coloured emoji on Windows)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#ececec"))
    u = size / 32.0

    def triangle(x0, x1):  # pointing from x0 to x1
        painter.drawPolygon(QPolygonF([QPointF(x0 * u, 8 * u), QPointF(x0 * u, 24 * u), QPointF(x1 * u, 16 * u)]))

    if kind == "play":
        triangle(11, 24)
    elif kind == "reverse":
        triangle(21, 8)
    elif kind == "pause":
        painter.drawRect(QRectF(10 * u, 8 * u, 4 * u, 16 * u))
        painter.drawRect(QRectF(18 * u, 8 * u, 4 * u, 16 * u))
    elif kind == "back":
        triangle(19, 9)
        painter.drawRect(QRectF(21 * u, 8 * u, 2.5 * u, 16 * u))
    elif kind == "next":
        painter.drawRect(QRectF(8.5 * u, 8 * u, 2.5 * u, 16 * u))
        triangle(13, 23)
    elif kind == "first":
        painter.drawRect(QRectF(8 * u, 8 * u, 3 * u, 16 * u))
        triangle(23, 11)
    elif kind == "last":
        triangle(9, 21)
        painter.drawRect(QRectF(21 * u, 8 * u, 3 * u, 16 * u))
    painter.end()
    return QIcon(pixmap)


def fold_icon(shown: bool) -> QIcon:
    """The arrow of a header that folds what is under it, as in the other programs."""
    pixmap = QPixmap(56, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#c8c8c8"))
    corners = ((10, 15), (38, 15), (24, 35)) if shown else ((15, 10), (15, 38), (35, 24))
    painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
    painter.end()
    return QIcon(pixmap)


class TimelineSlider(QSlider):
    """A slider that jumps to where the groove is clicked (and can be dragged from there)."""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self)
            if not handle.contains(event.position().toPoint()):
                groove = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderGroove, self)
                span = max(groove.width() - handle.width(), 1)
                x = int(event.position().x()) - groove.x() - handle.width() // 2
                value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), x, span)
                self.setValue(value)
                self.sliderMoved.emit(value)
        super().mousePressEvent(event)


def toggle(text: str, checked: bool, tip: str, slot) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("toggle")
    button.setCheckable(True)
    button.setChecked(checked)
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.toggled.connect(slot)
    return button


class ProgressPanel(QWidget):
    """What the program is doing, above the log: a header with the percentage, two lines of text and a bar.
    It looks the same in Vivo VideoMocap, Lissom Motion Refine, Rigsmith AutoRig and One Click Retarget."""

    COLOURS = {"ready": "#808080", "busy": "#9cc8ff", "ok": "#5ec26a", "error": "#ff6b6b"}

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("progressPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedHeight(90)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 10)
        layout.setSpacing(6)
        head = QWidget()
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        row = QHBoxLayout(head)
        row.setContentsMargins(12, 0, 12, 0)
        title = QLabel("Progress")
        title.setObjectName("panelTitle")
        self.percent = QLabel("")
        self.percent.setObjectName("dim")
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(self.percent)
        layout.addWidget(head)
        self.label = QLabel()
        self.label.setWordWrap(True)  # a long step name must never make the window wider
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.label.setContentsMargins(12, 0, 12, 0)
        layout.addWidget(self.label, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setObjectName("progressBar")
        self.bar.valueChanged.connect(lambda v: self.percent.setText(f"{v // 10}%" if v > 0 else ""))
        holder = QHBoxLayout()
        holder.setContentsMargins(12, 0, 12, 0)
        holder.addWidget(self.bar)
        layout.addLayout(holder)
        self.say("Ready", "ready")

    def say(self, text: str, kind: str = "busy") -> None:
        self.label.setText(text)
        self.label.setStyleSheet(f"color: {self.COLOURS[kind]};")


class LogPanel(QWidget):
    """The log under the left panel: a header that folds it, a Clear button, and one line per message with its time.
    It looks the same in Vivo VideoMocap, Lissom Motion Refine, Rigsmith AutoRig and One Click Retarget."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QWidget()
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        row = QHBoxLayout(head)
        row.setContentsMargins(0, 0, 8, 0)
        row.setSpacing(0)
        self.header = QToolButton()
        self.header.setObjectName("category")
        self.header.setText("Log")
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setCheckable(True)
        self.header.setChecked(True)
        self.header.setIcon(fold_icon(True))
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.toggled.connect(self._fold)
        row.addWidget(self.header, 1)
        clear = QPushButton("Clear")
        clear.setObjectName("logClear")
        clear.setToolTip("Empties the log")
        row.addWidget(clear)
        layout.addWidget(head)
        self.text = QTextEdit()
        self.text.setObjectName("log")
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(90)
        self.text.setUndoRedoEnabled(False)
        self.text.document().setMaximumBlockCount(3000)
        self.text.document().setDocumentMargin(4)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        clear.clicked.connect(self.text.clear)
        layout.addWidget(self.text, 1)

    def _fold(self, shown: bool) -> None:
        self.header.setIcon(fold_icon(shown))
        self.text.setVisible(shown)
        self.setMaximumHeight(16777215 if shown else 28)

    def add(self, line: str, style: QTextCharFormat) -> None:
        cursor = self.text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.text.document().isEmpty():
            cursor.insertBlock()
        # lines as far apart as in the two programs made with Tk, which round the font's height up to whole pixels
        font, scale = self.text.fontMetrics(), self.text.devicePixelRatioF()
        height = (math.ceil(font.ascent() * scale) + math.ceil(font.descent() * scale)) / scale
        lines = QTextBlockFormat()
        lines.setLineHeight(height, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
        cursor.setBlockFormat(lines)
        dim = QTextCharFormat()
        dim.setForeground(QColor("#5a5a5a"))
        cursor.insertText(time.strftime("[%H:%M:%S] "), dim)
        cursor.insertText(line, style)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()


class Category(QWidget):
    """One collapsible category of the details panel: a header bar and rows of 'name | value'."""

    NAME_WIDTH = 170

    def __init__(self, title: str) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = QToolButton()
        self.header.setObjectName("category")
        self.header.setText(title)
        self.header.setFixedHeight(28)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setIcon(fold_icon(True))
        self.header.setCheckable(True)
        self.header.setChecked(True)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.toggled.connect(self._toggled)
        outer.addWidget(self.header)
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(0)
        outer.addWidget(self.body)

    def _toggled(self, expanded: bool) -> None:
        self.header.setIcon(fold_icon(expanded))
        self.body.setVisible(expanded)

    def add_row(self, name: str | QWidget, value: QWidget | QLayout | None, tip: str = "", indent: int = 0, stretch: bool = False) -> QFrame:
        """A row with its name on the left and its value on the right. Returns the row, so it can be hidden or greyed out."""
        row = QFrame()
        row.setObjectName("row")
        row.setMinimumHeight(28)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(22 + indent, 2, 10, 2)
        layout.setSpacing(6)
        label = QLabel(name) if isinstance(name, str) else name
        label.setFixedWidth(self.NAME_WIDTH - indent)
        layout.addWidget(label)
        if isinstance(value, QLayout):
            layout.addLayout(value, 1)
        elif value is not None:
            layout.addWidget(value, 1 if stretch else 0)
        if not stretch:
            layout.addStretch(1)
        if tip:
            row.setToolTip(tip)
        self.rows.addWidget(row)
        return row

    def add_group(self, title: str, tip: str = "") -> list[QFrame]:
        """An expandable row (closed at first). Rows appended to the returned list afterwards are shown and hidden with it."""
        button = QToolButton()
        button.setObjectName("group")
        button.setText(title)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setIcon(fold_icon(False))
        button.setCheckable(True)
        members: list[QFrame] = []

        def toggled(expanded: bool) -> None:
            button.setIcon(fold_icon(expanded))
            for member in members:
                member.setVisible(expanded)

        button.toggled.connect(toggled)
        row = self.add_row(button, None, tip)
        row.layout().setContentsMargins(6, 2, 10, 2)
        button.setFixedWidth(self.NAME_WIDTH + 16)
        return members


class HistoryKeys(QObject):
    """Lets Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y through a number field to the window."""

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.modifiers() & Qt.KeyboardModifier.ControlModifier \
                and event.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            event.ignore()
            return True
        return False


class BonePanel(Category):
    """'Pick Bones By Hand' for one character: a switch and one drop-down per main bone, greyed out until switched on."""

    def __init__(self, role: str, on_change) -> None:
        super().__init__(f"{role} Bones")
        self.role = role
        self._on_change = on_change
        self._loading = False
        self.enabled_box = QCheckBox()
        self.enabled_box.toggled.connect(self._toggled)
        self.add_row(
            "Pick Bones By Hand", self.enabled_box,
            "Use the bones chosen below instead of the detected ones. Turning this on fills in what the detection found, "
            "so only the wrong ones need changing.",
        )
        self.combos: dict[str, QComboBox] = {}
        self.bone_rows: list[QFrame] = []
        tips = {
            "pelvis": "The hip bone the spine and both legs hang off.",
            "chest": "The last spine bone, the one the neck and both arms are attached to. Bones between the pelvis and this bone become the spine.",
            "head": "The head bone (optional). Bones between the chest and the head become the neck.",
            "left_upper_arm": "The first bone of the arm (the shoulder joint, not the collar bone).",
            "right_upper_arm": "The first bone of the arm (the shoulder joint, not the collar bone).",
            "left_hand": "The wrist bone.",
            "right_hand": "The wrist bone.",
            "left_thigh": "The first bone of the leg.",
            "right_thigh": "The first bone of the leg.",
            "left_foot": "The ankle bone, or the toe bone if the toes should follow too.",
            "right_foot": "The ankle bone, or the toe bone if the toes should follow too.",
        }
        for key, label in MANUAL_BONE_LABELS.items():
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
            combo.setMinimumWidth(170)
            combo.addItem(NONE_LABEL)
            combo.activated.connect(self._picked)
            self.combos[key] = combo
            self.bone_rows.append(self.add_row(label, combo, tips[key]))
        self._set_rows_enabled(False)

    def _set_rows_enabled(self, enabled: bool) -> None:
        for row in self.bone_rows:
            for child in row.findChildren(QWidget):
                child.setEnabled(enabled)

    def set_bone_names(self, names: list[str]) -> None:
        """Called when the character changes: the picks are reset."""
        self._loading = True
        self.enabled_box.setChecked(False)
        for combo in self.combos.values():
            combo.clear()
            combo.addItem(NONE_LABEL)
            combo.addItems(names)
        self._set_rows_enabled(False)
        self._loading = False

    def fill(self, bones: ManualBones) -> None:
        self._loading = True
        for key, combo in self.combos.items():
            index = combo.findText(getattr(bones, key)) if getattr(bones, key) else 0
            combo.setCurrentIndex(max(index, 0))
        self._loading = False

    def manual_bones(self) -> ManualBones | None:
        if not self.enabled_box.isChecked():
            return None
        bones = ManualBones()
        for key, combo in self.combos.items():
            text = combo.currentText()
            setattr(bones, key, "" if text == NONE_LABEL else text)
        return bones

    def picks(self) -> tuple:
        """The switch and the bones chosen, for undo. While the switch is off the bones do not count."""
        on = self.enabled_box.isChecked()
        return (on, *(combo.currentText() for combo in self.combos.values())) if on else (False,)

    def set_picks(self, picks: tuple) -> None:
        self._loading = True
        self.enabled_box.setChecked(picks[0])
        for combo, text in zip(self.combos.values(), picks[1:]):
            combo.setCurrentIndex(max(combo.findText(text), 0))
        self._set_rows_enabled(picks[0])
        self._loading = False

    def _toggled(self, checked: bool) -> None:
        self._set_rows_enabled(checked)
        if not self._loading:
            self._on_change(self, toggled_on=checked)

    def _picked(self, _index: int) -> None:
        if not self._loading:
            self._on_change(self, toggled_on=False)


class AxisGizmo(QWidget):
    """The small X Y Z cross in the corner of the preview: shows which way the camera is looking."""

    def __init__(self, viewport: Viewport) -> None:
        super().__init__(viewport)
        self.viewport = viewport
        self.setFixedSize(64, 64)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._shown = (None, None)

    def refresh(self) -> None:
        if self._shown != (self.viewport.yaw, self.viewport.pitch):
            self.update()

    def paintEvent(self, _event) -> None:
        self._shown = (self.viewport.yaw, self.viewport.pitch)
        yaw, pitch = np.radians(self.viewport.yaw), np.radians(self.viewport.pitch)
        forward = -np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, forward)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = painter.font()
        font.setPointSize(7)
        font.setBold(True)
        painter.setFont(font)
        centre = QPointF(24.0, 40.0)
        axes = [("X", (1.0, 0.0, 0.0), "#e0483c"), ("Y", (0.0, 1.0, 0.0), "#6cc24a"), ("Z", (0.0, 0.0, 1.0), "#3c8cf0")]
        # far axes first, so the one pointing at the viewer is drawn on top
        for label, axis, colour in sorted(axes, key=lambda item: np.dot(item[1], forward), reverse=True):
            tip = centre + QPointF(float(np.dot(axis, right)), -float(np.dot(axis, up))) * 20.0
            pen = QPen(QColor(colour))
            pen.setWidthF(1.8)
            painter.setPen(pen)
            painter.drawLine(centre, tip)
            offset = QPointF(float(np.dot(axis, right)), -float(np.dot(axis, up))) * 8.0
            painter.drawText(QRectF(tip.x() + offset.x() - 6, tip.y() + offset.y() - 6, 12, 12), Qt.AlignmentFlag.AlignCenter, label)
        painter.end()


class ExportDialog(QDialog):
    def __init__(self, parent, count: int, folder: str, prefix: str, suffix: str, write_format: str) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Retarget {count} Animation{'s' if count != 1 else ''}")
        theme.dark_title_bar(self)
        form = QFormLayout(self)
        row = QHBoxLayout()
        self.folder_edit = QLineEdit(folder)
        self.folder_edit.setMinimumWidth(360)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.folder_edit)
        row.addWidget(browse)
        form.addRow("Output Folder", row)
        self.prefix_edit = QLineEdit(prefix)
        self.suffix_edit = QLineEdit(suffix)
        form.addRow("Prefix", self.prefix_edit)
        form.addRow("Suffix", self.suffix_edit)
        self.format_combo = QComboBox()
        for name in WRITE_FORMATS:
            self.format_combo.addItem({"glb": "glTF binary (.glb)", "bvh": "BVH (.bvh)", "fbx": "FBX (.fbx)"}[name], name)
        self.format_combo.setCurrentIndex(WRITE_FORMATS.index(write_format))
        form.addRow("Format", self.format_combo)
        hint = QLabel("One file per animation, named Prefix + animation name + Suffix. Whether existing files are replaced is the 'Overwrite Existing' option.")
        hint.setWordWrap(True)
        form.addRow(hint)
        buttons = QDialogButtonBox()
        buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Output Folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)


GAUGE_STYLE = (
    "QProgressBar { background: #3a3d44; border: none; border-radius: 3px; }"
    "QProgressBar::chunk { background: #0a78e6; border-radius: 3px; }"
)


class LoadClock:
    """Guesses how long reading a file takes, for the gauges. Only a conversion through Blender is slow.

    Nothing reports real progress while a file is read, so a gauge shows the time that has passed against the time
    files of that size took before. It stops at 95 % until the file is really done.
    """

    def __init__(self) -> None:
        self.blender_start = 2.5  # seconds Blender needs to start and to import an empty file
        self.blender_per_megabyte = 0.4

    def expected(self, path: str) -> float:
        try:
            megabytes = os.path.getsize(path) / 1e6
        except OSError:
            megabytes = 1.0
        if path.lower().endswith(".fbx") and not fbx_is_cached(path):
            return self.blender_start + self.blender_per_megabyte * megabytes
        return 0.15 + 0.05 * megabytes

    def learn(self, path: str, was_cached: bool, seconds: float) -> None:
        if not path.lower().endswith(".fbx") or was_cached:
            return
        try:
            megabytes = max(os.path.getsize(path) / 1e6, 0.05)
        except OSError:
            return
        measured = max((seconds - self.blender_start) / megabytes, 0.02)
        self.blender_per_megabyte = 0.5 * (self.blender_per_megabyte + measured)

    @staticmethod
    def percent(started: float, expected: float) -> int:
        return int(min(95.0, 100.0 * (time.perf_counter() - started) / max(expected, 0.05)))


class MainWindow(QMainWindow):
    def build_command_bar(self) -> QWidget:
        """Icon, name, tagline and the main actions across the top of the window, as in the other programs."""
        bar = QWidget()
        bar.setObjectName("commandBar")
        bar.setFixedHeight(43)  # 42 and the line under it, as in every program
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(4)
        head = QWidget()  # as wide in every program, so that the buttons start at the same place
        head.setObjectName("commandHead")
        head.setMinimumWidth(345)
        head_layout = QHBoxLayout(head)
        head_layout.setContentsMargins(10, 0, 8, 0)
        head_layout.setSpacing(8)
        icon = QLabel()
        icon.setPixmap(QIcon(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")).pixmap(26, 26))
        head_layout.addWidget(icon)
        brand = QLabel("One Click Retarget")
        brand.setObjectName("brand")
        head_layout.addWidget(brand)
        tagline = QLabel("Motion → Character · Any skeleton")
        tagline.setObjectName("tagline")
        head_layout.addWidget(tagline)
        head_layout.addStretch(1)
        layout.addWidget(head)

        def command(text: str, tip: str, slot, primary: bool = False) -> QToolButton:
            kind, _, text = text.partition("  ")
            button = QToolButton()
            button.setIcon(bar_icon(kind, primary))
            button.setIconSize(QSize(22, 18))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setObjectName("commandPrimary" if primary else "command")
            button.setText(text)
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _checked=False: slot())
            layout.addWidget(button)
            return button

        command("open  Open Source", "Pick the source: the character or motion file with the animations.", lambda: self.browse_character(0))
        command("open  Open Target", "Pick the target: the character that gets the animations.", lambda: self.browse_character(1))
        self.export_button = command("play  Retarget", "Retarget the animations selected in the list and save them.", self.export, primary=True)
        command("swap  Swap Source / Target", "Makes the source the target, and the target the source.", self.swap)
        command("folder  Output Folder", "Open the folder the retargeted files were saved to.", self.open_output_folder)
        self.reset_button = command("reset  Reset…", "Start again: the options back to their defaults, both characters removed from the window, or everything. Nothing on disk is deleted.", self.show_reset_menu)
        layout.addStretch(1)
        return bar

    def _view_header(self, title: str, widgets: list[QWidget]) -> QWidget:
        header = QWidget()
        header.setObjectName("viewHeader")
        header.setFixedHeight(34)  # as in every program
        layout = QHBoxLayout(header)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)
        label = QLabel(title)
        label.setObjectName("viewTitle")
        layout.addWidget(label)
        layout.addSpacing(8)
        for widget in widgets:
            if widget is None:
                layout.addStretch(1)
            else:
                layout.addWidget(widget)
        return header

    def _build_view_header(self) -> QWidget:
        """What the preview shows, in the same order as in the other programs."""
        self.mesh_box = toggle("Mesh", True, "Draw the characters' meshes, when their files have one.", self.view_changed)
        self.bones_box = toggle("Bones", True, "Draw the skeletons as lines (source orange, target blue).", self.view_changed)
        self.grid_box = toggle("Grid", True, "Ground grid.", self.view_changed)
        self.trail_box = toggle("Trail", True, "Path of the hips on the ground (bright part: already played). Not shown with Stay in Place.", self.view_changed)
        self.follow_box = toggle("Follow", self.settings.value("view_follow", "false") == "true",
                                 "Camera moves with the characters when they walk. Off: the camera stays where you put it.", self.view_changed)
        self.view_layout = QComboBox()
        for key, (label, _) in VIEW_LAYOUTS.items():
            self.view_layout.addItem(label, key)
            self.viewport.set_view_kinds(key, self.settings.value(f"view_kinds/{key}", None))
        self.view_layout.setCurrentIndex(max(self.view_layout.findData(self.settings.value("view_layout", "1")), 0))
        self.view_layout.setToolTip("Several views at once (Perspective, Top, Side, Bottom...). Click a view's name (bottom left) "
                                    "to change it; double click a view to show it big, double click again to go back. "
                                    "Flat views: drag to move, wheel to zoom.")
        self.view_layout.setMinimumWidth(90)  # gives way when the window is narrow
        self.view_layout.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view_layout.currentIndexChanged.connect(self.view_changed)
        reset = QPushButton("Reset View")
        reset.setObjectName("toggle")
        reset.clicked.connect(lambda: self.viewport.reset_camera())
        return self._view_header("3D Viewport", [self.mesh_box, self.bones_box, self.grid_box, self.trail_box, self.follow_box,
                                                 self.view_layout, None, reset])

    def save_views(self) -> None:
        """Remember which view each pane of each layout shows."""
        for key in VIEW_LAYOUTS:
            self.settings.setValue(f"view_kinds/{key}", self.viewport.view_kinds(key))

    def camera_changed(self) -> None:
        # the axis gizmo belongs to the orbit camera: shown when that is the only view
        self.gizmo.setVisible(self.viewport.shows_perspective_only())
        self.gizmo.update()

    def _transport_button(self, icon: str, tip: str, slot) -> QPushButton:
        button = QPushButton()
        button.setIcon(transport_icon(icon, 60))
        button.setIconSize(QSize(20, 20))
        button.setObjectName("play")
        button.setFixedSize(40, 26)
        button.setToolTip(tip)
        button.clicked.connect(slot)
        return button

    def _build_shortcuts(self) -> None:
        for key, slot in ((Qt.Key.Key_Space, lambda: self.toggle_play(self.direction)), (Qt.Key.Key_Left, lambda: self.step(-1)), (Qt.Key.Key_Right, lambda: self.step(1)),
                          (Qt.Key.Key_Home, lambda: self.seek(0)), (Qt.Key.Key_End, lambda: self.seek(10 ** 9))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)
        # undo / redo of the settings; in a number field too, whose own undo knows only what was typed there
        for key, slot in (("Ctrl+Z", self.undo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Y", self.redo)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)
        self._history_keys = HistoryKeys(self)
        for spin in self.findChildren(QAbstractSpinBox):
            spin.installEventFilter(self._history_keys)
            spin.lineEdit().installEventFilter(self._history_keys)

    # ---------------------------------------------------------------- undo / redo of the settings
    def _build_history(self) -> None:
        self.history = History(self._settings_now, self._settings_back, lambda: QApplication.mouseButtons() != Qt.MouseButton.NoButton)
        for slot, role in enumerate(("Source", "Target")):
            names = [f"{role} {kind} {axis}" for kind in ("Location", "Rotation") for axis in "XYZ"] + [f"{role} Scale"]
            for name, spin in zip(names, self.transform_spins[slot]):
                spin.valueChanged.connect(lambda _=0, n=name: self.history.touch(n, number=True))
        for name, spin in (("Samples Per Animation", self.samples_spin), ("Tolerance Degrees", self.tolerance_spin)):
            spin.valueChanged.connect(lambda _=0, n=name: self.history.touch(n, number=True))
        for name, box in [("Animations From Folder", self.folder_box), ("Save Target Transform", self.save_transform_box), ("Stay in Place", self.stay_box),
                          *((key.replace("_", " ").title(), box) for key, box in self.option_boxes.items())]:
            box.toggled.connect(lambda _=False, n=name: self.history.touch(n))

    def _settings_now(self) -> dict:
        now = {f"transform{slot}": tuple(spin.value() for spin in spins) for slot, spins in enumerate(self.transform_spins)}
        now.update({f"option.{key}": box.isChecked() for key, box in self.option_boxes.items()})
        now.update({f"bones{slot}": panel.picks() for slot, panel in enumerate(self.bone_panels)})
        now.update(folder=self.folder_box.isChecked(), save_transform=self.save_transform_box.isChecked(), stay=self.stay_box.isChecked(),
                   samples=self.samples_spin.value(), tolerance=self.tolerance_spin.value())
        return now

    def _settings_back(self, state: dict) -> None:
        before = self._settings_now()
        building, self._building = self._building, True  # the retargeter is built once, below, not after every change
        try:
            for slot, spins in enumerate(self.transform_spins):
                for spin, value in zip(spins, state[f"transform{slot}"]):
                    spin.setValue(value)
            for key, box in self.option_boxes.items():
                box.setChecked(state[f"option.{key}"])
            for slot, panel in enumerate(self.bone_panels):
                panel.set_picks(state[f"bones{slot}"])
            self.session.source_manual, self.session.target_manual = (panel.manual_bones() for panel in self.bone_panels)
            self.save_transform_box.setChecked(state["save_transform"])
            self.stay_box.setChecked(state["stay"])
            self.samples_spin.setValue(state["samples"])
            self.tolerance_spin.setValue(state["tolerance"])
        finally:
            self._building = building
        self.folder_box.setChecked(state["folder"])
        if any(before[key] != state[key] for key in state if key.startswith(("option.", "bones"))):
            self.rebuild()

    def undo(self) -> None:
        self._history_step(self.history.undo, "Undo")

    def redo(self) -> None:
        self._history_step(self.history.redo, "Redo")

    def _history_step(self, step, word: str) -> None:
        if self._loading or self._building:
            return
        what = step()
        self.write_log(f"{word}: {what}" if what else f"Nothing to {word.lower()}.")

    # ---------------------------------------------------------------- reset
    def show_reset_menu(self) -> None:
        """What can be reset, under the Reset button. The same three choices in every program."""
        menu = self.reset_menu = QMenu(self)
        menu.addAction("Options Only", self.reset_options)
        menu.addAction("Characters Only", self.start_over)
        menu.addSeparator()
        menu.addAction("Everything", lambda: self.start_over(options=True))
        menu.popup(self.reset_button.mapToGlobal(self.reset_button.rect().bottomLeft()))

    def reset_options(self) -> None:
        """Every setting on the left as in a new installation: transforms, bones picked by hand and options."""
        if self._loading or self._building:
            return
        fresh = Options()
        state = {f"option.{key}": getattr(fresh, key) for key in self.option_boxes}
        for slot in (0, 1):
            state[f"transform{slot}"] = (0.0,) * 6 + (1.0,)
            state[f"bones{slot}"] = (False,)
        state.update(folder=True, save_transform=False, stay=False, samples=fresh.samples_per_animation, tolerance=fresh.tolerance_degrees)
        with self.history.group("Reset Options"):
            self._settings_back(state)
        self.write_log("The options are back to their defaults. Ctrl+Z brings yours back.")

    def start_over(self, options: bool = False) -> None:
        """Empties the source and the target slot, as when the program was just started. Nothing on disk changes."""
        if self._loading or self._building:
            return
        if self.session.source is not None or self.session.target is not None:
            answer = QMessageBox.question(self, "Reset", "Remove the source and the target from the window"
                                          + (" and put the options back to their defaults" if options else "") + "?\n\nNo file is deleted.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        for slot in (0, 1):
            self.set_character(slot, None)
        self.rebuild()
        self.write_log("The window is empty again. Pick a source and a target character.")
        if options:
            self.reset_options()

    def output_folder(self) -> str:
        """Where the last export went, or where the next one is going to be offered."""
        target = self.session.target
        return self.settings.value("output_folder", "") or (
            os.path.join(studio_link.outside(os.path.dirname(target.path)), "Retargeted") if target else "")

    def open_output_folder(self) -> None:
        folder = self.output_folder()
        if folder and os.path.isdir(folder):
            os.startfile(folder)
        else:
            self.status.setText("There is no output folder yet. Retarget an animation first.")

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"One Click Retarget {__version__}")
        self.resize(1400, 860)
        self.setAcceptDrops(True)
        self.settings = QSettings("OneClickRetarget", "Standalone")
        self.session = Session()
        self.current: Animation | None = None
        self.cache: dict | None = None
        self.play_time = 0.0
        self.playing = True
        self.speed, self.direction = 1.0, 1
        self._last_tick = time.perf_counter()
        self._building = False
        self.command_bar = self.build_command_bar()

        # ---- left column, top: the details panel with its categories
        details = QWidget()
        details.setObjectName("details")
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(0)

        characters = Category("Characters")
        self.path_edits: list[QLineEdit] = []
        self.clear_buttons: list[QPushButton] = []
        for slot, role in enumerate(("Source", "Target")):
            row = QHBoxLayout()
            row.setSpacing(4)
            edit = QLineEdit()
            edit.setReadOnly(True)
            edit.setPlaceholderText("glb / gltf / vrm / bvh / fbx, or drop a file on the window")
            button = QPushButton("...")
            button.setObjectName("small")
            button.setFixedWidth(34)
            button.setToolTip(f"Pick the {role.lower()} character file.")
            button.clicked.connect(lambda _checked=False, s=slot: self.browse_character(s))
            clear = QPushButton("\u2715")
            clear.setObjectName("small")
            clear.setFixedWidth(30)
            clear.setEnabled(False)
            clear.setToolTip(f"Remove the {role.lower()} character from the window. The file itself is not touched.")
            clear.clicked.connect(lambda _checked=False, s=slot: self.clear_character(s))
            row.addWidget(edit, 1)
            row.addWidget(button)
            row.addWidget(clear)
            self.path_edits.append(edit)
            self.clear_buttons.append(clear)
            characters.add_row(
                f"{role} Character", row,
                "The character the animations come from." if slot == 0 else "The character the animations are retargeted to.", stretch=True,
            )
        self.folder_box = QCheckBox()
        self.folder_box.setChecked(True)
        self.folder_box.toggled.connect(lambda checked: self.scan_source_folder() if checked else self.stop_folder_scan())
        characters.add_row(
            "Animations From Folder", self.folder_box,
            "On: the other files in the source's folder that have the same bones are read in the background and their animations are "
            "added to the list below. Off: only the animations inside the source file are listed (use Add Files... for more).",
        )
        details_layout.addWidget(characters)

        # Source Transform / Target Transform / Stay in Place: preview only
        preview = Category("Preview")
        self.transform_spins: list[list[QDoubleSpinBox]] = []
        for slot, role in enumerate(("Source", "Target")):
            tip = (
                "Move, rotate or scale this character in the preview. Location is in source character heights, rotation in degrees. "
                + ("The source is never saved, so this is for viewing only." if slot == 0 else "Saved into the animations only when 'Save Target Transform' is on.")
            )
            members = preview.add_group(f"{role} Transform", tip)
            spins: list[QDoubleSpinBox] = []
            for label, low, high, step, value in (("Location", -100.0, 100.0, 0.1, 0.0), ("Rotation", -360.0, 360.0, 15.0, 0.0)):
                row = QHBoxLayout()
                row.setSpacing(4)
                for axis in "XYZ":
                    spin = self._number(low, high, step, value)
                    spin.setProperty("axis", axis)
                    spin.setToolTip(f"{label} {axis}")
                    spin.valueChanged.connect(self.transforms_changed)
                    row.addWidget(spin)
                    spins.append(spin)
                row.addStretch(1)
                members.append(preview.add_row(label, row, tip, indent=16, stretch=True))
            scale_spin = self._number(0.01, 100.0, 0.1, 1.0)
            scale_spin.valueChanged.connect(self.transforms_changed)
            spins.append(scale_spin)
            members.append(preview.add_row("Scale", scale_spin, tip, indent=16))
            for member in members:
                member.setVisible(False)
            self.transform_spins.append(spins)
        self.save_transform_box = QCheckBox()
        preview.add_row(
            "Save Target Transform", self.save_transform_box,
            "On: the saved animations hold the target as the Target Transform shows it, moved, turned and scaled as a whole (on its root bone). "
            "Off: the Target Transform is for viewing only. The Source Transform is always for viewing only.",
        )
        self.stay_box = QCheckBox()
        self.stay_box.setChecked(False)
        self._scan_id = 0
        self._scan: dict | None = None
        self._scan_results: queue.Queue = queue.Queue()
        self._clock = LoadClock()
        self._loading = False
        self._closed = False
        self.stay_box.toggled.connect(self.view_changed)
        preview.add_row("Stay in Place", self.stay_box, "Keep animations that walk away in view by holding the character in its spot. Does not affect the saved animations.")
        details_layout.addWidget(preview)

        self.bone_panels = [BonePanel("Source", self.bones_changed), BonePanel("Target", self.bones_changed)]
        for bone_panel in self.bone_panels:
            details_layout.addWidget(bone_panel)

        self.option_boxes: dict[str, QCheckBox] = {}
        option_rows = {
            "Retarget": (
                ("use_t_pose", "Use T Pose", "Off: the source keeps its reference pose and the target is matched to it. On: both characters are put into a T-pose first."),
                ("exact_bone_alignment", "Exact Bone Alignment", "For chains with the same number of bones, align every bone to its source bone and copy rotations one to one."),
                ("match_chain_bone_counts", "Match Chain Bone Counts", "When a chain has a short extra bone at its end on one side only, cut the longer chain so the bone counts match."),
                ("match_bone_directions_per_frame", "Match Bone Directions Per Frame", "Turn the bones of matching chains, frame by frame, until they point exactly like the source."),
                ("enable_ik", "Enable IK", "IK pass that matches hand and foot positions. Bone directions match slightly less well when on. Match Chain Bone Counts and Match Bone Directions Per Frame are skipped."),
                ("keep_feet_on_floor", "Keep Feet On Floor", "Raise or lower each animation as a whole until the target's feet come as close to the floor as the source's feet do. Skipped when IK is on. Not in the Unreal plugin."),
                ("lock_standing_feet", "Lock Standing Feet", "While a foot of the source stands still, the target's foot stands still too: the leg bends a little for it. Skipped when IK is on. Not in the Unreal plugin."),
                ("move_twist_and_extra_bones", "Move Twist And Extra Bones", "Twist bones and other bones outside the detected chains follow the source bone of the same name. Not in the Unreal plugin."),
            ),
            "Output": (
                ("key_all_bones", "Key All Bones", "Write keys for bones that do not move too."),
                ("overwrite_existing", "Overwrite Existing", "Replace the results of an earlier run. Off: existing files are kept and the new ones get a number."),
            ),
            "Verification": (
                ("verify", "Verify", "Read the exported files back and measure the error."),
            ),
        }
        categories: dict[str, Category] = {}
        for title, rows in option_rows.items():
            category = categories[title] = Category(title)
            for name, label, tip in rows:
                box = QCheckBox()
                box.setChecked(getattr(self.session.options, name))
                box.toggled.connect(self.options_changed)
                self.option_boxes[name] = box
                category.add_row(label, box, tip)
            details_layout.addWidget(category)
        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(1, 200)
        self.samples_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.samples_spin.setFixedWidth(84)
        self.samples_spin.setValue(self.session.options.samples_per_animation)
        categories["Verification"].add_row("Samples Per Animation", self.samples_spin, "How many poses of each animation are compared with the source.")
        self.tolerance_spin = self._number(0.0, 90.0, 0.1, self.session.options.tolerance_degrees)
        categories["Verification"].add_row("Tolerance Degrees", self.tolerance_spin, "A chain that is further off than this is marked FAIL in the report.")
        details_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(details)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(430)

        # ---- left column, below: animation list, the two buttons, the log
        lower = QWidget()
        column = QVBoxLayout(lower)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        head = QWidget()  # a header bar with its button, as the log has
        head.setObjectName("logHeader")
        head.setFixedHeight(28)
        heading_row = QHBoxLayout(head)
        heading_row.setContentsMargins(12, 0, 8, 0)
        self.animations_heading = QLabel()
        self.animations_heading.setObjectName("panelTitle")
        self.animations_heading.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # a long name must not widen the panel
        heading_row.addWidget(self.animations_heading, 1)
        column.addWidget(head)
        lower_layout = QVBoxLayout()
        lower_layout.setContentsMargins(8, 8, 8, 8)
        lower_layout.setSpacing(6)
        column.addLayout(lower_layout, 1)
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("search")
        self.search_edit.setPlaceholderText("Search Animations")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.filter_animations)
        lower_layout.addWidget(self.search_edit)
        add_button = QPushButton("Add Files...")
        add_button.setObjectName("logClear")
        add_button.setToolTip("Load more animations for the source character from other files with the same bone names (one BVH or FBX per animation, for example).")
        add_button.clicked.connect(self.add_animations)
        heading_row.addWidget(add_button)

        list_box = QVBoxLayout()
        list_box.setSpacing(0)
        list_header = QLabel("Name  ▴")
        list_header.setObjectName("listHeader")
        list_box.addWidget(list_header)
        self.animation_list = QListWidget()
        self.animation_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.animation_list.setAlternatingRowColors(True)
        self.animation_list.setMinimumHeight(110)
        self.animation_list.currentRowChanged.connect(self.animation_clicked)
        self.animation_list.itemSelectionChanged.connect(self.update_export_button)
        list_box.addWidget(self.animation_list, 1)
        lower_layout.addLayout(list_box, 3)

        self.progress_panel = ProgressPanel()
        self.log_panel = LogPanel()
        self.log = self.log_panel.text

        left = QSplitter(Qt.Orientation.Vertical)
        self.inputs = (scroll, lower)  # locked while a file is read
        left.addWidget(scroll)
        left.addWidget(lower)
        left.addWidget(self.progress_panel)
        left.addWidget(self.log_panel)
        left.setChildrenCollapsible(False)
        for i, stretch in enumerate((3, 2, 0, 0)):  # the progress and the log stand at the same height in every program
            left.setStretchFactor(i, stretch)
        left.setSizes([360, 240, 90, 200])

        # ---- right column: the preview with its overlay text, and the transport bar below it
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        self.viewport = Viewport()
        right_layout.addWidget(self._build_view_header())
        overlay = QVBoxLayout(self.viewport)
        overlay.setContentsMargins(10, 8, 10, 8)
        overlay.setSpacing(2)
        shadow_style = "color: #f0f0f0; background: transparent;"
        for text in ("Left: source (orange bones)     Right: target (blue bones)", "Live preview. Nothing is saved until you press Retarget."):
            hint = QLabel(text)
            hint.setStyleSheet(shadow_style)
            hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            overlay.addWidget(hint)
        self.status = QLabel("Pick a source character and a target character.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #9cc8ff; background: transparent;")
        self.status.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        overlay.addWidget(self.status)
        overlay.addStretch(1)
        self.gizmo = AxisGizmo(self.viewport)
        overlay.addWidget(self.gizmo, 0, Qt.AlignmentFlag.AlignRight)
        self.viewport.on_camera_changed = self.camera_changed
        self.viewport.on_views_changed = self.save_views
        right_layout.addWidget(self.viewport, 1)

        transport_bar = QWidget()
        transport_bar.setObjectName("transport")
        transport_bar.setFixedHeight(36)  # as in every program
        transport = QHBoxLayout(transport_bar)
        transport.setContentsMargins(8, 5, 10, 5)
        transport.setSpacing(8)
        self.first_button = self._transport_button("first", "First frame (Home)", lambda: self.seek(0))
        self.back_button = self._transport_button("back", "One frame back (Left)", lambda: self.step(-1))
        self.reverse_button = self._transport_button("reverse", "Play backwards / pause", lambda: self.toggle_play(-1))
        self.play_button = self._transport_button("pause", "Play / pause (Space)", lambda: self.toggle_play(1))
        self.next_button = self._transport_button("next", "One frame on (Right)", lambda: self.step(1))
        self.last_button = self._transport_button("last", "Last frame (End)", lambda: self.seek(10 ** 9))
        self.pose_button = QPushButton("Reference Pose")
        self.pose_button.setObjectName("small")
        self.pose_button.setToolTip("Stop the animation and stand both characters in their reference pose (T-pose). Click an animation in the list to play it again.")
        self.pose_button.clicked.connect(self.show_reference_pose)
        self.animation_label = QLabel("")
        self.animation_label.hide()  # no name, no gap
        self.animation_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.slider = TimelineSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.scrub)
        self.slider.sliderPressed.connect(lambda: self.scrub(self.slider.value()))
        self.frame_label = QLabel("0 / 0     0.00 s")
        self.frame_label.setMinimumWidth(150)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.speed_combo = QComboBox()
        for label, _ in SPEEDS:
            self.speed_combo.addItem(label)
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.setToolTip("Playback speed")
        self.speed_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_combo.currentIndexChanged.connect(lambda i: setattr(self, "speed", SPEEDS[i][1]))
        self.loop_box = QCheckBox("Loop")
        self.loop_box.setChecked(True)
        for widget in (self.first_button, self.back_button, self.reverse_button, self.play_button, self.next_button, self.last_button,
                       self.pose_button, self.animation_label, self.slider, self.frame_label, self.speed_combo, self.loop_box):
            transport.addWidget(widget, 1 if widget is self.slider else 0)
        right_layout.addWidget(transport_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 900])  # the panel is as wide in every program
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.command_bar)
        central_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self._build_shortcuts()
        self._build_history()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        if studio_link.active():
            self.studio_timer = QTimer(self)
            self.studio_timer.timeout.connect(self.open_from_studio)
            self.studio_timer.start(250)

        self.update_animations_heading()
        self.write_log("Left drag: orbit.  Right drag: pan.  Wheel: zoom.  Double click: reset the view.  Ctrl+Z / Ctrl+Shift+Z: undo / redo a setting.")
        if not find_blender():
            self.write_log("The FBX converter was not found: FBX files cannot be read or written (glTF, GLB and BVH work). See the README.")

    @staticmethod
    def _number(low: float, high: float, step: float, value: float) -> QDoubleSpinBox:
        """A number field without arrow buttons, as in the Unreal details panel: drag it sideways, or use the wheel or arrow keys."""
        spin = DragSpinBox(1.0 if step >= 1.0 else step / 10.0)
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(2)
        spin.setValue(value)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setFixedWidth(84)
        return spin

    # ------------------------------------------------------------------ log

    def write_log(self, text: str) -> None:
        for line in text.splitlines() or [""]:
            style = QTextCharFormat()
            stripped = line.strip()
            if stripped.startswith("ERROR") or stripped.startswith("FAIL") or "NOT within tolerance" in line or "FAILED" in line:
                style.setForeground(QColor("#ff6b6b"))
            elif stripped.startswith("WARNING"):
                style.setForeground(QColor("#f0a030"))
            elif stripped.startswith("VERDICT"):
                style.setForeground(QColor("#5ec26a"))
            if stripped:
                self.log_panel.add(line, style)

    # ------------------------------------------------------------ characters

    def browse_character(self, slot: int) -> None:
        start = self.settings.value("last_folder", "")
        path, _ = QFileDialog.getOpenFileName(self, "Source Character" if slot == 0 else "Target Character", start, FILE_FILTER)
        if path:
            self.load(slot, path)

    def load(self, slot: int, path: str) -> None:
        """Reads a character file on a worker thread; the window keeps running and shows a gauge meanwhile.

        Returns when the character is in the window. The panel on the left is locked until then.
        """
        if self._loading or self._closed:
            return
        role = "Source" if slot == 0 else "Target"
        name = os.path.basename(path)
        self.settings.setValue("last_folder", os.path.dirname(path))
        result: dict = {}

        def work() -> None:
            try:
                result["character"] = load_character(path)
            except Exception as error:
                result["error"] = error

        through_blender = path.lower().endswith(".fbx") and not fbx_is_cached(path)
        expected = self._clock.expected(path)
        started = time.perf_counter()
        self._loading = True
        for part in self.inputs:
            part.setEnabled(False)
        self.progress_panel.bar.setValue(0)
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while thread.is_alive():
                seconds = time.perf_counter() - started
                self.progress_panel.say(
                    (f"Converting {role.lower()} '{name}' (FBX)…" if through_blender else f"Loading {role.lower()} '{name}'…") + f"  ({seconds:.0f} s)"
                )
                self.progress_panel.bar.setValue(10 * LoadClock.percent(started, expected))
                QApplication.processEvents()
                thread.join(0.01)
        finally:
            self._loading = False
            for part in self.inputs:
                part.setEnabled(True)
            loaded = "character" in result
            self.progress_panel.bar.setValue(0)
            self.progress_panel.say("Ready" if loaded else f"'{name}' could not be loaded. See the log.", "ready" if loaded else "error")
        self._clock.learn(path, not through_blender, time.perf_counter() - started)
        if self._closed:
            return
        if "character" not in result:
            self.write_log(f"ERROR: {role} '{name}' could not be loaded: {result.get('error')}")
            self.status.setText(f"'{name}' could not be loaded. See the log.")
            return
        self.set_character(slot, result["character"])
        self.rebuild()
        if slot == 0:
            self.scan_source_folder()

    def closeEvent(self, event) -> None:
        self._closed = True
        self._scan_id += 1
        super().closeEvent(event)

    # ------------------------------------------- animations in the source's folder

    def scan_source_folder(self) -> None:
        """Looks for more animations of the source: other files in its folder that have the same bones.

        Reading a file can take seconds (FBX goes through Blender), so it happens on a worker thread; tick() puts what
        it finds into the list. Loading another source abandons a scan that is still running.
        """
        self._scan_id += 1
        self._scan = None
        self.update_animations_heading()
        source = self.session.source
        if source is None or not source.path or not self.folder_box.isChecked():
            return
        target = self.session.target
        paths = sibling_files(source.path, READ_EXTENSIONS, (target.path,) if target and target.path else ())
        if not paths:
            return
        scan_id = self._scan_id
        self._scan = {
            "id": scan_id, "source": source, "total": len(paths), "done": 0, "added": 0, "skipped": [], "folder": os.path.dirname(source.path),
            "pending": list(paths), "started": time.perf_counter(), "expected": self._clock.expected(paths[0]), "cached": fbx_is_cached(paths[0]),
        }
        taken = {animation.name for animation in source.animations}

        def work() -> None:
            for path in paths:
                if scan_id != self._scan_id:
                    return
                try:
                    found, notes = read_animation_file(source, path, taken, same_skeleton_only=True)
                except Exception as error:
                    found, notes = [], [f"'{os.path.basename(path)}' could not be read ({error})."]
                taken.update(animation.name for animation in found)
                self._scan_results.put((scan_id, source, found, [] if found else notes))

        threading.Thread(target=work, daemon=True).start()
        self.add_pending_rows()
        self.filter_animations()
        self.update_animations_heading()

    def add_pending_rows(self) -> None:
        """One greyed row per file of the folder that is not read yet, each with a small gauge at its right end.

        They stand below the animations, in the order the files are read, so a row of the list is still the index of
        an animation.
        """
        scan = self._scan
        if scan is None or scan["source"] is not self.session.source:
            return
        for path in scan["pending"]:
            item = QListWidgetItem(os.path.splitext(os.path.basename(path))[0])
            item.setFlags(Qt.ItemFlag.NoItemFlags)  # cannot be clicked or selected yet
            item.setForeground(QColor("#8b8f98"))
            item.setToolTip(f"Waiting to be read: {os.path.basename(path)}")
            self.animation_list.addItem(item)
            holder = QWidget()
            holder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            holder.setStyleSheet("background: transparent;")
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 12, 0)
            row.addStretch(1)
            gauge = QProgressBar()
            gauge.setRange(0, 100)
            gauge.setTextVisible(False)
            gauge.setFixedSize(76, 6)
            gauge.setStyleSheet(GAUGE_STYLE)
            row.addWidget(gauge)
            self.animation_list.setItemWidget(item, holder)

    def pending_gauge(self) -> QProgressBar | None:
        """The gauge of the file that is being read now: the first row below the animations."""
        scan, source = self._scan, self.session.source
        if scan is None or source is None or scan["source"] is not source or not scan["pending"]:
            return None
        item = self.animation_list.item(len(source.animations))
        holder = self.animation_list.itemWidget(item) if item else None
        return holder.findChild(QProgressBar) if holder else None

    def remove_pending_rows(self) -> None:
        source = self.session.source
        first = len(source.animations) if source else 0
        while self.animation_list.count() > first:
            item = self.animation_list.item(self.animation_list.count() - 1)
            self.animation_list.removeItemWidget(item)
            self.animation_list.takeItem(self.animation_list.count() - 1)

    def stop_folder_scan(self) -> None:
        """Abandons a running scan. Animations that are already in the list stay."""
        self._scan_id += 1
        if self._scan is not None:
            if self._scan["source"] is self.session.source:
                self.remove_pending_rows()
            self._scan = None
            self.update_animations_heading()

    def collect_scanned_animations(self) -> None:
        """Called from tick(): takes over what the folder scan has read so far."""
        changed = False
        while True:
            try:
                scan_id, source, found, notes = self._scan_results.get_nowait()
            except queue.Empty:
                break
            scan = self._scan
            if scan is None or scan_id != scan["id"] or source is not self.session.source:
                continue
            scan["done"] += 1
            scan["skipped"] += notes
            # the row of the file that was just read makes room for its animations (or goes, if it has none for this source)
            row = len(source.animations)
            placeholder = self.animation_list.item(row)
            if placeholder is not None:
                self.animation_list.removeItemWidget(placeholder)
                self.animation_list.takeItem(row)
            path = scan["pending"].pop(0)
            self._clock.learn(path, scan["cached"], time.perf_counter() - scan["started"])
            if scan["pending"]:
                scan["started"] = time.perf_counter()
                scan["expected"] = self._clock.expected(scan["pending"][0])
                scan["cached"] = fbx_is_cached(scan["pending"][0])
            for animation in found:
                source.animations.append(animation)
                self.animation_list.insertItem(len(source.animations) - 1, animation.name)
                length = animation.num_frames / animation.fps if animation.fps > 0 else 0.0
                self.animation_list.item(len(source.animations) - 1).setToolTip(f"{animation.num_frames} frames, {animation.fps:g} fps, {length:.2f} s")
                scan["added"] += 1
            changed = True
            if scan["done"] < scan["total"]:
                self.update_animations_heading()
            else:
                self.write_log(
                    f"Folder '{scan['folder']}': {scan['added']} more animations with the same bones were added to the list"
                    + (f", {len(scan['skipped'])} files were left out:" if scan["skipped"] else ".")
                )
                for note in scan["skipped"][:20]:
                    self.write_log("   " + note)
                if len(scan["skipped"]) > 20:
                    self.write_log(f"   ... and {len(scan['skipped']) - 20} more.")
                self._scan = None
                self.update_animations_heading()
        if changed:
            self.filter_animations()
        gauge = self.pending_gauge()
        if gauge is not None:
            gauge.setValue(LoadClock.percent(self._scan["started"], self._scan["expected"]))
            item = self.animation_list.item(len(self.session.source.animations))
            item.setToolTip(f"Being read now: {os.path.basename(self._scan['pending'][0])}")

    def set_character(self, slot: int, character: Character | None) -> None:
        if slot == 0:
            self.stop_folder_scan()
        if slot == 0:
            self.session.source = character
            self.session.source_manual = None
        else:
            self.session.target = character
            self.session.target_manual = None
        self.path_edits[slot].setText(character.path if character else "")
        self.clear_buttons[slot].setEnabled(character is not None)
        self.bone_panels[slot].set_bone_names(character.skeleton.names if character else [])
        self.history.rebase(f"bones{slot}")  # picks made for another character mean nothing to this one
        self.viewport.set_character(slot, character)
        if slot == 0:
            self.refresh_animation_list()

    def open_from_studio(self) -> None:
        """Opens what was picked in Actorsmith Studio's lists: a motion as the source, a character as the target."""
        if self._loading or self._building or QApplication.activeModalWidget() is not None:
            return
        wanted = studio_link.receive()
        if wanted:
            self.load(0 if wanted[0] == "motion" else 1, wanted[1])

    def clear_character(self, slot: int) -> None:
        """Empties the source or the target slot. Nothing on disk changes."""
        character = self.session.source if slot == 0 else self.session.target
        if character is None:
            return
        self.set_character(slot, None)
        self.write_log(f"{'Source' if slot == 0 else 'Target'} '{character.name}' was removed from the window.")
        self.rebuild()

    def swap(self) -> None:
        source, target = self.session.source, self.session.target
        self.set_character(0, target)
        self.set_character(1, source)
        self.rebuild()
        self.scan_source_folder()

    def refresh_animation_list(self, keep: str | None = None) -> None:
        self.animation_list.blockSignals(True)
        self.animation_list.clear()
        source = self.session.source
        if source:
            for animation in source.animations:
                self.animation_list.addItem(animation.name)
                length = animation.num_frames / animation.fps if animation.fps > 0 else 0.0
                self.animation_list.item(self.animation_list.count() - 1).setToolTip(f"{animation.num_frames} frames, {animation.fps:g} fps, {length:.2f} s")
            self.add_pending_rows()
        self.animation_list.blockSignals(False)
        self.update_animations_heading()
        self.filter_animations()
        self.current = None
        self.cache = None
        # A freshly loaded character stands in its reference pose; an animation plays once it is clicked in the list.
        row = next((i for i, animation in enumerate(source.animations) if animation.name == keep), -1) if source and keep else -1
        if row < 0 and source and len(source.animations) == 1:
            row = 0  # nothing to choose: it is selected, so it can be retargeted right away
        if row >= 0:
            self.animation_list.setCurrentRow(row)
        else:
            self.animation_list.setCurrentRow(-1)
            self.animation_label.setText("")
            self.animation_label.hide()
            self.play_time = 0.0
        self.update_export_button()

    def update_animations_heading(self) -> None:
        source = self.session.source
        name = source.name if source else "the source"
        scan = self._scan
        reading = f"   Reading the folder: {scan['done']} of {scan['total']} files..." if scan else ""
        self.animations_heading.setText(f"Animations of {name}   (click one to play it, select the ones to retarget){reading}")
        self.animations_heading.setToolTip(self.animations_heading.text())

    def filter_animations(self) -> None:
        """The search box: animations whose name does not contain the text are hidden (and not retargeted)."""
        wanted = self.search_edit.text().strip().lower()
        for row in range(self.animation_list.count()):
            item = self.animation_list.item(row)
            hidden = bool(wanted) and wanted not in item.text().lower()
            item.setHidden(hidden)
            if hidden:
                item.setSelected(False)
        self.update_export_button()

    def add_animations(self) -> None:
        if not self.session.source:
            self.write_log("Pick a source character first.")
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Animation Files", self.settings.value("last_folder", ""), FILE_FILTER)
        if not paths:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for path in paths:
                try:
                    for note in add_animation_file(self.session.source, path):
                        self.write_log(note)
                except Exception as error:
                    self.write_log(f"ERROR: '{os.path.basename(path)}' could not be loaded: {error}")
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh_animation_list(self.current.name if self.current else None)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if self._loading:
            return
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.toLocalFile().lower().endswith(READ_EXTENSIONS)]
        for path in paths[:2]:
            # fill the source first, then the target; with both set, a dropped file replaces the target
            slot = 0 if self.session.source is None else 1
            self.load(slot, path)

    # ---------------------------------------------------------------- build

    def options_changed(self) -> None:
        for name, box in self.option_boxes.items():
            setattr(self.session.options, name, box.isChecked())
        self.rebuild()

    def transforms_changed(self) -> None:
        for slot, spins in enumerate(self.transform_spins):
            values = [spin.value() for spin in spins]
            self.viewport.set_user_transform(slot, values[0:3], values[3:6], values[6])

    def bones_changed(self, panel: BonePanel, toggled_on: bool) -> None:
        slot = self.bone_panels.index(panel)
        if toggled_on:
            # fill in whatever the detection found, so only the wrong ones need changing
            info = self.session.source_info if slot == 0 else self.session.target_info
            panel.fill(manual_bones_from_definition(info.definition))
        manual = panel.manual_bones()
        if slot == 0:
            self.session.source_manual = manual
        else:
            self.session.target_manual = manual
        self.history.touch(f"{panel.role} Bones")
        self.rebuild()

    def rebuild(self) -> None:
        """Runs detection and builds the retargeter again, then refreshes the preview."""
        if self._building:
            return
        self._building = True
        try:
            session = self.session
            self.cache = None
            if session.source is None or session.target is None:
                session.retargeter = None
                self.status.setText("Pick a source character and a target character.")
            else:
                self.write_log("-" * 60)
                ok = session.build()
                self.write_log("\n".join(session.messages))
                if ok:
                    self.status.setText(
                        f"Ready: {session.retargeter.num_mapped_chains} chains mapped"
                        + (f", {len(session.retargeter.unmapped_target_chains)} target chains unmapped." if session.retargeter.unmapped_target_chains else ".")
                    )
                else:
                    self.status.setText("The retarget could not be set up. See the log below; picking the bones by hand usually fixes it.")
            self.update_layout()
            self.prepare_animation()
            self.update_export_button()
        except Exception:
            self.write_log("ERROR: " + traceback.format_exc())
        finally:
            self._building = False

    def update_layout(self) -> None:
        """Places the two characters side by side: source on the left, target on the right."""
        session = self.session
        heights = [rest_height(character) if character else 0.0 for character in (session.source, session.target)]
        base = heights[0] or heights[1] or 1.0
        for slot, character in enumerate((session.source, session.target)):
            if character is None:
                continue
            height = heights[slot] or 1.0
            ratio = height / base
            # Same scale for both, so a taller character looks taller. Unless the sizes are further apart than a child
            # and an adult: then the files use different units, or one is a giant, and each is shown at the same height
            # so that both fit in the view.
            scale = 1.0 / base if 0.6 < ratio < 1.0 / 0.6 else 1.0 / height
            info = session.source_info if slot == 0 else session.target_info
            skeleton = character.skeleton
            pelvis = skeleton.index(info.definition.pelvis) if info.definition else -1
            positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
            centre_x = positions[pelvis, 0] if pelvis >= 0 else float(positions[:, 0].mean())
            both = session.source is not None and session.target is not None
            offset = (-0.5 if slot == 0 else 0.5) * SPACING if both else 0.0
            self.viewport.set_layout(slot, scale, offset, centre_x, pelvis, positions[pelvis] if pelvis >= 0 else np.zeros(3))
        self.view_changed()

    # ------------------------------------------------------------- playback

    def animation_clicked(self, row: int) -> None:
        source = self.session.source
        self.current = source.animations[row] if source and 0 <= row < len(source.animations) else None
        self.play_time = 0.0
        self.animation_label.setText(self.current.name if self.current else "")
        self.animation_label.setVisible(self.current is not None)
        self.prepare_animation()

    def show_reference_pose(self) -> None:
        """Back to the pose both characters stand in after loading. The selection for retargeting stays as it is."""
        if self.animation_list.currentRow() >= 0:
            # no row is current afterwards, so a click on the same animation plays it again
            self.animation_list.setCurrentRow(-1, QItemSelectionModel.SelectionFlag.NoUpdate)
        if self.current is not None:
            self.animation_clicked(-1)

    def prepare_animation(self) -> None:
        """Computes every frame of the current animation for both characters, so playback only has to show them."""
        session = self.session
        self.cache = None
        source, target = session.source, session.target
        animation = self.current
        cache: dict = {}
        if source is not None:
            if animation is not None:
                t, r, s = animation.t, animation.r, animation.s
            else:
                pose_r = session.retargeter.source_pose_r if session.retargeter else source.skeleton.ref_r
                t, r, s = source.skeleton.ref_t[None], pose_r[None], source.skeleton.ref_s[None]
            if session.retargeter is not None:
                result = session.retargeter.retarget(t, r, s, animation.fps if animation is not None and animation.fps > 0 else 30.0)
                cache["source"] = (result["source_pos"], result["source_rot"], result["source_scale"])
                frames = result["pos"].shape[0]
                cache["target"] = (result["pos"], result["rot"], np.broadcast_to(session.retargeter.target_pose_scale, (frames,) + session.retargeter.target_pose_scale.shape))
            else:
                cache["source"] = forward_kinematics(source.skeleton, r, t, s)
        if target is not None and "target" not in cache:
            pos, rot, scale = forward_kinematics(target.skeleton, target.skeleton.ref_r)
            cache["target"] = (pos[None], rot[None], scale[None])
        self.cache = cache
        for slot, key in enumerate(("source", "target")):
            self.viewport.set_trail(slot, cache[key][0] if key in cache else None)
        frames = animation.num_frames if animation is not None else 1
        self.slider.setRange(0, max(frames - 1, 0))
        self.show_frame(self.current_frame())

    def current_frame(self) -> int:
        if self.current is None or self.current.num_frames < 2:
            return 0
        return int(round(self.play_time * self.current.fps)) % self.current.num_frames

    def show_frame(self, frame: int) -> None:
        if not self.cache:
            return
        for slot, key in enumerate(("source", "target")):
            if key in self.cache:
                pos, rot, scale = self.cache[key]
                index = min(frame, pos.shape[0] - 1)
                self.viewport.set_pose(slot, pos[index], rot[index], scale[index], index)
        total = self.current.num_frames if self.current else 1
        if not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(frame)
            self.slider.blockSignals(False)
        fps = self.current.fps if self.current and self.current.fps > 0 else 30.0
        self.frame_label.setText(f"{frame + 1} / {total}    {frame / fps:5.2f} s")

    def tick(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._last_tick
        self._last_tick = now
        self.gizmo.refresh()
        self.collect_scanned_animations()
        if not self.playing or self.current is None or self.current.num_frames < 2 or self.slider.isSliderDown():
            return
        length = self.current.num_frames / self.current.fps
        self.play_time += min(elapsed, 0.5) * self.speed * self.direction
        if not 0.0 <= self.play_time < length:
            if self.loop_box.isChecked():
                self.play_time %= length
            else:
                self.seek(self.current.num_frames - 1 if self.direction > 0 else 0)
                self.toggle_play(self.direction)
                return
        self.show_frame(self.current_frame())

    def toggle_play(self, direction: int = 1) -> None:
        """Play in a direction (1 forward, -1 backwards); the button of the direction that is playing pauses."""
        if self.playing and direction == self.direction:
            self.playing = False
        else:
            self.playing, self.direction = True, direction
            if self.current is not None and not self.loop_box.isChecked():  # at the end: start over
                last = self.current.num_frames - 1
                if direction > 0 and self.current_frame() >= last:
                    self.play_time = 0.0
                elif direction < 0 and self.current_frame() <= 0:
                    self.play_time = last / self.current.fps
        self.play_button.setIcon(transport_icon("pause" if self.playing and self.direction > 0 else "play"))
        self.reverse_button.setIcon(transport_icon("pause" if self.playing and self.direction < 0 else "reverse"))

    def seek(self, frame: int) -> None:
        if self.current is not None:
            self.scrub(max(0, min(frame, self.current.num_frames - 1)))

    def step(self, delta: int) -> None:
        if self.playing:
            self.toggle_play(self.direction)
        self.seek(self.current_frame() + delta)

    def scrub(self, frame: int) -> None:
        if self.current is not None:
            self.play_time = frame / self.current.fps
            self.show_frame(frame)

    def view_changed(self) -> None:
        self.viewport.stay_in_place = self.stay_box.isChecked()
        self.viewport.show_bones = self.bones_box.isChecked()
        self.viewport.show_mesh = self.mesh_box.isChecked()
        self.viewport.show_grid = self.grid_box.isChecked()
        self.viewport.show_trail = self.trail_box.isChecked()
        self.viewport.set_follow(self.follow_box.isChecked())
        layout = self.view_layout.currentData()
        if self.viewport.layout != layout:
            self.viewport.set_view_layout(layout)
        self.settings.setValue("view_follow", "true" if self.follow_box.isChecked() else "false")
        self.settings.setValue("view_layout", layout)
        self.viewport.update()

    # --------------------------------------------------------------- export

    def selected_animations(self) -> list[Animation]:
        source = self.session.source
        if not source:
            return []
        rows = sorted({index.row() for index in self.animation_list.selectedIndexes()})
        return [source.animations[row] for row in rows if row < len(source.animations) and not self.animation_list.item(row).isHidden()]

    def update_export_button(self) -> None:
        count = len(self.selected_animations())
        self.export_button.setText(f"Retarget {count} Animation{'s' if count != 1 else ''}...")
        self.export_button.setEnabled(count > 0 and self.session.retargeter is not None)

    def export(self) -> None:
        animations = self.selected_animations()
        session = self.session
        if not animations or session.retargeter is None:
            return
        options = session.options
        folder = self.output_folder()
        write_format = default_write_format(session.target)
        if write_format == "fbx" and not find_blender():
            write_format = "glb"
        dialog = ExportDialog(self, len(animations), folder, options.prefix, options.suffix, write_format)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder = dialog.folder_edit.text().strip()
        if not folder:
            return
        options.prefix = dialog.prefix_edit.text()
        options.suffix = dialog.suffix_edit.text()
        options.samples_per_animation = self.samples_spin.value()
        options.tolerance_degrees = self.tolerance_spin.value()
        write_format = dialog.format_combo.currentData()
        self.settings.setValue("output_folder", folder)

        progress = QProgressDialog("Retargeting...", "", 0, 1000, self)
        progress.setWindowTitle("Retargeting")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        progress.setMinimumDuration(0)
        progress.setMinimumWidth(460)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        theme.dark_title_bar(progress)
        progress.setValue(0)
        progress.show()

        # The work runs on its own thread so the window keeps drawing: writing an FBX waits for Blender for seconds.
        state = {"done": 0, "total": 1, "text": "Retargeting...", "report": None, "error": None, "step_started": time.perf_counter()}

        def step(done: int, total: int, text: str) -> None:
            state.update(done=done, total=max(total, 1), text=text, step_started=time.perf_counter())

        values = [spin.value() for spin in self.transform_spins[1]]
        view_scale = self.viewport.actors[1].scale or 1.0
        session.options.apply_target_transform = self.save_transform_box.isChecked()
        session.options.target_location = tuple(value / view_scale for value in values[0:3])  # preview units -> the target's units
        session.options.target_rotation = tuple(values[3:6])
        session.options.target_scale = values[6]

        def work() -> None:
            try:
                state["report"] = session.export(animations, folder, write_format, step)
            except Exception:
                state["error"] = traceback.format_exc()

        was_playing = self.playing
        self.playing = False
        self._building = True  # nothing may rebuild the retargeter while the worker uses it
        started = time.perf_counter()
        shown = 0.0
        try:
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            while worker.is_alive():
                # A step gives no news while it runs, so the bar creeps towards the end of the step (never past it).
                running = time.perf_counter() - state["step_started"]
                fraction = (state["done"] + min(0.9, running / (running + 6.0))) / state["total"]
                shown = max(shown, min(fraction, 1.0))
                progress.setValue(int(shown * 1000))
                self.progress_panel.bar.setValue(int(shown * 1000))
                self.progress_panel.say(f"{state['text']}  ({time.perf_counter() - started:.0f} s)")
                progress.setLabelText(f"{state['text']}\nStep {min(state['done'] + 1, state['total'])} of {state['total']}   -   {time.perf_counter() - started:.0f} s")
                QApplication.processEvents()
                worker.join(0.03)
            progress.setValue(1000)
            if state["error"]:
                self.write_log("ERROR: " + state["error"])
                self.status.setText("The export failed. See the log below.")
                return
            report = state["report"]
            self.write_log("=" * 60)
            self.write_log(report.to_string(options.tolerance_degrees))
            if report.success:
                self.status.setText(
                    f"Exported {len(report.exported_files)} animations to '{folder}'."
                    + (f" Largest error {report.max_error_degrees:.3f} deg." if report.chain_errors else "")
                )
            else:
                self.status.setText("The export failed. See the log below.")
        except Exception:
            self.write_log("ERROR: " + traceback.format_exc())
        finally:
            self._building = False
            progress.close()
            self.playing = was_playing
            ok = state["report"] is not None and state["report"].success
            self.progress_panel.bar.setValue(1000 if ok else 0)
            self.progress_panel.say(f"Done  ({time.perf_counter() - started:.0f} s)" if ok else "The export failed. See the log.", "ok" if ok else "error")


def run(paths: list[str] | None = None, screenshot: str | None = None) -> int:
    configure_surface_format()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.apply(app)
    icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
    if os.path.isfile(icon):
        app.setWindowIcon(QIcon(icon))
    window = MainWindow()
    theme.dark_title_bar(window)
    window.show()
    for slot, path in enumerate((paths or [])[:2]):
        window.load(slot, path)
    if window._closed:  # closed while a file was still loading
        return 0
    if screenshot:
        # used for testing: show a pose from the middle of the first animation, save the window as an image and quit
        def grab() -> None:
            window.playing = False
            if window.current is None and window.animation_list.count() > 0 and not os.environ.get("OCR_SCREENSHOT_REST"):
                window.animation_list.setCurrentRow(0)
            if window.current is not None:
                window.scrub(window.current.num_frames // 3)
            app.processEvents()
            window.grab().save(screenshot)
            app.quit()

        QTimer.singleShot(900, grab)
    return app.exec()
