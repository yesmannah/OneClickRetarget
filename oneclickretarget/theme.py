"""The dark look of the window, modelled on the Unreal editor: near-black panels, light grey text, a blue accent."""
from __future__ import annotations

import os
import sys
import tempfile

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

WINDOW = "#151515"
PANEL = "#242424"
HEADER = "#2f2f2f"
INPUT = "#0f0f0f"
BORDER = "#383838"
SEPARATOR = "#151515"
TEXT = "#c8c8c8"
DIM = "#808080"
DISABLED = "#5a5a5a"
HOVER = "#3a3a3a"
ACCENT = "#0070e0"
ACCENT_HOVER = "#1a85f0"


def _icon(name: str, folder: str, points: list[tuple[float, float]], colour: str, width: float) -> str:
    """Draws a small line icon (a tick, a chevron) and returns its path in the form a style sheet wants."""
    size = 32  # drawn at twice the shown size so it stays sharp on scaled screens
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(colour))
    pen.setWidthF(width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline([QPointF(x * size, y * size) for x, y in points])
    painter.end()
    path = os.path.join(folder, name + ".png")
    pixmap.save(path)
    return path.replace("\\", "/")


def style_sheet() -> str:
    folder = os.path.join(tempfile.gettempdir(), "OneClickRetargetTheme")
    os.makedirs(folder, exist_ok=True)
    tick = [(0.24, 0.52), (0.43, 0.70), (0.76, 0.30)]
    chevron = [(0.25, 0.38), (0.5, 0.64), (0.75, 0.38)]
    check = _icon("check", folder, tick, "#ffffff", 4.0)
    check_off = _icon("check_disabled", folder, tick, "#9a9a9a", 4.0)
    down = _icon("down", folder, chevron, TEXT, 3.2)
    down_off = _icon("down_disabled", folder, chevron, DISABLED, 3.2)
    return f"""
QWidget {{ background: {PANEL}; color: {TEXT}; }}
/* Windows gives these a font of their own, on a Korean one Malgun Gothic */
QAbstractItemView, QMenu, QMenuBar, QMessageBox, QStatusBar, QToolTip {{ font-family: "Segoe UI"; font-size: 9pt; }}
QMainWindow, QDialog, QSplitter {{ background: {WINDOW}; }}
QSplitter::handle {{ background: {WINDOW}; }}
QSplitter::handle:horizontal {{ width: 4px; }}
QSplitter::handle:vertical {{ height: 4px; }}
QToolTip {{ background: #101010; color: #e0e0e0; border: 1px solid #4a4a4a; padding: 4px 6px; }}
QLabel {{ background: transparent; }}
QLabel:disabled {{ color: {DISABLED}; }}
QLabel#heading {{ color: #e0e0e0; font-weight: 600; padding: 6px 2px 2px 2px; }}
QLabel#dim {{ color: {DIM}; }}
QLabel#listHeader {{ background: {HEADER}; color: {TEXT}; padding: 5px 10px; border-bottom: 1px solid {SEPARATOR}; }}

#details {{ background: {PANEL}; }}
QToolButton#category {{ background: {HEADER}; color: #e6e6e6; font-weight: 600; border: none; border-bottom: 1px solid {SEPARATOR};
    padding: 5px 5px; text-align: left; }}
QToolButton#category:hover {{ background: #3a3a3a; }}
QToolButton#group {{ background: transparent; color: {TEXT}; border: none; padding: 0px; text-align: left; }}
QToolButton#group:hover {{ color: #ffffff; }}
QFrame#row {{ background: {PANEL}; border: none; border-bottom: 1px solid #1b1b1b; }}
QFrame#row:hover {{ background: #2a2a2a; }}

QLineEdit, QComboBox, QAbstractSpinBox, QTextEdit, QListWidget {{ background: {INPUT}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 3px; selection-background-color: {ACCENT}; selection-color: #ffffff; }}
QLineEdit, QAbstractSpinBox {{ padding: 3px 6px; min-height: 16px; }}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: #5a5a5a; }}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{ color: {DISABLED}; background: #1b1b1b; border-color: #2c2c2c; }}
QLineEdit#search {{ border-radius: 11px; padding: 3px 10px; }}
QAbstractSpinBox[axis="X"] {{ border-left: 3px solid #b23a30; }}
QAbstractSpinBox[axis="Y"] {{ border-left: 3px solid #4f9a2c; }}
QAbstractSpinBox[axis="Z"] {{ border-left: 3px solid #2c6fc0; }}

QComboBox {{ padding: 3px 8px; min-height: 16px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({down}); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url({down_off}); }}
QComboBox QAbstractItemView {{ background: #1a1a1a; color: {TEXT}; border: 1px solid #4a4a4a; outline: none;
    selection-background-color: {ACCENT}; selection-color: #ffffff; }}

QCheckBox {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid #4f4f4f; border-radius: 3px; background: {INPUT}; }}
QCheckBox::indicator:hover {{ border-color: #7a7a7a; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({check}); }}
QCheckBox::indicator:disabled {{ background: #1b1b1b; border-color: #2c2c2c; }}
QCheckBox::indicator:checked:disabled {{ background: #3a3a3a; border-color: #3a3a3a; image: url({check_off}); }}

QPushButton {{ background: #383838; color: #e0e0e0; border: 1px solid #1a1a1a; border-radius: 3px; padding: 5px 12px; }}
QPushButton:hover {{ background: #4a4a4a; }}
QPushButton:pressed {{ background: #2a2a2a; }}
QPushButton:disabled {{ background: #2c2c2c; color: {DISABLED}; }}
QPushButton#primary {{ background: {ACCENT}; color: #ffffff; border: 1px solid #005bb8; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:pressed {{ background: #005bb8; }}
QPushButton#primary:disabled {{ background: #26384d; color: #7c8794; border-color: #1f2d3d; }}
QPushButton#small {{ padding: 3px 8px; }}

QListWidget {{ border-radius: 0px; border: 1px solid {SEPARATOR}; background: #1a1a1a; alternate-background-color: #1e1e1e; outline: none; }}
QListWidget::item {{ padding: 7px 10px; border: none; }}
QListWidget::item:hover {{ background: #2c2c2c; }}
QListWidget::item:selected {{ background: {ACCENT}; color: #ffffff; }}

QTextEdit {{ background: #1a1a1a; border: 1px solid {SEPARATOR}; border-radius: 0px; padding: 4px; }}

QScrollArea {{ border: none; background: {PANEL}; }}
QScrollBar:vertical {{ background: {WINDOW}; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: {WINDOW}; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: #575757; border-radius: 4px; margin: 1px; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: #808080; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSlider {{ background: transparent; min-height: 18px; }}
QSlider::groove:horizontal {{ height: 4px; background: #101010; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: #4a4a4a; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #e6e6e6; width: 10px; height: 10px; margin: -3px 0; border-radius: 5px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; }}

QWidget#transport {{ background: #1a1a1a; }}
QProgressBar {{ background: {INPUT}; border: 1px solid {BORDER}; border-radius: 3px; text-align: center; color: {TEXT}; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}

QToolButton#category, QToolButton#group {{ qproperty-iconSize: 14px 12px; }}
QWidget#progressPanel {{ background: {PANEL}; }}
QProgressBar#progressBar {{ background: {INPUT}; border: none; border-radius: 0px; }}
QProgressBar#progressBar::chunk {{ background: {ACCENT}; border-radius: 0px; }}
QPushButton#play {{ padding: 0px; border-color: #1a1a1a; }}
QLabel#note {{ color: {DIM}; font-size: 8pt; }}
QLabel#panelTitle {{ color: #e6e6e6; font-weight: 600; }}
QWidget#logHeader {{ background: {HEADER}; border-bottom: 1px solid {SEPARATOR}; }}
QTextEdit#log {{ background: #1a1a1a; color: {TEXT}; border: none; padding: 4px 6px; font-family: "Segoe UI"; font-size: 9pt; }}
QPushButton#logClear {{ padding: 1px 8px; min-height: 16px; }}

QWidget#commandBar {{ background: #1c1c1c; border-bottom: 1px solid {SEPARATOR}; }}
QWidget#commandHead {{ background: transparent; }}
QToolButton#command {{ background: transparent; color: #d8d8d8; border: 1px solid transparent; border-radius: 3px; padding: 2px 3px; font-size: 10pt; }}
QToolButton#command:hover {{ background: {HOVER}; }}
QToolButton#command:pressed {{ background: #2a2a2a; }}
QToolButton#command:disabled {{ color: {DISABLED}; }}
QToolButton#commandPrimary {{ background: {ACCENT}; color: #ffffff; border: 1px solid #005bb8; border-radius: 3px; padding: 2px 3px 2px 7px; font-size: 10pt; font-weight: 600; }}
QToolButton#commandPrimary:hover {{ background: {ACCENT_HOVER}; }}
QToolButton#commandPrimary:disabled {{ background: #26384d; color: #7c8794; border-color: #1f2d3d; }}
QLabel#brand {{ color: #f0f0f0; font-size: 12pt; font-weight: 600; }}
QLabel#tagline {{ color: {DIM}; font-size: 7pt; }}

QWidget#viewHeader {{ background: #1c1c1c; border-bottom: 1px solid {SEPARATOR}; }}
QLabel#viewTitle {{ color: #e6e6e6; font-weight: 600; padding: 0px 6px; border-bottom: 2px solid {ACCENT}; }}
QPushButton#toggle {{ background: #2c2c2c; color: #cfcfcf; border: 1px solid #1a1a1a; border-radius: 3px; padding: 3px 8px; }}
QPushButton#toggle:hover {{ background: #3a3a3a; }}
QPushButton#toggle:checked {{ background: {ACCENT}; color: #ffffff; border-color: #005bb8; }}
QPushButton#toggle:checked:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#toggle:disabled {{ background: #242424; color: {DISABLED}; }}
"""


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont("Segoe UI", 9)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)
    palette = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, PANEL), (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Base, INPUT),
        (QPalette.ColorRole.AlternateBase, "#1e1e1e"), (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, "#383838"),
        (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, ACCENT), (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, "#101010"), (QPalette.ColorRole.ToolTipText, "#e0e0e0"), (QPalette.ColorRole.PlaceholderText, "#6a6a6a"),
    ):
        palette.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(DISABLED))
    app.setPalette(palette)
    app.setStyleSheet(style_sheet())


def dark_title_bar(window: QWidget) -> None:
    """Windows only: asks for the dark window frame, so the title bar matches the rest."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        value = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(window.winId()), 20, ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass
