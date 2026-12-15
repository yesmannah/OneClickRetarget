"""Draws the program icon and writes oneclickretarget/assets/icon.png and icon.ico.

    python tools/make_icon.py

The picture: the same pose twice, the source in orange in front and the target in blue behind it, which is what the
program does and how its viewport colours the two characters.
"""
from __future__ import annotations

import os
import struct
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen  # noqa: E402

SOURCE = "#ff9d2e"
TARGET = "#2f9bff"
BACK_TOP = "#2b3040"
BACK_BOTTOM = "#14171e"

# one pose on a 256 grid, centred on x = 0: a stride with one arm up
HEAD = (0.0, 62.0, 19.0)
BONES = (
    ((0, 92), (0, 150)),      # spine
    ((0, 100), (-34, 76)),    # arm up
    ((-34, 76), (-40, 44)),
    ((0, 100), (30, 124)),    # arm down
    ((30, 124), (44, 152)),
    ((0, 150), (-26, 184)),   # leg forward
    ((-26, 184), (-22, 222)),
    ((0, 150), (26, 180)),    # leg back
    ((26, 180), (50, 208)),
)


def figure(painter: QPainter, x: float, colour: str, outline: str | None) -> None:
    path = QPainterPath()
    for start, end in BONES:
        path.moveTo(x + start[0], start[1])
        path.lineTo(x + end[0], end[1])
    head = QRectF(x + HEAD[0] - HEAD[2], HEAD[1] - HEAD[2], 2 * HEAD[2], 2 * HEAD[2])
    passes = ([(outline, 30.0, 7.0)] if outline else []) + [(colour, 17.0, 0.0)]
    for tint, width, grow in passes:
        painter.setPen(QPen(QColor(tint), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(tint))
        painter.drawEllipse(head.adjusted(-grow, -grow, grow, grow))


def draw(size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 256.0, size / 256.0)
    back = QLinearGradient(QPointF(0, 0), QPointF(0, 256))
    back.setColorAt(0.0, QColor(BACK_TOP))
    back.setColorAt(1.0, QColor(BACK_BOTTOM))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(back)
    painter.drawRoundedRect(QRectF(4, 4, 248, 248), 58, 58)
    figure(painter, 158.0, TARGET, None)
    figure(painter, 104.0, SOURCE, "#1b1e27")
    painter.end()
    return image


def png_bytes(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data)


def dib_bytes(image: QImage) -> bytes:
    """A 32 bit bitmap as an .ico file stores it: bottom row first, height doubled, followed by an empty mask."""
    size = image.width()
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    rows = [bytes(image.constScanLine(row))[: size * 4] for row in range(size - 1, -1, -1)]
    mask_row = b"\x00" * (((size + 31) // 32) * 4)
    header = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    return header + b"".join(rows) + mask_row * size


def main() -> int:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oneclickretarget", "assets")
    os.makedirs(folder, exist_ok=True)
    draw(256).save(os.path.join(folder, "icon.png"))
    sizes = (16, 20, 24, 32, 40, 48, 64, 256)
    entries = [png_bytes(draw(size)) if size == 256 else dib_bytes(draw(size)) for size in sizes]
    offset = 6 + 16 * len(sizes)
    with open(os.path.join(folder, "icon.ico"), "wb") as handle:
        handle.write(struct.pack("<HHH", 0, 1, len(sizes)))
        for size, entry in zip(sizes, entries):
            handle.write(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(entry), offset))
            offset += len(entry)
        for entry in entries:
            handle.write(entry)
    if len(sys.argv) > 1:  # a sheet with every size, to look at
        sheet = QImage(700, 290, QImage.Format.Format_ARGB32)
        sheet.fill(QColor("#8a8f99"))
        painter = QPainter(sheet)
        painter.fillRect(350, 0, 350, 290, QColor("#f2f2f2"))
        for half in (0, 350):
            painter.drawImage(half + 10, 10, draw(256))
            y = 10
            for size in (64, 48, 32, 24, 16):
                painter.drawImage(half + 276, y, draw(size))
                y += size + 8
        painter.end()
        sheet.save(sys.argv[1])
    print("icon written to", folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
