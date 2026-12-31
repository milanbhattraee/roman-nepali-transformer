#!/usr/bin/env python3
"""Draw the app icon as packaging/icon.icns and packaging/icon.ico."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen" if os.name != "nt" else "windows")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter  # noqa: E402

app = QGuiApplication([])
image = QImage(1024, 1024, QImage.Format.Format_ARGB32)
image.fill(Qt.GlobalColor.transparent)
painter = QPainter(image)
painter.setRenderHint(QPainter.RenderHint.Antialiasing)
painter.setPen(Qt.PenStyle.NoPen)
painter.setBrush(QColor("#c8102e"))
painter.drawRoundedRect(96, 96, 832, 832, 190, 190)
painter.setPen(QColor("white"))
font = QFont(["Kohinoor Devanagari", "Nirmala UI", "Mangal"])
font.setPixelSize(500)
font.setBold(True)
painter.setFont(font)
painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "ने")
painter.end()
folder = Path(__file__).parent
for name, size in (("icon.icns", 1024), ("icon.ico", 256)):
    scaled = image.scaled(size, size, mode=Qt.TransformationMode.SmoothTransformation)
    if not scaled.save(str(folder / name)):
        raise SystemExit(f"Could not write {name}")
