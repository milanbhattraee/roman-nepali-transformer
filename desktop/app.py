"""Tray icon, suggestion popup, and the wiring between keyboard and backend."""
from __future__ import annotations

import html
import sys
import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QPoint, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QColor, QCursor, QDesktopServices, QFont, QGuiApplication, QIcon, QPainter, QPixmap,
)
from PySide6.QtWidgets import QApplication, QLabel, QMenu, QMessageBox, QSystemTrayIcon

from . import backend
from .session import TypingSession

if sys.platform == "win32":
    from . import windows as platform
else:
    from . import mac as platform

NAME = "Nepali Typing"


def devanagari_font(pixels: int, bold: bool = False) -> QFont:
    font = QFont(["Kohinoor Devanagari", "Nirmala UI", "Mangal"])
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font


class Popup(QLabel):
    """Shows the candidates next to the caret and never takes the focus."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setFont(devanagari_font(17))
        self.setStyleSheet("QLabel { color: #f4f6fb; padding: 7px 12px; }")
        platform.prepare_popup(int(self.winId()))

    def show_words(self, roman: str, words: list[str], caret: tuple[int, int] | None) -> None:
        cells = "&nbsp;&nbsp; ".join(
            f"<span style='color:#8f9bb3;font-size:12px'>{i}</span> "
            + (f"<b>{html.escape(w)}</b>" if i == 1 else html.escape(w))
            for i, w in enumerate(words, 1)
        )
        keep = f"<span style='color:#8f9bb3;font-size:12px'>0 {html.escape(roman)}</span>"
        self.setText(f"{cells}&nbsp;&nbsp; {keep}")
        self.adjustSize()
        if caret and sys.platform == "win32":
            self.show()
            platform.move_popup(int(self.winId()), caret[0], caret[1] + 6)
            return
        self.move(self._place(caret))
        self.show()

    def paintEvent(self, event) -> None:
        # A translucent top-level window does not draw its style sheet background.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1f2430"))
        painter.drawRoundedRect(self.rect(), 8, 8)
        painter.end()
        super().paintEvent(event)

    def _place(self, caret: tuple[int, int] | None) -> QPoint:
        anchor = QPoint(*caret) if caret else QCursor.pos()
        screen = QGuiApplication.screenAt(anchor) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        if not caret:  # the program does not reveal its caret: bottom centre
            return QPoint(area.center().x() - self.width() // 2, area.bottom() - self.height() - 40)
        x = max(area.left(), min(anchor.x(), area.right() - self.width()))
        y = anchor.y() + 6
        if y + self.height() > area.bottom():
            y = anchor.y() - self.height() - 30
        return QPoint(x, y)


class Suggester(QObject):
    """Looks words up in the background while they are being typed."""

    ready = Signal(str, list, object)
    cleared = Signal()

    def __init__(self, client: backend.Client) -> None:
        super().__init__()
        self._client = client
        self._wake = threading.Condition()
        self._job: tuple[str, str] | None = None
        self._lessons: list[tuple[str, str]] = []
        self.session: TypingSession | None = None
        threading.Thread(target=self._run, name="suggester", daemon=True).start()

    # The next three are called from the keyboard thread and must return at once.
    def changed(self, roman: str, previous: str) -> None:
        with self._wake:
            self._job = (roman, previous)
            self._wake.notify()

    def learn(self, roman: str, devanagari: str) -> None:
        with self._wake:
            self._lessons.append((roman, devanagari))
            self._wake.notify()

    def lookup(self, roman: str, previous: str) -> str | None:
        try:  # only reached when someone types faster than the background lookup
            words = self._client.suggest(roman, previous, limit=1, timeout=0.2)
        except (OSError, ValueError, backend.http.client.HTTPException):
            return None
        return words[0] if words else None

    def _run(self) -> None:
        while True:
            with self._wake:
                while self._job is None and not self._lessons:
                    self._wake.wait()
                job, self._job = self._job, None
                lessons, self._lessons = self._lessons, []
            try:
                for lesson in lessons:
                    self._client.learn(*lesson)
                if job is not None:
                    self._suggest(*job)
            except (OSError, ValueError, backend.http.client.HTTPException) as error:
                print(f"Suggestion failed: {error}", file=sys.stderr)

    def _suggest(self, roman: str, previous: str) -> None:
        if not roman:
            self.cleared.emit()
            return
        self.session.blocked = platform.focus_is_password()
        if self.session.blocked:
            self.cleared.emit()
            return
        words = self._client.suggest(roman, previous)
        self.session.show_candidates(roman, previous, words)
        caret = platform.caret_position()
        if self._job is None:  # skip when another letter has arrived meanwhile
            self.ready.emit(roman, words, caret)


def make_icon(text: str, colour: str) -> QIcon:
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor(colour))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(2, 2, 60, 60, 14, 14)
    painter.setPen(QColor("white"))
    painter.setFont(devanagari_font(34, bold=True))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, text)
    painter.end()
    return QIcon(pixmap)


class DesktopApp(QObject):
    hotkey = Signal()

    def __init__(self, port: int) -> None:
        super().__init__()
        self.client = backend.Client(port)
        self.suggester = Suggester(self.client)
        self.session = TypingSession(
            self.suggester.lookup, self.suggester.learn, self.suggester.changed
        )
        self.suggester.session = self.session
        self.popup = Popup()
        self.suggester.ready.connect(self.popup.show_words)
        self.suggester.cleared.connect(self.popup.hide)
        self.hook = platform.KeyboardHook(
            self.session.press, self.session.reset, self.hotkey.emit
        )
        self.settings = QSettings("NepaliTyping", "NepaliTyping")
        self._icons = {True: make_icon("ने", "#c8102e"), False: make_icon("EN", "#6b7280")}
        self._build_tray(port)
        self.hotkey.connect(self.toggle.toggle)
        self._permission_timer = QTimer(self, interval=1000)
        self._permission_timer.timeout.connect(self._start_hook)

    def _build_tray(self, port: int) -> None:
        self.menu = QMenu()
        self.toggle = QAction(f"Nepali typing  ({platform.HOTKEY_LABEL})", self.menu)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self._set_enabled)
        self.menu.addAction(self.toggle)
        self.menu.addSeparator()
        self._option("Type । for full stop", "convert_stops", True)
        self._option("Type digits as १२३", "convert_digits", False)
        self.menu.addSeparator()
        page = self.menu.addAction("Open converter page")
        page.triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl(f"http://{backend.HOST}:{port}/"))
        )
        self.menu.addAction("Quit").triggered.connect(QApplication.quit)
        self.tray = QSystemTrayIcon(self._icons[True])
        self.tray.setToolTip(NAME)
        self.tray.setContextMenu(self.menu)
        self.tray.show()

    def _option(self, label: str, attribute: str, default: bool) -> None:
        action = self.menu.addAction(label)
        action.setCheckable(True)

        def apply(value: bool) -> None:
            setattr(self.session, attribute, value)
            self.settings.setValue(attribute, value)

        action.setChecked(self.settings.value(attribute, default, type=bool))
        apply(action.isChecked())
        action.toggled.connect(apply)

    def _set_enabled(self, enabled: bool) -> None:
        self.session.reset()
        self.session.enabled = enabled
        self.tray.setIcon(self._icons[enabled])
        self.popup.hide()

    def start(self) -> None:
        if not platform.has_permission(ask=True):
            self.tray.setToolTip(f"{NAME}: waiting for Accessibility permission")
        self._permission_timer.start()
        self._start_hook()

    def _start_hook(self) -> None:
        if not platform.has_permission():
            return  # the timer tries again until the user has granted it
        self._permission_timer.stop()
        if not self.hook.start():
            QMessageBox.critical(None, NAME, "Could not listen to the keyboard.")
            return
        self.tray.setToolTip(NAME)
        self.tray.showMessage(
            NAME,
            "Ready. Type Roman Nepali anywhere and press Space.\n"
            f"{platform.HOTKEY_LABEL} switches it on and off.",
        )


def self_test(desktop: DesktopApp) -> int:
    """Check a packaged build without touching the keyboard: --self-test."""
    words = desktop.client.suggest("namaste", "")
    sentence = desktop.client._request(
        "POST", "/api/translate/", {"text": "ma ghar ma chu"}, 5.0
    )["translation"]
    desktop.popup.show_words("namaste", words, None)
    QApplication.processEvents()
    ok = words[0] == "नमस्ते" and sentence == "म घर मा छु" and desktop.popup.isVisible()
    return 0 if ok else 1


def main() -> int:
    sys.setswitchinterval(0.001)  # keep key presses responsive during a lookup
    app = QApplication(sys.argv)
    app.setApplicationName(NAME)
    app.setQuitOnLastWindowClosed(False)
    platform.hide_dock_icon()
    lock = QLockFile(str(Path(tempfile.gettempdir()) / "nepali-typing.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, NAME, "Nepali Typing is already running.")
        return 0
    port = backend.start_server()
    desktop = DesktopApp(port)
    desktop.client.wait_until_ready()
    if "--self-test" in sys.argv:
        return self_test(desktop)
    desktop.start()
    return app.exec()
