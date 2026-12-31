"""Windows keyboard hook (WH_KEYBOARD_LL), text injection and caret lookup."""
from __future__ import annotations

import ctypes
import threading
from ctypes import POINTER, Structure, Union, byref, c_int32, c_uint16, c_uint32, c_void_p, sizeof
from typing import Callable

from .session import Edit, Key

HOTKEY_LABEL = "Ctrl+Alt+N"

WH_KEYBOARD_LL = 13
WM_KEYDOWN, WM_SYSKEYDOWN = 0x0100, 0x0104
VK_BACK, VK_TAB, VK_RETURN = 0x08, 0x09, 0x0D
VK_SHIFT, VK_CONTROL, VK_MENU, VK_CAPITAL = 0x10, 0x11, 0x12, 0x14
VK_LWIN, VK_RWIN, VK_PACKET = 0x5B, 0x5C, 0xE7
VK_N = 0x4E
_MODIFIERS = {0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, *range(0xA0, 0xA6)}
_MOUSE_BUTTONS = (0x01, 0x02)
_NAMES = {VK_BACK: "backspace", VK_RETURN: "enter", VK_TAB: "tab"}
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 1, 2, 4
LLKHF_EXTENDED = 0x01
OUR_EVENTS = 0x4E455041  # marks events we inject, so the hook ignores them

# Fixed-width types keep these layouts right (and testable) on any system.
ULONG_PTR = ctypes.c_size_t
LRESULT = ctypes.c_ssize_t


class KBDLLHOOKSTRUCT(Structure):
    _fields_ = [
        ("vkCode", c_uint32), ("scanCode", c_uint32), ("flags", c_uint32),
        ("time", c_uint32), ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(Structure):
    _fields_ = [
        ("wVk", c_uint16), ("wScan", c_uint16), ("dwFlags", c_uint32),
        ("time", c_uint32), ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(Structure):  # only here because it sets the size of INPUT
    _fields_ = [
        ("dx", c_int32), ("dy", c_int32), ("mouseData", c_uint32),
        ("dwFlags", c_uint32), ("time", c_uint32), ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(Structure):
    _fields_ = [("type", c_uint32), ("u", _INPUTUNION)]


class RECT(Structure):
    _fields_ = [("left", c_int32), ("top", c_int32), ("right", c_int32), ("bottom", c_int32)]


class POINT(Structure):
    _fields_ = [("x", c_int32), ("y", c_int32)]


class GUITHREADINFO(Structure):
    _fields_ = [
        ("cbSize", c_uint32), ("flags", c_uint32), ("hwndActive", c_void_p),
        ("hwndFocus", c_void_p), ("hwndCapture", c_void_p), ("hwndMenuOwner", c_void_p),
        ("hwndMoveSize", c_void_p), ("hwndCaret", c_void_p), ("rcCaret", RECT),
    ]


class MSG(Structure):
    _fields_ = [
        ("hwnd", c_void_p), ("message", c_uint32), ("wParam", ctypes.c_size_t),
        ("lParam", LRESULT), ("time", c_uint32), ("pt", POINT), ("lPrivate", c_uint32),
    ]


def _load():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    hook_proc = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, ctypes.c_size_t, LRESULT)
    signatures = {
        "SetWindowsHookExW": ([ctypes.c_int, hook_proc, c_void_p, c_uint32], c_void_p),
        "CallNextHookEx": ([c_void_p, ctypes.c_int, ctypes.c_size_t, LRESULT], LRESULT),
        "GetMessageW": ([POINTER(MSG), c_void_p, c_uint32, c_uint32], ctypes.c_int),
        "SendInput": ([c_uint32, POINTER(INPUT), ctypes.c_int], c_uint32),
        "GetAsyncKeyState": ([ctypes.c_int], ctypes.c_short),
        "GetKeyState": ([ctypes.c_int], ctypes.c_short),
        "GetForegroundWindow": ([], c_void_p),
        "GetWindowThreadProcessId": ([c_void_p, c_void_p], c_uint32),
        "GetKeyboardLayout": ([c_uint32], c_void_p),
        "ToUnicodeEx": (
            [c_uint32, c_uint32, c_void_p, c_void_p, ctypes.c_int, c_uint32, c_void_p],
            ctypes.c_int,
        ),
        "GetGUIThreadInfo": ([c_uint32, POINTER(GUITHREADINFO)], ctypes.c_int),
        "ClientToScreen": ([c_void_p, POINTER(POINT)], ctypes.c_int),
        "SetWindowPos": (
            [c_void_p, c_void_p] + [ctypes.c_int] * 4 + [c_uint32], ctypes.c_int
        ),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(user32, name)
        function.argtypes, function.restype = argtypes, restype
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = c_void_p
    return user32, kernel32, hook_proc


if hasattr(ctypes, "WinDLL"):
    user32, kernel32, HOOKPROC = _load()


def has_permission(ask: bool = False) -> bool:
    return True


def hide_dock_icon() -> None:
    pass


def prepare_popup(window_id: int) -> None:
    pass


def move_popup(window_id: int, x: int, y: int) -> None:
    """Place the popup in physical pixels, without giving it the focus."""
    topmost, no_size, no_activate = c_void_p(-1), 0x0001, 0x0010
    user32.SetWindowPos(window_id, topmost, x, y, 0, 0, no_size | no_activate)


def caret_position() -> tuple[int, int] | None:
    """Bottom-left of the text caret in physical pixels, if Windows knows it."""
    info = GUITHREADINFO(cbSize=sizeof(GUITHREADINFO))
    if not user32.GetGUIThreadInfo(0, byref(info)) or not info.hwndCaret:
        return None
    point = POINT(info.rcCaret.left, info.rcCaret.bottom)
    if not user32.ClientToScreen(info.hwndCaret, byref(point)):
        return None
    return point.x, point.y


_automation = threading.local()


def focus_is_password() -> bool:
    """Ask UI Automation, which also covers fields inside web browsers."""
    try:
        client = getattr(_automation, "client", None)
        if client is None:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            module = comtypes.client.GetModule("UIAutomationCore.dll")
            client = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}", interface=module.IUIAutomation
            )
            _automation.client = client
        return bool(client.GetFocusedElement().CurrentIsPassword)
    except Exception:  # no focused element, or the program does not answer
        return False


def edit_inputs(edit: Edit, vk: int = 0, scan: int = 0, extended: bool = False) -> list[INPUT]:
    """The key events that carry out an edit, in order."""
    inputs: list[INPUT] = []

    def add(key: int, code: int, flags: int) -> None:
        for up in (0, KEYEVENTF_KEYUP):
            event = INPUT(type=INPUT_KEYBOARD)
            event.u.ki = KEYBDINPUT(key, code, flags | up, 0, OUR_EVENTS)
            inputs.append(event)

    if edit.delete:
        # An invisible character first replaces any inline auto-completion
        # (address bars, spreadsheets), so the count of backspaces is exact.
        add(0, 0x202F, KEYEVENTF_UNICODE)
        for _ in range(edit.delete + 1):
            add(VK_BACK, 0x0E, 0)
    for char in edit.text:
        add(0, ord(char), KEYEVENTF_UNICODE)
    if edit.resend:
        add(vk, scan, KEYEVENTF_EXTENDEDKEY if extended else 0)
    return inputs


class KeyboardHook:
    """Calls on_key for every key press, on its own thread.

    Windows holds back later keys until the hook returns, so an edit injected
    from inside it always lands before anything typed afterwards.
    """

    def __init__(
        self,
        on_key: Callable[[Key], Edit | None],
        on_caret_moved: Callable[[], None],
        on_hotkey: Callable[[], None],
    ) -> None:
        self._on_key = on_key
        self._on_caret_moved = on_caret_moved
        self._on_hotkey = on_hotkey
        self._window = None

    def start(self) -> bool:
        installed: list[bool] = []
        ready = threading.Event()
        threading.Thread(
            target=self._run, args=(installed, ready), name="keyboard", daemon=True
        ).start()
        ready.wait(5)
        return bool(installed and installed[0])

    def _run(self, installed: list[bool], ready: threading.Event) -> None:
        self._procedure = HOOKPROC(self._callback)  # keep a reference alive
        handle = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._procedure, kernel32.GetModuleHandleW(None), 0
        )
        installed.append(bool(handle))
        ready.set()
        message = MSG()
        while handle and user32.GetMessageW(byref(message), None, 0, 0) > 0:
            pass

    def _callback(self, code: int, wparam: int, lparam: int) -> int:
        if code == 0 and wparam in (WM_KEYDOWN, WM_SYSKEYDOWN):
            info = ctypes.cast(lparam, POINTER(KBDLLHOOKSTRUCT)).contents
            try:
                if info.dwExtraInfo != OUR_EVENTS and self._handle(info):
                    return 1
            except Exception:  # never let a bug swallow the user's keyboard
                import traceback

                traceback.print_exc()
        return user32.CallNextHookEx(None, code, wparam, lparam)

    def _handle(self, info: KBDLLHOOKSTRUCT) -> bool:
        """True swallows the key."""
        vk = info.vkCode
        # The low bit means "pressed since last asked"; polling it here avoids a
        # mouse hook, which would slow down every mouse movement.
        clicked = [user32.GetAsyncKeyState(button) & 1 for button in _MOUSE_BUTTONS]
        window = user32.GetForegroundWindow()
        if any(clicked) or window != self._window:
            self._window = window
            self._on_caret_moved()
        if vk in _MODIFIERS:
            return False

        def down(key: int) -> bool:
            return bool(user32.GetAsyncKeyState(key) & 0x8000)

        ctrl, alt = down(VK_CONTROL), down(VK_MENU)
        if vk == VK_N and ctrl and alt:
            self._on_hotkey()
            return True
        char = "" if vk in _NAMES else self._character(info, window, ctrl and alt)
        # Ctrl+Alt is also AltGr, which types ordinary characters on some layouts.
        shortcut = down(VK_LWIN) or down(VK_RWIN) or (ctrl != alt) or (ctrl and alt and not char)
        edit = self._on_key(Key(char, _NAMES.get(vk, ""), shortcut))
        if edit is None:
            return False
        inputs = edit_inputs(edit, vk, info.scanCode, bool(info.flags & LLKHF_EXTENDED))
        if inputs:
            array = (INPUT * len(inputs))(*inputs)
            user32.SendInput(len(inputs), array, sizeof(INPUT))
        return True

    @staticmethod
    def _character(info: KBDLLHOOKSTRUCT, window, altgr: bool) -> str:
        if info.vkCode == VK_PACKET:  # text injected by another program
            return chr(info.scanCode)
        state = (ctypes.c_ubyte * 256)()
        if user32.GetAsyncKeyState(VK_SHIFT) & 0x8000:
            state[VK_SHIFT] = 0x80
        if user32.GetKeyState(VK_CAPITAL) & 1:
            state[VK_CAPITAL] = 1
        if altgr:
            state[VK_CONTROL] = state[VK_MENU] = 0x80
        layout = user32.GetKeyboardLayout(user32.GetWindowThreadProcessId(window, None))
        buffer = ctypes.create_unicode_buffer(8)
        keep_state = 0x4  # do not disturb accents (dead keys) being typed
        count = user32.ToUnicodeEx(
            info.vkCode, info.scanCode, state, buffer, 8, keep_state, layout
        )
        return buffer.value[:count] if count > 0 else ""
