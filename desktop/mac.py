"""macOS keyboard hook (event tap), text injection and caret lookup."""
from __future__ import annotations

import threading
from typing import Callable

import Quartz
from ApplicationServices import (
    AXIsProcessTrustedWithOptions,
    AXUIElementCopyAttributeValue,
    AXUIElementCopyParameterizedAttributeValue,
    AXUIElementCreateSystemWide,
    AXUIElementSetMessagingTimeout,
    AXValueGetValue,
    kAXBoundsForRangeParameterizedAttribute,
    kAXFocusedUIElementAttribute,
    kAXSelectedTextRangeAttribute,
    kAXTrustedCheckOptionPrompt,
    kAXValueCGRectType,
)

from .session import Edit, Key

HOTKEY_LABEL = "⌃⌥N"
_NAMES = {51: "backspace", 36: "enter", 76: "enter", 48: "tab"}
_BACKSPACE = 51
_KEY_N = 45
_SHORTCUT = (
    Quartz.kCGEventFlagMaskCommand
    | Quartz.kCGEventFlagMaskControl
    | Quartz.kCGEventFlagMaskAlternate
)
_HOTKEY = Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskAlternate
_CLICKS = (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventRightMouseDown)
_DISABLED = (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput)


def has_permission(ask: bool = False) -> bool:
    return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: ask}))


def focus_is_password() -> bool:
    return False  # macOS itself hides password typing from every keyboard hook


def caret_position() -> tuple[int, int] | None:
    """Bottom-left of the text caret in screen points, if the program tells us."""
    system = AXUIElementCreateSystemWide()
    AXUIElementSetMessagingTimeout(system, 0.1)
    error, element = AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute, None)
    if error or element is None:
        return None
    AXUIElementSetMessagingTimeout(element, 0.1)
    error, selection = AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute, None)
    if error or selection is None:
        return None
    error, bounds = AXUIElementCopyParameterizedAttributeValue(
        element, kAXBoundsForRangeParameterizedAttribute, selection, None
    )
    if error or bounds is None:
        return None
    ok, rect = AXValueGetValue(bounds, kAXValueCGRectType, None)
    if not ok or rect.size.height <= 0:
        return None
    return int(rect.origin.x), int(rect.origin.y + rect.size.height)


def prepare_popup(window_id: int) -> None:
    """Let the popup float over full-screen programs and every desktop."""
    import objc
    from AppKit import (
        NSStatusWindowLevel,
        NSWindowCollectionBehaviorCanJoinAllSpaces,
        NSWindowCollectionBehaviorFullScreenAuxiliary,
    )

    window = objc.objc_object(c_void_p=window_id).window()
    window.setLevel_(NSStatusWindowLevel)
    window.setHidesOnDeactivate_(False)
    window.setCollectionBehavior_(
        NSWindowCollectionBehaviorCanJoinAllSpaces
        | NSWindowCollectionBehaviorFullScreenAuxiliary
    )


def hide_dock_icon() -> None:
    from AppKit import NSApplication, NSApplicationActivationPolicyAccessory

    NSApplication.sharedApplication().setActivationPolicy_(
        NSApplicationActivationPolicyAccessory
    )


def edit_events(edit: Edit) -> list:
    """The key events that carry out an edit, in order."""
    events = []

    def add(keycode: int, text: str = "") -> None:
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)
            Quartz.CGEventSetFlags(event, 0)  # ignore a Shift still held for "?"
            if text:
                Quartz.CGEventKeyboardSetUnicodeString(event, len(text), text)
            events.append(event)

    if edit.delete:
        # An invisible character first replaces any inline auto-completion
        # (address bars, spreadsheets), so the count of backspaces is exact.
        add(0, "\u202f")
        for _ in range(edit.delete + 1):
            add(_BACKSPACE, "\x7f")  # what the real key produces
    for start in range(0, len(edit.text), 16):  # an event holds at most 20 characters
        add(0, edit.text[start : start + 16])
    return events


class KeyboardHook:
    """Calls on_key for every key press, on its own thread.

    Edits are posted from inside the callback, which macOS guarantees to deliver
    before the current key and anything typed later, so letters never mix.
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
        self._tap = None

    def start(self) -> bool:
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
        for click in _CLICKS:
            mask |= Quartz.CGEventMaskBit(click)
        self._tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionDefault,
            mask,
            self._callback,
            None,
        )
        if self._tap is None:
            return False
        threading.Thread(target=self._run, name="keyboard", daemon=True).start()
        return True

    def _run(self) -> None:
        source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        Quartz.CFRunLoopAddSource(
            Quartz.CFRunLoopGetCurrent(), source, Quartz.kCFRunLoopCommonModes
        )
        Quartz.CGEventTapEnable(self._tap, True)
        Quartz.CFRunLoopRun()

    def _callback(self, proxy, kind, event, _refcon):
        try:
            if kind in _DISABLED:
                Quartz.CGEventTapEnable(self._tap, True)
                self._on_caret_moved()
                return event
            if kind in _CLICKS:
                self._on_caret_moved()
                return event
            flags = Quartz.CGEventGetFlags(event)
            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if code == _KEY_N and flags & _SHORTCUT == _HOTKEY:
                self._on_hotkey()
                return None
            _, char = Quartz.CGEventKeyboardGetUnicodeString(event, 4, None, None)
            name = _NAMES.get(code, "")
            edit = self._on_key(
                Key("" if name else char or "", name, bool(flags & _SHORTCUT))
            )
            if edit is None:
                return event
            for new_event in edit_events(edit):
                Quartz.CGEventTapPostEvent(proxy, new_event)
            return event if edit.resend else None
        except Exception:  # never let a bug swallow the user's keyboard
            import traceback

            traceback.print_exc()
            return event
