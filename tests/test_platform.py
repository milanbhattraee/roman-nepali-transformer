"""Checks the injected key events on the system the tests run on."""
import ctypes
import sys
import unittest

from desktop import windows
from desktop.session import Edit


class WindowsEventTests(unittest.TestCase):
    """The event layout can be verified on any system."""

    def test_structures_have_the_sizes_windows_expects(self) -> None:
        self.assertEqual(ctypes.sizeof(windows.INPUT), 40)
        self.assertEqual(ctypes.sizeof(windows.KBDLLHOOKSTRUCT), 24)
        self.assertEqual(ctypes.sizeof(windows.GUITHREADINFO), 72)

    def test_edit(self) -> None:
        inputs = windows.edit_inputs(Edit(2, "के", resend=True), vk=0x20, scan=0x39)
        keys = [(i.u.ki.wVk, i.u.ki.wScan) for i in inputs[::2]]
        back = (windows.VK_BACK, 0x0E)
        self.assertEqual(
            keys, [(0, 0x202F), back, back, back, (0, ord("क")), (0, ord("े")), (0x20, 0x39)]
        )
        self.assertTrue(all(i.u.ki.dwExtraInfo == windows.OUR_EVENTS for i in inputs))
        self.assertTrue(all(i.u.ki.dwFlags & windows.KEYEVENTF_KEYUP for i in inputs[1::2]))


@unittest.skipUnless(sys.platform == "win32", "needs Windows")
class WindowsHookTests(unittest.TestCase):
    def test_hook_sees_and_replaces_keys(self) -> None:
        import threading

        seen, got = [], threading.Event()

        def on_key(key):
            seen.append(key)
            got.set()
            return Edit()  # swallow it

        hook = windows.KeyboardHook(on_key, lambda: None, lambda: None)
        self.assertTrue(hook.start())
        event = windows.INPUT(type=windows.INPUT_KEYBOARD)
        event.u.ki = windows.KEYBDINPUT(0x4B, 0x25, 0, 0, 0)  # K, as if typed
        windows.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(windows.INPUT))
        self.assertTrue(got.wait(5))
        self.assertEqual(seen[0].char.lower(), "k")

    def test_password_check_and_caret_do_not_fail(self) -> None:
        self.assertIsInstance(windows.focus_is_password(), bool)
        windows.caret_position()


@unittest.skipUnless(sys.platform == "darwin", "needs macOS")
class MacEventTests(unittest.TestCase):
    def test_events_edit_a_real_native_text_view(self) -> None:
        import AppKit

        from desktop import mac

        AppKit.NSApplication.sharedApplication()
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (300, 200)), 1, AppKit.NSBackingStoreBuffered, False
        )
        view = AppKit.NSTextView.alloc().initWithFrame_(((0, 0), (300, 200)))
        window.setContentView_(view)
        window.makeFirstResponder_(view)
        view.setString_("म dherairamro")
        text = "अन्तर्राष्ट्रियकरणका"  # longer than one event can carry
        for event in mac.edit_events(Edit(len("dherairamro"), text)):
            native = AppKit.NSEvent.eventWithCGEvent_(event)
            if native.type() == AppKit.NSEventTypeKeyDown:
                view.keyDown_(native)
        self.assertEqual(view.string(), "म " + text)


if __name__ == "__main__":
    unittest.main()
