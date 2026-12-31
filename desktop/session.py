"""What to do with each key press. Pure logic: no OS, network or UI code.

The Roman letters appear in the target program as usual while they are also
collected here. When the word ends, the caller is told how many characters to
delete and what to type instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

_STOPS = {".": "।"}
_ENDS_SENTENCE = ".?!।"
# After one of these a run like name@site or path/file is not Nepali text.
_TECHNICAL = "@/\\_#=&%$~+<>|"
# May be punctuation or the middle of "gmail.com" / "12:30"; wait and see.
_UNDECIDED = ".:"


@dataclass(frozen=True)
class Key:
    char: str = ""        # the printable character, if any
    name: str = ""        # "backspace", "enter", "tab" or "" for anything else
    shortcut: bool = False  # Ctrl / Alt / Cmd held


@dataclass(frozen=True)
class Edit:
    """Swallow the key, delete characters, type text, optionally press the key again."""

    delete: int = 0
    text: str = ""
    resend: bool = False


class TypingSession:
    def __init__(
        self,
        lookup: Callable[[str, str], str | None],
        learn: Callable[[str, str], None],
        changed: Callable[[str, str], None],
    ) -> None:
        self._lookup = lookup      # (roman, previous) -> best word, must be quick
        self._learn = learn        # the user picked a word other than the first
        self._changed = changed    # the word being typed changed ("" = none)
        self.enabled = True
        self.convert_stops = True
        self.convert_digits = False
        self.blocked = False       # focus is in a password field
        self._candidates: tuple[str, str, list[str]] = ("", "", [])
        self._word = self._tail = self._previous = ""
        self._raw = False          # inside an address, path, ...

    def show_candidates(self, roman: str, previous: str, words: list[str]) -> None:
        self._candidates = (roman, previous, words)

    def reset(self) -> None:
        """The caret moved: whatever was typed before is no longer next to it."""
        self._previous = ""
        self._raw = self.blocked = False
        self._clear()

    def _clear(self) -> None:
        had_word = bool(self._word)
        self._word = self._tail = ""
        if had_word:
            self._changed("", self._previous)

    def _current(self) -> list[str]:
        roman, previous, words = self._candidates
        matches = (roman, previous) == (self._word, self._previous)
        return words if matches and not self.blocked else []

    def press(self, key: Key) -> Edit | None:
        """None lets the key through untouched."""
        if not self.enabled:
            return None
        if key.shortcut:
            self.reset()
            return None
        if key.name == "backspace":
            return self._backspace()
        if key.name in ("enter", "tab") or key.char == " ":
            return self._finish(key)
        char = key.char
        if len(char) != 1 or not char.isprintable():
            self.reset()
            return None
        if self._raw:
            return None
        if char.isascii() and char.isalpha():
            return self._letter(char)
        if char.isdigit() and char.isascii():
            return self._digit(char)
        return self._punctuation(char)

    def _letter(self, char: str) -> None:
        if self._tail:  # "gmail." + "c": an address after all
            self._raw = True
            self._clear()
            return None
        self._word += char
        self._changed(self._word, self._previous)
        return None

    def _backspace(self) -> None:
        if self._tail:
            self._tail = self._tail[:-1]
        elif self._word:
            self._word = self._word[:-1]
            self._changed(self._word, self._previous)
        return None

    def _digit(self, char: str) -> Edit | None:
        if self._tail:
            self._raw = True
            self._clear()
            return None
        if self._word:
            words = self._current()
            if words and char == "0":  # keep the word in Roman letters
                self._previous = self._word
                self._clear()
                return Edit()
            if 1 <= int(char) <= len(words):
                choice = words[int(char) - 1]
                if char != "1":
                    self._learn(self._word, choice)
                edit = Edit(delete=len(self._word), text=choice)
                self._previous = self._word
                self._clear()
                return edit
            self._raw = True  # e.g. "mp9"
            self._clear()
            return None
        if self.convert_digits:
            return Edit(text=chr(ord("०") + int(char)))
        return None

    def _punctuation(self, char: str) -> Edit | None:
        if char in _TECHNICAL:
            self._raw = True
            self._clear()
            return None
        if not self._word:
            if char in _ENDS_SENTENCE:
                self._previous = ""
            return None
        if char in _UNDECIDED:
            self._tail += char
            return None
        return self._commit(char, resend=False)

    def _finish(self, key: Key) -> Edit | None:
        self._raw = False
        edit = self._commit("", resend=True) if self._word else None
        if key.name:  # Enter or Tab: new line, new field or message sent
            self._previous = ""
            self.blocked = False
        return edit

    def _commit(self, extra: str, resend: bool) -> Edit | None:
        roman, tail = self._word, self._tail
        words = self._current()
        best = None if self.blocked else (
            words[0] if words else self._lookup(roman, self._previous)
        )
        self._previous = "" if (tail + extra)[-1:] in tuple(_ENDS_SENTENCE) else roman
        self._clear()
        if not best:  # password field, or the engine did not answer in time
            return None
        ending = _STOPS.get(tail, tail) if self.convert_stops else tail
        return Edit(len(roman) + len(tail), best + ending + extra, resend)
