"""Types into a simulated program and checks the text that ends up in it."""
import unittest

from desktop.session import Key, TypingSession

WORDS = {
    "k": ["के", "क"], "ho": ["हो", "हौ", "होइ"], "ramro": ["राम्रो", "रामरो"],
    "gmail": ["जिमेल"], "ghar": ["घर"],
}


class Program:
    def __init__(self) -> None:
        self.text = ""
        self.changes: list[str] = []
        self.learned: list[tuple[str, str]] = []
        self.lookups: list[tuple[str, str]] = []
        self.background = True
        self.session = TypingSession(self.lookup, lambda *a: self.learned.append(a), self.changed)

    def lookup(self, roman, previous):
        self.lookups.append((roman, previous))
        return WORDS.get(roman, [None])[0]

    def changed(self, roman, previous):
        self.changes.append(roman)
        if self.background and roman in WORDS:
            self.session.show_candidates(roman, previous, WORDS[roman])

    def key(self, key: Key, effect: str) -> None:
        edit = self.session.press(key)
        if edit is not None:
            if edit.delete:
                self.text = self.text[: -edit.delete]
            self.text += edit.text
            if not edit.resend:
                return
        self.text = self.text[:-1] if effect == "backspace" else self.text + effect

    def type(self, text: str) -> str:
        for char in text:
            if char == "\n":
                self.key(Key(name="enter"), "\n")
            elif char == "\b":
                self.key(Key(name="backspace"), "backspace")
            else:
                self.key(Key(char), char)
        return self.text


class SessionTests(unittest.TestCase):
    def check(self, typed: str, expected: str, **options) -> Program:
        program = Program()
        for name, value in options.items():
            setattr(program.session, name, value)
        self.assertEqual(program.type(typed), expected)
        return program

    def test_words_convert_on_space_enter_and_punctuation(self) -> None:
        self.check("k ho ", "के हो ")
        self.check("ho\n", "हो\n")
        self.check("ho? ho, ho!", "हो? हो, हो!")

    def test_full_stop(self) -> None:
        self.check("ramro ho. k ", "राम्रो हो। के ")
        self.check("ho. ", "हो. ", convert_stops=False)
        self.check("ho... ", "हो... ")
        self.check("ho.\n", "हो।\n")

    def test_addresses_and_paths_stay_roman(self) -> None:
        for text in ("gmail.com ", "ho@gmail.com ", "/ghar/ho ", "ho_k ", "ho:k ", "k.5 "):
            with self.subTest(text=text):
                self.check(text, text)
        self.check("gmail.com ho ", "gmail.com हो ")

    def test_backspace_edits_the_word_and_the_stop(self) -> None:
        self.check("hoo\b ", "हो ")
        self.check("ho.\b ", "हो ")
        self.check("ho\b\bk ", "के ")

    def test_digits_choose_a_candidate(self) -> None:
        program = self.check("ramro2 ", "रामरो ")
        self.assertEqual(program.learned, [("ramro", "रामरो")])
        self.assertEqual(self.check("ramro1", "राम्रो").learned, [])
        self.check("ramro0 ho ", "ramro हो ")
        self.check("ramro7 ", "ramro7 ")

    def test_digits(self) -> None:
        self.check("12 ", "12 ")
        self.check("12 ", "१२ ", convert_digits=True)

    def test_fast_typing_falls_back_to_a_direct_lookup(self) -> None:
        program = Program()
        program.background = False
        self.assertEqual(program.type("ho "), "हो ")
        self.assertEqual(program.lookups, [("ho", "")])

    def test_nothing_is_lost_when_the_backend_does_not_answer(self) -> None:
        self.check("zzz ho ", "zzz हो ")

    def test_password_fields_are_left_alone(self) -> None:
        self.check("ho0 ho1 ho\n", "ho0 ho1 ho\n", blocked=True)

    def test_off_means_off(self) -> None:
        program = self.check("ho k. ", "ho k. ", enabled=False)
        self.assertEqual(program.changes, [])

    def test_shortcuts_and_moving_the_caret_forget_the_word(self) -> None:
        program = Program()
        program.type("ho")
        program.key(Key("a", shortcut=True), "")
        self.assertEqual(program.type(" "), "ho ")
        program.type("k")
        program.key(Key("\uf702"), "")  # left arrow
        self.assertEqual(program.type(" "), "ho k ")

    def test_previous_word_is_passed_on_and_reset_by_a_sentence_end(self) -> None:
        program = Program()
        program.background = False
        program.type("ghar ho. k ho\nk ")
        self.assertEqual(
            program.lookups,
            [("ghar", ""), ("ho", "ghar"), ("k", ""), ("ho", "k"), ("k", "")],
        )


if __name__ == "__main__":
    unittest.main()
