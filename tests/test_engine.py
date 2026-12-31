import unittest

from engine import Transliterator
from engine.bloom import Bloom

ENGINE = Transliterator()


class EngineTests(unittest.TestCase):
    def test_sentences(self) -> None:
        examples = {
            "k xa khabar": "के छ खबर",
            "sanchai hunuhunchha": "सञ्चै हुनुहुन्छ",
            "ghar ma sabai lai kasto chha": "घर मा सबै लाई कस्तो छ",
            "database ma error aayo": "डाटाबेस मा एरर आयो",
            "k ma timro hoina ra": "के म तिम्रो होइन र",
            "ma ghar ma chu.": "म घर मा छु।",
            "kathmanduma nepalko sambidhan": "काठमाडौँमा नेपालको संविधान",
        }
        for roman, devanagari in examples.items():
            with self.subTest(roman=roman):
                self.assertEqual(ENGINE.translate(roman), devanagari)

    def test_words_the_original_beam_search_cut_short(self) -> None:
        for roman, devanagari in {"rajdhani": "राजधानी", "himal": "हिमाल"}.items():
            self.assertEqual(ENGINE.word(roman), devanagari)

    def test_everyday_verb_forms(self) -> None:
        examples = {
            "garyo": "गर्\u200dयो", "garxu": "गर्छु", "nagara": "नगर", "herina": "हेरिनँ",
            "khanchu": "खान्छु", "khayau": "खायौ", "khadaina": "खाँदैन", "aauchu": "आउँछु",
            "aaunchhu": "आउँछु", "banayo": "बनायो", "dieko": "दिएको", "dinchau": "दिन्छौ",
            "basnuhuncha": "बस्नुहुन्छ", "padhdaichu": "पढ्दैछु", "garnuparyo": "गर्नुपर्\u200dयो",
        }
        for roman, devanagari in examples.items():
            with self.subTest(roman=roman):
                self.assertEqual(ENGINE.word(roman), devanagari)

    def test_verb_forms_do_not_hide_ordinary_words(self) -> None:
        examples = {
            "khana": "खाना", "khola": "खोला", "kina": "किन", "suna": "सुन", "tira": "तिर",
            "naya": "नयाँ", "pani": "पनि", "bhane": "भने", "chaina": "छैन", "pachi": "पछि",
            "maya": "माया", "haru": "हरू", "diyo": "दियो", "jana": "जानु", "pasina": "पसिना",
        }
        for roman, devanagari in examples.items():
            with self.subTest(roman=roman):
                self.assertEqual(ENGINE.word(roman), devanagari)

    def test_links_numbers_spacing_and_devanagari_are_preserved(self) -> None:
        self.assertEqual(
            ENGINE.translate("  नमस्ते a.b@gmail.com\n\thttps://x.com/ho 3.5 "),
            "  नमस्ते a.b@gmail.com\n\thttps://x.com/ho ३.५ ",
        )

    def test_known_words_do_not_run_the_network(self) -> None:
        before = ENGINE._candidates.cache_info()
        ENGINE.suggest("namaste", limit=1)
        self.assertEqual(ENGINE._candidates.cache_info(), before)

    def test_odd_input(self) -> None:
        self.assertEqual(ENGINE.suggest(""), [])
        self.assertEqual(ENGINE.suggest("123"), [])
        self.assertTrue(ENGINE.word("ka" * 60))
        self.assertEqual(ENGINE.translate(""), "")

    def test_suggestions_are_unique_and_limited(self) -> None:
        words = [s.word for s in ENGINE.suggest("ramro", limit=5)]
        self.assertEqual(words[0], "राम्रो")
        self.assertEqual(len(words), len(set(words)))
        self.assertEqual(len(words), 5)


class BloomTests(unittest.TestCase):
    def test_no_false_negatives_and_few_false_positives(self) -> None:
        bloom = Bloom.build(f"in{i}" for i in range(5000))
        self.assertTrue(all(f"in{i}" in bloom for i in range(5000)))
        self.assertLess(sum(f"out{i}" in bloom for i in range(5000)), 100)


if __name__ == "__main__":
    unittest.main()
