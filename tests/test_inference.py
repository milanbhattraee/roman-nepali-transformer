import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from dataset import CharTokenizer
from model import beam_search, greedy_decode
from predict import Predictor


class _StepModel:
    pad_idx = 0

    def __init__(self, stop_token: int | None = 4) -> None:
        self.stop_token = stop_token

    def eval(self) -> None:
        pass

    def encode(self, src: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        return torch.zeros((1, 1, 1), device=src.device)

    def decode_step(
        self, tgt: torch.Tensor, memory: torch.Tensor, causal: torch.Tensor
    ) -> torch.Tensor:
        vocab_size = 6
        logits = torch.full((1, tgt.size(1), vocab_size), -100.0)
        previous = tgt[0, -1].item()
        if previous == 1:
            next_token = 5
        else:
            next_token = self.stop_token if self.stop_token is not None else 5
        logits[0, -1, next_token] = 100.0
        return logits


class InferenceTests(unittest.TestCase):
    def test_greedy_decode_stops_at_eow(self) -> None:
        result = greedy_decode(
            _StepModel(), [5, 2], 1, 2, torch.device("cpu"), max_len=5
        )
        self.assertEqual(result, [5])

    def test_beam_search_stops_at_eow(self) -> None:
        result = beam_search(
            _StepModel(), [5, 2], 1, 2, torch.device("cpu"),
            beam_width=1, max_len=5,
        )
        self.assertEqual(result, [5])

    def test_beam_search_returns_tokens_when_no_stop_token_is_generated(self) -> None:
        result = beam_search(
            _StepModel(stop_token=None), [5, 2], 1, 2, torch.device("cpu"),
            beam_width=1, max_len=1,
        )
        self.assertEqual(result, [5])

    def test_model_source_encoding_matches_training_format(self) -> None:
        predictor = object.__new__(Predictor)
        predictor.src_tok = Mock()
        predictor.src_tok.encode.return_value = [5, 2]
        predictor.tgt_tok = Mock()
        predictor.tgt_tok.ch2id = {"<EOW>": 4}
        predictor.tgt_tok.decode.return_value = "क"
        predictor.model = object()
        predictor.device = torch.device("cpu")
        predictor.beam_width = 1
        predictor.rep_pen = 1.0
        predictor._sos = 1
        predictor._eos = 2

        with patch("predict.greedy_decode", return_value=[6]):
            self.assertEqual(predictor._model_only("ka", use_beam=False), "क")

        predictor.src_tok.encode.assert_called_once_with(
            "ka", add_sos=False, add_eos=True
        )

    def test_neural_model_is_tried_before_transliteration_fallback(self) -> None:
        predictor = object.__new__(Predictor)
        predictor.word_dict = {}
        predictor.spell_ratio = 0.0

        with patch.object(Predictor, "_model_only", return_value="क") as model:
            self.assertEqual(predictor._resolve_word("ka"), ("क", "MODEL"))

        model.assert_called_once_with("ka", use_beam=True)

    def test_transliteration_is_used_only_when_model_returns_empty(self) -> None:
        predictor = object.__new__(Predictor)
        predictor.word_dict = {}
        predictor.spell_ratio = 0.0

        with patch.object(Predictor, "_model_only", return_value=""):
            result, source = predictor._resolve_word("aam")

        self.assertEqual(source, "TRANSLIT")
        self.assertTrue(result)

    def test_common_x_and_repeated_r_typos_are_normalized_for_model(self) -> None:
        predictor = object.__new__(Predictor)
        predictor.word_dict = {}
        predictor.spell_ratio = 0.0

        for spelling in ("garxu", "garrxu", "garchu"):
            with self.subTest(spelling=spelling):
                with patch.object(
                    Predictor, "_model_only", return_value="गर्छु"
                ) as model:
                    result, source = predictor._resolve_word(spelling)

                self.assertEqual((result, source), ("गर्छु", "MODEL"))
                model.assert_called_once_with("garchu", use_beam=True)

    def test_common_demo_errors_use_word_overrides_before_the_model(self) -> None:
        predictor = Predictor(
            object(), CharTokenizer(), CharTokenizer(), {}, torch.device("cpu")
        )
        examples = {
            "sanchai hunuhunchha": "सञ्चै हुनुहुन्छ",
            "khana khanu vayo": "खाना खानु भयो",
            "ghar ma sabai lai kasto chha": "घर मा सबै लाई कस्तो छ",
            "database ma error aayo": "डाटाबेस मा एरर आयो",
            "k ma timro hoina ra": "के म तिम्रो होइन र",
            "la la hunchha ni ta": "ल ल हुन्छ नि त",
        }

        with patch.object(
            Predictor, "_model_only", side_effect=AssertionError("model used")
        ):
            for roman, devanagari in examples.items():
                with self.subTest(roman=roman):
                    self.assertEqual(predictor.translate(roman), devanagari)

    def test_overlong_words_skip_model_position_limit(self) -> None:
        predictor = object.__new__(Predictor)
        predictor.model = SimpleNamespace(
            pos_enc=SimpleNamespace(pe=torch.zeros((5, 1)))
        )
        predictor.word_dict = {}
        predictor.spell_ratio = 0.0

        with patch.object(
            Predictor, "_model_only", side_effect=AssertionError("model used")
        ):
            result, source = predictor._resolve_word("abcdef")

        self.assertEqual(source, "TRANSLIT")
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
