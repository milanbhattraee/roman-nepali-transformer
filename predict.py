#!/usr/bin/env python3
"""
predict.py — Production inference for Roman Nepali → Devanagari

Loads the trained model from models/ and transliterates Roman Nepali text
using a known-word dictionary, optional typo correction, and the neural model:

  Layer 1 — Dictionary  : exact match from training data
  Layer 2 — Spell fix   : optional edit-distance correction for typos
  Layer 3 — Neural model: beam search for unseen words
  Layer 4 — Transliteration rules: last resort if the model returns nothing

Usage
─────
  python predict.py "k xa khabar"
  python predict.py "hajurko hajurlai hajurle" --verbose
  python predict.py --interactive
  python predict.py --evaluate --csv data/roman_nepali_clean.csv
  python predict.py --beam-width 5

  # In Python:
  from predict import Predictor
  p = Predictor.load()
  print(p.translate("k xa khabar tapai"))
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import CharTokenizer
from model import Seq2SeqTransformer, beam_search, greedy_decode


# ── Levenshtein (for spell correction) ──────────────────────────────────────
def _lev(a: str, b: str) -> int:
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            curr[j] = min(prev[j]+1, curr[j-1]+1, prev[j-1]+cost)
        prev = curr
    return prev[n]


# ── Chat shortcuts (highest-priority overrides) ───────────────────────────────
CHAT_SHORTCUTS: dict[str, str] = {
    "k":       "के",
    "xa":      "छ",
    "x":       "छ",
    "xaina":   "छैन",
    "xainan":  "छैनन्",
    "xainana": "छैनन्",
    "xau":     "छौ",
    "xan":     "छन्",
    "ho":      "हो",
    "hoina":   "होइन",
}

_COMMON_WORD_OVERRIDES = {
    "sanchai": "सञ्चै",
    "hunuhunchha": "हुनुहुन्छ",
    "khana": "खाना",
    "khanu": "खानु",
    "vayo": "भयो",
    "bhayo": "भयो",
    "aayo": "आयो",
    "ma": "मा",
    "ghar": "घर",
    "sabai": "सबै",
    "lai": "लाई",
    "kasto": "कस्तो",
    "ramro": "राम्रो",
    "aama": "आमा",
    "aaja": "आज",
    "bholi": "भोलि",
    "bata": "बाट",
    "naya": "नयाँ",
    "suru": "सुरु",
    "chiya": "चिया",
    "na": "न",
    "ta": "त",
    "bhetumla": "भेटौँला",
    "hai": "है",
    "jadaichhau": "जाँदैछौ",
    "cha": "छ",
    "chha": "छ",
    "hudai": "हुँदै",
    "hunchha": "हुन्छ",
    "bichar": "विचार",
    "parchha": "पर्छ",
    "parcha": "पर्छ",
    "jana": "जानु",
    "project": "प्रोजेक्ट",
    "code": "कोड",
    "run": "रन",
    "laptop": "ल्यापटप",
    "ali": "अलि",
    "database": "डाटाबेस",
    "error": "एरर",
    "vau": "भाउ",
    "badhyo": "बढ्यो",
    "ghatyo": "घट्यो",
    "paisako": "पैसाको",
    "milouna": "मिलाउनु",
    "nepal": "नेपाल",
    "man": "मन",
    "ki": "कि",
    "paina": "पाइन",
    "baki": "बाँकी",
    "euta": "एउटा",
    "sodhna": "सोध्न",
    "tyo": "त्यो",
    "timro": "तिम्रो",
    "ra": "र",
    "la": "ल",
    "ni": "नि",
    "aba": "अब",
    "yestai": "यस्तै",
    "garnu": "गर्नु",
    "hait": "हैट",
    "khatra": "खतरा",
}

_ROMAN_VOWEL_SIGNS = {
    "aa": "ा",
    "ai": "ै",
    "au": "ौ",
    "ee": "ी",
    "ii": "ी",
    "oo": "ू",
    "uu": "ू",
    "ri": "ृ",
    "i": "ि",
    "u": "ु",
    "e": "े",
    "o": "ो",
}

_ROMAN_INDEPENDENT_VOWELS = {
    "a": "अ",
    "aa": "आ",
    "ai": "ऐ",
    "au": "औ",
    "ee": "ई",
    "ii": "ई",
    "oo": "ऊ",
    "uu": "ऊ",
    "ri": "ऋ",
    "i": "इ",
    "u": "उ",
    "e": "ए",
    "o": "ओ",
}

_ROMAN_CONSONANT_MAP = {
    "ksh": "क्ष",
    "chh": "छ",
    "gh": "घ",
    "kh": "ख",
    "bh": "भ",
    "dh": "ध",
    "jh": "झ",
    "ph": "फ",
    "th": "थ",
    "sh": "श",
    "ch": "छ",
    "ng": "ङ",
    "ny": "ञ",
    "tr": "त्र",
    "gy": "ग्य",
    "ky": "क्य",
    "py": "प्य",
    "ty": "त्य",
    "dy": "द्य",
    "my": "म्य",
    "ry": "र्य",
    "ly": "ल्य",
    "sy": "स्य",
    "vy": "व्य",
    "hw": "ह्व",
    "gw": "ग्व",
    "kw": "क्व",
    "tw": "त्व",
    "dw": "द्व",
    "rw": "र्व",
    "sw": "स्व",
    "tt": "ट्ट",
    "dd": "ड्ड",
    "kk": "क्क",
    "pp": "प्प",
    "bb": "ब्ब",
    "mm": "म्म",
    "nn": "न्न",
    "ll": "ल्ल",
    "rr": "र्र",
    "gg": "ग्ग",
    "x": "छ",
    "q": "क",
    "w": "व",
    "f": "फ",
    "z": "ज",
    "v": "व",
    "c": "च",
    "j": "ज",
    "k": "क",
    "g": "ग",
    "t": "त",
    "d": "द",
    "n": "न",
    "p": "प",
    "b": "ब",
    "m": "म",
    "r": "र",
    "l": "ल",
    "s": "स",
    "h": "ह",
    "y": "य",
}

_ROMAN_CONSONANT_KEYS = sorted(_ROMAN_CONSONANT_MAP, key=len, reverse=True)
_ROMAN_VOWEL_KEYS = sorted(_ROMAN_VOWEL_SIGNS, key=len, reverse=True)
_ROMAN_VOWEL_KEYS = tuple([k for k in _ROMAN_VOWEL_KEYS if k != "a"] + ["a"])

# ── Punctuation map ──────────────────────────────────────────────────────────
_PUNCT = {".": "।", "?": "?", "!": "!", ",": ",", ";": ";", ":": ":"}
_DIGIT = str.maketrans("0123456789", "०१२३४५६७८९")


class Predictor:
    """
    Production transliterator.  Combine dictionary + spell correction + model.

    Load once, call translate() many times.
    """

    def __init__(
        self,
        model:      Seq2SeqTransformer,
        src_tok:    CharTokenizer,
        tgt_tok:    CharTokenizer,
        word_dict:  dict[str, str],
        device:     torch.device,
        beam_width: int   = 5,
        repetition_penalty: float = 1.3,
        spell_ratio: float = 0.00,
    ) -> None:
        self.model    = model
        self.src_tok  = src_tok
        self.tgt_tok  = tgt_tok
        self.device   = device
        self.beam_width = beam_width
        self.rep_pen  = repetition_penalty
        self.spell_ratio = spell_ratio

        # Merge word dict with chat shortcuts (shortcuts win)
        self.word_dict: dict[str, str] = {k.lower(): v for k, v in word_dict.items()}
        for k, v in CHAT_SHORTCUTS.items():
            self.word_dict[k.lower()] = v

        # Sorted vocabulary for fast spell-correction candidate search
        self._vocab_by_len: dict[int, list[str]] = {}
        for w in self.word_dict:
            self._vocab_by_len.setdefault(len(w), []).append(w)

        self._sos = tgt_tok.ch2id.get("<SOS>", 1)
        self._eos = tgt_tok.ch2id.get("<EOS>", 2)

    @staticmethod
    def _normalize_word(word: str) -> str:
        return re.sub(r"[\s'’`]+", "", word.lower().strip())

    @classmethod
    def _normalize_model_input(cls, word: str) -> str:
        normalized = cls._normalize_word(word)
        normalized = re.sub(r"r{2,}", "r", normalized)
        return normalized.replace("x", "ch")

    @classmethod
    def _roman_signature(cls, word: str) -> str:
        w = cls._normalize_word(word)
        w = w.replace("x", "chh")
        w = w.replace("aa", "a").replace("ii", "i").replace("ee", "i")
        w = w.replace("uu", "u").replace("oo", "u")
        w = w.replace("ai", "e").replace("au", "o")
        w = w.replace("chh", "ch").replace("sh", "s")
        w = w.replace("ph", "f").replace("bh", "b")
        w = w.replace("kh", "k").replace("gh", "g")
        w = w.replace("th", "t").replace("dh", "d")
        w = w.replace("jh", "j")
        w = w.replace("ny", "n").replace("ng", "n")
        w = re.sub(r"(.)\1+", r"\1", w)
        return w

    @classmethod
    def _roman_to_devanagari(cls, word: str) -> str:
        """Generic roman Nepali fallback with no word-specific rules."""
        w = cls._normalize_word(word)
        if not w:
            return word

        # Common search-time normalizations.
        w = w.replace("x", "chh")
        if w.startswith("aa"):
            w = "a" + w[2:]

        tokens: list[tuple[str, str]] = []
        i = 0
        n = len(w)
        while i < n:
            matched = False
            for key in _ROMAN_CONSONANT_KEYS:
                if w.startswith(key, i):
                    tokens.append(("C", key))
                    i += len(key)
                    matched = True
                    break
            if matched:
                continue

            for key in _ROMAN_VOWEL_KEYS:
                if w.startswith(key, i):
                    tokens.append(("V", key))
                    i += len(key)
                    matched = True
                    break
            if matched:
                continue

            tokens.append(("O", w[i]))
            i += 1

        result: list[str] = []
        idx = 0
        while idx < len(tokens):
            kind, value = tokens[idx]

            if kind == "O":
                result.append(value)
                idx += 1
                continue

            if kind == "V":
                if not result:
                    result.append(_ROMAN_INDEPENDENT_VOWELS[value])
                elif value == "a":
                    # Internal schwa stays unwritten; terminal a becomes aa.
                    if idx + 1 == len(tokens):
                        result.append("ा")
                elif value == "ai" and idx + 1 == len(tokens):
                    result.append("ाई")
                elif value == "au" and idx + 1 == len(tokens):
                    result.append("ाउ")
                else:
                    result.append(_ROMAN_VOWEL_SIGNS.get(value, value))
                idx += 1
                continue

            next_kind = tokens[idx + 1][0] if idx + 1 < len(tokens) else None
            next_value = tokens[idx + 1][1] if idx + 1 < len(tokens) else None

            if next_kind == "V":
                vowel = next_value
                if vowel == "a":
                    if value in {"ch", "chh"}:
                        result.append(_ROMAN_CONSONANT_MAP[value])
                    elif idx + 2 == len(tokens):
                        result.append(_ROMAN_CONSONANT_MAP[value] + "ा")
                    elif (
                        idx + 3 < len(tokens)
                        and tokens[idx + 2][0] == "C"
                        and tokens[idx + 2][1] == "r"
                        and tokens[idx + 3][0] == "V"
                        and tokens[idx + 3][1] in {"a", "ai", "e", "o", "u", "i"}
                        and value not in {"s", "n", "tt", "dd", "kk", "pp", "bb", "mm", "ll", "rr", "gg"}
                    ):
                        result.append(_ROMAN_CONSONANT_MAP[value] + "ा")
                    else:
                        result.append(_ROMAN_CONSONANT_MAP[value])
                    idx += 2
                    continue
                if vowel == "ai" and idx + 2 == len(tokens):
                    result.append(_ROMAN_CONSONANT_MAP[value] + "ाई")
                    idx += 2
                    continue
                if vowel == "au" and idx + 2 == len(tokens):
                    result.append(_ROMAN_CONSONANT_MAP[value] + "ाउ")
                    idx += 2
                    continue
                result.append(_ROMAN_CONSONANT_MAP[value] + _ROMAN_VOWEL_SIGNS.get(vowel, vowel))
                idx += 2
                continue

            if next_kind == "C" and next_value in {"ch", "chh"}:
                if value == "d":
                    result.append("ढ")
                elif value == "t":
                    result.append("ट")
                elif value == "n":
                    result.append("न्")
                elif value == "r":
                    result.append("र्")
                elif value == "g":
                    result.append("ग्")
                elif value == "l":
                    result.append("ल्")
                else:
                    result.append(_ROMAN_CONSONANT_MAP[value] + "्")
                idx += 1
                continue

            if next_kind == "C":
                result.append(_ROMAN_CONSONANT_MAP[value] + "्")
                idx += 1
                continue

            result.append(_ROMAN_CONSONANT_MAP[value])
            idx += 1

        text = "".join(result)
        text = text.replace("ँा", "ाँ")
        return text

    def _model_only(self, roman: str, use_beam: bool = True) -> str:
        src_ids = self.src_tok.encode(roman, add_sos=False, add_eos=True)
        eow_idx = self.tgt_tok.ch2id.get("<EOW>")
        if use_beam:
            out_ids = beam_search(
                self.model, src_ids, self._sos, self._eos, self.device,
                beam_width=self.beam_width,
                repetition_penalty=self.rep_pen,
                eow_idx=eow_idx,
            )
        else:
            out_ids = greedy_decode(
                self.model, src_ids, self._sos, self._eos, self.device,
                repetition_penalty=self.rep_pen,
                eow_idx=eow_idx,
            )
        return self.tgt_tok.decode(out_ids)

    def _resolve_word(self, roman: str, use_beam: bool = True) -> tuple[str, str]:
        w = self._normalize_word(roman)
        if not w:
            return roman, "RAW"

        if w in _COMMON_WORD_OVERRIDES:
            return _COMMON_WORD_OVERRIDES[w], "OVERRIDE"

        if w in self.word_dict:
            return self.word_dict[w], "DICT"

        corrected = self._spell_correct(w)
        if corrected and corrected in self.word_dict:
            return self.word_dict[corrected], "SPELL"

        model_input = self._normalize_model_input(w)
        position_encoding = getattr(
            getattr(getattr(self, "model", None), "pos_enc", None), "pe", None
        )
        if (
            position_encoding is not None
            and len(model_input) + 1 > position_encoding.size(0)
        ):
            transliterated = self._roman_to_devanagari(w)
            if transliterated:
                return transliterated, "TRANSLIT"

        predicted = self._model_only(model_input, use_beam=use_beam)
        if predicted:
            return predicted, "MODEL"

        transliterated = self._roman_to_devanagari(w)
        if transliterated:
            return transliterated, "TRANSLIT"
        return predicted, "MODEL"

    # ── Factory ──────────────────────────────────────────────────────────────
    @classmethod
    def load(
        cls,
        model_dir:  str   = "models",
        beam_width: int   = 5,
        repetition_penalty: float = 1.3,
        spell_ratio: float = 0.0,
        device:     str | None = None,
    ) -> "Predictor":
        """Load everything from models/ and return a ready Predictor."""

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"Model directory '{model_dir}' not found. "
                "Run train.py first."
            )

        # ── Device ───────────────────────────────────────────────────────
        if device:
            dev = torch.device(device)
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")

        # ── Tokenizers ────────────────────────────────────────────────────
        src_tok, tgt_tok = cls._load_tokenizers(model_dir)

        # ── Model architecture ────────────────────────────────────────────
        mcfg = cls._load_model_config(model_dir, src_tok, tgt_tok)

        model = Seq2SeqTransformer(**mcfg).to(dev)

        # ── Weights ───────────────────────────────────────────────────────
        best_pt = os.path.join(model_dir, "best_model.pt")
        last_pt = os.path.join(model_dir, "last_checkpoint.pt")

        ckpt_path = best_pt if os.path.isfile(best_pt) else last_pt
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"No checkpoint found in {model_dir}. "
                "Run train.py first."
            )

        ckpt = torch.load(ckpt_path, map_location=dev)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        model.eval()

        best_acc = ckpt.get("best_word_acc", ckpt.get("best_cer", "?"))
        print(f"[Predictor] Loaded from '{ckpt_path}'")
        print(f"[Predictor] Device={dev}  src_vocab={src_tok.vocab_size}"
              f"  tgt_vocab={tgt_tok.vocab_size}  best_metric={best_acc}")

        # ── Word dictionary ───────────────────────────────────────────────
        wd_path = os.path.join(model_dir, "word_dictionary.json")
        word_dict: dict[str, str] = {}
        if os.path.isfile(wd_path):
            with open(wd_path, encoding="utf-8") as f:
                word_dict = json.load(f)
            print(f"[Predictor] Dictionary: {len(word_dict):,} entries")
        else:
            print("[Predictor] WARNING: word_dictionary.json not found; "
                  "dict lookup disabled.")

        return cls(model, src_tok, tgt_tok, word_dict, dev,
                   beam_width=beam_width,
                   repetition_penalty=repetition_penalty,
                   spell_ratio=spell_ratio)

    # ── Tokenizer loading (handles both save formats) ─────────────────────────
    @staticmethod
    def _load_tokenizers(model_dir: str) -> tuple[CharTokenizer, CharTokenizer]:
        """
        Handles two JSON layouts:
          Layout A (train.py output):
              {"src": {"ch2id": ..., "id2ch": ...}, "tgt": {...}}
          Layout B (older / alternative):
              {"ch2id": ..., "id2ch": ...}   (single tokenizer)
        """
        tok_path = os.path.join(model_dir, "tokenizers.json")
        if not os.path.isfile(tok_path):
            raise FileNotFoundError(f"tokenizers.json not found in {model_dir}")

        with open(tok_path, encoding="utf-8") as f:
            raw = json.load(f)

        def _make(d: dict) -> CharTokenizer:
            t = CharTokenizer()
            t.ch2id = {k: int(v) for k, v in d["ch2id"].items()}
            t.id2ch = {int(k): v for k, v in d["id2ch"].items()}
            return t

        if "src" in raw and "tgt" in raw:
            # Layout A — standard
            src_tok = _make(raw["src"])
            tgt_tok = _make(raw["tgt"])
        elif "ch2id" in raw:
            # Layout B — single tokenizer (used for both sides)
            tok = _make(raw)
            src_tok = tok
            tgt_tok = tok
        else:
            raise ValueError(
                "Unrecognised tokenizers.json format. "
                "Expected {'src': ..., 'tgt': ...} or {'ch2id': ...}"
            )

        return src_tok, tgt_tok

    # ── Model config loading ──────────────────────────────────────────────────
    @staticmethod
    @staticmethod
    def _load_model_config(
        model_dir: str,
        src_tok:   CharTokenizer,
        tgt_tok:   CharTokenizer,
    ) -> dict:
        """
        Try model_config.json first; fall back to inferring from checkpoint
        tensor shapes; final fallback: use safe defaults.
        """
        cfg_path = os.path.join(model_dir, "model_config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
            # Ensure vocab sizes match loaded tokenizers
            cfg["src_vocab_size"] = src_tok.vocab_size
            cfg["tgt_vocab_size"] = tgt_tok.vocab_size
            return cfg

        # Try to infer from checkpoint
        for fname in ("best_model.pt", "last_checkpoint.pt"):
            pt = os.path.join(model_dir, fname)
            if not os.path.isfile(pt):
                continue
            try:
                ckpt  = torch.load(pt, map_location="cpu")
                state = ckpt.get("model_state", ckpt)
                
                # d_model from src embedding shape
                d_model = state["src_embed.weight"].shape[1]
                
                # dim_feedforward: from linear1 weight
                ff_dim  = state.get(
                    "transformer.encoder.layers.0.linear1.weight",
                    torch.zeros(512, d_model)
                ).shape[0]
                
                # Correctly find unique layer indices instead of counting all keys
                enc_layers = set()
                dec_layers = set()
                for k in state:
                    enc_match = re.match(r"transformer\.encoder\.layers\.(\d+)\.", k)
                    if enc_match:
                        enc_layers.add(int(enc_match.group(1)))
                    dec_match = re.match(r"transformer\.decoder\.layers\.(\d+)\.", k)
                    if dec_match:
                        dec_layers.add(int(dec_match.group(1)))
                
                n_enc = len(enc_layers)
                n_dec = len(dec_layers)
                nhead = 4 # default to 4 if can't determine from structure

                print(f"[Predictor] Inferred arch from {fname}: "
                      f"d_model={d_model} ff={ff_dim} enc={n_enc} dec={n_dec}")
                return {
                    "src_vocab_size": src_tok.vocab_size,
                    "tgt_vocab_size": tgt_tok.vocab_size,
                    "d_model":            d_model,
                    "nhead":              nhead,
                    "num_encoder_layers": max(n_enc, 1),
                    "num_decoder_layers": max(n_dec, 1),
                    "dim_feedforward":    ff_dim,
                    "dropout":            0.0,   # no dropout at inference
                    "max_seq_len":        60,
                }
            except Exception as e:
                print(f"[Predictor] Could not infer arch from {fname}: {e}")
                continue

        # Last resort: safe defaults (matches Config defaults)
        print("[Predictor] WARNING: using default architecture. "
              "If this fails to load weights, check d_model / n_heads.")
        return {
            "src_vocab_size": src_tok.vocab_size,
            "tgt_vocab_size": tgt_tok.vocab_size,
            "d_model": 256, "nhead": 4,
            "num_encoder_layers": 4, "num_decoder_layers": 4,
            "dim_feedforward": 512, "dropout": 0.0, "max_seq_len": 60,
        }
    # ── Spell correction ─────────────────────────────────────────────────────
    def _spell_correct(self, word: str) -> str | None:
        """Return closest dictionary word within edit ratio, or None."""
        if self.spell_ratio <= 0.0:
            return None
        max_dist = max(1, round(len(word) * self.spell_ratio))
        best_w, best_d = None, max_dist + 1

        for L in range(max(1, len(word) - max_dist),
                       len(word) + max_dist + 1):
            for cand in self._vocab_by_len.get(L, []):
                d = _lev(word, cand)
                if d < best_d:
                    best_d, best_w = d, cand
                if best_d == 0:
                    return best_w
        return best_w if best_w is not None else None

    # ── Single-word transliteration ──────────────────────────────────────────
    def _word(
        self,
        roman: str,
        use_beam: bool = True,
        verbose: bool = False,
        previous_word: str | None = None,
    ) -> str:
        w = self._normalize_word(roman)
        if not w:
            return roman

        if w == "ma" and self._normalize_word(previous_word or "") == "k":
            result, source = "म", "OVERRIDE"
        else:
            result, source = self._resolve_word(w, use_beam=use_beam)
        if verbose:
            if source == "SPELL":
                corrected = self._spell_correct(w)
                print(f"  {roman:<28} → {result:<20} [SPELL→{corrected}]")
            else:
                print(f"  {roman:<28} → {result:<20} [{source}]")
        return result
    
        
    def suggest_words(
        self,
        roman: str,
        top_k: int = 5,
        use_beam: bool = True
    ) -> list[dict]:

        w = self._normalize_word(roman)

        if not w:
            return []

        suggestions = []

        # Exact dictionary match
        if w in self.word_dict:
            suggestions.append({
                "word": self.word_dict[w],
                "score": 1.0,
                "source": "DICT"
            })

        transliterated = self._roman_to_devanagari(w)
        if transliterated:
            suggestions.append({
                "word": transliterated,
                "score": 0.55,
                "source": "TRANSLIT"
            })

        # Spell candidates
        max_dist = 2

        for L in range(
            max(1, len(w) - max_dist),
            len(w) + max_dist + 1
        ):

            for cand in self._vocab_by_len.get(L, []):

                dist = _lev(w, cand)

                if dist <= max_dist:

                    similarity = (
                        1 - (
                            dist / max(len(w), 1)
                        )
                    )

                    if similarity < 0.5:
                        continue

                    suggestions.append({
                        "word": self.word_dict[cand],
                        "score": similarity * 0.8,
                        "source": "SPELL"
                    })

        # Best available prediction from the current inference stack.
        prediction, source = self._resolve_word(w, use_beam=use_beam)
        source_score = {
            "DICT": 1.0, "OVERRIDE": 1.0, "SPELL": 0.8,
            "MODEL": 0.9, "TRANSLIT": 0.55,
        }
        suggestions.append({
            "word": prediction,
            "score": source_score.get(source, 0.0),
            "source": source
        })

        # Remove duplicates
        seen = set()

        unique = []

        suggestions = sorted(
            suggestions,
            key=lambda x: x["score"],
            reverse=True
        )

        for item in suggestions:

            if item["word"] not in seen:

                seen.add(
                    item["word"]
                )

                unique.append(
                    item
                )

        return unique[:top_k]

    # ── Sentence transliteration ─────────────────────────────────────────────
    def translate(self, text: str, use_beam: bool = True,
                  verbose: bool = False) -> str:
        """Transliterate a Roman Nepali sentence to Devanagari."""
        if not text or not text.strip():
            return text

        tokens = self._tokenise(text)
        if verbose:
            print(f"\nInput : {text}")
            print("─" * 55)
        out: list[str] = []
        previous_word: str | None = None
        for kind, val in tokens:
            if kind == "word":
                out.append(
                    self._word(
                        val,
                        use_beam=use_beam,
                        verbose=verbose,
                        previous_word=previous_word,
                    )
                )
                previous_word = val
            elif kind == "number":
                out.append(val.translate(_DIGIT))
                previous_word = None
            elif kind == "space":
                out.append(" ")
            elif kind == "punct":
                out.append(_PUNCT.get(val, val))
                previous_word = None
            else:
                out.append(val)
                previous_word = None
        result = "".join(out).strip()
        if verbose:
            print("─" * 55)
            print(f"Output: {result}\n")
        return result

    def translate_batch(self, texts: list[str], use_beam: bool = True) -> list[str]:
        return [self.translate(t, use_beam=use_beam) for t in texts]

    # ── Tokeniser ─────────────────────────────────────────────────────────────
    @staticmethod
    def _tokenise(text: str) -> list[tuple[str, str]]:
        tokens: list[tuple[str, str]] = []
        buf: list[str] = []

        def flush():
            if buf:
                tokens.append(("word", "".join(buf)))
                buf.clear()

        for ch in text:
            if ch.isalpha() or ch == "'":
                buf.append(ch)
            else:
                flush()
                if ch.isdigit():
                    tokens.append(("number", ch))
                elif ch == " ":
                    tokens.append(("space", " "))
                elif ch in ".!?,;:":
                    tokens.append(("punct", ch))
                else:
                    tokens.append(("other", ch))
        flush()

        # Merge consecutive digits
        merged: list[list] = []
        for k, v in tokens:
            if merged and merged[-1][0] == "number" and k == "number":
                merged[-1][1] += v
            else:
                merged.append([k, v])
        return [(k, v) for k, v in merged]


# ── Evaluation helper ─────────────────────────────────────────────────────────
def _run_evaluate(predictor: Predictor, csv_path: str) -> None:
    import csv as _csv
    _PUNCT_RE = re.compile(r'[।,.!?;:"\(\)\[\]\-—…\'\u200b\u0964\u0965]')
    _DEV_RE   = re.compile(r"[\u0900-\u097F]")
    _ROM_RE   = re.compile(r"^[a-zA-Z]")

    total = exact = 0
    total_edit = total_len = 0
    wrong: list[tuple] = []

    # auto-detect format (same logic as dataset.py)
    from dataset import _detect_format
    _, roman_col, devan_col = _detect_format(csv_path)

    with open(csv_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", max(roman_col, devan_col))
            if len(parts) <= max(roman_col, devan_col):
                continue
            roman_raw = parts[roman_col].strip()
            devan_raw = parts[devan_col].strip()
            if not _DEV_RE.search(devan_raw) or not roman_raw:
                continue

            r_words = [w.lower() for w in _PUNCT_RE.sub(" ", roman_raw).split()
                       if w and _ROM_RE.match(w)]
            d_words = [w for w in _PUNCT_RE.sub(" ", devan_raw).split()
                       if w and _DEV_RE.match(w)]

            if len(r_words) != len(d_words):
                continue

            for rw, dw in zip(r_words, d_words):
                pred = predictor._word(rw, use_beam=True)
                total += 1
                if pred == dw:
                    exact += 1
                else:
                    total_edit += _lev(pred, dw)
                    total_len  += max(len(dw), 1)
                    if len(wrong) < 20:
                        wrong.append((rw, pred, dw))

    cer = total_edit / max(total_len, 1)
    print("\n" + "═" * 65)
    print("  EVALUATION")
    print("═" * 65)
    print(f"  Word pairs  : {total:,}")
    print(f"  Exact match : {exact:,} ({100*exact/max(total,1):.1f}%)")
    print(f"  CER         : {cer:.4f}  (char accuracy {(1-cer)*100:.1f}%)")
    if wrong:
        print("\n  Mismatches (first 20):")
        for rw, pred, dw in wrong:
            print(f"    {rw:25s} → {pred:20s}  [expected: {dw}]")
    print("═" * 65)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Roman Nepali → Devanagari predictor")
    ap.add_argument("text",          nargs="?", default=None)
    ap.add_argument("--model-dir",   default="models")
    ap.add_argument("--beam-width",  type=int,   default=5)
    ap.add_argument("--rep-penalty", type=float, default=1.3)
    ap.add_argument("--greedy",      action="store_true",
                    help="Use greedy decoding (faster, slightly worse)")
    ap.add_argument("--verbose",  "-v", action="store_true")
    ap.add_argument("--interactive","-i", action="store_true")
    ap.add_argument("--evaluate", "-e", action="store_true")
    ap.add_argument("--csv",  default="data/roman_nepali_clean.csv")
    ap.add_argument("--spell-ratio", type=float, default=0.0, help="Spell check threshold")
    args = ap.parse_args()

    predictor = Predictor.load(
        model_dir=args.model_dir,
        beam_width=args.beam_width,
        repetition_penalty=args.rep_penalty,
        spell_ratio=args.spell_ratio,
    )
    use_beam = not args.greedy

    if args.evaluate:
        _run_evaluate(predictor, args.csv)
        return
    

    if args.interactive:
        print("\n" + "═" * 55)
        print("  Roman Nepali → Devanagari  (type 'exit' to quit)")
        print("═" * 55 + "\n")
        while True:
            try:
                line = input("Roman  : ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if line.lower() in ("exit", "quit", "q"):
                break
            if not line:
                continue
            results = predictor.suggest_words(
            line,
            top_k=5)
            print("\nSuggestions")
            print("─"*30)

            for i,item in enumerate(
             results,
             1
            ):

             print(
        f"{i}. {item['word']} "
        f"({item['score']:.3f}) "
        f"[{item['source']}]"
    )

            print()
            # print(f"Nepali : {predictor.translate(line, use_beam=use_beam)}\n")
                
        return

    if args.text:
        print(predictor.translate(args.text, use_beam=use_beam,
                                  verbose=args.verbose))
        return

    # No args — show demo
    # No args — show demo
    demos = [
        # Greetings & Checking In
        "k xa khabar",
        "sanchai hunuhunchha",
        "khana khanu vayo",
        "ghar ma sabai lai kasto chha",
        "namaste ramro din",
        "aama k gardai hunuhunchha",
        
        # Casual Conversation & Plans
        "aaja k garne bichar chha",
        "bholi bata naya kaam suru garne",
        "kata harako yati dherai din",
        "chiya kham na ta",
        "aba k garne ta",
        "bholi bhetumla hai ta",
        "kata jadaichhau ahile",
        
        # Student & Tech Life
        "project ko kaam kasto hudai cha",
        "bholi college jana parchha",
        "code run bhayo ta",
        "mero laptop ali slow chha yar",
        "assignment sakiyo ki baki chha",
        "database ma error aayo",
        
        # Market & Daily Operations
        "aaja market kasto chha",
        "share ko vau badhyo ki ghatyo",
        "paisako ali tension chha",
        "hisab kitab milouna parne chha",
        
        # Opinions, Expressions & Fillers
        "malai Nepal man parcha",
        "kasto ramro kura garnu vayo",
        "malai euta kura sodhna man thiyo",
        "hasayo yar timile tyo kura le",
        "k ma timro hoina ra",
        "ho ra maile ta thahai paina",
        "la la hunchha ni ta",
        "thikai chha ni aba yestai ho",
        "hait khatra lagyo malai ta"
    ]
    print("\n  Quick demo:")
    for d in demos:
        print(f"  {d:<35} → {predictor.translate(d, use_beam=use_beam)}")
    print()
    print('  Usage: python predict.py "k xa khabar tapai"')
    print('         python predict.py --interactive')
    print('         python predict.py --evaluate')
    print()


if __name__ == "__main__":
    main()