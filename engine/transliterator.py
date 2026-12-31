"""Roman Nepali -> Devanagari, one word or a whole text at a time.

Order of preference for a word:
  1. what the user taught the app
  2. curated everyday words and verbs  (engine/common_words.txt, verbs.py)
  3. the training dictionary           (models/word_dictionary.json)
  4. curated word + case ending        (ghar + ma -> घरमा)
  5. the trained neural model, re-ranked with words attested in the dataset
  6. letter-by-letter rules            (only for absurdly long input)
"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .bloom import Bloom
from .rules import roman_to_devanagari
from .transformer import EOS, UNK, NumpyTransformer
from .verbs import VERB_FORMS

# PyInstaller unpacks bundled data below sys._MEIPASS.
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))

_BEAMS = 6
_BH_FOR_V = -1.5

_SUFFIXES = {
    "ko": "को", "ka": "का", "ki": "की", "lai": "लाई", "le": "ले", "ma": "मा",
    "bata": "बाट", "sanga": "सँग", "samma": "सम्म", "dekhi": "देखि",
    "haru": "हरू", "harulai": "हरूलाई", "harule": "हरूले",
    "haruko": "हरूको", "haruma": "हरूमा", "harusanga": "हरूसँग", "harubata": "हरूबाट",
}
_SUFFIXES_BY_LENGTH = sorted(_SUFFIXES, key=len, reverse=True)
# Endings used to estimate how established a word is in the dataset.
_FAMILY = (
    "को", "का", "की", "लाई", "ले", "मा", "हरू", "हरु", "बाट", "सँग", "देखि", "सम्म",
    "पनि", "नै", "कै", "हरूको", "हरूलाई", "हरूले", "द्वारा", "भित्र", "भन्दा", "सहित",
)
# "ma" is म ("I") at the start of a clause and मा ("in/at") after a noun.
_BEFORE_SUBJECT = frozenset(
    "k ke ra tara ani ki kina aba aaja aja bholi hijo ahile aile ho hoina ta ni hai kahile "
    "rati bihana beluka sadhai kasari kinabhane kinavane bhane vane pani yadi jaba ek la are huncha hunchha".split()
)

_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
_TOKENS = re.compile(
    r"(?P<keep>\w+://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+)"
    r"|(?P<word>[A-Za-z]+(?:['’`][A-Za-z]+)*)"
    r"|(?P<number>\d+(?:[.,:/-]\d+)*)"
    r"|(?P<stop>\.(?!\.))"
    r"|(?P<other>\s+|\.{2,}|.)",
    re.DOTALL,
)


class Suggestion(NamedTuple):
    word: str
    source: str


def normalize(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def load_common_words(path: Path) -> dict[str, str]:
    words: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        romans, devanagari = line.split("=", 1)
        for roman in romans.split():
            words.setdefault(roman, devanagari.strip())
    return words


class Transliterator:
    def __init__(self, root: Path = ROOT) -> None:
        models = root / "models"
        tokenizers = json.loads((models / "tokenizers.json").read_text(encoding="utf-8"))
        self._src = tokenizers["src"]["ch2id"]
        self._tgt = {int(i): ch for i, ch in tokenizers["tgt"]["id2ch"].items()}
        self._net = NumpyTransformer(models / "engine.npz")
        with np.load(models / "wordlist.npz") as archive:
            self._words = Bloom.from_array(archive["words"])
            self._pairs = Bloom.from_array(archive["pairs"])
        self._common = {
            **VERB_FORMS,
            **load_common_words(root / "engine" / "common_words.txt"),  # these win
        }
        self._dictionary: dict[str, str] = json.loads(
            (models / "word_dictionary.json").read_text(encoding="utf-8")
        )
        self._learned: dict[str, str] = {}
        self._lock = threading.Lock()
        self._candidates = lru_cache(maxsize=20_000)(self._compute_candidates)

    # -- learning ---------------------------------------------------------
    def learn(self, roman: str, devanagari: str) -> None:
        self._learned[normalize(roman)] = devanagari

    def forget(self, roman: str) -> None:
        self._learned.pop(normalize(roman), None)

    # -- single words -----------------------------------------------------
    def suggest(self, roman: str, limit: int = 5, previous: str = "") -> list[Suggestion]:
        """Best guesses for one word, most likely first."""
        key = normalize(roman)
        if not key:
            return []
        found: dict[str, str] = {}
        if key in self._learned:
            found[self._learned[key]] = "learned"
        if key == "ma":
            before = normalize(previous)
            subject = not before or before in _BEFORE_SUBJECT
            for word in ("म", "मा") if subject else ("मा", "म"):
                found.setdefault(word, "context")
        if key in self._common:
            found.setdefault(self._common[key], "common")
        elif key in self._dictionary:
            found.setdefault(self._dictionary[key], "dictionary")
        elif inflected := self._inflect(key):
            found.setdefault(inflected, "common")
        if len(found) < limit:  # skip the network when the answer is already known
            for word in self._candidates(key):
                found.setdefault(word, "model")
        return [Suggestion(w, s) for w, s in list(found.items())[:limit]]

    def word(self, roman: str, previous: str = "") -> str:
        best = self.suggest(roman, 1, previous)
        return best[0].word if best else roman

    def _inflect(self, key: str) -> str | None:
        for suffix in _SUFFIXES_BY_LENGTH:
            stem = key[: -len(suffix)]
            if len(stem) >= 3 and key.endswith(suffix) and stem in self._common:
                return self._common[stem] + _SUFFIXES[suffix]
        return None

    def _compute_candidates(self, key: str) -> tuple[str, ...]:
        # Chat spelling: x is छ, and an initial v may be भ (vetera -> भेटेर). The
        # भ reading starts with a handicap so real व words (vikas) keep winning.
        plain = key.replace("x", "chh")
        variants = [(plain, 0.0)]
        if plain.startswith("v"):
            variants.append(("bh" + plain[1:], _BH_FOR_V))
        scored: dict[str, float] = {}
        for spelling, bonus in variants:
            if len(spelling) + 1 > self._net.max_len:
                continue
            src = [self._src.get(ch, UNK) for ch in spelling] + [EOS]
            with self._lock:  # one CPU-bound decode at a time keeps typing smooth
                hypotheses = self._net.beam_search(src, _BEAMS)
            for score, ids in hypotheses:
                word = "".join(self._tgt[i] for i in ids)
                total = bonus + self._rank(spelling, word, score)
                scored[word] = max(total, scored.get(word, -math.inf))
        if not scored:
            return (roman_to_devanagari(key),)
        return tuple(sorted(scored, key=scored.__getitem__, reverse=True))

    def _rank(self, roman: str, word: str, score: float) -> float:
        # Weights chosen on held-out dataset words; see README "Accuracy".
        family = sum(word + ending in self._words for ending in _FAMILY)
        return (
            2.0 * score
            + 2.0 * (f"{roman} {word}" in self._pairs)
            + 1.0 * (word in self._words)
            + 1.0 * math.log1p(family)
        )

    # -- running text -----------------------------------------------------
    def translate(self, text: str) -> str:
        """Convert a text, leaving links, emails and existing Devanagari alone."""
        out: list[str] = []
        previous = ""
        for match in _TOKENS.finditer(text):
            kind, value = match.lastgroup, match.group()
            if kind == "word":
                out.append(self.word(value, previous))
                previous = value
            elif kind == "number":
                out.append(value.translate(_DIGITS))
                previous = value
            elif kind == "stop":
                out.append("।")
                previous = ""
            else:
                out.append(value)
                if not value.isspace() or "\n" in value:
                    previous = ""
        return "".join(out)
