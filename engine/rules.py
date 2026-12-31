"""Letter-by-letter transliteration rules, taken unchanged from predict.py."""
from __future__ import annotations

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


def roman_to_devanagari(word: str) -> str:
    """Generic roman Nepali fallback with no word-specific rules."""
    w = word.lower()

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
