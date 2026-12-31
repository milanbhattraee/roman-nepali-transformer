#!/usr/bin/env python3
"""Summarise data/roman_nepali_clean.csv into models/wordlist.npz for ranking.

Only needs re-running when the CSV changes:
    python3 tools/build_wordlist.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.bloom import Bloom  # noqa: E402


def main() -> None:
    words: set[str] = set()
    pairs: set[str] = set()
    with open(ROOT / "data" / "roman_nepali_clean.csv", encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for devanagari, roman in rows:
            devanagari = devanagari.strip()
            words.add(devanagari)
            pairs.add(f"{roman.strip().lower()} {devanagari}")
    target = ROOT / "models" / "wordlist.npz"
    np.savez(target, words=Bloom.build(words).to_array(), pairs=Bloom.build(pairs).to_array())
    print(f"{len(words):,} words, {len(pairs):,} pairs -> {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
