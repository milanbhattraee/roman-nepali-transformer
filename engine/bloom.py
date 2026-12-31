"""Compact set membership: 2.4M word pairs in ~3.6 MB instead of ~100 MB of CSV.

May rarely (<1%) report a false positive, never a false negative. It is only
used to rank candidates, so that is harmless.
"""
from __future__ import annotations

from hashlib import blake2b

import numpy as np

_PROBES = 7


class Bloom:
    def __init__(self, bits: bytes | bytearray) -> None:
        self.bits = bits
        self.size = len(bits) * 8

    @classmethod
    def build(cls, items, bits_per_item: int = 12) -> "Bloom":
        items = list(items)
        bloom = cls(bytearray(len(items) * bits_per_item // 8 + 1))
        for item in items:
            for bit in bloom._positions(item):
                bloom.bits[bit >> 3] |= 1 << (bit & 7)
        return bloom

    @classmethod
    def from_array(cls, array: np.ndarray) -> "Bloom":
        return cls(array.tobytes())

    def to_array(self) -> np.ndarray:
        return np.frombuffer(bytes(self.bits), dtype=np.uint8)

    def _positions(self, item: str):
        digest = blake2b(item.encode(), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "little")
        b = int.from_bytes(digest[8:], "little") | 1
        size = self.size
        return [(a + i * b) % size for i in range(_PROBES)]

    def __contains__(self, item: str) -> bool:
        bits = self.bits
        return all(bits[p >> 3] >> (p & 7) & 1 for p in self._positions(item))
