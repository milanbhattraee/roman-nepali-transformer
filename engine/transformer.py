"""NumPy re-implementation of model.Seq2SeqTransformer for inference.

Produces the same logits as the PyTorch model, but keeps a key/value cache so
each decoding step only computes the newest character, and scores all beams in
one batch.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SOS, EOS, UNK, EOW = 1, 2, 3, 4
_NEVER = [0, SOS, UNK]  # tokens that must not appear in the output


def _norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    centred = x - x.mean(-1, keepdims=True)
    variance = np.square(centred).mean(-1, keepdims=True)
    return centred / np.sqrt(variance + 1e-5) * weight + bias


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


class _Attention:
    def __init__(self, w: dict[str, np.ndarray], prefix: str, heads: int) -> None:
        # Weights are stored transposed so that x @ W works directly.
        self.q, self.k, self.v = (
            np.ascontiguousarray(part.T)
            for part in np.split(w[f"{prefix}.in_proj_weight"], 3)
        )
        self.qb, self.kb, self.vb = np.split(w[f"{prefix}.in_proj_bias"], 3)
        self.o = np.ascontiguousarray(w[f"{prefix}.out_proj.weight"].T)
        self.ob = w[f"{prefix}.out_proj.bias"]
        self.heads = heads

    def _heads(self, x: np.ndarray) -> np.ndarray:  # (B,T,D) -> (B,H,T,D/H)
        b, t, d = x.shape
        return x.reshape(b, t, self.heads, d // self.heads).transpose(0, 2, 1, 3)

    def keys_values(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._heads(x @ self.k + self.kb), self._heads(x @ self.v + self.vb)

    def __call__(self, x: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        b, t, d = x.shape
        q = self._heads(x @ self.q + self.qb)
        weights = _softmax(q @ k.swapaxes(-1, -2) / math.sqrt(d // self.heads))
        return (weights @ v).transpose(0, 2, 1, 3).reshape(b, t, d) @ self.o + self.ob


class _Layer:
    def __init__(self, w: dict[str, np.ndarray], prefix: str, heads: int, decoder: bool) -> None:
        self.self_attn = _Attention(w, f"{prefix}.self_attn", heads)
        self.cross = _Attention(w, f"{prefix}.multihead_attn", heads) if decoder else None
        self.w1 = np.ascontiguousarray(w[f"{prefix}.linear1.weight"].T)
        self.b1 = w[f"{prefix}.linear1.bias"]
        self.w2 = np.ascontiguousarray(w[f"{prefix}.linear2.weight"].T)
        self.b2 = w[f"{prefix}.linear2.bias"]
        self.norms = [
            (w[f"{prefix}.norm{i}.weight"], w[f"{prefix}.norm{i}.bias"])
            for i in range(1, 4 if decoder else 3)
        ]

    def feed_forward(self, x: np.ndarray) -> np.ndarray:
        hidden = _norm(x, *self.norms[-1]) @ self.w1 + self.b1
        return x + np.maximum(hidden, 0.0) @ self.w2 + self.b2


class NumpyTransformer:
    def __init__(self, path: str | Path) -> None:
        with np.load(path) as archive:
            meta = json.loads(str(archive["__meta__"]))
            w = {k: archive[k].astype(np.float32) for k in archive.files if k != "__meta__"}
        d_model = w["src_embed.weight"].shape[1]
        heads = meta["nhead"]
        self.scale = math.sqrt(d_model)
        self.src_embed = w["src_embed.weight"]
        self.tgt_embed = w["tgt_embed.weight"]
        self.out_weight = np.ascontiguousarray(self.tgt_embed.T)
        self.out_bias = w["output_proj.bias"]
        self.positions = w["pos_enc.pe"]
        self.max_len = len(self.positions)
        self.enc_norm = (w["transformer.encoder.norm.weight"], w["transformer.encoder.norm.bias"])
        self.dec_norm = (w["transformer.decoder.norm.weight"], w["transformer.decoder.norm.bias"])
        self.encoder = [
            _Layer(w, f"transformer.encoder.layers.{i}", heads, False)
            for i in range(meta["encoder_layers"])
        ]
        self.decoder = [
            _Layer(w, f"transformer.decoder.layers.{i}", heads, True)
            for i in range(meta["decoder_layers"])
        ]

    def encode(self, src: list[int]) -> np.ndarray:
        x = (self.src_embed[src] * self.scale + self.positions[: len(src)])[None]
        for layer in self.encoder:
            h = _norm(x, *layer.norms[0])
            x = x + layer.self_attn(h, *layer.self_attn.keys_values(h))
            x = layer.feed_forward(x)
        return _norm(x, *self.enc_norm)

    def step(self, tokens, position: int, cross, cache) -> np.ndarray:
        """Next-token logits (B, V) for B beams; `cache` is extended in place."""
        x = (self.tgt_embed[tokens] * self.scale + self.positions[position])[:, None]
        for i, layer in enumerate(self.decoder):
            h = _norm(x, *layer.norms[0])
            k, v = layer.self_attn.keys_values(h)
            if cache[i] is not None:
                k = np.concatenate((cache[i][0], k), axis=2)
                v = np.concatenate((cache[i][1], v), axis=2)
            cache[i] = (k, v)
            x = x + layer.self_attn(h, k, v)
            x = x + layer.cross(_norm(x, *layer.norms[1]), *cross[i])
            x = layer.feed_forward(x)
        return _norm(x[:, 0], *self.dec_norm) @ self.out_weight + self.out_bias

    def beam_search(
        self, src: list[int], width: int = 4, length_power: float = 0.6
    ) -> list[tuple[float, list[int]]]:
        """Finished hypotheses, best first, as (normalised log-prob, token ids).

        Unlike the original beam search this only stops once no unfinished beam
        can still beat the results already found, so words are never cut short.
        """
        memory = self.encode(src)
        cross = [layer.cross.keys_values(memory) for layer in self.decoder]
        cache: list = [None] * len(self.decoder)
        limit = min(max(len(src) * 3, 15), self.max_len - 1)

        def normalise(score: float, length: int) -> float:
            return score / ((5 + length) / 6) ** length_power

        sequences: list[list[int]] = [[]]
        scores = np.zeros(1, dtype=np.float32)
        last = np.array([SOS])
        done: list[tuple[float, list[int]]] = []

        for position in range(limit):
            logp = _log_softmax(self.step(last, position, cross, cache))
            logp[:, _NEVER] = -np.inf
            total = scores[:, None] + logp
            for beam, sequence in enumerate(sequences):
                if sequence:
                    end = max(float(total[beam, EOW]), float(total[beam, EOS]))
                    done.append((normalise(end, len(sequence)), sequence))
            total[:, [EOS, EOW]] = -np.inf

            flat = total.ravel()
            best = np.argpartition(flat, -width)[-width:]
            best = best[np.argsort(flat[best])[::-1]]
            parents, last = np.divmod(best, total.shape[1])
            scores = flat[best]
            sequences = [sequences[p] + [int(t)] for p, t in zip(parents, last)]
            cache = [(k[parents], v[parents]) for k, v in cache]

            if len(done) >= width:
                done.sort(key=lambda item: item[0], reverse=True)
                del done[width:]
                # Scores only fall, so this bounds what any open beam can reach.
                if normalise(float(scores[0]), limit) < done[0][0] and (
                    normalise(float(scores[0]), position + 1) < done[-1][0]
                ):
                    break
        done.sort(key=lambda item: item[0], reverse=True)
        return done[:width]
