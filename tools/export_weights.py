#!/usr/bin/env python3
"""Convert models/last_checkpoint.pt into the compact file the app ships with.

Needs PyTorch, and only has to be re-run after re-training:
    python3 tools/export_weights.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def main() -> None:
    source = MODELS / "best_model.pt"
    if not source.is_file():
        source = MODELS / "last_checkpoint.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state", checkpoint)

    arrays = {
        # output_proj.weight is tied to tgt_embed.weight, so it is not stored twice.
        name: tensor.numpy().astype(np.float16)
        for name, tensor in state.items()
        if name != "output_proj.weight"
    }
    if not torch.equal(state["output_proj.weight"], state["tgt_embed.weight"]):
        sys.exit("output_proj and tgt_embed are not tied; the engine expects tied weights.")

    def layers(side: str) -> int:
        pattern = re.compile(rf"transformer\.{side}\.layers\.(\d+)\.")
        return 1 + max(int(m.group(1)) for k in state if (m := pattern.match(k)))

    config = json.loads((MODELS / "config.json").read_text())
    meta = {
        "nhead": config["nhead"],
        "encoder_layers": layers("encoder"),
        "decoder_layers": layers("decoder"),
    }
    target = MODELS / "engine.npz"
    np.savez_compressed(target, __meta__=np.array(json.dumps(meta)), **arrays)
    print(f"{source.name} -> {target.name}: {target.stat().st_size / 1e6:.1f} MB  {meta}")


if __name__ == "__main__":
    main()
