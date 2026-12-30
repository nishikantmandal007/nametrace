"""One-off converter: original torch .pth checkpoints -> NumPy .npz.

Only needed by maintainers; torch is NOT a runtime dependency.
    pip install torch && python tools/convert_torch_weights.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

MODELS = Path(__file__).resolve().parents[1] / "nametrace" / "models"


def convert(name: str, heads, label_keys):
    ckpt = torch.load(MODELS / f"{name}.pth", map_location="cpu", weights_only=False)
    arrays = {k: v.numpy().astype(np.float16) for k, v in ckpt["model_state_dict"].items()}
    labels = {}
    for head, key in label_keys.items():
        idx2 = ckpt[key]
        labels[head] = [idx2[i] for i in range(len(idx2))]
    meta = {
        "num_layers": ckpt.get("num_layers", 2),
        "hidden_dim": ckpt.get("hidden_dim", 128),
        "embed_dim": ckpt.get("embed_dim", 64),
        "max_len": 50,
        "char2idx": ckpt["char2idx"],
        "heads": heads,
        "labels": labels,
    }
    arrays["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
    out = MODELS / f"{name}.npz"
    np.savez_compressed(out, **arrays)
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    convert("demographics", ["gender_classifier", "region_classifier"],
            {"gender_classifier": "idx2gender", "region_classifier": "idx2region"})
    sys.exit(0)
