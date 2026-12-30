# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Tiny, dependency-free (NumPy only) inference for the character BiLSTMs.

The original package shipped PyTorch checkpoints and needed the whole torch
runtime just to run two small LSTMs. This module re-implements the exact same
forward pass in NumPy, so predictions match the torch version (max prob. difference ~3e-4) while
the install shrinks from ~800 MB to a few MB.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable logistic.
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class NumpyBiLSTM:
    """Multi-layer bidirectional LSTM with linear heads, torch-compatible.

    Weights are loaded from an ``.npz`` file produced by
    ``tools/convert_torch_weights.py``. Stored as float16 to halve disk size,
    computed in float32.
    """

    def __init__(self, npz_path: Path):
        npz_path = Path(npz_path)
        data = np.load(npz_path, allow_pickle=False)
        meta = json.loads(str(data["__meta__"]))
        self.meta = meta
        self.num_layers: int = meta["num_layers"]
        self.hidden: int = meta["hidden_dim"]
        self.max_len: int = meta.get("max_len", 50)
        self.char2idx: Dict[str, int] = meta["char2idx"]
        self.heads: List[str] = meta["heads"]
        self.labels: Dict[str, List[str]] = meta.get("labels", {})

        f32 = lambda k: data[k].astype(np.float32)  # noqa: E731
        self.embedding = f32("embedding.weight")
        self.layers = []
        for layer in range(self.num_layers):
            dirs = []
            for suffix in ("", "_reverse"):
                w_ih = f32(f"lstm.weight_ih_l{layer}{suffix}")
                w_hh = f32(f"lstm.weight_hh_l{layer}{suffix}")
                b = f32(f"lstm.bias_ih_l{layer}{suffix}") + f32(f"lstm.bias_hh_l{layer}{suffix}")
                dirs.append((w_ih.T.copy(), w_hh.T.copy(), b))
            self.layers.append(dirs)
        self.head_weights = {
            h: (f32(f"{h}.weight").T.copy(), f32(f"{h}.bias")) for h in self.heads
        }

        self._start = self.char2idx.get("<START>", 0)
        self._end = self.char2idx.get("<END>", 0)
        self._pad = self.char2idx.get("<PAD>", 0)
        self._unk = self.char2idx.get("<UNK>", 0)

    # ------------------------------------------------------------------ encode
    def encode(self, names: List[str]) -> np.ndarray:
        """Encode names exactly like the original torch code (fixed length)."""
        out = np.full((len(names), self.max_len), self._pad, dtype=np.int64)
        c2i, unk = self.char2idx, self._unk
        for row, name in enumerate(names):
            ids = [self._start] + [c2i.get(ch, unk) for ch in name.lower()] + [self._end]
            ids = ids[: self.max_len]
            out[row, : len(ids)] = ids
        return out

    # ----------------------------------------------------------------- forward
    def _run_direction(self, x: np.ndarray, w_ih, w_hh, b, reverse: bool):
        batch, steps, _ = x.shape
        H = self.hidden
        h = np.zeros((batch, H), dtype=np.float32)
        c = np.zeros((batch, H), dtype=np.float32)
        outs = np.empty((batch, steps, H), dtype=np.float32)
        # Input projection for all timesteps at once (the bulk of the FLOPs).
        xw = x @ w_ih + b
        order = range(steps - 1, -1, -1) if reverse else range(steps)
        for t in order:
            g = xw[:, t] + h @ w_hh
            i = _sigmoid(g[:, :H])
            f = _sigmoid(g[:, H:2 * H])
            gg = np.tanh(g[:, 2 * H:3 * H])
            o = _sigmoid(g[:, 3 * H:])
            c = f * c + i * gg
            h = o * np.tanh(c)
            outs[:, t] = h
        return outs, h

    def forward(self, ids: np.ndarray) -> Dict[str, np.ndarray]:
        x = self.embedding[ids]
        h_fwd = h_bwd = None
        for fwd, bwd in self.layers:
            out_f, h_fwd = self._run_direction(x, *fwd, reverse=False)
            out_b, h_bwd = self._run_direction(x, *bwd, reverse=True)
            x = np.concatenate([out_f, out_b], axis=-1)
        feats = np.concatenate([h_fwd, h_bwd], axis=-1)
        return {h: feats @ w + b for h, (w, b) in self.head_weights.items()}

    def predict_proba(self, names: List[str], batch_size: int = 512) -> Dict[str, np.ndarray]:
        chunks: Dict[str, list] = {h: [] for h in self.heads}
        for i in range(0, len(names), batch_size):
            logits = self.forward(self.encode(names[i:i + batch_size]))
            for h in self.heads:
                chunks[h].append(softmax(logits[h]))
        return {h: np.concatenate(v) if v else np.zeros((0, 0)) for h, v in chunks.items()}
