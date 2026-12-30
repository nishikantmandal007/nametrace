# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Hashed character n-gram logistic model for first names the lexicon lacks.

Inference is a sum over ~30 hashed weights: microseconds per name, no
third-party ML runtime. Trained by tools/train_ngram.py.
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import List

import numpy as np

N_MIN, N_MAX = 1, 5
DIM_BITS = 18


def features(key: str, dim_bits: int = DIM_BITS) -> List[int]:
    s = f"^{key}$"
    mask = (1 << dim_bits) - 1
    out = []
    for n in range(N_MIN, N_MAX + 1):
        for i in range(len(s) - n + 1):
            out.append(zlib.crc32(f"{n}{s[i:i + n]}".encode()) & mask)
    # Explicit suffix features: endings carry most of the gender signal
    # (-a, -i, -ben, -esh, -preet, -ova ...).
    for k in range(1, 5):
        if len(key) >= k:
            out.append(zlib.crc32(f"S{key[-k:]}".encode()) & mask)
    return out


class NgramGenderModel:
    def __init__(self, path: Path):
        data = np.load(path, allow_pickle=False)
        self.w = data["weights"].astype(np.float32)
        self.b = float(data["bias"])
        self.dim_bits = int(data["dim_bits"])

    def logit(self, key: str) -> float:
        """Log-odds that the first name is female."""
        if not key:
            return 0.0
        return self.b + float(self.w[features(key, self.dim_bits)].sum())

    def p_female(self, key: str) -> float:
        return 1.0 / (1.0 + math.exp(-self.logit(key)))
