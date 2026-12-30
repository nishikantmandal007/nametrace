# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Chinese given-name gender model (Han characters and pinyin).

Built from the Chinese Names Corpus (wainshine, Apache-2.0, ~1.05M labelled
names) by tools/build_chinese.py. The corpus is ~64% male; probabilities are
re-centred so a name with no signal comes out at 0.5.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

HAN = re.compile(r"[㐀-鿿豈-﫿]")


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class _Counts:
    def __init__(self, data, prefix: str):
        self.keys = data[f"{prefix}_keys"]
        self.f = data[f"{prefix}_f"]
        self.n = data[f"{prefix}_n"]

    def get(self, k: str) -> Tuple[int, int]:
        b = k.encode("utf-8")
        if len(b) > self.keys.dtype.itemsize:
            return 0, 0
        i = int(np.searchsorted(self.keys, b))
        if i < len(self.keys) and self.keys[i] == b:
            return int(self.f[i]), int(self.n[i])
        return 0, 0


class ChineseGender:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.given = _Counts(d, "given")
        self.first = _Counts(d, "first")
        self.last = _Counts(d, "last")
        self.pinyin = _Counts(d, "pinyin")
        self.surnames = {s.decode() for s in d["surnames"]}
        self.pinyin_surnames = {s.decode() for s in d["pinyin_surnames"]}
        tot_f = int(self.first.f.sum())
        tot_n = int(self.first.n.sum())
        self.prior = _logit(tot_f / tot_n)

    def _centred(self, f: int, n: int, k: float = 1.0) -> float:
        """Log-odds female with Laplace smoothing toward the corpus prior,
        then re-centred so that 'no information' is 0."""
        p0 = 1 / (1 + math.exp(-self.prior))
        p = (f + k * 2 * p0) / (n + 2 * k)
        return _logit(p) - self.prior

    def split(self, full: str) -> Tuple[Optional[str], str]:
        full = "".join(ch for ch in full if HAN.match(ch))
        if len(full) >= 3 and full[:2] in self.surnames:
            return full[:2], full[2:]
        if len(full) >= 2 and full[:1] in self.surnames:
            return full[:1], full[1:]
        return None, full

    def given_name(self, given: str) -> Optional[Tuple[float, float]]:
        """(p_female, evidence_weight) for a Han given name (no surname), or
        None when none of its characters are known."""
        if not given or len(given) > 3:
            return None
        f, n = self.given.get(given)
        if n >= 5:
            z = self._centred(f, n)
            weight = min(1.0, 0.5 + math.log10(n) / 4)
            return 1 / (1 + math.exp(-z)), weight
        z, seen = 0.0, 0
        for table, ch in ((self.first, given[0]), (self.last, given[-1])):
            cf, cn = table.get(ch)
            if cn:
                z += self._centred(cf, cn, k=3.0)
                seen += cn
        if not seen:
            return None
        if len(given) == 1:
            z /= 2  # first == last char; avoid double counting
        return 1 / (1 + math.exp(-z)), 0.7 if seen >= 20 else 0.4

    def han(self, text: str) -> Optional[Tuple[float, float]]:
        """(p_female, evidence_weight) for a full name written in Han characters."""
        sur, given = self.split(text)
        return self.given_name(given)

    def romanised(self, given_key: str) -> Optional[Tuple[float, int]]:
        """(p_female, count) for a pinyin given name like 'fang' or 'jianguo'."""
        f, n = self.pinyin.get(given_key)
        if n < 5:
            return None
        z = self._centred(f, n, k=2.0)
        return 1 / (1 + math.exp(-z)), n
