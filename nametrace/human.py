# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Human-name vs. other-text classifier (companies, brands, usernames, phrases).

Looks at the whole string, not just the first word:
  * how strong each token is as a first name / surname (700k + 466k lexicons)
  * how common each token is as an ordinary word (wordfreq, 31 languages)
  * shape: digits, underscores, @/#, &, dots, casing, token count, titles
  * hashed token unigrams (learns "inc", "ltd", "news", "official", ...)
A logistic model over these features; trained by tools/train_human.py.
"""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path
from typing import List, Optional

import numpy as np

from .text import key as norm_key, to_latin

HASH_BITS = 16
_TOK = re.compile(r"[\s,]+")
_HAN = re.compile(r"[㐀-鿿]")
_REL = re.compile(r"\s+(?:s|d|w|c)\s*/\s*o\s+.*$|\s+(?:son|daughter|wife)\s+of\s+.*$", re.I)
_HANGUL_KANA = re.compile(r"[가-힯぀-ヿ]")


class WordFreq:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.keys = d["keys"]
        self.z = d["zipf10"]

    def zipf(self, k: str) -> float:
        if not k or len(k) > 24:
            return 0.0
        b = k.encode("ascii", "ignore")
        i = int(np.searchsorted(self.keys, b))
        if i < len(self.keys) and self.keys[i] == b:
            return self.z[i] / 10.0
        return 0.0


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & ((1 << HASH_BITS) - 1)


class HumanFeaturizer:
    """Turns a string into (dense feature vector, hashed sparse indices)."""

    DENSE = [
        "bias", "n1", "n2", "n3", "n4", "n5p",
        "fs_first", "ss_last", "fs_max", "ss_max", "known_frac", "unknown_frac",
        "z_max", "z_mean", "z_first", "z_last", "z_hi_count",
        "nameness_min", "nameness_mean", "first_is_name_not_word",
        "last_is_surname_not_word", "init_count",
        "has_digit", "digit_frac", "has_underscore", "has_at", "has_hash", "has_amp",
        "has_dot_word", "has_symbol", "all_lower", "all_upper", "no_space_long",
        "title", "han_name", "hangul_kana", "non_latin", "len_chars", "stop_count",
        "camel_case", "repeated_char",
    ]

    STOP = {"the", "of", "and", "for", "by", "with", "in", "on", "at", "to", "a", "an",
            "my", "your", "our", "official", "page", "club", "fan", "fans", "inc", "ltd",
            "llc", "pvt", "corp", "co", "group", "et", "le", "les", "du", "des", "pour"}

    def __init__(self, gender_engine, words: WordFreq, titles):
        self.g = gender_engine
        self.w = words
        self.titles = titles

    def _name_strength(self, k: str):
        hit = self.g.first_name(k)
        fs = 0.0 if hit is None else (1.0 if hit[0] is None else float(hit[1]))
        ss = float(self.g._surname_strength(k))
        return fs, ss

    @staticmethod
    def _cls(fs: float, ss: float, z: float) -> str:
        name = max(fs, ss)
        if z >= 4.5:
            return "W" if name < 6 else "NW"   # common word / name that is also a common word
        if fs >= 5 and fs >= ss:
            return "G"                          # given name
        if ss >= 5:
            return "S"                          # surname
        if z >= 3.0:
            return "w" if name < 4 else "nw"
        if name >= 2:
            return "n"
        return "U"                              # unknown token

    def features(self, text: str):
        raw = _REL.sub("", text).strip() or text.strip()
        lat = to_latin(raw)
        toks_raw = [t for t in _TOK.split(lat) if t]
        title = 0.0
        toks: List[str] = []
        inits = 0
        for t in toks_raw:
            k = norm_key(t)
            if not toks and k in self.titles and len(toks_raw) > 1:
                title = 1.0
                continue
            if len(k) == 1 and t.rstrip(".").isalpha():
                inits += 1
                continue
            if k:
                toks.append(k)
        n = len(toks)
        fs = [self._name_strength(k) for k in toks]
        zs = [self.w.zipf(k) for k in toks]
        f_first = fs[0][0] if n else 0.0
        s_last = fs[-1][1] if n else 0.0
        nameness = [max(a, b) - 1.5 * z for (a, b), z in zip(fs, zs)]
        known = sum(1 for a, b in fs if a >= 3 or b >= 3)
        letters = [c for c in raw if c.isalpha()]
        digits = sum(c.isdigit() for c in raw)
        han_name = 0.0
        if self.g._cn is not None and _HAN.search(raw) and not _HANGUL_KANA.search(raw):
            sur, given = self.g._cn.split(raw)
            han_name = 1.0 if sur and 1 <= len(given) <= 2 else 0.0
        d = {
            "bias": 1.0,
            "n1": float(n == 1), "n2": float(n == 2), "n3": float(n == 3),
            "n4": float(n == 4), "n5p": float(n >= 5),
            "fs_first": f_first / 9, "ss_last": s_last / 9,
            "fs_max": max((a for a, _ in fs), default=0) / 9,
            "ss_max": max((b for _, b in fs), default=0) / 9,
            "known_frac": known / n if n else 0.0,
            "unknown_frac": sum(1 for (a, b), z in zip(fs, zs) if a == 0 and b == 0 and z == 0) / n if n else 0.0,
            "z_max": max(zs, default=0) / 8, "z_mean": (sum(zs) / n / 8) if n else 0.0,
            "z_first": zs[0] / 8 if n else 0.0, "z_last": zs[-1] / 8 if n else 0.0,
            "z_hi_count": sum(1 for z in zs if z >= 4.0) / 3,
            "nameness_min": min(nameness, default=0) / 9, "nameness_mean": (sum(nameness) / n / 9) if n else 0.0,
            "first_is_name_not_word": float(n > 0 and f_first >= 4 and zs[0] < 4.0),
            "last_is_surname_not_word": float(n > 1 and s_last >= 4 and zs[-1] < 4.0),
            "init_count": min(inits, 3) / 3,
            "has_digit": float(digits > 0), "digit_frac": digits / max(len(raw), 1),
            "has_underscore": float("_" in raw), "has_at": float("@" in raw),
            "has_hash": float("#" in raw), "has_amp": float("&" in raw or " + " in raw),
            "has_dot_word": float(bool(re.search(r"\w\.\w{2,}", raw))),
            "has_symbol": float(bool(re.search(r"[^\w\s.,'\-&@#]", raw))),
            "all_lower": float(bool(letters) and raw == raw.lower() and raw != raw.upper()),
            "all_upper": float(len(letters) > 3 and raw == raw.upper()),
            "no_space_long": float(" " not in raw and len(raw) >= 12),
            "title": title, "han_name": han_name,
            "hangul_kana": float(bool(_HANGUL_KANA.search(raw))),
            "non_latin": float(lat != raw),
            "len_chars": min(len(raw), 60) / 60,
            "stop_count": min(sum(1 for k in toks if k in self.STOP), 3) / 3,
            "camel_case": float(bool(re.search(r"[a-z][A-Z]", raw))),
            "repeated_char": float(bool(re.search(r"(.)\1\1", raw.lower()))),
        }
        dense = np.array([d[k] for k in self.DENSE], dtype=np.float32)
        sparse = [_h("t:" + k) for k in toks]
        if n:
            sparse.append(_h("last:" + toks[-1]))
            # Conjunctions of coarse token classes give the linear model the
            # interactions it needs ("strong surname" + "common word" = business).
            cls = [self._cls(a, b, z) for (a, b), z in zip(fs, zs)]
            sparse.append(_h(f"c1:{cls[0]}"))
            sparse.append(_h(f"cL:{cls[-1]}:{n}"))
            sparse.append(_h(f"c1L:{cls[0]}:{cls[-1]}"))
            if n >= 3:
                sparse.append(_h(f"cM:{cls[1]}:{cls[-1]}"))
            for i, ((a, b), z) in enumerate(zip(fs, zs)):
                pos = "F" if i == 0 else ("L" if i == n - 1 else "M")
                sparse.append(_h(f"b:{pos}:{int(a) // 2}:{int(b) // 2}:{int(z)}"))
        for t in toks_raw:
            low = t.lower().strip(".")
            if low in {"inc", "ltd", "llc", "co", "corp", "pvt", "gmbh", "sa", "sarl", "bv", "ag", "plc", "srl", "enr", "ltee"}:
                sparse.append(_h("suffix"))
        return dense, sparse


class HumanModel:
    def __init__(self, path: Path, featurizer: HumanFeaturizer):
        d = np.load(path, allow_pickle=False)
        self.wd = d["dense"].astype(np.float32)
        self.ws = d["sparse"].astype(np.float32)
        self.threshold = float(d["threshold"]) if "threshold" in d.files else 0.5
        self.fz = featurizer

    def p_human(self, text: str) -> float:
        dense, sparse = self.fz.features(text)
        z = float(dense @ self.wd) + float(self.ws[sparse].sum())
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def predict(self, text: str):
        p = self.p_human(text)
        is_h = p >= self.threshold
        return is_h, (p if is_h else 1 - p)
