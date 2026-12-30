"""Build the compact gender/origin lexicons shipped in nametrace/data.

Sources (all aggregate name statistics, no personal records):
  * names-dataset v3 (philipperemy, Apache-2.0): ~730k first names, 105 countries
  * gender-guesser / Jörg Michael nam_dict.txt (GFDL): per-country gender codes, Europe++
  * naampy v0.11 lookup (CC0, Indian electoral rolls, 31 states, 465M records)

Usage:
  python tools/build_lexicon.py --names-dataset DIR --nam-dict FILE --naampy FILE \
      --out nametrace/data [--exclude KEYFILE]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nametrace.geo import COUNTRY2SUB, HUB_COUNTRIES  # noqa: E402
from nametrace.text import key  # noqa: E402

NAMDICT_COUNTRIES = (
    "GB IE US IT MT PT ES FR BE LU NL DE DE AT CH IS DK NO SE FI EE LV LT PL CZ SK HU "
    "RO BG BA HR XK MK ME RS SI AL GR RU BY MD UA AM AZ GE KZ TR SA IL CN IN JP KR VN --"
).split()
NAMDICT_CODE = {"M": 0.02, "1M": 0.10, "?M": 0.25, "?": 0.5, "?F": 0.75, "1F": 0.90, "F": 0.98}
SOUTH_ASIA = {"IN", "BD", "PK", "NP", "LK"}
MAX_KEY = 24


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "builtins" and name in {"dict", "list", "set", "tuple"}:
            return {"dict": dict, "list": list, "set": set, "tuple": tuple}[name]
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


def load_pkl(path):
    with gzip.open(path) as f:
        return _SafeUnpickler(f).load()


def rank_score(rank: float) -> float:
    return 1.0 / (rank ** 0.7)


# ----------------------------------------------------------------- loaders
_CJK = re.compile(r"^[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{1,8}$")
NATIVE = {}  # native CJK/Hangul/Kana spelling -> [sum_w*pf, sum_w, best_rank]


def names_dataset_first(path, exclude):
    raw = load_pkl(Path(path) / "first_names.pkl.gz")
    out = {}  # key -> [sum_w*pf, sum_w, pop, country_share_dict]
    for name, v in raw.items():
        g = v.get("gender") or {}
        ranks = v.get("rank") or {}
        if not g or not ranks:
            continue
        native = unicodedata.normalize("NFC", name.strip())
        if _CJK.match(native) and native not in exclude and key(name) not in exclude:
            pf = g.get("F", 0.0) / max(g.get("F", 0.0) + g.get("M", 0.0), 1e-9)
            pop = sum(rank_score(r) for r in ranks.values())
            rec = NATIVE.setdefault(native, [0.0, 0.0, 10 ** 9])
            rec[0] += pop * pf
            rec[1] += pop
            rec[2] = min(rec[2], min(ranks.values()))
        k = key(name)
        if len(k) < 2 or k in exclude:
            continue
        pf = g.get("F", 0.0) / max(g.get("F", 0.0) + g.get("M", 0.0), 1e-9)
        pop = sum(rank_score(r) for r in ranks.values())
        rec = out.setdefault(k, [0.0, 0.0, 0.0, defaultdict(float), 10 ** 9])
        rec[0] += pop * pf
        rec[1] += pop
        rec[2] += pop
        for c, s in (v.get("country") or {}).items():
            rec[3][c] += s * pop
        rec[4] = min(rec[4], min(ranks.values()))
    return out


def names_dataset_last(path, exclude_unused=None, max_rank=8000):
    raw = load_pkl(Path(path) / "last_names.pkl.gz")
    out = {}
    for name, v in raw.items():
        ranks = v.get("rank") or {}
        if not ranks or min(ranks.values()) > max_rank:
            continue
        k = key(name)
        if len(k) < 2:
            continue
        subw = defaultdict(float)
        # P(country | surname) from the dataset's country shares; immigration
        # hubs are down-weighted so "Iyer" points to India rather than the US.
        for c, share in (v.get("country") or {}).items():
            if c in COUNTRY2SUB:
                subw[c] += share * (0.25 if c in HUB_COUNTRIES else 1.0)
        tot = sum(subw.values())
        if not tot:
            continue
        rec = out.setdefault(k, [defaultdict(float), 10 ** 9])
        # Variants that normalise to the same key (Sharma/SHARMA/Shármá) are
        # weighted by popularity so rare spellings cannot dominate.
        pop = sum(rank_score(r) for r in ranks.values())
        for s, w in subw.items():
            rec[0][s] += pop * w / tot
        rec[1] = min(rec[1], min(ranks.values()))
    return out


def nam_dict(path, exclude):
    out = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))  # key -> sub -> [w*pf, w]
    glob = defaultdict(lambda: [0.0, 0.0])
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#") or line.startswith("="):
                continue
            line = line.rstrip("\n").rstrip("\r")
            if len(line) < 30 or line[29] == "+":
                continue
            code = line[:2].strip()
            pf = NAMDICT_CODE.get(code)
            if pf is None:
                continue
            k = key(line[3:29].strip().replace("+", ""))
            if len(k) < 2 or k in exclude:
                continue
            for i, ch in enumerate(line[30:30 + len(NAMDICT_COUNTRIES)]):
                if ch == " ":
                    continue
                w = int(ch, 16) if ch in "123456789ABCDabcd" else 1
                w = 2 ** (w / 2)  # frequency digits are roughly logarithmic
                c = NAMDICT_COUNTRIES[i]
                glob[k][0] += w * pf
                glob[k][1] += w
                if c in COUNTRY2SUB:
                    out[k][c][0] += w * pf
                    out[k][c][1] += w
    return out, glob


def naampy(path, exclude):
    import pandas as pd
    d = pd.read_parquet(path)
    out = {}
    for n, fcount, mcount in d.itertuples(index=False):
        k = key(n)
        if len(k) < 2 or k in exclude:
            continue
        tot = fcount + mcount
        prev = out.get(k, (0, 0))
        out[k] = (prev[0] + fcount, prev[1] + tot)
    return out


# ------------------------------------------------------------------ merge
def build(args):
    exclude = set()
    if args.exclude:
        exclude = set(Path(args.exclude).read_text().split())
    nd = names_dataset_first(args.names_dataset, exclude)
    print("names-dataset first names:", len(nd))
    nmd_sub, nmd_glob = nam_dict(args.nam_dict, exclude)
    print("nam_dict names:", len(nmd_glob))
    inr = naampy(args.naampy, exclude)
    print("naampy (India) names:", len(inr))

    keys = set(nd) | set(nmd_glob) | set(inr)
    rows = []
    for k in keys:
        subs = {}
        # --- per-subregion evidence
        if k in nmd_sub:
            for s, (wpf, w) in nmd_sub[k].items():
                subs[s] = (wpf / w, min(1.0, w / 8))
        if k in inr:
            f, tot = inr[k]
            # Bayesian shrink toward 0.5 with a 50-record prior
            p = (f + 25) / (tot + 50)
            subs["IN"] = (p, min(1.0, math.log10(tot) / 4))

        # --- global estimate
        g, strength = None, 0
        if k in nd:
            wpf, w, pop, cshare, best_rank = nd[k]
            g = wpf / w
            tot_share = sum(cshare.values()) or 1.0
            sa_share = sum(v for c, v in cshare.items() if c in SOUTH_ASIA) / tot_share
            if "IN" in subs and sa_share >= 0.4:
                g = subs["IN"][0]
            strength = max(1, 9 - int(math.log2(max(best_rank, 1)) // 1.6))
        elif k in nmd_glob:
            wpf, w = nmd_glob[k]
            g = wpf / w
            strength = max(1, min(9, int(round(math.log2(w + 1) + 2))))
        elif k in inr:
            g = subs["IN"][0]
            strength = max(1, min(9, int(math.log10(inr[k][1]) * 1.5)))
        if g is None:
            continue
        overrides = {s: round(p * 100) for s, (p, conf) in subs.items()
                     if conf >= 0.3 and abs(p - g) >= 0.2}
        rows.append((k, round(g * 100), strength, overrides))

    # Names used only for "is this a human name?" (original nametrace list).
    known = {r[0] for r in rows}
    if args.extra_first_names:
        for line in open(args.extra_first_names, encoding="utf-8"):
            k = key(line.strip())
            if len(k) >= 2 and k not in known and k not in exclude:
                rows.append((k, 255, 1, {}))
                known.add(k)
    rows = sorted(r for r in rows if len(r[0]) <= MAX_KEY)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "first_names.npz",
        keys=np.array([r[0].encode() for r in rows], dtype=f"S{MAX_KEY}"),
        p_female=np.array([r[1] for r in rows], dtype=np.uint8),
        strength=np.array([r[2] for r in rows], dtype=np.uint8),
        overrides=np.array(json.dumps({r[0]: r[3] for r in rows if r[3]}, separators=(",", ":"))),
        native_keys=np.array(sorted(k.encode() for k in NATIVE), dtype="S24"),
        native_p_female=np.array([round(100 * NATIVE[k.decode()][0] / NATIVE[k.decode()][1])
                                  for k in sorted(k.encode() for k in NATIVE)], dtype=np.uint8),
        native_strength=np.array([max(1, 9 - int(math.log2(max(NATIVE[k.decode()][2], 1)) // 1.6))
                                  for k in sorted(k.encode() for k in NATIVE)], dtype=np.uint8),
    )
    print("native-script (CJK) names:", len(NATIVE))
    print("first-name lexicon rows:", len(rows))

    if not args.skip_surnames:
        ln = names_dataset_last(args.names_dataset)
        srows = []
        for k, (subw, best_rank) in ln.items():
            if len(k) > MAX_KEY:
                continue
            tot = sum(subw.values())
            top = [(c, w / tot) for c, w in sorted(subw.items(), key=lambda kv: -kv[1])[:3]]
            top += [("", 0.0)] * (3 - len(top))
            strength = max(1, 9 - int(math.log2(max(best_rank, 1)) // 1.6))
            srows.append((k, strength, top))
        srows.sort()
        np.savez_compressed(
            out / "surnames.npz",
            keys=np.array([r[0].encode() for r in srows], dtype=f"S{MAX_KEY}"),
            strength=np.array([r[1] for r in srows], dtype=np.uint8),
            countries=np.array([[c.encode() for c, _ in r[2]] for r in srows], dtype="S2"),
            weights=np.array([[round(100 * w) for _, w in r[2]] for r in srows], dtype=np.uint8),
        )
        print("surname rows:", len(srows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names-dataset", required=True)
    ap.add_argument("--nam-dict", required=True)
    ap.add_argument("--naampy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude")
    ap.add_argument("--skip-surnames", action="store_true")
    ap.add_argument("--extra-first-names", help="plain list of extra human first names")
    build(ap.parse_args())
