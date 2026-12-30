"""Build nametrace/data/chinese.npz from the Chinese Names Corpus (Apache-2.0).

Source: https://github.com/wainshine/Chinese-Names-Corpus
  Chinese_Names_Corpus_Gender（120W）.txt  (name,sex)  ~1.05M labelled names
  Chinese_Family_Name（1k）.xlsx           surname list with frequencies

Produces:
  * Han-character tables: full given name, first char, last char -> female/male counts
  * pinyin table for romanised names (Wang Fang, Li Jianguo, Zhang Xiu-ying)
  * surname lists in characters and pinyin

Usage:
  python tools/build_chinese.py CORPUS_DIR nametrace/data/chinese.npz [--holdout FILE]
"""
import argparse
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from opencc import OpenCC
from pypinyin import Style, lazy_pinyin

_S2T = OpenCC("s2t")
_T_CACHE = {}


def t2(s: str) -> str:
    if s not in _T_CACHE:
        _T_CACHE[s] = _S2T.convert(s)
    return _T_CACHE[s]


def holdout_key(full: str) -> bool:
    return zlib.crc32(("cnhold" + full).encode()) % 10 == 0


def load(corpus: Path):
    sur = pd.read_excel(corpus / "Chinese_Names_Corpus" / "Chinese_Family_Name（1k）.xlsx")
    surnames = {str(s).strip(): float(tf) for s, tf in zip(sur["NameB"], sur["TF"]) if str(s).strip()}
    rows = []
    path = corpus / "Chinese_Names_Corpus" / "Chinese_Names_Corpus_Gender（120W）.txt"
    for line in open(path, encoding="utf-8-sig", errors="ignore"):
        parts = line.strip().split(",")
        if len(parts) != 2 or parts[1] not in ("男", "女"):
            continue
        rows.append((parts[0].strip(), parts[1] == "女"))
    return surnames, rows


def split_name(full: str, surnames) -> tuple:
    if len(full) >= 3 and full[:2] in surnames:
        return full[:2], full[2:]
    if len(full) >= 2 and full[:1] in surnames:
        return full[:1], full[1:]
    return None, None


def py(s: str) -> str:
    return "".join(lazy_pinyin(s, style=Style.NORMAL)).replace("ü", "v").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--exclude-holdout", action="store_true",
                    help="drop the 10%% evaluation split (for benchmarking)")
    a = ap.parse_args()
    surnames, rows = load(Path(a.corpus))
    print("labelled names:", len(rows), "surnames:", len(surnames))

    given_ct = defaultdict(lambda: [0, 0])   # given -> [female, total]
    first_ct = defaultdict(lambda: [0, 0])
    last_ct = defaultdict(lambda: [0, 0])
    pin_ct = defaultdict(lambda: [0, 0])
    used = 0
    for full, fem in rows:
        if a.exclude_holdout and holdout_key(full):
            continue
        s, g = split_name(full, surnames)
        if not g or len(g) > 3:
            continue
        used += 1
        pin_ct[py(g)][0] += fem
        pin_ct[py(g)][1] += 1
        # Index both Simplified and Traditional forms (王丽/王麗, 陈伟/陳偉).
        variants = {g, t2(g)}
        for v in variants:
            for table, k in ((given_ct, v), (first_ct, v[0]), (last_ct, v[-1])):
                table[k][0] += fem
                table[k][1] += 1
    print("used:", used, "given:", len(given_ct), "pinyin:", len(pin_ct))

    def pack(table, prefix, min_n=1):
        items = sorted((k.encode(), v) for k, v in table.items() if v[1] >= min_n)
        width = max(len(k) for k, _ in items)
        return {
            f"{prefix}_keys": np.array([k for k, _ in items], dtype=f"S{width}"),
            f"{prefix}_f": np.array([min(v[0], 65535) for _, v in items], dtype=np.uint16),
            f"{prefix}_n": np.array([min(v[1], 65535) for _, v in items], dtype=np.uint16),
        }

    sur_sorted = sorted(surnames, key=lambda s: -surnames[s])
    pin_sur = sorted({py(s) for s in sur_sorted[:400]})
    arrays = {}
    arrays.update(pack(given_ct, "given"))
    arrays.update(pack(first_ct, "first"))
    arrays.update(pack(last_ct, "last"))
    arrays.update(pack(pin_ct, "pinyin"))
    all_sur = set(surnames) | {t2(x) for x in surnames}
    arrays["surnames"] = np.array(sorted(s.encode() for s in all_sur), dtype="S6")
    arrays["pinyin_surnames"] = np.array([s.encode() for s in pin_sur], dtype="S12")
    np.savez_compressed(a.out, **arrays)
    print("wrote", a.out, f"{Path(a.out).stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
