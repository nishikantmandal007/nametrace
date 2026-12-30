"""Train the human-name detector (nametrace/models/human_lr.npz).

Training data (all built at train time, nothing personal is shipped):
  persons   : worldwide synthetic full names (names-dataset first/last names by
              country, Indian electoral-roll names, Chinese Names Corpus in Han
              and pinyin) in realistic formats + ele-sage person names (MIT)
  non-human : ele-sage company names (MIT, Québec registry), synthetic brand /
              page / phrase strings from wordfreq vocab, usernames, handles

    python tools/train_human.py --names-dataset DIR --naampy FILE --cn-corpus DIR \
        --pc-dir DIR --out nametrace/models/human_lr.npz [--eval-out FILE]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from nametrace.gender import TITLES_F, TITLES_M, TITLES_N, GenderEngine  # noqa: E402
from nametrace.human import HASH_BITS, HumanFeaturizer, WordFreq  # noqa: E402
from nametrace.text import key  # noqa: E402

rnd = random.Random(42)
SURNAME_FIRST = {"CN", "TW", "HK", "KR", "VN", "HU", "JP"}


def is_test(s: str) -> bool:
    return zlib.crc32(("hd" + s).encode()) % 10 == 0


class _Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "builtins" and name in {"dict", "list", "set", "tuple"}:
            return {"dict": dict, "list": list, "set": set, "tuple": tuple}[name]
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


def load_pkl(p):
    with gzip.open(p) as f:
        return _Safe(f).load()


def country_lists(nd_dir: Path, cache: Path):
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for kind in ("first", "last"):
        raw = load_pkl(nd_dir / f"{kind}_names.pkl.gz")
        per = defaultdict(list)
        for name, v in raw.items():
            if not name.replace(" ", "").replace("-", "").isalpha():
                continue
            for c, r in (v.get("rank") or {}).items():
                if r <= 3000:
                    per[c].append((r, name))
        out[kind] = {c: [n for _, n in sorted(lst)] for c, lst in per.items()}
    cache.write_text(json.dumps(out, ensure_ascii=False))
    return out


def pick(lst, a=0.8):
    # Zipf-like popularity sampling over a rank-sorted list.
    i = int(len(lst) * rnd.random() ** (1 / (1 - a) if a < 1 else 3))
    return lst[min(i, len(lst) - 1)]


def style(s: str) -> str:
    r = rnd.random()
    if r < 0.12:
        return s.lower()
    if r < 0.16:
        return s.upper()
    return s


def make_persons(lists, n, naampy_names, cn_rows):
    first, last = lists["first"], lists["last"]
    countries = [c for c in first if c in last and len(first[c]) > 200 and len(last[c]) > 200]
    titles = ["Mr", "Mrs", "Ms", "Dr", "Prof", "Smt", "Shri", "Er", "Adv", "Sri", "Herr", "Frau", "Sr", "Sra"]
    out = []
    while len(out) < n:
        r = rnd.random()
        if r < 0.10 and naampy_names:  # Indian electoral-roll given names
            f = pick(naampy_names).capitalize()
            l = pick(last["IN"])
            parts = [f, l] if rnd.random() < 0.8 else [f]
            c = "IN"
        elif r < 0.16 and cn_rows:  # Chinese in Han or pinyin
            out.append(style(rnd.choice(cn_rows)))
            continue
        else:
            c = rnd.choice(countries)
            f, l = pick(first[c]), pick(last[c])
            rr = rnd.random()
            if rr < 0.08:
                parts = [f]
            elif rr < 0.20:
                parts = [f, pick(first[c]), l]
            elif rr < 0.25:
                parts = [f, pick(first[c])[0] + ".", l]
            elif rr < 0.30:
                parts = [l, f] if c not in SURNAME_FIRST else [f, l]
            elif rr < 0.33:
                parts = [f, l, pick(last[c])]
            else:
                parts = [l, f] if c in SURNAME_FIRST else [f, l]
        rr = rnd.random()
        if rr < 0.05:
            parts = [rnd.choice(titles) + rnd.choice([".", ""])] + parts
        elif rr < 0.09 and len(parts) > 1:
            parts = [parts[0][0] + "."] + parts[1:]
        elif rr < 0.11 and len(parts) > 1:
            out.append(style(f"{parts[-1]}, {' '.join(parts[:-1])}"))
            continue
        out.append(style(" ".join(parts)))
    return out


ORG_SUFFIX = ["Inc", "Inc.", "Ltd", "Ltd.", "LLC", "Pvt Ltd", "Private Limited", "Corp", "Co.",
              "Group", "Solutions", "Technologies", "Services", "Enterprises", "Industries",
              "Holdings", "International", "Global", "Consulting", "Agency", "Studio", "Studios",
              "Media", "Foods", "Restaurant", "Cafe", "Store", "Shop", "Official", "TV", "News",
              "FC", "Club", "Academy", "School", "University", "Hospital", "Foundation", "Trust",
              "Bank", "Labs", "Network", "Magazine", "Radio", "Records", "Films", "Fashion",
              "Boutique", "Clinic", "Pharma", "Motors", "Travels", "Tours", "Realty", "Estates",
              "GmbH", "S.A.", "SARL", "B.V.", "AG", "PLC", "Sdn Bhd", "Tbk", "& Sons", "& Co",
              "Association", "Society", "Team", "Fans", "Fan Club", "Community", "Hub", "World",
              "India", "Official Page", "Daily", "Updates", "Memes", "Quotes", "Gaming"]


def make_nonhuman(vocab, lists, n, people_words):
    first, last = lists["first"], lists["last"]
    cs = [c for c in first if len(first[c]) > 200]
    out = []
    while len(out) < n:
        r = rnd.random()
        if r < 0.30:  # 1-4 common words: "Gaming World", "Love Quotes", "Breaking News"
            k = rnd.choice([1, 2, 2, 2, 3, 3, 4])
            s = " ".join(pick(vocab, 0.6) for _ in range(k))
            s = s.title() if rnd.random() < 0.7 else s
        elif r < 0.50:  # word(s) + org suffix: "Sunrise Technologies Pvt Ltd"
            k = rnd.choice([1, 1, 2, 2, 3])
            s = " ".join(pick(vocab, 0.6).title() for _ in range(k)) + " " + rnd.choice(ORG_SUFFIX)
        elif r < 0.60:  # surname-based business: "Sharma Traders", "Müller GmbH", "Kim & Lee"
            c = rnd.choice(cs)
            l = pick(last.get(c) or last["US"])
            rr = rnd.random()
            if rr < 0.4:
                s = f"{l} {rnd.choice(ORG_SUFFIX)}"
            elif rr < 0.8:  # surname + any common noun/adjective
                s = f"{l} {pick(vocab, 0.6).title()}" + (f" {rnd.choice(ORG_SUFFIX)}" if rnd.random() < 0.3 else "")
            else:
                s = f"{l} & {pick(last.get(c) or last['US'])}"
        elif r < 0.78:  # usernames / handles
            c = rnd.choice(cs)
            w = pick(vocab, 0.6) if rnd.random() < 0.6 else pick(first[c]).lower()
            w2 = pick(vocab, 0.6)
            forms = [f"{w}{rnd.randint(1, 9999)}", f"{w}_{w2}", f"{w}.{w2}", f"@{w}{w2}",
                     f"{w}_{rnd.randint(1, 99)}", f"xx_{w}_xx", f"the{w}{w2}", f"{w}{w2}",
                     f"{w.title()}{w2.title()}", f"#{w}{w2}", f"{w}{w2}{rnd.randint(1, 99)}",
                     f"real{w}", f"{w}official", f"i_am_{w}", f"{w}.{rnd.randint(10, 99)}"]
            s = rnd.choice(forms)
        elif r < 0.86:  # websites / emails
            w = pick(vocab, 0.6)
            s = rnd.choice([f"{w}.com", f"www.{w}{pick(vocab, 0.6)}.in", f"{w}@gmail.com", f"{w}.co.uk", f"{w}.org"])
        elif r < 0.93:  # single common word, title-cased (brand-like): "Netflix", "Sunshine"
            s = pick(vocab, 0.5).title()
        else:  # "The X", "X of Y", "I love X"
            a, b = pick(vocab, 0.6), pick(vocab, 0.6)
            s = rnd.choice([f"The {a.title()}", f"{a.title()} of {b.title()}", f"I Love {a.title()}",
                            f"{a.title()} and {b.title()}", f"Team {a.title()}", f"{a.title()} Lover",
                            f"{a.title()} {rnd.choice(['Fan', 'Fans', 'Life', 'Vibes', 'Zone', 'Hub'])}"])
        out.append(style(s) if rnd.random() < 0.5 else s)
    return out


def build_vocab(words: WordFreq, people_words):
    """Common ordinary words, rank-sorted, excluding strong given names/surnames."""
    from wordfreq import top_n_list
    vocab = []
    seen = set()
    for w in top_n_list("en", 30000):
        k = key(w)
        if len(k) < 3 or k in seen or not w.isalpha():
            continue
        seen.add(k)
        if k in people_words:
            continue
        vocab.append(w)
    return vocab


def featurize(fz, texts):
    dense, rows, cols = [], [], []
    for i, t in enumerate(texts):
        d, sp = fz.features(t)
        dense.append(d)
        rows.extend([i] * len(sp))
        cols.extend(sp)
    D = csr_matrix(np.vstack(dense))
    S = csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(texts), 1 << HASH_BITS))
    S.sum_duplicates()
    S.data = np.minimum(S.data, 1.0)
    return hstack([D, S]).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names-dataset", required=True)
    ap.add_argument("--naampy", required=True)
    ap.add_argument("--cn-corpus", required=True)
    ap.add_argument("--pc-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/tmp/hd_lists.json")
    ap.add_argument("--eval-out")
    ap.add_argument("--orgs", help="text file of organisation names (one per line)")
    ap.add_argument("--n-synth", type=int, default=400000)
    ap.add_argument("--n-pc", type=int, default=400000)
    a = ap.parse_args()

    eng = GenderEngine()
    words = WordFreq(ROOT / "nametrace" / "data" / "words.npz")
    fz = HumanFeaturizer(eng, words, TITLES_F | TITLES_M | TITLES_N)

    lists = country_lists(Path(a.names_dataset), Path(a.cache))
    nmp = pd.read_parquet(a.naampy)
    nmp = nmp.sort_values("female_label_record_count", ascending=False)
    naampy_names = nmp["normalized_name"].tolist()
    from build_chinese import load as load_cn, py, split_name
    sur, cn = load_cn(Path(a.cn_corpus))
    cn_rows = []
    for full, _ in cn[::5]:
        s, g = split_name(full, sur)
        if s and g:
            cn_rows.append(full if rnd.random() < 0.5 else
                           (f"{py(g).title()} {py(s).title()}" if rnd.random() < 0.5 else f"{py(s).title()} {py(g).title()}"))

    people = set()
    for c, lst in lists["first"].items():
        people.update(key(x) for x in lst[:800])
    vocab = build_vocab(words, people)
    print("vocab:", len(vocab), "countries:", len(lists["first"]))

    persons = make_persons(lists, a.n_synth, naampy_names, cn_rows)
    nonhum = make_nonhuman(vocab, lists, a.n_synth, people)
    pc = pd.read_csv(Path(a.pc_dir) / "train.csv").dropna().sample(a.n_pc, random_state=0)
    orgs = []
    if a.orgs:  # real organisation names from Wikipedia NER spans (nbroad/company_names)
        orgs = [o.replace(" & amp ;", " &").replace("& amp", "&") for o in
                Path(a.orgs).read_text(encoding="utf-8").splitlines() if o.strip()]
        orgs = [o for o in orgs if len(o) >= 3] * 3  # upweight: small but realistic
    texts = persons + nonhum + pc.text.astype(str).tolist() + orgs
    y = np.array([1] * len(persons) + [0] * len(nonhum) + (1 - pc.label.values).tolist() + [0] * len(orgs))
    src = np.array(["synth"] * (len(persons) + len(nonhum)) + ["pc"] * len(pc) + ["org"] * len(orgs))
    test_mask = np.array([is_test(t) for t in texts]) & (src != "org")
    print("examples:", len(texts), "test:", test_mask.sum())

    X = featurize(fz, texts)
    tr = ~test_mask
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=40, tol=1e-5, random_state=0)
    clf.fit(X[tr], y[tr])
    nd = len(HumanFeaturizer.DENSE)
    w = clf.coef_[0]
    dense = w[:nd].copy()
    dense[0] += clf.intercept_[0]  # fold intercept into the bias feature
    p = clf.predict_proba(X[test_mask])[:, 1]
    yt = y[test_mask]
    st = src[test_mask]
    res = {}
    for name, m in (("synthetic (worldwide)", st == "synth"), ("ele-sage person/company", st == "pc")):
        res[name] = round(100 * float(((p[m] >= 0.5) == yt[m]).mean()), 2)
    print("held-out accuracy:", res)
    np.savez_compressed(a.out, dense=dense.astype(np.float32), sparse=w[nd:].astype(np.float16),
                        threshold=np.float32(0.5))
    print("wrote", a.out, f"{Path(a.out).stat().st_size/1e6:.2f} MB")
    if a.eval_out:
        test_texts = [t for t, m in zip(texts, test_mask) if m]
        json.dump({"texts": test_texts, "y": yt.tolist(), "src": st.tolist(), "new_acc": res},
                  open(a.eval_out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
