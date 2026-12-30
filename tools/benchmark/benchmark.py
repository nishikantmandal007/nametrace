"""Benchmark: original torch nametrace vs new NumPy nametrace, gender only.

Test names are built from the raw sources with gold labels:
  * India      : naampy electoral-roll names (>=90% one gender), record-weighted too
  * Europe     : nam_dict strict M/F names, by country
  * World      : names-dataset names (>=90% one gender), by top origin country
Each first name is paired with a common surname from the same country.

"unseen"  = names in the 10% hold-out (excluded from the new lexicon/model build)
"known"   = names outside the hold-out (what most real-world names look like)
"""
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from safe_load import load  # noqa: E402

NEW = Path("/root/nametrace")
ORIG = Path("/root/orig")
EVAL = Path("/root/evalbuild")
DATA = Path("/root/data")
sys.path.insert(0, str(NEW))
from nametrace.geo import COUNTRY2SUB, HUB_COUNTRIES  # noqa: E402
from nametrace.text import key  # noqa: E402

N_PER_GROUP = 1500
rnd = random.Random(7)
holdout = set((EVAL / "holdout.txt").read_text().split())


def grp(country):
    sub = COUNTRY2SUB.get(country, "")
    if country == "IN":
        return "India"
    if "Europe" in sub:
        return sub
    if "Africa" in sub:
        return "Africa"
    if sub in ("Central America", "South America", "Caribbean"):
        return "Latin America"
    if sub in ("Eastern Asia",):
        return "East Asia"
    if sub in ("South-eastern Asia",):
        return "South-east Asia"
    if sub in ("Western Asia", "Central Asia"):
        return "Middle East & Central Asia"
    if sub == "Southern Asia":
        return "South Asia (ex-India)"
    if sub == "Northern America":
        return "North America"
    return "Other"


# ------------------------------------------------------------ surnames by country
sn = np.load(NEW / "nametrace/data/surnames.npz")
by_country = defaultdict(list)
for k, st, cs, ws in zip(sn["keys"], sn["strength"], sn["countries"], sn["weights"]):
    if st >= 5 and ws[0] >= 50:
        by_country[cs[0].decode()].append(k.decode().capitalize())
FALLBACK = {"US": "US", "CA": "US", "GB": "GB", "AU": "GB"}


_morph_eng = None


def _neutral(sur):
    """Drop gender-marked surnames (Ivanova, Jonsdottir...): a random pairing
    would otherwise create impossible names like 'Narfi Bjarnadottir'."""
    global _morph_eng
    if _morph_eng is None:
        from nametrace.gender import GenderEngine
        _morph_eng = GenderEngine(data_dir=EVAL, models_dir=EVAL)
    k = key(sur)
    return _morph_eng._morphology(k) is None and not k.endswith(
        ("ova", "eva", "ina", "aya", "ska", "cka", "son", "sson", "dottir", "ou", "aite", "yte", "iene", "ov", "ev", "ski", "cki"))


_neutral_cache = {}


def surname_for(country):
    if country not in _neutral_cache:
        lst = by_country.get(country) or by_country.get(FALLBACK.get(country, "GB")) or ["Smith"]
        _neutral_cache[country] = [x for x in lst[:600] if _neutral(x)][:300] or ["Smith"]
    return rnd.choice(_neutral_cache[country])


# ------------------------------------------------------------ build cases
cases = []  # (split, group, first, full, label, weight)
import pandas as pd  # noqa: E402

d = pd.read_parquet(DATA / "naampy_1k.parquet")
for n, f, m in d.itertuples(index=False):
    pf = f / (f + m)
    if 0.1 < pf < 0.9:
        continue
    k = key(n)
    cases.append(("unseen" if k in holdout else "known", "India", n.capitalize(), None,
                  "female" if pf >= 0.9 else "male", f + m, "IN"))

COUNTRIES = ("GB IE US IT MT PT ES FR BE LU NL DE DE AT CH IS DK NO SE FI EE LV LT PL CZ SK HU "
             "RO BG BA HR XK MK ME RS SI AL GR RU BY MD UA AM AZ GE KZ TR SA IL CN IN JP KR VN --").split()
for line in open(DATA / "nam_dict.txt", encoding="utf-8", errors="replace"):
    if line.startswith(("#", "=")) or len(line) < 31 or line[29] == "+":
        continue
    code = line[:2].strip()
    if code not in ("M", "F"):
        continue
    name = line[3:29].strip()
    if "+" in name:
        continue
    freqs = line[30:30 + len(COUNTRIES)]
    best, bc = 0, None
    for i, ch in enumerate(freqs):
        if ch.strip():
            v = int(ch, 16) if ch in "123456789ABCDabcd" else 1
            if v > best:
                best, bc = v, COUNTRIES[i]
    if not bc or bc == "--" or bc == "IN":
        continue
    g = grp(bc)
    if "Europe" not in g:
        continue
    k = key(name)
    cases.append(("unseen" if k in holdout else "known", g, name, None,
                  "female" if code == "F" else "male", 1, bc))

nd = load(DATA / "ndx/names_dataset/v3/first_names.pkl.gz")
for name, v in nd.items():
    gd, ranks = v.get("gender") or {}, v.get("rank") or {}
    if not gd or not ranks or " " in name or not name.isalpha():
        continue
    pf = gd.get("F", 0)
    if 0.1 < pf < 0.9:
        continue
    shares = {c: s for c, s in (v.get("country") or {}).items() if c not in HUB_COUNTRIES}
    if not shares:
        continue
    c = max(shares, key=shares.get)
    g = grp(c)
    if g in ("India", "Other") or "Europe" in g:
        continue
    k = key(name)
    cases.append(("unseen" if k in holdout else "known", g, name, None,
                  "female" if pf >= 0.9 else "male", 1, c))

# sample per (split, group)
buckets = defaultdict(list)
for c in cases:
    buckets[(c[0], c[1])].append(c)
sample = []
for (split, g), lst in sorted(buckets.items()):
    rnd.shuffle(lst)
    for c in lst[:N_PER_GROUP]:
        full = f"{c[2]} {surname_for(c[6])}"
        sample.append((split, g, c[2], full, c[4], c[5], c[6]))
print("cases:", len(sample), {k: min(len(v), N_PER_GROUP) for k, v in sorted(buckets.items())})
fulls = [s[3] for s in sample]

# ------------------------------------------------------------ OLD (torch)
import importlib  # noqa: E402
import os  # noqa: E402

SKIP_OLD = os.environ.get("SKIP_OLD")
sys.path.insert(0, str(ORIG))
old_mod = importlib.import_module("nametrace.models.demographics")
t = time.time()
dp = old_mod.DemographicsPredictor(device="cpu")
old = ["x"] * len(fulls) if SKIP_OLD else [r[0] for r in dp.predict(fulls, batch_size=512)]
t_old = time.time() - t
sys.path.remove(str(ORIG))
for m in [m for m in sys.modules if m.startswith("nametrace")]:
    del sys.modules[m]

# ------------------------------------------------------------ NEW
sys.path.insert(0, str(NEW))
from nametrace.gender import GenderEngine  # noqa: E402
from nametrace.models.demographics import DemographicsPredictor  # noqa: E402
import math  # noqa: E402

demo = DemographicsPredictor()
fi = demo.genders.index("female")
t = time.time()
lstm_g, _ = demo.probabilities(fulls)
t_lstm = time.time() - t
eng_eval = GenderEngine(data_dir=EVAL, models_dir=EVAL, region_fn=demo.region_probs)
eng_full = GenderEngine(region_fn=demo.region_probs)


def lg(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def combine(res, lp, blend):
    if res.p_female is None:
        return lp
    if res.source == "model" and blend > 0:
        z = (1 - blend) * lg(res.p_female) + blend * lg(lp)
        return 1 / (1 + math.exp(-z))
    return res.p_female


BLENDS = [float(x) for x in os.environ.get("BLENDS", "0.0,0.5").split(",")]
errors = defaultdict(list)
results = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
t = time.time()
for (split, g, first, full, lab, w, c), o, lp in zip(sample, old, lstm_g[:, fi]):
    eng = eng_eval if split == "unseen" else eng_full
    r = eng.predict(full)
    systems = {"old": o}
    for b in BLENDS:
        pf = combine(r, float(lp), b)
        systems[f"new_b{b}"] = "female" if pf >= 0.5 else "male"
    if systems[f"new_b{BLENDS[-1]}"] != lab and len(errors[(split, g)]) < 25:
        errors[(split, g)].append((full, lab, r.source, round(r.p_female or -1, 2), c))
    for name, pred in systems.items():
        for gg in (g, "ALL"):
            acc = results[(split, gg)][name]
            acc[0] += (pred == lab)
            acc[1] += 1
            if g == "India":
                accw = results[(split, "India (record-weighted)")][name]
                accw[0] += (pred == lab) * w
                accw[1] += w
t_new = time.time() - t

table = {f"{s}|{g}": {k: round(100 * v[0] / v[1], 2) for k, v in d.items()} | {"n": int(next(iter(d.values()))[1]) if g != "India (record-weighted)" else None}
         for (s, g), d in sorted(results.items())}
print(json.dumps(table, indent=1))
print(f"time: old torch {t_old:.1f}s | new engine {t_new:.1f}s + bilstm {t_lstm:.1f}s for {len(sample)} names")
json.dump({"table": table, "n_cases": len(sample)}, open("/root/evalbuild/benchmark.json", "w"), indent=1)
# a few error examples for inspection
if os.environ.get("SHOW_ERRORS"):
    for k in os.environ["SHOW_ERRORS"].split(";"):
        print(k, errors[tuple(k.split("|"))])
