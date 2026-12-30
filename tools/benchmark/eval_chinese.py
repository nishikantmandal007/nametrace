"""Held-out eval of the Chinese tables (Han script and pinyin)."""
import sys
import zlib
import random
from pathlib import Path

sys.path.insert(0, "/root/nametrace")
sys.path.insert(0, "/root/nametrace/tools")
from build_chinese import holdout_key, load, py, split_name  # noqa: E402
from nametrace.chinese import ChineseGender  # noqa: E402

surnames, rows = load(Path("/root/data/cn/Chinese-Names-Corpus"))
test = [(n, f) for n, f in rows if holdout_key(n)]
random.Random(1).shuffle(test)
test = test[:20000]
cg = ChineseGender(Path("/root/evalbuild/chinese.npz"))

# Balanced accuracy (corpus is 64% male), so "always male" scores 50%.
def bal(preds):
    tp = sum(1 for p, f in preds if f and p >= .5); fn = sum(1 for p, f in preds if f and p < .5)
    tn = sum(1 for p, f in preds if not f and p < .5); fp = sum(1 for p, f in preds if not f and p >= .5)
    return 100 * 0.5 * (tp / (tp + fn) + tn / (tn + fp)), 100 * (tp + tn) / len(preds)

han = [(cg.han(n)[0] if cg.han(n) else 0.5, f) for n, f in test]
print("Han script      balanced %.1f  raw %.1f  (n=%d)" % (*bal(han), len(han)))
pin = []
cover = 0
for n, f in test:
    s, g = split_name(n, surnames)
    r = cg.romanised(py(g)) if g else None
    cover += r is not None
    pin.append((r[0] if r else 0.5, f))
print("pinyin          balanced %.1f  raw %.1f  coverage %.1f%%" % (*bal(pin), 100 * cover / len(test)))

if len(sys.argv) > 1:  # also score the full engine on romanised "Given Surname" strings
    from nametrace.gender import GenderEngine
    from nametrace.models.demographics import DemographicsPredictor
    data = Path(sys.argv[1])
    eng = GenderEngine(data_dir=data, models_dir=data)
    out = []
    for n, f in test[:5000]:
        s, g = split_name(n, surnames)
        if not g:
            continue
        name_py = f"{py(g).capitalize()} {py(s).capitalize()}"
        out.append((eng.predict(name_py).p_female or 0.5, f))
    print("engine pinyin   balanced %.1f  raw %.1f" % bal(out))
    out = [(eng.predict(n).p_female or 0.5, f) for n, f in test[:5000]]
    print("engine Han      balanced %.1f  raw %.1f" % bal(out))
