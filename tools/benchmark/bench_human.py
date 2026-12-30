"""Human-detection benchmark: original (torch) vs new."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from human_cases import HUMAN, NON_HUMAN  # noqa: E402

ev = json.load(open("/root/evalbuild/human_eval.json"))
import random  # noqa: E402

idx = list(range(len(ev["texts"])))
random.Random(0).shuffle(idx)
idx = idx[:12000]
sets = {
    "hand-written (152)": (HUMAN + NON_HUMAN, [1] * len(HUMAN) + [0] * len(NON_HUMAN)),
    "synthetic worldwide (held-out)": ([ev["texts"][i] for i in idx if ev["src"][i] == "synth"],
                                       [ev["y"][i] for i in idx if ev["src"][i] == "synth"]),
    "Wikipedia organisation names (held-out)": ([o.replace(" & amp ;", " &") for o in open("/root/data/orgs_test.txt").read().splitlines()[:4000]], [0] * 4000),
    "ele-sage person/company (held-out)": ([ev["texts"][i] for i in idx if ev["src"][i] == "pc"],
                                           [ev["y"][i] for i in idx if ev["src"][i] == "pc"]),
}
json.dump(sets, open("/tmp/hsets.json", "w"), ensure_ascii=False)

OLD = r'''
import json, sys
sys.path.insert(0, "/root/orig")
from nametrace import NameTracer
nt = NameTracer(device="cpu")
sets = json.load(open("/tmp/hsets.json"))
out = {}
for k, (t, y) in sets.items():
    r = nt.human_detector.predict(t, batch_size=512)
    out[k] = [int(a) for a, _ in r]
json.dump(out, open("/tmp/hold.json", "w"))
'''
if not os.environ.get("SKIP_OLD"):
    subprocess.run([sys.executable, "-c", OLD], check=True, stderr=subprocess.DEVNULL)
old = json.load(open("/tmp/hold.json"))

sys.path.insert(0, "/root/nametrace")
from nametrace import NameTracer  # noqa: E402

nt = NameTracer()
res = {}
for k, (t, y) in sets.items():
    t0 = time.time()
    new = [int(a) for a, _ in nt.human_detector.predict(t)]
    dt = (time.time() - t0) / len(t) * 1000

    def stats(pred):
        acc = sum(p == g for p, g in zip(pred, y)) / len(y)
        tpr = sum(p and g for p, g in zip(pred, y)) / max(1, sum(y))
        fpr = sum(p and not g for p, g in zip(pred, y)) / max(1, len(y) - sum(y))
        return round(100 * acc, 1), round(100 * tpr, 1), round(100 * fpr, 1)
    res[k] = {"n": len(y), "old (acc, humans found, non-humans wrongly accepted)": stats(old[k]),
              "new": stats(new), "ms/name": round(dt, 3)}
    if k.startswith("hand"):
        res[k]["new errors"] = [x for x, p, g in zip(t, new, y) if p != g]
        res[k]["old errors"] = len([1 for p, g in zip(old[k], y) if p != g])
print(json.dumps(res, indent=1, ensure_ascii=False))
json.dump(res, open("/root/evalbuild/human_bench.json", "w"), indent=1, ensure_ascii=False)
