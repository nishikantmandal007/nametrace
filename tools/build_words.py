"""Build nametrace/data/words.npz: how common each token is as an ordinary word.

Uses wordfreq (build time only). For every Latin-script language plus
transliterated Cyrillic/Greek, the top 50k words are kept with their Zipf
frequency (max across languages), stored as uint8 (zipf * 10).

    python tools/build_words.py nametrace/data/words.npz
"""
import sys
from pathlib import Path

import numpy as np
from wordfreq import top_n_list, zipf_frequency

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nametrace.text import key  # noqa: E402

LANGS = ["en", "fr", "es", "de", "pt", "it", "nl", "id", "ms", "tr", "pl", "sv", "nb", "da",
         "fi", "cs", "sk", "ro", "hu", "ca", "fil", "vi", "lt", "lv", "sl", "sh", "is",
         "ru", "uk", "bg", "el"]
TOP = {"en": 80000}


def main(out):
    best = {}
    for lang in LANGS:
        for w in top_n_list(lang, TOP.get(lang, 40000)):
            k = key(w)
            if len(k) < 2 or len(k) > 24:
                continue
            z = zipf_frequency(w, lang)
            # English carries most social-media / brand vocabulary; other
            # languages get a small discount so foreign given names that are
            # also rare words (e.g. "rosa", "angel") are not over-penalised.
            if lang != "en":
                z -= 0.5
            if z > best.get(k, 0):
                best[k] = z
        print(lang, len(best), flush=True)
    items = sorted((k.encode(), v) for k, v in best.items() if v >= 2.3)
    np.savez_compressed(out,
                        keys=np.array([k for k, _ in items], dtype="S24"),
                        zipf10=np.array([min(255, round(v * 10)) for _, v in items], dtype=np.uint8))
    print("wrote", out, len(items), f"{Path(out).stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
