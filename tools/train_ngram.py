"""Train the hashed char n-gram fallback gender model from first_names.npz.

    python tools/train_ngram.py nametrace/data/first_names.npz nametrace/models/gender_ngram.npz
Requires scikit-learn at training time only.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nametrace.models.ngram import DIM_BITS, features  # noqa: E402


def main(src, dst, alpha=1e-5):
    d = np.load(src, allow_pickle=False)
    keys = [k.decode() for k in d["keys"]]
    pf = d["p_female"].astype(np.float32)
    st = d["strength"].astype(np.float32)
    keep = (pf != 255) & (np.abs(pf - 50) >= 20)
    idx = np.nonzero(keep)[0]
    rows, cols = [], []
    for r, i in enumerate(idx):
        f = features(keys[i])
        cols.extend(f)
        rows.extend([r] * len(f))
    X = csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(idx), 1 << DIM_BITS))
    X.sum_duplicates()
    y = (pf[idx] >= 50).astype(int)
    # Popular, clear-cut names count more.
    w = (0.5 + st[idx]) * (np.abs(pf[idx] - 50) / 50)
    clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-4,
                        learning_rate="optimal", random_state=0)
    clf.fit(X, y, sample_weight=w / w.mean())
    np.savez_compressed(dst, weights=clf.coef_[0].astype(np.float16),
                        bias=np.float32(clf.intercept_[0]), dim_bits=np.int32(DIM_BITS))
    print(f"trained on {len(idx)} names -> {dst} ({Path(dst).stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(float(a) for a in sys.argv[3:4]))
