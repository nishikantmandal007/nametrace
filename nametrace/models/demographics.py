# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Geographic origin (UN subregion) + legacy gender head, NumPy BiLSTM."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .nn_numpy import NumpyBiLSTM


class DemographicsPredictor:
    """Character BiLSTM over the full name (weights from the original release)."""

    def __init__(self, model_path: Optional[Path] = None, **_ignored):
        self.model_path = model_path or Path(__file__).parent / "demographics.npz"
        self._model: Optional[NumpyBiLSTM] = None

    @property
    def model(self) -> NumpyBiLSTM:
        if self._model is None:
            self._model = NumpyBiLSTM(self.model_path)
        return self._model

    @property
    def regions(self) -> List[str]:
        return self.model.labels["region_classifier"]

    @property
    def genders(self) -> List[str]:
        return self.model.labels["gender_classifier"]

    def probabilities(self, names: List[str], batch_size: Optional[int] = None):
        """Return (gender_probs, region_probs) arrays for a list of names."""
        out = self.model.predict_proba(names, batch_size=batch_size or 512)
        return out["gender_classifier"], out["region_classifier"]

    def region_probs(self, name: str) -> Dict[str, float]:
        _, r = self.probabilities([name])
        return dict(zip(self.regions, r[0].tolist()))

    @staticmethod
    def _top(probs: np.ndarray, labels: List[str], k: int):
        order = np.argsort(-probs)[:k]
        return [(labels[i], float(probs[i])) for i in order]

    def predict(self, names, topk: Optional[int] = 1, batch_size: Optional[int] = None):
        """Backwards-compatible: (gender, subregion, confidence) per name."""
        single = isinstance(names, str)
        lst = [names] if single else list(names)
        if not lst:
            return []
        g, r = self.probabilities(lst, batch_size)
        res = []
        for gi, ri in zip(g, r):
            gt = self._top(gi, self.genders, max(1, topk or 1))
            rt = self._top(ri, self.regions, max(1, topk or 1))
            conf = {"gender": gt[0][1], "subregion": rt[0][1]}
            if (topk or 1) == 1:
                res.append((gt[0][0], rt[0][0], conf))
            else:
                res.append((gt, rt, conf))
        return res[0] if single else res
