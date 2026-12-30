# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""High-level API for name prediction (no PyTorch required)."""

import math
from pathlib import Path
from typing import Dict, List, Optional, Union

from .gender import TITLES_F, TITLES_M, TITLES_N, GenderEngine
from .models.demographics import DemographicsPredictor
from .human import HumanFeaturizer, HumanModel, WordFreq

_TITLES = TITLES_F | TITLES_M | TITLES_N


class _HumanDetector:
    """Batch wrapper around the whole-string human-name model."""

    def __init__(self, model: HumanModel):
        self.model = model

    def predict(self, names, batch_size: Optional[int] = None):
        if isinstance(names, str):
            return self.model.predict(names)
        return [self.model.predict(n) for n in names]


class NameTracer:
    """Predict whether a string is a human name, plus gender and origin.

    Args:
        device: ignored (kept for backwards compatibility; inference is NumPy/CPU).
        blend_bilstm: weight of the original full-name BiLSTM gender head when
            the given name is not in the lexicon (0 disables it).
    """

    def __init__(self, device: Optional[str] = None, blend_bilstm: float = 0.3):
        self.device = "cpu"
        self.blend_bilstm = blend_bilstm
        self._gender: Optional[GenderEngine] = None
        self._demo: Optional[DemographicsPredictor] = None
        self._human: Optional[_HumanDetector] = None

    # --------------------------------------------------------------- lazy parts
    @property
    def demographics_predictor(self) -> DemographicsPredictor:
        if self._demo is None:
            self._demo = DemographicsPredictor()
        return self._demo

    @property
    def gender_engine(self) -> GenderEngine:
        if self._gender is None:
            self._gender = GenderEngine(region_fn=self.demographics_predictor.region_probs)
        return self._gender

    @property
    def human_detector(self) -> "_HumanDetector":
        if self._human is None:
            pkg = Path(__file__).parent
            fz = HumanFeaturizer(self.gender_engine, WordFreq(pkg / "data" / "words.npz"), _TITLES)
            self._human = _HumanDetector(HumanModel(pkg / "models" / "human_lr.npz", fz))
        return self._human

    # ----------------------------------------------------------------- public
    def predict_gender(self, name: str, country: Optional[str] = None) -> Dict:
        """Gender only (no human check). ``country`` is an optional ISO-2 hint."""
        r = self.gender_engine.predict(name, country=country)
        return {"gender": r.gender, "p_female": r.p_female, "confidence": r.confidence,
                "source": r.source, "given_names": r.given, "surname": r.surname}

    def predict(self, names: Union[str, List[str]], topk: Optional[int] = 1,
                batch_size: Optional[int] = None,
                country: Optional[Union[str, List[Optional[str]]]] = None) -> Union[Dict, List[Dict]]:
        """Predict if name(s) are human and, if so, gender and subregion.

        Args:
            names: a name or list of names (any script; non-Latin is transliterated).
            topk: number of (label, prob) pairs to return when > 1.
            batch_size: chunk size for the neural parts.
            country: optional ISO-2 country hint (or a list, one per name) that
                resolves country-dependent names (Andrea in IT vs US, Nikita in IN vs RU).
        """
        single = isinstance(names, str)
        if not single and not isinstance(names, list):
            raise ValueError("names must be either a string or list of strings")
        lst = [names] if single else names
        if not lst:
            return []
        countries = country if isinstance(country, list) else [country] * len(lst)

        human = self.human_detector.predict(lst, batch_size=batch_size)
        idx = [i for i, (h, _) in enumerate(human) if h]
        g_probs = r_probs = None
        if idx:
            g_probs, r_probs = self.demographics_predictor.probabilities([lst[i] for i in idx], batch_size)
        demo = self.demographics_predictor
        k = max(1, topk or 1)

        out = []
        j = 0
        for i, (is_h, h_conf) in enumerate(human):
            if not is_h:
                out.append({"is_human": False, "gender": None, "subregion": None,
                            "gender_source": None,
                            "confidence": {"human": h_conf, "gender": None, "subregion": None}})
                continue
            gp, rp = g_probs[j], r_probs[j]
            j += 1
            res = self.gender_engine.predict(lst[i], country=countries[i])
            lstm_pf = float(gp[demo.genders.index("female")])
            if res.p_female is None:
                pf, src = lstm_pf, "bilstm"
            elif res.source == "model" and self.blend_bilstm > 0:
                lg = lambda p: math.log(max(p, 1e-6) / max(1 - p, 1e-6))  # noqa: E731
                z = (1 - self.blend_bilstm) * lg(res.p_female) + self.blend_bilstm * lg(lstm_pf)
                pf, src = 1 / (1 + math.exp(-z)), "model+bilstm"
            else:
                pf, src = res.p_female, res.source
            gender_pairs = sorted([("female", pf), ("male", 1 - pf)], key=lambda x: -x[1])
            regions = demo._top(rp, demo.regions, k)
            out.append({
                "is_human": True,
                "gender": gender_pairs[0][0] if k == 1 else gender_pairs[:k],
                "subregion": regions[0][0] if k == 1 else regions,
                "gender_source": src,
                "confidence": {"human": h_conf, "gender": gender_pairs[0][1],
                               "subregion": regions[0][1]},
            })
        return out[0] if single else out
