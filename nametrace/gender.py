# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Worldwide gender inference from names.

Pipeline (all pure Python/NumPy):
  1. Parse the name: titles (Mr/Mrs/Smt/Shri/Frau...), initials (K. Ramesh),
     relation markers (S/O, D/O, W/O), "Last, First", surname-first orders
     (Wang Fang, Nguyen Thi Lan, Orban Viktor).
  2. Look up each given-name token in a ~700k name lexicon built from
     names-dataset (105 countries), Jörg Michael's nam_dict (Europe) and
     Indian electoral-roll statistics (naampy). Names whose gender depends on
     the country (Andrea, Nikita, Jean, Kim, Simone...) are resolved with a
     country context taken from a hint, the surname, or the origin model.
  3. Add rule evidence: Indian markers (Kaur, Devi, Kumari, Begum, -ben/-bhai),
     Slavic/Baltic/Greek/Icelandic surname morphology (-ova/-ov, -ska/-ski,
     -aite, -ou, -dottir), Arabic/Malay bin/binti, Vietnamese Thi/Van.
  4. Unknown tokens fall back to a hashed char n-gram model.
  Evidence is pooled in log-odds space.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geo import COUNTRY2SUB, HUB_COUNTRIES, OVERRIDE_ALIAS
from .chinese import HAN, ChineseGender
from .models.ngram import NgramGenderModel
from .text import key as norm_key, to_latin

_DATA = Path(__file__).parent / "data"
_MODELS = Path(__file__).parent / "models"

CLIP = 4.6  # |logit| cap == probability 0.01 / 0.99

TITLES_M = {"mr", "mister", "sir", "shri", "shree", "shriman", "thiru", "thiru", "janab",
            "herr", "hr", "senor", "sr", "sig", "signor", "monsieur", "mons", "dom", "don",
            "pan", "gospodin", "bay", "bey", "master", "mstr", "lord", "father", "fr",
            "brother", "br", "sheikh", "shaikh"}
TITLES_F = {"mrs", "ms", "miss", "mss", "smt", "shrimati", "srimati", "sushri", "kumari",
            "km", "kum", "thirumathi", "tmt", "selvi", "frau", "fr", "senora", "sra",
            "senorita", "srta", "signora", "sigra", "signorina", "madame", "mme",
            "mademoiselle", "mlle", "dona", "pani", "gospozha", "hanim", "lady", "dame",
            "madam", "mother", "sister", "sr", "begum", "bibi", "mx"}
TITLES_N = {"dr", "doctor", "prof", "professor", "er", "engr", "eng", "ing", "adv",
            "advocate", "ca", "cs", "capt", "captain", "col", "maj", "gen", "lt", "cdr",
            "rev", "revd", "hon", "honble", "justice", "sri", "pt", "pandit", "ustad",
            "hajji", "haji", "hj", "dipl", "mag", "phd", "jr", "sr", "ii", "iii", "iv",
            "esq", "late", "lt"}
# "fr"/"sr" are ambiguous (Frau/Father, Sister/Señor/Senior): neutral when ambiguous.
_AMBIG_TITLES = {"fr", "sr"}

# Tokens that mark gender anywhere after the first given name.
MARKERS = {
    # South Asia
    "kaur": 0.99, "devi": 0.98, "kumari": 0.97, "bai": 0.93, "ben": 0.95, "bahen": 0.97,
    "begum": 0.99, "bibi": 0.97, "khatun": 0.99, "khatoon": 0.99, "bano": 0.98,
    "banu": 0.97, "nisa": 0.97, "nissa": 0.97, "unnisa": 0.98, "unnissa": 0.98,
    "nessa": 0.97, "sultana": 0.95, "ammal": 0.98, "amma": 0.95,
    "bhai": 0.04, "kumar": 0.06, "singh": 0.12, "uddin": 0.03, "ud": 0.08,
    "ullah": 0.03, "prasad": 0.12, "chand": 0.08, "lal": 0.12,
    # Arabic / Malay / Indonesian / Hebrew patronymic particles
    "binti": 0.99, "binte": 0.99, "bint": 0.99, "bte": 0.98,
    "bin": 0.03, "ibn": 0.03, "bn": 0.05,
    # Vietnamese middle names
    "thi": 0.98, "van": 0.04,
    # Icelandic / Scandinavian patronymic endings handled in morphology
}
# Weak markers are only trusted as non-first tokens of >=2-token names.
_SLAVIC = {"RU", "UA", "BY", "BG", "PL", "CZ", "SK", "RS", "HR", "BA", "ME", "MK", "SI",
           "KZ", "KG", "UZ", "TJ", "TM", "MD", "LV", "LT", "EE", "AM", "AZ", "GE"}
_GREEK = {"GR", "CY"}
_EAST_ASIAN_SURNAMES = {
    "wang", "li", "zhang", "liu", "chen", "yang", "huang", "zhao", "wu", "zhou", "xu", "sun",
    "zhu", "hu", "guo", "lin", "gao", "luo", "zheng", "liang", "xie", "tang", "deng",
    "feng", "cao", "peng", "zeng", "xiao", "tian", "dong", "pan", "yuan", "cai", "jiang", "yu",
    "du", "ye", "cheng", "wei", "su", "lu", "ding", "ren", "shen", "yao", "jin", "fu",
    "kim", "park", "choi", "jung", "jeong", "kang", "cho", "yoon", "jang", "lim", "shin",
    "kwon", "hwang", "ahn", "yoo", "hong", "jeon", "ko", "moon", "yang", "son", "bae", "baek",
    "lee", "yi", "rhee", "oh", "han", "seo", "nam", "chung", "chang", "chan", "wong", "ng",
    "leung", "cheung", "lau", "tan", "goh", "teo", "ong", "koh", "chua", "yap", "lai", "chu"}
_VIET_SURNAMES = {"nguyen", "tran", "le", "pham", "hoang", "huynh", "phan", "vu", "vo",
                  "dang", "bui", "do", "ho", "ngo", "duong", "ly", "dinh", "trinh", "truong",
                  "lam", "mai", "cao", "luu", "ha", "ta", "doan", "la", "luong", "trieu"}
# Given-name prefixes that say little on their own when another name follows
# (Telugu/Tamil/Bengali compounds: Venkata Lakshmi, Sri Devi, Sai Kumar...).
SOFT_PREFIXES = {"venkata", "venkat", "sri", "shri", "sree", "shree", "naga", "sai", "satya",
                 "surya", "syamala", "veera", "vijaya", "siva", "shiva", "durga", "rama",
                 "uma", "jaya", "anjani", "bala", "raja", "mohammad", "mohammed", "muhammad",
                 "mohd", "md", "mohamed", "syed", "sayed", "sheikh", "shaikh", "abdul", "abu",
                 "lakshmi"}
SOUTH_ASIAN_SURNAMES = {"iyer", "iyengar", "nair", "menon", "pillai", "reddy", "naidu", "rao",
                        "chowdhury", "chaudhary", "chaudhry", "mukherjee", "banerjee",
                        "chatterjee", "bhattacharya", "ganguly", "das", "dutta", "ghosh", "bose",
                        "sen", "patil", "deshmukh", "kulkarni", "joshi", "desai", "mehta",
                        "shah", "trivedi", "pandey", "mishra", "tiwari", "yadav", "verma",
                        "agarwal", "aggarwal", "gupta", "jain", "saxena", "srivastava",
                        "chauhan", "rathore", "thakur", "gowda", "hegde", "shetty", "kamath",
                        "nambiar", "kurup", "warrier", "namboodiri", "chettiar", "mudaliar",
                        "gounder", "thevar", "nadar", "sharma", "patel", "kapoor", "khanna",
                        "malhotra", "mehra", "bhatia", "sethi", "arora", "gill", "sandhu",
                        "sidhu", "dhillon", "grewal", "brar", "bajwa", "kaur", "singh",
                        "kumar", "devi", "prasad", "ali", "khan", "ansari", "qureshi"}

_KANA = re.compile(r"[\u3040-\u30ff]")
_CJK_TOKEN = re.compile(r"^[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{1,8}$")
_REL = re.compile(r"\b(?:s|d|w|c)\s*/\s*o\b.*$|\b(?:son|daughter|wife)\s+of\b.*$", re.I)
_SPLIT = re.compile(r"[\s,]+")


@dataclass
class GenderResult:
    gender: Optional[str]
    p_female: Optional[float]
    confidence: float
    source: str
    given: List[str] = field(default_factory=list)
    surname: Optional[str] = None
    context: Dict[str, float] = field(default_factory=dict)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return max(-CLIP, min(CLIP, math.log(p / (1 - p))))


class _SortedTable:
    """Memory-light exact lookup over a sorted fixed-width byte array."""

    def __init__(self, keys: np.ndarray):
        self.keys = keys
        self.width = keys.dtype.itemsize

    def find(self, k: str) -> int:
        b = k.encode("utf-8") if not k.isascii() else k.encode("ascii")
        if not b or len(b) > self.width:
            return -1
        i = int(np.searchsorted(self.keys, b))
        if i < len(self.keys) and self.keys[i] == b:
            return i
        return -1


class GenderEngine:
    def __init__(self, data_dir: Path = _DATA, models_dir: Path = _MODELS,
                 region_fn=None):
        fn = np.load(data_dir / "first_names.npz", allow_pickle=False)
        self._fn = _SortedTable(fn["keys"])
        self._pf = fn["p_female"]
        self._fstr = fn["strength"]
        self._ov: Dict[str, Dict[str, int]] = json.loads(str(fn["overrides"]))
        self._nat = _SortedTable(fn["native_keys"]) if "native_keys" in fn.files else None
        if self._nat is not None:
            self._nat_pf = fn["native_p_female"]
            self._nat_str = fn["native_strength"]
        sn = np.load(data_dir / "surnames.npz", allow_pickle=False)
        self._sn = _SortedTable(sn["keys"])
        self._sstr = sn["strength"]
        self._sc = sn["countries"]
        self._sw = sn["weights"]
        self._ngram = NgramGenderModel(models_dir / "gender_ngram.npz")
        cn_path = data_dir / "chinese.npz"
        self._cn = ChineseGender(cn_path) if cn_path.exists() else None
        self._region_fn = region_fn  # optional: full name -> {subregion: prob}

    # ----------------------------------------------------------- lookups
    def first_name(self, k: str) -> Optional[Tuple[Optional[float], int]]:
        i = self._fn.find(k)
        if i < 0:
            return None
        pf = int(self._pf[i])
        return (None if pf == 255 else pf / 100.0), int(self._fstr[i])

    def native_first_name(self, raw: str) -> Optional[Tuple[float, int]]:
        """Exact lookup of a CJK/Hangul/Kana given name; also tries dropping a
        leading surname (王芳 -> 芳, 欧阳娜娜 -> 娜娜)."""
        if self._nat is None or not _CJK_TOKEN.match(raw):
            return None
        for cut in (0, 1, 2):
            cand = raw[cut:]
            if not cand or (cut and len(cand) < 1):
                break
            i = self._nat.find(cand)
            if i >= 0:
                return int(self._nat_pf[i]) / 100.0, int(self._nat_str[i])
        return None

    def _han(self, name: str, ctx: Dict[str, float]) -> Optional[Tuple[float, float]]:
        if self._cn is None or not HAN.search(name) or _KANA.search(name):
            return None
        if ctx.get("JP", 0) >= 0.3:
            return None  # Japanese kanji names use the native table
        toks = name.split()
        han_toks = [t for t in toks if HAN.search(t)]
        if len(han_toks) == 1 and len(toks) > 1:
            # "宜庭 Chuang": the Han token is the given name; split only if it
            # clearly also carries a surname (3+ characters).
            tok = "".join(ch for ch in han_toks[0] if HAN.match(ch))
            if len(tok) >= 3:
                sur, given = self._cn.split(tok)
                tok = given if sur else tok
            return self._cn.given_name(tok)
        sur, given = self._cn.split(name)
        if sur is None or not 1 <= len(given) <= 2:
            return None  # Japanese kanji names (田中花子) fall through to the native table
        return self._cn.given_name(given)

    def _pinyin(self, given: List[str], surname: List[str], ctx: Dict[str, float]):
        if self._cn is None or not given or not surname:
            return None
        s = surname[0] if surname[0] in self._cn.pinyin_surnames else surname[-1]
        if s not in self._cn.pinyin_surnames:
            return None
        chinese_ctx = sum(ctx.get(c, 0) for c in ("CN", "TW", "HK", "MO", "SG", "MY"))
        if chinese_ctx < 0.25 and s not in _EAST_ASIAN_SURNAMES:
            return None
        gk = [g for g in given if g != s]
        if not gk or len(gk) > 2:
            return None
        return self._cn.romanised("".join(gk))

    def is_known_first_name(self, k: str, min_strength: int = 1) -> bool:
        r = self.first_name(k)
        return r is not None and r[1] >= min_strength

    def surname_origin(self, k: str) -> Tuple[Dict[str, float], int]:
        i = self._sn.find(k)
        if i < 0:
            return {}, 0
        dist = {}
        for c, w in zip(self._sc[i], self._sw[i]):
            if c and w:
                dist[c.decode()] = w / 100.0
        return dist, int(self._sstr[i])

    def _surname_strength(self, k: str) -> int:
        i = self._sn.find(k)
        return int(self._sstr[i]) if i >= 0 else 0

    # ----------------------------------------------------------- parsing
    def parse(self, name: str):
        """Return (title_logit, given_tokens, surname_tokens, marker_tokens)."""
        raw = to_latin(name)
        raw = _REL.sub("", raw)
        flipped = False
        if raw.count(",") == 1:
            last, first = raw.split(",")
            if first.strip() and last.strip():
                raw, flipped = f"{first} {last}", True
        parts = [p for p in _SPLIT.split(raw) if p]
        title_logit = 0.0
        tokens: List[str] = []
        for p in parts:
            pieces = [x for x in re.split(r"[.\-]", p) if x] if "." in p else [p]
            for piece in pieces:
                k = norm_key(piece)
                if not k:
                    continue
                if not tokens:  # titles only at the start
                    if k in TITLES_F and k not in _AMBIG_TITLES:
                        title_logit += 4.0
                        continue
                    if k in TITLES_M and k not in _AMBIG_TITLES:
                        title_logit -= 4.0
                        continue
                    if k in TITLES_N or k in _AMBIG_TITLES:
                        continue
                if len(k) == 1:  # initials
                    continue
                tokens.append(k)
        # Hyphenated given names like Jean-Pierre / Min-ji: try joined form first.
        tokens = [t for t in tokens if t not in TITLES_N or len(tokens) == 1]
        if not tokens:
            return title_logit, [], [], []

        markers = [t for t in tokens[1:] if t in MARKERS]
        core = [t for i, t in enumerate(tokens) if not (i > 0 and t in MARKERS)]
        if not core:
            core = tokens[:1]
        if len(core) == 1:
            return title_logit, core, [], markers

        given, surname = core[:-1], core[-1:]
        if not flipped:
            first, last = core[0], core[-1]
            f_first = (self.first_name(first) or (None, 0))[1]
            s_first = self._surname_strength(first)
            f_last = (self.first_name(last) or (None, 0))[1]
            s_last = self._surname_strength(last)
            viet = first in _VIET_SURNAMES and (
                len(core) >= 3 or any(m in ("thi", "van") for m in markers))
            east_asian = first in _EAST_ASIAN_SURNAMES and (
                len(core) >= 3 or (f_last >= max(1, s_last - 2) and s_first >= s_last))
            if viet or east_asian or (s_first - f_first >= 3 and f_last - s_last >= 1):
                given, surname = core[1:], core[:1]
            elif core[0] in SOFT_PREFIXES and f_last > s_last:
                # "Venkata Lakshmi", "Sai Pallavi": both tokens are given names
                given, surname = core, []
            if viet and len(given) > 1 and given[0] in ("van", "thi"):
                markers.append(given.pop(0))
        return title_logit, given, surname, markers

    # ----------------------------------------------------------- context
    def context(self, surname: List[str], full_name: str, country: Optional[str]) -> Dict[str, float]:
        if country:
            return {country.upper(): 1.0}
        dist: Dict[str, float] = {}
        if surname:
            s = surname[-1]
            if s in SOUTH_ASIAN_SURNAMES:
                return {"IN": 0.9}
            d, strength = self.surname_origin(s)
            # Diaspora: hub-country mass (US/GB/UAE...) follows the surname's
            # strongest non-hub origin when that origin is clear.
            non_hub = [(w, c) for c, w in d.items() if c not in HUB_COUNTRIES]
            if non_hub and max(non_hub)[0] >= 0.2:
                top = max(non_hub)[1]
                d = {c: w for c, w in d.items() if c not in HUB_COUNTRIES}
                d[top] += 1.0 - sum(d.values())
            alpha = min(1.0, 0.35 + strength / 10)
            for c, w in d.items():
                dist[c] = dist.get(c, 0.0) + alpha * w
        return dist

    def _given_p(self, k: str, ctx: Dict[str, float], ctx_lazy) -> Tuple[Optional[float], float, str]:
        """Return (p_female, weight, source) for one given-name token."""
        hit = self.first_name(k)
        if hit is None and len(k) > 4:
            # Gujarati/Marathi suffixes: Hetalben, Rameshbhai, Lakshmibai
            for suf, p in (("ben", 0.96), ("bahen", 0.97), ("bhai", 0.04), ("bai", 0.92)):
                if k.endswith(suf) and self.first_name(k[: -len(suf)]):
                    return p, 1.0, "rule"
        if hit is None or hit[0] is None:
            return self._ngram.p_female(k), 0.6, "model"
        g, strength = hit
        ov = self._ov.get(k)
        if ov:
            if not ctx:
                ctx = ctx_lazy()
            if ctx:
                mass = sum(ctx.values())
                mix = sum(w * (ov.get(c, ov.get(OVERRIDE_ALIAS.get(c, ""), g * 100)) / 100.0)
                          for c, w in ctx.items())
                g = mix + (1 - min(mass, 1.0)) * g if mass < 1 else mix / mass
        weight = 0.55 + 0.05 * strength
        return g, weight, "lexicon"

    def _origin_in(self, k: str, countries) -> bool:
        d, _ = self.surname_origin(k)
        return bool(d) and sum(w for c, w in d.items() if c in countries) >= 0.4

    def _morphology(self, s: str) -> Optional[float]:
        """Gender evidence from surname form (Slavic, Baltic, Greek, Icelandic).

        Paired forms only count when the counterpart exists AND is of the
        right origin, so Medina/Martin/Santos are never touched.
        """
        if s.endswith(("dottir", "dotter")):
            return 0.99
        if s.endswith(("aite", "ayte", "iute", "iene", "uviene")) and len(s) > 6:
            return 0.97  # Lithuanian maiden / married forms
        pairs = (("ova", "ov", _SLAVIC), ("eva", "ev", _SLAVIC), ("ina", "in", _SLAVIC),
                 ("yna", "yn", _SLAVIC), ("aya", "oy", _SLAVIC), ("aya", "iy", _SLAVIC),
                 ("ska", "ski", _SLAVIC), ("cka", "cki", _SLAVIC), ("dzka", "dzki", _SLAVIC),
                 ("ova", "", _SLAVIC), ("ou", "os", _GREEK), ("ou", "is", _GREEK))
        for f_suf, m_suf, origin in pairs:
            if s.endswith(f_suf) and len(s) > len(f_suf) + 2:
                stem = s[: -len(f_suf)] + m_suf
                if self._origin_in(stem, origin):
                    return 0.96
        for f_suf, m_suf, origin in pairs:
            if m_suf and s.endswith(m_suf) and len(s) > len(m_suf) + 2:
                fem = s[: -len(m_suf)] + f_suf
                if self._sn.find(fem) >= 0 and self._origin_in(s, origin):
                    return 0.08
        return None

    # ----------------------------------------------------------- predict
    def predict(self, name: str, country: Optional[str] = None) -> GenderResult:
        title_logit, given, surname, markers = self.parse(name)
        if not given and not title_logit:
            return GenderResult(None, None, 0.0, "none")

        ctx = self.context(surname, name, country)
        ctx_cache: Dict[str, Dict[str, float]] = {}

        def ctx_lazy():
            if "v" not in ctx_cache:
                ctx_cache["v"] = self._region_context(name) if self._region_fn else {}
            return ctx_cache["v"]

        total, sources = title_logit, []
        if title_logit:
            sources.append("title")
        # 1) Names written in Han characters (王芳, 欧阳娜娜): Chinese model.
        han = self._han(name, ctx)
        if han:
            total += 1.3 * han[1] * _logit(han[0])
            sources.append("lexicon")
            given = []
        native = None
        for raw in name.split():
            native = self.native_first_name(unicodedata.normalize("NFC", raw))
            if native:
                break
        if native and han:
            # Both sources know this Han name: let the native (names-dataset) table add evidence.
            total += 0.5 * (0.55 + 0.05 * native[1]) * _logit(native[0])
            native = None
        if native:
            total += (0.55 + 0.05 * native[1]) * _logit(native[0])
            sources.append("lexicon")
            given = []  # transliterated CJK is far less informative
        # 2) Romanised Chinese (Wang Fang, Li Jianguo, Zhang Xiu-ying): pinyin stats.
        pin = self._pinyin(given, surname, ctx)
        if pin:
            total += 1.2 * _logit(pin[0])
            sources.append("lexicon")
        n = len(given)
        for i, k in enumerate(given):
            p, w, src = self._given_p(k, ctx, ctx_lazy)
            if p is None:
                continue
            # Position: first given name dominates (Jean-Marie, Maria Jose) unless
            # it is a soft prefix (Venkata Lakshmi, Md Rafiq, Sai Pallavi).
            if i == 0:
                pos = 0.35 if (n > 1 and k in SOFT_PREFIXES) else 1.0
            else:
                pos = 1.0 if given[0] in SOFT_PREFIXES else 0.45
            total += (0.3 if pin else 1.0) * pos * w * _logit(p)
            sources.append(src)

        viet = bool(surname and surname[0] in _VIET_SURNAMES)
        south_asian = bool(surname and surname[-1] in SOUTH_ASIAN_SURNAMES) or \
            ctx.get("IN", 0) >= 0.3
        for m in markers:
            if m in ("thi", "van") and not viet:
                continue
            if m in ("ben", "bai", "amma", "lal", "chand") and not south_asian:
                continue  # Hebrew "ben", English "Lal"... need South Asian context
            total += 1.2 * _logit(MARKERS[m])
            sources.append("rule")
        if surname:
            mp = self._morphology(surname[-1])
            if mp is not None:
                total += 0.9 * _logit(mp)
                sources.append("rule")

        if not sources:
            return GenderResult(None, None, 0.0, "none", given, surname[-1] if surname else None, ctx)
        p = 1.0 / (1.0 + math.exp(-total))
        src = "+".join(sorted(set(sources), key=["title", "lexicon", "rule", "model"].index))
        return GenderResult("female" if p >= 0.5 else "male", p, max(p, 1 - p), src,
                            given, surname[-1] if surname else None, ctx)

    def _region_context(self, name: str) -> Dict[str, float]:
        """Map the origin model's subregion probabilities onto countries."""
        try:
            probs = self._region_fn(name)
        except Exception:
            return {}
        out: Dict[str, float] = {}
        for c, sub in COUNTRY2SUB.items():
            p = probs.get(sub, 0.0)
            if p > 0.05:
                n = sum(1 for s in COUNTRY2SUB.values() if s == sub)
                out[c] = 0.6 * p / n
        return out
