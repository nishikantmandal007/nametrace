# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Script-agnostic name normalisation shared by the runtime and data builders."""

from __future__ import annotations

import re
import unicodedata

try:  # Optional: transliterate Devanagari, Tamil, Cyrillic, Arabic, CJK, ...
    from anyascii import anyascii as _anyascii
except Exception:  # pragma: no cover - anyascii is a tiny optional dependency
    _anyascii = None

_NON_LETTER = re.compile(r"[^a-z]")
_LATIN_EXTRA = str.maketrans({"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ð": "d",
                              "þ": "th", "ł": "l", "đ": "d", "ı": "i", "ħ": "h"})


def is_latin(text: str) -> bool:
    for ch in text:
        if ch.isalpha() and not ("LATIN" in unicodedata.name(ch, "")):
            return False
    return True


def to_latin(text: str) -> str:
    """Return a Latin-script version of ``text`` (keeps accents if already Latin)."""
    text = unicodedata.normalize("NFC", text)
    if is_latin(text) or _anyascii is None:
        return text
    return _anyascii(text)


def key(token: str) -> str:
    """Lookup key: lowercase ASCII letters only (José -> jose, Zoë -> zoe)."""
    token = to_latin(token).casefold().translate(_LATIN_EXTRA)
    token = unicodedata.normalize("NFKD", token)
    token = "".join(ch for ch in token if not unicodedata.combining(ch))
    return _NON_LETTER.sub("", token)
