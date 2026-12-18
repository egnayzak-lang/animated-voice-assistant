"""Arabic text normalisation and word/character error rates.

Used for two things: comparing a transcript with the reference text it was
spoken from (WER), and matching user utterances against the offline backend's
intent patterns.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
TATWEEL = "\u0640"
ARABIC_PUNCT = "\u060c\u061b\u061f\u066b\u066c\u06d4\u0640"
PUNCT = re.compile(r"[^\w\s\u0600-\u06FF]|[" + ARABIC_PUNCT + r"]|_")
WHITESPACE = re.compile(r"\s+")

_ALEF = {"\u0622": "\u0627", "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627"}
_YEH = {"\u0649": "\u064a", "\u0626": "\u064a"}
_TEH = {"\u0629": "\u0647"}

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def strip_diacritics(text: str) -> str:
    return ARABIC_DIACRITICS.sub("", text).replace(TATWEEL, "")


def normalize_arabic(text: str) -> str:
    """Light normalisation: diacritics off, alef/yeh/teh-marbuta unified."""
    text = strip_diacritics(text)
    for src, dst in {**_ALEF, **_YEH, **_TEH}.items():
        text = text.replace(src, dst)
    return text


def to_ascii_digits(text: str) -> str:
    return text.translate(ARABIC_DIGITS)


def normalize_for_match(text: str) -> str:
    """Aggressive form used for WER and intent matching."""
    text = unicodedata.normalize("NFKC", text or "")
    text = normalize_arabic(text).lower()
    text = to_ascii_digits(text)
    text = PUNCT.sub(" ", text)
    text = WHITESPACE.sub(" ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    normalized = normalize_for_match(text)
    return normalized.split() if normalized else []


def _levenshtein(ref: List[str], hyp: List[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if r == h else 1))
        prev = cur
    return prev[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / float(len(ref))


def char_error_rate(reference: str, hypothesis: str) -> float:
    ref = list(normalize_for_match(reference).replace(" ", ""))
    hyp = list(normalize_for_match(hypothesis).replace(" ", ""))
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / float(len(ref))


def word_matches(reference: str, hypothesis: str) -> List[bool]:
    """Per-reference-word hit flags, aligned greedily (for error listings)."""
    ref = tokenize(reference)
    hyp = set(tokenize(hypothesis))
    return [word in hyp for word in ref]
