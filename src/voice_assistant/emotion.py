"""Emotion carried from the reply text to the face.

The LLM is asked to end every reply with a tag like ``[[emotion:happy]]``. The
offline backend appends the same tag, so both backends feed the face the same
way and the tag never reaches the screen or the speaker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

EMOTIONS = ("neutral", "happy", "thinking", "surprised", "sad")
DEFAULT_EMOTION = "neutral"

_TAG = re.compile(r"\[\[\s*emotion\s*:\s*([a-zA-Z]+)\s*\]\]", re.IGNORECASE)
_LOOSE_TAG = re.compile(r"\[\s*emotion\s*:\s*([a-zA-Z]+)\s*\]", re.IGNORECASE)

# Words that hint at an emotion when a backend forgets to tag its reply.
_HINTS = {
    "happy": ("سعيد", "مبسوط", "تمام", "جميل", "حبيبي", "great", "happy", "nice", "glad", "😊"),
    "sad": ("للأسف", "معلش", "sorry", "sad", "unfortunately"),
    "surprised": ("غريبة", "مفاجأة", "wow", "surprising", "really?"),
    "thinking": ("مش متأكد", "يمكن", "أعتقد", "maybe", "not sure", "let me think"),
}


def normalize_emotion(name: Optional[str]) -> str:
    if not name:
        return DEFAULT_EMOTION
    name = name.strip().lower()
    return name if name in EMOTIONS else DEFAULT_EMOTION


def split_emotion(text: str) -> Tuple[str, str]:
    """Return (text without tags, emotion)."""
    emotion = None
    for pattern in (_TAG, _LOOSE_TAG):
        match = pattern.search(text or "")
        if match:
            emotion = normalize_emotion(match.group(1))
            text = pattern.sub("", text)
            break
    text = re.sub(r"\s{2,}", " ", (text or "")).strip()
    if emotion is None:
        emotion = infer_emotion(text)
    return text, emotion


def infer_emotion(text: str) -> str:
    lowered = (text or "").lower()
    for emotion, hints in _HINTS.items():
        if any(hint in lowered for hint in hints):
            return emotion
    return DEFAULT_EMOTION


@dataclass
class EmotionTagStripper:
    """Removes emotion tags from a token stream without leaking a partial tag.

    Text is emitted as soon as it is known not to be part of a tag. A trailing
    ``[`` is held back until the next delta shows whether a tag is starting.
    """

    tail_hold: int = 2
    _buffer: str = ""
    _found: Optional[str] = None

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._buffer += delta
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        out = []
        while self._buffer:
            start = self._buffer.find("[[")
            if start == -1:
                # No tag start; keep a small tail in case "[[": splits across deltas.
                if final:
                    out.append(self._buffer)
                    self._buffer = ""
                else:
                    keep = min(len(self._buffer), self.tail_hold)
                    out.append(self._buffer[:-keep] if keep else "")
                    self._buffer = self._buffer[-keep:] if keep else ""
                break
            out.append(self._buffer[:start])
            self._buffer = self._buffer[start:]
            end = self._buffer.find("]]")
            if end == -1:
                if final:
                    # Unterminated tag: drop it rather than show it.
                    self._buffer = ""
                break
            tag = self._buffer[: end + 2]
            match = _TAG.search(tag)
            if match:
                self._found = normalize_emotion(match.group(1))
            self._buffer = self._buffer[end + 2 :]
        return "".join(out)

    @property
    def emotion(self) -> Optional[str]:
        return self._found
