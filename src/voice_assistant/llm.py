"""Reply generation: a hosted OpenAI-compatible API, or a deterministic offline
backend that needs no key and no network.

Both backends stream text in small deltas and both end the stream with an
emotion tag, so the rest of the pipeline (sentence chunking, TTS, the face) is
identical whichever one is configured.
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, Iterator, List, Optional, Protocol

import requests

from .config import LLMConfig
from .textnorm import normalize_arabic, normalize_for_match, to_ascii_digits


class LLMError(RuntimeError):
    pass


@dataclass
class Message:
    role: str
    content: str


class LLMBackend(Protocol):
    name: str

    def stream(self, messages: List[Message]) -> Iterator[str]:
        ...


# ---------------------------------------------------------------------------
# Hosted, OpenAI-compatible
# ---------------------------------------------------------------------------


class OpenAICompatLLM:
    """Any /v1/chat/completions endpoint: OpenAI, Groq, Together, a local server."""

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None):
        self.config = config or LLMConfig()
        self.name = f"openai-compatible:{self.config.model}"
        self._api_key = api_key

    @property
    def api_key(self) -> str:
        import os

        key = self._api_key or os.environ.get(self.config.api_key_env)
        if not key:
            raise LLMError(
                f"no API key: set {self.config.api_key_env} or switch llm.backend to offline"
            )
        return key

    def stream(self, messages: List[Message]) -> Iterator[str]:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        try:
            response = requests.post(
                url, json=payload, headers=headers, stream=True, timeout=self.config.timeout_s
            )
        except requests.RequestException as exc:
            raise LLMError(f"request to {url} failed: {exc}") from exc
        if response.status_code >= 400:
            body = response.text[:300]
            raise LLMError(f"{url} returned HTTP {response.status_code}: {body}")
        for delta in iter_sse_deltas(response.iter_lines(decode_unicode=True)):
            yield delta
        response.close()


def iter_sse_deltas(lines: Iterable[str]) -> Iterator[str]:
    """Parse an OpenAI-style SSE stream into content deltas."""
    for raw in lines:
        if raw is None:
            continue
        line = raw.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        choices = payload.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            yield content
        if choice.get("finish_reason"):
            return


# ---------------------------------------------------------------------------
# Offline, deterministic
# ---------------------------------------------------------------------------

_AR_MONTHS = [
    "يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
    "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر",
]
_AR_WEEKDAYS = {
    0: "الاثنين", 1: "الثلاثاء", 2: "الأربعاء", 3: "الخميس",
    4: "الجمعة", 5: "السبت", 6: "الأحد",
}

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_arithmetic(expression: str) -> Optional[float]:
    """Evaluate + - * / ** % over numbers only. No names, no calls, no eval."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("unsupported expression")

    try:
        value = walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if value != value or abs(value) > 1e15:  # NaN / runaway
        return None
    return value


def format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


_MATH_WORDS = [
    ("زائد", "+"), ("اجمع", "+"), ("بالإضافة", "+"),
    ("ناقص", "-"), ("اطرح", "-"),
    ("مضروب في", "*"), ("ضرب", "*"), ("في", "*"), ("×", "*"),
    ("مقسوم على", "/"), ("تقسيم", "/"), ("÷", "/"),
    ("على", "/"),
    ("يساوي", ""), ("بيساوي", ""), ("كام", ""), ("احسب", ""), ("=", ""),
]


_MATH_WORDS_NORM = [
    (normalize_for_match(word), symbol)
    for word, symbol in _MATH_WORDS
    if normalize_for_match(word)  # symbols like '×' normalise to '' and would match everywhere
]


_NOT_A_NAME = {
    "مش", "مشغول", "هنا", "عايز", "محتاج", "مين", "ايه", "إيه", "كام", "فين",
    "ازاي", "إزاي", "ليه", "هو", "هي", "ده", "دي", "عمر",  # placeholder replaced below
}
_NOT_A_NAME.discard("عمر")


class OfflineLLM:
    """Rule-based Arabic/English replies. Deterministic, instant, no key.

    It is not a language model: it matches a handful of intents, does real
    arithmetic, reads the real clock, remembers the user's name within a
    session, and otherwise says plainly that it did not understand. That is
    enough for the pipeline to be exercised and measured end to end, and it is
    the fallback when no API key is configured.
    """

    name = "offline"

    def __init__(self, config: Optional[LLMConfig] = None, now: Optional[datetime] = None):
        self.config = config or LLMConfig()
        self._now = now
        self.user_name: Optional[str] = None
        self.last_intent: Optional[str] = None
        self.turn_count = 0

    # -- public ----------------------------------------------------------
    def stream(self, messages: List[Message]) -> Iterator[str]:
        reply = self.reply(messages)
        for piece in _token_chunks(reply):
            yield piece

    def reply(self, messages: List[Message]) -> str:
        user_text = ""
        for message in reversed(messages):
            if message.role == "user":
                user_text = message.content
                break
        self.turn_count += 1
        text, emotion = self.respond(user_text)
        return f"{text} [[emotion:{emotion}]]"

    # -- intent handling -------------------------------------------------
    def respond(self, user_text: str) -> tuple[str, str]:
        raw = (user_text or "").strip()
        norm = normalize_for_match(raw)
        self._remember_name(raw)
        if not norm:
            self.last_intent = "empty"
            return "أنا سامعك، بس مسمعتش كلام. جرّب تاني.", "thinking"

        english = _looks_english(norm)
        intent = self._intent(norm, raw)
        self.last_intent = intent
        rng = random.Random(hash(norm) & 0xFFFF)

        if intent == "greeting":
            name = f" يا {self.user_name}" if self.user_name else ""
            return rng.choice([
                f"أهلاً بيك{name}. أنا سامعك، اتكلم براحتك.",
                f"أهلاً{name}! قوللي محتاج إيه.",
            ]), "happy"
        if intent == "how_are_you":
            return rng.choice([
                "أنا تمام والحمد لله، وانتَ عامل إيه؟",
                "كل حاجة تمام عندي. إنت أخبارك إيه؟",
            ]), "happy"
        if intent == "who_are_you":
            return (
                "أنا مساعد صوتي شغال على جهازك: بسمعك، أفهم كلامك، وأرد عليك بصوت "
                "ووش بيتحرك مع الكلام.",
                "neutral",
            )
        if intent == "capabilities":
            return (
                "أقدر أسمعك وأرد عليك بالصوت، وأقولك الساعة والتاريخ، وأحسب أي عملية "
                "حسابية، وأرد بالعربي أو الإنجليزي. لو وصّلت مفتاح API هقدر أتكلم في أي "
                "موضوع.",
                "neutral",
            )
        if intent == "time":
            now = self._clock()
            hour = now.hour % 12 or 12
            period = "الصبح" if 4 <= now.hour < 12 else ("بعد الضهر" if 12 <= now.hour < 17 else "بالليل")
            return f"الساعة دلوقتي {hour}:{now.minute:02d} {period}.", "neutral"
        if intent == "date":
            now = self._clock()
            return (
                f"النهاردة {_AR_WEEKDAYS[now.weekday()]} {now.day} {_AR_MONTHS[now.month - 1]} {now.year}.",
                "neutral",
            )
        if intent == "math":
            value = self._arithmetic(raw)
            if value is None:
                return "عايز أحسب إيه بالظبط؟ قوللي الأرقام والعملية.", "thinking"
            return f"الناتج {format_number(value)}.", "happy"
        if intent == "thanks":
            return rng.choice(["العفو، تحت أمرك.", "ولا يهمك، أنا هنا لو احتجت حاجة."]), "happy"
        if intent == "goodbye":
            return "مع السلامة، لو احتجتني أنا هنا.", "sad"
        if intent == "joke":
            return rng.choice([
                "مرة واحد ركب تاكسي، قاله خُدني لأقرب بنك. التاكسي ودّاه بنك الدم.",
                "واحد صاحبه قاله إنت بتحلم بالفلوس؟ قاله لأ، أنا بحلم إني لاقيها.",
            ]), "happy"
        if intent == "weather":
            return (
                "أنا شغال محليًا من غير إنترنت، فمش هقدر أقولك حالة الجو. "
                "لو وصّلت مفتاح API أقدر أجيبه.",
                "thinking",
            )
        if intent == "repeat":
            return "أكيد، قول تاني وأنا سامعك.", "neutral"
        if intent == "name_known":
            return f"اسمك {self.user_name}، صح؟", "happy"
        if intent == "english":
            return "Sure. I can answer in English as well - ask me anything.", "happy"
        if english:
            return (
                "I heard you, but the offline backend only handles a few intents. "
                "Connect an API key and I can talk about anything.",
                "thinking",
            )
        return rng.choice([
            "مش متأكد إني فهمت قصدك. تقدر تقولها بطريقة تانية؟",
            "معلش، مسمعتش قصدك صح. جرّب تقوللي تاني.",
        ]), "thinking"

    # -- helpers ---------------------------------------------------------
    def _clock(self) -> datetime:
        return self._now or datetime.now()

    def _remember_name(self, raw: str) -> None:
        match = re.search(r"(?:اسمي|انا اسمي|أنا)\s+([\u0600-\u06FF]{2,15})", raw)
        if match:
            candidate = normalize_arabic(match.group(1)).strip().strip("؟!،.؛: ")
            if candidate and candidate not in _NOT_A_NAME:
                self.user_name = candidate

    def _intent(self, norm: str, raw: str = "") -> str:
        if re.search(r"\b(hi|hello|hey)\b", norm) or any(
            w in norm for w in ("ازيك", "إزيك", "اهلا", "أهلا", "هاي", "صباح الخير", "مساء الخير", "السلام عليكم")
        ):
            return "greeting"
        if any(w in norm for w in ("الجو", "الطقس", "weather")):
            return "weather"
        if any(w in norm for w in ("عامل ايه", "اخبارك", "إيه الأخبار", "how are you")):
            return "how_are_you"
        if any(w in norm for w in ("مين انت", "اسمك ايه", "اسمك إيه", "who are you", "انت مين")):
            return "who_are_you"
        if any(w in norm for w in ("بتعمل ايه", "تقدر تعمل", "تقدر تعمل ايه", "ممكن تعمل ايه", "what can you do", "امكانياتك")):
            return "capabilities"
        if any(w in norm for w in ("الساعه", "الوقت", "كام الساعة", "what time")):
            return "time"
        if any(w in norm for w in ("التاريخ", "النهارده كام", "تاريخ النهاردة", "what date", "today")):
            return "date"
        if _has_digits(norm) and self._arithmetic(raw or norm) is not None:
            return "math"
        if any(w in norm for w in ("احسب", "كام يساوي", "الناتج")):
            return "math"
        if any(w in norm for w in ("شكرا", "متشكر", "تسلم", "thanks", "thank you")):
            return "thanks"
        if any(w in norm for w in ("سلام", "باي", "مع السلامة", "goodbye", "bye")):
            return "goodbye"
        if any(w in norm for w in ("نكته", "نكتة", "ضحكني", "joke")):
            return "joke"
        if any(w in norm for w in ("اسمي", "انا اسمي")):
            return "name_known" if self.user_name else "capabilities"
        if any(w in norm for w in ("قول تاني", "اعد", "repeat", "تاني")):
            return "repeat"
        if any(w in norm for w in ("اتكلم انجليزي", "بالانجليزي", "english")):
            return "english"
        if re.fullmatch(r"اسمى|اسمي", norm):
            return "capabilities"
        return "unknown"

    def _arithmetic(self, text: str) -> Optional[float]:
        # Keep the operator symbols: the aggressive normaliser used for intent
        # matching strips '+', '*', '/' because they are not word characters.
        expression = to_ascii_digits(normalize_arabic(text or "").lower())
        for word, symbol in _MATH_WORDS_NORM:
            expression = expression.replace(word, symbol)
        expression = to_ascii_digits(expression)
        match = re.search(r"[-+]?\d[\d\s.+\-*/%()]*", expression)
        if not match:
            return None
        candidate = match.group(0).replace(" ", "")
        candidate = candidate.rstrip("+*/%-")
        if not any(op in candidate for op in "+-*/%"):
            return None
        return safe_arithmetic(candidate)


def _has_digits(text: str) -> bool:
    return bool(re.search(r"\d", to_ascii_digits(text)))


def _looks_english(norm: str) -> bool:
    letters = [c for c in norm if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if "a" <= c <= "z")
    return latin / len(letters) > 0.6


def _token_chunks(text: str, size: int = 2) -> Iterator[str]:
    """Split a finished reply into small deltas, the way an API streams."""
    words = text.split(" ")
    for index in range(0, len(words), size):
        piece = " ".join(words[index : index + size])
        yield piece if index == 0 else " " + piece


def build_llm(config: LLMConfig, api_key: Optional[str] = None) -> LLMBackend:
    backend = (config.backend or "offline").lower()
    if backend == "openai":
        return OpenAICompatLLM(config, api_key=api_key)
    if backend == "offline":
        return OfflineLLM(config)
    raise LLMError(f"unknown llm backend {backend!r} (use 'offline' or 'openai')")
