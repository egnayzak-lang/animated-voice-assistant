"""One turn, end to end: speech in, spoken reply out, every stage timed.

The pipeline is built around the latency, not around the text. The reply is
streamed by the LLM, split into clauses at sentence boundaries, and handed to a
speech-synthesis worker thread through a queue. The first clause is synthesised
while the rest of the reply is still being generated, and later clauses are
synthesised while the first one is already playing - so "time to first audio"
does not include the whole reply.
"""

from __future__ import annotations

import base64
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import AppConfig
from .emotion import EmotionTagStripper, infer_emotion, normalize_emotion
from .llm import LLMBackend, Message, build_llm
from .metrics import LatencyRecorder
from .stt import FasterWhisperSTT, SpeechToText
from .tts import Synthesizer, build_tts, split_clauses

EventSink = Optional[Callable[[dict], None]]


@dataclass
class Clause:
    index: int
    text: str
    mp3: bytes
    pcm: np.ndarray
    sample_rate: int
    ttfb_ms: float
    synth_ms: float
    words: List[dict] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.pcm.size / float(self.sample_rate) if self.sample_rate else 0.0


@dataclass
class TurnResult:
    user_text: str
    reply_text: str
    emotion: str
    clauses: List[Clause]
    timings: Dict[str, float]
    language: str = "ar"

    @property
    def audio_duration_s(self) -> float:
        return sum(c.duration_s for c in self.clauses)

    def as_dict(self) -> Dict[str, object]:
        return {
            "user_text": self.user_text,
            "reply_text": self.reply_text,
            "emotion": self.emotion,
            "timings": {k: round(v, 1) for k, v in self.timings.items()},
            "clauses": [
                {
                    "index": c.index,
                    "text": c.text,
                    "duration_s": round(c.duration_s, 2),
                    "ttfb_ms": round(c.ttfb_ms, 1),
                    "synth_ms": round(c.synth_ms, 1),
                }
                for c in self.clauses
            ],
        }


class SentenceChunker:
    """Turns a delta stream into clauses that are worth synthesising.

    A clause closes at sentence punctuation once it is long enough to be worth a
    synthesis call, so a short reply is one chunk (one audio start) and a long
    one starts speaking before it has finished generating.
    """

    END = ".!?؟؛\n"

    def __init__(self, max_chars: int = 120, min_chars: int = 24):
        self.max_chars = max_chars
        self.min_chars = min_chars
        self._buffer = ""

    def feed(self, delta: str) -> List[str]:
        self._buffer += delta or ""
        out: List[str] = []
        while True:
            clause = self._take()
            if clause is None:
                break
            out.append(clause)
        return out

    def flush(self) -> List[str]:
        remainder = self._buffer.strip()
        self._buffer = ""
        if not remainder:
            return []
        return split_clauses(remainder, max_chars=self.max_chars)

    def _take(self) -> Optional[str]:
        text = self._buffer
        for index, char in enumerate(text):
            if char in self.END:
                candidate = text[: index + 1].strip()
                if len(candidate) >= self.min_chars or index + 1 == len(text):
                    self._buffer = text[index + 1 :]
                    return candidate
        if len(text) >= self.max_chars:
            cut = text.rfind(" ", 0, self.max_chars)
            cut = cut if cut > 0 else self.max_chars
            clause = text[:cut].strip()
            self._buffer = text[cut:]
            if clause:
                return clause
        return None


class AssistantPipeline:
    def __init__(
        self,
        config: AppConfig,
        stt: Optional[SpeechToText] = None,
        llm: Optional[LLMBackend] = None,
        tts: Optional[Synthesizer] = None,
        recorder: Optional[LatencyRecorder] = None,
    ):
        self.config = config
        self.stt = stt or FasterWhisperSTT(config.stt)
        self.llm = llm or build_llm(config.llm, api_key=config.api_key)
        self.tts = tts or build_tts(config.tts)
        self.recorder = recorder or LatencyRecorder()
        self.history: List[Message] = []
        self.turn_count = 0

    # -- lifecycle -------------------------------------------------------
    def warmup(self) -> Dict[str, float]:
        timings: Dict[str, float] = {}
        started = time.perf_counter()
        if hasattr(self.stt, "warmup"):
            try:
                self.stt.warmup()
            except Exception:
                pass
        timings["stt_warmup"] = (time.perf_counter() - started) * 1000.0
        if hasattr(self.stt, "load_ms"):
            timings["stt_load"] = float(getattr(self.stt, "load_ms", 0.0))
        return timings

    def reset(self) -> None:
        self.history = []
        self.turn_count = 0

    # -- turns -----------------------------------------------------------
    def run_audio_turn(
        self,
        pcm: np.ndarray,
        sample_rate: int,
        emit: EventSink = None,
        language: Optional[str] = None,
    ) -> TurnResult:
        started = time.perf_counter()
        transcript = self.stt.transcribe(pcm, sample_rate, language=language)
        stt_ms = (time.perf_counter() - started) * 1000.0
        self.recorder.add("stt", stt_ms)
        if emit:
            emit(
                {
                    "type": "transcript",
                    "text": transcript.text,
                    "language": transcript.language,
                    "ms": round(stt_ms, 1),
                    "speech_s": round(transcript.duration_s, 2),
                }
            )
        if transcript.is_empty:
            timings = {"stt": stt_ms, "e2e_first_audio": 0.0, "e2e_total": (time.perf_counter() - started) * 1000.0}
            self.recorder.record_turn(timings)
            return TurnResult("", "", "neutral", [], timings, transcript.language or "ar")
        result = self._generate(transcript.text, started, emit, language=transcript.language or "ar")
        result.timings["stt"] = stt_ms
        return result

    def run_text_turn(self, text: str, emit: EventSink = None, language: str = "ar") -> TurnResult:
        started = time.perf_counter()
        self.recorder.add("stt", 0.0)
        if emit:
            emit({"type": "transcript", "text": text, "language": language, "ms": 0.0, "speech_s": 0.0})
        return self._generate(text, started, emit, language=language)

    # -- internals -------------------------------------------------------
    def _generate(self, user_text: str, turn_start: float, emit: EventSink, language: str) -> TurnResult:
        messages = self._messages(user_text)
        stripper = EmotionTagStripper()
        chunker = SentenceChunker(max_chars=self.config.tts.max_clause_chars)

        clauses: List[Clause] = []
        reply_parts: List[str] = []
        first_audio_ms = [0.0]
        tts_errors: List[str] = []
        queue_in: "queue.Queue" = queue.Queue()
        stop = object()

        def worker() -> None:
            while True:
                item = queue_in.get()
                if item is stop:
                    return
                index, clause_text = item
                try:
                    chunk = self.tts.synthesize(clause_text, language=language, index=index)
                except Exception as exc:  # no audio for this clause, keep the turn alive
                    tts_errors.append(str(exc))
                    if emit:
                        emit({"type": "error", "stage": "tts", "message": str(exc)})
                    continue
                clause = Clause(
                    index=chunk.index,
                    text=clause_text,
                    mp3=chunk.mp3,
                    pcm=chunk.pcm,
                    sample_rate=chunk.sample_rate,
                    ttfb_ms=chunk.ttfb_ms,
                    synth_ms=chunk.synth_ms,
                    words=chunk.words,
                )
                clauses.append(clause)
                self.recorder.add("tts_synth", chunk.synth_ms)
                self.recorder.add("tts_ttfb", chunk.ttfb_ms)
                if len(clauses) == 1:
                    first_audio_ms[0] = (time.perf_counter() - turn_start) * 1000.0
                if emit:
                    emit(
                        {
                            "type": "audio",
                            "chunk_id": clause.index,
                            "text": clause.text,
                            "mp3_b64": _b64(clause.mp3),
                            "duration_ms": round(clause.duration_s * 1000.0, 1),
                            "ttfb_ms": round(clause.ttfb_ms, 1),
                        }
                    )

        worker_thread = threading.Thread(target=worker, name="tts-worker", daemon=True)
        worker_thread.start()

        llm_started = time.perf_counter()
        first_token_ms = 0.0
        submitted = 0
        failed = False
        try:
            for delta in self.llm.stream(messages):
                if first_token_ms == 0.0:
                    first_token_ms = (time.perf_counter() - llm_started) * 1000.0
                    self.recorder.add("llm_first_token", first_token_ms)
                visible = stripper.feed(delta)
                if visible:
                    reply_parts.append(visible)
                    if emit:
                        emit({"type": "reply_delta", "text": visible})
                    for clause_text in chunker.feed(visible):
                        queue_in.put((submitted, clause_text))
                        submitted += 1
        except Exception as exc:  # a failed backend must not kill the assistant
            failed = True
            if emit:
                emit({"type": "error", "stage": "llm", "message": str(exc)})
            reply_parts = ["معلش، حصلت مشكلة في توليد الرد. جرّب تاني."]
            stripper = EmotionTagStripper()
            chunker = SentenceChunker(max_chars=self.config.tts.max_clause_chars)

        tail = stripper.flush()
        if tail:
            reply_parts.append(tail)
            if emit:
                emit({"type": "reply_delta", "text": tail})
        for clause_text in chunker.feed(tail) + chunker.flush():
            queue_in.put((submitted, clause_text))
            submitted += 1

        llm_stream_ms = (time.perf_counter() - llm_started) * 1000.0
        self.recorder.add("llm_total", llm_stream_ms)

        reply_text = "".join(reply_parts).strip()
        emotion = normalize_emotion(stripper.emotion or infer_emotion(reply_text))
        if emit:
            emit({"type": "reply", "text": reply_text, "emotion": emotion, "failed": failed})

        queue_in.put(stop)
        worker_thread.join(timeout=max(5.0, self.config.tts.timeout_s))

        timings = {
            "llm_first_token": first_token_ms,
            "llm_stream": llm_stream_ms,
            "e2e_first_audio": first_audio_ms[0] or (time.perf_counter() - turn_start) * 1000.0,
            "e2e_total": (time.perf_counter() - turn_start) * 1000.0,
            "audio_duration": sum(c.duration_s for c in clauses) * 1000.0,
            "clauses": float(len(clauses)),
        }
        self.recorder.add("e2e_first_audio", timings["e2e_first_audio"])
        self.recorder.add("e2e_total", timings["e2e_total"])
        self.recorder.record_turn(timings)

        self._remember(user_text, reply_text)
        self.turn_count += 1
        if emit:
            emit({"type": "timings", "timings": {k: round(v, 1) for k, v in timings.items()}})
        return TurnResult(user_text, reply_text, emotion, clauses, timings, language)

    def _messages(self, user_text: str) -> List[Message]:
        messages = [Message("system", self.config.llm.system_prompt)]
        keep = max(0, self.config.llm.history_turns) * 2
        if keep:
            messages.extend(self.history[-keep:])
        messages.append(Message("user", user_text))
        return messages

    def _remember(self, user_text: str, reply_text: str) -> None:
        self.history.append(Message("user", user_text))
        self.history.append(Message("assistant", reply_text))
        keep = max(0, self.config.llm.history_turns) * 2
        if keep and len(self.history) > keep:
            self.history = self.history[-keep:]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
