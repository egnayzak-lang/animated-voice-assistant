"""Speech recognition with faster-whisper.

The model is loaded lazily and can be warmed up before the first turn so the
first user does not pay the load cost. Everything is CPU int8 by default: it is
what runs on a laptop without a GPU and it keeps the model small enough to
download in a few seconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import numpy as np

from .audio import resample_linear
from .config import STTConfig


@dataclass
class Transcript:
    text: str
    language: str = ""
    language_probability: float = 0.0
    duration_s: float = 0.0
    latency_ms: float = 0.0
    segments: List[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class SpeechToText(Protocol):
    name: str

    def transcribe(self, pcm: np.ndarray, sample_rate: int, language: Optional[str] = None) -> Transcript:
        ...


class FasterWhisperSTT:
    """Lazy-loading wrapper around faster_whisper.WhisperModel."""

    def __init__(self, config: Optional[STTConfig] = None):
        self.config = config or STTConfig()
        self.name = f"faster-whisper-{self.config.model_size}"
        self._model = None
        self.load_ms = 0.0

    # -- lifecycle -------------------------------------------------------
    def load(self) -> float:
        if self._model is not None:
            return self.load_ms
        from faster_whisper import WhisperModel

        started = time.perf_counter()
        self._model = WhisperModel(
            self.config.model_size,
            device=self.config.device,
            compute_type=self.config.compute_type,
            cpu_threads=max(1, self.config.cpu_threads),
            download_root=self.config.download_root,
        )
        self.load_ms = (time.perf_counter() - started) * 1000.0
        return self.load_ms

    def warmup(self) -> float:
        """Run one short silent transcription so the first real turn is warm."""
        self.load()
        silence = np.zeros(int(16000 * 0.4), dtype=np.float32)
        started = time.perf_counter()
        self.transcribe(silence, 16000)
        return (time.perf_counter() - started) * 1000.0

    # -- recognition -----------------------------------------------------
    def transcribe(self, pcm: np.ndarray, sample_rate: int, language: Optional[str] = None) -> Transcript:
        self.load()
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        duration = pcm.size / float(sample_rate) if sample_rate else 0.0
        if sample_rate != 16000:
            pcm = resample_linear(pcm, sample_rate, 16000)
        lang = language if language is not None else (self.config.language or None)
        started = time.perf_counter()
        segments, info = self._model.transcribe(
            pcm,
            language=lang or None,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
            condition_on_previous_text=False,
            initial_prompt=self.config.initial_prompt or None,
        )
        collected = []
        texts = []
        for segment in segments:
            texts.append(segment.text)
            collected.append(
                {
                    "start": round(float(segment.start), 3),
                    "end": round(float(segment.end), 3),
                    "text": segment.text.strip(),
                    "avg_logprob": round(float(getattr(segment, "avg_logprob", 0.0)), 4),
                    "no_speech_prob": round(float(getattr(segment, "no_speech_prob", 0.0)), 4),
                }
            )
        latency = (time.perf_counter() - started) * 1000.0
        return Transcript(
            text=" ".join(t.strip() for t in texts).strip(),
            language=getattr(info, "language", lang or "") or "",
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            duration_s=duration,
            latency_ms=latency,
            segments=collected,
        )


class ScriptedSTT:
    """Returns preset transcripts in order; used by tests and the demo."""

    name = "scripted"

    def __init__(self, texts: List[str], language: str = "ar"):
        self._texts = list(texts)
        self._index = 0
        self.language = language

    def transcribe(self, pcm: np.ndarray, sample_rate: int, language: Optional[str] = None) -> Transcript:
        text = self._texts[min(self._index, len(self._texts) - 1)] if self._texts else ""
        self._index += 1
        return Transcript(
            text=text,
            language=self.language,
            language_probability=0.99,
            duration_s=len(pcm) / float(sample_rate) if sample_rate else 0.0,
            latency_ms=1.0,
        )
