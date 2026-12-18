"""Speech synthesis with edge-tts (Microsoft neural voices).

Why edge-tts: it is the only free option that speaks Egyptian Arabic with a
natural voice (`ar-EG-SalmaNeural` / `ar-EG-ShakirNeural`), it needs no key, and
it streams MP3 chunks so the first audio is ready long before the sentence is
finished. The trade-off is that it needs a network connection; `NullTTS` is the
offline stand-in used by the tests.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import numpy as np

from .audio import decode_audio_bytes
from .config import TTSConfig


class TTSError(RuntimeError):
    pass


@dataclass
class SpeechChunk:
    index: int
    text: str
    mp3: bytes
    pcm: np.ndarray
    sample_rate: int
    ttfb_ms: float
    synth_ms: float
    voice: str = ""
    words: List[dict] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.pcm.size / float(self.sample_rate) if self.sample_rate else 0.0


class Synthesizer(Protocol):
    name: str

    def synthesize(self, text: str, language: str = "ar", index: int = 0) -> SpeechChunk:
        ...


class EdgeTTS:
    name = "edge-tts"

    def __init__(self, config: Optional[TTSConfig] = None):
        self.config = config or TTSConfig()

    def voice_for(self, language: str) -> str:
        return self.config.voice_ar if (language or "ar").lower().startswith("ar") else self.config.voice_en

    def synthesize(self, text: str, language: str = "ar", index: int = 0) -> SpeechChunk:
        text = (text or "").strip()
        if not text:
            return SpeechChunk(index, "", b"", np.zeros(0, dtype=np.float32), 24000, 0.0, 0.0)
        voice = self.voice_for(language)
        started = time.perf_counter()
        last_error: Optional[Exception] = None
        mp3, words, ttfb = b"", [], 0.0
        for attempt in range(3):
            try:
                mp3, words, ttfb = asyncio.run(self._collect(text, voice))
                break
            except TTSError as exc:
                # The service occasionally closes the socket before audio;
                # a retry usually works and is cheaper than failing the turn.
                last_error = exc
                time.sleep(0.2 * (attempt + 1))
        if not mp3 and last_error is not None:
            raise last_error
        synth_ms = (time.perf_counter() - started) * 1000.0
        pcm, sr = decode_audio_bytes(mp3, "mp3")
        return SpeechChunk(
            index=index,
            text=text,
            mp3=mp3,
            pcm=pcm,
            sample_rate=sr,
            ttfb_ms=ttfb,
            synth_ms=synth_ms,
            voice=voice,
            words=words,
        )

    async def _collect(self, text: str, voice: str):
        import edge_tts

        communicate = edge_tts.Communicate(
            text, voice, rate=self.config.rate, volume=self.config.volume, pitch=self.config.pitch
        )
        started = time.perf_counter()
        first_at = None
        audio = bytearray()
        words: List[dict] = []
        try:
            async for chunk in communicate.stream():
                kind = chunk.get("type")
                if kind == "audio" and chunk.get("data"):
                    if first_at is None:
                        first_at = time.perf_counter()
                    audio.extend(chunk["data"])
                elif kind == "WordBoundary":
                    words.append(
                        {
                            "text": chunk.get("text", ""),
                            "start": round(float(chunk.get("offset", 0)) / 1e7, 3),
                            "duration": round(float(chunk.get("duration", 0)) / 1e7, 3),
                        }
                    )
        except Exception as exc:  # network, auth, throttling
            raise TTSError(f"edge-tts failed for voice {voice}: {exc}") from exc
        if not audio:
            raise TTSError(f"edge-tts returned no audio for voice {voice}")
        ttfb = (first_at - started) * 1000.0 if first_at else 0.0
        return bytes(audio), words, ttfb


class NullTTS:
    """Silent stand-in: keeps the pipeline shape, needs no network.

    Duration is estimated from the text length so the face and the timing code
    still have something speech-shaped to work with.
    """

    name = "null"

    def __init__(self, config: Optional[TTSConfig] = None, sample_rate: int = 24000):
        self.config = config or TTSConfig()
        self.sample_rate = sample_rate

    def synthesize(self, text: str, language: str = "ar", index: int = 0) -> SpeechChunk:
        started = time.perf_counter()
        words = max(1, len((text or "").split()))
        duration = max(0.4, 0.33 * words)
        n = int(duration * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        # A quiet amplitude-modulated tone: silent to a listener, but it gives
        # the lip sync real structure to follow in tests.
        envelope = 0.5 * (1 - np.cos(2 * np.pi * 3.0 * t))
        pcm = (0.02 * envelope * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
        elapsed = (time.perf_counter() - started) * 1000.0
        return SpeechChunk(index, text, b"", pcm, self.sample_rate, elapsed, elapsed, "null")


def split_clauses(text: str, max_chars: int = 120) -> List[str]:
    """Split a reply into speakable clauses at sentence punctuation.

    Short replies stay one chunk (one synthesis call, one audio start). Long
    ones are spoken as they are produced, which is what keeps the first audio
    early.
    """
    text = (text or "").strip()
    if not text:
        return []
    pieces: List[str] = []
    current = ""
    for char in text:
        current += char
        if char in ".!?؟؛،:,\n":
            if len(current.strip()) > 0:
                pieces.append(current.strip())
                current = ""
    if current.strip():
        pieces.append(current.strip())
    merged: List[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    final: List[str] = []
    for piece in merged:
        while len(piece) > max_chars * 1.5:
            cut = piece.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            final.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            final.append(piece)
    return final


def build_tts(config: TTSConfig) -> Synthesizer:
    backend = (config.backend or "edge").lower()
    if backend == "edge":
        return EdgeTTS(config)
    if backend == "null":
        return NullTTS(config)
    raise TTSError(f"unknown tts backend {backend!r} (use 'edge' or 'null')")
