"""Audio primitives: loading, resampling, framing, envelopes.

Everything inside the assistant is mono float32 in [-1, 1]. The browser sends
16-bit PCM; edge-tts returns MP3. Both are converted here so the rest of the
code never has to think about formats.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

EPS = 1e-10


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def rms_db(x: np.ndarray) -> float:
    return 20.0 * float(np.log10(max(rms(x), EPS)))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def normalize_peak(x: np.ndarray, target: float = 0.9) -> np.ndarray:
    p = peak(x)
    if p < EPS:
        return x.astype(np.float32)
    return (x * (target / p)).astype(np.float32)


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x.astype(np.float32, copy=False)


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Cheap linear resampling, good enough for 48k -> 16k speech."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or x.size == 0:
        return x
    duration = x.size / float(sr_in)
    n_out = max(1, int(round(duration * sr_out)))
    t_out = np.linspace(0.0, duration, n_out, endpoint=False, dtype=np.float64)
    t_in = np.arange(x.size, dtype=np.float64) / float(sr_in)
    return np.interp(t_out, t_in, x).astype(np.float32)


def frame_signal(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Split a signal into overlapping frames (n_frames, frame_len)."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: x.size] = x
        return padded[None, :]
    n = 1 + (x.size - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n)[:, None]
    return x[idx]


def pcm16_to_float(data: bytes | np.ndarray) -> np.ndarray:
    if isinstance(data, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(bytes(data), dtype="<i2")
    else:
        arr = np.asarray(data, dtype="<i2")
    return (arr.astype(np.float32) / 32768.0).copy()


def float_to_pcm16(x: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def read_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read any format soundfile understands (wav, flac, ogg, mp3)."""
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=False, dtype="float32")
    return to_mono(data), int(sr)


def decode_audio_bytes(data: bytes, format_hint: Optional[str] = None) -> Tuple[np.ndarray, int]:
    """Decode an in-memory audio file (MP3 from edge-tts, WAV from a test)."""
    import soundfile as sf

    buffer = io.BytesIO(data)
    if format_hint:
        buffer.name = f"audio.{format_hint}"
    samples, sr = sf.read(buffer, always_2d=False, dtype="float32")
    return to_mono(samples), int(sr)


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sr))
        handle.writeframes(pcm.tobytes())


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buffer = io.BytesIO()
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sr))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -45.0, pad_ms: int = 60) -> np.ndarray:
    """Drop leading/trailing silence, keeping a little padding."""
    if x.size == 0:
        return x
    frame = max(1, int(sr * 0.02))
    frames = frame_signal(x, frame, frame)
    dbs = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), EPS))
    voiced = np.where(dbs > threshold_db)[0]
    if voiced.size == 0:
        return x
    pad = int(sr * pad_ms / 1000)
    start = max(0, voiced[0] * frame - pad)
    end = min(x.size, (voiced[-1] + 1) * frame + pad)
    return x[start:end]


@dataclass
class Segment:
    """A detected speech region, in samples."""

    start: int
    end: int
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return (self.end - self.start) / float(self.sample_rate)

    def slice(self, x: np.ndarray) -> np.ndarray:
        return x[self.start : self.end]


def envelope_db(x: np.ndarray, sr: int, hop_ms: float = 10.0, window_ms: float = 25.0) -> Tuple[np.ndarray, float]:
    """Frame-wise loudness in dB, plus the hop in seconds."""
    hop = max(1, int(sr * hop_ms / 1000.0))
    win = max(hop, int(sr * window_ms / 1000.0))
    frames = frame_signal(x, win, hop)
    dbs = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)), EPS))
    return dbs.astype(np.float32), hop / float(sr)


def speech_bounds(x: np.ndarray, sr: int, threshold_db: float = -42.0) -> Tuple[int, int]:
    """First and last sample above a fixed threshold (used for sync checks)."""
    dbs, hop_s = envelope_db(x, sr)
    voiced = np.where(dbs > threshold_db)[0]
    if voiced.size == 0:
        return 0, 0
    hop = int(round(hop_s * sr))
    return int(voiced[0] * hop), int(min(x.size, (voiced[-1] + 1) * hop))
