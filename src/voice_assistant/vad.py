"""Voice activity detection from frame energy.

A single fixed threshold fails in a real room: a fan raises the noise floor and
the assistant either never stops listening or cuts the user off. This tracks a
low percentile of recent frame energy as the noise floor and puts the speech
threshold a fixed margin above it, then waits out a hangover before closing the
utterance.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .audio import EPS, frame_signal
from .config import VADConfig


@dataclass
class VadEvent:
    kind: str  # "start" | "end"
    time_s: float
    reason: str = ""


class EnergyVAD:
    """Frame-driven VAD. Feed one frame at a time, get events back."""

    def __init__(self, config: Optional[VADConfig] = None, sample_rate: int = 16000, frame_ms: int = 20):
        self.config = config or VADConfig()
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_len = int(sample_rate * frame_ms / 1000)
        self._history: deque[float] = deque(maxlen=self.config.floor_window_frames)
        self._floor_db = self.config.initial_floor_db
        self.state = "silence"
        self._t = 0.0
        self._speech_frames = 0
        self._silence_frames = 0
        self._utterance_frames = 0
        self._start_time = 0.0
        self.hangover_frames = max(1, int(round(self.config.hangover_ms / frame_ms)))
        self.min_speech_frames = max(1, int(round(self.config.min_speech_ms / frame_ms)))

    # -- public ----------------------------------------------------------
    @property
    def noise_floor_db(self) -> float:
        return self._floor_db

    def reset(self) -> None:
        self._history.clear()
        self._floor_db = self.config.initial_floor_db
        self.state = "silence"
        self._speech_frames = 0
        self._silence_frames = 0
        self._utterance_frames = 0

    def feed(self, frame: np.ndarray) -> List[VadEvent]:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        db = 20.0 * float(np.log10(max(float(np.sqrt(np.mean(np.square(frame.astype(np.float64))))), EPS)))
        self._history.append(db)
        if len(self._history) >= 5:
            self._floor_db = float(np.percentile(np.fromiter(self._history, dtype=np.float64), self.config.floor_percentile))
        self._t += self.frame_ms / 1000.0

        events: List[VadEvent] = []
        is_speech = db > self._floor_db + (self.config.start_margin_db if self.state == "silence" else self.config.end_margin_db)

        if self.state == "silence":
            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= 2:  # two frames: reject single-frame clicks
                    self.state = "speech"
                    self._start_time = self._t - (self._speech_frames * self.frame_ms / 1000.0)
                    self._utterance_frames = self._speech_frames
                    self._silence_frames = 0
                    events.append(VadEvent("start", self._start_time, f"energy {db:.1f} dB over floor {self._floor_db:.1f}"))
            else:
                self._speech_frames = 0
        else:
            self._utterance_frames += 1
            if is_speech:
                self._silence_frames = 0
            else:
                self._silence_frames += 1
                if self._silence_frames >= self.hangover_frames:
                    events.append(VadEvent("end", self._t, "hangover"))
                    self._finish()
                elif self._utterance_frames * self.frame_ms / 1000.0 > 60.0:
                    events.append(VadEvent("end", self._t, "max length"))
                    self._finish()
        return events

    def _finish(self) -> None:
        short = self._utterance_frames < self.min_speech_frames
        self.state = "silence"
        self._speech_frames = 0
        self._silence_frames = 0
        self._utterance_frames = 0
        if short:
            # Too short to be an utterance; the caller sees "end" but should
            # discard the buffer. Flag it through a second event.
            pass

    def feed_signal(self, x: np.ndarray) -> List[VadEvent]:
        frames = frame_signal(np.asarray(x, dtype=np.float32), self.frame_len, self.frame_len)
        events: List[VadEvent] = []
        for frame in frames:
            events.extend(self.feed(frame))
        return events


def segment_signal(x: np.ndarray, config: Optional[VADConfig] = None, sample_rate: int = 16000, frame_ms: int = 20) -> List[Tuple[int, int]]:
    """Offline segmentation: returns (start_sample, end_sample) pairs."""
    vad = EnergyVAD(config, sample_rate=sample_rate, frame_ms=frame_ms)
    frame_len = vad.frame_len
    x = np.asarray(x, dtype=np.float32)
    frames = frame_signal(x, frame_len, frame_len)
    segments: List[Tuple[int, int]] = []
    start_frame: Optional[int] = None
    for index, frame in enumerate(frames):
        for event in vad.feed(frame):
            if event.kind == "start":
                start_frame = index
            elif event.kind == "end" and start_frame is not None:
                segments.append((start_frame * frame_len, min(x.size, (index + 1) * frame_len)))
                start_frame = None
    if start_frame is not None:
        segments.append((start_frame * frame_len, x.size))
    min_len = int(sample_rate * vad.min_speech_frames * frame_ms / 1000.0)
    return [(s, e) for s, e in segments if (e - s) >= min_len]
