"""The animation timeline: one face state per instant.

The animator owns everything that moves without being told: blinking (with a
jittered interval so it never looks mechanical), breathing, a slow head sway,
and the transition between emotions. When speech is scheduled it plays the
viseme track that was computed from the audio that is actually playing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .config import FaceConfig
from .face import FaceParams
from .lipsync import VisemeTrack

STATUS_IDLE = "idle"
STATUS_LISTENING = "listening"
STATUS_THINKING = "thinking"
STATUS_SPEAKING = "speaking"


@dataclass
class SpeechSegment:
    """A stretch of audio that starts at `start_s` on the animator's clock."""

    start_s: float
    track: VisemeTrack
    label: str = ""

    @property
    def end_s(self) -> float:
        return self.start_s + self.track.duration_s


class FaceAnimator:
    def __init__(self, config: Optional[FaceConfig] = None, seed: Optional[int] = None):
        self.config = config or FaceConfig()
        self.rng = random.Random(self.config.seed if seed is None else seed)
        self.status = STATUS_IDLE
        self.emotion = "neutral"
        self.segments: List[SpeechSegment] = []
        self._blinks: List[Tuple[float, float]] = []
        self._schedule_blinks(0.0, 120.0)
        self._emotion_started = 0.0
        self._prev_emotion = "neutral"

    # -- setup -----------------------------------------------------------
    def _schedule_blinks(self, start: float, end: float) -> None:
        t = start + self.rng.uniform(0.6, 2.4)
        while t < end:
            self._blinks.append((t, 0.13 + self.rng.uniform(-0.02, 0.03)))
            t += self.config.blink_interval_s + self.rng.uniform(-self.config.blink_jitter_s, self.config.blink_jitter_s)
            t = max(t, t - 0.5)

    def set_status(self, status: str) -> None:
        self.status = status

    def set_emotion(self, emotion: str, at: float = 0.0) -> None:
        if emotion != self.emotion:
            self._prev_emotion = self.emotion
            self.emotion = emotion
            self._emotion_started = at

    def schedule_speech(self, start_s: float, track: VisemeTrack, label: str = "") -> SpeechSegment:
        segment = SpeechSegment(start_s=start_s, track=track, label=label)
        self.segments.append(segment)
        self.segments.sort(key=lambda s: s.start_s)
        return segment

    def clear_speech(self, before: float = 0.0) -> None:
        self.segments = [s for s in self.segments if s.end_s > before]

    def active_segment(self, t: float) -> Optional[SpeechSegment]:
        for segment in self.segments:
            if segment.start_s <= t <= segment.end_s + 0.05:
                return segment
        return None

    # -- per-frame -------------------------------------------------------
    def blink_at(self, t: float) -> float:
        for start, duration in self._blinks:
            if start <= t <= start + duration:
                phase = (t - start) / duration
                return math.sin(math.pi * phase)
        return 0.0

    def state_at(self, t: float) -> FaceParams:
        params = FaceParams(status=self.status, emotion=self.emotion)

        # Breathing and sway, always on.
        breath = math.sin(2 * math.pi * t / 4.6)
        params.head_y = 0.35 * breath
        params.head_x = 0.55 * math.sin(2 * math.pi * t / 9.3 + 0.7)

        params.blink = self.blink_at(t)

        segment = self.active_segment(t)
        if segment is not None and self.status == STATUS_SPEAKING:
            viseme = segment.track.at(max(0.0, t - segment.start_s))
            params.mouth_open = viseme.openness
            params.mouth_wide = viseme.width
            params.mouth_round = viseme.roundness
            params.glow = min(1.0, 0.25 + viseme.openness)
            # A little head motion with the loudness, like real speech.
            params.head_y += 0.5 * viseme.openness * math.sin(2 * math.pi * t / 1.7)
        else:
            params.mouth_open = 0.0
            params.mouth_wide = 0.5
            params.mouth_round = 0.5
            params.glow = 0.0

        if self.status == STATUS_LISTENING:
            params.eye_open = 1.05
            params.brow_raise = 0.12
            params.gaze_y = -0.1
        elif self.status == STATUS_THINKING:
            params.eye_open = 0.92
            params.brow_raise = 0.2
            params.gaze_x = -0.45
            params.gaze_y = -0.6
        elif self.status == STATUS_SPEAKING:
            params.eye_open = 1.0
        else:
            params.eye_open = 1.0
            params.gaze_x = 0.25 * math.sin(2 * math.pi * t / 7.1)

        return params
