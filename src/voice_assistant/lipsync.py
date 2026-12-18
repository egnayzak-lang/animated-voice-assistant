"""Audio-driven lip sync.

Two things are taken from the speech waveform itself, not from the text:

* how far the mouth is open - the loudness envelope, normalised per utterance
  and smoothed with a fast attack and a slower release, so the mouth closes on
  the gaps between words instead of hanging open;
* the shape of the mouth - the balance between low and high spectral energy.
  A low, dark vowel rounds the lips; a bright, hissy consonant spreads them.

It is not phoneme recognition: no viseme classifier is trained here. It is
cheap, it runs per frame, and it is what makes the face look like it is
speaking the audio that is actually playing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .audio import frame_signal


@dataclass
class VisemeFrame:
    t: float
    openness: float
    width: float
    roundness: float


class LipSync:
    def __init__(self, fps: int = 60, attack: float = 0.55, release: float = 0.22, floor_db: float = -52.0):
        self.fps = fps
        self.attack = attack
        self.release = release
        self.floor_db = floor_db

    def track(self, pcm: np.ndarray, sample_rate: int) -> List[VisemeFrame]:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if pcm.size == 0 or sample_rate <= 0:
            return []
        duration = pcm.size / float(sample_rate)
        n_frames = max(1, int(np.ceil(duration * self.fps)))

        win = max(64, int(sample_rate * 0.025))
        hop = max(1, int(sample_rate * 0.010))
        frames = frame_signal(pcm, win, hop)
        energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        db = 20.0 * np.log10(np.maximum(energy, 1e-9))
        peak_db = float(np.percentile(db, 97))
        if peak_db <= self.floor_db + 3.0:
            # Nothing in this clip rises above the noise floor: keep the mouth shut.
            return [VisemeFrame(i / float(self.fps), 0.0, 0.5, 0.5) for i in range(n_frames)]
        # Speech spans about 35 dB; anything quieter than peak-35 is a closed mouth.
        reference = max(self.floor_db, peak_db - 35.0)
        raw = np.clip((db - reference) / max(1e-6, peak_db - reference), 0.0, 1.0)

        # Attack/release smoothing at the frame rate of the analysis.
        smoothed = np.zeros_like(raw)
        level = 0.0
        for index, value in enumerate(raw):
            coefficient = self.attack if value > level else self.release
            level = level + coefficient * (value - level)
            smoothed[index] = level

        # Spectral tilt for mouth shape.
        window = np.hanning(win).astype(np.float32)
        spectra = np.abs(np.fft.rfft(frames * window, axis=1))
        freqs = np.fft.rfftfreq(win, d=1.0 / sample_rate)
        low_band = (freqs >= 100) & (freqs < 800)
        mid_band = (freqs >= 800) & (freqs < 2000)
        high_band = (freqs >= 2000) & (freqs < 6000)
        low = spectra[:, low_band].sum(axis=1)
        mid = spectra[:, mid_band].sum(axis=1)
        high = spectra[:, high_band].sum(axis=1)
        total = low + mid + high + 1e-9
        width = high / total
        roundness = low / total
        # Keep the absolute balance between bands: a dark vowel really is
        # rounder than a hiss, and rescaling each clip on its own would erase it.
        width = np.clip(width * 1.6, 0.0, 1.0)
        roundness = np.clip(roundness * 1.6, 0.0, 1.0)

        frame_times = np.arange(len(smoothed)) * (hop / float(sample_rate))
        out_times = np.arange(n_frames) / float(self.fps)
        openness = np.interp(out_times, frame_times, smoothed, left=0.0, right=0.0)
        width_i = np.interp(out_times, frame_times, width, left=0.0, right=0.0)
        round_i = np.interp(out_times, frame_times, roundness, left=0.0, right=0.0)
        return [
            VisemeFrame(float(out_times[i]), float(openness[i]), float(width_i[i]), float(round_i[i]))
            for i in range(n_frames)
        ]


def _rescale(values: np.ndarray, low: float, high: float) -> np.ndarray:
    lo = float(np.percentile(values, 5))
    hi = float(np.percentile(values, 95))
    if hi - lo < 1e-9:
        return np.full_like(values, 0.5, dtype=np.float64)
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return low + scaled * (high - low)


class VisemeTrack:
    """A time-indexed viseme track with interpolation, used by the animator."""

    def __init__(self, frames: List[VisemeFrame]):
        self.frames = frames
        self._times = np.array([f.t for f in frames], dtype=np.float64) if frames else np.zeros(0)
        self._open = np.array([f.openness for f in frames], dtype=np.float64) if frames else np.zeros(0)
        self._wide = np.array([f.width for f in frames], dtype=np.float64) if frames else np.zeros(0)
        self._round = np.array([f.roundness for f in frames], dtype=np.float64) if frames else np.zeros(0)

    @property
    def duration_s(self) -> float:
        return float(self._times[-1]) if self._times.size else 0.0

    def at(self, t: float) -> VisemeFrame:
        if not self.frames:
            return VisemeFrame(0.0, 0.0, 0.5, 0.5)
        if t <= self._times[0]:
            return VisemeFrame(0.0, float(self._open[0]), float(self._wide[0]), float(self._round[0]))
        if t >= self._times[-1]:
            return VisemeFrame(float(self._times[-1]), 0.0, float(self._wide[-1]), float(self._round[-1]))
        return VisemeFrame(
            t,
            float(np.interp(t, self._times, self._open)),
            float(np.interp(t, self._times, self._wide)),
            float(np.interp(t, self._times, self._round)),
        )
