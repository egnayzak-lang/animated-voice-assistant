import numpy as np

from voice_assistant.lipsync import LipSync, VisemeTrack


def tone(freq: float, duration: float, sr: int = 24000, amplitude: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * duration)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_silence_keeps_the_mouth_shut():
    track = LipSync(fps=60).track(np.zeros(24000, dtype=np.float32), 24000)
    assert track
    assert max(f.openness for f in track) < 0.05


def test_speech_opens_the_mouth():
    track = LipSync(fps=60).track(tone(300, 1.0), 24000)
    assert max(f.openness for f in track) > 0.6


def test_track_length_matches_duration():
    track = LipSync(fps=60).track(tone(300, 2.0), 24000)
    assert abs(len(track) - 120) <= 2


def test_low_tone_is_rounder_than_high_tone():
    low = LipSync(fps=60).track(tone(200, 0.6), 24000)
    high = LipSync(fps=60).track(tone(4000, 0.6), 24000)
    low_round = np.mean([f.roundness for f in low])
    high_round = np.mean([f.roundness for f in high])
    assert low_round > high_round


def test_envelope_follows_amplitude_changes():
    quiet = tone(220, 0.4, amplitude=0.02)
    loud = tone(220, 0.4, amplitude=0.6)
    track = LipSync(fps=60).track(np.concatenate([quiet, loud]), 24000)
    early = np.mean([f.openness for f in track[:20]])
    late = np.mean([f.openness for f in track[30:44]])
    assert late > early


def test_empty_audio_gives_empty_track():
    assert LipSync().track(np.zeros(0, dtype=np.float32), 24000) == []


def test_viseme_track_interpolates():
    track = LipSync(fps=60).track(tone(300, 1.0), 24000)
    wrapped = VisemeTrack(track)
    assert wrapped.duration_s > 0.9
    middle = wrapped.at(wrapped.duration_s / 2)
    assert 0.0 <= middle.openness <= 1.0
    assert wrapped.at(-1.0).openness >= 0.0
    assert wrapped.at(99.0).openness == 0.0
