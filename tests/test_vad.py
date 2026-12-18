import numpy as np

from voice_assistant.config import VADConfig
from voice_assistant.vad import EnergyVAD, segment_signal


def make_vad(**kwargs):
    config = VADConfig(**kwargs)
    return EnergyVAD(config, sample_rate=16000, frame_ms=20)


def frames_of(signal, frame_len=320):
    return [signal[i : i + frame_len] for i in range(0, len(signal), frame_len)]


def test_silence_never_triggers():
    vad = make_vad()
    silence = np.zeros(320 * 100, dtype=np.float32)
    events = []
    for frame in frames_of(silence):
        events.extend(vad.feed(frame))
    assert events == []
    assert vad.state == "silence"


def test_burst_triggers_start_and_end():
    vad = make_vad()
    silence = np.zeros(320 * 25, dtype=np.float32)
    burst = (0.2 * np.sin(2 * np.pi * 220 * np.arange(320 * 40) / 16000)).astype(np.float32)
    events = []
    for frame in frames_of(np.concatenate([silence, burst, silence])):
        events.extend(vad.feed(frame))
    kinds = [e.kind for e in events]
    assert kinds == ["start", "end"]
    assert events[0].time_s < events[1].time_s


def test_noise_floor_tracks_steady_noise():
    vad = make_vad()
    rng = np.random.default_rng(0)
    noise = (rng.normal(0, 0.01, 320 * 150)).astype(np.float32)
    for frame in frames_of(noise):
        vad.feed(frame)
    assert vad.state == "silence"
    assert -70 < vad.noise_floor_db < -20


def test_hangover_is_needed_to_close_an_utterance():
    vad = make_vad(hangover_ms=400)
    loud = np.full(320, 0.2, dtype=np.float32)
    silence = np.zeros(320, dtype=np.float32)
    for _ in range(6):
        vad.feed(loud)
    assert vad.state == "speech"
    ended = []
    for _ in range(30):
        ended.extend(vad.feed(silence))
    assert any(e.kind == "end" for e in ended)


def test_segment_signal_finds_two_utterances():
    sr = 16000
    quiet = np.zeros(sr // 2, dtype=np.float32)
    t = np.arange(sr // 2) / sr
    burst = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    signal = np.concatenate([quiet, burst, quiet, burst, quiet])
    segments = segment_signal(signal, VADConfig(), sample_rate=sr)
    assert len(segments) == 2
    for start, end in segments:
        assert end > start


def test_reset_clears_state():
    vad = make_vad()
    for _ in range(10):
        vad.feed(np.full(320, 0.3, dtype=np.float32))
    vad.reset()
    assert vad.state == "silence"
    assert vad.noise_floor_db == vad.config.initial_floor_db
