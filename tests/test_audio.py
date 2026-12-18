import numpy as np
import pytest

from voice_assistant.audio import (
    envelope_db,
    float_to_pcm16,
    frame_signal,
    normalize_peak,
    pcm16_to_float,
    read_audio,
    resample_linear,
    rms_db,
    speech_bounds,
    trim_silence,
    write_wav,
)


def test_rms_db_of_silence_is_very_low():
    assert rms_db(np.zeros(1000, dtype=np.float32)) < -100


def test_rms_db_of_full_scale_sine_is_about_minus_three():
    t = np.arange(16000) / 16000.0
    x = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    assert -3.5 < rms_db(x) < -2.5


def test_resample_changes_length_not_duration():
    x = np.zeros(48000, dtype=np.float32)
    y = resample_linear(x, 48000, 16000)
    assert y.size == 16000
    assert resample_linear(x, 48000, 48000) is x or resample_linear(x, 48000, 48000).size == x.size


def test_pcm16_roundtrip_is_close():
    x = np.array([0.0, 0.5, -0.5, 0.99], dtype=np.float32)
    back = pcm16_to_float(float_to_pcm16(x))
    assert np.allclose(x, back, atol=1e-3)


def test_frame_signal_shapes():
    x = np.zeros(1000, dtype=np.float32)
    frames = frame_signal(x, 100, 50)
    assert frames.shape[1] == 100
    assert frames.shape[0] == 19


def test_frame_signal_pads_short_input():
    frames = frame_signal(np.ones(10, dtype=np.float32), 100, 50)
    assert frames.shape == (1, 100)


def test_normalize_peak_sets_maximum():
    x = np.array([0.0, 0.1, -0.2], dtype=np.float32)
    assert abs(normalize_peak(x, 0.9).max()) <= 0.9 + 1e-6
    assert np.allclose(normalize_peak(np.zeros(4, dtype=np.float32)), 0)


def test_write_and_read_wav_roundtrip(tmp_path):
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    path = tmp_path / "a.wav"
    write_wav(path, x, sr)
    back, sr2 = read_audio(path)
    assert sr2 == sr
    assert back.size == x.size
    assert np.allclose(back, x, atol=1e-3)


def test_envelope_db_marks_loud_and_quiet():
    quiet = np.zeros(16000, dtype=np.float32)
    loud = np.full(16000, 0.3, dtype=np.float32)
    db_quiet, hop = envelope_db(quiet, 16000)
    db_loud, _ = envelope_db(loud, 16000)
    assert db_loud.max() > db_quiet.max() + 40
    assert 0.005 < hop < 0.02


def test_trim_silence_keeps_the_burst():
    x = np.concatenate([np.zeros(8000, dtype=np.float32), np.full(4000, 0.4, dtype=np.float32), np.zeros(8000, dtype=np.float32)])
    trimmed = trim_silence(x, 16000)
    assert 3000 < trimmed.size < 7200


def test_speech_bounds_finds_the_burst():
    x = np.concatenate([np.zeros(8000, dtype=np.float32), np.full(8000, 0.3, dtype=np.float32), np.zeros(8000, dtype=np.float32)])
    start, end = speech_bounds(x, 16000)
    assert 7000 < start < 9000
    assert 15000 < end < 17000
