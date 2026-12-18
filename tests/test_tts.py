import numpy as np

from voice_assistant.config import TTSConfig
from voice_assistant.tts import NullTTS, build_tts, split_clauses


def test_split_clauses_keeps_a_short_reply_together():
    assert split_clauses("أهلاً بيك.", 120) == ["أهلاً بيك."]


def test_split_clauses_splits_on_sentence_end():
    clauses = split_clauses("جملة أولى طويلة شوية هنا. جملة تانية برضه طويلة شوية هنا!", 30)
    assert len(clauses) == 2


def test_split_clauses_respects_max_chars():
    text = "كلمة " * 60
    clauses = split_clauses(text, max_chars=60)
    assert all(len(c) <= 90 for c in clauses)
    assert len(clauses) > 1


def test_split_clauses_handles_empty():
    assert split_clauses("", 100) == []
    assert split_clauses("   ", 100) == []


def test_split_clauses_keeps_question_mark():
    clauses = split_clauses("إزيك النهاردة؟ أنا تمام.", 16)
    assert clauses[0].endswith("؟")


def test_null_tts_produces_speech_shaped_audio():
    chunk = NullTTS(TTSConfig()).synthesize("كلمتين تلاتة", language="ar")
    assert chunk.sample_rate == 24000
    assert 0.5 < chunk.duration_s < 2.0
    assert chunk.pcm.dtype == np.float32
    assert chunk.ttfb_ms >= 0


def test_null_tts_duration_grows_with_text():
    short = NullTTS().synthesize("كلمة")
    long = NullTTS().synthesize("كلمة " * 10)
    assert long.duration_s > short.duration_s


def test_build_tts_selects_backend():
    assert isinstance(build_tts(TTSConfig(backend="null")), NullTTS)
    try:
        build_tts(TTSConfig(backend="nope"))
    except Exception as exc:
        assert "unknown tts backend" in str(exc)
    else:
        raise AssertionError("expected an error")
