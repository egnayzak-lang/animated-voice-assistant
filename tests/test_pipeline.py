import numpy as np

from voice_assistant.config import AppConfig
from voice_assistant.llm import OfflineLLM
from voice_assistant.pipeline import AssistantPipeline, SentenceChunker
from voice_assistant.stt import ScriptedSTT
from voice_assistant.tts import NullTTS


def make_pipeline(texts=("السلام عليكم",), overrides=None) -> AssistantPipeline:
    merged = {"tts": {"backend": "null", "max_clause_chars": 120}}
    for section, values in (overrides or {}).items():
        merged.setdefault(section, {}).update(values)
    config = AppConfig.load(overrides=merged)
    return AssistantPipeline(
        config,
        stt=ScriptedSTT(list(texts)),
        llm=OfflineLLM(config.llm),
        tts=NullTTS(config.tts),
    )


def test_chunker_keeps_a_short_sentence_together():
    chunker = SentenceChunker(max_chars=120, min_chars=10)
    assert chunker.feed("أهلاً بيك.") == ["أهلاً بيك."]
    assert chunker.flush() == []


def test_chunker_waits_for_a_sentence_end():
    chunker = SentenceChunker(max_chars=120, min_chars=24)
    assert chunker.feed("كلام طويل من غير نقطة") == []
    out = chunker.feed(". وبعد كذا كلام تاني كتير أوي.")
    assert out
    assert out[0].endswith(".")


def test_chunker_flushes_the_remainder():
    chunker = SentenceChunker(max_chars=120, min_chars=100)
    chunker.feed("بقية الكلام")
    assert chunker.flush() == ["بقية الكلام"]


def test_text_turn_produces_a_reply_and_audio():
    pipeline = make_pipeline()
    result = pipeline.run_text_turn("السلام عليكم")
    assert result.reply_text
    assert result.emotion in {"happy", "neutral", "thinking", "surprised", "sad"}
    assert result.clauses
    assert result.clauses[0].duration_s > 0


def test_turn_records_every_stage():
    pipeline = make_pipeline()
    result = pipeline.run_text_turn("شكراً")
    for key in ("llm_first_token", "llm_stream", "e2e_first_audio", "e2e_total", "audio_duration"):
        assert key in result.timings
    assert result.timings["e2e_total"] >= result.timings["llm_stream"]


def test_audio_turn_uses_the_transcript():
    pipeline = make_pipeline(texts=["الساعة كام؟"])
    pcm = np.zeros(16000, dtype=np.float32)
    result = pipeline.run_audio_turn(pcm, 16000)
    assert "الساعة" in result.user_text
    assert "stt" in result.timings


def test_empty_transcript_produces_no_audio():
    pipeline = make_pipeline(texts=[""])
    result = pipeline.run_audio_turn(np.zeros(16000, dtype=np.float32), 16000)
    assert result.clauses == []
    assert result.reply_text == ""


def test_events_arrive_in_a_usable_order():
    pipeline = make_pipeline()
    events = []
    pipeline.run_text_turn("السلام عليكم", emit=events.append)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "transcript"
    assert "reply_delta" in kinds
    assert kinds.index("reply") < kinds.index("timings")
    assert "audio" in kinds


def test_history_is_kept_for_follow_ups():
    pipeline = make_pipeline()
    pipeline.run_text_turn("اسمي عمر")
    result = pipeline.run_text_turn("اسمي مين؟")
    assert "عمر" in result.reply_text


def test_history_is_bounded():
    pipeline = make_pipeline(overrides={"llm": {"history_turns": 1}})
    for _ in range(4):
        pipeline.run_text_turn("كلام")
    assert len(pipeline.history) <= 2


def test_llm_failure_still_answers():
    pipeline = make_pipeline()
    pipeline.llm = _BrokenLLM()
    events = []
    result = pipeline.run_text_turn("أي كلام", emit=events.append)
    assert result.reply_text
    assert any(e["type"] == "error" for e in events)


def test_tts_failure_keeps_the_text_reply():
    pipeline = make_pipeline()
    pipeline.tts = _BrokenTTS()
    result = pipeline.run_text_turn("السلام عليكم")
    assert result.reply_text
    assert result.clauses == []


class _BrokenLLM:
    name = "broken"

    def stream(self, messages):
        raise RuntimeError("model exploded")
        yield ""  # pragma: no cover


class _BrokenTTS:
    name = "broken"

    def synthesize(self, text, language="ar", index=0):
        raise RuntimeError("no voice")
