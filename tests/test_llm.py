import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from voice_assistant.config import LLMConfig
from voice_assistant.llm import (
    LLMError,
    Message,
    OfflineLLM,
    OpenAICompatLLM,
    build_llm,
    format_number,
    iter_sse_deltas,
    safe_arithmetic,
)


def reply_to(text: str) -> str:
    return OfflineLLM().reply([Message("user", text)])


def test_greeting_is_happy():
    assert "emotion:happy" in reply_to("السلام عليكم")


def test_time_reply_mentions_the_clock():
    text = reply_to("الساعة كام؟")
    assert "الساعة" in text


def test_math_is_computed():
    assert "42" in reply_to("احسب 17 زائد 25")
    assert "30" in reply_to("كام ٥ في ٦")


def test_math_accepts_arabic_indic_digits():
    assert "42" in reply_to("٢٣ + ١٩")


def test_unknown_text_asks_for_repeat():
    assert "emotion:thinking" in reply_to("كلام مش مفهوم خالص")


def test_name_is_remembered():
    llm = OfflineLLM()
    llm.reply([Message("user", "اسمي عمر")])
    assert llm.user_name == "عمر"
    assert "عمر" in llm.reply([Message("user", "اسمي مين؟")])


def test_capabilities_and_identity_are_neutral():
    assert "emotion:neutral" in reply_to("مين انت؟")


def test_weather_says_it_is_offline():
    assert "إنترنت" in reply_to("الجو عامل إيه؟")


def test_english_question_gets_english_answer():
    assert "English" in reply_to("Can you speak English?")


def test_stream_joins_into_the_same_reply():
    llm = OfflineLLM()
    streamed = "".join(llm.stream([Message("user", "شكراً")]))
    assert streamed == llm.reply([Message("user", "شكراً")])


def test_safe_arithmetic_rejects_code():
    assert safe_arithmetic("__import__('os').system('ls')") is None
    assert safe_arithmetic("2+2") == 4
    assert safe_arithmetic("2/0") is None


def test_format_number_trims_trailing_zeros():
    assert format_number(42.0) == "42"
    assert format_number(2.5) == "2.5"


def test_iter_sse_deltas_parses_openai_stream():
    lines = [
        'data: {"choices":[{"delta":{"content":"مر"}}]}',
        'data: {"choices":[{"delta":{"content":"حبا"}}]}',
        "data: [DONE]",
    ]
    assert list(iter_sse_deltas(lines)) == ["مر", "حبا"]


def test_iter_sse_deltas_ignores_comments_and_garbage():
    assert list(iter_sse_deltas([": ping", "", "not json", 'data: {"choices":[]}'])) == []


class _FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        if self.headers.get("Authorization") != "Bearer test-key":
            self.send_response(401)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["أهلاً", " بيك"]:
            payload = json.dumps({"choices": [{"delta": {"content": piece}}]})
            self.wfile.write(f"data: {payload}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_server():
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_openai_backend_streams_deltas(fake_server):
    config = LLMConfig(backend="openai", base_url=fake_server, model="test")
    llm = OpenAICompatLLM(config, api_key="test-key")
    assert "".join(llm.stream([Message("user", "hi")])) == "أهلاً بيك"


def test_openai_backend_reports_bad_key(fake_server):
    config = LLMConfig(backend="openai", base_url=fake_server, model="test")
    llm = OpenAICompatLLM(config, api_key="wrong")
    with pytest.raises(LLMError):
        list(llm.stream([Message("user", "hi")]))


def test_missing_key_is_a_clear_error():
    config = LLMConfig(backend="openai", api_key_env="SOME_UNSET_KEY_FOR_TESTS")
    llm = OpenAICompatLLM(config)
    with pytest.raises(LLMError, match="no API key"):
        list(llm.stream([Message("user", "hi")]))


def test_build_llm_selects_backend():
    assert isinstance(build_llm(LLMConfig(backend="offline")), OfflineLLM)
    assert isinstance(build_llm(LLMConfig(backend="openai"), api_key="k"), OpenAICompatLLM)
    with pytest.raises(LLMError):
        build_llm(LLMConfig(backend="nope"))
