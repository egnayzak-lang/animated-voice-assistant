"""The web app, exercised over a real WebSocket (no browser needed)."""

import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn

websockets = pytest.importorskip("websockets")

from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.server import create_app  # noqa: E402


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    port = free_port()
    config = AppConfig.load(overrides={"tts": {"backend": "null"}, "server": {"port": port, "face_fps_idle": 8}})
    app = create_app(config)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def test_health_endpoint(server_url):
    import urllib.request

    with urllib.request.urlopen(f"http://{server_url}/health", timeout=5) as response:
        payload = json.loads(response.read())
    assert payload["status"] == "ok"


def test_index_page_is_served(server_url):
    import urllib.request

    with urllib.request.urlopen(f"http://{server_url}/", timeout=5) as response:
        html = response.read().decode("utf-8")
    assert "canvas" in html
    assert "app.js" in html


def test_websocket_turn_streams_events(server_url):
    async def scenario():
        async with websockets.connect(f"ws://{server_url}/ws", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "sample_rate": 48000}))
            await ws.send(json.dumps({"type": "text", "text": "السلام عليكم"}))
            events = []
            deadline = time.time() + 20
            while time.time() < deadline:
                message = await asyncio.wait_for(ws.recv(), timeout=10)
                if not isinstance(message, str):
                    continue  # the page draws the face itself; no image frames
                event = json.loads(message)
                events.append(event)
                if event["type"] == "timings":
                    break
            return events

    events = asyncio.run(scenario())
    kinds = [event["type"] for event in events]
    assert "transcript" in kinds
    assert "reply" in kinds
    assert "audio" in kinds
    assert "timings" in kinds
    reply = next(event for event in events if event["type"] == "reply")
    assert reply["text"]
    assert reply["emotion"] in {"happy", "neutral", "thinking", "surprised", "sad"}
    audio = next(event for event in events if event["type"] == "audio")
    assert "duration_ms" in audio
    assert "track_fps" in audio or audio.get("mp3_b64") == ""


def test_playback_ack_is_accepted(server_url):
    async def scenario():
        async with websockets.connect(f"ws://{server_url}/ws", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "sample_rate": 48000}))
            await ws.send(json.dumps({"type": "playback", "chunk_id": 0}))
            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.sleep(0.3)
            return True

    assert asyncio.run(scenario())
