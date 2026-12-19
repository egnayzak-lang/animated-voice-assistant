"""The local web app: microphone in, face and voice out.

The browser owns presentation: it draws the avatar on a canvas, plays the audio
and animates the face against its own audio clock, so the mouth is in sync with
what you actually hear. The server owns the intelligence and the audio: it
recognises speech, generates the reply, synthesises it, and analyses each clause
into a viseme track that the browser replays.

Protocol (JSON text frames up, JSON text down; no per-frame image streaming):

    client -> server   {"type":"hello","sample_rate":48000}
                       {"type":"text","text":"..."}          (typed fallback)
                       {"type":"stop"}
    server -> client   {"type":"ready", ...}
                       {"type":"state","state":"listening"|"thinking"|"idle"}
                       {"type":"transcript","text":...}
                       {"type":"reply_delta","text":...}
                       {"type":"reply","text":...,"emotion":"happy"}
                       {"type":"audio","chunk_id":0,"mp3_b64":...,
                        "duration_ms":...,"track":[[open,wide,round],...],"track_fps":60}
                       {"type":"timings","timings":{...}}
                       {"type":"error","stage":...,"message":...}
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .audio import decode_audio_bytes, pcm16_to_float, resample_linear
from .config import AppConfig
from .lipsync import LipSync
from .pipeline import AssistantPipeline
from .vad import EnergyVAD

STATIC_DIR = Path(__file__).parent / "static"
TRACK_FPS = 60


def create_app(config: Optional[AppConfig] = None, pipeline: Optional[AssistantPipeline] = None) -> FastAPI:
    config = config or AppConfig.load()
    app = FastAPI(title="Animated voice assistant", docs_url=None, redoc_url=None)
    app.state.config = config
    app.state.pipeline = pipeline or AssistantPipeline(config)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/health")
    async def health():
        return {"status": "ok", "stt": getattr(app.state.pipeline.stt, "name", "?"), "llm": app.state.pipeline.llm.name}

    @app.get("/api/config")
    async def api_config():
        return {
            "stt_model": config.stt.model_size,
            "stt_language": config.stt.language,
            "llm_backend": config.llm.backend,
            "tts_voice": config.tts.voice_ar,
            "face_fps": config.face.fps,
            "sample_rate": config.audio.sample_rate,
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        session = Session(app, websocket)
        await session.run()

    return app


class Session:
    def __init__(self, app: FastAPI, websocket: WebSocket):
        self.app = app
        self.ws = websocket
        self.config: AppConfig = app.state.config
        self.pipeline: AssistantPipeline = app.state.pipeline
        self.lipsync = LipSync(fps=TRACK_FPS)
        self.vad = EnergyVAD(self.config.vad, self.config.audio.sample_rate, self.config.audio.frame_ms)
        self.queue: asyncio.Queue = asyncio.Queue()
        self.client_rate = 48000
        self._carry = np.zeros(0, dtype=np.float32)
        self._frames: List[np.ndarray] = []
        self._preroll: List[np.ndarray] = []
        self._preroll_frames = 20
        self._turn: Optional[asyncio.Task] = None
        self._closed = False

    # -- main loop -------------------------------------------------------
    async def run(self) -> None:
        sender = asyncio.create_task(self.sender())
        try:
            while True:
                message = await self.ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                text = message.get("text")
                if data:
                    await self.on_audio(data)
                elif text:
                    await self.on_json(json.loads(text))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self._closed = True
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    async def sender(self) -> None:
        while True:
            event = await self.queue.get()
            try:
                if event.get("type") == "audio":
                    await self.attach_track(event)
                await self.ws.send_text(json.dumps(event, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                return

    async def attach_track(self, event: dict) -> None:
        """Analyse the clause audio into a viseme track the browser can replay."""
        try:
            mp3 = base64.b64decode(event.get("mp3_b64") or "")
            if not mp3:  # silent TTS backend
                return
            pcm, sr = await asyncio.to_thread(decode_audio_bytes, mp3, "mp3")
            frames = await asyncio.to_thread(self.lipsync.track, pcm, sr)
            event["track"] = [[round(f.openness, 3), round(f.width, 3), round(f.roundness, 3)] for f in frames]
            event["track_fps"] = TRACK_FPS
        except Exception as exc:
            await self.send({"type": "error", "stage": "lipsync", "message": str(exc)})

    # -- incoming --------------------------------------------------------
    async def on_json(self, payload: dict) -> None:
        kind = payload.get("type")
        if kind == "hello":
            self.client_rate = int(payload.get("sample_rate") or 48000)
            await self.send(
                {
                    "type": "ready",
                    "stt": getattr(self.pipeline.stt, "name", "?"),
                    "llm": self.pipeline.llm.name,
                    "tts": getattr(self.pipeline.tts, "name", "?"),
                }
            )
        elif kind == "text":
            text = (payload.get("text") or "").strip()
            if text:
                await self.start_turn(text=text)
        elif kind == "stop":
            await self.send({"type": "state", "state": "idle"})

    async def on_audio(self, data: bytes) -> None:
        pcm = pcm16_to_float(data)
        if self.client_rate != self.config.audio.sample_rate:
            pcm = resample_linear(pcm, self.client_rate, self.config.audio.sample_rate)
        self._carry = np.concatenate([self._carry, pcm]) if self._carry.size else pcm
        frame_len = self.vad.frame_len
        while self._carry.size >= frame_len:
            frame = self._carry[:frame_len]
            self._carry = self._carry[frame_len:]
            events = self.vad.feed(frame)
            if self.vad.state == "speech":
                self._frames.append(frame)
            else:
                self._preroll.append(frame)
                if len(self._preroll) > self._preroll_frames:
                    self._preroll.pop(0)
            for event in events:
                if event.kind == "start":
                    self._frames = list(self._preroll)
                    await self.send({"type": "state", "state": "listening"})
                elif event.kind == "end":
                    audio = np.concatenate(self._frames) if self._frames else np.zeros(0, dtype=np.float32)
                    self._frames = []
                    self._preroll = []
                    if audio.size >= self.vad.frame_len * 3:
                        await self.start_turn(audio=audio)

    # -- turns -----------------------------------------------------------
    async def start_turn(self, audio: Optional[np.ndarray] = None, text: Optional[str] = None) -> None:
        if self._turn is not None and not self._turn.done():
            return
        await self.send({"type": "state", "state": "thinking"})
        loop = asyncio.get_running_loop()

        def emit(event: dict) -> None:
            loop.call_soon_threadsafe(self.queue.put_nowait, event)

        def work():
            if text is not None:
                return self.pipeline.run_text_turn(text, emit=emit, language=self.config.llm.language)
            return self.pipeline.run_audio_turn(audio, self.config.audio.sample_rate, emit=emit)

        self._turn = asyncio.create_task(self._run_turn(work))

    async def _run_turn(self, work) -> None:
        try:
            await asyncio.to_thread(work)
        except Exception as exc:  # never leave the UI hanging
            await self.send({"type": "error", "stage": "pipeline", "message": str(exc)})
        finally:
            await self.send({"type": "state", "state": "idle"})

    async def send(self, payload: dict) -> None:
        await self.queue.put(payload)


def main() -> int:  # pragma: no cover - convenience entry point
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the animated voice assistant in a browser.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    config = AppConfig.load(args.config)
    app = create_app(config)
    host = args.host or config.server.host
    port = args.port or config.server.port
    print(f"assistant ready on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
