"""The local web app: microphone in, face and voice out.

The browser does the three things a browser is good at - microphone capture,
audio playback, and showing an image - and the server does everything else. The
face frames you see are rendered by the same `FaceRenderer` that produced the
demo video, so the browser is not a second implementation.

Protocol (JSON text frames up, JSON text + binary frames down):

    client -> server   {"type":"hello","sample_rate":48000}
                       {"type":"text","text":"..."}          (typed fallback)
                       {"type":"playback","chunk_id":0}      (audio actually started)
                       {"type":"stop"}
    server -> client   {"type":"state","state":"listening"}
                       {"type":"transcript","text":...}
                       {"type":"reply_delta","text":...}
                       {"type":"reply","text":...,"emotion":"happy"}
                       {"type":"audio","chunk_id":0,"mp3_b64":...,"duration_ms":...}
                       {"type":"timings","timings":{...}}
                       {"type":"error","stage":...,"message":...}
                       binary frame, first byte 0x01, then JPEG
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .animator import STATUS_IDLE, STATUS_LISTENING, STATUS_SPEAKING, STATUS_THINKING, FaceAnimator
from .audio import decode_audio_bytes, pcm16_to_float, resample_linear
from .config import AppConfig
from .face import FaceRenderer
from .lipsync import LipSync, VisemeTrack
from .pipeline import AssistantPipeline
from .vad import EnergyVAD

STATIC_DIR = Path(__file__).parent / "static"
FACE_FRAME = b"\x01"


def create_app(config: Optional[AppConfig] = None, pipeline: Optional[AssistantPipeline] = None) -> FastAPI:
    config = config or AppConfig.load()
    app = FastAPI(title="Animated voice assistant", docs_url=None, redoc_url=None)
    app.state.config = config
    app.state.pipeline = pipeline or AssistantPipeline(config)
    app.state.face = FaceRenderer(config.face)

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
        self.renderer: FaceRenderer = app.state.face
        self.animator = FaceAnimator(self.config.face)
        self.lipsync = LipSync(fps=self.config.face.fps)
        self.vad = EnergyVAD(self.config.vad, self.config.audio.sample_rate, self.config.audio.frame_ms)
        self.t0 = time.perf_counter()
        self.queue: asyncio.Queue = asyncio.Queue()
        self.client_rate = 48000
        self._carry = np.zeros(0, dtype=np.float32)
        self._frames: List[np.ndarray] = []
        self._preroll: List[np.ndarray] = []
        self._preroll_frames = 20
        self._in_speech = False
        self._pending: Dict[int, VisemeTrack] = {}
        self._pending_since: Dict[int, float] = {}
        self._speaking_until = 0.0
        self._hud = ""
        self._turn: Optional[asyncio.Task] = None
        self._closed = False

    # -- clock -----------------------------------------------------------
    def now(self) -> float:
        return time.perf_counter() - self.t0

    def active(self) -> bool:
        return self.animator.status != STATUS_IDLE or self.now() < self._speaking_until

    # -- main loop -------------------------------------------------------
    async def run(self) -> None:
        tasks = [asyncio.create_task(self.face_loop()), asyncio.create_task(self.sender())]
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
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def sender(self) -> None:
        while True:
            event = await self.queue.get()
            try:
                if event.get("type") == "audio":
                    await self.prepare_audio(event)
                await self.ws.send_text(json.dumps(event, ensure_ascii=False))
            except (WebSocketDisconnect, RuntimeError):
                return

    async def face_loop(self) -> None:
        import traceback

        while not self._closed:
            try:
                await self._face_tick()
            except (WebSocketDisconnect, RuntimeError):
                return
            except Exception:
                traceback.print_exc()
                await asyncio.sleep(0.2)

    async def _face_tick(self) -> None:
        if True:
            fps = self.config.server.face_fps_active if self.active() else self.config.server.face_fps_idle
            await self.expire_speech()
            params = self.animator.state_at(self.now())
            params.hud_text = self._hud
            jpeg = await asyncio.to_thread(self.renderer.to_jpeg, params, self.config.server.jpeg_quality)
            await self.ws.send_bytes(FACE_FRAME + jpeg)
            await asyncio.sleep(max(0.01, 1.0 / fps))

    # -- incoming --------------------------------------------------------
    async def on_json(self, payload: dict) -> None:
        kind = payload.get("type")
        if kind == "hello":
            self.client_rate = int(payload.get("sample_rate") or 48000)
            await self.send({"type": "state", "state": self.animator.status})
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
        elif kind == "playback":
            chunk_id = int(payload.get("chunk_id", -1))
            track = self._pending.pop(chunk_id, None)
            self._pending_since.pop(chunk_id, None)
            if track is not None:
                self.animator.schedule_speech(self.now(), track, label=str(chunk_id))
                self.animator.set_status(STATUS_SPEAKING)
                self._speaking_until = max(self._speaking_until, self.now() + track.duration_s + 0.25)
                await self.send({"type": "state", "state": STATUS_SPEAKING})
        elif kind == "stop":
            self.animator.clear_speech(self.now())
            self.animator.set_status(STATUS_IDLE)
            self._speaking_until = 0.0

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
                    self._in_speech = True
                    if self.animator.status != STATUS_SPEAKING:
                        self.animator.set_status(STATUS_LISTENING)
                        await self.send({"type": "state", "state": STATUS_LISTENING})
                elif event.kind == "end":
                    self._in_speech = False
                    audio = np.concatenate(self._frames) if self._frames else np.zeros(0, dtype=np.float32)
                    self._frames = []
                    self._preroll = []
                    if audio.size >= self.vad.frame_len * 3:
                        await self.start_turn(audio=audio)

    # -- turns -----------------------------------------------------------
    async def start_turn(self, audio: Optional[np.ndarray] = None, text: Optional[str] = None) -> None:
        if self._turn is not None and not self._turn.done():
            return
        self.animator.set_status(STATUS_THINKING)
        await self.send({"type": "state", "state": STATUS_THINKING})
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
            result = await asyncio.to_thread(work)
            if result.timings.get("e2e_first_audio"):
                self._hud = f"first audio {result.timings['e2e_first_audio']:.0f} ms  |  stt {result.timings.get('stt', 0):.0f} ms"
            if not result.clauses:
                self.animator.set_status(STATUS_IDLE)
        except Exception as exc:  # never leave the UI hanging
            await self.send({"type": "error", "stage": "pipeline", "message": str(exc)})
            self.animator.set_status(STATUS_IDLE)

    async def prepare_audio(self, event: dict) -> None:
        """Decode the clause audio and compute its lip-sync track before sending."""
        try:
            mp3 = base64.b64decode(event.get("mp3_b64") or "")
            if not mp3:  # silent TTS backend: nothing to decode, nothing to sync
                return
            pcm, sr = await asyncio.to_thread(decode_audio_bytes, mp3, "mp3")
            track = await asyncio.to_thread(self.lipsync.track, pcm, sr)
            self._pending[int(event["chunk_id"])] = VisemeTrack(track)
            self._pending_since[int(event["chunk_id"])] = self.now()
        except Exception as exc:
            await self.send({"type": "error", "stage": "lipsync", "message": str(exc)})

    async def expire_speech(self) -> None:
        # If the browser never confirms playback, animate anyway rather than
        # leaving the face frozen with its mouth shut while audio plays.
        now = self.now()
        for chunk_id, since in list(self._pending_since.items()):
            if now - since > 1.2:
                track = self._pending.pop(chunk_id, None)
                self._pending_since.pop(chunk_id, None)
                if track is not None:
                    self.animator.schedule_speech(now, track, label=str(chunk_id))
                    self.animator.set_status(STATUS_SPEAKING)
                    self._speaking_until = max(self._speaking_until, now + track.duration_s + 0.25)
        if self.animator.status == STATUS_SPEAKING and now > self._speaking_until and not self._pending:
            self.animator.set_status(STATUS_IDLE)
            await self.send({"type": "state", "state": STATUS_IDLE})

    # -- sending ---------------------------------------------------------
    async def send(self, payload: dict) -> None:
        await self.queue.put(payload)

    def reply_emotion(self, emotion: str) -> None:
        self.animator.set_emotion(emotion, at=self.now())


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
