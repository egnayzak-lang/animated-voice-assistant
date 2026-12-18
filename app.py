"""Run the animated voice assistant.

    python app.py                 # http://127.0.0.1:8000
    python app.py --port 8100     # another port
    python app.py --open          # also open the browser

The first run downloads the speech-recognition model (about 75 MB for `base`).
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.server import create_app  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Animated voice assistant (local web app).")
    parser.add_argument("--config", default=None, help="path to a YAML config")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--warmup", action="store_true", help="load the speech model before serving")
    args = parser.parse_args()

    config = AppConfig.load(args.config)
    app = create_app(config)
    host = args.host or config.server.host
    port = args.port or config.server.port
    url = f"http://{host}:{port}"

    if args.warmup:
        print("loading the speech-recognition model...")
        started = time.perf_counter()
        app.state.pipeline.warmup()
        print(f"  ready in {(time.perf_counter() - started):.1f} s")

    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    print(f"assistant on {url}  (Ctrl+C to stop)")
    print(f"  speech : faster-whisper {config.stt.model_size} ({config.stt.language})")
    print(f"  replies: {config.llm.backend}")
    print(f"  voice  : {config.tts.voice_ar}")
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
