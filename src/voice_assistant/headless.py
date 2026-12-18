"""Run one turn from the command line, without a browser or a microphone.

    python -m voice_assistant.headless --audio clip.wav
    python -m voice_assistant.headless --text "السلام عليكم" --json

Prints the transcript, the reply, the emotion and every measured stage, so the
pipeline can be exercised on recorded audio and its numbers checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audio import read_audio
from .config import AppConfig
from .pipeline import AssistantPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one assistant turn without a microphone.")
    parser.add_argument("--config", default=None, help="path to a YAML config")
    parser.add_argument("--audio", action="append", default=[], help="audio file to transcribe and answer")
    parser.add_argument("--text", action="append", default=[], help="text to answer directly (skips speech recognition)")
    parser.add_argument("--language", default=None, help="override the recognition language (ar, en)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="config override")
    args = parser.parse_args(argv)

    overrides: dict = {}
    for item in args.set:
        key, _, value = item.partition("=")
        section, _, name = key.partition(".")
        if not name:
            raise SystemExit(f"--set expects section.key=value, got {item!r}")
        overrides.setdefault(section, {})[name] = _coerce(value)

    config = AppConfig.load(args.config, overrides)
    pipeline = AssistantPipeline(config)
    warmup = pipeline.warmup()

    results = []
    for path in args.audio:
        pcm, sr = read_audio(path)
        result = pipeline.run_audio_turn(pcm, sr, language=args.language)
        results.append(result)
        if not args.json:
            _print_turn(result, source=path)
    for text in args.text:
        result = pipeline.run_text_turn(text, language=args.language or config.llm.language)
        results.append(result)
        if not args.json:
            _print_turn(result, source="text")

    if args.json:
        print(json.dumps({"warmup": warmup, "turns": [r.as_dict() for r in results]}, ensure_ascii=False, indent=2))
    elif not results:
        print("nothing to do: pass --audio FILE or --text TEXT")
    return 0


def _print_turn(result, source: str) -> None:
    print(f"\n== {source}")
    print(f"you   : {result.user_text}")
    print(f"reply : {result.reply_text}   [{result.emotion}]")
    for clause in result.clauses:
        print(f"  chunk {clause.index}: {clause.duration_s:.2f}s  ttfb {clause.ttfb_ms:.0f} ms  '{clause.text}'")
    print("timings (ms):")
    for key, value in result.timings.items():
        print(f"  {key:16s} {value:8.1f}")


def _coerce(value: str):
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


if __name__ == "__main__":
    sys.exit(main())
