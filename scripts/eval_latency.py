"""Measure the latency of each stage over repeated turns.

    python scripts/eval_latency.py --turns 6

Text turns exercise reply generation and synthesis (no microphone); audio turns
run the recorded utterances in `out/stt_audio/` through the real recogniser, so
the spoken end-to-end number includes recognition. Writes
`reports/latency.json` and `reports/latency.md`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.audio import read_audio  # noqa: E402
from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.metrics import summarize  # noqa: E402
from voice_assistant.pipeline import AssistantPipeline  # noqa: E402

TEXTS = [
    "السلام عليكم",
    "عايز أعرف الساعة كام دلوقتي",
    "احسب 17 زائد 25",
    "شكراً جزيلاً",
    "الجو عامل إيه النهاردة؟",
    "اسمي عمر",
]
AUDIO = ["ar_greet", "ar_time", "ar_math"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", type=int, default=len(TEXTS))
    args = parser.parse_args(argv)

    config = AppConfig.load()
    pipeline = AssistantPipeline(config)
    warmup = pipeline.warmup()
    print(f"warmup: stt load {warmup.get('stt_load', 0):.0f} ms, warmup {warmup.get('stt_warmup', 0):.0f} ms")

    text_rows = []
    for text in TEXTS[: args.turns]:
        result = pipeline.run_text_turn(text)
        text_rows.append(result.timings)
        print(f"text  '{text[:28]:28s}' first audio {result.timings['e2e_first_audio']:6.0f} ms")

    audio_rows = []
    cache = ROOT / "out" / "stt_audio"
    for name in AUDIO:
        path = cache / f"{name}.wav"
        if not path.exists():
            print(f"skip {name}: no cached audio (run scripts/eval_stt.py first)")
            continue
        pcm, sr = read_audio(path)
        result = pipeline.run_audio_turn(pcm, sr)
        audio_rows.append({**result.timings, "audio_s": len(pcm) / sr})
        print(f"audio '{name:10s}' first audio {result.timings['e2e_first_audio']:6.0f} ms  (stt {result.timings['stt']:.0f} ms)")

    def column(rows, key):
        return [row.get(key, 0.0) for row in rows]

    payload = {
        "machine": "1 CPU core, no GPU",
        "stt_model": config.stt.model_size,
        "tts_voice": config.tts.voice_ar,
        "llm_backend": config.llm.backend,
        "warmup": warmup,
        "text_turns": text_rows,
        "audio_turns": audio_rows,
        "summary": {
            "text_e2e_first_audio": summarize(column(text_rows, "e2e_first_audio")),
            "text_tts_synth": summarize(column(text_rows, "audio_duration")),
            "audio_e2e_first_audio": summarize(column(audio_rows, "e2e_first_audio")),
            "audio_stt": summarize(column(audio_rows, "stt")),
            "audio_rtf": summarize([row["stt"] / 1000.0 / row["audio_s"] for row in audio_rows]),
        },
    }
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "latency.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Latency",
        "",
        f"{len(text_rows)} typed turns and {len(audio_rows)} spoken turns, "
        f"{config.stt.model_size} recognition, {config.tts.voice_ar}, "
        f"{config.llm.backend} replies. One CPU core, no GPU.",
        "",
        "All times in milliseconds, measured with `perf_counter` around the real call.",
        "",
        "| measurement | n | mean | p50 | max |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "text_e2e_first_audio": "typed turn: text -> first audio",
        "audio_e2e_first_audio": "spoken turn: end of speech -> first audio",
        "audio_stt": "speech recognition",
        "text_tts_synth": "reply audio duration (for scale)",
        "audio_rtf": "recognition real-time factor",
    }
    for key, label in labels.items():
        stats = payload["summary"][key]
        if stats.get("count"):
            if key == "audio_rtf":
                cells = f"{stats['mean']:.2f} | {stats['p50']:.2f} | {stats['max']:.2f}"
            else:
                cells = f"{stats['mean']:.0f} | {stats['p50']:.0f} | {stats['max']:.0f}"
            lines.append(f"| {label} | {stats['count']} | {cells} |")
    lines += [
        "",
        "## Per-turn detail",
        "",
        "| turn | stt | llm first token | llm stream | first audio | total | audio length |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in text_rows:
        lines.append(
            f"| typed | 0 | {row.get('llm_first_token', 0):.0f} | {row.get('llm_stream', 0):.0f} | "
            f"{row.get('e2e_first_audio', 0):.0f} | {row.get('e2e_total', 0):.0f} | {row.get('audio_duration', 0):.0f} |"
        )
    for row in audio_rows:
        lines.append(
            f"| spoken | {row.get('stt', 0):.0f} | {row.get('llm_first_token', 0):.0f} | {row.get('llm_stream', 0):.0f} | "
            f"{row.get('e2e_first_audio', 0):.0f} | {row.get('e2e_total', 0):.0f} | {row.get('audio_duration', 0):.0f} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- The typed path skips recognition, so its end-to-end time is synthesis-bound.",
        "- The spoken path adds recognition, which is the largest single stage here.",
        "- With a hosted LLM the first-token column becomes network-bound; the offline",
        "  backend answers in under a millisecond.",
        "- These numbers are for one CPU core. The recogniser is the stage that gains most",
        "  from more threads, and `stt.cpu_threads: 1` can be raised on a laptop.",
        "",
    ]
    (reports / "latency.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[:16]))
    print(f"wrote {reports/'latency.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
