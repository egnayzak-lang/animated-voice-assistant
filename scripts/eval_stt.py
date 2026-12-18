"""Speech-recognition accuracy on a fixed set of Arabic and English utterances.

Each utterance is spoken by a neural voice (edge-tts), cached as a 16 kHz WAV,
then transcribed by each faster-whisper model size. Accuracy is word error rate
after Arabic normalisation (diacritics, alef/yeh/teh-marbuta unified), plus the
real transcription latency and real-time factor on this CPU.

Honest limitation: the audio is synthetic, clean, studio-like speech. Word error
rate on a real microphone in a real room will be higher - the microphone test is
the one thing that cannot be done on this machine.

    python scripts/eval_stt.py                # tiny, base, small
    python scripts/eval_stt.py --models base  # one model
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.audio import read_audio, write_wav  # noqa: E402
from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.stt import FasterWhisperSTT  # noqa: E402
from voice_assistant.textnorm import char_error_rate, word_error_rate  # noqa: E402

DATA = ROOT / "data" / "eval_utterances.json"
CACHE = ROOT / "out" / "stt_audio"
REPORTS = ROOT / "reports"


def synthesize_utterances(items: list[dict], config: AppConfig, force: bool = False) -> dict[str, Path]:
    import edge_tts

    CACHE.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for item in items:
        wav_path = CACHE / f"{item['id']}.wav"
        paths[item["id"]] = wav_path
        if wav_path.exists() and not force:
            continue
        voice = config.tts.voice_ar if item["language"] == "ar" else config.tts.voice_en
        mp3_path = CACHE / f"{item['id']}.mp3"

        async def run(text=item["text"], voice=voice, mp3_path=mp3_path):
            last = None
            for _ in range(3):
                try:
                    await edge_tts.Communicate(text, voice).save(str(mp3_path))
                    return
                except Exception as exc:  # transient service errors
                    last = exc
                    await asyncio.sleep(0.4)
            raise RuntimeError(f"could not synthesise {mp3_path.name}: {last}")

        asyncio.run(run())
        pcm, sr = read_audio(mp3_path)
        from voice_assistant.audio import resample_linear

        write_wav(wav_path, resample_linear(pcm, sr, 16000), 16000)
        print(f"  synthesised {item['id']}")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    parser.add_argument("--force", action="store_true", help="re-synthesise the audio cache")
    args = parser.parse_args(argv)

    config = AppConfig.load()
    items = json.loads(DATA.read_text(encoding="utf-8"))
    print(f"synthesising {len(items)} utterances with edge-tts")
    paths = synthesize_utterances(items, config, force=args.force)

    audio = {}
    for item in items:
        pcm, sr = read_audio(paths[item["id"]])
        audio[item["id"]] = (pcm, sr)

    results = {}
    for size in args.models:
        cfg = config.stt.__class__(**{**config.stt.__dict__, "model_size": size})
        stt = FasterWhisperSTT(cfg)
        load_ms = stt.load()
        warmup_ms = stt.warmup()
        print(f"\n{size}: load {load_ms:.0f} ms, warmup {warmup_ms:.0f} ms")
        rows = []
        for item in items:
            pcm, sr = audio[item["id"]]
            transcript = stt.transcribe(pcm, sr, language=item["language"])
            wer = word_error_rate(item["text"], transcript.text)
            cer = char_error_rate(item["text"], transcript.text)
            rtf = (transcript.latency_ms / 1000.0) / max(1e-6, len(pcm) / sr)
            rows.append(
                {
                    "id": item["id"],
                    "language": item["language"],
                    "reference": item["text"],
                    "hypothesis": transcript.text,
                    "wer": round(wer, 4),
                    "cer": round(cer, 4),
                    "latency_ms": round(transcript.latency_ms, 1),
                    "audio_s": round(len(pcm) / sr, 2),
                    "rtf": round(rtf, 3),
                }
            )
            print(f"  {item['id']:12s} wer {wer:5.2f}  {transcript.text[:60]}")
        ar_rows = [r for r in rows if r["language"] == "ar"]
        results[size] = {
            "load_ms": round(load_ms, 1),
            "warmup_ms": round(warmup_ms, 1),
            "wer_mean": round(statistics.fmean(r["wer"] for r in rows), 4),
            "wer_ar": round(statistics.fmean(r["wer"] for r in ar_rows), 4),
            "cer_mean": round(statistics.fmean(r["cer"] for r in rows), 4),
            "latency_mean_ms": round(statistics.fmean(r["latency_ms"] for r in rows), 1),
            "rtf_mean": round(statistics.fmean(r["rtf"] for r in rows), 3),
            "rows": rows,
        }

    REPORTS.mkdir(parents=True, exist_ok=True)
    existing_path = REPORTS / "stt_eval.json"
    merged = {}
    if existing_path.exists():
        try:
            merged = json.loads(existing_path.read_text(encoding="utf-8")).get("models", {})
        except json.JSONDecodeError:
            merged = {}
    merged.update(results)
    payload = {"utterances": len(items), "models": merged}
    (REPORTS / "stt_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "| model | Arabic WER | all WER | CER | mean latency | RTF | load |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, res in merged.items():
        lines.append(
            f"| {size} | {res['wer_ar']*100:.1f}% | {res['wer_mean']*100:.1f}% | {res['cer_mean']*100:.1f}% | "
            f"{res['latency_mean_ms']:.0f} ms | {res['rtf_mean']:.3f} | {res['load_ms']:.0f} ms |"
        )
    table = "\n".join(lines)
    print("\n" + table)
    (REPORTS / "stt_eval.md").write_text(
        "# Speech recognition accuracy\n\n"
        f"{len(items)} utterances, synthesised with edge-tts neural voices, 16 kHz mono.\n"
        "Word error rate after Arabic normalisation. RTF = transcription time / audio duration.\n\n"
        f"{table}\n\n"
        "Per-utterance hypotheses are in `reports/stt_eval.json`.\n",
        encoding="utf-8",
    )
    print(f"\nwrote {REPORTS/'stt_eval.json'} and {REPORTS/'stt_eval.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
