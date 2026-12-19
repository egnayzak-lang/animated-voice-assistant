"""Build the demo timeline: three real turns, mixed into one audio track, plus a
manifest the avatar renderer replays.

What is real here: the speech recognition, the reply generation, the speech
synthesis, the lip-sync analysis, and the measured latency between the end of
the user's speech and the first assistant audio. What is not real: the user's
voice is a text-to-speech voice (there is no microphone on this machine), and
the assistant audio is mixed into a file rather than played out of a speaker.

    python scripts/make_demo.py            # writes out/demo/manifest.json + demo.wav
    node scripts/render_face.mjs video     # renders the frames and the mp4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.audio import normalize_peak, read_audio, resample_linear, write_wav  # noqa: E402
from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.lipsync import LipSync  # noqa: E402
from voice_assistant.pipeline import AssistantPipeline  # noqa: E402

CONVERSATION = [
    "السلام عليكم، إزيك النهاردة؟",
    "عايز أعرف الساعة كام دلوقتي",
    "شكراً، مع السلامة",
]
USER_VOICE = "ar-EG-ShakirNeural"
OUT_DIR = ROOT / "out" / "demo"
TRACK_FPS = 60


def synth_user_audio(texts: list[str], cache: Path) -> list[Path]:
    import edge_tts

    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, text in enumerate(texts):
        path = cache / f"user_{index}.wav"
        paths.append(path)
        if path.exists():
            continue
        mp3 = cache / f"user_{index}.mp3"

        async def run(text=text, mp3=mp3):
            last = None
            for _ in range(3):
                try:
                    await edge_tts.Communicate(text, USER_VOICE).save(str(mp3))
                    return
                except Exception as exc:
                    last = exc
                    await asyncio.sleep(0.4)
            raise RuntimeError(f"could not synthesise user audio: {last}")

        asyncio.run(run())
        pcm, sr = read_audio(mp3)
        write_wav(path, resample_linear(pcm, sr, 16000), 16000)
        print(f"  user audio {index}: {text}")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args(argv)

    config = AppConfig.load()
    pipeline = AssistantPipeline(config)
    pipeline.warmup()
    lipsync = LipSync(fps=TRACK_FPS)
    sr_out = 24000

    print("synthesising the user's turns (text-to-speech stands in for a microphone)")
    user_paths = synth_user_audio(CONVERSATION, OUT_DIR)

    blocks = []
    t = 0.8
    for index, path in enumerate(user_paths):
        pcm, sr = read_audio(path)
        result = pipeline.run_audio_turn(pcm, sr)
        print(
            f"turn {index + 1}: heard '{result.user_text}' -> '{result.reply_text}' [{result.emotion}] "
            f"e2e {result.timings['e2e_first_audio']:.0f} ms"
        )
        user_audio = normalize_peak(resample_linear(pcm, sr, sr_out), 0.55)
        user_start = t
        user_end = user_start + user_audio.size / sr_out
        gap = max(0.0, result.timings["e2e_first_audio"] / 1000.0)
        reply_start = user_end + gap
        cursor = reply_start
        tracks = []
        reply_audio = []
        for clause in result.clauses:
            audio = normalize_peak(resample_linear(clause.pcm, clause.sample_rate, sr_out), 0.9)
            frames = lipsync.track(audio, sr_out)
            tracks.append(
                {
                    "start": round(cursor, 4),
                    "duration": round(audio.size / sr_out, 4),
                    "frames": [[round(f.openness, 3), round(f.width, 3), round(f.roundness, 3)] for f in frames],
                }
            )
            reply_audio.append((cursor, audio))
            cursor += audio.size / sr_out
        blocks.append(
            {
                "index": index,
                "userStart": round(user_start, 4),
                "userEnd": round(user_end, 4),
                "replyStart": round(reply_start, 4),
                "replyEnd": round(cursor, 4),
                "emotion": result.emotion,
                "latencyMs": round(result.timings["e2e_first_audio"], 1),
                "userText": result.user_text,
                "replyText": result.reply_text,
                "tracks": tracks,
                "_userAudio": (user_start, user_audio),
                "_replyAudio": reply_audio,
                "_result": result,
            }
        )
        t = cursor + 0.9

    duration = t + 0.6
    track = np.zeros(int(duration * sr_out) + sr_out, dtype=np.float32)
    for block in blocks:
        start, audio = block["_userAudio"]
        offset = int(start * sr_out)
        track[offset : offset + audio.size] += audio
        for start, audio in block["_replyAudio"]:
            offset = int(start * sr_out)
            track[offset : offset + audio.size] += audio

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_wav(OUT_DIR / "demo.wav", track, sr_out)

    manifest = {
        "fps": args.fps,
        "duration": round(duration, 3),
        "audio": "out/demo/demo.wav",
        "userVoice": USER_VOICE,
        "blocks": [
            {k: v for k, v in block.items() if not k.startswith("_")} for block in blocks
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    summary = {
        "fps": args.fps,
        "duration_s": round(duration, 2),
        "user_voice": USER_VOICE,
        "turns": [block["_result"].as_dict() for block in blocks],
        "latency_used_in_timeline_ms": [block["latencyMs"] for block in blocks],
    }
    (ROOT / "reports" / "demo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"timeline: {duration:.1f} s -> {OUT_DIR/'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
