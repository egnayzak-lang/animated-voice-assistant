"""Build the demo video: a three-turn conversation with the real pipeline.

What is real here: the speech recognition, the reply generation, the speech
synthesis, the lip-sync analysis, the face renderer, and the measured latency
between the end of the user's speech and the first assistant audio. What is not
real: the user's voice is a text-to-speech voice (there is no microphone on this
machine), and the assistant audio is mixed into a video file rather than played
out of a speaker.

The gap between the end of the user's turn and the start of the assistant's
reply is that turn's measured `e2e_first_audio`, not an estimate.

    python scripts/make_demo.py
    python scripts/make_demo.py --out reports/demo.mp4 --fps 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_assistant.animator import (  # noqa: E402
    STATUS_IDLE,
    STATUS_LISTENING,
    STATUS_SPEAKING,
    STATUS_THINKING,
    FaceAnimator,
)
from voice_assistant.audio import normalize_peak, read_audio, resample_linear, write_wav  # noqa: E402
from voice_assistant.config import AppConfig  # noqa: E402
from voice_assistant.face import FaceRenderer  # noqa: E402
from voice_assistant.lipsync import LipSync, VisemeTrack  # noqa: E402
from voice_assistant.pipeline import AssistantPipeline  # noqa: E402

CONVERSATION = [
    "السلام عليكم، إزيك النهاردة؟",
    "عايز أعرف الساعة كام دلوقتي",
    "شكراً، مع السلامة",
]
USER_VOICE = "ar-EG-ShakirNeural"
OUT_DIR = ROOT / "out" / "demo"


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
    parser.add_argument("--out", default=str(ROOT / "reports" / "demo.mp4"))
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args(argv)

    config = AppConfig.load()
    config.face.fps = args.fps
    pipeline = AssistantPipeline(config)
    pipeline.warmup()

    print("synthesising the user's turns (text-to-speech stands in for a microphone)")
    user_paths = synth_user_audio(CONVERSATION, OUT_DIR)

    lipsync = LipSync(fps=config.face.fps)
    animator = FaceAnimator(config.face)
    renderer = FaceRenderer(config.face)
    sr_out = 24000

    blocks = []
    t = 0.8
    for index, (text, path) in enumerate(zip(CONVERSATION, user_paths)):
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
        reply_audio = []
        clause_tracks = []
        cursor = reply_start
        for clause in result.clauses:
            audio = normalize_peak(resample_linear(clause.pcm, clause.sample_rate, sr_out), 0.9)
            reply_audio.append((cursor, audio))
            clause_tracks.append((cursor, VisemeTrack(lipsync.track(audio, sr_out))))
            cursor += audio.size / sr_out
        reply_end = cursor
        blocks.append(
            {
                "index": index,
                "user_audio": (user_start, user_audio),
                "user_start": user_start,
                "user_end": user_end,
                "reply_start": reply_start,
                "reply_end": reply_end,
                "reply_audio": reply_audio,
                "tracks": clause_tracks,
                "emotion": result.emotion,
                "latency_ms": result.timings["e2e_first_audio"],
                "result": result,
            }
        )
        t = reply_end + 0.9

    total_s = t + 0.6
    n_frames = int(total_s * config.face.fps)
    print(f"timeline: {total_s:.1f} s, {n_frames} frames")

    # -- audio ------------------------------------------------------------
    track = np.zeros(int(total_s * sr_out) + sr_out, dtype=np.float32)
    for block in blocks:
        start, audio = block["user_audio"]
        offset = int(start * sr_out)
        track[offset : offset + audio.size] += audio
        for start, audio in block["reply_audio"]:
            offset = int(start * sr_out)
            track[offset : offset + audio.size] += audio
        for start, viseme_track in block["tracks"]:
            animator.schedule_speech(start, viseme_track, label=f"turn{block['index']}")

    def block_at(time_s: float):
        for block in blocks:
            if block["user_start"] <= time_s < block["reply_end"] + 0.5:
                return block
        return None

    def status_at(time_s: float) -> str:
        block = block_at(time_s)
        if block is None:
            return STATUS_IDLE
        if block["user_start"] <= time_s < block["user_end"]:
            return STATUS_LISTENING
        if block["user_end"] <= time_s < block["reply_start"]:
            return STATUS_THINKING
        return STATUS_SPEAKING

    def emotion_at(time_s: float) -> str:
        block = block_at(time_s)
        if block is None or time_s < block["reply_start"]:
            return "neutral"  # the face does not wear the answer before it gives it
        return block["emotion"]

    def hud_at(time_s: float) -> str:
        block = block_at(time_s)
        if block is None:
            return ""
        return (
            f"turn {block['index'] + 1}/{len(blocks)}  |  reply latency "
            f"{block['latency_ms']:.0f} ms  |  {block['emotion']}"
        )

    frames_dir = OUT_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()

    still_target = blocks[0]["reply_start"] + 0.8
    started = time.perf_counter()
    for index in range(n_frames):
        time_s = index / config.face.fps
        animator.set_status(status_at(time_s))
        animator.set_emotion(emotion_at(time_s), at=time_s)
        params = animator.state_at(time_s)
        params.hud_text = hud_at(time_s)
        renderer.render_pil(params).save(frames_dir / f"{index:05d}.png")
    print(f"rendered {n_frames} frames in {time.perf_counter() - started:.1f} s")

    wav_path = OUT_DIR / "demo.wav"
    write_wav(wav_path, track, sr_out)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(config.face.fps), "-i", str(frames_dir / "%05d.png"),
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "medium",
            "-c:a", "aac", "-b:a", "96k", "-shortest", str(out_path),
        ],
        check=True,
    )
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    still_index = min(n_frames - 1, int(still_target * config.face.fps))
    from PIL import Image

    Image.open(frames_dir / f"{still_index:05d}.png").save(ROOT / "reports" / "demo_still.png")
    print("wrote reports/demo_still.png")

    summary = {
        "fps": config.face.fps,
        "duration_s": round(total_s, 2),
        "frames": n_frames,
        "user_voice": USER_VOICE,
        "turns": [block["result"].as_dict() for block in blocks],
        "latency_used_in_timeline_ms": [round(b["latency_ms"], 1) for b in blocks],
    }
    (ROOT / "reports" / "demo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for path in frames_dir.glob("*.png"):
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
