/* Render the avatar outside the browser: screenshots, a frame-cost benchmark,
 * and the demo video. It loads the same avatar.js and face-engine.js the page
 * loads, so the stills and the video are the page's own renderer.
 *
 *   node scripts/render_face.mjs stills     -> reports/face_*.png
 *   node scripts/render_face.mjs fps        -> prints frame cost and fps
 *   node scripts/render_face.mjs video      -> reports/demo.mp4 from out/demo/manifest.json
 */
import { createCanvas } from "@napi-rs/canvas";
import { createRequire } from "module";
import fs from "fs";
import path from "path";
import { execFileSync } from "child_process";
import { fileURLToPath } from "url";

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const Avatar = require(path.join(ROOT, "src/voice_assistant/static/avatar.js"));
const FaceEngine = require(path.join(ROOT, "src/voice_assistant/static/face-engine.js"));

const SIZE = 640;
const canvas = createCanvas(SIZE, SIZE);
const ctx = canvas.getContext("2d");

function render(engine, t) {
  Avatar.draw(ctx, engine.stateAt(t), SIZE);
  return canvas;
}

function writePng(file) {
  fs.writeFileSync(file, canvas.toBuffer("image/png"));
}

function still(name, mutate, t = 3.2) {
  const engine = new FaceEngine({ seed: 7 });
  engine.setStatus("idle");
  engine.setEmotion("neutral", 0);
  mutate(engine, t);
  render(engine, t);
  const file = path.join(ROOT, "reports", `face_${name}.png`);
  writePng(file);
  console.log("wrote", path.relative(ROOT, file));
}

function trackFromManifest(entry) {
  return entry.frames;
}

function stills() {
  still("idle", () => {});
  still("happy", (e) => e.setEmotion("happy", 0));
  still("thinking", (e) => { e.setStatus("thinking"); e.setEmotion("thinking", 0); });
  still("surprised", (e) => e.setEmotion("surprised", 0));
  still("blink", (e) => { e.blinks = [[3.05, 0.14]]; }, 3.12);
  const manifestPath = path.join(ROOT, "out/demo/manifest.json");
  if (fs.existsSync(manifestPath)) {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    const block = manifest.blocks[0];
    const engine = new FaceEngine({ seed: 7 });
    engine.setStatus("speaking");
    engine.setEmotion(block.emotion, 0);
    // Take the frame where the mouth is actually widest open, not a random one.
    const frames = block.tracks[0].frames;
    let best = 0;
    for (let i = 0; i < frames.length; i++) if (frames[i][0] > frames[best][0]) best = i;
    const t = best / 60;
    engine.setTrack(frames, 60, 0);
    render(engine, t);
    writePng(path.join(ROOT, "reports/face_speaking.png"));
    console.log("wrote reports/face_speaking.png (from the real synthesised line)");
  }
}

function benchmark(frames = 600) {
  const engine = new FaceEngine({ seed: 7 });
  engine.setStatus("speaking");
  engine.setEmotion("happy", 0);
  const track = [];
  for (let i = 0; i < 240; i++) track.push([0.5 + 0.45 * Math.sin(i / 4), 0.5 + 0.3 * Math.sin(i / 9), 0.5]);
  engine.setTrack(track, 60, 0);

  // Warm up the JIT and the gradient allocations.
  for (let i = 0; i < 60; i++) render(engine, i / 60);

  const times = [];
  const started = process.hrtime.bigint();
  for (let i = 0; i < frames; i++) {
    const t0 = process.hrtime.bigint();
    render(engine, 1 + i / 60);
    times.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  const total = Number(process.hrtime.bigint() - started) / 1e6;
  times.sort((a, b) => a - b);
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  const p95 = times[Math.floor(times.length * 0.95)];
  const stats = {
    frames,
    size: SIZE,
    mean_ms: +mean.toFixed(2),
    p50_ms: +times[Math.floor(times.length * 0.5)].toFixed(2),
    p95_ms: +p95.toFixed(2),
    max_ms: +times[times.length - 1].toFixed(2),
    fps_from_mean: +(1000 / mean).toFixed(1),
    total_ms: +total.toFixed(1),
  };
  console.log(JSON.stringify(stats, null, 2));
  fs.writeFileSync(path.join(ROOT, "reports/face_benchmark.json"), JSON.stringify(stats, null, 2));
}

function video() {
  const manifestPath = path.join(ROOT, "out/demo/manifest.json");
  if (!fs.existsSync(manifestPath)) {
    console.error("no manifest: run scripts/make_demo.py first");
    process.exit(1);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  const fps = manifest.fps;
  const frames = Math.ceil(manifest.duration * fps);
  const frameDir = path.join(ROOT, "out/demo/frames");
  fs.rmSync(frameDir, { recursive: true, force: true });
  fs.mkdirSync(frameDir, { recursive: true });

  const engine = new FaceEngine({ seed: 7 });
  engine.setStatus("idle");

  const statusAt = (t) => {
    for (const block of manifest.blocks) {
      if (t >= block.userStart && t < block.replyEnd + 0.5) {
        if (t < block.userEnd) return "listening";
        if (t < block.replyStart) return "thinking";
        return "speaking";
      }
    }
    return "idle";
  };
  const blockAt = (t) => manifest.blocks.find((b) => t >= b.userStart && t < b.replyEnd + 0.5) || null;

  let activeTrackKey = null;
  const started = Date.now();
  for (let i = 0; i < frames; i++) {
    const t = i / fps;
    const status = statusAt(t);
    const block = blockAt(t);
    engine.setStatus(status);
    if (block) {
      engine.setEmotion(t < block.replyStart ? "neutral" : block.emotion, block.userStart);
      const trackEntry = block.tracks.find((tr) => t >= tr.start && t <= tr.start + tr.duration);
      if (status === "speaking" && trackEntry) {
        const key = block.index + ":" + trackEntry.start;
        if (key !== activeTrackKey) {
          engine.setTrack(trackEntry.frames, 60, trackEntry.start);
          activeTrackKey = key;
        }
      } else if (status !== "speaking") {
        engine.clearTrack();
        activeTrackKey = null;
      }
    }
    render(engine, t);
    writePng(path.join(frameDir, `${String(i).padStart(5, "0")}.png`));
  }
  console.log(`rendered ${frames} frames in ${((Date.now() - started) / 1000).toFixed(1)} s`);

  const out = path.join(ROOT, "reports/demo.mp4");
  execFileSync("ffmpeg", [
    "-y", "-v", "error",
    "-framerate", String(fps), "-i", path.join(frameDir, "%05d.png"),
    "-i", path.join(ROOT, manifest.audio),
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium",
    "-c:a", "aac", "-b:a", "96k", "-shortest", out,
  ]);
  console.log("wrote reports/demo.mp4");

  // A still from the first reply, for the README.
  const block = manifest.blocks[0];
  const stillIndex = Math.min(frames - 1, Math.floor((block.replyStart + 0.7) * fps));
  fs.copyFileSync(path.join(frameDir, `${String(stillIndex).padStart(5, "0")}.png`), path.join(ROOT, "reports/demo_still.png"));
  console.log("wrote reports/demo_still.png");
  fs.rmSync(frameDir, { recursive: true, force: true });
}

const mode = process.argv[2] || "stills";
if (mode === "stills") stills();
else if (mode === "fps") benchmark();
else if (mode === "video") video();
else {
  console.error("usage: node scripts/render_face.mjs [stills|fps|video]");
  process.exit(1);
}
