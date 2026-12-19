# Animated voice assistant

Talk to it in Egyptian Arabic and it answers out loud, with an animated avatar
whose mouth follows the audio and whose face carries the emotion of the reply.
Speech recognition, the reply, the voice and the animation are separate stages
that stream into each other, and every one of them is timed.

![The assistant speaking](reports/face_speaking.png)

*The avatar mid-speech. The mouth in this frame is driven by the viseme track of
the line it is actually saying, not by a fixed animation.*

## What it does

1. **Listen** - the browser streams microphone audio to the local server; an
   energy VAD with an adaptive noise floor decides when you started and stopped.
2. **Understand** - faster-whisper transcribes the utterance (Arabic by
   default, English works too).
3. **Answer** - a pluggable LLM backend streams the reply: any OpenAI-compatible
   API, or a deterministic offline backend that needs no key and no network.
4. **Speak** - edge-tts synthesises the reply with an Egyptian Arabic neural
   voice, clause by clause, so the first audio starts before the whole reply is
   ready.
5. **Animate** - the server analyses each clause of speech into a viseme track
   (loudness envelope plus spectral balance); the browser draws a layered 2D
   avatar on a canvas at 60 fps and drives its mouth from that track against the
   audio clock, while blinking, breathing, swaying and easing between emotions.

## The avatar

It is a drawn character, not a photo and not a 3D model: every part is a path
with its own gradient, layered back to front - back hair, body, ears, face with
light and shadow sides, eyes (sclera, iris with a rim, pupil, two catchlights,
upper lid with a lash line, lower lid, crease), brows, nose, mouth, fringe,
sideburns and a shine across the crown.

| what moves | how |
|---|---|
| mouth | viseme track from the audio: openness, width, rounding, with teeth and tongue inside the opening |
| eyes | blink on a jittered 2-5 s schedule, closing in 110-160 ms with a fast close and a slower open |
| head | breathing (4.4 s cycle), a slow sway, a small spring nod when speech starts, tilt per emotion |
| gaze | slow drift, and different behaviour while listening (up, attentive) and thinking (away, down) |
| expression | five emotions ease in over 220 ms: brows, smile, eye opening, blush, and the accent colour of the speaking ring |

The renderer lives in `src/voice_assistant/static/avatar.js` and the motion in
`face-engine.js`. Both run unchanged in the browser and in Node, which is how
the demo video and the screenshots are produced: they are the page's own code.

Measured cost of drawing a frame at 640x640 (Node, same Skia-class renderer):
**0.5 ms mean, 0.98 ms p95** (`reports/face_benchmark.json`). In the browser the
page reports **60 fps and 0.3 ms of drawing per frame** - it is running at the
display's refresh rate with room to spare.

## Latency

Measured, not estimated. `reports/latency.md` has the table; the headline from
the measured runs (one CPU core, offline reply backend):

| stage | what it covers | measured |
|---|---|---|
| STT | end of speech -> transcript | 1.0 s (faster-whisper `base`, RTF ~0.42) |
| LLM first token | transcript -> first reply token | under 1 ms (offline backend); network-bound with a hosted model |
| TTS first audio | clause text -> first MP3 chunk | 0.5-0.9 s (edge-tts) |
| **end to end** | end of speech -> first assistant audio | **1.5 s typed / 2.8 s spoken (mean of 6 and 3 turns)** |
| face | draw one 640x640 frame | 0.3-0.5 ms |

## What was tested, and what was not

Built on a headless Linux machine with **no microphone and no speakers**:

| check | result |
|---|---|
| Automated test suite (no mic, no display, no network) | **101 passed** |
| Speech recognition on 14 Arabic/English utterances | WER 63.1% Arabic, CER 29.6% (`base`) - `reports/stt_eval.md` |
| Whole pipeline on recorded Arabic audio | 3 turns, real transcripts, replies, audio - `reports/demo.json` |
| Avatar stills: idle, happy, thinking, surprised, a blink, mid-speech | `reports/face_*.png` |
| Avatar driven by a real synthesised line | `reports/face_speaking.png` (the frame where the mouth is widest open in that line) |
| Demo video from the real pipeline | `reports/demo.mp4` |
| Frame cost | 0.5 ms mean in Node, 60 fps and 0.3 ms in the browser |
| The web app in a real browser (headless Chrome) | typed turn end to end, captured mid-reply - `reports/ui_browser.png` |
| **Live microphone capture, real speakers, Windows** | **not tested** - no microphone, no audio device, no Windows here |
| A real hosted LLM | **not tested** - no API key here; the streaming client is tested against a local fake OpenAI server |

The microphone path is the part to check on a laptop: the browser asks for
permission, the audio worklet streams 16-bit PCM, and the server's VAD decides
the utterance boundaries. Everything downstream of the microphone was run here
on recorded audio.

## Install (Windows)

1. Install Python 3.10-3.12 from python.org, tick **Add Python to PATH**.
2. In VS Code, open the folder and use a PowerShell terminal:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

   Call `.venv\Scripts\python` directly instead of activating: on a default
   Windows install the activation script is blocked by the PowerShell execution
   policy.

3. Let the browser use the microphone: **Settings > Privacy & security >
   Microphone > Let desktop apps access your microphone**, and allow the site
   when Chrome asks.

4. Run it:

   ```powershell
   .venv\Scripts\python app.py --warmup --open
   ```

   It opens `http://127.0.0.1:8000`. The first run downloads the
   speech-recognition model (~75 MB for `base`) into `models/`.

## Run

```powershell
# the web app (mic + avatar + voice)
.venv\Scripts\python app.py

# one turn from the command line, no browser and no microphone
.venv\Scripts\python -m voice_assistant.headless --text "السلام عليكم"
.venv\Scripts\python -m voice_assistant.headless --audio path\to\clip.wav

# reproduce the numbers
.venv\Scripts\python scripts/eval_stt.py
.venv\Scripts\python scripts/eval_latency.py
.venv\Scripts\python scripts/make_demo.py      # pipeline -> out/demo/manifest.json + wav

# the avatar on its own (needs Node 18+ once: npm install)
node scripts/render_face.mjs stills            # reports/face_*.png
node scripts/render_face.mjs fps               # frame cost
node scripts/render_face.mjs video             # reports/demo.mp4

# tests
.venv\Scripts\python -m pytest
```

Opening `http://127.0.0.1:8000/?say=السلام%20عليكم` sends that text once, which
is handy for checking the whole chain without a microphone.

## Using a real LLM

The offline backend handles a handful of intents and says so. To let it talk
about anything, point it at any OpenAI-compatible endpoint:

```powershell
$env:OPENAI_API_KEY = "sk-..."
.venv\Scripts\python app.py --set llm.backend=openai --set llm.model=gpt-4o-mini
```

`configs/config.yaml` holds every knob: model size, voice, VAD margins, frame
rate, and the system prompt that asks the model to end each reply with an
emotion tag.

## How the latency is kept short

- **Greedy decoding** (`beam_size: 1`) and int8 weights: recognition runs at
  about 0.4x real time on one core here.
- **Clause streaming**: the reply is split at sentence boundaries as it is
  generated and each clause is synthesised in a worker thread while the next one
  is still being written.
- **The mouth follows the audio clock**: the browser starts a clause's viseme
  track when that buffer actually begins playing, so the animation cannot drift
  away from the sound, and the server never streams video frames.

## Layout

```
app.py                       run the web app
src/voice_assistant/
  audio.py                   loading, resampling, framing, envelopes
  vad.py                     energy VAD with an adaptive noise floor
  stt.py                     faster-whisper wrapper (+ scripted stand-in for tests)
  llm.py                     OpenAI-compatible client + offline backend
  emotion.py                 emotion tags, streaming tag stripper
  tts.py                     edge-tts streaming synthesis, clause splitting
  lipsync.py                 waveform -> mouth openness and shape
  pipeline.py                one turn, every stage timed
  server.py                  FastAPI + WebSocket app
  headless.py                one turn from the command line
  static/avatar.js           the character: every layer, drawn with paths and gradients
  static/face-engine.js      blinking, breathing, sway, springs, emotion easing
  static/app.js              the page: microphone, playback, the render loop
  static/pcm-worklet.js      microphone -> 16-bit PCM
configs/config.yaml          every setting
data/eval_utterances.json    the fixed recognition test set
scripts/                     evaluation, demo timeline, avatar renderer
reports/                     measured numbers, model card, stills, demo video
tests/                       101 tests, none of which need a microphone
```

## Licence

MIT. The speech model is downloaded from Hugging Face at runtime; the voice is
Microsoft's edge-tts service; neither is redistributed here.
