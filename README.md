# Animated voice assistant

Talk to it in Egyptian Arabic and it answers out loud, with a face that moves
while it speaks: the mouth follows the audio, the eyes blink, and the emotion of
the reply shows on the face. Speech recognition, the reply, the voice and the
animation are four separate stages that stream into each other, and every one of
them is timed.

![The assistant speaking](reports/demo_still.png)

*A frame from `reports/demo.mp4`: the real renderer, driven by the real speech
audio, in the middle of a reply.*

## What it does

1. **Listen** - the browser streams microphone audio to the local server; an
   energy VAD with an adaptive noise floor decides when you started and stopped
   talking.
2. **Understand** - faster-whisper transcribes the utterance (Arabic by
   default, English works too).
3. **Answer** - a pluggable LLM backend streams the reply: either any
   OpenAI-compatible API, or a deterministic offline backend that needs no key
   and no network.
4. **Speak** - edge-tts synthesises the reply with an Egyptian Arabic neural
   voice, clause by clause, so the first audio starts before the whole reply is
   ready.
5. **Animate** - the lip-sync is computed from the synthesised waveform (loudness
   envelope plus spectral balance), the emotion is carried by an `[[emotion:...]]`
   tag the LLM appends, and a parametric face renderer draws it at 30 fps.

## Latency

Measured, not estimated. `reports/latency.md` has the table; the headline from
the demo run (one CPU core, offline reply backend):

| stage | what it covers | measured |
|---|---|---|
| STT | end of speech -> transcript | 1.0-1.5 s (faster-whisper `base`, RTF 0.70) |
| LLM first token | transcript -> first reply token | under 1 ms (offline backend); network-bound with a hosted model |
| TTS first audio | clause text -> first MP3 chunk | 0.5-0.9 s (edge-tts) |
| **end to end** | end of speech -> first assistant audio | **1.5 s typed / 2.8 s spoken (mean of 6 and 3 turns)** |

The spoken figure includes recognition; the typed figure is the same pipeline
without the microphone stage, which is why the browser read-out shows both.

## What was tested, and what was not

This was built on a headless Linux machine with **no microphone and no
speakers**, so the honest split matters more than usual:

| check | result |
|---|---|
| Automated test suite (no mic, no display, no network) | **120 passed** |
| Speech recognition on 14 Arabic/English utterances | WER 63.1% Arabic, CER 29.6% (`base`) - see `reports/stt_eval.md` |
| Whole pipeline on recorded Arabic audio files | 3 turns, real transcripts, real replies, real audio - `reports/demo.json` |
| Lip sync from a real synthesised audio file | mouth opens with the envelope, closes in the gaps - `reports/demo.mp4` |
| Face rendering | 11 ms per 480x480 frame on one CPU core (~90 fps of headroom) |
| The web app in a real browser (headless Chrome) | typed turn end to end: transcript, reply, emotion, face stream, latency chips - `reports/ui_browser.png` |
| **Live microphone capture, real speakers, Windows** | **not tested** - no microphone, no audio device, no Windows here |
| A real hosted LLM | **not tested** - no API key on this machine; the streaming client is tested against a local fake OpenAI server |

The microphone path is the part you have to check on your laptop: the browser
asks for permission, the audio worklet streams 16-bit PCM, and the server's VAD
decides the utterance boundaries. Everything downstream of the microphone was
run here on recorded audio.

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
# the web app (mic + face + voice)
.venv\Scripts\python app.py

# one turn from the command line, no browser and no microphone
.venv\Scripts\python -m voice_assistant.headless --text "السلام عليكم"
.venv\Scripts\python -m voice_assistant.headless --audio path\to\clip.wav

# reproduce the numbers
.venv\Scripts\python scripts/eval_stt.py
.venv\Scripts\python scripts/eval_latency.py
.venv\Scripts\python scripts/make_demo.py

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

`configs/config.yaml` holds every knob: model size, voice, VAD margins, face
size, frame rate, and the system prompt that asks the model to end each reply
with an emotion tag.

## How the latency is kept short

- **Greedy decoding** (`beam_size: 1`) and int8 CTranslate2 weights: the
  recognition model runs on the CPU in about 0.7x real time here.
- **Clause streaming**: the reply is split at sentence boundaries as it is
  generated, and each clause is synthesised in a worker thread while the next
  one is still being written. The first audio does not wait for the last word.
- **The face never blocks the audio**: frames are rendered on a worker thread
  and streamed as JPEG; playback is confirmed by the browser, which is what
  starts the mouth moving, so the animation follows the audio that is actually
  playing rather than a guess.

## Layout

```
app.py                     run the web app
src/voice_assistant/
  audio.py                 loading, resampling, framing, envelopes
  vad.py                   energy VAD with an adaptive noise floor
  stt.py                   faster-whisper wrapper (+ scripted stand-in for tests)
  llm.py                   OpenAI-compatible client + offline backend
  emotion.py               emotion tags, streaming tag stripper
  tts.py                   edge-tts streaming synthesis, clause splitting
  lipsync.py               waveform -> mouth openness and shape
  face.py                  the parametric face renderer
  animator.py              blinking, breathing, speech timeline
  pipeline.py              one turn, every stage timed
  server.py                FastAPI + WebSocket app
  headless.py              one turn from the command line
  static/                  the browser page, worklet and client
configs/config.yaml        every setting
data/eval_utterances.json  the fixed recognition test set
scripts/                   evaluation, demo video, setup checks
reports/                   measured numbers, model card, demo video
tests/                     120 tests, none of which need a microphone
```

## Licence

MIT. The speech model is downloaded from Hugging Face at runtime; the voice is
Microsoft's edge-tts service; neither is redistributed here.
