# Model card: animated voice assistant

## What this is

A local voice assistant that answers out loud with an animated face. It is a
pipeline of four components rather than one model, and each one is replaceable:

| stage | component | where it runs |
|---|---|---|
| speech recognition | faster-whisper `base`, int8, greedy | CPU |
| reply generation | offline rule-based backend, or any OpenAI-compatible chat model | CPU / network |
| speech synthesis | edge-tts `ar-EG-SalmaNeural` (Egyptian Arabic) | network |
| lip sync | envelope + spectral balance from the synthesised audio | CPU |
| face | layered 2D avatar, canvas paths and gradients | browser (and Node for stills/video) |

## Intended use

A demonstration of a low-latency spoken interface in Egyptian Arabic, and a
base to build on: the stages are separate modules with narrow interfaces, so a
different recogniser, LLM or voice can be dropped in without touching the rest.

## Not intended for

- Anything where a wrong answer is costly: the offline backend is a rule set,
  not a language model, and it says so when it does not understand.
- Unattended operation. It is a local demo on `127.0.0.1`, with no
  authentication, no rate limiting and no multi-user separation.
- Privacy-sensitive speech. Audio goes to the local server; the reply text goes
  to Microsoft's edge-tts service to be spoken. Nothing else leaves the machine
  in the default configuration.

## Measured behaviour

Speech recognition, 14 utterances, neural-voice audio, 16 kHz mono
(`reports/stt_eval.md`):

| model | Arabic WER | all WER | CER | mean latency | RTF |
|---|---:|---:|---:|---:|---:|
| tiny | 84.7% | 76.2% | 36.5% | 708 ms | 0.236 |
| base | 63.1% | 57.7% | 29.6% | 2061 ms | 0.705 |
| small | - | - | - | 3091 ms (5-utterance check) | - |

`base` is the default: `small` was slower and did not reliably improve the
transcript on this dialect.

The word error rate is high, and it is the weakest part of the system. Two
things inflate it: Egyptian colloquial speech is far from Whisper's training
distribution, and Arabic orthography varies (the same word spelled with a
different final letter counts as an error even when the meaning is identical,
which is why the character error rate is about half the word error rate). The
practical upgrade is a larger model on a GPU (`large-v3-turbo`) or a recogniser
fine-tuned on Egyptian Arabic; the interface in `stt.py` is three methods.

Latency, one CPU core, offline backend (`reports/latency.md`): the end-to-end
time from the end of speech to the first assistant audio was 1.9-3.1 s for
spoken turns, and 0.9 s for a typed turn (no recognition). The stage that
dominates is recognition, then synthesis; reply generation is under a
millisecond offline and is dominated by network time for a hosted model.

## Emotion

The reply carries one of five emotions (`neutral`, `happy`, `thinking`,
`surprised`, `sad`). The hosted backend is asked to append an
`[[emotion:...]]` tag; the offline backend assigns one by intent. The tag is
stripped from the text before it is spoken or shown, and a streaming stripper
makes sure a half-arrived tag never appears on screen. If a backend forgets the
tag, a small keyword heuristic guesses one; the default is `neutral`.

The emotion changes brows, smile, eye opening, blush and the accent colour of
the speaking ring, easing in over 220 ms rather than snapping. It does not
change the voice: edge-tts has one voice per locale here, and prosody control
(SSML style) was not used.

The face is a drawn character - paths with gradients, layered back to front -
not a photograph and not a 3D model. That choice is what keeps it at 0.3-0.5 ms
per frame on a CPU: no texture uploads, no mesh, no inference. The trade-off is
that it cannot reproduce a specific person's likeness, and it is stylised rather
than photoreal.

## Lip sync

Not phoneme recognition. Two numbers are taken from the waveform per frame: the
loudness envelope, normalised against the clip's own peak with a 35 dB range,
smoothed with a fast attack and a slower release; and the balance of low against
high spectral energy, which rounds or spreads the lips. The renderer turns those
three numbers into a mouth shape with a cupid's bow, teeth and tongue, and the
browser samples the track against its own audio clock, so the mouth cannot drift
from the sound. It is honest about what it is: no viseme classifier, no forced
alignment, and the shape for a given sound is a plausible blend rather than the
measured viseme.

## Limits and failure modes

- **No microphone test.** The capture path (browser worklet -> WebSocket -> VAD)
  has not been run with a real microphone on a real machine. Everything after
  the microphone was exercised on recorded audio.
- **Arabic recognition quality** is the main weakness, as above.
- **TTS needs a network.** edge-tts is a hosted service; without a connection
  the assistant still answers in text but stays silent. `tts.backend: null`
  is the offline stand-in used by the tests.
- **One speaker at a time.** The VAD closes an utterance after 450 ms of
  silence; interruptions while it is speaking are not handled, and the face
  does not stop talking if you start.
- **No barge-in, no wake word.** You press a button to talk.
- **English is second class.** It works end to end (recognition, reply, an
  English voice) but the offline backend answers English with one canned reply.

## Data and services

- No training data is included or needed; no model is fine-tuned here.
- The recognition model is downloaded from Hugging Face on first use.
- The voice is Microsoft's edge-tts endpoint. Reply text is sent to it.
- The evaluation utterances in `data/eval_utterances.json` are written for this
  project and spoken by a neural voice; no human recordings are redistributed.
