# Evaluation: what was run, and what it showed

Everything below was produced on this machine: one CPU core, no microphone, no
speakers, no display, no GPU. Numbers come from the scripts in `scripts/` and
are stored as JSON next to this file.

## 1. Automated tests

```
python -m pytest
120 passed
```

No test needs a microphone, a speaker, a display or a network connection: the
recognition stage is replaced by a scripted transcript, synthesis by a silent
stand-in, and the LLM by the offline backend. The browser protocol is tested
over a real WebSocket against a real uvicorn server.

Coverage by area: audio primitives, Arabic text normalisation and WER, the VAD,
emotion tagging and stream stripping, the offline intents and the arithmetic
parser, the SSE client against a fake OpenAI server, clause splitting, lip sync,
the face renderer (pixels, not just shapes), the animator, the latency recorder,
configuration, the pipeline (including both failure paths) and the web app.

## 2. Speech recognition accuracy

`python scripts/eval_stt.py` - 14 utterances, spoken by neural voices, 16 kHz
mono, word error rate after Arabic normalisation (see `reports/stt_eval.md`).

| model | Arabic WER | all WER | CER | mean latency | RTF |
|---|---:|---:|---:|---:|---:|
| tiny | 84.7% | 76.2% | 36.5% | 708 ms | 0.236 |
| base | 63.1% | 57.7% | 29.6% | 2061 ms | 0.705 |

What the errors look like, honestly: greetings and names come through, numbers
and dialect words do not. `"احسب سبعتاشر زائد خمسة وعشرين"` came back as
`"وحسب سبيتاش الزائد 510"` with `base`; `"اسمي عمر"` was perfect. The character
error rate being roughly half the word error rate is the signature of spelling
variance rather than misunderstanding: `"النهاردة"` recognised as `"النهارد"` is
one word wrong and one letter wrong.

The audio is synthetic and clean, so this is an upper bound on what a real
microphone in a real room will give.

## 3. End-to-end turns on recorded audio

`python scripts/make_demo.py` - three turns, each one a real WAV file through
the real recogniser, the real backend, the real voice and the real face:

| turn | heard | replied | emotion | end-to-end |
|---|---|---|---|---|
| 1 | السلام عليكم. ازيك النهارد. | أهلاً بيك. أنا سامعك، اتكلم براحتك. | happy | 1877 ms |
| 2 | عايز أعرف الساعة تكند الوقتي. | الساعة دلوقتي 1:54 بالليل. | neutral | 3146 ms |
| 3 | سكرا مع السلامة. | مع السلامة، لو احتجتني أنا هنا. | sad | 2474 ms |

The video (`reports/demo.mp4`, 36.2 s, 1085 frames at 30 fps) uses those
measured latencies as the gap between the end of each user turn and the start of
the reply. It is not a mock-up: the face you see is rendered from the audio you
hear.

Turn 2 is the slowest because the reply contains a clock reading that edge-tts
takes longer to synthesise; the spread between turns is synthesis, not
recognition.

## 4. The browser

The page was loaded in headless Chrome against the running server, a message was
typed, and the screenshot in `reports/ui_browser.png` was captured mid-reply:
transcript, reply with its emotion chip, the face in `SPEAKING` with its mouth
open, and the latency chips reading STT 0 ms, LLM first token 0 ms, TTS first
audio 508 ms, first audio 912 ms.

What that does **not** prove: microphone capture. Headless Chrome has no
microphone here, so the capture path (worklet -> 16-bit PCM -> WebSocket -> VAD)
is covered by unit tests and by the server-side VAD tests, not by a live
recording.

## 5. Rendering cost

| operation | time |
|---|---|
| face frame, 480x480, first call (builds the static layers) | ~200 ms |
| face frame, 480x480, steady state | 11 ms |
| JPEG encode, quality 78 | ~3 ms |
| lip-sync analysis of a 4 s clause | ~15 ms |

At 30 fps the renderer uses about a third of one core, which is why the frame
rate is capped at 30 while speaking and 12 while idle.

## 6. What a reviewer should try on a real machine

1. `python app.py --warmup --open`, allow the microphone, and check that the VAD
   closes the utterance when you stop talking (the face goes to `thinking`).
2. Speak in a room with background noise: the adaptive floor should keep it from
   triggering, and the `vad.start_margin_db` / `hangover_ms` settings are the
   knobs if it does not.
3. Listen for the gap between your last word and the first syllable of the
   reply; the latency chips show the same number the server measured.
4. Try `--set llm.backend=openai` with a key and compare the reply latency: that
   is where a hosted model's time-to-first-token shows up.
