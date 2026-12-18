# Speech recognition accuracy

14 utterances, synthesised with edge-tts neural voices, 16 kHz mono.
Word error rate after Arabic normalisation. RTF = transcription time / audio duration.

| model | Arabic WER | all WER | CER | mean latency | RTF | load |
|---|---:|---:|---:|---:|---:|---:|
| tiny | 84.7% | 76.2% | 36.5% | 708 ms | 0.236 | 510 ms |
| base | 63.1% | 57.7% | 29.6% | 2061 ms | 0.705 | 610 ms |

Per-utterance hypotheses are in `reports/stt_eval.json`.
