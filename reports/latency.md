# Latency

6 typed turns and 3 spoken turns, base recognition, ar-EG-SalmaNeural, offline replies. One CPU core, no GPU.

All times in milliseconds, measured with `perf_counter` around the real call.

| measurement | n | mean | p50 | max |
|---|---:|---:|---:|---:|
| typed turn: text -> first audio | 6 | 1532 | 1592 | 1995 |
| spoken turn: end of speech -> first audio | 3 | 2844 | 2618 | 3721 |
| speech recognition | 3 | 1020 | 1017 | 1044 |
| reply audio duration (for scale) | 6 | 5180 | 4716 | 10320 |
| recognition real-time factor | 3 | 0.42 | 0.41 | 0.44 |

## Per-turn detail

| turn | stt | llm first token | llm stream | first audio | total | audio length |
|---|---:|---:|---:|---:|---:|---:|
| typed | 0 | 0 | 0 | 899 | 899 | 5544 |
| typed | 0 | 0 | 0 | 1242 | 1242 | 5088 |
| typed | 0 | 0 | 0 | 1772 | 1772 | 2976 |
| typed | 0 | 0 | 0 | 1413 | 1413 | 4344 |
| typed | 0 | 0 | 0 | 1995 | 3027 | 10320 |
| typed | 0 | 0 | 0 | 1872 | 1872 | 2808 |
| spoken | 1044 | 0 | 0 | 3721 | 3721 | 6216 |
| spoken | 1017 | 0 | 0 | 2618 | 2618 | 4968 |
| spoken | 999 | 0 | 0 | 2194 | 2194 | 6048 |

Notes:

- The typed path skips recognition, so its end-to-end time is synthesis-bound.
- The spoken path adds recognition, which is the largest single stage here.
- With a hosted LLM the first-token column becomes network-bound; the offline
  backend answers in under a millisecond.
- These numbers are for one CPU core. The recogniser is the stage that gains most
  from more threads, and `stt.cpu_threads: 1` can be raised on a laptop.
