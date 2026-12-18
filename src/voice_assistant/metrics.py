"""Latency measurement.

One recorder holds every timed stage of every turn; the reports and the
dashboard both read from it. Times are milliseconds, measured with
perf_counter around the real call, never estimated.
"""

from __future__ import annotations

import contextlib
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional


class Timer:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0


@contextlib.contextmanager
def timed(recorder: Optional["LatencyRecorder"], stage: str) -> Iterator[Timer]:
    timer = Timer()
    try:
        yield timer
    finally:
        if recorder is not None:
            recorder.add(stage, timer.elapsed_ms)


@dataclass
class StageStats:
    count: int
    mean: float
    p50: float
    p90: float
    p99: float
    minimum: float
    maximum: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "count": self.count,
            "mean": round(self.mean, 2),
            "p50": round(self.p50, 2),
            "p90": round(self.p90, 2),
            "p99": round(self.p99, 2),
            "min": round(self.minimum, 2),
            "max": round(self.maximum, 2),
        }


@dataclass
class LatencyRecorder:
    samples: Dict[str, List[float]] = field(default_factory=dict)
    turns: List[Dict[str, float]] = field(default_factory=list)

    def add(self, stage: str, ms: float) -> None:
        self.samples.setdefault(stage, []).append(float(ms))

    def record_turn(self, timings: Dict[str, float]) -> None:
        self.turns.append(dict(timings))

    def stages(self) -> List[str]:
        return list(self.samples.keys())

    def stats(self, stage: str) -> Optional[StageStats]:
        values = self.samples.get(stage) or []
        if not values:
            return None
        ordered = sorted(values)
        return StageStats(
            count=len(values),
            mean=statistics.fmean(values),
            p50=_percentile(ordered, 50),
            p90=_percentile(ordered, 90),
            p99=_percentile(ordered, 99),
            minimum=ordered[0],
            maximum=ordered[-1],
        )

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {stage: self.stats(stage).as_dict() for stage in self.stages() if self.stats(stage)}

    def to_json(self, path: str) -> None:
        payload = {"stages": self.summary(), "turns": self.turns}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def markdown_table(self, order: Optional[List[str]] = None) -> str:
        stages = order or self.stages()
        lines = ["| stage | n | mean | p50 | p90 | max |", "|---|---:|---:|---:|---:|---:|"]
        for stage in stages:
            stats = self.stats(stage)
            if stats is None:
                continue
            lines.append(
                f"| {stage} | {stats.count} | {stats.mean:.0f} ms | {stats.p50:.0f} ms | {stats.p90:.0f} ms | {stats.maximum:.0f} ms |"
            )
        return "\n".join(lines)


def _percentile(ordered: List[float], pct: float) -> float:
    """Linear-interpolated percentile on an already sorted list."""
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (pct / 100.0)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def summarize(values: List[float]) -> Dict[str, float]:
    """Standalone summary, used by the evaluation scripts."""
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 2),
        "p50": round(_percentile(ordered, 50), 2),
        "p90": round(_percentile(ordered, 90), 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }
