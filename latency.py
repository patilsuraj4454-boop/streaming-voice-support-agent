"""Per-stage latency measurement and reporting.

A voice assistant feels slow when the caller waits in silence, so each
stage of a turn is timed separately.  The profiler keeps the timings for
the current turn, renders them as a text waterfall, and accumulates
statistics across turns so a slow stage can be spotted over a whole
conversation rather than in a single lucky or unlucky turn.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageTiming:
    """How long one pipeline stage took, in milliseconds."""

    name: str
    milliseconds: float

    def as_tuple(self):
        return (self.name, round(self.milliseconds, 3))


@dataclass
class LatencyProfiler:
    """Times pipeline stages and summarises the results."""

    current: list = field(default_factory=list)
    history: list = field(default_factory=list)

    def reset_turn(self):
        """Start timing a new turn, keeping the accumulated history."""
        self.current = []

    def record(self, name, milliseconds):
        """Store one stage timing in both the turn and the history."""
        timing = StageTiming(name=name, milliseconds=float(milliseconds))
        self.current.append(timing)
        self.history.append(timing)
        return timing

    def measure(self, name, function, *args, **kwargs):
        """Run ``function``, time it under ``name`` and return its result."""
        started = time.perf_counter()
        result = function(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.record(name, elapsed_ms)
        return result

    @contextmanager
    def stage(self, name):
        """Time a block of code as one stage.

        Usage::

            with profiler.stage("nlu_tool"):
                reply = route(utterance)
        """
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.record(name, elapsed_ms)

    def as_tuples(self):
        """Return the current turn timings as ``(name, ms)`` tuples."""
        return [timing.as_tuple() for timing in self.current]

    def total_ms(self):
        """Total measured time for the current turn."""
        return sum(timing.milliseconds for timing in self.current)

    def slowest_stage(self):
        """Return the slowest stage of the current turn, or None."""
        if not self.current:
            return None
        return max(self.current, key=lambda timing: timing.milliseconds)

    def statistics(self):
        """Aggregate count, total, average and maximum per stage name.

        Statistics cover every turn since the profiler was created, which
        makes them more meaningful than a single turn's numbers.
        """
        grouped = {}
        for timing in self.history:
            grouped.setdefault(timing.name, []).append(timing.milliseconds)
        summary = {}
        for name, values in grouped.items():
            summary[name] = {
                "count": len(values),
                "total_ms": round(sum(values), 3),
                "average_ms": round(sum(values) / len(values), 3),
                "max_ms": round(max(values), 3),
                "min_ms": round(min(values), 3),
            }
        return summary

    def waterfall(self, width=40):
        """Render the current turn as a text bar chart.

        Each bar is proportional to that stage's share of the turn, so the
        dominant stage is visible at a glance even when every stage is
        only a fraction of a millisecond.
        """
        total = self.total_ms() or 1.0
        lines = []
        for timing in self.current:
            share = timing.milliseconds / total
            bar = "#" * max(1, int(share * width))
            lines.append(
                "{:<12} {:8.3f} ms {}".format(timing.name, timing.milliseconds, bar)
            )
        lines.append("{:<12} {:8.3f} ms".format("total", self.total_ms()))
        return "\n".join(lines)
