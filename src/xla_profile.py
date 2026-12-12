from collections.abc import Callable
import math
from statistics import median
from time import perf_counter

from src.runtime import RuntimeContext, sync_device


_METRIC_NAMES = ("CompileTime", "TransferFromDeviceTime")


def _metric_totals() -> dict[str, tuple[int, float] | None]:
    from torch_xla.debug import metrics

    totals = {}
    for name in _METRIC_NAMES:
        data = metrics.metric_data(name)
        totals[name] = (int(data[0]), float(data[1])) if data is not None else None
    return totals


def _metric_deltas(before, after) -> dict:
    deltas = {}
    for name in _METRIC_NAMES:
        start_count, start_ns = before[name] or (0, 0.0)
        end_count, end_ns = after[name] or (0, 0.0)
        samples, elapsed_ns = end_count - start_count, end_ns - start_ns
        reset = samples < 0 or elapsed_ns < 0
        deltas[name] = {
            "available": (before[name] is not None or after[name] is not None) and not reset,
            "samples": None if reset else samples,
            # XLA TimedSection adds nanosecond durations to the metric accumulator.
            "total_ms": None if reset else elapsed_ns / 1_000_000,
        }
    return deltas


class XLAProfile:
    """Measure a bounded window of optimizer attempts after local warmup."""

    def __init__(self, warmup_steps: int, steps: int, rt: RuntimeContext, count_updates: Callable[[], int]):
        if rt.device_type != "xla" or type(warmup_steps) is not int or type(steps) is not int or warmup_steps < 0 or steps < 1:
            raise ValueError("XLA profiling requires an XLA runtime, nonnegative warmup, and positive measured steps.")
        self.warmup_steps = warmup_steps
        self.steps = steps
        self.rt = rt
        self._attempt = 0
        self._measured = 0
        self._count_updates = count_updates
        self._initial_updates = 0
        self._successful_updates = 0
        self._step_start = None
        self._window_start = None
        self._window_wall = None
        self._training_wall = 0.0
        self._grad_norm_reads_ms = []
        self._metrics_before = None
        self._metrics_delta = None

    def begin_step(self) -> None:
        self._attempt += 1
        if not self.warmup_steps < self._attempt <= self.warmup_steps + self.steps:
            return
        if self._window_start is None:
            # Exclude pending warmup work and snapshot counters after draining it.
            sync_device(self.rt)
            self._initial_updates = self._count_updates()
            self._metrics_before = _metric_totals()
            self._window_start = self._step_start = perf_counter()
        else:
            self._step_start = perf_counter()

    def float_grad_norm(self, grad_norm) -> float:
        if self._step_start is None:
            return float(grad_norm)
        start = perf_counter()
        value = float(grad_norm)
        self._grad_norm_reads_ms.append((perf_counter() - start) * 1000)
        return value

    def end_step(self, *, synchronize: bool = False) -> None:
        if self._step_start is None:
            return
        self._measured += 1
        if synchronize or self._measured == self.steps:
            # Include outstanding training work before validation or the end of the window.
            sync_device(self.rt)
        end = perf_counter()
        self._training_wall += end - self._step_start
        self._step_start = None
        if self._measured == self.steps:
            self._window_wall = end - self._window_start
            self._metrics_delta = _metric_deltas(self._metrics_before, _metric_totals())
            # Read the success counter only at the window boundaries, outside the timed region.
            self._successful_updates = self._count_updates() - self._initial_updates
            if not 0 <= self._successful_updates <= self._measured:
                raise ValueError("Unexpected optimizer update count in the profiling window.")

    def report(self, *, tokens_per_update: int) -> dict | None:
        """Return per-process measurements once the requested window completes."""
        if self._window_wall is None:
            return None
        values = sorted(self._grad_norm_reads_ms)
        skipped = self._measured - self._successful_updates
        effective_rate = tokens_per_update * self._successful_updates / self._training_wall
        return {
            "rank": self.rt.rank,
            "world_size": self.rt.world_size,
            "warmup_steps": self.warmup_steps,
            "requested_steps": self.steps,
            "measured_steps": self._measured,
            "successful_updates": self._successful_updates,
            "skipped_updates": skipped,
            "valid_for_comparison": skipped == 0,
            "effective_tokens_per_sec": effective_rate,
            "training_tokens_per_sec": effective_rate if skipped == 0 else None,
            "training_wall_ms": self._training_wall * 1000,
            "window_wall_ms": self._window_wall * 1000,
            "grad_norm_read_ms": {
                "count": len(values), "total": sum(values), "p50": median(values) if values else None,
                "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
            },
            "xla_metric_deltas": self._metrics_delta,
        }
