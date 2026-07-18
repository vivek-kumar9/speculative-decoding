"""Timing primitives and per-run metrics for the benchmark harness.

Timing correctness matters as much as algorithm correctness. The rules, enforced here
so a caller cannot forget them:

* ``sync(device)`` before AND after every timed region. CUDA kernel launches are
  async, so a timed region without synchronisation measures enqueue time, not compute
  time. :func:`time_region` wraps this.
* ``torch.inference_mode()`` around generation (callers pass already-inference-mode
  callables; the decoders use the decorator).
* Warmup iterations are discarded (CUDA context init, autotuning, allocator warmup).
* Report median and IQR over repeats, never the mean -- a single slow iteration from a
  shared Colab GPU would drag the mean.

None of these produce a publishable number off CUDA; the harness stamps
``publishable`` from :func:`specdec.device.is_publishable`.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .device import sync


@dataclass
class Timing:
    """Median + IQR of a timed quantity over repeats (seconds)."""

    samples: list[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.samples.append(seconds)

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else float("nan")

    @property
    def iqr(self) -> float:
        if len(self.samples) < 4:
            return float("nan")
        s = sorted(self.samples)
        q1 = s[len(s) // 4]
        q3 = s[(3 * len(s)) // 4]
        return q3 - q1

    def percentile(self, p: float) -> float:
        if not self.samples:
            return float("nan")
        s = sorted(self.samples)
        idx = min(int(p / 100 * len(s)), len(s) - 1)
        return s[idx]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": len(self.samples),
            "median_s": self.median,
            "iqr_s": self.iqr,
            "p50_s": self.percentile(50),
            "p90_s": self.percentile(90),
            "p99_s": self.percentile(99),
        }


def time_region(device, fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run ``fn`` and return (result, wall_seconds) with device sync on both ends.

    The sync BEFORE the start time ensures prior async work has drained and is not
    charged to this region; the sync after ensures this region's work has completed
    before the clock stops. Without both, the number is meaningless on CUDA.
    """
    sync(device)
    t0 = time.perf_counter()
    result = fn()
    sync(device)
    return result, time.perf_counter() - t0


def measure_cost_ratio(draft_model, target_model, input_ids, device,
                       warmup: int = 5, repeats: int = 20) -> dict[str, Any]:
    """Measure c: the ratio of one draft forward pass to one target forward pass.

    c is a property of the loaded pair and hardware, NOT an assumption from parameter
    counts -- the theory-vs-measured speedup plot (Phase 6) needs the measured value.
    A single-token forward for each model, warmed up then timed, median-of-repeats.
    """
    import torch

    def _fwd(model):
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)

    draft_t, target_t, c_ratio = Timing(), Timing(), Timing()
    for i in range(warmup + repeats):
        # Interleave draft/target so shared-GPU clock drift is common-mode in the ratio.
        _, dt = time_region(device, lambda: _fwd(draft_model))
        _, tt = time_region(device, lambda: _fwd(target_model))
        if i >= warmup:
            draft_t.add(dt)
            target_t.add(tt)
            c_ratio.add(dt / tt if tt else float("nan"))
    return {
        "c_measured": c_ratio.median,          # median of per-repeat draft/target ratios
        "c_iqr": c_ratio.iqr,
        "c_p90": c_ratio.percentile(90),
        "draft_forward_median_s": draft_t.median,
        "target_forward_median_s": target_t.median,
        "note": "c = per-repeat draft/target single-forward cost ratio, median +/- IQR, "
                "measured not assumed. Interleaved so GPU clock drift is common-mode.",
    }
