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


def _primed_ids(input_ids, prime_len: int, batch_size: int):
    """Build ``(batch_size, prime_len)`` real token ids from an arbitrary id source.

    The specific tokens are irrelevant to forward cost, so we just tile whatever real
    ids the caller has (a calibration prompt, or the batch's own input) up to length.
    """
    import torch

    flat = input_ids.reshape(-1)
    if flat.numel() < prime_len:
        flat = flat.repeat((prime_len // flat.numel()) + 1)
    row = flat[:prime_len].unsqueeze(0)
    return row.repeat(batch_size, 1)


def measure_cost_ratio(draft_model, target_model, input_ids, device,
                       warmup: int = 5, repeats: int = 20,
                       prime_len: int = 64, batch_size: int = 1) -> dict[str, Any]:
    """Measure c: cost of ONE cached single-token decode forward, draft vs target.

    This is what the Leviathan speedup formula's ``c`` actually denotes -- the marginal
    cost of a decode step *inside the loop* (the draft does gamma of these per iteration,
    the target one verify), NOT a prefill over the whole prompt. Measuring the prefill /
    ``use_cache=False`` / batch-1 forward lands in the most launch-overhead-dominated
    corner and inflates c toward 1, which makes the theory speedup curve pessimistic.

    Regime, made explicit:
      * ``use_cache=True`` -- a decode step reads a KV cache, it does not recompute it.
      * **single new token** on top of a primed cache -- the real per-step shape.
      * cache **primed to ``prime_len`` tokens** (default 64), NOT length 0. Per-forward
        cost grows with cache length (attention over the cache); length 0 measures the
        cheapest possible step, not a realistic mid-generation one. 64 is a realistic
        mid-generation length for these prompt/answer sizes. The primed cache is rolled
        back (``crop``) to ``prime_len`` after each timed step, so every repeat times a
        step at exactly the same cache length.
      * ``batch_size`` -- measure at the batch size in use. Call once per B to get c(B):
        as B grows the forward moves from launch-bound (c near 1) toward compute-bound
        (c toward the ~0.17 FLOP ratio of 0.5B/3B). A c(B) that falls with B is itself
        the finding -- it shows the B=1 headline value was launch-bound.

    c is a property of the loaded pair and hardware, measured not assumed; the
    theory-vs-measured plot (Phase 6) needs c(B), not one scalar.
    """
    import torch

    from .cache import KVCache

    ids = _primed_ids(input_ids, prime_len, batch_size).to(device)
    next_tok = ids[:, -1:]                                    # any in-vocab id; cost is token-independent
    mask_prime = torch.ones((batch_size, prime_len), dtype=torch.long, device=device)
    mask_step = torch.ones((batch_size, prime_len + 1), dtype=torch.long, device=device)

    def _prime(model) -> KVCache:
        cache = KVCache.empty()
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=mask_prime,
                  past_key_values=cache.cache, use_cache=True)
        return cache                                         # cache.length == prime_len

    def _decode_step(model, cache: KVCache) -> None:
        with torch.inference_mode():
            model(input_ids=next_tok, attention_mask=mask_step,
                  past_key_values=cache.cache, use_cache=True)

    draft_cache = _prime(draft_model)
    target_cache = _prime(target_model)

    draft_t, target_t, c_ratio = Timing(), Timing(), Timing()
    for i in range(warmup + repeats):
        # Interleave draft/target so shared-GPU clock drift is common-mode in the ratio.
        _, dt = time_region(device, lambda: _decode_step(draft_model, draft_cache))
        draft_cache.crop(prime_len)                          # roll back the token we just appended
        _, tt = time_region(device, lambda: _decode_step(target_model, target_cache))
        target_cache.crop(prime_len)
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
        "batch_size": batch_size,
        "prime_len": prime_len,
        "regime": f"cached single-token decode (use_cache=True), warmed, cache primed to {prime_len} tokens",
        "note": "c = per-repeat draft/target cost of ONE cached single-token decode "
                "forward on a cache primed to prime_len tokens -- the marginal decode-step "
                "cost the speedup formula's c denotes, NOT a prefill over the whole prompt. "
                "Interleaved so GPU clock drift is common-mode. At B=1 this is launch-bound; "
                "measure c(B) to watch it fall toward the FLOP ratio as B grows.",
    }
