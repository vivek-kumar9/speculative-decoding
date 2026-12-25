"""Timing functions and per-run metrics for the benchmark.

* ``sync(device)`` before and after every timed region. CUDA kernel launches are async,
  so without it the clock measures queueing time. :func:`time_region` does this.
* ``torch.inference_mode()`` around generation. The decoders use the decorator.
* Warmup iterations are discarded (CUDA context, autotuning, allocator).
* Median and IQR over repeats, not the mean, because one slow iteration on a shared
  Colab GPU would pull the mean.

Numbers from anything but CUDA are not publishable. The benchmark saves ``publishable``
from :func:`specdec.device.is_publishable`.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .device import sync


@dataclass
class Timing:
    """Median and IQR of a timed quantity over repeats, in seconds."""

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
    """Run ``fn`` and return (result, wall_seconds), with a device sync on both ends.

    The first sync makes sure earlier async work isn't charged to this region. The
    second makes sure this region's work has finished before the clock stops.
    """
    sync(device)
    t0 = time.perf_counter()
    result = fn()
    sync(device)
    return result, time.perf_counter() - t0


def _primed_ids(input_ids, prime_len: int, batch_size: int):
    """Build ``(batch_size, prime_len)`` real token ids from any id source.

    Forward cost doesn't depend on which tokens are used, so the given ids are repeated
    up to the length needed.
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
    """Measure c: the cost of one cached single-token decode step, draft vs target.

    This is what ``c`` means in the Leviathan speedup formula. In each iteration the
    draft does gamma of these steps and the target does one verify pass. Timing a
    prefill with ``use_cache=False`` at batch 1 mostly measures launch overhead, which
    pushes c towards 1 and makes the predicted speedup too low.

    How it is measured:
      * ``use_cache=True``, since a decode step reads the KV cache.
      * One new token on top of a primed cache.
      * The cache is primed to ``prime_len`` tokens (default 64). Forward cost grows with cache length, so length 0 would measure the cheapest possible step. 64 is a realistic mid-generation length for these prompts. The cache is cropped back to ``prime_len`` after each step, so every repeat times the same length.
      * ``batch_size`` is the batch size in use. Call once per B to get c(B). As B grows, the forward pass goes from launch-bound (c near 1) towards compute-bound (c near the ~0.17 FLOP ratio of 0.5B/3B). If c(B) falls with B, the value at B=1 was launch-bound.

    The theory vs measured plot (Phase 6) needs c(B) and not a single value.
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
        # Alternate draft and target, so clock drift on a shared GPU affects both the
        # same way.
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
                "forward on a cache primed to prime_len tokens, the marginal decode-step "
                "cost the speedup formula's c denotes, not a prefill over the whole prompt. "
                "Interleaved so GPU clock drift is common-mode. At B=1 this is launch-bound; "
                "measure c(B) to watch it fall toward the FLOP ratio as B grows.",
    }
