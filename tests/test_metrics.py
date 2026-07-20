"""Timing primitives -- exact/deterministic, so they live in the Mac gate.

These do not measure anything publishable (that needs CUDA); they check that the
aggregation and the sync-wrapped timing behave correctly, so a real Colab run can be
trusted to report median/IQR rather than a mean dragged by one slow shared-GPU
iteration.
"""

from __future__ import annotations

import pytest
import torch

from specdec.metrics import Timing, measure_cost_ratio, time_region


def test_timing_median_and_iqr() -> None:
    t = Timing()
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        t.add(v)
    assert t.median == 4.5
    # IQR uses the quartile indices; positive and bounded by the range.
    assert 0 < t.iqr <= 7.0
    d = t.to_dict()
    assert d["n"] == 8 and d["p90_s"] >= d["p50_s"]


def test_timing_reports_median_not_mean() -> None:
    """One huge outlier must not move the median much -- the whole point of median."""
    t = Timing()
    for v in [1.0] * 20 + [1000.0]:      # one slow shared-GPU iteration
        t.add(v)
    assert t.median == 1.0               # mean would be ~48
    assert abs(sum(t.samples) / len(t.samples) - 1.0) > 40   # confirm the mean is wrecked


def test_time_region_returns_result_and_positive_time() -> None:
    out, secs = time_region("cpu", lambda: sum(range(1000)))
    assert out == 499500
    assert secs >= 0.0


def test_time_region_syncs_are_noops_on_cpu() -> None:
    # Must not raise; CPU sync is a no-op (work is already synchronous).
    _, _ = time_region(torch.device("cpu"), lambda: torch.randn(10))


@pytest.mark.needs_model
def test_measure_cost_ratio_decode_regime_primed_cache() -> None:
    """c is a positive ratio measured in the DECODE regime on a cache primed (not len 0).

    The rewrite measures a *cached single-token* forward on a cache primed to prime_len
    tokens -- the marginal decode-step cost the speedup formula's c denotes, not a
    prefill. That needs a real model whose forward populates a real KV cache (a fake stub
    cannot), so this is a needs_model test on gpt2.

    Successful completion is itself the priming proof (the correctness check the user
    asked for): measure_cost_ratio crops the cache back to prime_len after every step,
    and KVCache.crop RAISES if the cache holds fewer than prime_len. So a clean return at
    prime_len=16 means the cache genuinely held >=16 -- the cost reflects a
    mid-generation step, not the cheapest length-0 one.
    """
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
    ids = tok("the quick brown fox jumps over the lazy dog", return_tensors="pt").input_ids

    res = measure_cost_ratio(model, model, ids, "cpu", warmup=1, repeats=3,
                             prime_len=16, batch_size=1)
    assert res["c_measured"] > 0
    # draft and target are the SAME model here, so the ratio must sit around 1.
    assert 0.5 < res["c_measured"] < 2.0
    assert "draft_forward_median_s" in res and "target_forward_median_s" in res
    assert res["prime_len"] == 16 and res["batch_size"] == 1
    assert "primed to 16 tokens" in res["regime"]

    # c(B): a second batch size runs and records the batch it was measured at -- the
    # per-B call the ablation makes to build c(B).
    res2 = measure_cost_ratio(model, model, ids, "cpu", warmup=1, repeats=2,
                              prime_len=8, batch_size=2)
    assert res2["batch_size"] == 2 and res2["prime_len"] == 8 and res2["c_measured"] > 0
