"""Tests for the timing functions.

They check the median/IQR and the synced timing. They don't produce publishable numbers,
which need CUDA.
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
    # IQR comes from the quartile indices. It is positive and within the range.
    assert 0 < t.iqr <= 7.0
    d = t.to_dict()
    assert d["n"] == 8 and d["p90_s"] >= d["p50_s"]


def test_timing_reports_median_not_mean() -> None:
    """One large outlier must not move the median much."""
    t = Timing()
    for v in [1.0] * 20 + [1000.0]:      # one slow shared-GPU iteration
        t.add(v)
    assert t.median == 1.0               # mean would be ~48
    assert abs(sum(t.samples) / len(t.samples) - 1.0) > 40  # check that the mean is far off


def test_time_region_returns_result_and_positive_time() -> None:
    out, secs = time_region("cpu", lambda: sum(range(1000)))
    assert out == 499500
    assert secs >= 0.0


def test_time_region_syncs_are_noops_on_cpu() -> None:
    # Must not raise; CPU sync is a no-op (work is already synchronous).
    _, _ = time_region(torch.device("cpu"), lambda: torch.randn(10))


@pytest.mark.needs_model
def test_measure_cost_ratio_decode_regime_primed_cache() -> None:
    """c is a positive ratio, measured on a primed cache.

    measure_cost_ratio times a cached single-token forward pass on a cache primed to
    prime_len tokens. That needs a real model that fills a real KV cache, so this is a
    needs_model test on gpt2.

    If it returns without an error, the cache was primed correctly: the cache is cropped
    back to prime_len after every step, and KVCache.crop raises if it holds fewer tokens
    than that. Here prime_len=16, so the cache really held >=16.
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
    # Draft and target are the same model here, so the ratio must be around 1.
    assert 0.5 < res["c_measured"] < 2.0
    assert "draft_forward_median_s" in res and "target_forward_median_s" in res
    assert res["prime_len"] == 16 and res["batch_size"] == 1
    assert "primed to 16 tokens" in res["regime"]

    # A second batch size, as in the ablation that builds c(B).
    res2 = measure_cost_ratio(model, model, ids, "cpu", warmup=1, repeats=2,
                              prime_len=8, batch_size=2)
    assert res2["batch_size"] == 2 and res2["prime_len"] == 8 and res2["c_measured"] > 0
