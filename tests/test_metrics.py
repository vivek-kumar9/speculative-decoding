"""Timing primitives -- exact/deterministic, so they live in the Mac gate.

These do not measure anything publishable (that needs CUDA); they check that the
aggregation and the sync-wrapped timing behave correctly, so a real Colab run can be
trusted to report median/IQR rather than a mean dragged by one slow shared-GPU
iteration.
"""

from __future__ import annotations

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


def test_measure_cost_ratio_shape_on_tiny_models() -> None:
    """c is a positive ratio; the field names the theory plot consumes are present."""
    import torch.nn as nn

    class _Tiny(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.emb = nn.Embedding(32, d)
            self.lin = nn.Linear(d, 32)

        def forward(self, input_ids, use_cache=False):
            class _O:
                pass
            o = _O()
            o.logits = self.lin(self.emb(input_ids))
            return o

    draft, target = _Tiny(8).eval(), _Tiny(64).eval()
    ids = torch.zeros(1, 5, dtype=torch.long)
    res = measure_cost_ratio(draft, target, ids, "cpu", warmup=1, repeats=3)
    assert res["c_measured"] > 0
    assert "draft_forward_median_s" in res and "target_forward_median_s" in res
