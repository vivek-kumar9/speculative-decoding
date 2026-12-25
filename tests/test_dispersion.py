"""Tests for the dispersion code on data where the answer is known.

  * constant hazard: the test must not reject, and alpha_k must be flat;
  * rising hazard: the test must reject, and the trend CI must exclude 0;
  * a mixture across prompts: between-prompt SD must be large while the within-prompt hazard stays flat.

The last case matters most. A mixture of geometrics is always over-dispersed, so a
pooled variance test would report it as autocorrelation. The decomposition must not.
"""

from __future__ import annotations

import random

import pytest

from specdec.dispersion import (
    ClampedIterationError,
    constant_hazard_chi2,
    decompose,
    full_accept_excess,
    hazard_profile,
    split_clamped,
)
from specdec.speculative import IterationRecord


def _simulate(alpha_k, gamma: int, n: int, rng: random.Random) -> list[IterationRecord]:
    """Iterations whose per-position hazard is ``alpha_k(k)``."""
    out = []
    for _ in range(n):
        acc = 0
        for k in range(1, gamma + 1):
            if rng.random() < alpha_k(k):
                acc += 1
            else:
                break
        out.append(IterationRecord(this_gamma=gamma, n_accepted=acc))
    return out


# --------------------------------------------------------------------------
# Clamped-iteration handling
# --------------------------------------------------------------------------


def test_split_clamped_partitions_correctly() -> None:
    recs = [
        IterationRecord(this_gamma=4, n_accepted=2),
        IterationRecord(this_gamma=2, n_accepted=2),  # budget-clamped
        IterationRecord(this_gamma=4, n_accepted=4),
    ]
    clean, clamped = split_clamped(recs, gamma=4)
    assert len(clean) == 2 and len(clamped) == 1


def test_hazard_refuses_clamped_iterations() -> None:
    """Clamped iterations must be refused, not included."""
    recs = [
        IterationRecord(this_gamma=4, n_accepted=1),
        IterationRecord(this_gamma=1, n_accepted=1),
    ]
    with pytest.raises(ClampedIterationError, match="budget-clamped"):
        hazard_profile(recs, gamma=4)


def test_clamped_iterations_bias_the_mean_downward() -> None:
    """Shows why they are excluded.

    Clamped iterations can't emit gamma+1 tokens, so they pull the mean and the
    full-accept rate down. This is what made the first over-dispersion report wrong.
    """
    rng = random.Random(0)
    clean = _simulate(lambda k: 0.8, gamma=6, n=4000, rng=rng)
    clamped = [IterationRecord(this_gamma=1, n_accepted=1) for _ in range(400)]

    mean_clean = sum(r.emitted for r in clean) / len(clean)
    mixed = clean + clamped
    mean_mixed = sum(r.emitted for r in mixed) / len(mixed)
    assert mean_mixed < mean_clean


# --------------------------------------------------------------------------
# The hazard test
# --------------------------------------------------------------------------


def test_constant_hazard_is_not_rejected() -> None:
    """Real i.i.d. acceptance must pass the test."""
    rng = random.Random(1)
    recs = _simulate(lambda k: 0.7, gamma=6, n=20000, rng=rng)
    bins = hazard_profile(recs, gamma=6)
    for b in bins:
        assert abs(b.alpha_k - 0.7) < 0.05, f"alpha_{b.k}={b.alpha_k:.3f} drifted"
    _, _, p = constant_hazard_chi2(bins)
    assert p > 0.01, f"constant hazard wrongly rejected (p={p:.4g})"


def test_rising_hazard_is_detected() -> None:
    """A rising hazard must be detected."""
    rng = random.Random(2)
    recs = _simulate(lambda k: 0.5 + 0.06 * k, gamma=6, n=20000, rng=rng)
    bins = hazard_profile(recs, gamma=6)
    stat, _, p = constant_hazard_chi2(bins)
    assert p < 1e-6, f"rising hazard not detected (p={p:.4g}, chi2={stat:.1f})"
    assert bins[-1].alpha_k > bins[0].alpha_k


def test_hazard_test_beats_the_variance_ratio_it_replaced() -> None:
    """Why the hazard test is used and not the variance ratio.

    With a mildly rising hazard, the variance ratio stays within noise at this sample
    size, while the hazard test clearly rejects. This is why the variance ratio missed
    the effect on the real data.
    """
    rng = random.Random(3)
    n = 4000
    recs = _simulate(lambda k: 0.6 + 0.03 * k, gamma=6, n=n, rng=rng)

    # The variance ratio.
    lengths = [r.emitted for r in recs]
    mean = sum(lengths) / n
    var_obs = sum((x - mean) ** 2 for x in lengths) / (n - 1)
    from specdec.dispersion import _alpha_of
    from specdec.theory import accepted_length_dispersion

    _, var_pred = accepted_length_dispersion(_alpha_of(recs), 6)
    var_ratio = var_obs / var_pred

    # The hazard test.
    _, _, p = constant_hazard_chi2(hazard_profile(recs, gamma=6))

    assert p < 0.01, f"hazard test failed to detect the effect (p={p:.4g})"
    assert abs(var_ratio - 1.0) < 0.25, (
        f"variance ratio {var_ratio:.3f} was supposed to be uninformative here"
    )


def test_full_accept_excess_detects_frailty() -> None:
    """p_hat_gamma > alpha_hat^gamma under a rising hazard."""
    rng = random.Random(4)
    flat = _simulate(lambda k: 0.7, gamma=6, n=20000, rng=rng)
    rising = _simulate(lambda k: 0.5 + 0.06 * k, gamma=6, n=20000, rng=rng)

    assert full_accept_excess(flat, 6)["excess_ratio"] == pytest.approx(1.0, abs=0.08)
    assert full_accept_excess(rising, 6)["excess_ratio"] > 1.2


# --------------------------------------------------------------------------
# The decomposition: mixture vs autocorrelation
# --------------------------------------------------------------------------


def test_mixture_across_prompts_is_not_mistaken_for_autocorrelation() -> None:
    """Prompts differ in alpha, but the hazard within each one is constant.

    A pooled variance test would call this over-dispersion and suggest autocorrelation.
    The decomposition must report a flat hazard and a large between-prompt SD.
    """
    rng = random.Random(5)
    alphas = [0.4, 0.55, 0.7, 0.85, 0.9, 0.5, 0.65, 0.8]
    clusters = [_simulate(lambda k, a=a: a, gamma=6, n=1500, rng=rng) for a in alphas]

    d = decompose(clusters, gamma=6, n_boot=400)

    assert d.between_prompt_sd > 0.1, (
        f"between-prompt SD {d.between_prompt_sd:.3f} should be large: alphas span "
        "0.4-0.9"
    )
    # The hazard within prompts is constant by construction, so the trend CI must
    # include 0.
    assert d.trend_lo < 0 < d.trend_hi, (
        f"trend CI [{d.trend_lo:.3f}, {d.trend_hi:.3f}] excluded 0: the mixture was "
        "misread as within-prompt survivorship"
    )
    assert d.n_clamped == 0


def test_within_prompt_survivorship_is_detected_despite_homogeneous_prompts() -> None:
    """The opposite case: identical prompts, rising hazard. The trend CI must exclude 0."""
    rng = random.Random(6)
    clusters = [
        _simulate(lambda k: 0.5 + 0.06 * k, gamma=6, n=1500, rng=rng) for _ in range(8)
    ]
    d = decompose(clusters, gamma=6, n_boot=400)
    assert d.between_prompt_sd < 0.05, "prompts were identical; SD should be tiny"
    assert d.trend_lo > 0, (
        f"trend CI [{d.trend_lo:.3f}, {d.trend_hi:.3f}] failed to exclude 0 under a "
        "rising hazard"
    )


def test_cluster_bootstrap_ci_is_wider_than_naive_binomial() -> None:
    """Clustering must make the intervals wider.

    sqrt(2/n) on n iterations assumes independence. With large differences between
    prompts, the cluster interval should be clearly wider than a binomial one on the
    same pooled sample.
    """
    rng = random.Random(7)
    alphas = [0.35, 0.5, 0.65, 0.8, 0.95, 0.45, 0.6, 0.75]
    clusters = [_simulate(lambda k, a=a: a, gamma=4, n=800, rng=rng) for a in alphas]

    from specdec.dispersion import cluster_bootstrap

    def alpha1(rs):
        r1 = [r for r in rs if r.reached(1)]
        return sum(1 for r in r1 if r.accepted_at(1)) / len(r1) if r1 else float("nan")

    point, lo, hi = cluster_bootstrap(clusters, alpha1, n_boot=600)
    cluster_width = hi - lo

    n = sum(len(c) for c in clusters)
    naive_width = 2 * 1.96 * (point * (1 - point) / n) ** 0.5

    assert cluster_width > 2 * naive_width, (
        f"cluster CI width {cluster_width:.4f} vs naive {naive_width:.4f}: the "
        "bootstrap is not capturing between-prompt variation"
    )
