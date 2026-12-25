"""Tests for Leviathan Eq. 1 / Thm 3.8 and the geometric structure behind them.

At ``gamma = 1`` Eq. 1 is ``1 + alpha``, which also follows from simple arithmetic: ``E
= 2*alpha + 1*(1 - alpha) = 1 + alpha``. A match there only shows that emitted tokens
are counted correctly.

The capped geometric form (success probability ``1 - alpha``, cap ``gamma + 1``) can
only be tested at ``gamma >= 2``. The Monte Carlo test below uses gamma in {3, 4}, where ``E
= 1 + alpha + alpha^2 + alpha^3 + ...``.

Why synthetic distributions
---------------------------
Eq. 1 assumes that acceptance is i.i.d. across positions. Real text breaks this, because
easy stretches stay easy for several tokens. A comparison on a language model would test
the assumption and the implementation together, and a mismatch wouldn't show which one
failed.

So the structural test builds the i.i.d. case: a p'/q' pair whose overlap is a known
alpha, resampled for every position. Eq. 1 should then hold up to Monte Carlo error, and
any deviation is a bug. The comparison on real models belongs in the benchmark.
"""

from __future__ import annotations

import math

import pytest
import torch

from specdec.sampling import acceptance_prob, acceptance_rate, sample_from_probs
from specdec.theory import (
    expected_tokens_per_iteration,
    improvement_possible,
    optimal_gamma,
    speedup,
)

VOCAB = 100


# --------------------------------------------------------------------------
# The closed forms
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [1, 2, 3, 4, 6, 10])
def test_expected_tokens_equals_geometric_sum(gamma: int) -> None:
    """Eq. 1 is the geometric sum ``sum_i alpha^i`` for i in 0..gamma."""
    for alpha in (0.0, 0.3, 0.5, 0.7, 0.9, 0.99):
        want = sum(alpha**i for i in range(gamma + 1))
        assert expected_tokens_per_iteration(alpha, gamma) == pytest.approx(want, rel=1e-9)


def test_expected_tokens_at_alpha_one_is_the_cap() -> None:
    """alpha=1 makes the closed form 0/0. The limit is gamma+1."""
    for gamma in (1, 4, 10):
        assert expected_tokens_per_iteration(1.0, gamma) == gamma + 1


def test_expected_tokens_at_alpha_zero_is_one() -> None:
    """If every draft token is rejected, the correction token is still emitted."""
    for gamma in (1, 4, 10):
        assert expected_tokens_per_iteration(0.0, gamma) == 1.0


def test_speedup_matches_paper_theorem() -> None:
    """Thm 3.8: (1-a^(g+1)) / ((1-a)(gc+1))."""
    a, g, c = 0.7, 4, 0.1
    want = (1 - a ** (g + 1)) / ((1 - a) * (g * c + 1))
    assert speedup(a, g, c) == pytest.approx(want, rel=1e-9)


def test_free_draft_speedup_is_expected_tokens() -> None:
    """At c=0 the draft is free, so speedup equals tokens per iteration."""
    assert speedup(0.8, 5, 0.0) == pytest.approx(expected_tokens_per_iteration(0.8, 5))


def test_improvement_requires_alpha_above_c() -> None:
    """Cor. 3.9: if the draft costs more than its acceptance rate, no gamma helps."""
    assert improvement_possible(alpha=0.7, c=0.05)
    assert not improvement_possible(alpha=0.05, c=0.7)
    # No gamma beats 1.0x when alpha < c.
    assert max(speedup(0.05, g, 0.7) for g in range(1, 20)) < 1.0


def test_optimal_gamma_rises_with_alpha_and_falls_with_c() -> None:
    """A better draft makes a larger gamma worthwhile, and a costlier one a smaller gamma.

    Checked as a trend and not with fixed values.
    """
    gammas = [optimal_gamma(a, c=0.05) for a in (0.3, 0.5, 0.7, 0.9)]
    assert gammas == sorted(gammas), f"optimal gamma should rise with alpha: {gammas}"

    gammas = [optimal_gamma(0.8, c=c) for c in (0.01, 0.05, 0.2, 0.5)]
    assert gammas == sorted(gammas, reverse=True), (
        f"optimal gamma should fall as the draft gets costlier: {gammas}"
    )


def test_paper_table_1_spot_check() -> None:
    """Leviathan Table 1 lists speeds at c=0. Two rows, recomputed.

    Uses published numbers, to catch algebra mistakes that the trend tests would miss.
    """
    # alpha=0.8, gamma=2 -> 2.44X ; alpha=0.9, gamma=10 -> 6.86X
    assert speedup(0.8, 2, 0.0) == pytest.approx(2.44, abs=0.01)
    assert speedup(0.9, 10, 0.0) == pytest.approx(6.86, abs=0.01)


# --------------------------------------------------------------------------
# Does the accept/reject code give Eq. 1's distribution?
# --------------------------------------------------------------------------


def _pair_with_overlap(alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build p', q' whose overlap ``sum_x min(p', q')`` is exactly ``alpha``.

    Three blocks: a shared one with mass alpha in both, and two separate ones with
    1-alpha each. min(p',q') is p' on the shared block and 0 elsewhere, so beta = alpha
    exactly.
    """
    p = torch.zeros(VOCAB)
    q = torch.zeros(VOCAB)
    shared, only_p, only_q = slice(0, 50), slice(50, 75), slice(75, 100)
    p[shared] = alpha / 50
    q[shared] = alpha / 50
    p[only_p] = (1 - alpha) / 25
    q[only_q] = (1 - alpha) / 25
    return p, q


def _simulate_accepted_tokens(
    alpha: float, gamma: int, n_iters: int, seed: int
) -> torch.Tensor:
    """Run the real accept/reject rule with i.i.d. acceptance.

    Returns tokens emitted per iteration (accepted plus the correction or bonus). Runs
    all iterations at once. Each position draws its own proposal and uniform, as Eq. 1
    assumes.
    """
    g = torch.Generator().manual_seed(seed)
    p, q = _pair_with_overlap(alpha)

    # accept_p[x] = min(1, p'(x)/q'(x)), from the implementation.
    accept_lookup = acceptance_prob(p, q)

    accepted = torch.zeros(n_iters, dtype=torch.long)
    still_running = torch.ones(n_iters, dtype=torch.bool)

    for _ in range(gamma):
        # One independent draft proposal per live iteration, per position.
        drawn = sample_from_probs(q.expand(n_iters, VOCAB), generator=g)
        r = torch.rand(n_iters, generator=g)
        accept = r < accept_lookup[drawn]
        # An iteration stops accepting at its first rejection.
        accepted += (accept & still_running).long()
        still_running = still_running & accept

    return accepted + 1  # every iteration also emits a correction or bonus token


@pytest.mark.parametrize("alpha", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("gamma", [3, 4, 6])
def test_geometric_structure_matches_eq1(alpha: float, gamma: int) -> None:
    """gamma >= 3, where Eq. 1 is a real prediction.

    There ``E = 1 + a + a^2 + ... + a^gamma`` depends on the capped geometric structure.
    At gamma=1 it is just 1+a, which any correct token count gives.
    """
    n = 40_000
    tokens = _simulate_accepted_tokens(alpha, gamma, n, seed=hash((alpha, gamma)) % 2**31)

    measured = tokens.float().mean().item()
    predicted = expected_tokens_per_iteration(alpha, gamma)

    # The limit is 4 standard errors, which fails by chance ~1 in 16000 times per case.
    se = tokens.float().std().item() / math.sqrt(n)
    tol = 4 * se

    assert abs(measured - predicted) < tol, (
        f"alpha={alpha} gamma={gamma}: measured E[tokens]={measured:.4f} but Eq. 1 "
        f"predicts {predicted:.4f} (diff {abs(measured - predicted):.4f} > 4*SE={tol:.4f})"
    )


# --------------------------------------------------------------------------
# The accepted-length distribution
# --------------------------------------------------------------------------
#
# Eq. 1 is only the mean of a truncated geometric. The mean can match while the shape is
# wrong, so the full histogram is compared too.


@pytest.mark.parametrize("gamma", [1, 3, 4, 6])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.7, 0.9, 1.0])
def test_accepted_length_pmf_is_a_distribution(alpha: float, gamma: int) -> None:
    from specdec.theory import accepted_length_pmf

    pmf = accepted_length_pmf(alpha, gamma)
    assert len(pmf) == gamma + 1
    assert all(p >= 0 for p in pmf)
    assert sum(pmf) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("gamma", [1, 3, 4, 6])
@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 0.9])
def test_pmf_mean_reproduces_eq1(alpha: float, gamma: int) -> None:
    """The pmf's mean must equal Eq. 1."""
    from specdec.theory import accepted_length_dispersion

    mean, _ = accepted_length_dispersion(alpha, gamma)
    assert mean == pytest.approx(expected_tokens_per_iteration(alpha, gamma), rel=1e-9)


@pytest.mark.parametrize("gamma", [3, 4, 6])
@pytest.mark.parametrize("alpha", [0.5, 0.7, 0.9])
def test_simulated_histogram_matches_predicted_pmf(alpha: float, gamma: int) -> None:
    """With i.i.d. acceptance, the measured histogram must match the pmf.

    On real text it won't, because acceptance is over-dispersed there. If it holds here,
    a mismatch on a real model isn't caused by a bug in this code.
    """
    from specdec.theory import accepted_length_pmf

    n = 40_000
    tokens = _simulate_accepted_tokens(alpha, gamma, n, seed=11)
    predicted = accepted_length_pmf(alpha, gamma)

    for k, p_pred in enumerate(predicted):
        measured = (tokens == k + 1).float().mean().item()
        # Binomial standard error for this bin.
        se = math.sqrt(max(p_pred * (1 - p_pred), 1e-12) / n)
        assert abs(measured - p_pred) < 5 * se, (
            f"alpha={alpha} gamma={gamma}: P(emit {k+1}) measured {measured:.4f} "
            f"vs predicted {p_pred:.4f} (5*SE={5*se:.4f})"
        )


@pytest.mark.parametrize("gamma", [3, 6])
def test_variance_is_available_for_the_overdispersion_argument(gamma: int) -> None:
    """The variance under i.i.d., which over-dispersion is measured against.

    Autocorrelated acceptance should give a higher variance at the same mean. With
    synthetic i.i.d. data it must match.
    """
    from specdec.theory import accepted_length_dispersion

    alpha = 0.7
    n = 40_000
    _, var_pred = accepted_length_dispersion(alpha, gamma)
    tokens = _simulate_accepted_tokens(alpha, gamma, n, seed=13)
    var_meas = tokens.float().var(unbiased=True).item()
    # The variance estimate is noisier than the mean, so allow 8%.
    assert var_meas == pytest.approx(var_pred, rel=0.08)


def test_empirical_acceptance_rate_matches_construction() -> None:
    """The synthetic pair really has the alpha it should have.

    Otherwise the structural test could pass with the same wrong alpha on both sides.
    """
    for alpha in (0.5, 0.7, 0.9):
        p, q = _pair_with_overlap(alpha)
        assert acceptance_rate(p, q).item() == pytest.approx(alpha, abs=1e-6)


@pytest.mark.parametrize("alpha", [0.5, 0.9])
def test_gamma_one_is_a_degenerate_control_not_evidence(alpha: float) -> None:
    """gamma=1 gives 1+alpha, which is not evidence for Eq. 1.

    Kept because it would catch a token-counting error. The formula and simple
    arithmetic agree here by construction:
        E = 2*alpha + 1*(1-alpha) = 1 + alpha
    """
    n = 40_000
    tokens = _simulate_accepted_tokens(alpha, 1, n, seed=7)
    measured = tokens.float().mean().item()

    assert expected_tokens_per_iteration(alpha, 1) == pytest.approx(1 + alpha, rel=1e-9)
    se = tokens.float().std().item() / math.sqrt(n)
    assert abs(measured - (1 + alpha)) < 4 * se


# --------------------------------------------------------------------------
# Matching means only compares p_hat_gamma with alpha^gamma
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [2, 4, 6])
@pytest.mark.parametrize("alpha", [0.4, 0.6677, 0.85])
def test_mle_identity_makes_mean_comparison_equivalent_to_full_accept_rate(
    alpha: float, gamma: int
) -> None:
    """Sample mean == model mean  <=>  p_hat_gamma == alpha^gamma.

    So matching means doesn't show that the distribution has the right shape.
    """
    # If the full-accept rate is exactly alpha^gamma, the estimating equation must give
    # the model mean exactly.
    p_gamma = alpha**gamma
    abar_sample = alpha * (1 - p_gamma) / (1 - alpha)
    abar_model = sum(alpha**j for j in range(1, gamma + 1))
    assert abar_sample == pytest.approx(abar_model, rel=1e-12)

    # Eq. 1 is that plus the correction or bonus token.
    assert expected_tokens_per_iteration(alpha, gamma) == pytest.approx(
        abar_model + 1, rel=1e-12
    )


def test_dev_pair_mean_agreement_concealed_excess_full_accepts() -> None:
    """Regression test for an effect that was missed at first.

    These are real measured numbers whose means looked fine (obs 2.5793 vs geom 2.6101).
    Working out p_hat from them gives +7.7% and +17.6% more full accepts than the model
    predicts, which is over-dispersion.
    """
    for gamma, alpha_hat, mean_emitted, want_excess in (
        (4, 0.6677, 2.5793, 0.077),
        (6, 0.6785, 2.8683, 0.176),
    ):
        abar = mean_emitted - 1.0
        p_hat = 1.0 - abar * (1 - alpha_hat) / alpha_hat
        excess = p_hat / alpha_hat**gamma - 1.0
        assert excess == pytest.approx(want_excess, abs=0.005)
        assert excess > 0, "excess full-accepts should be positive at both gammas"
