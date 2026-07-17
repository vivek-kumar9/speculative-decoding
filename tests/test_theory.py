"""Leviathan Eq. 1 / Thm 3.8, and an honest test of the geometric structure.

The point of this file
----------------------
Agreement with Eq. 1 at ``gamma = 1`` is NOT evidence about the algorithm. There
the formula degenerates to ``1 + alpha``, which also falls out of two-outcome
arithmetic: ``E = 2*alpha + 1*(1 - alpha) = 1 + alpha``. Reproducing it confirms
that emitted tokens are being counted correctly and nothing more.

The geometric structure -- a capped geometric variable with success probability
``1 - alpha`` and cap ``gamma + 1`` -- is only a real claim at ``gamma >= 2``, and
is properly exercised at ``gamma in {3, 4}`` where
``E = 1 + alpha + alpha^2 + alpha^3``. Those cases are what the Monte Carlo test
below targets; gamma=1 is included only as a degenerate control, explicitly labelled
as such.

Why synthetic distributions
---------------------------
Eq. 1 assumes per-position acceptance is i.i.d. Real prefixes violate that badly --
acceptance is autocorrelated, because a stretch of predictable text is predictable
for several tokens running. Measuring alpha off a language model and comparing to
Eq. 1 therefore tests the i.i.d. assumption *and* the implementation at once, and a
mismatch would not say which failed.

So the structural test synthesises the i.i.d. condition exactly: a p'/q' pair whose
overlap is a known alpha, resampled independently per position. Under those
conditions Eq. 1 should hold to Monte Carlo error, and any deviation is the
implementation's fault -- which is what makes it a test.

The real-model comparison is a separate, weaker question and belongs in the
benchmark, where deviation from Eq. 1 is a finding to explain rather than a failure.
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
# The closed forms themselves
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [1, 2, 3, 4, 6, 10])
def test_expected_tokens_equals_geometric_sum(gamma: int) -> None:
    """Eq. 1 is the geometric sum ``sum_i alpha^i`` for i in 0..gamma."""
    for alpha in (0.0, 0.3, 0.5, 0.7, 0.9, 0.99):
        want = sum(alpha**i for i in range(gamma + 1))
        assert expected_tokens_per_iteration(alpha, gamma) == pytest.approx(want, rel=1e-9)


def test_expected_tokens_at_alpha_one_is_the_cap() -> None:
    """alpha=1 makes the closed form 0/0; the honest limit is gamma+1."""
    for gamma in (1, 4, 10):
        assert expected_tokens_per_iteration(1.0, gamma) == gamma + 1


def test_expected_tokens_at_alpha_zero_is_one() -> None:
    """Every draft rejected still emits the correction token -- never zero."""
    for gamma in (1, 4, 10):
        assert expected_tokens_per_iteration(0.0, gamma) == 1.0


def test_speedup_matches_paper_theorem() -> None:
    """Thm 3.8: (1-a^(g+1)) / ((1-a)(gc+1))."""
    a, g, c = 0.7, 4, 0.1
    want = (1 - a ** (g + 1)) / ((1 - a) * (g * c + 1))
    assert speedup(a, g, c) == pytest.approx(want, rel=1e-9)


def test_free_draft_speedup_is_expected_tokens() -> None:
    """At c=0 the draft is free, so speedup is exactly tokens per iteration."""
    assert speedup(0.8, 5, 0.0) == pytest.approx(expected_tokens_per_iteration(0.8, 5))


def test_improvement_requires_alpha_above_c() -> None:
    """Cor. 3.9. If the draft costs more than it is trusted, no gamma helps."""
    assert improvement_possible(alpha=0.7, c=0.05)
    assert not improvement_possible(alpha=0.05, c=0.7)
    # And the arithmetic agrees: no gamma beats 1.0x when alpha < c.
    assert max(speedup(0.05, g, 0.7) for g in range(1, 20)) < 1.0


def test_optimal_gamma_rises_with_alpha_and_falls_with_c() -> None:
    """A better draft justifies drafting further; a costlier one justifies less.

    This is the alpha-versus-c tradeoff in its purest form: gamma should follow
    alpha up and c down. Checked as a monotone trend rather than pinned values, so
    it states the mechanism rather than memorising the table.
    """
    gammas = [optimal_gamma(a, c=0.05) for a in (0.3, 0.5, 0.7, 0.9)]
    assert gammas == sorted(gammas), f"optimal gamma should rise with alpha: {gammas}"

    gammas = [optimal_gamma(0.8, c=c) for c in (0.01, 0.05, 0.2, 0.5)]
    assert gammas == sorted(gammas, reverse=True), (
        f"optimal gamma should fall as the draft gets costlier: {gammas}"
    )


def test_paper_table_1_spot_check() -> None:
    """Leviathan Table 1 lists speeds at c=0. Two rows, independently recomputed.

    Guards against a plausible-looking algebra slip that the trend tests would not
    catch, using numbers published in the paper rather than our own.
    """
    # alpha=0.8, gamma=2 -> 2.44X ; alpha=0.9, gamma=10 -> 6.86X
    assert speedup(0.8, 2, 0.0) == pytest.approx(2.44, abs=0.01)
    assert speedup(0.9, 10, 0.0) == pytest.approx(6.86, abs=0.01)


# --------------------------------------------------------------------------
# The structural test: does OUR accept/reject rule produce Eq. 1's distribution?
# --------------------------------------------------------------------------


def _pair_with_overlap(alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build p', q' whose overlap ``sum_x min(p', q')`` is exactly ``alpha``.

    Three blocks: a shared block carrying mass alpha in both, and two disjoint
    blocks each carrying 1-alpha. Then min(p',q') is p' on the shared block and 0
    elsewhere, so beta = alpha exactly -- no estimation, no noise in the target.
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
    """Run the REAL accept/reject rule under genuinely i.i.d. acceptance.

    Returns tokens emitted per iteration (accepted + the one correction-or-bonus).
    Vectorised across iterations; each position draws its own independent proposal
    and uniform, which is exactly the i.i.d. condition Eq. 1 assumes.
    """
    g = torch.Generator().manual_seed(seed)
    p, q = _pair_with_overlap(alpha)

    # accept_p[x] = min(1, p'(x)/q'(x)) -- the implementation's own function.
    accept_lookup = acceptance_prob(p, q)

    accepted = torch.zeros(n_iters, dtype=torch.long)
    still_running = torch.ones(n_iters, dtype=torch.bool)

    for _ in range(gamma):
        # One independent draft proposal per live iteration, per position.
        drawn = sample_from_probs(q.expand(n_iters, VOCAB), generator=g)
        r = torch.rand(n_iters, generator=g)
        accept = r < accept_lookup[drawn]
        # Once an iteration rejects it stops accepting: the rule breaks at the
        # first rejection rather than skipping past it.
        accepted += (accept & still_running).long()
        still_running = still_running & accept

    return accepted + 1  # every iteration also emits a correction or bonus token


@pytest.mark.parametrize("alpha", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("gamma", [3, 4, 6])
def test_geometric_structure_matches_eq1(alpha: float, gamma: int) -> None:
    """THE structural test. gamma >= 3, where Eq. 1 is a real prediction.

    At these gammas ``E = 1 + a + a^2 + ... + a^gamma`` is a genuine claim about
    the capped-geometric structure of the accept/reject rule -- unlike gamma=1,
    where the formula collapses to 1+a and any correct token count reproduces it.
    """
    n = 40_000
    tokens = _simulate_accepted_tokens(alpha, gamma, n, seed=hash((alpha, gamma)) % 2**31)

    measured = tokens.float().mean().item()
    predicted = expected_tokens_per_iteration(alpha, gamma)

    # Compare against Monte Carlo error, not an arbitrary tolerance: 4 standard
    # errors is a ~1-in-16000 false-failure rate per case.
    se = tokens.float().std().item() / math.sqrt(n)
    tol = 4 * se

    assert abs(measured - predicted) < tol, (
        f"alpha={alpha} gamma={gamma}: measured E[tokens]={measured:.4f} but Eq. 1 "
        f"predicts {predicted:.4f} (diff {abs(measured - predicted):.4f} > 4*SE={tol:.4f})"
    )


# --------------------------------------------------------------------------
# The accepted-length DISTRIBUTION, not just its mean
# --------------------------------------------------------------------------
#
# Eq. 1 is only the mean of a truncated geometric. A mean can agree while the
# distribution is the wrong shape, so Phase 6 compares the full histogram.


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
    """The pmf's mean must BE Eq. 1 -- otherwise they describe different models."""
    from specdec.theory import accepted_length_dispersion

    mean, _ = accepted_length_dispersion(alpha, gamma)
    assert mean == pytest.approx(expected_tokens_per_iteration(alpha, gamma), rel=1e-9)


@pytest.mark.parametrize("gamma", [3, 4, 6])
@pytest.mark.parametrize("alpha", [0.5, 0.7, 0.9])
def test_simulated_histogram_matches_predicted_pmf(alpha: float, gamma: int) -> None:
    """Under genuine i.i.d. acceptance, the measured histogram IS the pmf.

    This is the Phase 6 comparison, run under conditions where it must hold. On
    real text it will not, and the shape of the disagreement (over-dispersion) is
    the finding -- but the machinery has to be right first, or a real-model
    mismatch could not be attributed to the assumption rather than to a bug here.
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
    """Variance under i.i.d. is what over-dispersion is measured against.

    Autocorrelated acceptance should show a measured variance ABOVE this at a
    matching mean. Under synthetic i.i.d. it must match, which is what makes the
    real-model excess interpretable.
    """
    from specdec.theory import accepted_length_dispersion

    alpha = 0.7
    n = 40_000
    _, var_pred = accepted_length_dispersion(alpha, gamma)
    tokens = _simulate_accepted_tokens(alpha, gamma, n, seed=13)
    var_meas = tokens.float().var(unbiased=True).item()
    # Variance-of-variance is heavier-tailed than the mean's, so allow 8%.
    assert var_meas == pytest.approx(var_pred, rel=0.08)


def test_empirical_acceptance_rate_matches_construction() -> None:
    """The synthetic pair really does have the alpha we claim.

    Without this the structural test could pass by comparing two consistent
    mistakes -- a construction that silently produced the wrong alpha against a
    formula evaluated at that same wrong alpha.
    """
    for alpha in (0.5, 0.7, 0.9):
        p, q = _pair_with_overlap(alpha)
        assert acceptance_rate(p, q).item() == pytest.approx(alpha, abs=1e-6)


@pytest.mark.parametrize("alpha", [0.5, 0.9])
def test_gamma_one_is_a_degenerate_control_not_evidence(alpha: float) -> None:
    """gamma=1 reproduces 1+alpha -- deliberately labelled as NOT evidence.

    Kept because it would catch a gross token-accounting error, and documented so
    nobody later cites it as confirmation of Eq. 1. The formula and plain
    two-outcome arithmetic agree here by construction:
        E = 2*alpha + 1*(1-alpha) = 1 + alpha
    so this cannot distinguish a correct implementation from any other that counts
    emitted tokens correctly.
    """
    n = 40_000
    tokens = _simulate_accepted_tokens(alpha, 1, n, seed=7)
    measured = tokens.float().mean().item()

    assert expected_tokens_per_iteration(alpha, 1) == pytest.approx(1 + alpha, rel=1e-9)
    se = tokens.float().std().item() / math.sqrt(n)
    assert abs(measured - (1 + alpha)) < 4 * se


# --------------------------------------------------------------------------
# The estimating-equation identity: why the mean test carries one bit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [2, 4, 6])
@pytest.mark.parametrize("alpha", [0.4, 0.6677, 0.85])
def test_mle_identity_makes_mean_comparison_equivalent_to_full_accept_rate(
    alpha: float, gamma: int
) -> None:
    """Sample mean == model mean  <=>  p_hat_gamma == alpha^gamma. Exactly.

    Pins the algebra that makes the mean test one-dimensional, so nobody later
    reports mean agreement as though it validated the distribution's shape.
    """
    # If the full-accept rate is exactly alpha^gamma, the estimating equation must
    # reproduce the model mean identically -- not approximately.
    p_gamma = alpha**gamma
    abar_sample = alpha * (1 - p_gamma) / (1 - alpha)
    abar_model = sum(alpha**j for j in range(1, gamma + 1))
    assert abar_sample == pytest.approx(abar_model, rel=1e-12)

    # And Eq. 1 is that plus the always-emitted correction/bonus token.
    assert expected_tokens_per_iteration(alpha, gamma) == pytest.approx(
        abar_model + 1, rel=1e-12
    )


def test_dev_pair_mean_agreement_concealed_excess_full_accepts() -> None:
    """The committed false negative, pinned as a regression.

    These are the real measured numbers whose *means* looked fine (obs 2.5793 vs
    geom 2.6101). Backing p_hat out of them shows +7.7% and +17.6% excess
    full-accepts -- over-dispersion that the mean comparison could not surface,
    because the mean only ever carried that one quantity.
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
