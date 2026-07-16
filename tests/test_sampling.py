"""Tier 0: analytic identities for the sampling transform and rejection rule.

No models, no cache, no sampling noise -- milliseconds to run. These tests pin the
*algebra* of speculative sampling against closed-form answers, using the
implementation's own primitives. Every Monte Carlo test downstream can only detect
a bug statistically; these detect it exactly.

The central claim (Leviathan Theorem 1 / Chen Theorem 1) is that one speculative
step emits exactly the target distribution. Written out for a single draft token:

    P(emit t) = P(draft proposed t) * P(accept t)  +  P(reject) * P(residual gives t)
              = q'(t) * min(1, p'(t)/q'(t))        +  (1 - beta) * norm(max(0, p'-q'))(t)
              = min(q'(t), p'(t))                  +  max(0, p'(t) - q'(t))
              = p'(t)                                                    [exactly]

The last step splits on sign: where p' >= q' it is q' + (p' - q') = p'; where
p' < q' it is p' + 0 = p'. The normalising constant of the residual is exactly
``1 - beta``, which is what makes the second term collapse so cleanly.
"""

from __future__ import annotations

import pytest
import torch

from specdec.sampling import (
    acceptance_prob,
    acceptance_rate,
    apply_sampling_transform,
    residual_probs,
    sample_from_probs,
)

VOCAB = 64
TOL = 1e-6


def _random_pair(seed: int, vocab: int = VOCAB) -> tuple[torch.Tensor, torch.Tensor]:
    """Two independent random probability vectors, from an explicit RNG stream.

    Normalised uniforms rather than a torch.distributions.Dirichlet draw: the
    identity under test holds for *any* pair of distributions, so the only thing
    that matters here is that the pair is arbitrary and reproducible.
    """
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(vocab, generator=g)
    q = torch.rand(vocab, generator=g)
    return p / p.sum(), q / q.sum()


def _emission_distribution(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """Closed-form emission law, built from the implementation's own primitives.

    Deliberately assembled here from ``acceptance_prob`` / ``residual_probs``
    rather than calling a pre-baked helper in the library: if the library computed
    this itself, a bug in the emission formula could cancel against the same bug
    in the decoder and the test would pass. Composing it in the test keeps the
    reference independent of the thing under test.
    """
    accept = acceptance_prob(p_prime, q_prime)      # min(1, p'/q') per token
    beta = (q_prime * accept).sum()                 # P(accept) marginalised over the draft
    residual = residual_probs(p_prime, q_prime)     # norm(max(0, p'-q'))
    return q_prime * accept + (1.0 - beta) * residual


# --------------------------------------------------------------------------
# The central identity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_emission_is_exactly_target(seed: int) -> None:
    """One speculative step emits exactly p'. This is the whole algorithm."""
    p, q = _random_pair(seed)
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


@pytest.mark.parametrize("seed", range(6))
def test_emission_is_normalised(seed: int) -> None:
    p, q = _random_pair(seed)
    assert abs(_emission_distribution(p, q).sum().item() - 1.0) < TOL


def test_emission_exact_when_draft_equals_target(seed: int = 0) -> None:
    """If q' == p' the draft is never rejected and emission is still exactly p'."""
    p, _ = _random_pair(seed)
    emission = _emission_distribution(p, p)
    assert torch.max((emission - p).abs()).item() < TOL
    assert abs(acceptance_rate(p, p).item() - 1.0) < TOL


def test_emission_exact_when_draft_is_adversarial() -> None:
    """Disjoint support: every draft token is rejected, yet emission is still p'.

    alpha == 0 here, so the algorithm does no useful work -- but it must remain
    *correct*, falling back to sampling from the residual, which equals p'.
    """
    p = torch.zeros(8)
    p[:4] = 0.25
    q = torch.zeros(8)
    q[4:] = 0.25
    assert acceptance_rate(p, q).item() < TOL
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


# --------------------------------------------------------------------------
# Residual and acceptance primitives
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_residual_is_a_distribution(seed: int) -> None:
    p, q = _random_pair(seed)
    r = residual_probs(p, q)
    assert (r >= 0).all()
    assert abs(r.sum().item() - 1.0) < TOL


@pytest.mark.parametrize("seed", range(6))
def test_residual_normaliser_is_one_minus_beta(seed: int) -> None:
    """Leviathan, proof of Thm 1: norm constant of max(0, p'-q') is 1 - beta."""
    p, q = _random_pair(seed)
    unnormalised_mass = (p - q).clamp_min(0.0).sum()
    beta = acceptance_rate(p, q)
    assert abs(unnormalised_mass.item() - (1.0 - beta).item()) < TOL


@pytest.mark.parametrize("seed", range(6))
def test_acceptance_rate_is_one_minus_tv(seed: int) -> None:
    """Corollary 3.6: alpha = E(min(p, q)) = 1 - TV(p, q)."""
    p, q = _random_pair(seed)
    tv = 0.5 * (p - q).abs().sum()
    assert abs(acceptance_rate(p, q).item() - (1.0 - tv).item()) < TOL


def test_acceptance_prob_is_bounded() -> None:
    p, q = _random_pair(3)
    a = acceptance_prob(p, q)
    assert (a >= 0).all() and (a <= 1.0 + TOL).all()


def test_acceptance_prob_is_one_where_target_dominates() -> None:
    """Where p' >= q' the draft token is always accepted."""
    p, q = _random_pair(4)
    a = acceptance_prob(p, q)
    dominated = p >= q
    assert torch.allclose(a[dominated], torch.ones_like(a[dominated]), atol=TOL)


# --------------------------------------------------------------------------
# The sampling transform
# --------------------------------------------------------------------------


def test_transform_normalises() -> None:
    logits = torch.randn(4, VOCAB, generator=torch.Generator().manual_seed(0))
    probs = apply_sampling_transform(logits, temperature=1.0)
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=TOL)


def test_greedy_transform_is_one_hot_on_argmax() -> None:
    """temperature=0 yields a one-hot. This is what makes greedy fall out."""
    logits = torch.randn(4, VOCAB, generator=torch.Generator().manual_seed(1))
    probs = apply_sampling_transform(logits, temperature=0.0)
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=TOL)
    assert (probs.max(-1).values == 1.0).all()
    assert torch.equal(probs.argmax(-1), logits.argmax(-1))


def test_greedy_acceptance_collapses_to_argmax_agreement() -> None:
    """The greedy rule is not special-cased; it falls out of the general one.

    With one-hot p' and q', ``min(1, p'/q')`` at the draft's token is 1 exactly
    when draft argmax == target argmax, and 0 otherwise. And on rejection the
    residual is a one-hot on the target's argmax. So greedy speculative decoding
    provably emits the target's greedy token -- with no branch in the decoder.
    """
    target_logits = torch.tensor([0.0, 5.0, 1.0, 2.0])
    agree_logits = torch.tensor([0.0, 9.0, 1.0, 2.0])   # same argmax (1)
    differ_logits = torch.tensor([0.0, 1.0, 9.0, 2.0])  # argmax 2

    p = apply_sampling_transform(target_logits, temperature=0.0)

    q_agree = apply_sampling_transform(agree_logits, temperature=0.0)
    drafted = int(q_agree.argmax())
    assert acceptance_prob(p, q_agree)[drafted].item() == pytest.approx(1.0)

    q_differ = apply_sampling_transform(differ_logits, temperature=0.0)
    drafted = int(q_differ.argmax())
    assert acceptance_prob(p, q_differ)[drafted].item() == pytest.approx(0.0)
    # On rejection the residual is a one-hot on the target's argmax.
    assert int(residual_probs(p, q_differ).argmax()) == int(target_logits.argmax())


def test_top_k_keeps_exactly_k_tokens() -> None:
    logits = torch.randn(VOCAB, generator=torch.Generator().manual_seed(2))
    probs = apply_sampling_transform(logits, temperature=1.0, top_k=5)
    assert int((probs > 0).sum()) == 5
    # The kept set must be the top 5 by logit.
    assert set(probs.topk(5).indices.tolist()) == set(logits.topk(5).indices.tolist())


def test_top_p_keeps_minimal_nucleus() -> None:
    """top-p keeps the smallest prefix whose cumulative mass reaches p."""
    probs_in = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs_in.log()
    probs = apply_sampling_transform(logits, temperature=1.0, top_p=0.9)
    kept = probs > 0
    # 0.5 + 0.3 = 0.8 < 0.9, so the third token is needed; the fourth is not.
    assert kept.tolist() == [True, True, True, False]
    assert abs(probs.sum().item() - 1.0) < TOL


def test_top_p_always_keeps_at_least_one_token() -> None:
    """Even a tiny top_p must not produce an empty (unnormalisable) support."""
    logits = torch.tensor([5.0, 1.0, 0.5, 0.1])
    probs = apply_sampling_transform(logits, temperature=1.0, top_p=0.01)
    assert int((probs > 0).sum()) >= 1
    assert abs(probs.sum().item() - 1.0) < TOL


def test_temperature_sharpens_and_flattens() -> None:
    logits = torch.tensor([2.0, 1.0, 0.5])
    sharp = apply_sampling_transform(logits, temperature=0.5)
    flat = apply_sampling_transform(logits, temperature=2.0)
    assert sharp.max() > flat.max()


def test_transform_rejects_invalid_params() -> None:
    logits = torch.randn(VOCAB)
    with pytest.raises(ValueError):
        apply_sampling_transform(logits, temperature=-1.0)
    with pytest.raises(ValueError):
        apply_sampling_transform(logits, top_k=0)
    with pytest.raises(ValueError):
        apply_sampling_transform(logits, top_p=1.5)


# --------------------------------------------------------------------------
# Transform consistency: the single most botched part of public implementations
# --------------------------------------------------------------------------


def test_emission_exact_under_top_p_when_both_sides_transformed() -> None:
    """p' and q' both filtered -> emission is exactly p'.

    This is the case the algorithm actually runs in. It passes because both
    distributions go through the *same* transform before the acceptance test.
    """
    g = torch.Generator().manual_seed(7)
    p_logits = torch.randn(VOCAB, generator=g)
    q_logits = torch.randn(VOCAB, generator=g)
    p = apply_sampling_transform(p_logits, temperature=1.0, top_p=0.9)
    q = apply_sampling_transform(q_logits, temperature=1.0, top_p=0.9)
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


@pytest.mark.xfail(reason="negative control: raw p vs filtered q must break the identity", strict=True)
def test_negative_control_raw_p_against_filtered_q() -> None:
    """NEGATIVE CONTROL. Comparing raw p against filtered q' must fail.

    This is the classic bug: apply top-p to the draft but test against the
    *untransformed* target. The decoder still runs and still emits fluent text --
    it just samples from the wrong distribution. If this test ever passes, the
    suite has stopped being able to detect the bug it exists to detect.

    ``strict=True`` so an unexpected pass is reported as a failure.
    """
    g = torch.Generator().manual_seed(7)
    p_logits = torch.randn(VOCAB, generator=g)
    q_logits = torch.randn(VOCAB, generator=g)

    p_raw = apply_sampling_transform(p_logits, temperature=1.0)              # NOT filtered
    p_filtered = apply_sampling_transform(p_logits, temperature=1.0, top_p=0.9)
    q_filtered = apply_sampling_transform(q_logits, temperature=1.0, top_p=0.9)

    # Acceptance/residual computed against raw p, but the claim is about p'.
    emission = _emission_distribution(p_raw, q_filtered)
    assert torch.max((emission - p_filtered).abs()).item() < TOL
