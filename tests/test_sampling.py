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
    sample_many,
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


# --------------------------------------------------------------------------
# Vocabulary padding: untrained embedding rows must never be emitted
# --------------------------------------------------------------------------
#
# A model's config.vocab_size often exceeds len(tokenizer) -- Qwen2.5 pads 151665
# real tokens to 151936 so the embedding tiles nicely. Those 271 rows are UNTRAINED
# and decode to nothing, yet they carry logits. The residual norm(max(0, p' - q'))
# spans the whole vector and the two models' untrained rows are independently
# arbitrary, so a rejection can emit an undecodable id.
#
# An all-zero embedding row yields logit 0.0, which ranks ABOVE every rare-but-real
# token with a negative logit -- so this is not a tail event to be waved away.
#
# The dev pair cannot exercise this: gpt2 has 50257 == 50257, zero padding. That is
# exactly why these cases are synthetic with the padding built in deliberately.

PADDED_VOCAB = 40
REAL_VOCAB = 32          # ids 32..39 are untrained padding


def _padded_logits(seed: int, pad_logit: float = 5.0) -> torch.Tensor:
    """Logits whose padding rows carry HIGH values -- the dangerous case.

    Real tokens get modest logits; the untrained rows get a large one, standing in
    for the all-zero-embedding case where padding out-ranks real tokens.
    """
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(PADDED_VOCAB, generator=g) * 0.5 - 1.0  # real: around -1
    logits[REAL_VOCAB:] = pad_logit                              # padding: dominant
    return logits


def test_mask_removes_padding_from_support() -> None:
    probs = apply_sampling_transform(
        _padded_logits(0), temperature=1.0, mask_id_floor=REAL_VOCAB
    )
    assert probs[REAL_VOCAB:].sum().item() == 0.0
    assert abs(probs.sum().item() - 1.0) < TOL


def test_without_mask_padding_dominates_the_distribution() -> None:
    """Demonstrates the bug rather than asserting it in prose.

    Unmasked, the untrained rows carry the overwhelming majority of the mass. This
    is what would be sampled from.
    """
    probs = apply_sampling_transform(_padded_logits(0), temperature=1.0)
    assert probs[REAL_VOCAB:].sum().item() > 0.9


def test_mask_applies_before_greedy_argmax() -> None:
    """Greedy must not land on padding either.

    An untrained row can be the argmax outright, so masking has to precede the
    argmax rather than merely reweighting a softmax.
    """
    logits = _padded_logits(1)
    assert int(logits.argmax()) >= REAL_VOCAB, "test setup: padding should win unmasked"
    probs = apply_sampling_transform(logits, temperature=0.0, mask_id_floor=REAL_VOCAB)
    assert int(probs.argmax()) < REAL_VOCAB


def test_residual_cannot_emit_padding_when_both_sides_masked() -> None:
    """THE case that matters: the residual is where padding would surface.

    p' and q' both masked -> max(0, p' - q') is zero on the padding rows, so the
    correction token drawn on rejection cannot be an undecodable id.
    """
    p = apply_sampling_transform(_padded_logits(2), temperature=1.0, mask_id_floor=REAL_VOCAB)
    q = apply_sampling_transform(_padded_logits(3), temperature=1.0, mask_id_floor=REAL_VOCAB)
    residual = residual_probs(p, q)
    assert residual[REAL_VOCAB:].sum().item() == 0.0
    for _ in range(200):
        assert int(sample_from_probs(residual)) < REAL_VOCAB


@pytest.mark.xfail(reason="negative control: without the mask the residual emits padding ids", strict=True)
def test_negative_control_unmasked_residual_emits_padding() -> None:
    """NEGATIVE CONTROL. Without the mask, padding ids ARE emitted.

    If this ever passes, the mask has stopped being necessary -- or, far more
    likely, the test stopped exercising the padded case and the suite has quietly
    lost its only defence against emitting undecodable tokens.
    """
    # Asymmetric padding logits so the residual has mass up there.
    p = apply_sampling_transform(_padded_logits(2, pad_logit=6.0), temperature=1.0)
    q = apply_sampling_transform(_padded_logits(3, pad_logit=2.0), temperature=1.0)
    residual = residual_probs(p, q)
    assert residual[REAL_VOCAB:].sum().item() == 0.0


def test_emission_identity_still_exact_under_masking() -> None:
    """Masking must not break the core guarantee: emission is still exactly p'.

    The mask restricts the support; within that support the algorithm's exactness
    is untouched. If masking broke the identity it would be trading one bug for
    another.
    """
    p = apply_sampling_transform(_padded_logits(4), temperature=1.0, mask_id_floor=REAL_VOCAB)
    q = apply_sampling_transform(_padded_logits(5), temperature=1.0, mask_id_floor=REAL_VOCAB)
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


def test_asymmetric_masking_breaks_the_acceptance_ratio() -> None:
    """Masking one side only is a bug, and this is what it does.

    'Identically' is load-bearing: mask the draft but not the target and the
    emission is no longer p'. Recorded as a test so the requirement is enforced
    rather than merely documented.
    """
    p_unmasked = apply_sampling_transform(_padded_logits(4), temperature=1.0)
    q_masked = apply_sampling_transform(_padded_logits(5), temperature=1.0, mask_id_floor=REAL_VOCAB)
    p_masked = apply_sampling_transform(_padded_logits(4), temperature=1.0, mask_id_floor=REAL_VOCAB)

    emission = _emission_distribution(p_unmasked, q_masked)
    assert torch.max((emission - p_masked).abs()).item() > 0.01, (
        "asymmetric masking should corrupt the emission; if it does not, the test "
        "is no longer exercising the padded case"
    )


def test_mask_floor_beyond_vocab_is_a_noop() -> None:
    """An unpadded model (mask_id_floor == vocab) must be unaffected.

    gpt2 is exactly this case: 50257 == 50257. The mask must cost it nothing.
    """
    logits = torch.randn(REAL_VOCAB, generator=torch.Generator().manual_seed(9))
    a = apply_sampling_transform(logits, temperature=1.0)
    b = apply_sampling_transform(logits, temperature=1.0, mask_id_floor=REAL_VOCAB)
    assert torch.allclose(a, b)


def test_invalid_mask_floor_rejected() -> None:
    with pytest.raises(ValueError, match="mask_id_floor"):
        apply_sampling_transform(torch.randn(REAL_VOCAB), mask_id_floor=0)


# --------------------------------------------------------------------------
# Generator/tensor device guard -- the regression lock for the T4 crash
# --------------------------------------------------------------------------
#
# The batched Qwen shadow check crashed on Colab with "Expected a 'cuda' device type
# for generator but found 'cpu'": the seeded generator was made on CPU (the old
# make_generator default), but on the T4 the probs are on CUDA and torch.multinomial
# requires them to match. It reached Colab because the CPU dev pair makes generator
# and tensor devices coincide trivially -- a Mac blind spot. The guard asserts the
# match at the sampling boundary so a future mismatch fails loudly and readably here
# instead of deep in multinomial on a device this machine cannot even run.


def test_generator_device_mismatch_is_caught() -> None:
    """A generator on a different device than probs must raise a clear error.

    Reproduces the T4 bug class locally. MPS gives the M1 a genuine non-CPU device;
    if this torch build lacks MPS generators, the assertion is checked device-
    agnostically so the lock still holds on any machine.
    """
    probs = torch.ones(8) / 8               # CPU tensor
    if torch.backends.mps.is_available():
        try:
            gen = torch.Generator(device="mps")
        except Exception:
            gen = None
        if gen is not None:
            with pytest.raises(RuntimeError, match="generator device"):
                sample_from_probs(probs, generator=gen)
            with pytest.raises(RuntimeError, match="generator device"):
                sample_many(probs, 4, generator=gen)
            return

    # Device-agnostic fallback: exercise the guard directly with a stand-in generator.
    from specdec.sampling import _assert_generator_device

    class _FakeGen:
        device = torch.device("cuda")       # pretend a CUDA generator

    with pytest.raises(RuntimeError, match="generator device"):
        _assert_generator_device(probs, _FakeGen())


def test_matching_generator_device_is_fine() -> None:
    """No false positive: a CPU generator with CPU probs must sample normally."""
    from specdec.seeding import make_generator

    probs = torch.ones(8) / 8
    gen = make_generator(7, device="cpu")
    assert 0 <= int(sample_from_probs(probs, generator=gen)) < 8
    assert sample_many(probs, 5, generator=gen).shape == (5,)


def test_make_generator_lives_on_requested_device() -> None:
    """make_generator must put the RNG on the device it is told -- the source fix."""
    from specdec.seeding import make_generator

    assert make_generator(1, device="cpu").device == torch.device("cpu")


# --------------------------------------------------------------------------
# The guard must catch cross-device, but NOT reject cuda vs cuda:0 (the Cell B trip)
# --------------------------------------------------------------------------
#
# The first guard was too loose (missed CPU-vs-CUDA); the second too tight (rejected
# an unindexed `cuda` generator against a `cuda:0` probs tensor -- the same physical
# device on a single-GPU box). These pin the correct middle: type must match, index
# must match only when both sides carry one. Device-object logic, so they run on any
# machine without CUDA.


class _Dev:
    """Stand-in exposing only ``.device`` -- lets us test the guard's device logic."""

    def __init__(self, dev: str) -> None:
        self.device = torch.device(dev)


def test_guard_accepts_unindexed_vs_indexed_same_type() -> None:
    """`cuda` generator vs `cuda:0` probs must PASS -- the exact case Cell B tripped on."""
    from specdec.sampling import _assert_generator_device

    _assert_generator_device(_Dev("cuda:0"), _Dev("cuda"))    # probs cuda:0, gen cuda
    _assert_generator_device(_Dev("cuda"), _Dev("cuda:0"))    # symmetric
    _assert_generator_device(_Dev("cuda:0"), _Dev("cuda:0"))  # both indexed, match


def test_guard_rejects_different_index_multi_gpu() -> None:
    """`cuda:0` vs `cuda:1` is a genuine multi-GPU mismatch and must FAIL."""
    from specdec.sampling import _assert_generator_device

    with pytest.raises(RuntimeError, match="INDEX"):
        _assert_generator_device(_Dev("cuda:0"), _Dev("cuda:1"))


def test_guard_still_rejects_cross_type() -> None:
    """The ORIGINAL bug -- CPU generator vs CUDA probs -- must still be caught."""
    from specdec.sampling import _assert_generator_device

    with pytest.raises(RuntimeError, match="TYPE"):
        _assert_generator_device(_Dev("cuda:0"), _Dev("cpu"))
    with pytest.raises(RuntimeError, match="TYPE"):
        _assert_generator_device(_Dev("cpu"), _Dev("cuda"))
