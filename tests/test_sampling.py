"""Tier 0: analytic identities for the sampling transform and the rejection rule.

No models, no cache and no sampling noise. These tests check the algebra of speculative
sampling against closed-form answers, using the implementation's own functions.

The main claim (Theorem 1 in both Leviathan and Chen) is that one speculative step emits
exactly the target distribution. For a single draft token:

  P(emit t) = P(draft proposed t) * P(accept t)  +  P(reject) * P(residual gives t)
            = q'(t) * min(1, p'(t)/q'(t))        +  (1 - beta) * norm(max(0, p'-q'))(t)
            = min(q'(t), p'(t))                  +  max(0, p'(t) - q'(t))
            = p'(t)                                                    [exactly]

The last step splits on sign: where p' >= q' it is q' + (p' - q') = p', and where p' <
q' it is p' + 0 = p'. The normalising constant of the residual is exactly ``1 - beta``.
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
    """Two independent random probability vectors from a given RNG stream.

    Normalised uniforms are enough, because the identity holds for any pair of
    distributions.
    """
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(vocab, generator=g)
    q = torch.rand(vocab, generator=g)
    return p / p.sum(), q / q.sum()


def _emission_distribution(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """Closed-form output distribution, built from the implementation's functions.

    It is put together here from ``acceptance_prob`` and ``residual_probs`` and not in
    the library. If the library computed it, the same bug could be in the formula and in
    the decoder, and the test would pass.
    """
    accept = acceptance_prob(p_prime, q_prime)      # min(1, p'/q') per token
    beta = (q_prime * accept).sum()                 # P(accept) marginalised over the draft
    residual = residual_probs(p_prime, q_prime)     # norm(max(0, p'-q'))
    return q_prime * accept + (1.0 - beta) * residual


# --------------------------------------------------------------------------
# The main identity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_emission_is_exactly_target(seed: int) -> None:
    """One speculative step emits exactly p'."""
    p, q = _random_pair(seed)
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


@pytest.mark.parametrize("seed", range(6))
def test_emission_is_normalised(seed: int) -> None:
    p, q = _random_pair(seed)
    assert abs(_emission_distribution(p, q).sum().item() - 1.0) < TOL


def test_emission_exact_when_draft_equals_target(seed: int = 0) -> None:
    """If q' == p' the draft is never rejected and the output is still exactly p'."""
    p, _ = _random_pair(seed)
    emission = _emission_distribution(p, p)
    assert torch.max((emission - p).abs()).item() < TOL
    assert abs(acceptance_rate(p, p).item() - 1.0) < TOL


def test_emission_exact_when_draft_is_adversarial() -> None:
    """No overlap: every draft token is rejected, and the output is still p'.

    alpha == 0, so the draft doesn't help, but the result must be correct. It comes from
    the residual, which equals p' here.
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
    """temperature=0 gives a one-hot."""
    logits = torch.randn(4, VOCAB, generator=torch.Generator().manual_seed(1))
    probs = apply_sampling_transform(logits, temperature=0.0)
    assert torch.allclose(probs.sum(-1), torch.ones(4), atol=TOL)
    assert (probs.max(-1).values == 1.0).all()
    assert torch.equal(probs.argmax(-1), logits.argmax(-1))


def test_greedy_acceptance_collapses_to_argmax_agreement() -> None:
    """The greedy rule follows from the general one.

    With one-hot p' and q', ``min(1, p'/q')`` at the draft's token is 1 when the two
    argmaxes are equal and 0 otherwise. On rejection the residual is a one-hot on the
    target's argmax. So the output is the target's greedy token, without a separate
    branch in the decoder.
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
    """Even a tiny top_p must not give an empty set."""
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
# Both sides must use the same transform
# --------------------------------------------------------------------------


def test_emission_exact_under_top_p_when_both_sides_transformed() -> None:
    """p' and q' both filtered -> the output is exactly p'.

    This is the case the algorithm runs in.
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
    """Negative control: comparing raw p with filtered q' must fail.

    A common bug applies top-p to the draft and tests against the untransformed target.
    The text is still fluent, but from the wrong distribution. If this ever passes, the
    suite can no longer detect the bug.

    ``strict=True`` makes an unexpected pass count as a failure.
    """
    g = torch.Generator().manual_seed(7)
    p_logits = torch.randn(VOCAB, generator=g)
    q_logits = torch.randn(VOCAB, generator=g)

    p_raw = apply_sampling_transform(p_logits, temperature=1.0)  # not filtered
    p_filtered = apply_sampling_transform(p_logits, temperature=1.0, top_p=0.9)
    q_filtered = apply_sampling_transform(q_logits, temperature=1.0, top_p=0.9)

    # Acceptance and residual use raw p, but the claim is about p'.
    emission = _emission_distribution(p_raw, q_filtered)
    assert torch.max((emission - p_filtered).abs()).item() < TOL


# --------------------------------------------------------------------------
# Vocabulary padding: untrained embedding rows must never be emitted
# --------------------------------------------------------------------------
#
# config.vocab_size is often larger than len(tokenizer). Qwen2.5 pads 151665 real tokens
# to 151936. The 271 extra rows are untrained and match no token, but they have logits.
# The residual norm(max(0, p' - q')) covers the whole vector, so a rejection can emit an
# id that doesn't decode. An all-zero embedding row gives logit 0.0, which is above
# every real token with a negative logit.
#
# gpt2 has no padding (50257 == 50257), so these cases are synthetic.

PADDED_VOCAB = 40
REAL_VOCAB = 32          # ids 32..39 are untrained padding


def _padded_logits(seed: int, pad_logit: float = 5.0) -> torch.Tensor:
    """Logits whose padding rows have high values.

    Real tokens get modest logits and the untrained rows a large one, like an all-zero
    embedding row that ranks above real tokens.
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
    """Shows the bug: without the mask, the untrained rows have most of the mass."""
    probs = apply_sampling_transform(_padded_logits(0), temperature=1.0)
    assert probs[REAL_VOCAB:].sum().item() > 0.9


def test_mask_applies_before_greedy_argmax() -> None:
    """Greedy must not pick padding either.

    An untrained row can be the argmax, so the mask has to come before the argmax.
    """
    logits = _padded_logits(1)
    assert int(logits.argmax()) >= REAL_VOCAB, "test setup: padding should win unmasked"
    probs = apply_sampling_transform(logits, temperature=0.0, mask_id_floor=REAL_VOCAB)
    assert int(probs.argmax()) < REAL_VOCAB


def test_residual_cannot_emit_padding_when_both_sides_masked() -> None:
    """The residual must have no mass on padding.

    With p' and q' both masked, max(0, p' - q') is zero on the padding rows, so the
    correction token always decodes.
    """
    p = apply_sampling_transform(_padded_logits(2), temperature=1.0, mask_id_floor=REAL_VOCAB)
    q = apply_sampling_transform(_padded_logits(3), temperature=1.0, mask_id_floor=REAL_VOCAB)
    residual = residual_probs(p, q)
    assert residual[REAL_VOCAB:].sum().item() == 0.0
    for _ in range(200):
        assert int(sample_from_probs(residual)) < REAL_VOCAB


@pytest.mark.xfail(reason="negative control: without the mask the residual emits padding ids", strict=True)
def test_negative_control_unmasked_residual_emits_padding() -> None:
    """Negative control: without the mask, padding ids are emitted.

    If this ever passes, the test probably no longer covers the padded case.
    """
    # Different padding logits, so the residual has mass there.
    p = apply_sampling_transform(_padded_logits(2, pad_logit=6.0), temperature=1.0)
    q = apply_sampling_transform(_padded_logits(3, pad_logit=2.0), temperature=1.0)
    residual = residual_probs(p, q)
    assert residual[REAL_VOCAB:].sum().item() == 0.0


def test_emission_identity_still_exact_under_masking() -> None:
    """With the mask, the output is still exactly p'.

    The mask only limits which tokens are possible.
    """
    p = apply_sampling_transform(_padded_logits(4), temperature=1.0, mask_id_floor=REAL_VOCAB)
    q = apply_sampling_transform(_padded_logits(5), temperature=1.0, mask_id_floor=REAL_VOCAB)
    emission = _emission_distribution(p, q)
    assert torch.max((emission - p).abs()).item() < TOL


def test_asymmetric_masking_breaks_the_acceptance_ratio() -> None:
    """Masking only one side is a bug, and this shows its effect.

    If the draft is masked and the target isn't, the output is no longer p'.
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
    """A model without padding (mask_id_floor == vocab) must not be affected.

    gpt2 is this case: 50257 == 50257.
    """
    logits = torch.randn(REAL_VOCAB, generator=torch.Generator().manual_seed(9))
    a = apply_sampling_transform(logits, temperature=1.0)
    b = apply_sampling_transform(logits, temperature=1.0, mask_id_floor=REAL_VOCAB)
    assert torch.allclose(a, b)


def test_invalid_mask_floor_rejected() -> None:
    with pytest.raises(ValueError, match="mask_id_floor"):
        apply_sampling_transform(torch.randn(REAL_VOCAB), mask_id_floor=0)


# --------------------------------------------------------------------------
# Generator and tensor must be on the same device
# --------------------------------------------------------------------------
#
# The batched Qwen shadow check crashed on Colab with "Expected a 'cuda' device type for
# generator but found 'cpu'". The generator was created on CPU (the old make_generator
# default) while the probs were on CUDA. The CPU dev pair can't show this, because both
# are on CPU there. The check in sample_from_probs now gives a clear error.


def test_generator_device_mismatch_is_caught() -> None:
    """A generator on a different device than probs must raise a clear error.

    MPS gives the M1 a second device to test with. If this torch build has no MPS
    generators, a stand-in generator is used.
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

    # Fallback: test the check directly with a stand-in generator.
    from specdec.sampling import _assert_generator_device

    class _FakeGen:
        device = torch.device("cuda")  # pretends to be a CUDA generator

    with pytest.raises(RuntimeError, match="generator device"):
        _assert_generator_device(probs, _FakeGen())


def test_matching_generator_device_is_fine() -> None:
    """A CPU generator with CPU probs must work normally."""
    from specdec.seeding import make_generator

    probs = torch.ones(8) / 8
    gen = make_generator(7, device="cpu")
    assert 0 <= int(sample_from_probs(probs, generator=gen)) < 8
    assert sample_many(probs, 5, generator=gen).shape == (5,)


def test_make_generator_lives_on_requested_device() -> None:
    """make_generator must put the RNG on the device it is given."""
    from specdec.seeding import make_generator

    assert make_generator(1, device="cpu").device == torch.device("cpu")


# --------------------------------------------------------------------------
# Different devices must fail, but cuda vs cuda:0 must pass
# --------------------------------------------------------------------------
#
# The first version of this check missed CPU vs CUDA. The second rejected a `cuda`
# generator with `cuda:0` probs, which are the same device on a single-GPU machine. The
# type must match, and the index only when both have one. These tests only compare
# device objects, so they run without CUDA.


class _Dev:
    """Stand-in with only ``.device``, to test the device check."""

    def __init__(self, dev: str) -> None:
        self.device = torch.device(dev)


def test_guard_accepts_unindexed_vs_indexed_same_type() -> None:
    """`cuda` generator with `cuda:0` probs must pass."""
    from specdec.sampling import _assert_generator_device

    _assert_generator_device(_Dev("cuda:0"), _Dev("cuda"))    # probs cuda:0, gen cuda
    _assert_generator_device(_Dev("cuda"), _Dev("cuda:0"))    # symmetric
    _assert_generator_device(_Dev("cuda:0"), _Dev("cuda:0"))  # both indexed, match


def test_guard_rejects_different_index_multi_gpu() -> None:
    """`cuda:0` with `cuda:1` is a real multi-GPU mismatch and must fail."""
    from specdec.sampling import _assert_generator_device

    with pytest.raises(RuntimeError, match="INDEX"):
        _assert_generator_device(_Dev("cuda:0"), _Dev("cuda:1"))


def test_guard_still_rejects_cross_type() -> None:
    """A CPU generator with CUDA probs must still fail."""
    from specdec.sampling import _assert_generator_device

    with pytest.raises(RuntimeError, match="TYPE"):
        _assert_generator_device(_Dev("cuda:0"), _Dev("cpu"))
    with pytest.raises(RuntimeError, match="TYPE"):
        _assert_generator_device(_Dev("cpu"), _Dev("cuda"))
