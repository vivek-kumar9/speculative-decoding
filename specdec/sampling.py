"""Sampling transform and the accept/reject functions.

Notation
--------
Follows Leviathan et al. (2023):

  p  = TARGET model distribution   (the one the output has to match)
  q  = DRAFT  model distribution   (the cheap proposal)

Chen et al. (2023) use the opposite: their ``q`` is the target and their ``p`` is the
draft. Mixing the two inverts the acceptance ratio, and the output still looks fluent.

A prime (``p_prime``, ``q_prime``) means the distribution after the sampling transform.
The acceptance test uses p' and q', never raw logits or a mix of the two. See
:func:`apply_sampling_transform`.

Pure functions
--------------
Everything here is a pure function of probability vectors or logits, with no model,
cache or global state. So ``tests/test_sampling.py`` can check the algebra without
loading a model (Tier 0), and Tier 1 can run 20k Monte Carlo trials on cached logits
without a forward pass per trial.
"""

from __future__ import annotations

import torch

# Probabilities below this count as zero. Stops the p'/q' ratio from dividing by a tiny
# value that only comes from float error in a softmax.
_EPS = 1e-10


def apply_sampling_transform(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    mask_id_floor: int | None = None,
) -> torch.Tensor:
    """Turn raw logits into a normalised probability vector.

    Draft and target must both go through this function before the acceptance test. A
    common bug is to compare raw p with a top-p-filtered q. The text still looks
    plausible, but the output distribution is wrong.

    The order is mask -> temperature -> top-k -> top-p. The mask is first because masked
    tokens don't exist.

    Args:
        logits: ``(..., vocab)`` raw model logits.
        temperature: softmax temperature. ``0`` means greedy and gives a one-hot vector.
        top_k: keep only the ``k`` most likely tokens, or None.
        top_p: keep the smallest set of top tokens whose total probability reaches ``top_p`` (nucleus sampling), or None.
        mask_id_floor: set every logit at index >= this to ``-inf``. Pass ``len(tokenizer)`` when the embedding is larger than the real vocabulary.

    Returns:
        ``(..., vocab)`` probabilities summing to 1 along the last dim.

    Vocabulary padding:
        ``config.vocab_size`` is often larger than ``len(tokenizer)``. Qwen2.5 pads 151665 real tokens to 151936. The 271 extra rows are untrained and match no token, but they have logits like any other row.

        The residual ``norm(max(0, p' - q'))`` covers the whole vector, and the untrained rows of the two models are unrelated, so the residual can put mass on an id that doesn't decode. An all-zero embedding row gives logit ``0.0``, which is above every real token with a negative logit.

        The mask must be the same for draft and target. Masking only one changes p' relative to q' and breaks the acceptance ratio. :func:`specdec.models.load_pair` gets ``mask_id_floor`` from the tokenizer, checks that both models agree on it and saves it in every results JSON.

    Greedy:
        At ``temperature == 0`` this returns a one-hot vector on the argmax. With p' and q' both one-hot, ``min(1, p'(x)/q'(x))`` is 1 when the two argmaxes are equal and 0 otherwise, and the residual ``norm(max(0, p' - q'))`` is a one-hot on the target's argmax. So the general rule gives the target's greedy sequence, and the decoding loop needs no separate branch.
    """
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be >= 1 or None, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1] or None, got {top_p}")
    if mask_id_floor is not None and mask_id_floor <= 0:
        raise ValueError(f"mask_id_floor must be >= 1 or None, got {mask_id_floor}")

    logits = logits.float()

    # Mask the untrained padding rows first, before temperature, truncation and the
    # greedy argmax. Their logits are arbitrary and can be higher than those of real
    # tokens.
    if mask_id_floor is not None and mask_id_floor < logits.shape[-1]:
        ids = torch.arange(logits.shape[-1], device=logits.device)
        logits = logits.masked_fill(ids >= mask_id_floor, float("-inf"))

    # Greedy: one-hot on argmax. Ties go to the lowest index, like torch.argmax, so this
    # matches the baseline exactly.
    if temperature == 0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs

    logits = logits / temperature

    if top_k is not None:
        k = min(top_k, logits.shape[-1])
        kth = logits.topk(k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
        cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        # Keep every token up to and including the one that crosses top_p, so the set is
        # never empty.
        drop_sorted = cumulative - sorted_logits.softmax(dim=-1) >= top_p
        drop = drop_sorted.scatter(-1, sorted_idx, drop_sorted)
        logits = logits.masked_fill(drop, float("-inf"))

    return logits.softmax(dim=-1)


def acceptance_prob(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """Per-token acceptance probability ``min(1, p'(x) / q'(x))``.

    Leviathan Algorithm 1 accepts draft token x_i when ``r_i <= p_i(x)/q_i(x)`` for
    ``r_i ~ U(0,1)``. The ``min(1, .)`` is implicit there. It is written out here so the
    result is a real probability that the tests can sum over.

    Where ``q'(x) == 0`` the ratio is undefined and this returns 1.0. The decoder never
    reaches that case, since the draft can't propose such a token, but the analytic
    tests need a value.
    """
    ratio = p_prime / q_prime.clamp_min(_EPS)
    ratio = torch.where(q_prime > _EPS, ratio, torch.ones_like(ratio))
    return ratio.clamp(max=1.0)


def residual_probs(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """The distribution ``norm(max(0, p' - q'))`` that is sampled on rejection.

    This is Leviathan's ``p'(x) <- norm(max(0, p_{n+1}(x) - q_{n+1}(x)))`` and Chen's
    ``(q(x) - p(x))_+``. Sampling the correction from this and not from p' is what makes
    the overall output exactly p'.

    The normalising constant is ``1 - beta``, where beta is the acceptance rate at this
    position (Leviathan, proof of Theorem 1). If the two distributions are identical,
    the residual is all zero. That can't happen after a rejection, but the function
    returns p' in that case to avoid NaNs.
    """
    residual = (p_prime - q_prime).clamp_min(0.0)
    total = residual.sum(dim=-1, keepdim=True)
    return torch.where(total > _EPS, residual / total.clamp_min(_EPS), p_prime)


def _assert_generator_device(probs: torch.Tensor, generator: torch.Generator | None) -> None:
    """Check that the generator and the tensor it samples are on the same device.

    On the CPU dev machine they always are. On CUDA a mismatch crashes inside
    ``torch.multinomial`` with an unclear traceback, so it is checked here first. Don't
    fix a mismatch by moving ``probs`` to the generator's device, because that samples
    off-device and changes timing and reproducibility. Create the generator on the
    model's device (see specdec.seeding.make_generator).

    Device types must match. The index must match only when both have one, because
    ``cuda`` and ``cuda:0`` are the same device on a single-GPU machine. ``cuda:0`` vs
    ``cuda:1`` and CPU vs CUDA still fail.
    """
    if generator is None:
        return
    gd, pd = generator.device, probs.device
    if gd.type != pd.type:
        raise RuntimeError(
            f"generator device {gd} != probs device {pd} (different device TYPE). "
            "Create the RNG on the model's device: make_generator(seed, "
            "device=model.device). This is the CUDA generator-mismatch the CPU dev "
            "pair cannot surface."
        )
    if gd.index is not None and pd.index is not None and gd.index != pd.index:
        raise RuntimeError(
            f"generator device {gd} != probs device {pd} (different device INDEX: a "
            "multi-GPU mismatch). Create the RNG on the exact tensor device: "
            "make_generator(seed, device=next(model.parameters()).device)."
        )


def sample_from_probs(
    probs: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw one token index per row from a normalised probability vector.

    Returns shape ``(...,)``, without the vocab dim.
    """
    _assert_generator_device(probs, generator)
    flat = probs.reshape(-1, probs.shape[-1])
    drawn = torch.multinomial(flat, num_samples=1, generator=generator)
    return drawn.reshape(probs.shape[:-1])


def sample_many(
    probs: torch.Tensor, n: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw ``n`` i.i.d. token indices from one probability vector.

    Use this and not ``sample_from_probs(probs.expand(n, V))`` when the distribution is
    fixed. Expanding builds an ``(n, V)`` tensor, and 20k x 50k floats is ~4GB.
    ``torch.multinomial`` with ``replacement=True`` needs only a few MB.
    """
    if probs.dim() != 1:
        raise ValueError(f"sample_many expects a 1-D probability vector, got {tuple(probs.shape)}")
    _assert_generator_device(probs, generator)
    return torch.multinomial(probs, num_samples=n, replacement=True, generator=generator)


def acceptance_rate(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """The exact acceptance rate ``beta = sum_x min(p'(x), q'(x))``.

    Leviathan Corollary 3.6: ``alpha = E(min(p, q))``, so beta is one minus the total
    variation distance between p' and q'. The measured alpha can be checked against
    this.
    """
    return torch.minimum(p_prime, q_prime).sum(dim=-1)
