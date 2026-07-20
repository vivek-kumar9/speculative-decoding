"""Sampling transforms and the speculative accept/reject primitives.

Notation
--------
This project follows **Leviathan et al. (2023)** throughout:

    p  = TARGET model distribution   (the one we must reproduce exactly)
    q  = DRAFT  model distribution   (the cheap proposal)

Chen et al. (2023) use the *opposite* convention (their ``q`` is the target and
their ``p`` is the draft). Both papers describe the same algorithm. Mixing the two
conventions inverts the acceptance ratio, which still produces fluent-looking text
while silently sampling from the wrong distribution -- so the convention is stated
here once and never re-derived.

A prime (``p_prime``, ``q_prime``) denotes a distribution *after* the sampling
transform. The acceptance test is defined on the post-transform distributions
p' and q', never on raw logits and never on a mix of the two. See
:func:`apply_sampling_transform`.

Purity
------
Every function below is a pure function of probability vectors (or logits) and
carries no model, no cache and no global state. This is deliberate and load
bearing: it is what allows the correctness suite to verify the algebra of the
rejection rule against closed-form answers with no model loaded at all
(``tests/test_sampling.py`` Tier 0), and to run 20k Monte Carlo trials against
cached logits without re-running a forward pass per trial (Tier 1). If these
primitives were buried inside the decoding loop, neither test could exist.
"""

from __future__ import annotations

import torch

# Probability mass below which we treat a distribution entry as exactly zero.
# Guards the p'/q' ratio against dividing by a denormal that only exists because
# of float error in a softmax.
_EPS = 1e-10


def apply_sampling_transform(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    mask_id_floor: int | None = None,
) -> torch.Tensor:
    """Map raw logits to a normalised probability vector.

    This is *the* transform. Both the draft and the target must be pushed through
    this same function before the acceptance test compares them. Applying a
    filter to one side but not the other (the classic bug: comparing raw p
    against a top-p-filtered q) breaks the equivalence guarantee while still
    producing plausible text.

    Order is mask -> temperature -> top-k -> top-p. The mask comes first because it
    is a statement about which tokens *exist*, not a preference among them.

    Args:
        logits: ``(..., vocab)`` raw model logits.
        temperature: softmax temperature. ``0`` means greedy and yields a one-hot
            vector -- see the note on greedy degeneracy below.
        top_k: keep only the ``k`` highest-probability tokens, or None.
        top_p: keep the smallest prefix of tokens whose cumulative probability
            reaches ``top_p`` (nucleus sampling), or None.
        mask_id_floor: set every logit at index >= this to ``-inf``. Pass
            ``len(tokenizer)`` when the model's embedding is padded beyond the real
            vocabulary. See below -- this is not optional hygiene.

    Returns:
        ``(..., vocab)`` probabilities summing to 1 along the last dim.

    Vocabulary padding:
        A model's ``config.vocab_size`` frequently exceeds ``len(tokenizer)`` --
        Qwen2.5 pads 151665 real tokens up to 151936 so the embedding matrix tiles
        nicely. Those 271 rows are **untrained** and correspond to no token, yet
        they carry logits like any other row.

        This is not a rounding concern, it is a correctness bug with teeth. The
        residual ``norm(max(0, p' - q'))`` spans the whole logit vector, and the two
        models' untrained rows are independently arbitrary -- so the residual can
        put mass on an id that decodes to nothing. An all-zero embedding row yields
        logit ``0.0``, which ranks *above* every rare-but-real token whose logit is
        negative, not below it. The failure is a rejection away.

        Masking must be applied **identically to draft and target**. That is load
        bearing: masking one side and not the other changes p' relative to q' and
        silently corrupts the acceptance ratio -- the exact class of bug this
        module's single-transform design exists to prevent.

        :func:`specdec.models.load_pair` derives ``mask_id_floor`` from the
        tokenizer, asserts the two models agree on it, and records it in every
        results JSON.

    Greedy degeneracy:
        At ``temperature == 0`` this returns a one-hot vector on the argmax. That
        is not a special case bolted on for convenience -- it is what makes the
        general speculative rule collapse to the correct greedy rule. With p' and
        q' both one-hot, ``min(1, p'(x)/q'(x))`` is 1 exactly when the draft's
        argmax equals the target's argmax and 0 otherwise, and the residual
        ``norm(max(0, p' - q'))`` collapses to a one-hot on the target's argmax.
        So greedy speculative decoding provably emits the target's greedy
        sequence, with no branch in the decoding loop.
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

    # Mask untrained padding rows FIRST -- before temperature, before truncation,
    # and before the greedy argmax. An untrained row's logit is arbitrary and can
    # out-rank real tokens, so it has to be removed from the support rather than
    # merely made unlikely.
    if mask_id_floor is not None and mask_id_floor < logits.shape[-1]:
        ids = torch.arange(logits.shape[-1], device=logits.device)
        logits = logits.masked_fill(ids >= mask_id_floor, float("-inf"))

    # Greedy: one-hot on argmax. Ties break to the lowest index, matching
    # torch.argmax, so this stays bit-for-bit consistent with the baseline.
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
        # Keep every token up to and including the one that crosses top_p, so the
        # kept set always has mass >= top_p and is never empty.
        drop_sorted = cumulative - sorted_logits.softmax(dim=-1) >= top_p
        drop = drop_sorted.scatter(-1, sorted_idx, drop_sorted)
        logits = logits.masked_fill(drop, float("-inf"))

    return logits.softmax(dim=-1)


def acceptance_prob(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """Per-token acceptance probability ``min(1, p'(x) / q'(x))``.

    Leviathan Algorithm 1 accepts draft token x_i when ``r_i <= p_i(x)/q_i(x)``
    for ``r_i ~ U(0,1)``; since r is uniform on (0,1) the ``min(1, .)`` is
    implicit there but we make it explicit so this function returns a genuine
    probability that the tests can integrate against.

    Where ``q'(x) == 0`` the draft cannot have proposed x, so the ratio is
    undefined; we return 1.0 for those entries. That choice is unreachable in the
    decoding loop (a token with zero draft mass is never sampled from the draft)
    but keeps the function total, which matters for the analytic tests.
    """
    ratio = p_prime / q_prime.clamp_min(_EPS)
    ratio = torch.where(q_prime > _EPS, ratio, torch.ones_like(ratio))
    return ratio.clamp(max=1.0)


def residual_probs(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """The adjusted distribution ``norm(max(0, p' - q'))`` sampled on rejection.

    This is Leviathan's ``p'(x) <- norm(max(0, p_{n+1}(x) - q_{n+1}(x)))`` and
    Chen's ``(q(x) - p(x))_+``. Sampling the correction from *this* rather than
    from p' is what makes the overall emission exactly p'.

    The normalising constant is ``1 - beta`` where beta is the acceptance rate at
    this position (Leviathan, proof of Theorem 1). When the two distributions are
    identical the residual is all-zero and the constant is 0; that state is
    unreachable on rejection (rejection implies they differ somewhere), but we
    fall back to p' rather than emit NaNs so the function stays total.
    """
    residual = (p_prime - q_prime).clamp_min(0.0)
    total = residual.sum(dim=-1, keepdim=True)
    return torch.where(total > _EPS, residual / total.clamp_min(_EPS), p_prime)


def _assert_generator_device(probs: torch.Tensor, generator: torch.Generator | None) -> None:
    """The generator and the tensor it samples must be on the same physical device.

    This guard exists because the failure it catches is invisible on the CPU dev
    machine -- there generator and tensors trivially agree -- but crashes deep inside
    ``torch.multinomial`` on CUDA with an opaque traceback. Asserting at the sampling
    boundary turns a Mac blind spot into a loud, readable error. Do NOT "fix" a
    mismatch by moving ``probs`` to the generator's device: that would silently sample
    off-device and perturb both timing and reproducibility. The generator must be
    created on the model's device (see specdec.seeding.make_generator).

    The comparison is by device **type**, with the **index** required only when both
    sides carry one. ``cuda`` and ``cuda:0`` are the same physical device on a
    single-GPU box (``cuda`` resolves to ``cuda:0``), so rejecting that pair was
    over-strict. But a genuine multi-GPU ``cuda:0`` vs ``cuda:1`` split, and any
    CPU-vs-CUDA mismatch, still fail. The point is to catch cross-device sampling,
    not to reject an unindexed-vs-indexed CUDA pair.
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
            f"generator device {gd} != probs device {pd} (different device INDEX -- a "
            "multi-GPU mismatch). Create the RNG on the exact tensor device: "
            "make_generator(seed, device=next(model.parameters()).device)."
        )


def sample_from_probs(
    probs: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw one token index per row from a normalised probability vector.

    Returns shape ``(...,)`` -- the trailing vocab dim is consumed.
    """
    _assert_generator_device(probs, generator)
    flat = probs.reshape(-1, probs.shape[-1])
    drawn = torch.multinomial(flat, num_samples=1, generator=generator)
    return drawn.reshape(probs.shape[:-1])


def sample_many(
    probs: torch.Tensor, n: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw ``n`` i.i.d. token indices from a SINGLE probability vector.

    Use this instead of ``sample_from_probs(probs.expand(n, V))`` when the
    distribution is fixed. Expanding materialises an ``(n, V)`` tensor -- 20k x 50k
    floats is ~4GB -- and on a memory-starved machine that swaps for minutes.
    ``torch.multinomial`` with ``replacement=True`` draws all n from the length-V
    vector directly, in a few MB.
    """
    if probs.dim() != 1:
        raise ValueError(f"sample_many expects a 1-D probability vector, got {tuple(probs.shape)}")
    _assert_generator_device(probs, generator)
    return torch.multinomial(probs, num_samples=n, replacement=True, generator=generator)


def acceptance_rate(p_prime: torch.Tensor, q_prime: torch.Tensor) -> torch.Tensor:
    """The exact acceptance rate ``beta = sum_x min(p'(x), q'(x))``.

    Leviathan Corollary 3.6: ``alpha = E(min(p, q))``, i.e. beta is one minus the
    total variation distance between p' and q'. Computed in closed form here, so
    the benchmark's *measured* alpha has something exact to be checked against.
    """
    return torch.minimum(p_prime, q_prime).sum(dim=-1)
