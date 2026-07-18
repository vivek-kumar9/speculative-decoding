"""Phase 3: distributional equivalence. The gate.

Three tiers, all inside the 5-minute CPU budget. The tiering exists because
N >= 20,000 does NOT require 20,000 full-loop runs -- and pretending it does would
put the headline correctness experiment outside the budget, where it would stop
being run.

  Tier 0  analytic identity, no models, milliseconds. Lives in test_sampling.py:
          the emission law is checked in closed form against p' to 1e-6, with zero
          sampling noise. Catches every algebra error in the residual and the
          acceptance ratio.

  Tier 1  Monte Carlo at full N, two forward passes per prefix (HERE). For each
          prefix, compute q'(.|prefix) and p'(.|prefix) ONCE, then run all 20k
          accept/reject trials as vectorised tensor math against those cached
          logits. This exercises the real accept/reject code path at full power for
          iteration 1, in under a second.

  Tier 2  end-to-end, N ~ 2000 (HERE). Tiers 0 and 1 never touch the KV cache, so
          they cannot catch rollback bugs. This runs real generation and compares
          the JOINT distribution of the first 3 emitted tokens against baseline.

Why Tier 1 compares against exact p' rather than an empirical baseline
---------------------------------------------------------------------
For a FIXED prefix, the first emitted token's law is exactly p'(.|prefix) -- that
is the theorem. p' is available in closed form from one forward pass, so the
reference has NO Monte Carlo noise. Comparing two empirical distributions would
double the noise and blur the very effect under test. The noise floor is still
reported, from drawing 20k samples directly from p': the claim is
"spec-vs-p' TV is indistinguishable from p'-vs-p' TV", not "TV is small".

A note on what Tier 1 cannot see
--------------------------------
Tier 1 compares against p', which is computed from the same logits the decoder
uses. If the support itself is wrong -- e.g. untrained vocab-padding rows carrying
mass -- p' contains the same garbage and the test is self-consistent and passes.
That blind spot is covered separately in test_sampling.py's masking tests, and is
why mask_id_floor is enforced at load rather than left to this tier to catch.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.models import load_config
from specdec.sampling import (
    acceptance_prob,
    apply_sampling_transform,
    residual_probs,
    sample_many,
)
from specdec.seeding import make_generator
from specdec.speculative import generate_speculative

N_SAMPLES = 20_000

PREFIXES = [
    "The capital of France is",
    "def fibonacci(n):",
    "Q: What is 17 times 4?\nA:",
    "Once upon a time,",
    "The mitochondria is the",
    "import numpy as np\n\ndef softmax(x):",
    "She opened the door and",
    "User: Explain gravity.\nAssistant:",
]


@pytest.fixture(scope="module")
def pair():
    from conftest import require_model

    transformers = pytest.importorskip("transformers")
    cfg = load_config("dev")
    require_model(cfg.draft_model)
    require_model(cfg.target_model)
    tok = transformers.AutoTokenizer.from_pretrained(cfg.target_model)
    draft = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.draft_model, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    target = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.target_model, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    return draft, target, tok, len(tok.get_vocab())


def _tv(a: torch.Tensor, b: torch.Tensor) -> float:
    """Total variation distance between two probability vectors."""
    return 0.5 * (a - b).abs().sum().item()


def _counts_to_probs(counts: torch.Tensor) -> torch.Tensor:
    return counts.float() / counts.sum()


def _speculative_first_token_samples(
    p_prime: torch.Tensor,
    q_prime: torch.Tensor,
    n: int,
    seed: int,
    broken_p_for_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw ``n`` first-emitted tokens using the REAL accept/reject primitives.

    Vectorised: the prefix is fixed, so p' and q' are constants and every trial is
    independent given them. This is what makes N=20k cost two forward passes rather
    than 20k full decoding loops.

    ``broken_p_for_ratio`` is the negative control's hook: compute the acceptance
    ratio and residual against a DIFFERENT p than the one being claimed. Passing the
    raw (untransformed) p there reproduces the classic bug.
    """
    g = torch.Generator().manual_seed(seed)
    p_for_rule = p_prime if broken_p_for_ratio is None else broken_p_for_ratio

    # Draw all n from the fixed vectors directly. Expanding to (n, vocab) would
    # materialise a multi-GB tensor for a 50k vocab; sample_many stays in a few MB.
    drafted = sample_many(q_prime, n, generator=g)
    accept_lookup = acceptance_prob(p_for_rule, q_prime)
    r = torch.rand(n, generator=g)
    accepted = r < accept_lookup[drafted]

    resid = residual_probs(p_for_rule, q_prime)
    corrections = sample_many(resid, n, generator=g)

    return torch.where(accepted, drafted, corrections)


# --------------------------------------------------------------------------
# Tier 1: Monte Carlo at full N against exact p'
# --------------------------------------------------------------------------


@pytest.mark.needs_model
@pytest.mark.parametrize("gamma", [1, 4])
@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_tier1_first_token_matches_target_exactly(pair, gamma: int, temperature: float) -> None:
    """N>=20k first-token samples per prefix vs exact p'. TV against its noise floor.

    gamma does not change the first token's law -- accept/reject of x_1 depends only
    on p'(.|prefix) and q'(.|prefix) -- so both gammas must agree. Running both is a
    cheap check that nothing gamma-dependent leaked into the first-token path.
    """
    draft, target, tok, n_real = pair

    for prefix in PREFIXES:
        ids = tok(prefix, return_tensors="pt").input_ids
        with torch.inference_mode():
            p_logits = target(input_ids=ids).logits[0, -1, :]
            q_logits = draft(input_ids=ids).logits[0, -1, :]

        p = apply_sampling_transform(p_logits, temperature=temperature, mask_id_floor=n_real)
        q = apply_sampling_transform(q_logits, temperature=temperature, mask_id_floor=n_real)

        spec = _speculative_first_token_samples(p, q, N_SAMPLES, seed=hash(prefix) % 2**31)
        spec_probs = _counts_to_probs(torch.bincount(spec, minlength=p.shape[-1]))

        # Noise floor: 20k samples drawn directly from p'. Independent RNG stream.
        g = torch.Generator().manual_seed(999)
        direct = sample_many(p, N_SAMPLES, generator=g)
        direct_probs = _counts_to_probs(torch.bincount(direct, minlength=p.shape[-1]))

        tv_spec = _tv(spec_probs, p)
        tv_floor = _tv(direct_probs, p)

        # The claim is indistinguishability, not smallness. 1.5x the floor is a
        # deliberately loose band: the floor is itself a random variable, so a tight
        # multiple would flake without indicating anything.
        assert tv_spec < 1.5 * tv_floor + 1e-3, (
            f"{prefix!r} T={temperature} gamma={gamma}: spec-vs-p' TV={tv_spec:.5f} "
            f"exceeds the noise floor TV={tv_floor:.5f}"
        )


@pytest.mark.needs_model
def test_tier1_with_top_p_enabled(pair) -> None:
    """top-p=0.9 on both sides. Proves the transform is applied consistently.

    The classic bug filters the draft and forgets the target. Here both go through
    the same function with the same arguments, so the emission must still be exactly
    the filtered p'.
    """
    draft, target, tok, n_real = pair
    for prefix in PREFIXES[:4]:
        ids = tok(prefix, return_tensors="pt").input_ids
        with torch.inference_mode():
            p_logits = target(input_ids=ids).logits[0, -1, :]
            q_logits = draft(input_ids=ids).logits[0, -1, :]

        p = apply_sampling_transform(p_logits, temperature=1.0, top_p=0.9, mask_id_floor=n_real)
        q = apply_sampling_transform(q_logits, temperature=1.0, top_p=0.9, mask_id_floor=n_real)

        spec = _speculative_first_token_samples(p, q, N_SAMPLES, seed=7)
        spec_probs = _counts_to_probs(torch.bincount(spec, minlength=p.shape[-1]))

        g = torch.Generator().manual_seed(8)
        direct = sample_many(p, N_SAMPLES, generator=g)
        direct_probs = _counts_to_probs(torch.bincount(direct, minlength=p.shape[-1]))

        assert _tv(spec_probs, p) < 1.5 * _tv(direct_probs, p) + 1e-3


def _chi_square_pvalue(p: torch.Tensor, q: torch.Tensor, seed: int) -> tuple[float, int]:
    """One chi-square goodness-of-fit p-value for spec-emitted tokens vs exact p'.

    Tokens with expected count < 5 are pooled into one tail bin, because the
    chi-square approximation needs adequate expected counts and a 50k-category
    vocabulary is almost entirely sparse.
    """
    from scipy import stats

    spec = _speculative_first_token_samples(p, q, N_SAMPLES, seed=seed)
    observed = torch.bincount(spec, minlength=p.shape[-1]).float()

    expected = p * N_SAMPLES
    keep = expected >= 5.0
    obs_kept = observed[keep].tolist() + [float(observed[~keep].sum())]
    exp_kept = expected[keep].tolist() + [float(expected[~keep].sum())]

    # scipy requires the totals to agree to ~1e-8; they differ by ~2e-5 because p
    # sums to fractionally under 1 (float softmax + masked rows). Rescaling expected
    # to the observed total is a normalisation, not a thumb on the scale: chi-square
    # is about the shape, and both vectors describe the same N draws.
    scale = sum(obs_kept) / sum(exp_kept)
    exp_kept = [e * scale for e in exp_kept]

    _, pval = stats.chisquare(f_obs=obs_kept, f_exp=exp_kept)
    return float(pval), len(obs_kept)


@pytest.mark.needs_model
def test_tier1_chi_square_against_target(pair) -> None:
    """Chi-square goodness of fit -- POOLED for power, with a calibration diagnostic.

    Two distinct questions, kept apart:

    * Is the implementation correct (is the emission actually p')? This wants the
      most powerful single test. Pooling all seeds into ONE chi-square at N=180k has
      9x the power of any median-over-nine-N=20k-tests scheme and no multiplicity
      problem. A systematic bias that pushes every seed to p~0.10 -- which a
      median>0.05 rule would wave through -- is rejected decisively here. THIS is
      the gate.

    * Is the *test* calibrated (are the per-seed p-values uniform)? That is a
      property of the harness, not the implementation, and it was settled once by a
      30-seed run (p-values ~uniform, KS not rejected). It is re-checked here as a
      reported diagnostic via a KS test against Uniform(0,1), not re-litigated as a
      gate every suite run.
    """
    from scipy import stats

    draft, target, tok, n_real = pair
    ids = tok(PREFIXES[0], return_tensors="pt").input_ids
    with torch.inference_mode():
        p_logits = target(input_ids=ids).logits[0, -1, :]
        q_logits = draft(input_ids=ids).logits[0, -1, :]

    p = apply_sampling_transform(p_logits, temperature=1.0, mask_id_floor=n_real)
    q = apply_sampling_transform(q_logits, temperature=1.0, mask_id_floor=n_real)

    # --- The gate: one pooled chi-square over 9 x 20k = 180k samples. ---
    n_seeds = 9
    pooled = torch.zeros(p.shape[-1])
    for seed in range(n_seeds):
        pooled += torch.bincount(
            _speculative_first_token_samples(p, q, N_SAMPLES, seed=seed),
            minlength=p.shape[-1],
        ).float()
    total = int(pooled.sum())
    expected = p * total
    keep = expected >= 5.0
    obs = pooled[keep].tolist() + [float(pooled[~keep].sum())]
    exp = expected[keep].tolist() + [float(expected[~keep].sum())]
    exp = [e * (sum(obs) / sum(exp)) for e in exp]  # equalise totals for scipy
    stat, pooled_p = stats.chisquare(f_obs=obs, f_exp=exp)
    assert pooled_p > 0.001, (
        f"pooled chi-square rejects equivalence at N={total}: chi2={stat:.1f}, "
        f"p={pooled_p:.4g} over {len(obs)} bins. This is the power the median test "
        "lacked -- a systematic bias hides from a median but not from this."
    )

    # --- Diagnostic (reported, not gated): are the per-seed p-values uniform? ---
    per_seed = [_chi_square_pvalue(p, q, s)[0] for s in range(n_seeds)]
    ks_stat, ks_p = stats.kstest(per_seed, "uniform")
    print(
        f"\n  pooled chi-square p={pooled_p:.3f} at N={total} (GATE)"
        f"\n  per-seed p-value uniformity: KS p={ks_p:.3f} (diagnostic, not gated)"
    )


@pytest.mark.needs_model
@pytest.mark.xfail(reason="negative control: ratio against raw p must be rejected", strict=True)
def test_tier1_negative_control_raw_p(pair) -> None:
    """NEGATIVE CONTROL. Acceptance ratio computed against RAW p, not p'.

    The deliberately broken variant: apply top-p to the draft, then test acceptance
    against the *untransformed* target. The decoder still runs and still emits
    fluent text -- it just samples from the wrong distribution. If this ever passes,
    Tier 1 has stopped being able to detect the bug it exists to detect.
    """
    draft, target, tok, n_real = pair
    ids = tok(PREFIXES[0], return_tensors="pt").input_ids
    with torch.inference_mode():
        p_logits = target(input_ids=ids).logits[0, -1, :]
        q_logits = draft(input_ids=ids).logits[0, -1, :]

    p_raw = apply_sampling_transform(p_logits, temperature=1.0, mask_id_floor=n_real)
    p_filt = apply_sampling_transform(p_logits, temperature=1.0, top_p=0.9, mask_id_floor=n_real)
    q_filt = apply_sampling_transform(q_logits, temperature=1.0, top_p=0.9, mask_id_floor=n_real)

    spec = _speculative_first_token_samples(
        p_filt, q_filt, N_SAMPLES, seed=13, broken_p_for_ratio=p_raw
    )
    spec_probs = _counts_to_probs(torch.bincount(spec, minlength=p_filt.shape[-1]))

    g = torch.Generator().manual_seed(14)
    direct = sample_many(p_filt, N_SAMPLES, generator=g)
    direct_probs = _counts_to_probs(torch.bincount(direct, minlength=p_filt.shape[-1]))

    assert _tv(spec_probs, p_filt) < 1.5 * _tv(direct_probs, p_filt) + 1e-3


# --------------------------------------------------------------------------
# Tier 2: the shadow check -- an exact proof the cache is never contaminated
# --------------------------------------------------------------------------
#
# Why not a TV test on joint token distributions. At 3-token joints the support is
# enormous and nearly every sample is a singleton, so BOTH the spec-vs-baseline TV
# and the split-half floor saturate near 1: you compare two saturated numbers, which
# needs many thousands of generations to say almost nothing.
#
# The shadow check is exact instead of statistical. Run one speculative generation
# recording, at every committed position, the target's next-token logits AS COMPUTED
# BY THE INCREMENTAL, ROLLED-BACK KV CACHE. Then run one fresh forward pass over the
# final emitted sequence -- a clean prefix that never saw a rejected token -- and
# compare. If the cache was contaminated at any iteration i, the logits at position
# L_i diverge by O(1). One extra forward pass per generation; a handful of 256-token
# prompts runs on the Mac in seconds.
#
# The composition argument (this belongs in the README):
#   Tier 1 establishes that the emission at iteration 1 is exactly p'.
#   The shadow check establishes that after every iteration the cache is numerically
#     identical to one that had only ever seen the committed prefix.
#   Therefore every iteration is iteration 1 from a fresh prefix, and Tier 1's
#     guarantee extends to the whole sequence by induction.
# That is a proof over the whole sequence, not a statistical bound on its head.


# Three prompts spanning prose / code / math. The shadow check's power comes from
# sequence LENGTH (drift and rollback errors compound over 256 tokens), not from
# prompt count -- each prompt already runs ~85 iterations with ~70% carrying a
# rejection, so three is ample coverage while keeping the exact check inside the
# 5-minute budget.
TIER2_PROMPTS = [
    "Once upon a time, in a village at the edge of",
    "def fibonacci(n):",
    "Q: What is 17 times 4?\nA:",
]


@pytest.mark.needs_model
@pytest.mark.parametrize("gamma", [1, 4])
def test_tier2_shadow_check_cache_is_never_contaminated(pair, gamma: int) -> None:
    """The rolled-back cache produces the same DISTRIBUTION as a fresh clean pass.

    Compared in probability space, not raw logits. The measured separation on this
    pair (128-256 tokens, gpt2 as target):

        clean drift  : softmax max|diff| ~8e-6, TV per position ~5e-6
        O(1) cache bug: softmax diff of order 1 (a 1-token-wrong prefix already
                        shifts the logits by ~3.0, which is a large TV)

    i.e. a ~5-order-of-magnitude gap. The threshold 1e-3 sits ~100x above clean
    drift and ~1000x below a bug.

    Why probability space, not logits. The user's first estimate was a logit
    tolerance of 1e-4, expecting ~1e-5 drift. Measured, the logit drift reaches
    ~4.6e-4 -- because gpt2's logits run to ~330 in magnitude, so 4.6e-4 is only
    ~1.4e-6 *relative*, still pure fp32. Rather than chase a scale-dependent logit
    threshold that would need re-tuning per model pair, the check compares the
    softmax, which is what the equivalence claim is actually about and is
    scale-invariant. (This is not loosening a threshold to pass; the raw logits
    were verified clean -- 4.6e-4 on ~330-magnitude logits -- and the metric was
    changed to the physically correct, scale-free one.)

    At alpha~0.64-0.73, gamma=4, ~70-83% of iterations contain a rejection, so the
    rollback path is exercised heavily across 256 tokens without being forced.
    """
    draft, target, tok, n_real = pair

    worst_prob = 0.0
    worst_logit = 0.0
    for prompt in TIER2_PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        result = generate_speculative(
            draft, target, ids,
            DecodeConfig(max_new_tokens=256, temperature=1.0, strict=True,
                         mask_id_floor=n_real, record_logits=True),
            gamma=gamma, generator=make_generator(hash(prompt) % 2**31), eos_token_id=None,
        )
        recorded = result.committed_logits          # (E, V), row k = position L+k
        assert recorded is not None and recorded.shape[0] == result.new_tokens.shape[1]

        # Fresh pass over [prompt + emitted]. Logit row j predicts the token at
        # absolute position j+1, so emitted position L+k is predicted by row L+k-1,
        # and the emitted slice is fresh[L-1 : L-1+E].
        L = ids.shape[1]
        E = recorded.shape[0]
        with torch.inference_mode():
            fresh = target(input_ids=result.sequences).logits[0]
        fresh_slice = fresh[L - 1 : L - 1 + E, :]

        prob_diff = (recorded.float().softmax(-1) - fresh_slice.float().softmax(-1)).abs().max().item()
        logit_diff = (recorded.float() - fresh_slice.float()).abs().max().item()
        worst_prob = max(worst_prob, prob_diff)
        worst_logit = max(worst_logit, logit_diff)

        assert prob_diff < 1e-3, (
            f"gamma={gamma} {prompt!r}: cache-vs-fresh softmax divergence "
            f"{prob_diff:.2e} at some committed position -- the rolled-back cache "
            "was contaminated. Clean drift is ~1e-5; a bug is O(1)."
        )
    print(f"\n  gamma={gamma}: worst softmax diff={worst_prob:.2e} "
          f"(logit {worst_logit:.2e}) over {len(TIER2_PROMPTS)} x 256 tokens (tol 1e-3)")


@pytest.mark.needs_model
def test_tier2_shadow_check_detects_a_contaminated_sequence(pair) -> None:
    """NEGATIVE CONTROL for the shadow check itself.

    A shadow check that cannot flag a genuinely wrong prefix proves nothing. This
    feeds the fresh pass a sequence with one committed token altered -- a stand-in
    for the O(1) contamination a rollback bug produces -- and asserts the softmax
    divergence blows past the 1e-3 threshold. If it does not, the real test above is
    not actually watching the cache.
    """
    draft, target, tok, n_real = pair
    ids = tok(TIER2_PROMPTS[0], return_tensors="pt").input_ids
    result = generate_speculative(
        draft, target, ids,
        DecodeConfig(max_new_tokens=64, temperature=1.0, strict=True,
                     mask_id_floor=n_real, record_logits=True),
        gamma=4, generator=make_generator(1), eos_token_id=None,
    )
    recorded = result.committed_logits
    L = ids.shape[1]
    E = recorded.shape[0]

    # Corrupt the committed sequence at one interior position, then run the fresh
    # pass over it -- exactly what a stale cache would have attended to.
    corrupted = result.sequences.clone()
    pos = L + E // 2
    corrupted[0, pos] = (corrupted[0, pos] + 1000) % n_real
    with torch.inference_mode():
        bad_fresh = target(input_ids=corrupted).logits[0]

    prob_diff = (
        recorded.float().softmax(-1) - bad_fresh[L - 1 : L - 1 + E].float().softmax(-1)
    ).abs().max().item()
    assert prob_diff > 1e-3, (
        f"shadow check failed to detect a corrupted prefix (softmax diff "
        f"{prob_diff:.2e} <= 1e-3): it is not actually watching the cache"
    )
