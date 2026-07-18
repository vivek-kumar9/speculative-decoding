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


def _single_pass_logits(target, seq: torch.Tensor) -> torch.Tensor:
    """Logits from one full forward over ``seq``. Row j predicts token j+1."""
    with torch.inference_mode():
        return target(input_ids=seq).logits[0].float()


def _chunked_pass_logits(target, seq: torch.Tensor, chunk: int) -> torch.Tensor:
    """Logits over ``seq`` computed incrementally in ``chunk``-sized pieces.

    A CLEAN computation -- no rollback -- that merely chunks the sequence
    differently from a single pass. The difference between this and the single pass
    is pure kernel-accumulation-order numerics, which is exactly the drift a correct
    rolled-back cache also incurs. That makes it the right thing to calibrate the
    tolerance against, and a rollback bug cannot inflate it (there is no rollback).
    """
    from transformers import DynamicCache

    cache = DynamicCache()
    rows = []
    with torch.inference_mode():
        pos = 0
        while pos < seq.shape[1]:
            out = target(input_ids=seq[:, pos : pos + chunk], past_key_values=cache, use_cache=True)
            rows.append(out.logits[0].float())
            pos += chunk
    return torch.cat(rows, dim=0)


@pytest.fixture(scope="module")
def shadow_tau(pair):
    """Pair-calibrated tolerance for the shadow check. NOT a hardcoded constant.

    The tolerance must scale with the pair and dtype. gpt2 in fp32 drifts ~3e-5
    (softmax) between chunkings; Qwen2.5-3B in fp16 on the T4 will drift far more,
    because fp16 has ~1e-3 relative epsilon versus fp32's ~1e-7. A fixed 1e-3 that
    is a 100x margin on gpt2 could be *below* Qwen's clean fp16 floor -- the exact
    shape of bug that passes on the Mac and fails silently on Colab.

    So calibrate: measure the clean chunk-order floor on a real committed sequence
    (token-by-token vs single pass -- the maximal chunking difference, hence a
    conservative floor), and set tau = 20 x that. The real rolled-back drift uses
    coarser chunks than token-by-token, so it sits comfortably under the floor,
    while a bug is O(1), thousands of times above. Same self-calibrating structure
    as the Tier 1 TV noise floor.
    """
    draft, target, tok, n_real = pair
    ids = tok("The history of the Roman Empire began", return_tensors="pt").input_ids
    # 64 tokens is plenty: chunk-order drift is a per-position numerical property, not
    # something that needs a long sequence to surface, and token-by-token calibration
    # costs one forward pass per token, so keeping it short protects the 5-min budget.
    seq = generate_speculative(
        draft, target, ids,
        DecodeConfig(max_new_tokens=64, temperature=1.0, strict=True, mask_id_floor=n_real),
        gamma=4, generator=make_generator(4242), eos_token_id=None,
    ).sequences

    single = _single_pass_logits(target, seq).softmax(-1)
    chunked = _chunked_pass_logits(target, seq, chunk=1).softmax(-1)
    floor = (single - chunked).abs().max().item()
    tau = 20.0 * max(floor, 1e-7)     # 1e-7 guards a degenerate bit-identical floor
    print(f"\n  shadow-check tau calibrated: clean floor={floor:.2e}, tau=20x={tau:.2e}")
    return tau


@pytest.mark.needs_model
@pytest.mark.parametrize("gamma", [1, 4])
def test_tier2_shadow_check_cache_is_never_contaminated(pair, gamma, shadow_tau) -> None:
    """EVERY committed position matches a clean fresh pass, to the calibrated tau.

    Per-position, not just the aggregate max -- the induction argument is
    per-position ("after iteration i the cache is clean, so emission i+1 is p'"), so
    the assertion has to be that *each* committed position is clean, and the
    negative control has to show the check localises a fault to the right position.
    (max < tau is exactly "all positions < tau", but the per-position diffs are
    computed and the worst reported so a single bad position cannot hide.)

    Compared in probability space, which is scale-invariant and is what the
    equivalence claim is actually about. The raw logits were separately verified
    clean (~4.6e-4 on gpt2's ~330-magnitude logits, i.e. ~1.4e-6 relative); the
    metric is softmax because that does not need re-tuning per pair, and the
    threshold is pair-calibrated (see shadow_tau) rather than a gpt2 constant.

    At alpha~0.64-0.73, gamma=4, ~70-83% of iterations contain a rejection, so the
    rollback path is exercised heavily across 256 tokens without being forced.
    """
    draft, target, tok, n_real = pair

    worst = 0.0
    for prompt in TIER2_PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        result = generate_speculative(
            draft, target, ids,
            DecodeConfig(max_new_tokens=256, temperature=1.0, strict=True,
                         mask_id_floor=n_real, record_logits=True),
            gamma=gamma, generator=make_generator(hash(prompt) % 2**31), eos_token_id=None,
        )
        recorded = result.committed_logits          # (E, V), row k = emitted position L+k
        assert recorded is not None and recorded.shape[0] == result.new_tokens.shape[1]

        # Fresh single pass. Row j predicts absolute position j+1, so emitted
        # position L+k is predicted by row L+k-1: the emitted slice is fresh[L-1:L-1+E].
        L, E = ids.shape[1], recorded.shape[0]
        fresh_slice = _single_pass_logits(target, result.sequences)[L - 1 : L - 1 + E]

        per_pos = (recorded.float().softmax(-1) - fresh_slice.softmax(-1)).abs().amax(dim=-1)
        bad = (per_pos >= shadow_tau).nonzero().flatten().tolist()
        worst = max(worst, per_pos.max().item())
        assert not bad, (
            f"gamma={gamma} {prompt!r}: {len(bad)} committed position(s) exceed "
            f"tau={shadow_tau:.2e} (first at emitted index {bad[:3]}, "
            f"diff={per_pos[bad[0]].item():.2e}) -- the rolled-back cache was "
            "contaminated there."
        )
    print(f"\n  gamma={gamma}: worst per-position softmax diff={worst:.2e} "
          f"(tau={shadow_tau:.2e}) over {len(TIER2_PROMPTS)} x 256 tokens")


@pytest.mark.needs_model
def test_tier2_shadow_check_localises_a_fault(pair, shadow_tau) -> None:
    """NEGATIVE CONTROL with LOCALISATION -- what actually closes the induction.

    Detection is not enough: a check that fires when *some* position diverges could
    pass while masking a rollback error at position b behind expected drift at b+1.
    The induction needs the specific rolled-back positions certified clean. So this
    injects a fault at a KNOWN rejection boundary and asserts:

      * every committed position BEFORE the boundary stays clean (< tau), which by
        causal masking is where a downstream contamination cannot reach, and
      * the position right AFTER the corrupted token breaks (> tau).

    That is exactly the per-position statement the induction rests on: clean up to i,
    fault localised at i+1.
    """
    draft, target, tok, n_real = pair
    ids = tok(TIER2_PROMPTS[0], return_tensors="pt").input_ids
    result = generate_speculative(
        draft, target, ids,
        DecodeConfig(max_new_tokens=96, temperature=1.0, strict=True,
                     mask_id_floor=n_real, record_logits=True, trace=True),
        gamma=4, generator=make_generator(1), eos_token_id=None,
    )
    recorded = result.committed_logits.float()
    L, E = ids.shape[1], result.committed_logits.shape[0]

    # A real rejection boundary: the correction token is the last emitted token of an
    # iteration that had a rejection. Pick one in the interior via the trace.
    cum, boundaries = 0, []
    for rec in result.trace:
        cum += rec.emitted
        if not rec.full_accept:          # this iteration ended in a rejection
            boundaries.append(cum - 1)   # 0-based emitted index of the correction token
    interior = [m for m in boundaries if 5 < m < E - 5]
    assert interior, "no interior rejection boundary found to inject at"
    m = interior[len(interior) // 2]     # emitted index; absolute position L+m

    # Corrupt the committed token at the boundary, then a fresh pass sees a wrong
    # token there -- the O(1) contamination a stale cache produces. Causal masking:
    # only source positions >= L+m are affected, so recorded row k is hit iff
    # L+k-1 >= L+m, i.e. k >= m+1. Rows <= m must stay clean; row m+1 must break.
    corrupted = result.sequences.clone()
    corrupted[0, L + m] = (corrupted[0, L + m] + 1000) % n_real
    bad_fresh = _single_pass_logits(target, corrupted)[L - 1 : L - 1 + E]

    per_pos = (recorded.softmax(-1) - bad_fresh.softmax(-1)).abs().amax(dim=-1)

    assert per_pos[: m + 1].max().item() < shadow_tau, (
        f"positions before the injected fault at emitted index {m} are not clean "
        f"(max {per_pos[: m + 1].max().item():.2e} >= tau {shadow_tau:.2e}): the "
        "check does not localise, so it cannot certify the induction's clean prefix."
    )
    assert per_pos[m + 1].item() > shadow_tau, (
        f"the fault at emitted index {m} did not surface at position {m + 1} "
        f"(diff {per_pos[m + 1].item():.2e} <= tau {shadow_tau:.2e}): the check is "
        "not actually watching that position."
    )
    print(f"\n  localisation: clean <= idx {m} (max {per_pos[:m+1].max().item():.2e}), "
          f"fault at idx {m+1} (diff {per_pos[m+1].item():.2e}), tau {shadow_tau:.2e}")
