"""Phase 3: distributional equivalence. All three tiers fit in the 5-minute CPU budget.

  Tier 0  analytic identity, no models. In test_sampling.py: the output probability is checked in closed form against p' to 1e-6, with no sampling noise. Catches algebra errors in the residual and the acceptance ratio.

  Tier 1  Monte Carlo with N >= 20,000 and two forward passes per prefix (here). For each prefix, compute q'(.|prefix) and p'(.|prefix) once, then run all 20k accept/reject trials as tensor operations on those logits. This tests the accept/reject code for iteration 1 in under a second, without 20,000 full decoding runs.

  Tier 2  end-to-end on real generation, N ~ 2000, comparing the first 3 emitted tokens with the baseline (here). Tiers 0 and 1 never use the KV cache, so they can't catch rollback bugs.

Why Tier 1 compares with exact p'
---------------------------------
For a fixed prefix, the first emitted token follows p'(.|prefix) exactly, and p' comes
from one forward pass, so the reference has no Monte Carlo noise. Comparing two sampled
distributions would double the noise. The noise floor is still reported, from 20k
samples drawn directly from p'. The claim is that the TV of spec vs p' is no larger than
that floor.

What Tier 1 can't detect
------------------------
p' comes from the same logits the decoder uses. If untrained vocab-padding rows carry
mass, p' contains them too and the test passes. The masking tests in test_sampling.py
cover this, and mask_id_floor is enforced at load.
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
    """Draw ``n`` first-emitted tokens with the real accept/reject functions.

    The prefix is fixed, so p' and q' are constants and the trials are independent.
    N=20k then costs two forward passes and not 20k decoding runs.

    ``broken_p_for_ratio`` is for the negative control. It computes the acceptance ratio
    and residual with a different p than the one being claimed. Passing the raw p
    reproduces a common bug.
    """
    g = torch.Generator().manual_seed(seed)
    p_for_rule = p_prime if broken_p_for_ratio is None else broken_p_for_ratio

    # Draw all n from the fixed vectors. Expanding to (n, vocab) would build a multi-GB
    # tensor for a 50k vocab, and sample_many needs a few MB.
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
    """N>=20k first-token samples per prefix vs exact p', compared with the noise floor.

    The first token's distribution doesn't depend on gamma, because accepting x_1 only
    depends on p'(.|prefix) and q'(.|prefix). Both gammas must agree.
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

        # Noise floor: 20k samples drawn directly from p', with a separate RNG stream.
        g = torch.Generator().manual_seed(999)
        direct = sample_many(p, N_SAMPLES, generator=g)
        direct_probs = _counts_to_probs(torch.bincount(direct, minlength=p.shape[-1]))

        tv_spec = _tv(spec_probs, p)
        tv_floor = _tv(direct_probs, p)

        # The TV should be about the same as the noise floor. 1.5x is a loose limit
        # because the floor is random too, and a tight one would fail now and then.
        assert tv_spec < 1.5 * tv_floor + 1e-3, (
            f"{prefix!r} T={temperature} gamma={gamma}: spec-vs-p' TV={tv_spec:.5f} "
            f"exceeds the noise floor TV={tv_floor:.5f}"
        )


@pytest.mark.needs_model
def test_tier1_with_top_p_enabled(pair) -> None:
    """top-p=0.9 on both sides, to check that the transform is applied the same way.

    A common bug filters the draft and not the target. Here both go through the same
    function, so the output must follow the filtered p' exactly.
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
    """One chi-square goodness-of-fit p-value for emitted tokens vs exact p'.

    Tokens with expected count < 5 are pooled into one bin, because the chi-square
    approximation needs large enough counts and most of the 50k vocabulary is rare.
    """
    from scipy import stats

    spec = _speculative_first_token_samples(p, q, N_SAMPLES, seed=seed)
    observed = torch.bincount(spec, minlength=p.shape[-1]).float()

    expected = p * N_SAMPLES
    keep = expected >= 5.0
    obs_kept = observed[keep].tolist() + [float(observed[~keep].sum())]
    exp_kept = expected[keep].tolist() + [float(expected[~keep].sum())]

    # scipy needs the totals to agree to ~1e-8. They differ by ~2e-5 because p sums to
    # slightly under 1 (float softmax and masked rows). Rescaling expected to the
    # observed total doesn't change the shape being tested.
    scale = sum(obs_kept) / sum(exp_kept)
    exp_kept = [e * scale for e in exp_kept]

    _, pval = stats.chisquare(f_obs=obs_kept, f_exp=exp_kept)
    return float(pval), len(obs_kept)


@pytest.mark.needs_model
def test_tier1_chi_square_against_target(pair) -> None:
    """Chi-square goodness of fit on pooled samples, plus a calibration check.

    * Does the output follow p'? All seeds are pooled into one chi-square at N=180k,
      which has 9x the samples of a single N=20k test. A small bias that puts every seed
      at p~0.10 would pass a "median > 0.05" rule, but it fails here. This decides pass
      or fail.

    * Are the per-seed p-values uniform? This checks the test itself and not the
      implementation. An earlier 30-seed run showed roughly uniform p-values. It is
      reported here with a KS test against Uniform(0,1) and doesn't affect the result.
    """
    from scipy import stats

    draft, target, tok, n_real = pair
    ids = tok(PREFIXES[0], return_tensors="pt").input_ids
    with torch.inference_mode():
        p_logits = target(input_ids=ids).logits[0, -1, :]
        q_logits = draft(input_ids=ids).logits[0, -1, :]

    p = apply_sampling_transform(p_logits, temperature=1.0, mask_id_floor=n_real)
    q = apply_sampling_transform(q_logits, temperature=1.0, mask_id_floor=n_real)

    # --- Pass/fail: one pooled chi-square over 9 x 20k = 180k samples. ---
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
    exp = [e * (sum(obs) / sum(exp)) for e in exp]  # equal totals for scipy
    stat, pooled_p = stats.chisquare(f_obs=obs, f_exp=exp)
    assert pooled_p > 0.001, (
        f"pooled chi-square rejects equivalence at N={total}: chi2={stat:.1f}, "
        f"p={pooled_p:.4g} over {len(obs)} bins. This is the power the median test "
        "lacked."
    )

    # --- Reported only: are the per-seed p-values uniform? ---
    per_seed = [_chi_square_pvalue(p, q, s)[0] for s in range(n_seeds)]
    ks_stat, ks_p = stats.kstest(per_seed, "uniform")
    print(
        f"\n  pooled chi-square p={pooled_p:.3f} at N={total} (GATE)"
        f"\n  per-seed p-value uniformity: KS p={ks_p:.3f} (diagnostic, not gated)"
    )


@pytest.mark.needs_model
@pytest.mark.xfail(reason="negative control: ratio against raw p must be rejected", strict=True)
def test_tier1_negative_control_raw_p(pair) -> None:
    """Negative control: acceptance ratio computed with raw p and not p'.

    top-p is applied to the draft, but the acceptance test uses the untransformed
    target. The decoder still emits fluent text, but from the wrong distribution. If
    this ever passes, Tier 1 can no longer detect this bug.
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
# Tier 2: the shadow check
# --------------------------------------------------------------------------
#
# A TV test on joint token distributions doesn't work here. With 3-token joints nearly
# every sample is unique, so both the TV and its noise floor are close to 1, and many
# thousands of generations would be needed.
#
# The shadow check is exact. Run one speculative generation and record the target's
# next-token logits at every committed position, as computed by the rolled-back KV
# cache. Then run one fresh forward pass over the final sequence, which never saw a
# rejected token, and compare. If the cache was wrong at any iteration, the logits after
# it differ by O(1). This costs one extra forward pass per generation, so a few
# 256-token prompts run on the Mac in seconds.
#
# Together with Tier 1 this covers the whole sequence (also explained in the README):
#   Tier 1 shows that the output at iteration 1 is exactly p'.
#   The shadow check shows that after every iteration the cache matches one that has only seen the committed prefix.
#   So every iteration is like iteration 1 from a fresh prefix, and by induction the result holds for the whole sequence.


# Three prompts: prose, code and math. Drift and rollback errors build up with length,
# so 256 tokens matter more than many prompts. Each prompt runs ~85 iterations and ~70%
# of them have a rejection.
TIER2_PROMPTS = [
    "Once upon a time, in a village at the edge of",
    "def fibonacci(n):",
    "Q: What is 17 times 4?\nA:",
]


def _single_pass_logits(target, seq: torch.Tensor) -> torch.Tensor:
    """Logits from one full forward pass over ``seq``. Row j predicts token j+1."""
    with torch.inference_mode():
        return target(input_ids=seq).logits[0].float()


def _chunked_pass_logits(target, seq: torch.Tensor, chunk: int) -> torch.Tensor:
    """Logits over ``seq`` computed in ``chunk``-sized pieces, with no rollback.

    The difference between this and a single pass is only numerical drift, the same
    drift a correct rolled-back cache has. A rollback bug can't affect it, so it is used
    to set the tolerance.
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
def shadow_cal(pair):
    """Tolerance for the shadow check, measured on the loaded target.

    Uses specdec.shadow.calibrate_tau, so the Mac test and the Colab stage share the
    same calibration. The tolerance is measured in every run and never reused: a tau
    from gpt2/fp32 (~5e-4) isn't valid for Qwen/fp16, where normal drift is much larger
    (fp16 relative epsilon ~1e-3 vs fp32's ~1e-7).
    The returned dict records the device and dtype.
    """
    from specdec.shadow import calibrate_tau

    draft, target, tok, n_real = pair
    cal = calibrate_tau(target, tok, n_real, draft, calib_tokens=64)
    print(f"\n  shadow tau (live): floor={cal['clean_chunk_order_floor']:.2e} "
          f"tau={cal['tau']:.2e} on {cal['calibration_device']}/{cal['calibration_dtype']}")
    return cal


@pytest.mark.needs_model
@pytest.mark.parametrize("gamma", [1, 4])
def test_tier2_shadow_check_cache_is_never_contaminated(pair, gamma, shadow_cal) -> None:
    """Every committed position matches a fresh pass, within tau.

    The induction argument needs every single position to be clean, so each one is
    checked and not only the maximum. The negative control below shows that the check
    finds a fault at the right position.

    The calibration device and dtype must match those of the tested generation. Device,
    dtype, floor, tau and the worst difference are written to results/.
    """
    import json
    from pathlib import Path

    draft, target, tok, n_real = pair
    tau = shadow_cal["tau"]

    # Calibration must use the same device and dtype as the test.
    test_dev = str(next(target.parameters()).device)
    test_dt = str(next(target.parameters()).dtype)
    assert shadow_cal["calibration_device"] == test_dev and shadow_cal["calibration_dtype"] == test_dt, (
        f"tau calibrated on {shadow_cal['calibration_device']}/{shadow_cal['calibration_dtype']} "
        f"but generation runs on {test_dev}/{test_dt}."
    )

    worst = 0.0
    per_prompt = []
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

        # Fresh single pass. Row j predicts absolute position j+1, so emitted position
        # L+k is predicted by row L+k-1, and the emitted slice is fresh[L-1:L-1+E].
        L, E = ids.shape[1], recorded.shape[0]
        fresh_slice = _single_pass_logits(target, result.sequences)[L - 1 : L - 1 + E]

        per_pos = (recorded.float().softmax(-1) - fresh_slice.softmax(-1)).abs().amax(dim=-1)
        bad = (per_pos >= tau).nonzero().flatten().tolist()
        worst = max(worst, per_pos.max().item())
        per_prompt.append({"prompt": prompt[:40], "worst_diff": per_pos.max().item()})
        assert not bad, (
            f"gamma={gamma} {prompt!r}: {len(bad)} committed position(s) exceed "
            f"tau={tau:.2e} (first at emitted index {bad[:3]}, "
            f"diff={per_pos[bad[0]].item():.2e}): the rolled-back cache was "
            "contaminated there."
        )

    # Save where and how tau was measured.
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"shadow_check_dev_cpu_gamma{gamma}.json").write_text(json.dumps({
        **shadow_cal, "test_device": test_dev, "test_dtype": test_dt, "gamma": gamma,
        "max_new_tokens": 256, "worst_softmax_diff": worst, "passed": worst < tau,
        "per_prompt": per_prompt, "publishable": False, "timing": False,
    }, indent=2))
    print(f"\n  gamma={gamma}: worst per-position softmax diff={worst:.2e} "
          f"(tau={tau:.2e}) over {len(TIER2_PROMPTS)} x 256 tokens")


@pytest.mark.needs_model
def test_tier2_shadow_check_localises_a_fault(pair, shadow_cal) -> None:
    """Negative control: a fault must show up at the right position.

    It isn't enough that some position differs. The induction needs the rolled-back
    positions themselves to be clean. So this injects a fault at a known rejection
    boundary and asserts:

      * every committed position before the boundary stays clean (< tau), since causal masking stops the fault from reaching them;
      * the position right after the corrupted token breaks (> tau).
    """
    draft, target, tok, n_real = pair
    tau = shadow_cal["tau"]
    ids = tok(TIER2_PROMPTS[0], return_tensors="pt").input_ids
    result = generate_speculative(
        draft, target, ids,
        DecodeConfig(max_new_tokens=96, temperature=1.0, strict=True,
                     mask_id_floor=n_real, record_logits=True, trace=True),
        gamma=4, generator=make_generator(1), eos_token_id=None,
    )
    recorded = result.committed_logits.float()
    L, E = ids.shape[1], result.committed_logits.shape[0]

    # The correction token is the last emitted token of an iteration with a rejection.
    # Pick one in the interior from the trace.
    cum, boundaries = 0, []
    for rec in result.trace:
        cum += rec.emitted
        if not rec.full_accept:          # this iteration ended in a rejection
            boundaries.append(cum - 1)   # 0-based emitted index of the correction token
    interior = [m for m in boundaries if 5 < m < E - 5]
    assert interior, "no interior rejection boundary found to inject at"
    m = interior[len(interior) // 2]     # emitted index; absolute position L+m

    # Corrupt the committed token at the boundary, so the fresh pass sees a wrong token
    # there. With causal masking only source positions >= L+m are affected, so recorded
    # row k is hit iff L+k-1 >= L+m, i.e. k >= m+1. Rows <= m must stay clean and row
    # m+1 must break.
    corrupted = result.sequences.clone()
    corrupted[0, L + m] = (corrupted[0, L + m] + 1000) % n_real
    bad_fresh = _single_pass_logits(target, corrupted)[L - 1 : L - 1 + E]

    per_pos = (recorded.softmax(-1) - bad_fresh.softmax(-1)).abs().amax(dim=-1)

    assert per_pos[: m + 1].max().item() < tau, (
        f"positions before the injected fault at emitted index {m} are not clean "
        f"(max {per_pos[: m + 1].max().item():.2e} >= tau {tau:.2e}): the "
        "check does not localise, so it cannot certify the induction's clean prefix."
    )
    assert per_pos[m + 1].item() > tau, (
        f"the fault at emitted index {m} did not surface at position {m + 1} "
        f"(diff {per_pos[m + 1].item():.2e} <= tau {tau:.2e}): the check is "
        "not actually watching that position."
    )
    print(f"\n  localisation: clean <= idx {m} (max {per_pos[:m+1].max().item():.2e}), "
          f"fault at idx {m+1} (diff {per_pos[m+1].item():.2e}), tau {tau:.2e}")
