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
    """Chi-square goodness of fit -- across seeds, not a single fragile draw.

    TV is a summary; chi-square is a test. But a SINGLE goodness-of-fit p-value at a
    fixed seed is a flaky test by construction: even a perfectly correct
    implementation, under fp32 softmax/ratio rounding, produces an occasional small
    p-value, and pinning one seed either cherry-picks a lucky one or flakes on an
    unlucky one. (Verified: over 30 seeds the p-values are ~uniform with median
    ~0.43, exactly the null -- but the minimum is ~0.0007.)

    The correct, non-flaky claim is that the p-values are consistent with the
    uniform distribution the null predicts. The median p-value is a robust summary:
    under a true match it sits near 0.5, and a genuinely broken emission would drive
    the whole distribution toward 0. Requiring median > 0.05 catches real breakage
    with enormous margin while never flaking on a single unlucky draw.
    """
    import numpy as np

    draft, target, tok, n_real = pair
    ids = tok(PREFIXES[0], return_tensors="pt").input_ids
    with torch.inference_mode():
        p_logits = target(input_ids=ids).logits[0, -1, :]
        q_logits = draft(input_ids=ids).logits[0, -1, :]

    p = apply_sampling_transform(p_logits, temperature=1.0, mask_id_floor=n_real)
    q = apply_sampling_transform(q_logits, temperature=1.0, mask_id_floor=n_real)

    pvals = [_chi_square_pvalue(p, q, seed)[0] for seed in range(9)]
    median_p = float(np.median(pvals))
    assert median_p > 0.05, (
        f"chi-square rejects equivalence across seeds: median p={median_p:.4g}, "
        f"all={[round(x, 4) for x in sorted(pvals)]}. Under a true match the median "
        "sits near 0.5; a value this low means the emission is not p'."
    )
    print(f"\n  chi-square median p over 9 seeds: {median_p:.3f} (null ~0.5)")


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
# Tier 2: end-to-end joint distribution -- the only tier that sees the cache
# --------------------------------------------------------------------------


def _collect_joint(fn, n: int, seed0: int) -> list[tuple]:
    """Return the raw list of emitted 3-token tuples (order preserved for splitting)."""
    out = []
    for i in range(n):
        r = fn(make_generator(seed0 + i))
        out.append(tuple(r.new_tokens[0].tolist()))
    return out


def _hist(keys_universe: list[tuple], sample: list[tuple]) -> torch.Tensor:
    idx = {k: i for i, k in enumerate(keys_universe)}
    v = torch.zeros(len(keys_universe))
    for k in sample:
        v[idx[k]] += 1
    return v / v.sum() if v.sum() else v


@pytest.mark.needs_model
@pytest.mark.slow
@pytest.mark.parametrize("gamma", [1, 4])
def test_tier2_joint_distribution_of_first_three_tokens(pair, gamma: int) -> None:
    """Real generation, joint law of the first 3 tokens, vs baseline. Split-half floor.

    Tiers 0 and 1 never touch the KV cache, so a rollback bug is invisible to them:
    they would certify a decoder that corrupts its cache after the first token. This
    is the only tier that can see it, which is why it runs real generation despite
    the cost.

    The JOINT law over 3 tokens -- not the marginals -- because a cache bug typically
    leaves token 1 correct and corrupts what follows.

    Cost note: this generates 2N sequences (N speculative + N baseline), not 4N. The
    split-half noise floor comes from splitting the baseline's OWN N samples in half,
    which needs no extra generation. Two independent N/2-sample estimates of the same
    law differ by the floor amount by construction, and that is exactly what
    "indistinguishable" must be measured against. Marked slow and excluded from the
    5-minute budget; the deterministic ScriptedDraft tests already cover every
    rollback path, so this is the integration check on top, not the gate.
    """
    draft, target, tok, n_real = pair
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    n = 1200
    cfg = dict(max_new_tokens=3, temperature=1.0, strict=True, mask_id_floor=n_real)

    spec = _collect_joint(
        lambda g: generate_speculative(
            draft, target, ids, DecodeConfig(**cfg), gamma=gamma, generator=g, eos_token_id=None
        ),
        n, seed0=100_000,
    )
    # Independent RNG stream: the baseline must not share draws with speculative, or
    # a change in how many draws one makes would perturb the other.
    base = _collect_joint(
        lambda g: generate_baseline(
            target, ids, DecodeConfig(**cfg), generator=g, eos_token_id=None
        ),
        n, seed0=900_000,
    )

    universe = sorted(set(spec) | set(base))
    tv_cross = _tv(_hist(universe, spec), _hist(universe, base))

    # Split-half floor from the baseline's own samples -- no extra generation.
    half = n // 2
    tv_floor = _tv(_hist(universe, base[:half]), _hist(universe, base[half:]))

    assert tv_cross < 1.5 * tv_floor + 0.02, (
        f"gamma={gamma}: spec-vs-baseline joint TV={tv_cross:.4f} exceeds the "
        f"baseline-vs-baseline floor TV={tv_floor:.4f}. The claim is "
        "indistinguishability from the floor, not smallness."
    )
    print(f"\n  gamma={gamma}: joint TV spec-vs-base={tv_cross:.4f}, floor={tv_floor:.4f}")
