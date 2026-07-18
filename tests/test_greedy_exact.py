"""Phase 2 hard gate: speculative greedy == baseline greedy, token for token.

Pass/fail, not a tolerance. At ``temperature=0`` the transform makes p' and q'
one-hot, so ``r < min(1, p'(x)/q'(x))`` is 1 exactly when the draft's argmax equals
the target's argmax and 0 otherwise, and the residual collapses to a one-hot on the
target's argmax. Greedy speculative decoding therefore *provably* emits the
target's greedy sequence. This test exists to check that the property falls out of
the **general code path** -- there is no ``if temperature == 0`` branch in the
decoder, and if someone adds one, or breaks the transform, or mis-crops the cache,
this is what notices.

Few prompts, long sequences -- and why
--------------------------------------
Greedy parity is *deterministic*, so extra prompts buy no statistical power. They
buy code-path coverage only, and ScriptedDraft (tests/test_speculative.py) already
covers every rollback path exhaustively and by construction. What a real-model gate
uniquely adds is what a stub cannot fake:

  1. **Long-sequence cache drift.** An off-by-one that survives 32 tokens may still
     corrupt 256. Drift compounds with length, not with prompt count.
  2. **Realistic alpha patterns.** Real agree/disagree runs -- streaks of easy
     tokens, clusters of hard ones -- rather than a scripted schedule.

So this trades count for length: 12 prompts (3 per domain) x 256 tokens catches
more drift than 50 x 32 at similar cost.

Tier: this is ``generation_volume`` -- its cost is many autoregressive generations,
so it runs on the GPU/Colab measurement tier (``make test-colab``), NOT the Mac
correctness gate. That is a split by NEED, not runtime: it is still a correctness
test (exact token identity), but volume generation is a GPU concern. The Mac gate's
rollback coverage comes from the deterministic ScriptedDraft tests, which need no
volume generation; this gate adds long-sequence drift and realistic alpha on the GPU.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.models import load_config
from specdec.speculative import generate_speculative

# 12 prompts, 3 per domain. Acceptance rate swings sharply by domain, so a
# single-domain set would exercise a narrow band of accepted-length behaviour and
# miss whole rollback regimes. Each is open-ended enough to sustain 256 tokens
# without collapsing into immediate EOS.
PROMPTS = [
    # prose
    "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet hole",
    "The history of the Roman Empire began with a small settlement on the Tiber, and",
    "She opened the door and found, to her considerable surprise,",
    # code
    "import numpy as np\n\ndef softmax(x):\n    \"\"\"Numerically stable softmax.\"\"\"\n",
    "class BinaryTree:\n    def __init__(self, value):\n",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    # math / reasoning
    "Q: What is 17 times 4?\nA: Let me work through this step by step.\n",
    "To find the area of a circle, we start with the radius. The formula is",
    "If a train travels 60 miles in 2 hours, then its average speed is",
    # chat / dialogue
    "User: Can you explain what machine learning is?\nAssistant: Certainly.",
    "Q: What's the best way to learn a new language?\nA:",
    "Hi there! I was wondering if you could help me understand",
]

MAX_NEW = 256  # long enough for cache drift to compound and show itself


@pytest.fixture(scope="module")
def pair():
    """The real dev pair. A genuinely-disagreeing draft is the point."""
    from conftest import require_model

    transformers = pytest.importorskip("transformers")
    cfg = load_config("dev")
    require_model(cfg.draft_model)
    require_model(cfg.target_model)

    tok = transformers.AutoTokenizer.from_pretrained(cfg.target_model)
    draft = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.draft_model, dtype=torch.float32
    ).eval()
    target = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.target_model, dtype=torch.float32
    ).eval()
    return draft, target, tok


@pytest.fixture(scope="module")
def baselines(pair):
    """Target greedy continuations, computed once and shared across gammas.

    The baseline does not depend on gamma, so recomputing it per gamma would
    double the most expensive part of the gate for nothing.
    """
    _, target, tok = pair
    out = {}
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        out[prompt] = generate_baseline(
            target,
            ids,
            DecodeConfig(max_new_tokens=MAX_NEW, temperature=0.0, strict=True),
            eos_token_id=None,  # fixed length: drift must not be masked by early stop
        ).new_tokens[0].tolist()
    return out


@pytest.mark.needs_model
@pytest.mark.generation_volume
@pytest.mark.parametrize("gamma", [1, 4])
def test_speculative_greedy_is_identical_to_baseline_greedy(
    pair, baselines, gamma: int
) -> None:
    """HARD PASS/FAIL over 12 x 256 tokens. Any divergence is a bug in our code."""
    draft, target, tok = pair
    divergences: list[str] = []
    total_proposed = 0
    total_accepted = 0

    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        spec = generate_speculative(
            draft,
            target,
            ids,
            DecodeConfig(max_new_tokens=MAX_NEW, temperature=0.0, strict=True),
            gamma=gamma,
            eos_token_id=None,
        )
        total_proposed += spec.stats["proposed_draft_tokens"]
        total_accepted += spec.stats["accepted_draft_tokens"]

        got = spec.new_tokens[0].tolist()
        want = baselines[prompt]
        if got != want:
            # Report WHERE it diverged: the index localises a drift bug far better
            # than the decoded text, since everything before it matched.
            idx = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
            divergences.append(
                f"  {prompt[:44]!r} diverged at token {idx}/{MAX_NEW}\n"
                f"    baseline: ...{tok.decode(want[max(0, (idx or 0) - 6):(idx or 0) + 6])!r}\n"
                f"    spec:     ...{tok.decode(got[max(0, (idx or 0) - 6):(idx or 0) + 6])!r}"
            )

    assert not divergences, (
        f"speculative greedy diverged from baseline greedy on "
        f"{len(divergences)}/{len(PROMPTS)} prompts at gamma={gamma}:\n"
        + "\n".join(divergences[:4])
    )

    # Guard against a vacuous pass. If the draft agreed everywhere, nothing was
    # ever rejected, the rollback and residual paths never ran, and this test
    # would be green while checking almost nothing.
    alpha = total_accepted / total_proposed
    assert 0.0 < alpha < 1.0, (
        f"alpha={alpha:.3f} at gamma={gamma}: the rejection path was never "
        "exercised, so this test proves nothing about rollback"
    )
    print(f"\n  gamma={gamma}: alpha={alpha:.3f} over {total_proposed} proposals")


@pytest.mark.needs_model
def test_greedy_is_not_special_cased(pair) -> None:
    """The decoder must contain no temperature==0 branch.

    Greedy correctness has to be a *consequence* of the general rule, not a
    parallel implementation of it -- otherwise the greedy gate stops being evidence
    about the code path that actually runs at temperature > 0.
    """
    import inspect

    from specdec import speculative

    src = inspect.getsource(speculative.generate_speculative).lower()
    for smell in ("temperature == 0", "temperature==0", "if greedy", "argmax"):
        assert smell not in src, (
            f"found {smell!r} in the speculative decoder: greedy must fall out of "
            "the general path, not be special-cased"
        )
