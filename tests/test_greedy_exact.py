"""Speculative greedy decoding must equal baseline greedy decoding, token for token.

At ``temperature=0`` the transform makes p' and q' one-hot, so ``min(1, p'(x)/q'(x))``
is 1 when the draft's argmax equals the target's argmax and 0 otherwise, and the
residual is a one-hot on the target's argmax. The output must then be the target's
greedy sequence. The decoder has no ``if temperature == 0`` branch, so this tests the
general code path, including the transform and the cache.

The test uses few prompts and long sequences. Greedy decoding is deterministic, so more
prompts don't add statistical power, and ScriptedDraft (tests/test_speculative.py)
already covers every rollback path. A real model adds two things:

  1. **Cache drift over long sequences.** An off-by-one can survive 32 tokens and still break 256.
  2. **Realistic acceptance patterns**, with runs of easy and hard tokens.

12 prompts (3 per domain) x 256 tokens catch more drift than 50 x 32 at a similar cost.

This is marked ``generation_volume`` because it generates a lot of text, so it runs on
Colab (``make test-colab``) and not in ``make test``.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.models import load_config
from specdec.speculative import generate_speculative

# 12 prompts, 3 per domain. Acceptance rate differs a lot by domain, so one domain
# wouldn't cover all rollback cases. Each prompt is open-ended enough to run for 256
# tokens without an early EOS.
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

MAX_NEW = 256  # long enough for cache drift to show


@pytest.fixture(scope="module")
def pair():
    """The dev pair. The draft has to disagree with the target sometimes."""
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
    """Greedy continuations from the target, computed once and shared across gammas.

    The baseline doesn't depend on gamma, and it is the slowest part of the test.
    """
    _, target, tok = pair
    out = {}
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        out[prompt] = generate_baseline(
            target,
            ids,
            DecodeConfig(max_new_tokens=MAX_NEW, temperature=0.0, strict=True),
            eos_token_id=None,  # fixed length, so an early stop can't hide drift
        ).new_tokens[0].tolist()
    return out


@pytest.mark.needs_model
@pytest.mark.generation_volume
@pytest.mark.parametrize("gamma", [1, 4])
def test_speculative_greedy_is_identical_to_baseline_greedy(
    pair, baselines, gamma: int
) -> None:
    """12 x 256 tokens, no divergence allowed."""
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
            # Report the index where it diverged, since everything before it matched.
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

    # If the draft always agreed, nothing was rejected and the rollback and residual
    # code never ran, so the test would show nothing.
    alpha = total_accepted / total_proposed
    assert 0.0 < alpha < 1.0, (
        f"alpha={alpha:.3f} at gamma={gamma}: the rejection path was never "
        "exercised, so this test proves nothing about rollback"
    )
    print(f"\n  gamma={gamma}: alpha={alpha:.3f} over {total_proposed} proposals")


@pytest.mark.needs_model
def test_greedy_is_not_special_cased(pair) -> None:
    """The decoder must not contain a temperature==0 branch.

    With a separate branch, the greedy test would say nothing about the code that runs
    at temperature > 0.
    """
    import inspect

    from specdec import speculative

    src = inspect.getsource(speculative.generate_speculative).lower()
    for smell in ("temperature == 0", "temperature==0", "if greedy", "argmax"):
        assert smell not in src, (
            f"found {smell!r} in the speculative decoder: greedy must fall out of "
            "the general path, not be special-cased"
        )
