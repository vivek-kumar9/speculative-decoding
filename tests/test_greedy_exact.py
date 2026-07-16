"""Phase 2 hard gate: speculative greedy == baseline greedy, token for token.

This is pass/fail, not a tolerance. At ``temperature=0`` the sampling transform
makes p' and q' one-hot, so the general acceptance rule
``r < min(1, p'(x)/q'(x))`` becomes 1 exactly when the draft's argmax equals the
target's argmax and 0 otherwise, and the residual ``norm(max(0, p'-q'))`` collapses
to a one-hot on the target's argmax. Greedy speculative decoding therefore
*provably* emits the target's greedy sequence.

The point of testing it is that this must fall out of the **general code path**.
There is no ``if temperature == 0`` branch in the decoder. If someone later adds
one, or breaks the transform, or mis-crops the cache, this test is what notices --
and it notices deterministically, with no distributional argument required.

Run across ~50 prompts and both gamma values, against a real draft (gpt2) and a
real target (gpt2-medium), so the draft genuinely disagrees and the rejection and
rollback paths really execute.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.models import load_config
from specdec.speculative import generate_speculative

# ~50 prompts spanning the four benchmark domains. Variety matters: acceptance
# rate swings sharply by domain, so a single-domain set would exercise a narrow
# band of accepted-length behaviour and miss whole rollback regimes.
PROMPTS = [
    # prose
    "The capital of France is",
    "Once upon a time, in a village at the edge of",
    "She opened the door and found",
    "The history of the Roman Empire began",
    "In a hole in the ground there lived a hobbit",
    "It was the best of times, it was",
    "The old man sat by the window and",
    "Autumn arrived early that year, and the leaves",
    "He had never seen the ocean before, so",
    "The letter arrived on a Tuesday morning",
    "Rain fell steadily on the empty street",
    "The museum closed at five, but",
    "Her grandmother had always said that",
    "The train pulled into the station and",
    # code
    "def fibonacci(n):",
    "import numpy as np\n\ndef softmax(x):",
    "class Node:\n    def __init__(self",
    "for i in range(10):\n    print(",
    "SELECT * FROM users WHERE",
    "function quickSort(arr) {",
    "const handler = async (req, res) => {",
    "public static void main(String[] args) {",
    "try:\n    result = compute()\nexcept",
    "# This function returns the sum of\ndef total(",
    "if __name__ == '__main__':",
    "git commit -m",
    "x = [i**2 for i in",
    # math / reasoning
    "Q: What is 17 times 4?\nA:",
    "If a train travels 60 miles in 2 hours, its speed is",
    "The derivative of x^2 with respect to x is",
    "Solve for x: 2x + 5 = 13. First,",
    "The sum of the first 10 positive integers is",
    "A triangle has angles 30, 60, and",
    "Q: If all cats are mammals and all mammals are animals, then",
    "The probability of flipping two heads in a row is",
    "To find the area of a circle you",
    "17 is a prime number because",
    "The square root of 144 equals",
    "Step 1: identify the variables. Step 2:",
    # chat / dialogue
    "User: Hello, how are you?\nAssistant:",
    "Q: What's the weather like?\nA:",
    "Hi there! I was wondering if you could help me",
    "Thanks for your help. One more question:",
    "Can you explain what machine learning is?",
    "I'm looking for a book recommendation.",
    "What time does the store open?",
    "Sorry, I didn't catch that. Could you",
    "Sure, I'd be happy to help with",
    "Let me know if you need anything else, and",
    "That's a great question. The short answer is",
    "To be or not to be, that is",
]


@pytest.fixture(scope="module")
def pair():
    """The real dev pair: gpt2 drafting for gpt2-medium.

    A real, genuinely-disagreeing draft is the point here. The scripted-stub tests
    cover the rollback paths exhaustively; this covers the integration.
    """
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


@pytest.mark.needs_model
@pytest.mark.slow
@pytest.mark.parametrize("gamma", [1, 4])
def test_speculative_greedy_is_identical_to_baseline_greedy(pair, gamma: int) -> None:
    """HARD PASS/FAIL across ~50 prompts. Any divergence is a bug in our code."""
    draft, target, tok = pair
    max_new = 16
    divergences: list[str] = []
    total_proposed = 0
    total_accepted = 0

    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids

        base = generate_baseline(
            target,
            ids,
            DecodeConfig(max_new_tokens=max_new, temperature=0.0, strict=True),
            eos_token_id=None,
        )
        spec = generate_speculative(
            draft,
            target,
            ids,
            DecodeConfig(max_new_tokens=max_new, temperature=0.0, strict=True),
            gamma=gamma,
            eos_token_id=None,
        )

        total_proposed += spec.stats["proposed_draft_tokens"]
        total_accepted += spec.stats["accepted_draft_tokens"]

        if spec.new_tokens[0].tolist() != base.new_tokens[0].tolist():
            divergences.append(
                f"  {prompt!r}\n"
                f"    baseline: {tok.decode(base.new_tokens[0])!r}\n"
                f"    spec:     {tok.decode(spec.new_tokens[0])!r}"
            )

    assert not divergences, (
        f"speculative greedy diverged from baseline greedy on "
        f"{len(divergences)}/{len(PROMPTS)} prompts at gamma={gamma}:\n"
        + "\n".join(divergences[:5])
    )

    # Guard against a vacuous pass: if the draft agreed with the target
    # everywhere, no token was ever rejected and the rollback/residual paths never
    # ran -- the test would be green while checking almost nothing.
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
    parallel implementation of it -- otherwise the greedy test stops being
    evidence about the code path that actually runs at temperature > 0.
    """
    import inspect

    from specdec import speculative

    src = inspect.getsource(speculative.generate_speculative)
    lowered = src.lower()
    for smell in ("temperature == 0", "temperature==0", "if greedy", "argmax"):
        assert smell not in lowered, (
            f"found {smell!r} in the speculative decoder: greedy must fall out of "
            "the general path, not be special-cased"
        )
