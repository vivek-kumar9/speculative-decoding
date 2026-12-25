"""Tests for the batched decoder, where rows accept different numbers of tokens.

The single-sequence tests only run one row, so they can't find batch bugs.

1. **Shadow check per row, with a fault control** (specdec.shadow). Runs in ``make
   test``. Each row's recorded target logits must match a clean single-sequence pass
   within tau, and a fault injected in one row must show up in that row only.

2. **Greedy equivalence**: row b of a batched greedy run == single-sequence greedy on
   prompt b, for prompts of different lengths. Marked ``generation_volume`` and run on
   Colab, because it generates a lot of text.

The B=1 test and the per-row EOS test also run in ``make test``.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig
from specdec.shadow import batched_shadow_check
from specdec.speculative import generate_speculative
from specdec.speculative_batched import generate_speculative_batched

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a land far away",
    "Q: What is 2 plus 2?\nA:",
]


@pytest.fixture(scope="module")
def pair():
    from conftest import require_model

    transformers = pytest.importorskip("transformers")
    require_model("distilgpt2")
    require_model("gpt2")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    draft = transformers.AutoModelForCausalLM.from_pretrained(
        "distilgpt2", dtype=torch.float32, attn_implementation="sdpa").eval()
    target = transformers.AutoModelForCausalLM.from_pretrained(
        "gpt2", dtype=torch.float32, attn_implementation="sdpa").eval()
    return draft, target, tok, len(tok.get_vocab())


@pytest.mark.needs_model
@pytest.mark.generation_volume
@pytest.mark.parametrize("gamma", [1, 4])
def test_batched_greedy_equals_single_row_greedy(pair, gamma: int) -> None:
    """Row b of a batched greedy run == single-sequence greedy on prompt b.

    The prompts have different lengths, because equal lengths wouldn't test left-padding
    or uneven acceptance.
    """
    draft, target, tok, n_real = pair
    cfg = dict(max_new_tokens=24, temperature=0.0, mask_id_floor=n_real)

    single = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids
        r = generate_speculative(draft, target, ids, DecodeConfig(strict=True, **cfg),
                                 gamma=gamma, eos_token_id=None)
        single.append(r.new_tokens[0].tolist())

    enc = tok(PROMPTS, return_tensors="pt", padding=True, padding_side="left")
    rb = generate_speculative_batched(draft, target, enc.input_ids, enc.attention_mask,
                                      DecodeConfig(**cfg), gamma=gamma, eos_token_id=None,
                                      pad_token_id=tok.eos_token_id)
    for b, p in enumerate(PROMPTS):
        got = rb.new_tokens[b].tolist()
        assert got == single[b], (
            f"gamma={gamma} row {b} {p[:24]!r}: batched greedy != single-row greedy\n"
            f"  single:  {tok.decode(single[b])!r}\n  batched: {tok.decode(got)!r}"
        )


@pytest.mark.needs_model
def test_batched_shadow_check_no_cross_row_leakage(pair) -> None:
    """Every row's batched cache matches a clean single pass.

    If attention masking or the cache re-alignment mixed rows, a row's recorded logits
    would differ from its clean pass.
    """
    draft, target, tok, n_real = pair
    r = batched_shadow_check(draft, target, tok, PROMPTS, gamma=4, mask_id_floor=n_real,
                             max_new_tokens=32)
    assert r["passed"], (
        f"batched shadow check failed: worst {r['worst_softmax_diff']:.2e} >= tau "
        f"{r['tau']:.2e}; a row's cache diverged from its clean single pass: "
        f"cross-row leakage. per-row: {r['per_row']}"
    )


@pytest.mark.needs_model
def test_batched_shadow_localisation_isolates_one_row(pair) -> None:
    """A fault injected in one row shows up in that row only, at the right position."""
    draft, target, tok, n_real = pair
    r = batched_shadow_check(draft, target, tok, PROMPTS, gamma=4, mask_id_floor=n_real,
                             max_new_tokens=32, inject_fault_row=2)
    loc = r["localisation_control"]
    assert loc["clean_before_fault"] and loc["breaks_after_fault"], (
        f"fault in row 2 did not localise: {loc}"
    )
    assert all(pr["clean"] for pr in r["per_row"]), (
        "a row other than the faulted one broke, so state leaked across the batch"
    )


@pytest.mark.needs_model
def test_batched_per_row_eos_does_not_corrupt_others(pair) -> None:
    """One row hitting EOS must not cut off or change the others.

    It isn't possible to choose which row hits EOS, so this checks that, with EOS
    enabled, every row still matches its own single-row run up to where it stops.
    """
    draft, target, tok, n_real = pair
    enc = tok(PROMPTS, return_tensors="pt", padding=True, padding_side="left")
    rb = generate_speculative_batched(
        draft, target, enc.input_ids, enc.attention_mask,
        DecodeConfig(max_new_tokens=24, temperature=0.0, mask_id_floor=n_real),
        gamma=4, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    # Each row independently equals its single-row greedy (EOS handled per row).
    for b, p in enumerate(PROMPTS):
        ids = tok(p, return_tensors="pt").input_ids
        single = generate_speculative(
            draft, target, ids,
            DecodeConfig(max_new_tokens=24, temperature=0.0, strict=True, mask_id_floor=n_real),
            gamma=4, eos_token_id=tok.eos_token_id).new_tokens[0].tolist()
        got = rb.new_tokens[b].tolist()
        # strip the trailing pad (== eos) that batching adds to align row lengths
        while got and got[-1] == tok.eos_token_id and len(got) > len(single):
            got.pop()
        assert got[:len(single)] == single, f"row {b} diverged from single-row under EOS"


@pytest.mark.needs_model
def test_batched_padding_does_not_affect_a_short_row(pair) -> None:
    """A heavily left-padded short row must equal the same prompt run alone, without
    padding.

    If the shadow check's reference pass used the same left-padding, a padding bug could
    affect both sides equally and go unnoticed. So this compares against the single-row
    decoder, which uses no attention_mask or position_ids. The short prompt is batched
    with a much longer one to get as much padding as possible, and its output must be
    identical to running it alone.
    """
    draft, target, tok, n_real = pair
    short, long = "Hi", ("In a hole in the ground there lived a hobbit who very much "
                         "enjoyed a second breakfast and a warm fire and")
    cfg = dict(max_new_tokens=20, temperature=0.0, mask_id_floor=n_real)

    ref = generate_speculative(draft, target, tok(short, return_tensors="pt").input_ids,
                               DecodeConfig(strict=True, **cfg), gamma=4,
                               eos_token_id=None).new_tokens[0].tolist()
    enc = tok([short, long], return_tensors="pt", padding=True, padding_side="left")
    n_pad = int((enc.attention_mask[0] == 0).sum())
    assert n_pad > 5, "test setup: the short row should be heavily left-padded"
    rb = generate_speculative_batched(draft, target, enc.input_ids, enc.attention_mask,
                                      DecodeConfig(**cfg), gamma=4, eos_token_id=None,
                                      pad_token_id=tok.eos_token_id)
    assert rb.new_tokens[0].tolist() == ref, (
        f"{n_pad} left-pad tokens changed the short row's output, so padding leaks into "
        f"committed tokens.\n  unpadded: {tok.decode(ref)!r}\n  padded:   "
        f"{tok.decode(rb.new_tokens[0].tolist())!r}"
    )


@pytest.mark.needs_model
def test_batched_single_row_matches_unbatched(pair) -> None:
    """B=1 through the batched path must equal the plain single-row decoder."""
    draft, target, tok, n_real = pair
    ids = tok(PROMPTS[0], return_tensors="pt").input_ids
    cfg = dict(max_new_tokens=24, temperature=0.0, mask_id_floor=n_real)
    single = generate_speculative(draft, target, ids, DecodeConfig(strict=True, **cfg),
                                  gamma=4, eos_token_id=None).new_tokens[0].tolist()
    rb = generate_speculative_batched(draft, target, ids, torch.ones_like(ids),
                                      DecodeConfig(**cfg), gamma=4, eos_token_id=None,
                                      pad_token_id=tok.eos_token_id)
    assert rb.new_tokens[0].tolist() == single
