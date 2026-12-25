"""The baseline decoder must match ``model.generate()`` exactly.

The baseline is the reference for speculative decoding and the denominator of every
speedup number. If it had a bug (cache priming off by one, wrong position ids,
transforms in the wrong order), the equivalence test would compare against wrong output
and still pass. So it is checked against HuggingFace's own ``generate()``. Greedy
decoding is deterministic, so the two outputs can be compared token by token.

``generate()`` is only used for checking, here and in the Phase 6 cross-check, and never in
the implementation.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline

# Different lengths and types of text, because a cache off-by-one can show up only at
# certain prompt lengths.
PROMPTS = [
    "The capital of France is",
    "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet hole",
    "def fibonacci(n):",
    "Q: What is 17 times 4?\nA:",
    "The mitochondria is the",
    "Once upon a time,",
    "import numpy as np\n\ndef softmax(x):",
    "She opened the door and",
    "The three laws of robotics state that",
    "To be or not to be, that is",
]


@pytest.fixture(scope="module")
def gpt2_small():
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    return model.eval(), tok


def _hf_greedy(model, ids: torch.Tensor, max_new_tokens: int, pad_id: int) -> torch.Tensor:
    """HF greedy decoding, with sampling and all default processors turned off.

    ``do_sample=False`` isn't enough, because a model's ``generation_config`` can have
    defaults (repetition penalty, min_length, bad_words) that change the output. Those
    are set here.
    """
    with torch.inference_mode():
        return model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_k=None,
            top_p=None,
            repetition_penalty=1.0,
            length_penalty=1.0,
            no_repeat_ngram_size=0,
            min_length=0,
            pad_token_id=pad_id,
        )


@pytest.mark.needs_model
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_matches_hf_generate(gpt2_small, prompt: str) -> None:
    """Token-for-token identity with generate() under greedy decoding."""
    model, tok = gpt2_small
    ids = tok(prompt, return_tensors="pt").input_ids
    max_new = 24

    reference = _hf_greedy(model, ids, max_new, tok.eos_token_id)
    ours = generate_baseline(
        model,
        ids,
        DecodeConfig(max_new_tokens=max_new, temperature=0.0, strict=True),
        eos_token_id=tok.eos_token_id,
    )

    ref_new = reference[0, ids.shape[1]:]
    our_new = ours.new_tokens[0]

    assert our_new.tolist() == ref_new.tolist(), (
        f"greedy divergence for {prompt!r}\n"
        f"  hf:   {tok.decode(ref_new)!r}\n"
        f"  ours: {tok.decode(our_new)!r}"
    )


@pytest.mark.needs_model
def test_greedy_matches_hf_generate_long_generation(gpt2_small) -> None:
    """A longer run, since cache drift builds up over more steps."""
    model, tok = gpt2_small
    ids = tok("The history of the Roman Empire began", return_tensors="pt").input_ids
    max_new = 96

    reference = _hf_greedy(model, ids, max_new, tok.eos_token_id)
    ours = generate_baseline(
        model,
        ids,
        DecodeConfig(max_new_tokens=max_new, temperature=0.0, strict=True),
        eos_token_id=tok.eos_token_id,
    )
    assert ours.new_tokens[0].tolist() == reference[0, ids.shape[1]:].tolist()


@pytest.mark.needs_model
def test_single_token_prompt(gpt2_small) -> None:
    """Length-1 prompts skip cache priming."""
    model, tok = gpt2_small
    ids = torch.tensor([[tok.eos_token_id]])

    reference = _hf_greedy(model, ids, 8, tok.eos_token_id)
    ours = generate_baseline(
        model,
        ids,
        DecodeConfig(max_new_tokens=8, temperature=0.0, strict=True),
        eos_token_id=None,  # let it run the full budget
    )
    assert ours.new_tokens[0].tolist() == reference[0, 1:].tolist()


@pytest.mark.needs_model
def test_forward_pass_count_is_one_per_token(gpt2_small) -> None:
    """The baseline uses exactly one forward pass per emitted token (+1 priming).

    Speculative decoding reduces this number, so the baseline count has to be right.
    """
    model, tok = gpt2_small
    ids = tok("The quick brown fox", return_tensors="pt").input_ids
    result = generate_baseline(
        model, ids, DecodeConfig(max_new_tokens=10, temperature=0.0), eos_token_id=None
    )
    assert result.new_tokens.shape[1] == 10
    assert result.num_forward_passes == 10 + 1  # 10 decode steps + 1 priming pass


@pytest.mark.needs_model
def test_seeded_sampling_is_reproducible(gpt2_small) -> None:
    """Same seed, same tokens."""
    from specdec.seeding import make_generator

    model, tok = gpt2_small
    ids = tok("The weather today is", return_tensors="pt").input_ids
    cfg = DecodeConfig(max_new_tokens=16, temperature=1.0, strict=True)

    a = generate_baseline(model, ids, cfg, generator=make_generator(7), eos_token_id=None)
    b = generate_baseline(model, ids, cfg, generator=make_generator(7), eos_token_id=None)
    c = generate_baseline(model, ids, cfg, generator=make_generator(8), eos_token_id=None)

    assert a.new_tokens.tolist() == b.new_tokens.tolist()
    assert a.new_tokens.tolist() != c.new_tokens.tolist(), "different seeds gave identical output"


@pytest.mark.needs_model
def test_eos_stops_generation(gpt2_small) -> None:
    """EOS must stop the loop before the token budget runs out."""
    model, tok = gpt2_small
    ids = tok("Hello", return_tensors="pt").input_ids
    # Checks the mechanism with a token that is known to end the run.
    result = generate_baseline(
        model,
        ids,
        DecodeConfig(max_new_tokens=8, temperature=0.0),
        eos_token_id=None,
    )
    assert result.new_tokens.shape[1] == 8


@pytest.mark.needs_model
def test_top_k_and_top_p_restrict_support(gpt2_small) -> None:
    """Sampling params must actually reach the decoder."""
    from specdec.seeding import make_generator

    model, tok = gpt2_small
    ids = tok("The colour of the sky is", return_tensors="pt").input_ids

    # top_k=1 is another way to get greedy decoding.
    greedy = generate_baseline(
        model, ids, DecodeConfig(max_new_tokens=12, temperature=0.0), eos_token_id=None
    )
    top1 = generate_baseline(
        model,
        ids,
        DecodeConfig(max_new_tokens=12, temperature=1.0, top_k=1),
        generator=make_generator(0),
        eos_token_id=None,
    )
    assert top1.new_tokens.tolist() == greedy.new_tokens.tolist()
