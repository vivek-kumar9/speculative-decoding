"""Methodology validation for the contamination probe, on the Mac with gpt2.

The definitive per-domain memorization numbers come from the Qwen target on Colab
(it does not fit on the 8GB dev machine). What the Mac validates is that the
*instrument* works: text a model has surely memorised must score lower per-token
surprisal than surely-unseen text. If that basic separation does not hold, the probe
cannot detect memorization on Qwen either.
"""

from __future__ import annotations

import pytest
import torch

from specdec.surprisal import probe_domain, sequence_surprisal


@pytest.fixture(scope="module")
def gpt2():
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    return model.eval(), tok


# Text gpt2 has surely seen many times (canonical / high-frequency web text).
SURELY_MEMORISED = [
    "To be, or not to be, that is the question:",
    "In the beginning God created the heaven and the earth.",
    "We hold these truths to be self-evident, that all men are created equal",
    "Four score and seven years ago our fathers brought forth on this continent",
]

# Surely-unseen text: freshly randomised structure that cannot have been in any crawl.
SURELY_UNSEEN = [
    "The zqxvled marmot recalibrated 47 turquoise abacuses beneath the humming",
    "Wednesday's plebiscite tallied 8123 fractious newts against 22 lukewarm",
    "My hovercraft contains 613 eels and a mildly recursive tangerine spork",
    "Glorp the accountant audited 9 imaginary submarines on a Tuesday in Vorlon",
]


@pytest.mark.needs_model
def test_memorised_text_scores_lower_surprisal_than_unseen(gpt2) -> None:
    """The core instrument check: memorised << unseen in per-token surprisal.

    If this separation fails, the probe is not measuring what it claims and its
    Qwen numbers would be meaningless.
    """
    model, tok = gpt2
    mem = [sequence_surprisal(model, tok, t) for t in SURELY_MEMORISED]
    uns = [sequence_surprisal(model, tok, t) for t in SURELY_UNSEEN]
    mean_mem = sum(mem) / len(mem)
    mean_uns = sum(uns) / len(uns)
    assert mean_mem < mean_uns, (
        f"memorised surprisal {mean_mem:.2f} not below unseen {mean_uns:.2f} nats -- "
        "the probe cannot detect memorization"
    )
    # And the gap should be substantial, not marginal.
    assert mean_uns - mean_mem > 1.0, (
        f"separation only {mean_uns - mean_mem:.2f} nats; too weak to be a probe"
    )


@pytest.mark.needs_model
def test_probe_domain_reports_negative_delta_for_memorised_prompts(gpt2) -> None:
    """within_source_delta must go clearly negative when the prompts are memorised.

    Simulates the memorized case: prompt set = surely-memorised text, held-out =
    surely-unseen. The probe must report a negative within-source delta.
    """
    model, tok = gpt2
    res = probe_domain(model, tok, SURELY_MEMORISED, SURELY_UNSEEN, domain="synthetic")
    assert res.within_source_delta < -1.0, (
        f"delta {res.within_source_delta:.2f} nats: probe failed to flag memorised prompts"
    )


@pytest.mark.needs_model
def test_probe_domain_reports_near_zero_delta_for_matched_unseen(gpt2) -> None:
    """When prompt and held-out are both unseen and same-register, delta ~ 0.

    This is the clean case (math/code on Qwen): both surely unseen, so the probe
    must NOT falsely flag memorization.
    """
    model, tok = gpt2
    half = len(SURELY_UNSEEN) // 2
    # Split unseen text into two same-register halves; neither is memorised.
    extra_unseen = [
        "A wobbling 1471 penguins negotiated 3 clandestine waffle treaties nightly",
        "The flumoxed 55 barristers juggled 900 phosphorescent kumquats absentmindedly",
        "Seventeen bewildered 302 llamas photocopied a squid on alternate Thursdays",
        "Quixotic 88 turbines whispered 4 apologies to a disinterested stapler",
    ]
    res = probe_domain(model, tok, SURELY_UNSEEN, extra_unseen, domain="synthetic-unseen")
    assert abs(res.within_source_delta) < 1.5, (
        f"delta {res.within_source_delta:.2f} nats on two unseen halves: the probe "
        "false-flags memorization where there is none"
    )
