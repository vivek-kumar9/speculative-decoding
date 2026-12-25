"""Tests for the contamination probe, on the Mac with gpt2.

The final numbers per domain come from the Qwen target on Colab, which doesn't fit on
the 8GB dev machine. These tests check the method: text the model has memorised must
score lower surprisal than text it can't have seen.
"""

from __future__ import annotations

import pytest
import torch

import json

from specdec.surprisal import probe_all, probe_domain, sequence_surprisal

# The keys that scripts/colab_run_all.py::stage_surprisal reads from the dict returned
# by probe_all. That stage once read two old keys (`anchor_unseen_surprisal_nats` and
# `below_unseen_anchor_nats`) that probe_all no longer returned, and it only failed on
# Colab. Keep this list in sync with stage_surprisal.
STAGE_SURPRISAL_TOPLEVEL_KEYS = {"by_domain"}
STAGE_SURPRISAL_PERDOMAIN_KEYS = {
    "prompt_mean_surprisal_nats",
    "matched_unseen_mean_surprisal_nats",
    "vs_matched_unseen_delta_nats",
    "within_source_delta_nats",
    "probe_strength",
}


@pytest.fixture(scope="module")
def gpt2():
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    return model.eval(), tok


# Text gpt2 has seen many times.
SURELY_MEMORISED = [
    "To be, or not to be, that is the question:",
    "In the beginning God created the heaven and the earth.",
    "We hold these truths to be self-evident, that all men are created equal",
    "Four score and seven years ago our fathers brought forth on this continent",
]

# Made-up text that can't have been in any crawl.
SURELY_UNSEEN = [
    "The zqxvled marmot recalibrated 47 turquoise abacuses beneath the humming",
    "Wednesday's plebiscite tallied 8123 fractious newts against 22 lukewarm",
    "My hovercraft contains 613 eels and a mildly recursive tangerine spork",
    "Glorp the accountant audited 9 imaginary submarines on a Tuesday in Vorlon",
]


@pytest.mark.needs_model
def test_memorised_text_scores_lower_surprisal_than_unseen(gpt2) -> None:
    """Memorised text must score clearly lower than unseen text."""
    model, tok = gpt2
    mem = [sequence_surprisal(model, tok, t) for t in SURELY_MEMORISED]
    uns = [sequence_surprisal(model, tok, t) for t in SURELY_UNSEEN]
    mean_mem = sum(mem) / len(mem)
    mean_uns = sum(uns) / len(uns)
    assert mean_mem < mean_uns, (
        f"memorised surprisal {mean_mem:.2f} not below unseen {mean_uns:.2f} nats: "
        "the probe cannot detect memorization"
    )
    # The gap should also be large.
    assert mean_uns - mean_mem > 1.0, (
        f"separation only {mean_uns - mean_mem:.2f} nats; too weak to be a probe"
    )


@pytest.mark.needs_model
def test_probe_domain_reports_negative_delta_for_memorised_prompts(gpt2) -> None:
    """within_source_delta must be clearly negative when the prompts are memorised.

    Here the prompt set is memorised text and the held-out set is unseen.
    """
    model, tok = gpt2
    res = probe_domain(model, tok, SURELY_MEMORISED, SURELY_UNSEEN, domain="synthetic")
    assert res.within_source_delta < -1.0, (
        f"delta {res.within_source_delta:.2f} nats: probe failed to flag memorised prompts"
    )


@pytest.mark.needs_model
def test_probe_domain_reports_near_zero_delta_for_matched_unseen(gpt2) -> None:
    """When prompts and held-out are both unseen and similar in style, delta ~ 0.

    This is the case for math and code on Qwen. The probe must not report memorisation.
    """
    model, tok = gpt2
    half = len(SURELY_UNSEEN) // 2
    # Two halves of unseen text in the same style.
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


@pytest.mark.needs_model
def test_probe_all_schema_matches_stage_surprisal(gpt2, tmp_path) -> None:
    """probe_all must return exactly the keys that stage_surprisal reads.

    Uses a tiny synthetic prompts dir, so it is fast. If either side renames a key, this
    fails on the Mac and lists the missing names.
    """
    model, tok = gpt2
    for d in ("prose", "code", "math", "chat"):
        (tmp_path / f"{d}.jsonl").write_text(
            "\n".join(json.dumps({"text": f"{d} sample sentence number {i} goes here"}) for i in range(3)))
        (tmp_path / f"{d}_holdout.jsonl").write_text(
            "\n".join(json.dumps({"text": f"{d} held-out sentence {i} goes here"}) for i in range(3)))
    # Only the pre-release domains have a post-release reference.
    for d in ("prose", "chat"):
        (tmp_path / f"{d}_ref_post.jsonl").write_text(
            "\n".join(json.dumps({"text": f"{d} unseen reference sentence {i} here"}) for i in range(3)))

    out = probe_all(model, tok, tmp_path)

    missing_top = STAGE_SURPRISAL_TOPLEVEL_KEYS - out.keys()
    assert not missing_top, f"probe_all missing top-level keys stage_surprisal reads: {missing_top}"
    # The old keys must not be expected any more.
    assert "anchor_unseen_surprisal_nats" not in STAGE_SURPRISAL_TOPLEVEL_KEYS
    for d, v in out["by_domain"].items():
        missing = STAGE_SURPRISAL_PERDOMAIN_KEYS - v.keys()
        assert not missing, f"domain {d!r} missing keys stage_surprisal reads: {missing}"
        assert "below_unseen_anchor_nats" not in STAGE_SURPRISAL_PERDOMAIN_KEYS
