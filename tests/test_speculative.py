"""Phase 2: the speculative decoder, with rollback coverage forced not sampled.

The headline tests drive a :class:`ScriptedDraft` against a *real* target so the
accepted count is exactly ``n`` for every ``n`` in ``0..gamma``. That covers every
rollback path -- immediate rejection, partial acceptance, full accept with bonus
token -- deterministically. A real draft would exercise those paths only as often
as it happened to disagree with the target, which is coverage by luck: the better
the draft, the *less* the rollback machinery gets tested.
"""

from __future__ import annotations

import pytest
import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.cache import CacheInvariantError
from specdec.speculative import generate_speculative
from stub_draft import ScriptedDraft, not_the_argmax, target_greedy_continuation


@pytest.fixture(scope="module")
def gpt2():
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    return model.eval(), tok


PREFIX = "The capital of France is"
GAMMA = 4


def _greedy_script(model, ids: torch.Tensor, length: int) -> tuple[dict[int, int], list[int]]:
    """A script that agrees with the target everywhere, keyed by absolute position."""
    agree = target_greedy_continuation(model, ids, length)
    start = ids.shape[1]
    return {start + j: tok for j, tok in enumerate(agree)}, agree


# --------------------------------------------------------------------------
# Forced rollback coverage: every n in 0..gamma
# --------------------------------------------------------------------------


@pytest.mark.needs_model
@pytest.mark.parametrize("n_accept", [0, 1, 2, 3, 4])
def test_forced_acceptance_count(gpt2, n_accept: int) -> None:
    """Drive acceptance to exactly ``n_accept``, covering every rollback path.

    n=0     : immediate rejection -> correction token, full rollback of the draft.
    n=gamma : full accept -> bonus token, draft cache legitimately one short.
    between : partial rollback.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    start = ids.shape[1]

    script, agree = _greedy_script(model, ids, 3 * GAMMA)

    if n_accept < GAMMA:
        # Break agreement at exactly position start + n_accept.
        prefix_at_n = torch.cat(
            [ids, torch.tensor([agree[:n_accept]], dtype=torch.long)], dim=1
        )
        script[start + n_accept] = not_the_argmax(model, prefix_at_n)

    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    result = generate_speculative(
        draft,
        model,
        ids,
        # Exactly one iteration's worth, so the forced count is unambiguous.
        DecodeConfig(max_new_tokens=n_accept + 1, temperature=0.0, strict=True),
        gamma=GAMMA,
        eos_token_id=None,
    )

    s = result.stats
    assert s["iterations"] == 1, "expected a single iteration"
    assert s["accepted_draft_tokens"] == n_accept, (
        f"forced n={n_accept} but decoder accepted {s['accepted_draft_tokens']}"
    )
    # Every iteration emits accepted + exactly one (correction or bonus).
    assert s["emitted_tokens"] == n_accept + 1


@pytest.mark.needs_model
@pytest.mark.parametrize("n_accept", [0, 1, 2, 3, 4])
def test_forced_rollback_emits_target_greedy_tokens(gpt2, n_accept: int) -> None:
    """Whatever the draft proposes, the emitted tokens are the target's greedy ones.

    This is the payload of the rollback test. After a forced rejection at position
    n, the correction must be the target's argmax -- i.e. the residual collapsed
    correctly AND the cache was rolled back to the right place. A stale cache would
    still emit *a* token; it would just be the argmax of a contaminated context,
    which is precisely the silent failure mode.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    start = ids.shape[1]

    script, agree = _greedy_script(model, ids, 3 * GAMMA)
    if n_accept < GAMMA:
        prefix_at_n = torch.cat(
            [ids, torch.tensor([agree[:n_accept]], dtype=torch.long)], dim=1
        )
        script[start + n_accept] = not_the_argmax(model, prefix_at_n)

    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    result = generate_speculative(
        draft,
        model,
        ids,
        DecodeConfig(max_new_tokens=n_accept + 1, temperature=0.0, strict=True),
        gamma=GAMMA,
        eos_token_id=None,
    )
    assert result.new_tokens[0].tolist() == agree[: n_accept + 1], (
        "emitted tokens are not the target's greedy continuation; rollback or "
        "residual is wrong"
    )


@pytest.mark.needs_model
def test_full_accept_leaves_draft_cache_one_short_and_recovers(gpt2) -> None:
    """The n=gamma case: the draft legitimately lags, then catches up for free.

    The draft never processes its own final proposal, so after a full accept its
    cache is one behind the committed prefix. The next iteration feeds two tokens
    instead of one -- still a single forward pass, so the catch-up costs nothing.
    Mishandled, the draft would silently attend over a short context.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, agree = _greedy_script(model, ids, 4 * GAMMA)

    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    result = generate_speculative(
        draft,
        model,
        ids,
        # Two full-accept iterations: the second must have caught up correctly.
        DecodeConfig(max_new_tokens=2 * (GAMMA + 1), temperature=0.0, strict=True),
        gamma=GAMMA,
        eos_token_id=None,
    )
    s = result.stats
    assert s["accepted_draft_tokens"] == s["proposed_draft_tokens"], "expected full accept"
    assert s["iterations"] == 2
    assert result.new_tokens[0].tolist() == agree[: 2 * (GAMMA + 1)]


# --------------------------------------------------------------------------
# The invariant actually fires
# --------------------------------------------------------------------------


@pytest.mark.needs_model
def test_strict_mode_catches_a_draft_that_does_not_advance_its_cache(gpt2) -> None:
    """A draft that skips its cache update must trip the invariant, not pass quietly.

    The negative control for the cache machinery: if strict mode cannot detect a
    cache that fell behind, it is not protecting anything.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, _ = _greedy_script(model, ids, 4 * GAMMA)

    class BrokenDraft(ScriptedDraft):
        def __call__(self, input_ids, past_key_values=None, use_cache=True, **kw):
            # Never advance the cache: the classic "forgot to update" bug.
            return super().__call__(input_ids, past_key_values=None, use_cache=False, **kw)

    draft = BrokenDraft(script, vocab_size=model.config.vocab_size)
    with pytest.raises(CacheInvariantError):
        generate_speculative(
            draft,
            model,
            ids,
            DecodeConfig(max_new_tokens=3 * GAMMA, temperature=0.0, strict=True),
            gamma=GAMMA,
            eos_token_id=None,
        )


# --------------------------------------------------------------------------
# Forward-pass accounting -- the speedup story depends on it
# --------------------------------------------------------------------------


@pytest.mark.needs_model
def test_one_target_pass_per_iteration(gpt2) -> None:
    """gamma+1 distributions come from ONE target pass. That is the whole algorithm.

    If this ever became one pass per token, the implementation would be vanilla
    decoding wearing a costume and every speedup number would measure nothing.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, _ = _greedy_script(model, ids, 4 * GAMMA)
    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)

    result = generate_speculative(
        draft,
        model,
        ids,
        DecodeConfig(max_new_tokens=2 * (GAMMA + 1), temperature=0.0, strict=True),
        gamma=GAMMA,
        eos_token_id=None,
    )
    s = result.stats
    assert s["target_forward_passes"] == s["iterations"] + 1  # +1 priming
    assert s["emitted_tokens"] > s["iterations"], "no amplification: check verify step"


@pytest.mark.needs_model
@pytest.mark.parametrize("budget", [1, 2, 3, 5, 7])
def test_never_overruns_max_new_tokens(gpt2, budget: int) -> None:
    """The draft must not overrun the budget: gamma can exceed what is left."""
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, _ = _greedy_script(model, ids, 4 * GAMMA)
    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)

    result = generate_speculative(
        draft,
        model,
        ids,
        DecodeConfig(max_new_tokens=budget, temperature=0.0, strict=True),
        gamma=GAMMA,
        eos_token_id=None,
    )
    assert result.new_tokens.shape[1] == budget


# --------------------------------------------------------------------------
# Integration against a REAL draft
# --------------------------------------------------------------------------


@pytest.mark.needs_model
def test_gamma_one_matches_baseline_greedy(gpt2) -> None:
    """gamma=1 speculative greedy == baseline greedy, using gpt2 as its own draft."""
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids

    base = generate_baseline(
        model, ids, DecodeConfig(max_new_tokens=16, temperature=0.0, strict=True),
        eos_token_id=None,
    )
    spec = generate_speculative(
        model, model, ids,
        DecodeConfig(max_new_tokens=16, temperature=0.0, strict=True),
        gamma=1, eos_token_id=None,
    )
    assert spec.new_tokens[0].tolist() == base.new_tokens[0].tolist()
    # A model drafting for itself always agrees, so nothing is ever rejected.
    assert spec.stats["acceptance_rate_alpha"] == 1.0
