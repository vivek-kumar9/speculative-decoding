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
# alpha (accepted/EVALUATED) vs draft_efficiency (accepted/PROPOSED)
# --------------------------------------------------------------------------
#
# Conflating these silently corrupts the theory comparison. Leviathan Def. 3.1
# makes beta a per-position CONDITIONAL acceptance probability, so only positions
# actually put through the acceptance test belong in alpha's denominator. The loop
# breaks at the first rejection, so tokens drafted after it were never tested --
# counting them would bias alpha low, increasingly so as gamma grows, and the
# resulting Eq. 1 mismatch would invite an invented explanation.


def test_stats_alpha_uses_evaluated_not_proposed() -> None:
    """Unit test of the distinction, with no model involved.

    alpha's denominator is the positions actually tested; draft_efficiency's is
    every token the draft generated. Pinned here in pure arithmetic so the
    definition cannot drift underneath the integration tests.
    """
    from specdec.speculative import SpecStats

    s = SpecStats(proposed=4, evaluated=2, accepted=1, rejections=1)
    assert s.acceptance_rate == pytest.approx(0.5)     # 1 of 2 tested
    assert s.draft_efficiency == pytest.approx(0.25)   # 1 of 4 drafted


@pytest.mark.needs_model
@pytest.mark.parametrize("n_accept", [0, 1, 2, 3, 4])
def test_evaluated_equals_accepted_plus_rejections(gpt2, n_accept: int) -> None:
    """The exact invariant: every tested position is either accepted or the reject.

    Asserted as a relationship rather than as absolute counts, because the token
    budget clamps this_gamma on the final iteration -- so hardcoding
    ``proposed == GAMMA`` would be testing the test's own arithmetic rather than
    the decoder's. (That is exactly how the first version of this test failed.)
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    start = ids.shape[1]

    script, agree = _greedy_script(model, ids, 6 * GAMMA)
    if n_accept < GAMMA:
        prefix_at_n = torch.cat(
            [ids, torch.tensor([agree[:n_accept]], dtype=torch.long)], dim=1
        )
        script[start + n_accept] = not_the_argmax(model, prefix_at_n)

    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    r = generate_speculative(
        draft, model, ids,
        DecodeConfig(max_new_tokens=n_accept + 1, temperature=0.0, strict=True),
        gamma=GAMMA, eos_token_id=None,
    )
    s = r.stats
    assert s["evaluated_draft_tokens"] == s["accepted_draft_tokens"] + s["rejections"]
    # Nothing untested may enter alpha's denominator.
    assert s["evaluated_draft_tokens"] <= s["proposed_draft_tokens"]
    # At most one rejection per iteration: the loop breaks at the first.
    assert s["rejections"] <= s["iterations"]


@pytest.mark.needs_model
def test_alpha_exceeds_efficiency_when_draft_work_is_wasted(gpt2) -> None:
    """With a rejection at gamma>1, alpha must be strictly above draft_efficiency.

    The tokens drafted after the rejection were generated (so they cost forward
    passes and count as proposed) but never tested (so they must not count against
    alpha). If the two ratios were equal here, alpha would be carrying wasted work
    in its denominator -- the bug this separation exists to prevent.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    start = ids.shape[1]

    script, agree = _greedy_script(model, ids, 6 * GAMMA)
    script[start] = not_the_argmax(model, ids)  # reject immediately: n_accept = 0

    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    r = generate_speculative(
        draft, model, ids,
        DecodeConfig(max_new_tokens=GAMMA + 1, temperature=0.0, strict=True),
        gamma=GAMMA, eos_token_id=None,
    )
    s = r.stats
    assert s["rejections"] >= 1, "test did not force a rejection"
    assert s["evaluated_draft_tokens"] < s["proposed_draft_tokens"], (
        "a rejection at gamma>1 must leave untested proposals"
    )
    assert s["acceptance_rate_alpha"] > s["draft_efficiency"]


@pytest.mark.needs_model
def test_full_accept_evaluates_every_position(gpt2) -> None:
    """With no rejection, evaluated == proposed and the two ratios coincide."""
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, _ = _greedy_script(model, ids, 4 * GAMMA)
    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)

    r = generate_speculative(
        draft, model, ids,
        DecodeConfig(max_new_tokens=GAMMA + 1, temperature=0.0, strict=True),
        gamma=GAMMA, eos_token_id=None,
    )
    s = r.stats
    assert s["evaluated_draft_tokens"] == s["proposed_draft_tokens"] == GAMMA
    assert s["acceptance_rate_alpha"] == 1.0
    assert s["draft_efficiency"] == 1.0


@pytest.mark.needs_model
def test_alpha_and_efficiency_coincide_at_gamma_one(gpt2) -> None:
    """At gamma=1 the two ratios are identical -- which is why the bug hid.

    Every iteration drafts exactly one token and tests exactly that token, so
    evaluated == proposed and the estimators agree. They diverge only for gamma>1,
    so a gamma=1 measurement can never reveal the difference.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    script, agree = _greedy_script(model, ids, 24)
    # Reject at one position so alpha is neither 0 nor 1.
    script[ids.shape[1] + 2] = not_the_argmax(
        model, torch.cat([ids, torch.tensor([agree[:2]], dtype=torch.long)], dim=1)
    )
    draft = ScriptedDraft(script, vocab_size=model.config.vocab_size)
    r = generate_speculative(
        draft, model, ids,
        DecodeConfig(max_new_tokens=8, temperature=0.0, strict=True),
        gamma=1, eos_token_id=None,
    )
    s = r.stats
    assert s["evaluated_draft_tokens"] == s["proposed_draft_tokens"]
    assert s["acceptance_rate_alpha"] == pytest.approx(s["draft_efficiency"])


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


# --------------------------------------------------------------------------
# Vocabulary padding: no emitted id may exceed len(tokenizer)
# --------------------------------------------------------------------------


class _PaddedDraft(ScriptedDraft):
    """A draft whose logits favour untrained padding rows.

    Stands in for a padded-vocab model whose untrained rows carry high logits. The
    dev pair cannot express this (gpt2 has zero padding), which is exactly why it
    has to be constructed.
    """

    def __call__(self, input_ids, past_key_values=None, use_cache=True, **kw):
        out = super().__call__(input_ids, past_key_values=past_key_values,
                               use_cache=use_cache, **kw)
        out.logits[..., -1, self.config.vocab_size - 8:] = 20.0  # padding dominates
        return out


@pytest.mark.needs_model
def test_no_emitted_id_exceeds_tokenizer_vocab(gpt2) -> None:
    """End-to-end guard against emitting an undecodable id.

    Applies to any padded-vocab pair. Here the padding is simulated by masking gpt2
    down to a floor BELOW its real vocab: everything at or above the floor must be
    unreachable, exactly as untrained rows must be on Qwen.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    floor = 40000  # pretend ids >= 40000 are untrained padding

    from specdec.seeding import make_generator

    r = generate_speculative(
        model, model, ids,
        DecodeConfig(max_new_tokens=64, temperature=1.0, strict=True, mask_id_floor=floor),
        gamma=4, generator=make_generator(3), eos_token_id=None,
    )
    emitted = r.new_tokens[0].tolist()
    assert emitted, "generated nothing"
    assert max(emitted) < floor, (
        f"emitted id {max(emitted)} >= mask floor {floor}: an untrained padding row "
        "was sampled and would decode to nothing"
    )


@pytest.mark.needs_model
def test_baseline_also_respects_the_mask(gpt2) -> None:
    """The baseline must mask identically, or it samples a different support.

    If only the speculative path masked, baseline-vs-speculative comparisons would
    be between two different distributions and the equivalence test would be
    meaningless.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    floor = 40000
    from specdec.seeding import make_generator

    r = generate_baseline(
        model, ids,
        DecodeConfig(max_new_tokens=64, temperature=1.0, strict=True, mask_id_floor=floor),
        generator=make_generator(3), eos_token_id=None,
    )
    assert max(r.new_tokens[0].tolist()) < floor


# --------------------------------------------------------------------------
# max_iterations: fixed-iteration decoding leaves no clamped iterations
# --------------------------------------------------------------------------


@pytest.mark.needs_model
@pytest.mark.parametrize("gamma", [3, 4, 6])
def test_max_iterations_never_clamps_gamma(gpt2, gamma: int) -> None:
    """Fixed-iteration mode: every iteration draws from the SAME distribution.

    This is what a distribution study needs. Under max_new_tokens the final
    iteration is budget-clamped to a smaller gamma, and excluding those afterwards
    conditions the sample on 'not the final iteration' -- a selection effect. Fixing
    it at the source removes the effect rather than correcting for it.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    from specdec.seeding import make_generator

    r = generate_speculative(
        model, model, ids,
        DecodeConfig(temperature=1.0, strict=True, trace=True, max_iterations=25),
        gamma=gamma, generator=make_generator(11), eos_token_id=None,
    )
    assert r.stats["iterations"] == 25
    assert all(t.this_gamma == gamma for t in r.trace), (
        f"clamped iterations present: {sorted({t.this_gamma for t in r.trace})}"
    )
    # And the dispersion machinery must find nothing to exclude.
    from specdec.dispersion import split_clamped

    clean, clamped = split_clamped(r.trace, gamma)
    assert len(clamped) == 0 and len(clean) == 25


@pytest.mark.needs_model
def test_max_new_tokens_still_clamps(gpt2) -> None:
    """The contrast: token-budget mode DOES clamp, which is why max_iterations exists.

    32 rather than 30 deliberately. A model drafting for itself accepts everything,
    so it emits exactly gamma+1 = 5 tokens per iteration; 30 divides evenly and the
    budget never lands awkwardly, so nothing clamps. 32 leaves a remainder of 2,
    which forces the final iteration to draft a smaller gamma -- the very effect
    being demonstrated.
    """
    model, tok = gpt2
    ids = tok(PREFIX, return_tensors="pt").input_ids
    from specdec.seeding import make_generator

    r = generate_speculative(
        model, model, ids,
        DecodeConfig(max_new_tokens=32, temperature=1.0, strict=True, trace=True),
        gamma=4, generator=make_generator(11), eos_token_id=None,
    )
    assert r.new_tokens.shape[1] == 32
    assert any(t.this_gamma < 4 for t in r.trace), "expected a budget-clamped final iteration"
