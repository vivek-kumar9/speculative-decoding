"""KV cache rollback and invariant tests.

These verify the machinery Phase 2 leans on: that ``crop`` genuinely truncates a
real GPT-2 cache, that a cropped-and-replayed cache is numerically identical to
one that never saw the rejected tokens, and that the strict-mode invariant fires
on the off-by-one errors it exists to catch.

The middle claim is the important one. Speculative decoding advances the cache
over draft tokens that may be rejected and then rolls back. If rollback leaves any
residue, the next forward pass attends over contaminated context and the output
distribution is silently wrong -- fluent text, wrong distribution, no exception.
"""

from __future__ import annotations

import pytest
import torch

from specdec.cache import CacheInvariantError, KVCache


# --------------------------------------------------------------------------
# Invariant logic (no models)
# --------------------------------------------------------------------------


def test_invariant_passes_when_satisfied() -> None:
    cache = KVCache.empty(strict=True)
    # An empty cache with a 1-token sequence satisfies cache_len == seq_len - 1.
    cache.check(seq_len=1)


def test_invariant_is_noop_when_not_strict() -> None:
    """Strict mode is opt-in so the benchmark path pays nothing for it."""
    cache = KVCache.empty(strict=False)
    cache.check(seq_len=999)  # would be a violation under strict


# --------------------------------------------------------------------------
# expect_lag is an exact declaration, NOT a tolerance
# --------------------------------------------------------------------------
#
# This is the property that keeps check() an invariant. A check that accepted
# "lag of 0 or 1" would be a band wide enough to contain the very off-by-one it
# exists to catch. The caller declares the lag it expects; equality is asserted.
# Both directions below must fail, which is what proves it is not a range.


def test_expect_lag_zero_rejects_a_lagging_cache() -> None:
    """A cache one short must fail when the caller declared no lag."""
    cache = KVCache(cache=_StubCache(4), name="draft", strict=True)
    cache.check(seq_len=5, expect_lag=0)  # 4 == 5-1-0, exact
    with pytest.raises(CacheInvariantError, match=r"drift\s+==\s+-1"):
        cache.check(seq_len=6, expect_lag=0)  # 4 != 6-1-0


def test_expect_lag_one_rejects_an_exact_cache() -> None:
    """Declaring lag=1 where the cache is exact must ALSO fail.

    The direction that proves this is equality rather than a ceiling: if a lag
    declaration were merely permissive, an exact cache would satisfy expect_lag=1
    and the declaration would carry no information.
    """
    cache = KVCache(cache=_StubCache(5), name="draft", strict=True)
    cache.check(seq_len=6, expect_lag=0)  # 5 == 6-1-0, exact
    with pytest.raises(CacheInvariantError, match=r"drift\s+==\s+\+1"):
        cache.check(seq_len=6, expect_lag=1)  # 5 != 6-1-1


def test_expect_lag_one_accepts_exactly_one_short() -> None:
    """The legitimate post-full-accept state, and only that state."""
    cache = KVCache(cache=_StubCache(4), name="draft", strict=True)
    cache.check(seq_len=6, expect_lag=1)  # 4 == 6-1-1, exact
    with pytest.raises(CacheInvariantError):
        cache.check(seq_len=7, expect_lag=1)  # 4 != 7-1-1


def test_crop_beyond_length_is_an_error() -> None:
    """Cropping longer than the cache means the caller's mental model is wrong."""
    cache = KVCache.empty(strict=True)
    with pytest.raises(CacheInvariantError, match="cache holds only"):
        cache.crop(5)


def test_crop_to_negative_is_an_error() -> None:
    cache = KVCache.empty(strict=True)
    with pytest.raises(ValueError):
        cache.crop(-1)


# --------------------------------------------------------------------------
# Against a real model
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gpt2():
    """Small model for cache mechanics. gpt2 (124M) is enough to exercise them."""
    from conftest import require_model

    require_model("gpt2")
    transformers = pytest.importorskip("transformers")
    model = transformers.AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    return model.eval()


@pytest.mark.needs_model
def test_crop_truncates_a_real_cache(gpt2) -> None:
    cache = KVCache.empty(strict=True)
    ids = torch.arange(10).unsqueeze(0)

    with torch.inference_mode():
        gpt2(input_ids=ids, past_key_values=cache.cache, use_cache=True)
    assert cache.length == 10

    cache.crop(6)
    assert cache.length == 6

    # Cropping is not just a bookkeeping change: the underlying tensors shrink.
    for layer in cache.cache.layers:
        assert layer.keys.shape[-2] == 6
        assert layer.values.shape[-2] == 6


@pytest.mark.needs_model
def test_rollback_then_replay_is_identical_to_never_having_drafted(gpt2) -> None:
    """The core rollback guarantee.

    Path A: forward a prefix, speculatively forward 4 more tokens, roll back, then
            forward the *real* continuation.
    Path B: forward the prefix, then forward the real continuation directly.

    The logits must be identical. If crop left any residue, path A would attend
    over the discarded tokens and diverge -- which is exactly the silent
    corruption this test exists to rule out.
    """
    prefix = torch.arange(8).unsqueeze(0)
    rejected = torch.tensor([[100, 200, 300, 400]])   # drafted, then rejected
    real = torch.tensor([[42, 43]])                   # what actually got committed

    with torch.inference_mode():
        # Path A: draft, roll back, replay.
        cache_a = KVCache.empty(name="a", strict=True)
        gpt2(input_ids=prefix, past_key_values=cache_a.cache, use_cache=True)
        gpt2(input_ids=rejected, past_key_values=cache_a.cache, use_cache=True)
        assert cache_a.length == 12
        cache_a.crop(8)                                # roll back the rejected span
        assert cache_a.length == 8
        out_a = gpt2(input_ids=real, past_key_values=cache_a.cache, use_cache=True)

        # Path B: the clean history.
        cache_b = KVCache.empty(name="b", strict=True)
        gpt2(input_ids=prefix, past_key_values=cache_b.cache, use_cache=True)
        out_b = gpt2(input_ids=real, past_key_values=cache_b.cache, use_cache=True)

    assert torch.allclose(out_a.logits, out_b.logits, atol=1e-5), (
        "rollback left residue: logits after crop+replay differ from the clean path"
    )


@pytest.mark.needs_model
def test_cached_decode_matches_uncached_forward(gpt2) -> None:
    """Incremental decoding with a cache == one full forward over the sequence.

    This is the assumption the whole project rests on: that a KV cache is a pure
    optimisation with no effect on the distribution.
    """
    ids = torch.tensor([[15496, 11, 616, 1438, 318]])  # "Hello, my name is"

    with torch.inference_mode():
        full = gpt2(input_ids=ids).logits[:, -1, :]

        cache = KVCache.empty(strict=True)
        gpt2(input_ids=ids[:, :-1], past_key_values=cache.cache, use_cache=True)
        incremental = gpt2(
            input_ids=ids[:, -1:], past_key_values=cache.cache, use_cache=True
        ).logits[:, -1, :]

    assert torch.allclose(full, incremental, atol=1e-4)


@pytest.mark.needs_model
def test_invariant_catches_a_missing_forward_pass(gpt2) -> None:
    """Strict mode fires on the negative-drift error (a skipped forward pass)."""
    cache = KVCache.empty(strict=True)
    ids = torch.arange(6).unsqueeze(0)
    with torch.inference_mode():
        gpt2(input_ids=ids[:, :-1], past_key_values=cache.cache, use_cache=True)

    cache.check(seq_len=6)  # cache_len == 5 == 6 - 1, correct

    with pytest.raises(CacheInvariantError, match="drift"):
        cache.check(seq_len=8)  # pretend 2 more tokens were committed


@pytest.mark.needs_model
def test_invariant_catches_unrolled_back_draft(gpt2) -> None:
    """Strict mode fires on the positive-drift error (rollback forgotten).

    This is the #1 silent-wrongness bug: draft tokens advanced the cache and were
    never rolled back after rejection.
    """
    cache = KVCache.empty(strict=True)
    with torch.inference_mode():
        gpt2(input_ids=torch.arange(5).unsqueeze(0), past_key_values=cache.cache, use_cache=True)
        gpt2(input_ids=torch.tensor([[7, 8, 9]]), past_key_values=cache.cache, use_cache=True)

    # 8 cached positions, but only 6 tokens were actually committed.
    with pytest.raises(CacheInvariantError, match=r"drift\s+==\s+\+3"):
        cache.check(seq_len=6)


def test_check_matches_detects_divergence() -> None:
    a = KVCache.empty(name="draft", strict=True)
    b = KVCache.empty(name="target", strict=True)
    a.check_matches(b)  # both empty, fine

    # Simulate the draft having advanced without the target.
    with pytest.raises(CacheInvariantError, match="cache length mismatch"):
        object.__setattr__(a, "cache", _StubCache(3))
        a.check_matches(b)


class _StubCache:
    """Minimal stand-in exposing just get_seq_length, for the mismatch test."""

    def __init__(self, n: int) -> None:
        self._n = n

    def get_seq_length(self) -> int:
        return self._n
