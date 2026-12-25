"""KV cache wrapper with rollback and a length check.

Speculative decoding runs the cache over tokens that may be rejected, so it has to be
rolled back to the accepted prefix in every iteration. An off-by-one error here raises
no exception. The output still reads as fluent English, but it is sampled from the wrong
distribution. So under ``strict`` mode this is asserted in every iteration:

  cache_len == seq_len - 1

After a forward pass over ``seq_len`` tokens, the cache holds keys and values for all
but the last token. The cache describes the context that the next forward pass will
extend, and the last token is what that pass will process. A model whose cache holds
``n`` entries is ready for the token at position ``n`` and returns the distribution for
position ``n+1``.
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import DynamicCache


class CacheInvariantError(AssertionError):
    """Raised when the KV cache length does not match the committed sequence."""


@dataclass
class KVCache:
    """A thin wrapper over HF's ``DynamicCache`` that adds rollback checks.

    ``DynamicCache.crop(n)`` already truncates the tensors correctly for each
    architecture, so it isn't reimplemented here. HF doesn't check that the cache length
    matches the committed sequence, so this class does.
    """

    cache: DynamicCache
    name: str = "cache"
    strict: bool = False

    @classmethod
    def empty(cls, name: str = "cache", strict: bool = False) -> KVCache:
        return cls(cache=DynamicCache(), name=name, strict=strict)

    def __len__(self) -> int:
        return self.length

    @property
    def length(self) -> int:
        """Number of positions currently held in the cache."""
        return self.cache.get_seq_length()

    def crop(self, max_length: int) -> None:
        """Roll the cache back to ``max_length`` positions.

        Called after accept/reject to drop the K/V of rejected draft tokens. HF ignores
        a crop to more than the current length. Here it is an error, because it means
        the caller is wrong about the cache state.
        """
        if max_length < 0:
            raise ValueError(f"cannot crop {self.name} to negative length {max_length}")
        current = self.length
        if max_length > current:
            raise CacheInvariantError(
                f"{self.name}: crop to {max_length} but cache holds only {current}. "
                "The caller believes the cache is longer than it is."
            )
        if max_length < current:
            self.cache.crop(max_length)

    def crop_to_at_most(self, max_length: int) -> None:
        """Crop to ``max_length`` only if the cache is longer.

        Used for the draft cache. When every draft token was accepted, the draft cache
        is one short of the committed prefix, because the draft never processed its own
        last proposal. :meth:`crop` would raise there. The draft catches up on its next
        forward pass.
        """
        if self.length > max_length:
            self.crop(max_length)

    def reset(self) -> None:
        """Drop all cached state."""
        self.cache = DynamicCache()

    def check(self, seq_len: int, expect_lag: int = 0) -> None:
        """Assert that ``cache_len == seq_len - 1 - expect_lag``.

        ``seq_len`` is the number of committed tokens, including the one about to be
        processed. Does nothing unless ``strict`` is set, so the benchmark doesn't pay
        for it.

        ``expect_lag`` is an exact value and not a tolerance. The caller says how far
        behind the cache must be, and equality is asserted. Accepting "a lag of 0 or 1"
        would let through the off-by-one errors this is meant to catch. The draft passes
        ``expect_lag=1`` after a full accept and ``expect_lag=0`` everywhere else.
        """
        if not self.strict:
            return
        expected = seq_len - 1 - expect_lag
        actual = self.length
        if actual != expected:
            lag_note = (
                f"\n  (caller declared expect_lag={expect_lag}, so the cache was "
                f"required to hold exactly seq_len - 1 - {expect_lag} == {expected})"
                if expect_lag
                else ""
            )
            raise CacheInvariantError(
                f"{self.name}: cache invariant violated.\n"
                f"  expected cache_len == {expected}\n"
                f"  actual   cache_len == {actual}\n"
                f"  seq_len  == {seq_len}\n"
                f"  drift    == {actual - expected:+d}{lag_note}\n"
                "A positive drift means the cache holds K/V for tokens that were "
                "rejected and rolled back; a negative drift means a forward pass "
                "was skipped. Either way the next forward pass would attend over "
                "the wrong context and sample from the wrong distribution."
            )

    def check_matches(self, other: KVCache) -> None:
        """Assert two caches (draft and target) agree on their prefix length."""
        if not (self.strict or other.strict):
            return
        if self.length != other.length:
            raise CacheInvariantError(
                f"cache length mismatch: {self.name}={self.length} "
                f"{other.name}={other.length}. The draft and target disagree about "
                "how much context is committed."
            )
