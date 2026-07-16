"""KV cache wrapper with rollback and invariant checking.

Why this module exists
----------------------
Speculative decoding advances a model's KV cache over tokens that may turn out to
be rejected, so the cache must be rolled back to the accepted prefix on every
iteration. Off-by-one errors here are the single most dangerous class of bug in
this project, because they are *silent*: the code runs, no exception fires, the
output is fluent English, and the sampled distribution is quietly wrong. There is
no test output that looks different until you measure the distribution itself.

The defence is an explicit, named invariant that is asserted every iteration under
``strict`` mode.

The invariant
-------------
``cache_len == seq_len - 1``

That is: after a forward pass over a sequence of ``seq_len`` tokens, the cache
holds keys/values for all but the last token, because the last token's logits are
what we are about to consume and its own K/V are only needed once we commit to a
*successor*. Equivalently: the cache always describes the context that the next
forward pass will *extend*, never the token that pass will process.

Concretely, a model whose cache holds ``n`` entries is ready to be fed exactly one
new token (the token at position ``n``), and will return the distribution for
position ``n+1``.
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import DynamicCache


class CacheInvariantError(AssertionError):
    """Raised when the KV cache length does not match the committed sequence."""


@dataclass
class KVCache:
    """A thin wrapper over HF's ``DynamicCache`` adding rollback + invariants.

    We wrap rather than reimplement: ``DynamicCache.crop(n)`` already performs the
    per-layer tensor truncation correctly and is maintained against the model
    implementations we call. Reimplementing it would mean re-deriving per-architecture
    cache layouts for no benefit. What HF does *not* provide is the invariant
    checking, which is the part that actually protects this algorithm -- so that is
    what this wrapper adds.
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

        Called after accept/reject to discard the K/V of rejected draft tokens.
        Cropping to a length longer than the cache is a no-op in HF; we treat it
        as a bug here, because it means the caller's model of the cache state
        disagrees with reality -- exactly the confusion this class exists to catch.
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
        """Crop to ``max_length`` only if the cache is longer; otherwise no-op.

        Exists for the draft cache specifically. After an iteration in which every
        draft token was accepted, the draft cache is legitimately *one short* of
        the committed prefix -- it never processed its own final proposal, because
        doing so would cost a forward pass whose logits the algorithm never reads.
        Asking :meth:`crop` to extend would (correctly) raise there, so the draft
        uses this instead and re-syncs by catching up on its next forward pass.
        """
        if self.length > max_length:
            self.crop(max_length)

    def reset(self) -> None:
        """Drop all cached state."""
        self.cache = DynamicCache()

    def check(self, seq_len: int, allow_lag: int = 0) -> None:
        """Assert the invariant ``cache_len == seq_len - 1``.

        ``seq_len`` is the number of committed tokens, including the one whose
        logits we are about to consume. No-op unless ``strict``, so the assertion
        costs nothing on the benchmark path while remaining available whenever a
        result looks suspicious.

        ``allow_lag`` permits the cache to be up to that many positions *behind*
        the invariant, but never ahead. Only the draft cache uses it, and only for
        lag 1 -- see :meth:`crop_to_at_most` for why that state is legitimate.
        Being *ahead* is never legitimate for either model: it means draft tokens
        advanced the cache and were not rolled back, which is the silent-wrongness
        bug this class exists to catch. So the tolerance is deliberately one-sided.
        """
        if not self.strict:
            return
        expected = seq_len - 1
        actual = self.length
        if actual > expected or actual < expected - allow_lag:
            tolerance = f" (lag of up to {allow_lag} permitted)" if allow_lag else ""
            raise CacheInvariantError(
                f"{self.name}: cache invariant violated.\n"
                f"  expected cache_len == seq_len - 1 == {expected}{tolerance}\n"
                f"  actual   cache_len == {actual}\n"
                f"  seq_len  == {seq_len}\n"
                f"  drift    == {actual - expected:+d}\n"
                "A positive drift means the cache holds K/V for tokens that were "
                "rejected and rolled back; a negative drift means a forward pass "
                "was skipped. Either way the next forward pass would attend over "
                "the wrong context and silently sample from the wrong distribution."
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
