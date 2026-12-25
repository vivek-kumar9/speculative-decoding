"""Vanilla autoregressive decoding with an explicit KV cache.

This doesn't use ``model.generate()``. It is the baseline for every speedup number and
the reference that speculative decoding has to match, so it is written here in full.

The loop is primed on ``prompt[:-1]`` and then feeds one committed token per iteration.
Forwarding the whole prompt first would be simpler, but this way

  cache_len == seq_len - 1

holds at the top of every iteration, including the first. The same rule holds in
speculative decoding, where the target is fed ``[last_committed_token, x_1, ...,
x_gamma]`` and needs a cache with everything except the last committed token.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .cache import KVCache
from .sampling import apply_sampling_transform, sample_from_probs


@dataclass(frozen=True)
class DecodeConfig:
    """Decoding parameters shared by the baseline and speculative decoders."""

    max_new_tokens: int = 32
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    strict: bool = False
    # Logits at index >= this are set to -inf for both draft and target.
    # models.load_pair sets it from len(tokenizer). Untrained padding rows have
    # arbitrary logits and can be emitted as ids that don't decode, so any model with a
    # padded vocabulary needs this. See sampling.apply_sampling_transform.
    mask_id_floor: int | None = None
    # Stop after this many speculative iterations and not after max_new_tokens. The
    # budget then never clamps gamma, so this_gamma == gamma in every iteration.
    # Distribution studies need this: dropping clamped iterations afterwards is a
    # selection effect, and the estimating-equation identity only holds at constant
    # gamma.
    max_iterations: int | None = None
    # Record a per-iteration trace (speculative only). Off by default, since only the
    # Phase 6 distribution analysis uses it.
    trace: bool = False
    # Record the target's next-token logits at every committed position (speculative
    # only), as produced by the incremental cache. The Tier 2 shadow check compares them
    # with a fresh full pass: if the cache was ever wrong, they differ by O(1). Off by
    # default because each row has V values. See test_equivalence.py.
    record_logits: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "mask_id_floor": self.mask_id_floor,
            "max_iterations": self.max_iterations,
        }


@dataclass
class DecodeResult:
    """Output of a decoding run."""

    sequences: torch.Tensor          # (B, prompt_len + new_tokens)
    new_tokens: torch.Tensor         # (B, new_tokens)
    num_forward_passes: int = 0      # target-model forward passes
    stats: dict[str, Any] = field(default_factory=dict)
    # Per-iteration records, filled only when DecodeConfig.trace is set. Kept out of
    # stats so they don't end up in every results JSON. Only the Phase 6 analysis uses them.
    trace: list = field(default_factory=list)
    # (num_emitted, vocab) target logits at each committed position, filled only when
    # DecodeConfig.record_logits is set. Row k is the distribution that produced the
    # token at absolute position prompt_len + k.
    committed_logits: torch.Tensor | None = None

    def text(self, tokenizer) -> list[str]:
        return tokenizer.batch_decode(self.new_tokens, skip_special_tokens=True)


@torch.inference_mode()
def generate_baseline(
    model,
    input_ids: torch.Tensor,
    config: DecodeConfig,
    generator: torch.Generator | None = None,
    eos_token_id: int | None = None,
    attention_mask: torch.Tensor | None = None,
) -> DecodeResult:
    """Token-by-token autoregressive decoding with an explicit KV cache.

    Args:
        model: a causal LM.
        input_ids: ``(B, L)`` prompt token ids. All rows must have the same length.
        config: decoding parameters.
        generator: RNG stream, passed in so the baseline and speculative decoders can draw independently.
        eos_token_id: stop once every row has emitted EOS.
        attention_mask: ``(B, L)``; defaults to all ones.

    Returns:
        A :class:`DecodeResult`. ``num_forward_passes`` counts model calls, which is what speculative decoding reduces.
    """
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be (B, L), got {tuple(input_ids.shape)}")

    device = input_ids.device
    batch, prompt_len = input_ids.shape
    cache = KVCache.empty(name="baseline", strict=config.strict)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    seq = input_ids
    forward_passes = 0

    # Prime on everything except the final prompt token, so cache_len == seq_len - 1
    # before the first iteration. A length-1 prompt needs no priming.
    if prompt_len > 1:
        model(
            input_ids=seq[:, :-1],
            attention_mask=attention_mask[:, :-1],
            past_key_values=cache.cache,
            use_cache=True,
        )
        forward_passes += 1

    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    new_tokens: list[torch.Tensor] = []

    for _ in range(config.max_new_tokens):
        # Holds at the top of every iteration.
        cache.check(seq.shape[1])

        out = model(
            input_ids=seq[:, -1:],
            attention_mask=attention_mask,
            past_key_values=cache.cache,
            use_cache=True,
        )
        forward_passes += 1

        # Draft and target both go through this same transform.
        probs = apply_sampling_transform(
            out.logits[:, -1, :],
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            mask_id_floor=config.mask_id_floor,
        )
        next_token = sample_from_probs(probs, generator=generator).unsqueeze(-1)

        # A finished row keeps emitting EOS, so extra steps for the slower rows don't
        # change its text.
        if eos_token_id is not None:
            next_token = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_token, eos_token_id),
                next_token,
            )
            finished = finished | (next_token.squeeze(-1) == eos_token_id)

        seq = torch.cat([seq, next_token], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token)], dim=1
        )
        new_tokens.append(next_token)

        if eos_token_id is not None and bool(finished.all()):
            break

    generated = (
        torch.cat(new_tokens, dim=1)
        if new_tokens
        else torch.empty((batch, 0), dtype=torch.long, device=device)
    )

    return DecodeResult(
        sequences=seq,
        new_tokens=generated,
        num_forward_passes=forward_passes,
        stats={
            "decoder": "baseline",
            "prompt_len": prompt_len,
            "num_new_tokens": int(generated.shape[1]),
            **config.to_dict(),
        },
    )
