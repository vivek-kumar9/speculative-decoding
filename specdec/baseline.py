"""Vanilla autoregressive decoding against an explicit KV cache.

No ``model.generate()``. This is both the speed baseline every speedup is measured
against and the correctness reference the speculative path must reproduce, so it
has to be ours end to end -- a baseline you did not write is a baseline you cannot
reason about when the numbers disagree.

Loop shape
----------
The loop is primed on ``prompt[:-1]`` and then feeds exactly one committed token
per iteration. That is one token more awkward than the obvious "forward the whole
prompt, then loop" structure, and it is deliberate: it makes the cache invariant

    cache_len == seq_len - 1

hold uniformly at the top of *every* iteration, including the first. The same
invariant then carries over unchanged to speculative decoding, where the target is
fed ``[last_committed_token, x_1, ..., x_gamma]`` and therefore needs a cache that
holds everything *except* the last committed token. Sharing one invariant across
both decoders is what makes the strict-mode assertion meaningful.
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
    # Mask logits at index >= this to -inf, identically for draft and target.
    # Set from len(tokenizer) by models.load_pair. Untrained embedding padding rows
    # carry arbitrary logits and can be emitted as undecodable ids -- see
    # sampling.apply_sampling_transform. Not optional on any padded-vocab model.
    mask_id_floor: int | None = None
    # Stop after this many speculative ITERATIONS rather than after
    # max_new_tokens. Fixed-iteration decoding keeps this_gamma == gamma always, so
    # no iteration is budget-clamped. That matters for distribution studies: the
    # alternative is excluding clamped iterations, which conditions on "not the
    # final iteration" -- a selection effect you then have to reason about -- and it
    # breaks the estimating-equation identity, which holds only at constant gamma.
    max_iterations: int | None = None
    # Record a per-iteration trace (speculative only). Opt-in: the benchmark path
    # should not grow a list per iteration, and only the Phase 6 distributional
    # analysis needs it.
    trace: bool = False
    # Record the target's next-token logits at every committed position (speculative
    # only). These are the logits the incremental, roll-back-able KV cache actually
    # produced. Comparing them to a fresh full-sequence forward pass is the Tier 2
    # "shadow check": if the cache was ever wrong, they diverge by O(1). Opt-in --
    # the logit rows are large (V per committed token). See test_equivalence.py.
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
    # Per-iteration records, populated only when DecodeConfig.trace is set.
    # Deliberately NOT in stats: it must not bloat every results JSON, and only
    # the Phase 6 distributional analysis consumes it.
    trace: list = field(default_factory=list)
    # (num_emitted, vocab) target logits at each committed position, populated only
    # when DecodeConfig.record_logits is set. Aligned so row k is the distribution
    # that produced the emitted token at absolute position prompt_len + k.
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
        input_ids: ``(B, L)`` prompt token ids. All rows must be the same length;
            ragged prompts need padding, which arrives with the batch ablation.
        config: decoding parameters.
        generator: explicit RNG stream. Threaded rather than global so the
            baseline and speculative decoders can draw independently.
        eos_token_id: stop once every row has emitted EOS.
        attention_mask: ``(B, L)``; defaults to all-ones.

    Returns:
        A :class:`DecodeResult`. ``num_forward_passes`` counts model calls, which
        is what the speculative path reduces and therefore the quantity the
        theory predicts.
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

    # Prime on everything except the final prompt token, establishing
    # cache_len == seq_len - 1 before the first iteration. A length-1 prompt needs
    # no priming: cache_len == 0 == seq_len - 1 already holds.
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
        # Invariant holds at the top of every iteration.
        cache.check(seq.shape[1])

        out = model(
            input_ids=seq[:, -1:],
            attention_mask=attention_mask,
            past_key_values=cache.cache,
            use_cache=True,
        )
        forward_passes += 1

        # Both models go through the identical transform. Same function, same
        # argument order, no exceptions -- see sampling.apply_sampling_transform.
        probs = apply_sampling_transform(
            out.logits[:, -1, :],
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            mask_id_floor=config.mask_id_floor,
        )
        next_token = sample_from_probs(probs, generator=generator).unsqueeze(-1)

        # A finished row emits EOS forever, so its text is unaffected by however
        # many extra steps the batch runs to keep its slower rows going.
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
