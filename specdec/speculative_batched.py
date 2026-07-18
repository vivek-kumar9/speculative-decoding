"""Ragged-acceptance batched speculative decoding.

The hardest correctness surface in the technique, and invisible to every single-
sequence test: at ``B > 1`` different rows accept different numbers of draft tokens
in the same iteration (row A accepts 4, row B accepts 1), so each row commits a
different amount and each row's KV cache must be rolled back to its OWN accepted
length -- without leaking state across the batch dimension.

Representation
--------------
Sequences are **left-padded** (real tokens right-aligned), so every row's current
token sits at the same rightmost index and a single column feeds them all.
``position_ids`` come from the cumulative sum of the attention mask, so each row's
real tokens get positions ``0..len-1`` regardless of how much left-padding it has.

Rollback is **hole-free**: after accept, the cache is physically re-aligned per row
(rejected drafts gathered out, survivors right-aligned) rather than masked in place.
Masked holes would accumulate for rows that persistently accept less, and they cost
both memory and attention compute -- exactly what the batch-size ablation measures,
so leaving holes would corrupt the finding.

No draft lag
------------
The single-sequence decoder lets the draft cache lag by one (it never processes its
own last proposal). In a batch that lag is *ragged* -- only full-accept rows lag --
which makes cache bookkeeping much harder. So the batched draft processes its last
proposal too (one extra cheap draft forward per iteration), and BOTH caches then end
at ``committed - 1`` every iteration and re-align with a single shared index.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch

from .baseline import DecodeConfig, DecodeResult
from .cache import KVCache
from .device import sync
from .sampling import acceptance_prob, apply_sampling_transform, residual_probs, sample_from_probs


def _gather_along_time(cache, index: torch.Tensor) -> None:
    """Re-index every layer's K/V along the time axis in place (the hole-free rollback).

    ``index`` is ``(B, T_new)``; entry ``[b, j]`` is the source time position that
    destination ``j`` of row ``b`` holds. Padding destinations point at 0 and are
    masked out by attention. Physically drops rejected-draft K/V, right-aligns survivors.
    """
    idx = index.clamp(min=0)
    for layer in cache.layers:
        B, H, _, D = layer.keys.shape
        g = idx[:, None, :, None].expand(B, H, index.shape[1], D)
        layer.keys = torch.gather(layer.keys, 2, g)
        layer.values = torch.gather(layer.values, 2, g)


def _forward(model, tokens, cache_mask, cache):
    """One batched forward feeding ``tokens`` (B, N) on top of ``cache``.

    position_ids come from the full (cache + new) attention mask so left-padding and
    rolled-back gaps never shift a row's positions. Returns logits (B, N, V).
    """
    B, N = tokens.shape
    ones = torch.ones(B, N, dtype=cache_mask.dtype, device=tokens.device)
    full_mask = torch.cat([cache_mask, ones], dim=1)
    pos = (full_mask.long().cumsum(-1) - 1)[:, -N:].clamp(min=0)
    return model(input_ids=tokens, attention_mask=full_mask, position_ids=pos,
                 past_key_values=cache.cache, use_cache=True).logits


@dataclass
class BatchStats:
    iterations: int = 0
    proposed: int = 0
    evaluated: int = 0
    accepted: int = 0
    emitted_per_row: list | None = None
    target_forward_passes: int = 0
    # Gather-profiling (only populated when profile=True): the per-iteration hole-free
    # cache re-alignment is a full KV gather whose cost scales with B and sequence
    # length -- the SAME direction as the compute-bound decay the batch ablation
    # measures. Timing it separately lets the decay curve be read with this
    # implementation overhead visible and separable, not silently confounded.
    gather_seconds: float = 0.0
    iteration_seconds: float = 0.0

    @property
    def gather_fraction(self) -> float:
        return self.gather_seconds / self.iteration_seconds if self.iteration_seconds else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "decoder": "speculative_batched",
            "iterations": self.iterations,
            "proposed_draft_tokens": self.proposed,
            "evaluated_draft_tokens": self.evaluated,
            "accepted_draft_tokens": self.accepted,
            "acceptance_rate_alpha": self.accepted / self.evaluated if self.evaluated else float("nan"),
            "target_forward_passes": self.target_forward_passes,
            "emitted_per_row": self.emitted_per_row,
            "gather_seconds": self.gather_seconds,
            "iteration_seconds": self.iteration_seconds,
            "gather_fraction": self.gather_fraction,
        }


@torch.inference_mode()
def generate_speculative_batched(
    draft_model, target_model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
    config: DecodeConfig, gamma: int = 4, generator: torch.Generator | None = None,
    eos_token_id: int | None = None, pad_token_id: int | None = None,
    record_logits: bool = False, profile: bool = False,
) -> DecodeResult:
    """Speculative decoding for a batch with per-row ragged acceptance.

    ``input_ids`` is ``(B, L)`` LEFT-padded; ``attention_mask`` (defaults all-real)
    marks real tokens. Emits each row's own target distribution. ``new_tokens`` is
    ``(B, max_emitted)`` right-padded with ``pad_token_id``.

    ``profile=True`` syncs around the cache-gather and the whole iteration and records
    ``gather_fraction`` -- how much of per-iteration wall-clock the hole-free rollback
    costs. Use it in a SEPARATE pass (the syncs perturb absolute timing); the fraction
    is what disambiguates gather overhead from the fundamental compute-bound decay.
    """
    device = input_ids.device
    B = input_ids.shape[0]
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if pad_token_id is None:
        pad_token_id = eos_token_id if eos_token_id is not None else 0

    def transform(logits):
        return apply_sampling_transform(logits, temperature=config.temperature,
                                        top_k=config.top_k, top_p=config.top_p,
                                        mask_id_floor=config.mask_id_floor)

    committed = [row[m.bool()].tolist() for row, m in zip(input_ids, attention_mask)]
    prompt_len = [len(c) for c in committed]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    recorded: list[list[torch.Tensor]] = [[] for _ in range(B)]
    stats = BatchStats(emitted_per_row=[0] * B)
    budget = config.max_new_tokens

    target_cache = KVCache.empty(name="t", strict=config.strict)
    draft_cache = KVCache.empty(name="d", strict=config.strict)

    # ---- Prime both caches on committed[:-1] per row, right-aligned (left-padded) ----
    cache_mask = _prime(draft_model, target_model, committed, pad_token_id, device,
                        draft_cache, target_cache)

    def _all_done() -> bool:
        # A row is done when it has hit EOS or reached the token budget. Continue while
        # ANY row is still generating -- stopping when the FASTEST row finishes would
        # strand slower rows with fewer tokens than requested.
        return all(bool(finished[b]) or stats.emitted_per_row[b] >= budget for b in range(B))

    while not _all_done():
        stats.iterations += 1
        if profile:
            sync(device)
            _it0 = perf_counter()
        last_tok = torch.tensor([[c[-1]] for c in committed], device=device)   # (B,1)

        # ---- 1. Draft gamma tokens; then process the last (no ragged lag) ----
        q_probs, draft_tokens = [], []
        dmask, cur = cache_mask, last_tok
        for _ in range(gamma):
            logits = _forward(draft_model, cur, dmask, draft_cache)
            dmask = torch.cat([dmask, torch.ones(B, cur.shape[1], dtype=dmask.dtype, device=device)], dim=1)
            q = transform(logits[:, -1, :])
            x = sample_from_probs(q, generator=generator)
            q_probs.append(q)
            draft_tokens.append(x)
            cur = x.unsqueeze(-1)
        # process the final proposal so the draft cache ends at committed-1 too.
        _forward(draft_model, cur, dmask, draft_cache)
        drafts = torch.stack(draft_tokens, dim=1)          # (B, gamma)

        # ---- 2. Verify: target over [last_committed, drafts] in ONE pass ----
        tlogits = _forward(target_model, torch.cat([last_tok, drafts], dim=1), cache_mask, target_cache)
        stats.target_forward_passes += 1

        # ---- 3. Accept/reject PER ROW ----
        n_acc = torch.zeros(B, dtype=torch.long, device=device)
        still = ~finished
        for i in range(gamma):
            p_i = transform(tlogits[:, i, :])
            acc_p = acceptance_prob(p_i, q_probs[i]).gather(-1, drafts[:, i:i+1]).squeeze(-1)
            r = torch.rand(B, generator=generator, device=device)
            still = still & (r < acc_p)
            n_acc = n_acc + still.long()

        # ---- 4. Commit accepted + one correction/bonus per row; per-row EOS/budget ----
        prev_real = cache_mask.sum(1)                       # real cache len before verify (= committed-1)
        for b in range(B):
            if finished[b]:
                continue
            nb = int(n_acc[b])
            toks = drafts[b, :nb].tolist()
            final = transform(tlogits[b:b+1, nb, :])[0]
            if nb < gamma:
                final = residual_probs(final, q_probs[nb][b])
            toks.append(int(sample_from_probs(final.unsqueeze(0), generator=generator)[0]))
            if eos_token_id is not None and eos_token_id in toks:
                toks = toks[:toks.index(eos_token_id) + 1]
                finished[b] = True
            toks = toks[:max(budget - stats.emitted_per_row[b], 0)]
            committed[b].extend(toks)
            stats.emitted_per_row[b] += len(toks)
            stats.proposed += gamma
            stats.evaluated += nb + (1 if nb < gamma else 0)
            stats.accepted += nb
            if record_logits and toks:
                recorded[b].append(tlogits[b, :len(toks), :].detach().clone())

        # ---- 5. Hole-free per-row cache rollback via one shared gather ----
        # Post-forward both caches hold real content = (prev_real + gamma + 1) per row,
        # right-aligned. Row b keeps its first (new_committed - 1) real positions.
        keep = torch.tensor([len(c) - 1 for c in committed], device=device).clamp(min=0)
        Cnew = int(keep.max().item())
        Cver_t, Cver_d = target_cache.length, draft_cache.length
        idx_t = torch.zeros(B, Cnew, dtype=torch.long, device=device)
        idx_d = torch.zeros(B, Cnew, dtype=torch.long, device=device)
        new_mask = torch.zeros(B, Cnew, dtype=torch.long, device=device)
        for b in range(B):
            kb = int(keep[b])
            if kb <= 0:
                continue
            real = int(prev_real[b] + gamma + 1)            # real positions post-forward
            start_t, start_d = Cver_t - real, Cver_d - real
            idx_t[b, Cnew - kb:] = torch.arange(start_t, start_t + kb, device=device)
            idx_d[b, Cnew - kb:] = torch.arange(start_d, start_d + kb, device=device)
            new_mask[b, Cnew - kb:] = 1
        if profile:
            sync(device)
            _g0 = perf_counter()
        _gather_along_time(target_cache.cache, idx_t)
        _gather_along_time(draft_cache.cache, idx_d)
        if profile:
            sync(device)
            stats.gather_seconds += perf_counter() - _g0
        cache_mask = new_mask
        if profile:
            sync(device)
            stats.iteration_seconds += perf_counter() - _it0

    # ---- assemble right-padded (B, max_emitted) new tokens ----
    emitted = [committed[b][prompt_len[b]:] for b in range(B)]
    max_e = max((len(e) for e in emitted), default=0)
    new_tokens = torch.full((B, max_e), pad_token_id, device=device, dtype=torch.long)
    for b, e in enumerate(emitted):
        if e:
            new_tokens[b, :len(e)] = torch.tensor(e, device=device)

    committed_logits = None
    if record_logits:
        committed_logits = [torch.cat(recorded[b], 0) if recorded[b]
                            else torch.empty(0, device=device) for b in range(B)]

    return DecodeResult(sequences=None, new_tokens=new_tokens,
                        num_forward_passes=stats.target_forward_passes,
                        stats=stats.to_dict(), committed_logits=committed_logits)


@torch.inference_mode()
def generate_baseline_batched(
    target_model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
    config: DecodeConfig, generator: torch.Generator | None = None,
    eos_token_id: int | None = None, pad_token_id: int | None = None,
) -> DecodeResult:
    """Vanilla batched autoregressive decoding (left-padded) -- the batch-ablation baseline.

    The denominator every batched speedup is measured against, at matching B. Standard
    token-by-token generation with a growing KV cache, position_ids from the attention
    mask so left-padding does not shift positions.
    """
    device = input_ids.device
    B = input_ids.shape[0]
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if pad_token_id is None:
        pad_token_id = eos_token_id if eos_token_id is not None else 0
    cache = KVCache.empty()

    mask = attention_mask.clone()
    out = target_model(input_ids=input_ids, attention_mask=mask,
                       position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0),
                       past_key_values=cache.cache, use_cache=True)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    emitted: list[list[int]] = [[] for _ in range(B)]
    logits = out.logits[:, -1, :]

    for _ in range(config.max_new_tokens):
        probs = apply_sampling_transform(logits, temperature=config.temperature,
                                         top_k=config.top_k, top_p=config.top_p,
                                         mask_id_floor=config.mask_id_floor)
        nxt = sample_from_probs(probs, generator=generator)     # (B,)
        for b in range(B):
            if not finished[b]:
                tok = int(nxt[b])
                emitted[b].append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    finished[b] = True
        if bool(finished.all()):
            break
        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=device)], dim=1)
        out = target_model(input_ids=nxt.unsqueeze(-1), attention_mask=mask,
                           position_ids=(mask.long().cumsum(-1) - 1)[:, -1:].clamp(min=0),
                           past_key_values=cache.cache, use_cache=True)
        logits = out.logits[:, -1, :]

    max_e = max((len(e) for e in emitted), default=0)
    new_tokens = torch.full((B, max_e), pad_token_id, device=device, dtype=torch.long)
    for b, e in enumerate(emitted):
        if e:
            new_tokens[b, :len(e)] = torch.tensor(e, device=device)
    return DecodeResult(sequences=None, new_tokens=new_tokens, num_forward_passes=0,
                        stats={"decoder": "baseline_batched"})


def _prime(draft_model, target_model, committed, pad_token_id, device, draft_cache, target_cache):
    """Prime both caches on committed[:-1] per row, right-aligned. Returns cache_mask."""
    prime_len = [max(len(c) - 1, 0) for c in committed]
    B, Cmax = len(committed), max(prime_len)
    cache_mask = torch.zeros(B, Cmax, dtype=torch.long, device=device)
    if Cmax == 0:
        return cache_mask
    prime = torch.full((B, Cmax), pad_token_id, device=device, dtype=torch.long)
    for b, k in enumerate(prime_len):
        if k > 0:
            prime[b, Cmax - k:] = torch.tensor(committed[b][:k], device=device)
            cache_mask[b, Cmax - k:] = 1
    pos = (cache_mask.long().cumsum(-1) - 1).clamp(min=0)
    for model, cache in ((draft_model, draft_cache), (target_model, target_cache)):
        model(input_ids=prime, attention_mask=cache_mask, position_ids=pos,
              past_key_values=cache.cache, use_cache=True)
    return cache_mask
