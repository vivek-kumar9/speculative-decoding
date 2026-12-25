"""Batched speculative decoding where rows accept different numbers of tokens.

With ``B > 1``, rows accept different numbers of draft tokens in the same iteration (row
A accepts 4, row B accepts 1). Each row then commits a different amount, and its KV
cache has to be rolled back to its own length without mixing rows. The single-sequence
tests can't check this.

Representation
--------------
Sequences are left-padded, so every row's current token is in the same rightmost column.
``position_ids`` come from the cumulative sum of the attention mask, so each row's real
tokens get positions ``0..len-1`` whatever the padding.

Rollback leaves no holes. After accept/reject, each row of the cache is re-aligned:
rejected tokens are removed and the rest is right-aligned. Masking rejected tokens in
place would leave holes that pile up in rows that accept less, and these cost memory and
attention time, which would distort the batch-size ablation.

No draft lag
------------
In the single-sequence decoder the draft cache can be one token behind. In a batch only
some rows would lag, which makes the bookkeeping much harder. So the batched draft also
processes its last proposal (one extra draft pass per iteration), and both caches end at
``committed - 1`` in every iteration and share one index.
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
    """Re-index every layer's K/V along the time axis in place.

    ``index`` is ``(B, T_new)``. Entry ``[b, j]`` is the source position for destination
    ``j`` of row ``b``. Padding destinations point at 0 and are masked out by attention.
    """
    idx = index.clamp(min=0)
    for layer in cache.layers:
        B, H, _, D = layer.keys.shape
        g = idx[:, None, :, None].expand(B, H, index.shape[1], D)
        layer.keys = torch.gather(layer.keys, 2, g)
        layer.values = torch.gather(layer.values, 2, g)


def _forward(model, tokens, cache_mask, cache):
    """One batched forward pass feeding ``tokens`` (B, N) on top of ``cache``.

    position_ids come from the full (cache + new) attention mask, so left-padding
    doesn't shift a row's positions. Returns logits (B, N, V).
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
    # Gather timing, filled only when profile=True. Re-aligning the cache is a full KV
    # gather in every iteration, and its cost grows with B and sequence length, the same
    # direction as the compute-bound slowdown that the batch ablation measures. Timing
    # it separately keeps the two apart.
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
    """Speculative decoding for a batch where each row accepts its own number of tokens.

    ``input_ids`` is ``(B, L)``, left-padded. ``attention_mask`` marks real tokens and
    defaults to all real. Each row follows its own target distribution. ``new_tokens``
    is ``(B, max_emitted)``, right-padded with ``pad_token_id``.

    ``profile=True`` syncs around the cache gather and the whole iteration and records
    ``gather_fraction``, the share of iteration time spent on rollback. Run it in a
    separate pass, because the syncs change absolute timing.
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
        # A row is done at EOS or at the token budget. Continue while any row is still
        # going, or the slower rows would get fewer tokens than requested.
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
        # Process the last proposal so the draft cache also ends at committed-1.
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
        # After the forward pass both caches hold (prev_real + gamma + 1) real positions
        # per row, right-aligned. Row b keeps its first (new_committed - 1).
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
    """Vanilla batched autoregressive decoding (left-padded), the baseline for the batch
    ablation.

    Every batched speedup is measured against this at the same B. position_ids come from
    the attention mask, so left-padding doesn't shift positions.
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
