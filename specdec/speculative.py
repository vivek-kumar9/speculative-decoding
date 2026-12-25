"""Speculative decoding: the core algorithm.

Implements Algorithm 1 of Leviathan et al. (arXiv:2211.17192, ICML 2023), which is the
same as Algorithm 2 of Chen et al. (arXiv:2302.01318) with the notation swapped. Here
**p = target, q = draft**.

One iteration
-------------
1. **Draft.** Run the draft for gamma steps and keep each ``q'(x_i | prefix, x_<i)``.
2. **Verify.** Run the target once over ``[last_committed_token, x_1, ..., x_gamma]``.
3. **Accept/reject.** In order, accept ``x_i`` with probability ``min(1,
   p'(x_i)/q'(x_i))``. At the first rejection, stop and sample a correction from
   ``norm(max(0, p' - q'))``.
4. **Bonus.** If all gamma were accepted, sample one more token from the (gamma+1)-th
   target distribution, which the same pass already computed.
5. **Roll back** both KV caches to the accepted prefix.

Each iteration emits between 1 and gamma+1 tokens. Even if every draft token is
rejected, the correction token is still emitted.

Why it is exact
---------------
At each position, the probability of the emitted token is ``min(q',p') + max(0, p'-q') =
p'``. The normaliser of the residual is exactly ``1-beta``, which is why it simplifies.
The tests check this identity directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .baseline import DecodeConfig, DecodeResult
from .cache import KVCache
from .sampling import (
    acceptance_prob,
    apply_sampling_transform,
    residual_probs,
    sample_from_probs,
)


@dataclass(frozen=True)
class IterationRecord:
    """One speculative iteration, recorded for the distribution analysis.

    A hazard profile needs to know, for each iteration, how far the draft got before a
    rejection and how far it could have got. Off by default, so the benchmark doesn't
    build a list.
    """

    this_gamma: int  # the gamma actually used, which the budget can make smaller
    n_accepted: int  # accepted before the first rejection (== this_gamma on a full accept)

    @property
    def emitted(self) -> int:
        """Accepted tokens plus the correction or bonus token."""
        return self.n_accepted + 1

    @property
    def full_accept(self) -> bool:
        return self.n_accepted == self.this_gamma

    def reached(self, k: int) -> bool:
        """Whether position k (1-indexed) was drafted and reached without an earlier
        rejection.
        """
        return self.this_gamma >= k and self.n_accepted >= k - 1

    def accepted_at(self, k: int) -> bool:
        """Whether position k was accepted. Only meaningful if reached(k)."""
        return self.n_accepted >= k


@dataclass
class SpecStats:
    """Acceptance counts for one run.

    ``acceptance_rate`` (the paper's alpha) is accepted over **evaluated**. Leviathan
    Def. 3.1 defines beta as "the probability of accepting x_t ~ q(x_t|x<t)", with
    ``alpha = E(beta)``, so only positions that went through the acceptance test count.
    The loop stops at the first rejection, so an iteration evaluates ``n_accepted``
    positions plus the rejected one.

    ``draft_efficiency`` is accepted over **proposed**, where proposed is all gamma
    tokens the draft generated. Each of them cost a forward pass, so this measures how
    much draft work was useful. It falls as gamma grows, which is why the speedup curve
    comes back down.

    The two are equal at gamma=1 and move apart as gamma grows. Using draft_efficiency
    in Eq. 1 would make alpha too low and the predicted speedup too small.
    """

    iterations: int = 0
    proposed: int = 0
    evaluated: int = 0
    accepted: int = 0
    rejections: int = 0
    emitted: int = 0
    accepted_lengths: list[int] = field(default_factory=list)
    trace: list[IterationRecord] = field(default_factory=list)
    draft_forward_passes: int = 0
    target_forward_passes: int = 0

    @property
    def acceptance_rate(self) -> float:
        """The paper's alpha: accepted / evaluated. Use this in Eq. 1."""
        return self.accepted / self.evaluated if self.evaluated else float("nan")

    @property
    def draft_efficiency(self) -> float:
        """accepted / proposed: the share of draft work that was used."""
        return self.accepted / self.proposed if self.proposed else float("nan")

    @property
    def mean_accepted_length(self) -> float:
        """Tokens per iteration. Compare with Eq. (1)."""
        n = len(self.accepted_lengths)
        return sum(self.accepted_lengths) / n if n else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "proposed_draft_tokens": self.proposed,
            "evaluated_draft_tokens": self.evaluated,
            "accepted_draft_tokens": self.accepted,
            "rejections": self.rejections,
            "emitted_tokens": self.emitted,
            "acceptance_rate_alpha": self.acceptance_rate,
            "draft_efficiency": self.draft_efficiency,
            "mean_accepted_length": self.mean_accepted_length,
            "accepted_length_histogram": _histogram(self.accepted_lengths),
            "draft_forward_passes": self.draft_forward_passes,
            "target_forward_passes": self.target_forward_passes,
        }


def _histogram(values: list[int]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for v in values:
        hist[str(v)] = hist.get(str(v), 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))


@torch.inference_mode()
def generate_speculative(
    draft_model,
    target_model,
    input_ids: torch.Tensor,
    config: DecodeConfig,
    gamma: int = 4,
    generator: torch.Generator | None = None,
    eos_token_id: int | None = None,
) -> DecodeResult:
    """Speculative decoding. The output follows the target model's distribution exactly.

    Args:
        draft_model: the cheap proposal model (q).
        target_model: the model whose distribution has to be reproduced (p).
        input_ids: ``(1, L)``. For batches, use :mod:`specdec.speculative_batched`.
        config: decoding parameters. ``strict`` turns on the cache length check.
        gamma: draft length per iteration.
        generator: RNG stream.
        eos_token_id: stop once emitted.
    """
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            f"speculative decoding currently supports batch size 1, got shape "
            f"{tuple(input_ids.shape)}"
        )

    device = input_ids.device
    prompt_len = input_ids.shape[1]
    seq = input_ids
    stats = SpecStats()
    recorded_logits: list[torch.Tensor] = []

    draft_cache = KVCache.empty(name="draft", strict=config.strict)
    target_cache = KVCache.empty(name="target", strict=config.strict)

    # Prime both on prompt[:-1], so cache_len == seq_len - 1 before the first iteration,
    # as in the baseline.
    if prompt_len > 1:
        draft_model(input_ids=seq[:, :-1], past_key_values=draft_cache.cache, use_cache=True)
        target_model(input_ids=seq[:, :-1], past_key_values=target_cache.cache, use_cache=True)
        stats.draft_forward_passes += 1
        stats.target_forward_passes += 1

    def transform(logits: torch.Tensor) -> torch.Tensor:
        # The same transform for both models.
        return apply_sampling_transform(
            logits,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            mask_id_floor=config.mask_id_floor,
        )

    # How far the draft cache must be behind the committed prefix right now. Worked out
    # from the last iteration and checked for equality. After priming, both caches are
    # exact.
    draft_lag = 0

    def _keep_going() -> bool:
        if config.max_iterations is not None:
            return stats.iterations < config.max_iterations
        return stats.emitted < config.max_new_tokens

    while _keep_going():
        seq_len = seq.shape[1]
        # The target is always exact. The draft's expected lag is set below.
        target_cache.check(seq_len, expect_lag=0)
        draft_cache.check(seq_len, expect_lag=draft_lag)

        if config.max_iterations is not None:
            # Fixed-iteration mode. There is no token budget, so gamma is never clamped
            # and every iteration uses the same distribution. Distribution studies need
            # this. Dropping clamped iterations afterwards is a selection effect, and
            # the estimating-equation identity only holds at constant gamma.
            budget = None
            this_gamma = gamma
        else:
            # Don't draft more than can be used. An iteration emits up to this_gamma + 1
            # tokens, so drafting `budget` tokens could overshoot by one, and `budget -
            # 1` can't. max(1, .) keeps gamma >= 1 when one token is left, and the
            # commit step truncates.
            budget = config.max_new_tokens - stats.emitted
            this_gamma = min(gamma, max(1, budget - 1))

        # ---------------- 1. Draft ----------------
        draft_tokens: list[torch.Tensor] = []
        q_probs: list[torch.Tensor] = []

        # Feed everything the draft hasn't seen, up to the last committed token. That is
        # normally 1 token, or 2 when the draft is catching up after a full accept.
        # Either way it is one forward pass, so letting the draft lag costs nothing.
        pending = seq[:, draft_cache.length :]
        for i in range(this_gamma):
            out = draft_model(
                input_ids=pending if i == 0 else draft_tokens[-1].unsqueeze(-1),
                past_key_values=draft_cache.cache,
                use_cache=True,
            )
            stats.draft_forward_passes += 1
            q = transform(out.logits[:, -1, :])
            x = sample_from_probs(q, generator=generator)
            draft_tokens.append(x)
            q_probs.append(q)

        # ---------------- 2. Verify in one pass ----------------
        # Feed [last_committed, x_1..x_gamma] to the target once. With causal masking,
        # position i only sees positions <= i, so its logits are what the target would
        # give for the prefix up to i. One pass gives all gamma+1 distributions:
        #     logits[:, 0] = p'(. | prefix)
        #     logits[:, 1] = p'(. | prefix, x_1)
        #     ...
        #     logits[:, gamma] = p'(. | prefix, x_1..x_gamma)
        # At batch 1 this costs about the same as the single-token pass of normal
        # decoding, because the time goes into reading the weights.
        verify_input = torch.cat([seq[:, -1:], torch.stack(draft_tokens, dim=1)], dim=1)
        target_out = target_model(
            input_ids=verify_input,
            past_key_values=target_cache.cache,
            use_cache=True,
        )
        stats.target_forward_passes += 1
        target_logits = target_out.logits  # (1, this_gamma + 1, V)

        # ---------------- 3. Accept / reject ----------------
        n_accepted = 0
        for i in range(this_gamma):
            p_i = transform(target_logits[:, i, :])
            q_i = q_probs[i]
            token = draft_tokens[i]

            # r < min(1, p'(x)/q'(x)), using the same function that the analytic tests
            # check.
            accept_p = acceptance_prob(p_i, q_i).gather(-1, token.unsqueeze(-1)).squeeze(-1)
            r = torch.rand(accept_p.shape, generator=generator, device=accept_p.device)
            if bool((r < accept_p).item()):
                n_accepted += 1
            else:
                break

        # All this_gamma tokens cost draft forward passes, so all count as proposed.
        # Only the accepted ones and the one that was rejected were tested, so only
        # those count for alpha. See SpecStats.
        rejected_here = 1 if n_accepted < this_gamma else 0
        if config.trace:
            stats.trace.append(IterationRecord(this_gamma=this_gamma, n_accepted=n_accepted))
        stats.proposed += this_gamma
        stats.accepted += n_accepted
        stats.rejections += rejected_here
        # Positions that went through the acceptance test: the accepted ones plus at
        # most one rejection. So evaluated == accepted + rejections, which the tests
        # check.
        stats.evaluated += n_accepted + rejected_here

        # ---------------- 4. Correction or bonus ----------------
        # As in Leviathan Algorithm 1: take p'_{n+1}, replace it with the residual if n
        # < gamma, then sample one token. The correction and the bonus token both come
        # from here.
        final_probs = transform(target_logits[:, n_accepted, :])
        if n_accepted < this_gamma:
            final_probs = residual_probs(final_probs, q_probs[n_accepted])
        extra = sample_from_probs(final_probs, generator=generator)

        # ---------------- Commit ----------------
        committed = draft_tokens[:n_accepted] + [extra]

        # Truncate to the budget. Only happens when a single token was left, since
        # this_gamma was kept at 1 and the iteration could still emit two. The remaining
        # tokens are still a prefix of a correctly sampled sequence. Never applies in
        # fixed-iteration mode.
        if budget is not None and len(committed) > budget:
            committed = committed[:budget]

        new_tokens = torch.stack(committed, dim=1)
        seq = torch.cat([seq, new_tokens], dim=1)

        stats.iterations += 1
        stats.emitted += len(committed)
        stats.accepted_lengths.append(len(committed))

        # Recording for the shadow check. target_logits[:, k] is the distribution the
        # target gave, from its rolled-back cache, for the token committed at position k
        # of this iteration, so rows 0..len(committed)-1 match the committed tokens.
        # These are raw logits, because the fresh pass gives raw logits too.
        if config.record_logits:
            recorded_logits.append(target_logits[0, : len(committed), :].detach().clone())

        # ---------------- 5. Roll back ----------------
        # Both caches ran ahead over tokens that may have been rejected. Crop to the
        # committed prefix minus one.
        keep = seq.shape[1] - 1
        target_cache.crop(keep)
        # The draft is at most at keep, and one short after a full accept, because it
        # never processed its own last proposal.
        draft_cache.crop_to_at_most(keep)

        # Set the draft's expected lag for the next iteration.
        #
        # After drafting, the draft cache holds (seq_len + this_gamma - 1), because it
        # processed all its proposals except the last. After a rejection it is cropped
        # to the committed prefix, so the lag is 0. After a full accept, the committed
        # prefix is one position past the draft cache, so nothing is cropped and the lag
        # is 1. The draft then catches up by feeding two tokens in its next pass.
        #
        # Truncating to the token budget shortens the committed prefix, so a truncated
        # iteration leaves no lag.
        truncated = len(committed) < n_accepted + 1
        draft_lag = 1 if (n_accepted == this_gamma and not truncated) else 0

        # ---------------- EOS ----------------
        # Only committed tokens are checked. Anything after an EOS is dropped, because
        # the target's distribution doesn't cover text past EOS.
        if eos_token_id is not None:
            flat = new_tokens[0].tolist()
            if eos_token_id in flat:
                cut = flat.index(eos_token_id) + 1
                overrun = len(flat) - cut
                if overrun:
                    seq = seq[:, : seq.shape[1] - overrun]
                    stats.emitted -= overrun
                    stats.accepted_lengths[-1] = cut
                    keep = seq.shape[1] - 1
                    target_cache.crop_to_at_most(keep)
                    draft_cache.crop_to_at_most(keep)
                    if config.record_logits and recorded_logits:
                        recorded_logits[-1] = recorded_logits[-1][:cut]
                break

    generated = seq[:, prompt_len:]
    committed_logits = torch.cat(recorded_logits, dim=0) if recorded_logits else None
    return DecodeResult(
        sequences=seq,
        new_tokens=generated,
        num_forward_passes=stats.target_forward_passes,
        trace=stats.trace,
        committed_logits=committed_logits,
        stats={
            "decoder": "speculative",
            "gamma": gamma,
            "prompt_len": prompt_len,
            "num_new_tokens": int(generated.shape[1]),
            **config.to_dict(),
            **stats.to_dict(),
        },
    )
