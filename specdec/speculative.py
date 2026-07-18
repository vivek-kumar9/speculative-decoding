"""Speculative decoding: the core algorithm.

Implements Leviathan et al. Algorithm 1 (arXiv:2211.17192, ICML 2023), which is
the same algorithm as Chen et al.'s Algorithm 2 (arXiv:2302.01318) modulo their
inverted notation. Here, always: **p = target, q = draft**.

One iteration
-------------
1. **Draft.** Run the draft autoregressively for gamma steps, keeping each
   ``q'(x_i | prefix, x_<i)``.
2. **Verify in ONE pass.** Run the target once over
   ``[last_committed_token, x_1, ..., x_gamma]``. See :func:`_verify` -- this is
   the step the whole algorithm exists for.
3. **Accept/reject.** Sequentially, accept ``x_i`` with probability
   ``min(1, p'(x_i)/q'(x_i))``; on the first rejection stop and emit a correction
   drawn from ``norm(max(0, p' - q'))``.
4. **Bonus.** If all gamma were accepted, the (gamma+1)-th target distribution is
   sitting there already paid for, so emit a free token from it.
5. **Roll back** both KV caches to the accepted prefix.

Each iteration therefore emits between 1 and gamma+1 tokens, and never zero --
even a total rejection still emits the correction token, so the loop always makes
progress.

Why it is exact
---------------
Per position, the emitted-token law is
``min(q',p') + max(0, p'-q') = p'`` exactly (split on the sign). The residual's
normaliser is exactly ``1-beta``, which is what makes it collapse. The tests assert
this identity directly rather than trusting the prose.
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
    """One speculative iteration, recorded for distributional analysis.

    Aggregate counters cannot support the Phase 6 analysis: a hazard profile needs
    to know, per iteration, how far the draft got before being rejected and how far
    it was *allowed* to get. Two ints per iteration is nothing against a forward
    pass, but the trace is opt-in so the benchmark path carries no list growth.
    """

    this_gamma: int   # the gamma actually used -- the budget can clamp it below the request
    n_accepted: int   # accepted before the first rejection (== this_gamma on a full accept)

    @property
    def emitted(self) -> int:
        """Accepted, plus the one correction-or-bonus token."""
        return self.n_accepted + 1

    @property
    def full_accept(self) -> bool:
        return self.n_accepted == self.this_gamma

    def reached(self, k: int) -> bool:
        """Whether position k (1-indexed) was drafted AND reached without prior reject."""
        return self.this_gamma >= k and self.n_accepted >= k - 1

    def accepted_at(self, k: int) -> bool:
        """Whether position k was accepted. Only meaningful if reached(k)."""
        return self.n_accepted >= k


@dataclass
class SpecStats:
    """Per-run acceptance bookkeeping.

    Two different ratios live here, and conflating them corrupts the theory
    comparison. Keeping both, named apart, is deliberate.

    ``acceptance_rate`` (the paper's alpha) is accepted over **evaluated**.
    Leviathan Def. 3.1 defines beta as "the probability of accepting
    x_t ~ q(x_t|x<t)" -- a *per-position conditional* probability, with
    ``alpha = E(beta)``. Only positions actually put through the acceptance test
    belong in that estimate. Since the loop breaks at the first rejection, an
    iteration evaluates ``n_accepted`` positions plus the one that got rejected,
    and no more.

    ``draft_efficiency`` is accepted over **proposed**, where proposed counts all
    gamma tokens the draft generated. Every one of them cost a forward pass, so
    this is the right measure of how much draft compute was wasted -- and it is
    the quantity that falls as gamma grows and makes the speedup curve hump over.

    They coincide at gamma=1 and diverge increasingly with gamma, because the
    tokens drafted after a rejection are never tested. Feeding draft_efficiency
    into Eq. 1 would bias alpha low, understate the predicted speedup, and invite
    an invented explanation ("kernel overhead") for a gap that is really an
    estimator bug.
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
        """The paper's alpha: accepted / evaluated. This is what Eq. 1 takes."""
        return self.accepted / self.evaluated if self.evaluated else float("nan")

    @property
    def draft_efficiency(self) -> float:
        """accepted / proposed: the fraction of draft compute that was not wasted."""
        return self.accepted / self.proposed if self.proposed else float("nan")

    @property
    def mean_accepted_length(self) -> float:
        """E[tokens per iteration]. Compare against theory Eq. (1)."""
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
    """Speculative decoding. Emits exactly the target model's distribution.

    Args:
        draft_model: the cheap proposal model (q).
        target_model: the model whose distribution we must reproduce (p).
        input_ids: ``(1, L)``. Batch > 1 arrives with the batch ablation; the
            ragged-acceptance handling it needs is a separate design problem and
            faking it here would produce a decoder that is subtly wrong at B>1.
        config: decoding parameters. ``strict`` enables the cache invariant.
        gamma: draft length per iteration.
        generator: explicit RNG stream.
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

    # Prime both on prompt[:-1], establishing cache_len == seq_len - 1 before the
    # first iteration. Same shape as the baseline, deliberately: one invariant,
    # two decoders.
    if prompt_len > 1:
        draft_model(input_ids=seq[:, :-1], past_key_values=draft_cache.cache, use_cache=True)
        target_model(input_ids=seq[:, :-1], past_key_values=target_cache.cache, use_cache=True)
        stats.draft_forward_passes += 1
        stats.target_forward_passes += 1

    def transform(logits: torch.Tensor) -> torch.Tensor:
        # The identical transform for both models. Not a helper for brevity --
        # it is the thing that must not diverge between draft and target.
        return apply_sampling_transform(
            logits,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            mask_id_floor=config.mask_id_floor,
        )

    # How far behind the committed prefix the draft cache must be, right now. The
    # decoder derives this from what it did last iteration and asserts equality --
    # it is a declaration, not a tolerance. After priming, both caches are exact.
    draft_lag = 0

    def _keep_going() -> bool:
        if config.max_iterations is not None:
            return stats.iterations < config.max_iterations
        return stats.emitted < config.max_new_tokens

    while _keep_going():
        seq_len = seq.shape[1]
        # The target is always exact. The draft's expected lag is declared below,
        # at the point where the decoder decides it.
        target_cache.check(seq_len, expect_lag=0)
        draft_cache.check(seq_len, expect_lag=draft_lag)

        if config.max_iterations is not None:
            # Fixed-iteration mode. There is no token budget to run out of, so gamma
            # is never clamped and every iteration draws from the SAME distribution.
            # This is what a distribution study needs: the alternative -- clamping
            # and then excluding the clamped iterations -- conditions the sample on
            # "not the final iteration", which is a selection effect, and it breaks
            # the estimating-equation identity that holds only at constant gamma.
            budget = None
            this_gamma = gamma
        else:
            # Never draft further than the caller could use. An iteration emits up
            # to this_gamma + 1 tokens (accepted, plus the correction-or-bonus), so
            # drafting `budget` tokens can overshoot by one on the final iteration --
            # drafting `budget - 1` cannot. The max(1, .) keeps gamma >= 1 when a
            # single token is left; that case is handled by truncation at commit.
            budget = config.max_new_tokens - stats.emitted
            this_gamma = min(gamma, max(1, budget - 1))

        # ---------------- 1. Draft ----------------
        draft_tokens: list[torch.Tensor] = []
        q_probs: list[torch.Tensor] = []

        # Feed everything the draft has not seen, ending at the last committed
        # token. Normally that is 1 token; it is 2 when the draft is catching up
        # after a full-accept iteration. Either way it is ONE forward pass, so the
        # catch-up is free -- which is why the draft is allowed to lag at all.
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
        # THE POINT OF THE ALGORITHM. Feed [last_committed, x_1..x_gamma] to the
        # target once. Causal masking means position i attends only to positions
        # <= i, so the logits at position i are exactly what the target would have
        # produced from the prefix up to i -- no more, no less. One forward pass
        # therefore yields all gamma+1 distributions:
        #     logits[:, 0] = p'(. | prefix)
        #     logits[:, 1] = p'(. | prefix, x_1)
        #     ...
        #     logits[:, gamma] = p'(. | prefix, x_1..x_gamma)
        # At batch 1 this costs about the same as the single-token pass vanilla
        # decoding would have made anyway, because it is memory-bandwidth bound
        # and gamma extra tokens barely move the bandwidth bill. Verification is
        # nearly free; everything the draft gets right is profit.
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

            # r < min(1, p'(x)/q'(x)). Computed via the same pure function the
            # analytic tests verify, rather than re-derived inline here.
            accept_p = acceptance_prob(p_i, q_i).gather(-1, token.unsqueeze(-1)).squeeze(-1)
            r = torch.rand(accept_p.shape, generator=generator, device=accept_p.device)
            if bool((r < accept_p).item()):
                n_accepted += 1
            else:
                break

        # All this_gamma tokens were generated and cost draft forward passes, so
        # all of them count as proposed. But only the accepted ones plus (if there
        # was one) the single rejected one were actually put through the acceptance
        # test -- the loop breaks at the first rejection, so anything after it was
        # never tested and must not sit in alpha's denominator. See SpecStats.
        rejected_here = 1 if n_accepted < this_gamma else 0
        if config.trace:
            stats.trace.append(IterationRecord(this_gamma=this_gamma, n_accepted=n_accepted))
        stats.proposed += this_gamma
        stats.accepted += n_accepted
        stats.rejections += rejected_here
        # Exactly the positions that faced the acceptance test: the accepted ones,
        # plus at most one rejection (the loop breaks there). Hence the invariant
        # evaluated == accepted + rejections, which the tests assert directly.
        stats.evaluated += n_accepted + rejected_here

        # ---------------- 4. Correction or bonus ----------------
        # Leviathan Algorithm 1 unifies these: take p'_{n+1}, replace it with the
        # residual iff n < gamma, then sample one token from whatever it now is.
        # The correction token and the bonus token are the same line of code --
        # which is why there is no branch here beyond choosing the distribution.
        final_probs = transform(target_logits[:, n_accepted, :])
        if n_accepted < this_gamma:
            final_probs = residual_probs(final_probs, q_probs[n_accepted])
        extra = sample_from_probs(final_probs, generator=generator)

        # ---------------- Commit ----------------
        committed = draft_tokens[:n_accepted] + [extra]

        # Truncate to the caller's budget. Only reachable when a single token was
        # left (this_gamma was floored at 1, so the iteration could still produce
        # two). Dropping the surplus is sound: the emitted tokens remain a prefix
        # of a correctly-sampled sequence, which is exactly what max_new_tokens
        # asks for. Never applies in fixed-iteration mode -- there is no budget.
        if budget is not None and len(committed) > budget:
            committed = committed[:budget]

        new_tokens = torch.stack(committed, dim=1)
        seq = torch.cat([seq, new_tokens], dim=1)

        stats.iterations += 1
        stats.emitted += len(committed)
        stats.accepted_lengths.append(len(committed))

        # Shadow-check recording. target_logits[:, k] is the distribution the target
        # produced (from its incremental, rolled-back cache) for the token committed
        # at position k of this iteration. Rows 0..len(committed)-1 line up one-to-one
        # with the committed tokens. A fresh full-sequence pass recomputes these from
        # the clean prefix; if the cache was ever contaminated, they diverge. Raw
        # logits, not transformed -- the fresh pass produces raw logits too.
        if config.record_logits:
            recorded_logits.append(target_logits[0, : len(committed), :].detach().clone())

        # ---------------- 5. Roll back ----------------
        # Both caches ran ahead over tokens that may not have survived. Crop to the
        # committed prefix minus one, restoring the invariant.
        keep = seq.shape[1] - 1
        target_cache.crop(keep)
        # The draft is at most at keep, and exactly one short after a full accept,
        # because it never processed its own final proposal.
        draft_cache.crop_to_at_most(keep)

        # Declare next iteration's expected draft lag from what just happened.
        #
        # After drafting, the draft cache holds (seq_len + this_gamma - 1): it ran
        # forward over its own proposals except the last, whose logits nobody
        # reads. If any token was rejected we crop it down to the committed prefix,
        # so the lag is 0. If every token was accepted, the committed prefix
        # reaches one position PAST the draft cache, so no crop happens and the
        # lag is exactly 1 -- the draft re-syncs on its next forward by feeding two
        # tokens instead of one, which is still a single pass and therefore free.
        #
        # Truncation to the token budget shortens the committed prefix, which
        # closes the gap again, so a truncated iteration leaves no lag.
        truncated = len(committed) < n_accepted + 1
        draft_lag = 1 if (n_accepted == this_gamma and not truncated) else 0

        # ---------------- EOS ----------------
        # Checked over the committed tokens only. A draft token after an EOS is
        # discarded rather than emitted: the target never actually sanctioned the
        # continuation past EOS, so keeping it would put tokens in the output that
        # the target's distribution does not support.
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
