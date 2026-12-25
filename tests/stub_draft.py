"""A scripted draft model, to test rollback deterministically.

Rollback only runs after a rejection. With a real draft, how often that happens depends
on the acceptance rate, so a better draft would test rollback less.

This stub proposes a chosen token at each position, so a test can set the accepted count
to exactly ``n`` for any ``n`` in ``0..gamma``. That includes ``n=0`` (immediate
rejection, correction token, full rollback) and ``n=gamma`` (full accept, bonus token,
draft cache one short). It covers every rollback path in milliseconds, without a second
model.

At ``temperature=0`` the acceptance rule is "accept iff the draft's token is the
target's argmax", with no randomness. So the script proposes the target's argmax where a
token should be accepted and anything else where it should be rejected.

The script maps absolute sequence index -> proposed token. It doesn't count forward
passes, because the number of passes depends on how many tokens are accepted, which is
what is being tested.

The stub keeps a real ``DynamicCache`` and appends dummy K/V of the right shape in each
forward pass, so the real crop and rollback code runs. The target is a real model.
"""

from __future__ import annotations

from typing import Callable

import torch


class _Out:
    """Minimal stand-in for a HF CausalLMOutput. The decoder only reads .logits."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _Cfg:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size


class ScriptedDraft:
    """A draft model that proposes a fixed token at each sequence position.

    Args:
        script: maps absolute sequence index -> token id to propose there. A dict or a callable. An index with no entry is an error, because it means the test drafted somewhere it didn't script.
        vocab_size: must match the target's.
        num_heads/head_dim: shape of the dummy K/V added to the cache. The values are never read, only the cache length matters.
    """

    def __init__(
        self,
        script: dict[int, int] | Callable[[int], int],
        vocab_size: int,
        num_heads: int = 2,
        head_dim: int = 4,
    ) -> None:
        self.script = script
        self.config = _Cfg(vocab_size)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.calls = 0
        self.proposed_at: list[int] = []
        # The first scripted position. Anything before this is cache priming over the
        # prompt, whose logits the decoder ignores, so it isn't an error.
        self._first_scripted = None if callable(script) else min(script)

    def _lookup(self, position: int) -> int:
        if callable(self.script):
            return int(self.script(position))
        if self._first_scripted is not None and position < self._first_scripted:
            return 0  # priming, logits not used
        if position not in self.script:
            raise AssertionError(
                f"ScriptedDraft has no entry for position {position} "
                f"(scripted {min(self.script)}..{max(self.script)}). The decoder "
                "drafted past where the test scripted."
            )
        return int(self.script[position])

    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        attention_mask=None,
        **_,
    ):
        batch, seq_len = input_ids.shape
        self.calls += 1

        # Advance the real cache by exactly seq_len positions, as a real model would.
        # The values are never read, but crop() and the length checks use the lengths.
        if past_key_values is not None and use_cache:
            k = torch.zeros(
                batch, self.num_heads, seq_len, self.head_dim, device=input_ids.device
            )
            past_key_values.update(k, k.clone(), 0)
            # The cache now holds `position` entries (0..position-1), so the logits
            # returned here predict the token at index `position`.
            position = past_key_values.get_seq_length()
        else:
            position = seq_len

        token = self._lookup(position)
        self.proposed_at.append(position)

        # The decoder only reads logits[:, -1, :], so only the last position matters.
        logits = torch.full(
            (batch, seq_len, self.config.vocab_size), -1e9, device=input_ids.device
        )
        logits[:, -1, token] = 10.0
        return _Out(logits)


def target_greedy_continuation(target_model, prefix: torch.Tensor, n: int) -> list[int]:
    """The target's own greedy continuation of ``prefix``, ``n`` tokens long.

    A draft scripted with this is always accepted at temperature=0. Changing one entry
    forces a rejection at exactly that position.
    """
    out: list[int] = []
    seq = prefix
    with torch.inference_mode():
        for _ in range(n):
            logits = target_model(input_ids=seq).logits[:, -1, :]
            tok = int(logits.argmax(-1).item())
            out.append(tok)
            seq = torch.cat([seq, torch.tensor([[tok]], device=seq.device)], dim=1)
    return out


def not_the_argmax(target_model, prefix: torch.Tensor) -> int:
    """A token that the target would not choose greedily, so it is always rejected.

    Returns the target's second choice. A plausible token keeps the test close to a real
    run and can't be the token the target wanted.
    """
    with torch.inference_mode():
        logits = target_model(input_ids=prefix).logits[:, -1, :]
    return int(logits.topk(2, dim=-1).indices[0, 1].item())
