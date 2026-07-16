"""A scriptable draft model, for driving rollback deterministically.

Why this exists
---------------
Rollback only executes on *rejection*. So with a real draft, how often the rollback
paths run is a function of the pair's acceptance rate -- coverage by sampling luck.
A well-matched pair exercises rollback *less*, which perversely means the better the
draft, the weaker the test. Reaching for a larger size ratio to force more
rejections would be paying gigabytes and hours for something still probabilistic.

Instead this stub proposes a chosen token at each position, so a test can force the
accepted count to be exactly ``n`` for any ``n`` in ``0..gamma`` -- including ``n=0``
(immediate rejection, correction token, full rollback) and ``n=gamma`` (full accept,
bonus token, draft cache legitimately one short). That is complete coverage of every
rollback path, deterministically, in milliseconds, with no second model.

How the forcing works
---------------------
At ``temperature=0`` the transform makes p' and q' one-hot, so the acceptance rule
collapses to "accept iff the draft's token is the target's argmax" -- no RNG
involved at all. So: script the draft to propose the target's argmax at positions
that should be accepted, and anything else where it should be rejected.

Keyed by absolute position, not call count
------------------------------------------
The script maps *absolute sequence index* -> proposed token. Keying on forward-pass
count would be fragile: how many passes the decoder makes depends on how many tokens
it accepts, which is the very thing under test, so the script would have to predict
the behaviour it is meant to be checking. Position is stable under all of that.

The stub keeps a **real** ``DynamicCache``, appending correctly-shaped dummy K/V on
each forward. The point is to test that the real crop/rollback machinery is driven
correctly, so faking the cache would test nothing. The target stays a real model.
"""

from __future__ import annotations

from typing import Callable

import torch


class _Out:
    """Minimal stand-in for a HF CausalLMOutput -- the decoder reads only .logits."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _Cfg:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size


class ScriptedDraft:
    """A draft model that proposes a predetermined token at each sequence position.

    Args:
        script: maps absolute sequence index -> token id to propose there. A dict
            or a callable. An index with no entry is an error rather than a
            fallback: a test that drafts somewhere it did not script has lost track
            of what it is testing, and a silent default would hide that.
        vocab_size: must match the target's.
        num_heads/head_dim: shape of the dummy K/V appended to the real cache. The
            values are never read; only the cache *length* bookkeeping matters.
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
        # The first position the test actually scripted. Anything before this is
        # cache priming over the prompt, whose logits the decoder discards -- so a
        # lookup there is not a proposal and must not be an error.
        self._first_scripted = None if callable(script) else min(script)

    def _lookup(self, position: int) -> int:
        if callable(self.script):
            return int(self.script(position))
        if self._first_scripted is not None and position < self._first_scripted:
            return 0  # priming; these logits are discarded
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

        # Advance the real cache by exactly seq_len positions, as a real model
        # would. Dummy values: the decoder never reads them, but the lengths are
        # what crop() and the invariant assertions operate on.
        if past_key_values is not None and use_cache:
            k = torch.zeros(
                batch, self.num_heads, seq_len, self.head_dim, device=input_ids.device
            )
            past_key_values.update(k, k.clone(), 0)
            # After the update the cache holds `position` entries (indices
            # 0..position-1), so the logits we return predict the token at index
            # `position`.
            position = past_key_values.get_seq_length()
        else:
            position = seq_len

        token = self._lookup(position)
        self.proposed_at.append(position)

        # The decoder only ever reads logits[:, -1, :], so only the final position
        # needs to be meaningful.
        logits = torch.full(
            (batch, seq_len, self.config.vocab_size), -1e9, device=input_ids.device
        )
        logits[:, -1, token] = 10.0
        return _Out(logits)


def target_greedy_continuation(target_model, prefix: torch.Tensor, n: int) -> list[int]:
    """The target's own greedy continuation of ``prefix``, ``n`` tokens long.

    Scripting the draft with this forces acceptance: at temperature=0 the draft's
    token equals the target's argmax by construction, so every position accepts.
    Replacing one entry forces rejection at exactly that position.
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
    """A token the target would *not* greedily choose, so it is certain to be rejected.

    Returns the target's second choice rather than an arbitrary id: a plausible
    token keeps the forced-rejection path close to a real run, and guarantees we do
    not accidentally pick the token the target wanted anyway.
    """
    with torch.inference_mode():
        logits = target_model(input_ids=prefix).logits[:, -1, :]
    return int(logits.topk(2, dim=-1).indices[0, 1].item())
