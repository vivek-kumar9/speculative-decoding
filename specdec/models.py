"""Model-pair loading, tokenizer compatibility, and config resolution.

Speculative decoding is only correct if the draft and target share an identical
token space. If they disagree about even one token id, the acceptance test
compares probabilities of two different symbols -- and the failure is silent,
because the output is still fluent text drawn from *some* distribution, just not
the target's. Model cards are not a trustworthy source for this, so
:func:`assert_tokenizer_compatible` checks the actual vocabularies.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .device import resolve_device, resolve_dtype

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class PairConfig:
    """A resolved draft/target experiment configuration."""

    name: str
    draft_model: str
    target_model: str
    dtype: str
    device: str
    seed: int
    attn_implementation: str = "sdpa"
    notes: str = ""
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.name,
            "draft_model": self.draft_model,
            "target_model": self.target_model,
            "dtype": self.dtype,
            "device": self.device,
            "seed": self.seed,
            "attn_implementation_requested": self.attn_implementation,
        }


def load_config(name_or_path: str) -> PairConfig:
    """Load a YAML config by name (``dev``) or explicit path.

    Configs live in ``configs/`` and are selected with ``--config`` so that the
    same command line runs on the M1 and on Colab. Nothing in this package
    hardcodes a model pair.
    """
    path = Path(name_or_path)
    if not path.exists():
        candidate = CONFIG_DIR / f"{name_or_path}.yaml"
        if not candidate.exists():
            available = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
            raise FileNotFoundError(
                f"no config {name_or_path!r}; available: {available}"
            )
        path = candidate

    with path.open() as fh:
        data = yaml.safe_load(fh)

    missing = {"draft_model", "target_model"} - data.keys()
    if missing:
        raise ValueError(f"config {path} is missing required keys: {sorted(missing)}")

    return PairConfig(
        name=data.get("name", path.stem),
        draft_model=data["draft_model"],
        target_model=data["target_model"],
        dtype=data.get("dtype", "auto"),
        device=data.get("device", "auto"),
        seed=int(data.get("seed", 1234)),
        # Explicit default rather than letting transformers pick. See
        # assert_attention_implementation for why this is not a detail.
        attn_implementation=data.get("attn_implementation", "sdpa"),
        notes=data.get("notes", ""),
        raw=data,
    )


def _vocab_fingerprint(tokenizer: PreTrainedTokenizerBase) -> str:
    """A stable hash of a tokenizer's full token->id mapping.

    Sorted by id then token so the digest is independent of dict ordering. This
    compares the *entire* mapping, not just its size: two tokenizers can share a
    vocab_size while disagreeing on assignments, which is precisely the failure
    mode that would corrupt the acceptance test.
    """
    vocab = tokenizer.get_vocab()
    payload = json.dumps(sorted(vocab.items(), key=lambda kv: (kv[1], kv[0])))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TokenizerMismatch(AssertionError):
    """Raised when a draft/target pair do not share an identical token space."""


def assert_tokenizer_compatible(
    draft_tokenizer: PreTrainedTokenizerBase,
    target_tokenizer: PreTrainedTokenizerBase,
    draft_model: PreTrainedModel | None = None,
    target_model: PreTrainedModel | None = None,
) -> dict[str, Any]:
    """Verify draft and target share one token space. Raises on mismatch.

    Checks, in order of how badly each would corrupt results:

    1. Full vocab fingerprint equality (token -> id maps identical).
    2. ``config.vocab_size`` equality, when models are supplied.

    Note on (2): a model's ``config.vocab_size`` may legitimately *exceed*
    ``len(tokenizer)`` -- embeddings are often padded up to a multiple of 64 for
    kernel efficiency, leaving unreachable rows. So we require the two models to
    agree with each other, and require each to cover the tokenizer, rather than
    demanding exact equality with the tokenizer.

    Returns a provenance dict for the results JSON.
    """
    draft_fp = _vocab_fingerprint(draft_tokenizer)
    target_fp = _vocab_fingerprint(target_tokenizer)

    if draft_fp != target_fp:
        draft_vocab, target_vocab = draft_tokenizer.get_vocab(), target_tokenizer.get_vocab()
        only_draft = set(draft_vocab) - set(target_vocab)
        only_target = set(target_vocab) - set(draft_vocab)
        reassigned = {
            tok for tok in set(draft_vocab) & set(target_vocab)
            if draft_vocab[tok] != target_vocab[tok]
        }
        raise TokenizerMismatch(
            "draft and target tokenizers differ, so speculative decoding cannot be "
            "correct on this pair.\n"
            f"  vocab sizes: draft={len(draft_vocab)} target={len(target_vocab)}\n"
            f"  tokens only in draft:  {len(only_draft)} (e.g. {sorted(only_draft)[:5]})\n"
            f"  tokens only in target: {len(only_target)} (e.g. {sorted(only_target)[:5]})\n"
            f"  tokens with different ids: {len(reassigned)} "
            f"(e.g. {sorted(reassigned)[:5]})"
        )

    info: dict[str, Any] = {
        "vocab_fingerprint": draft_fp[:16],
        "tokenizer_vocab_size": len(draft_tokenizer.get_vocab()),
    }

    if draft_model is not None and target_model is not None:
        d_size = int(draft_model.config.vocab_size)
        t_size = int(target_model.config.vocab_size)
        if d_size != t_size:
            raise TokenizerMismatch(
                f"config.vocab_size differs: draft={d_size} target={t_size}. The "
                "acceptance test compares probability vectors elementwise and "
                "requires a shared index space."
            )
        tok_size = len(draft_tokenizer.get_vocab())
        if d_size < tok_size:
            raise TokenizerMismatch(
                f"config.vocab_size ({d_size}) is smaller than the tokenizer vocab "
                f"({tok_size}): some tokens have no logit."
            )
        info["model_vocab_size"] = d_size
        info["vocab_padding"] = d_size - tok_size

        # The floor above which logits are untrained padding and must be masked.
        # ONE value, shared by both models: masking them asymmetrically would change
        # p' relative to q' and silently corrupt the acceptance ratio. Recorded so
        # any result is traceable to the support it was sampled from.
        #
        # The floor is len(tokenizer.get_vocab()), which INCLUDES added special
        # tokens -- NOT tokenizer.vocab_size, which excludes them. On Qwen2.5 those
        # are different numbers and the specials (<|endoftext|>, <|im_start|>,
        # <|im_end|>) live in the gap. Masking at vocab_size would mask EOS: every
        # generation would run to max_new_tokens and every test would still pass,
        # because they all bound on max_new_tokens rather than observing EOS. The
        # source attribute is recorded, and the guard below fires if EOS or any
        # special ever lands at or above the floor. gpt2 hides this entirely --
        # all three numbers coincide at 50257 -- so the guard is what protects it.
        floor = tok_size
        info["mask_id_floor"] = floor
        info["mask_id_floor_source"] = "len(tokenizer.get_vocab())"

        specials = list(getattr(draft_tokenizer, "all_special_ids", []) or [])
        eos = getattr(draft_tokenizer, "eos_token_id", None)
        above = [s for s in specials if s is not None and s >= floor]
        if eos is not None and eos >= floor:
            above.append(eos)
        if above:
            raise TokenizerMismatch(
                f"mask_id_floor={floor} would mask special token id(s) "
                f"{sorted(set(above))} (eos={eos}). Masking these to -inf removes "
                "EOS from the support and generation never terminates. The floor "
                "must sit ABOVE every real token, specials included -- use "
                "len(tokenizer) / len(get_vocab()), never tokenizer.vocab_size."
            )
        info["eos_token_id"] = eos
        info["num_special_tokens"] = len(specials)
        info["max_special_id"] = max(specials) if specials else None

        if info["vocab_padding"] > 0:
            info["mask_required"] = True
            info["mask_note"] = (
                f"{info['vocab_padding']} untrained embedding rows "
                f"[{floor}, {d_size}) decode to no token; masked to -inf "
                "identically for draft and target before the sampling transform"
            )
        else:
            info["mask_required"] = False

    return info


class AttentionImplementationError(AssertionError):
    """Raised when the resolved attention kernel is wrong or unusable."""


def assert_attention_implementation(
    model: PreTrainedModel, requested: str, device: torch.device
) -> str:
    """Verify the attention kernel that actually got installed, and return it.

    Why this is not a detail. The attention implementation is a first-class
    experimental variable: eager and sdpa have materially different tokens/sec, so
    an unrecorded default silently invalidates any comparison across sessions or
    machines. Worse, the default is chosen by transformers based on what happens to
    be installed, which means it can change under you between two runs of the
    "same" benchmark. So it is requested explicitly, verified after load, and
    recorded into every results JSON.

    flash_attention_2 is rejected outright on this project's benchmark hardware:
    the T4 is Turing (SM 7.5) and FA2 requires Ampere (SM 8.0) or newer. If it ever
    resolved to FA2 here, it would either fail at runtime or -- worse -- indicate we
    are not on the hardware we think we are.
    """
    resolved = getattr(model.config, "_attn_implementation", None)
    if resolved is None:
        raise AttentionImplementationError(
            "could not read model.config._attn_implementation; the attention "
            "kernel must be recorded, not assumed"
        )

    if resolved == "flash_attention_2":
        raise AttentionImplementationError(
            "attention resolved to flash_attention_2, which needs Ampere (SM 8.0+). "
            "The benchmark target is a T4 (Turing, SM 7.5). Either the hardware is "
            "not what this run assumes, or the request was overridden."
        )

    if resolved != requested:
        raise AttentionImplementationError(
            f"requested attn_implementation={requested!r} but the model resolved to "
            f"{resolved!r}. An unrecorded substitution would make tokens/sec "
            "incomparable across runs."
        )
    return resolved


@dataclass
class ModelPair:
    """A loaded draft/target pair sharing one tokenizer."""

    draft: PreTrainedModel
    target: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype
    config: PairConfig
    compat: dict[str, Any]

    @property
    def eos_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id

    @property
    def mask_id_floor(self) -> int:
        """Logits at or above this index are untrained padding and must be masked.

        Thread this into DecodeConfig. It is a property of the pair, not a
        preference: on a padded-vocab model the residual can otherwise emit an id
        that decodes to nothing. See sampling.apply_sampling_transform.
        """
        return int(self.compat["mask_id_floor"])

    def decode_config(self, **kwargs) -> "DecodeConfig":
        """Build a DecodeConfig with mask_id_floor already correct for this pair.

        Exists so the mask cannot be forgotten. Constructing DecodeConfig by hand
        against a padded-vocab pair is the bug; this is the path that isn't.
        """
        from .baseline import DecodeConfig

        kwargs.setdefault("mask_id_floor", self.mask_id_floor)
        return DecodeConfig(**kwargs)

    def provenance(self) -> dict[str, Any]:
        return {**self.config.to_dict(), **self.compat}


def load_pair(config: PairConfig | str, device: str | None = None) -> ModelPair:
    """Load a draft/target pair, asserting tokenizer compatibility at load time.

    The compatibility assertion runs here, once, rather than being left to the
    decoding loop to discover. ``device``/``dtype`` come from the config unless
    explicitly overridden.
    """
    cfg = load_config(config) if isinstance(config, str) else config
    dev = resolve_device(device or cfg.device)
    dtype = resolve_dtype(cfg.dtype, dev)

    draft_tok = AutoTokenizer.from_pretrained(cfg.draft_model)
    target_tok = AutoTokenizer.from_pretrained(cfg.target_model)

    # Never rely on the default attention kernel: transformers picks it from what
    # happens to be installed, so it can change between two runs of the "same"
    # benchmark and silently move tokens/sec.
    draft = AutoModelForCausalLM.from_pretrained(
        cfg.draft_model, dtype=dtype, attn_implementation=cfg.attn_implementation
    )
    target = AutoModelForCausalLM.from_pretrained(
        cfg.target_model, dtype=dtype, attn_implementation=cfg.attn_implementation
    )

    compat = assert_tokenizer_compatible(draft_tok, target_tok, draft, target)
    compat["attn_implementation_draft"] = assert_attention_implementation(
        draft, cfg.attn_implementation, dev
    )
    compat["attn_implementation_target"] = assert_attention_implementation(
        target, cfg.attn_implementation, dev
    )

    # GQA vs MHA changes the KV cache's head dimension, which is what crop()
    # operates on. Recorded so a rollback result is traceable to the cache shape it
    # was verified against, rather than assumed to transfer across architectures.
    for role, m in (("draft", draft), ("target", target)):
        n_heads = getattr(m.config, "num_attention_heads", None)
        n_kv = getattr(m.config, "num_key_value_heads", n_heads)
        compat[f"{role}_num_attention_heads"] = n_heads
        compat[f"{role}_num_key_value_heads"] = n_kv
        compat[f"{role}_attention_type"] = (
            "MHA" if n_kv == n_heads else f"GQA(1:{n_heads // n_kv})"
        )

    draft = draft.to(dev).eval()
    target = target.to(dev).eval()

    # Use the model's ACTUAL parameter device, which carries the index (cuda:0), not
    # the bare device resolve_device returned (cuda). Downstream, every generator is
    # created on pair.device, so this makes the RNG device exactly match the tensors'
    # -- otherwise the generator lands on bare `cuda` while the model is on `cuda:0`,
    # and although the loosened sampling guard tolerates that, the right fix is for the
    # devices to genuinely match, not merely type-match.
    dev = next(target.parameters()).device

    # GPT-2 has no pad token; batching needs one and EOS is the conventional pick.
    if target_tok.pad_token_id is None:
        target_tok.pad_token = target_tok.eos_token

    return ModelPair(
        draft=draft,
        target=target,
        tokenizer=target_tok,
        device=dev,
        dtype=dtype,
        config=cfg,
        compat=compat,
    )
