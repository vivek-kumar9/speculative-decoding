"""Model-pair loading, tokenizer compatibility and config resolution.

Draft and target must have exactly the same token ids. If they differ, the acceptance
test compares the probabilities of two different symbols. The output would still be
fluent text, but not from the target's distribution. :func:`assert_tokenizer_compatible`
checks the actual vocabularies and doesn't rely on model cards.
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
    """A draft/target experiment configuration."""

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
    """Load a YAML config by name (``dev``) or path.

    Configs are in ``configs/`` and are picked with ``--config``, so the same command
    works on the M1 and on Colab.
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
        # Set explicitly. See assert_attention_implementation for the reason.
        attn_implementation=data.get("attn_implementation", "sdpa"),
        notes=data.get("notes", ""),
        raw=data,
    )


def _vocab_fingerprint(tokenizer: PreTrainedTokenizerBase) -> str:
    """A stable hash of a tokenizer's full token->id mapping.

    Sorted by id and then token, so dict order doesn't matter. The whole mapping is
    hashed because two tokenizers can have the same vocab_size with different ids.
    """
    vocab = tokenizer.get_vocab()
    payload = json.dumps(sorted(vocab.items(), key=lambda kv: (kv[1], kv[0])))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TokenizerMismatch(AssertionError):
    """Raised when a draft and target don't have the same token ids."""


def assert_tokenizer_compatible(
    draft_tokenizer: PreTrainedTokenizerBase,
    target_tokenizer: PreTrainedTokenizerBase,
    draft_model: PreTrainedModel | None = None,
    target_model: PreTrainedModel | None = None,
) -> dict[str, Any]:
    """Check that draft and target have the same token ids. Raises if not.

    Checks:

    1. The full token -> id maps are identical.
    2. ``config.vocab_size`` is equal, when models are given.

    On (2): ``config.vocab_size`` can be larger than ``len(tokenizer)``, because
    embeddings are often padded to a multiple of 64. So the two models have to agree
    with each other and each has to cover the tokenizer.

    Returns a dict for the results JSON.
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

        # Logits from this index up are untrained padding and must be masked. Both
        # models use the same value, since masking them differently would change p'
        # relative to q' and break the acceptance ratio.
        #
        # It is len(tokenizer.get_vocab()), which includes the added special tokens.
        # tokenizer.vocab_size leaves them out. On Qwen2.5 the two differ, and
        # <|endoftext|>, <|im_start|> and <|im_end|> sit in between, so masking at
        # vocab_size would mask EOS. Every generation would run to max_new_tokens, and
        # the tests would still pass because they all stop there anyway. The check below
        # raises if EOS or any special token is at or above the floor. gpt2 can't show
        # this problem, because all three numbers are 50257.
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
                "must be above every real token, including special tokens. Use "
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
    """Raised when the attention implementation in use is wrong or can't be used."""


def assert_attention_implementation(
    model: PreTrainedModel, requested: str, device: torch.device
) -> str:
    """Check which attention implementation was actually loaded, and return it.

    eager and sdpa run at different speeds, and transformers picks the default from what
    is installed, so it can change between two runs of the same benchmark. It is
    therefore set explicitly, checked after load and saved in every results JSON.

    flash_attention_2 is rejected. The T4 is Turing (SM 7.5) and FA2 needs Ampere (SM
    8.0) or newer, so seeing it would mean the hardware isn't what this run expects.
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
    """A loaded draft/target pair with one tokenizer."""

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

        Pass it to DecodeConfig. Without it, a model with a padded vocabulary can emit
        an id that doesn't decode. See sampling.apply_sampling_transform.
        """
        return int(self.compat["mask_id_floor"])

    def decode_config(self, **kwargs) -> "DecodeConfig":
        """Build a DecodeConfig with the right mask_id_floor for this pair.

        Use this and don't build DecodeConfig by hand, so the mask can't be forgotten.
        """
        from .baseline import DecodeConfig

        kwargs.setdefault("mask_id_floor", self.mask_id_floor)
        return DecodeConfig(**kwargs)

    def provenance(self) -> dict[str, Any]:
        return {**self.config.to_dict(), **self.compat}


def load_pair(config: PairConfig | str, device: str | None = None) -> ModelPair:
    """Load a draft/target pair and check that the tokenizers match.

    ``device`` and ``dtype`` come from the config unless given here.
    """
    cfg = load_config(config) if isinstance(config, str) else config
    dev = resolve_device(device or cfg.device)
    dtype = resolve_dtype(cfg.dtype, dev)

    draft_tok = AutoTokenizer.from_pretrained(cfg.draft_model)
    target_tok = AutoTokenizer.from_pretrained(cfg.target_model)

    # Don't use the default attention implementation. transformers picks it from what is
    # installed, so it can change between runs.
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

    # GQA and MHA have different head dimensions in the KV cache, which is what crop()
    # works on. Saved so a rollback result can be matched to the cache shape it was
    # tested on.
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

    # Use the device of the model's parameters, which has the index (cuda:0).
    # resolve_device returns plain cuda. Every generator is created on pair.device, so
    # this keeps the RNG and the tensors on the same device.
    dev = next(target.parameters()).device

    # GPT-2 has no pad token. Batching needs one, and EOS is the usual choice.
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
