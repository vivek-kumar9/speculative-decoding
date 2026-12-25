"""Tests for config loading and tokenizer compatibility.

If draft and target disagree about a token id (say 4242), the acceptance test compares the
probabilities of two different symbols. Nothing crashes and the text stays fluent, but
the distribution is not the target's. Model cards claim compatibility, and these tests
check it.
"""

from __future__ import annotations

import pytest
import torch

from specdec.models import (
    TokenizerMismatch,
    assert_tokenizer_compatible,
    load_config,
)


# --------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------


def test_load_dev_config() -> None:
    cfg = load_config("dev")
    assert cfg.draft_model == "distilgpt2"
    assert cfg.target_model == "gpt2"
    assert cfg.dtype == "fp32"
    assert cfg.device == "cpu", "the test suite must never touch MPS"


def test_bench_config_is_cuda_and_fp16() -> None:
    cfg = load_config("bench-t4")
    assert cfg.device == "cuda"
    assert cfg.dtype == "fp16"
    assert "Qwen" in cfg.target_model


def test_all_configs_parse() -> None:
    """Every config in the repo must load."""
    from specdec.models import CONFIG_DIR

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        cfg = load_config(path.stem)
        assert cfg.draft_model and cfg.target_model
        assert cfg.seed == 1234, f"{path.stem}: seed must be pinned"


def test_missing_config_lists_alternatives() -> None:
    with pytest.raises(FileNotFoundError, match="available"):
        load_config("no-such-config")


# --------------------------------------------------------------------------
# Tokenizer compatibility
# --------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(
        self,
        vocab: dict[str, int],
        eos_token_id: int | None = None,
        all_special_ids: list[int] | None = None,
    ) -> None:
        self._vocab = vocab
        self.eos_token_id = eos_token_id
        self.all_special_ids = all_special_ids or []

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


class _FakeConfig:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size


class _FakeModel:
    def __init__(self, vocab_size: int) -> None:
        self.config = _FakeConfig(vocab_size)


def test_identical_vocabs_pass() -> None:
    vocab = {"a": 0, "b": 1, "c": 2}
    info = assert_tokenizer_compatible(_FakeTokenizer(vocab), _FakeTokenizer(dict(vocab)))
    assert info["tokenizer_vocab_size"] == 3


def test_vocab_ordering_does_not_affect_fingerprint() -> None:
    """The hash must not depend on dict order."""
    a = _FakeTokenizer({"a": 0, "b": 1})
    b = _FakeTokenizer({"b": 1, "a": 0})
    assert_tokenizer_compatible(a, b)


def test_different_vocab_size_is_caught() -> None:
    with pytest.raises(TokenizerMismatch, match="only in target"):
        assert_tokenizer_compatible(
            _FakeTokenizer({"a": 0, "b": 1}),
            _FakeTokenizer({"a": 0, "b": 1, "c": 2}),
        )


def test_reassigned_token_id_is_caught() -> None:
    """Same tokens, same size, different ids.

    A size check would pass this, so the fingerprint covers the full mapping.
    """
    with pytest.raises(TokenizerMismatch, match="different ids"):
        assert_tokenizer_compatible(
            _FakeTokenizer({"a": 0, "b": 1, "c": 2}),
            _FakeTokenizer({"a": 0, "b": 2, "c": 1}),
        )


def test_model_vocab_size_mismatch_is_caught() -> None:
    vocab = {"a": 0, "b": 1}
    with pytest.raises(TokenizerMismatch, match="config.vocab_size differs"):
        assert_tokenizer_compatible(
            _FakeTokenizer(vocab),
            _FakeTokenizer(dict(vocab)),
            _FakeModel(50257),
            _FakeModel(50304),
        )


def test_embedding_padding_is_allowed() -> None:
    """config.vocab_size > len(tokenizer) is allowed (padded embeddings).

    Requiring equality would reject valid pairs, so the two models have to agree with
    each other and cover the tokenizer.
    """
    vocab = {f"t{i}": i for i in range(50257)}
    info = assert_tokenizer_compatible(
        _FakeTokenizer(vocab),
        _FakeTokenizer(dict(vocab)),
        _FakeModel(50304),
        _FakeModel(50304),
    )
    assert info["vocab_padding"] == 50304 - 50257


def test_model_vocab_smaller_than_tokenizer_is_caught() -> None:
    """Tokens without a logit would index past the end of the probability vector."""
    vocab = {f"t{i}": i for i in range(100)}
    with pytest.raises(TokenizerMismatch, match="smaller than the tokenizer"):
        assert_tokenizer_compatible(
            _FakeTokenizer(vocab), _FakeTokenizer(dict(vocab)), _FakeModel(50), _FakeModel(50)
        )


# --------------------------------------------------------------------------
# Against the real dev pair
# --------------------------------------------------------------------------


@pytest.mark.needs_model
def test_real_dev_pair_shares_a_tokenizer() -> None:
    """The dev pair really shares a vocabulary."""
    transformers = pytest.importorskip("transformers")
    cfg = load_config("dev")
    draft = transformers.AutoTokenizer.from_pretrained(cfg.draft_model)
    target = transformers.AutoTokenizer.from_pretrained(cfg.target_model)
    info = assert_tokenizer_compatible(draft, target)
    assert info["tokenizer_vocab_size"] == 50257


# --------------------------------------------------------------------------
# The mask floor must not cover EOS
# --------------------------------------------------------------------------
#
# On Qwen2.5, len(tokenizer) includes the added special tokens and tokenizer.vocab_size
# doesn't. EOS is one of them. Masking at vocab_size would mask EOS, so generation would
# never stop, and the tests would still pass because they all stop at max_new_tokens. On
# gpt2 all three numbers are 50257, so these cases use a synthetic tokenizer.


def _padded_tok(n_base: int, n_specials: int, model_pad: int):
    """A tokenizer whose special tokens are above the base vocab, as in Qwen2.5.

    get_vocab() returns base + specials (n_base + n_specials), which is the correct
    floor. tokenizer.vocab_size would be n_base, which is below the specials.
    """
    total = n_base + n_specials
    vocab = {f"t{i}": i for i in range(total)}
    special_ids = list(range(n_base, total))  # specials are between the two
    tok = _FakeTokenizer(vocab, eos_token_id=n_base, all_special_ids=special_ids)
    return tok, _FakeModel(total + model_pad)


def test_mask_floor_includes_special_tokens() -> None:
    """The floor is len(get_vocab()), which is above every special token, so EOS is safe."""
    tok, model = _padded_tok(n_base=100, n_specials=4, model_pad=8)
    info = assert_tokenizer_compatible(tok, _FakeTokenizer(tok.get_vocab(),
                                       eos_token_id=100, all_special_ids=[100, 101, 102, 103]),
                                       model, model)
    assert info["mask_id_floor"] == 104  # base + specials, not 100
    assert info["mask_id_floor_source"] == "len(tokenizer.get_vocab())"
    assert info["eos_token_id"] < info["mask_id_floor"]
    assert info["max_special_id"] < info["mask_id_floor"]
    assert info["vocab_padding"] == 8              # the 8 untrained rows above 104


def test_floor_that_would_mask_eos_is_rejected() -> None:
    """If a special token (here EOS) is at or above the floor, loading must fail.

    Here get_vocab() leaves out the specials, as if vocab_size had been used, which puts
    EOS at the floor.
    """
    vocab = {f"t{i}": i for i in range(100)}       # base only, specials not in vocab
    tok = _FakeTokenizer(vocab, eos_token_id=100, all_special_ids=[100, 101])
    model = _FakeModel(128)
    with pytest.raises(TokenizerMismatch, match="never terminates"):
        assert_tokenizer_compatible(tok, _FakeTokenizer(dict(vocab), eos_token_id=100,
                                    all_special_ids=[100, 101]), model, model)
